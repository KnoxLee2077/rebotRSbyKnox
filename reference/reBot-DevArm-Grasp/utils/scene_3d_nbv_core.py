"""L3 two-view static overlap geometry and NBV view-scoring core.

Extracted from L5 scripts (scene_3d_nbv.py, scene_3d_nbv_live.py,
two_view_overlap.py) in 20261130-03 T2 so L4 runtime flows never import L5.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Callable, Iterator, Optional, Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from utils.base_frame_grasp import fit_table_plane_base, plane_height_at
from utils.camera_utils import (
    compose_cam_to_base_transform,
    hand_eye_compensation_matrix,
)
from utils.handeye_verify import apply_vision_joint_offset
from utils.place_plan import (
    OCC,
    UNKNOWN_SHADOW,
    UNKNOWN_UNSEEN,
    PlanningTriStateGrid,
    build_planning_tristate_grid,
)
from utils.rs_kinematics.model import RobotModel, TCP_FRAME
from utils.scene_3d_ref import (
    MESH_VERT_DTYPE,
    Scene3DConfig,
    SelfMaskTracker,
    backproject_pixels,
    build_rgbd_surface_mesh,
    build_robot_visual_state,
    neighbor_support_filter,
    parse_scene_3d_config,
)


OVERLAP_BIN_MAGIC = b"TVO1"
OVERLAP_HEADER_STRUCT = struct.Struct("<4sIIIIII")
PT7_DTYPE = np.dtype("<f4")

_TILT_DEG = 35.0
_DELTA_AZIMUTH_DEG = 40.0
_DISTANCE_M = 0.32
_DEMO_BOX = ((0.383, -0.215, 0.0), (0.493, -0.111, 0.083), (48, 154, 234))

CAND_DELTA_DEG = (90.0, 70.0, 50.0, 30.0)
CAND_TILT_DEG = (10.0, 25.0, 40.0)
CAND_DIST_M = (0.26, 0.32, 0.38)
CAND_ROLL_DEG = (0.0, 30.0, -30.0, 60.0, -60.0)
# 20261130-02 T5: 相机到目标顶面的最小净空（Orbbec ~0.14m 近距盲区上方再留余量）；
# 默认补看方式从 "top" 改为 "oblique"（俯视 10° 看不到侧面新体素）。
MIN_TOP_CLEARANCE_M = 0.25
DEFAULT_NBV_MODE = "oblique"
# 20261130-02 T6: 3-DOF 目标平移微配准（对称 75% 截断均值，锁法向），
# 位移在目标 aim 处计算；双向自由空间门禁杜绝平顶盒水平漂移卡死。
REFINE_RADIUS_M = 0.15
REFINE_MAX_SHIFT_M = 0.018
REFINE_MAX_ROT_DEG = 3.0
REFINE_GATES_M = (0.035, 0.020, 0.012)

NBV_MODES = {
    "top": lambda d, t, r: t <= 10.0 or (t <= 25.0 and d <= 30.0),
    "oblique": lambda d, t, r: 25.0 <= t and d <= 50.0,
    # 20261130-02 T5: 侧绕必须同时满足大方位角 + >=25° 倾角，杜绝选到
    # 倾10° 的俯视位（l[1:3] in ("70","90") 断言不受影响）。
    "side": lambda d, t, r: d >= 70.0 and t >= 25.0,
}
MODE_NAMES = {"top": "俯视近看", "oblique": "斜视", "side": "侧绕"}

def _get_robot_model() -> RobotModel:
    from utils.rs_kinematics.model import get_shared_robot_model
    return get_shared_robot_model(gripper_q=(0.0, 0.0))


@dataclass
class CapturedView:
    """Single stationary RGB-D capture projected with raw FK(q) * T_hand_eye."""

    label: str
    color_bgr: np.ndarray
    depth_mm: np.ndarray
    K: np.ndarray
    q6: Optional[np.ndarray]
    T_tcp: Optional[np.ndarray]
    T_hand_eye: Optional[np.ndarray]
    T_cam2base_raw: np.ndarray
    dq_capture_deg: float
    wall_ts: float
    pts_all: np.ndarray
    rgb_all: np.ndarray
    h_all: np.ndarray
    pts_fg: np.ndarray
    rgb_fg: np.ndarray
    plane_raw: Optional[dict[str, Any]]
    mesh_verts: np.ndarray
    mesh_tris: np.ndarray
    robot_vis: dict[str, Any]


def _is_rigid_4x4(T: np.ndarray) -> bool:
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        return False
    if not np.allclose(T[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-12):
        return False
    R = T[:3, :3]
    return bool(
        np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        and abs(float(np.linalg.det(R)) - 1.0) <= 1e-6
    )


def compute_fk_tcp(q6: Sequence[float], robot_model: Optional[RobotModel] = None) -> np.ndarray:
    """Exact RS URDF FK(q6) -> 4x4 TCP pose in base_link."""
    rm = robot_model or _get_robot_model()
    q_arr = np.asarray(q6, dtype=np.float64).reshape(-1)
    if q_arr.shape[0] < 6 or not np.all(np.isfinite(q_arr[:6])):
        raise ValueError(f"q6 must contain 6 finite joints, got {q_arr!r}")
    return np.asarray(rm.placement(q_arr[:6], TCP_FRAME).homogeneous, dtype=np.float64)


def _stride_K(K: np.ndarray, stride: int) -> np.ndarray:
    Ks = np.asarray(K, dtype=np.float64).copy()
    if stride > 1:
        Ks[0, 0] /= stride
        Ks[1, 1] /= stride
        Ks[0, 2] /= stride
        Ks[1, 2] /= stride
    return Ks


def _fit_raw_table_plane(
    mm_s: np.ndarray,
    valid_clean: np.ndarray,
    K_s: np.ndarray,
    T_cam2base_raw: np.ndarray,
    cfg: Scene3DConfig,
) -> Optional[dict[str, Any]]:
    """Read-only two-pass RANSAC table plane fit on RAW T_cam2base (zero leveling)."""
    n_valid = int(np.count_nonzero(valid_clean))
    min_inl = min(int(cfg.plane_min_inliers), max(200, n_valid // 6))
    if n_valid < min_inl:
        return None
    p1 = fit_table_plane_base(
        mm_s, K_s, T_cam2base_raw,
        exclude_mask=~valid_clean,
        max_depth_m=float(cfg.max_depth_m),
        tol_m=float(cfg.plane_inlier_tol_m),
        min_inliers=min_inl,
    )
    if p1 is None:
        return None
    p_best = dict(p1)
    vs, us = np.nonzero(valid_clean)
    z_m = mm_s[vs, us].astype(np.float64) * 0.001
    pts_base = backproject_pixels(vs, us, z_m, K_s, T_cam2base_raw)
    n1 = np.asarray(p1["n"], dtype=np.float64)
    d1 = float(p1["d"])
    h1 = pts_base @ n1 + d1
    above = h1 >= (2.0 * float(cfg.plane_inlier_tol_m))
    if np.any(above):
        excl2 = (~valid_clean).copy()
        excl2[vs[above], us[above]] = True
        if int(np.count_nonzero(~excl2)) >= min_inl:
            p2 = fit_table_plane_base(
                mm_s, K_s, T_cam2base_raw,
                exclude_mask=excl2,
                max_depth_m=float(cfg.max_depth_m),
                tol_m=float(cfg.plane_inlier_tol_m),
                min_inliers=min_inl,
            )
            if p2 is not None:
                p_best = dict(p2)
    n_f = np.asarray(p_best["n"], dtype=np.float64)
    if n_f[2] < 0:
        n_f = -n_f
        p_best["n"] = n_f.tolist()
        p_best["d"] = -float(p_best["d"])
    d_f = float(p_best["d"])
    resid = np.abs(pts_base @ n_f + d_f)
    inl = resid < float(cfg.plane_inlier_tol_m)
    inl_res = resid[inl] if np.any(inl) else resid
    med_res = float(np.median(inl_res))
    sig_mm = float(1.4826 * np.median(np.abs(inl_res - med_res))) * 1000.0
    p_best["resid_sigma_mm"] = sig_mm
    p_best["n_inliers"] = int(np.count_nonzero(inl))
    p_best["raw_tilt_deg"] = float(p_best["tilt_deg"])
    return p_best


def build_raw_view(
    color_bgr: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    q6: Optional[Sequence[float]],
    T_hand_eye: Optional[np.ndarray],
    cfg: dict[str, Any],
    *,
    T_cam2base_fallback: Optional[np.ndarray] = None,
    apply_comp: bool = True,
    robot_model: Optional[RobotModel] = None,
    label: str = "view",
    dq_capture_deg: float = 0.0,
    wall_ts: Optional[float] = None,
    fg_min_height_m: float = 0.012,
    depth_stride: Optional[int] = None,
    mesh_stride: Optional[int] = None,
    joint_offset_rad: Optional[np.ndarray] = None,
    crop_fg_to_workspace: bool = True,
) -> CapturedView:
    """Backproject a captured RGB-D frame with raw FK(q) * T_hand_eye (zero leveling)."""
    s3d_cfg = parse_scene_3d_config(cfg)
    h_img, w_img = depth_mm.shape[:2]
    d_stride = int(depth_stride) if depth_stride is not None else (1 if min(h_img, w_img) <= 300 else int(s3d_cfg.depth_stride))
    m_stride = int(mesh_stride) if mesh_stride is not None else (max(1, d_stride) if min(h_img, w_img) <= 300 else int(s3d_cfg.mesh_stride))
    d_stride = max(1, d_stride)
    m_stride = max(d_stride, m_stride)

    q_arr: Optional[np.ndarray] = None
    q_fk: Optional[np.ndarray] = None
    T_tcp: Optional[np.ndarray] = None
    if q6 is not None:
        q_arr = np.asarray(q6, dtype=np.float64).reshape(-1)[:6].copy()
        q_fk = q_arr
        if joint_offset_rad is not None:
            q_fk = apply_vision_joint_offset(q_arr, np.degrees(np.asarray(joint_offset_rad, dtype=np.float64).reshape(6)))
        T_tcp = compute_fk_tcp(q_fk, robot_model=robot_model)

    if T_tcp is not None and T_hand_eye is not None:
        T_he = np.asarray(T_hand_eye, dtype=np.float64)
        if apply_comp:
            T_raw = compose_cam_to_base_transform(T_tcp, T_he, cfg)
        else:
            T_raw = T_tcp @ T_he
    elif T_cam2base_fallback is not None:
        T_he = None if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64)
        T_raw = np.asarray(T_cam2base_fallback, dtype=np.float64).copy()
    else:
        raise ValueError("build_raw_view requires (q6 + T_hand_eye) or T_cam2base_fallback")

    mm_s = np.asarray(depth_mm[::d_stride, ::d_stride], dtype=np.float32)
    bgr_s = np.asarray(color_bgr[::d_stride, ::d_stride], dtype=np.uint8)
    K_full = np.asarray(K, dtype=np.float64)
    K_s = _stride_K(K_full, d_stride)

    self_mask = SelfMaskTracker(rows=2).compute(
        mm_s,
        enabled=bool(s3d_cfg.self_mask_enabled),
        max_z_m=float(s3d_cfg.self_mask_max_z_m),
        dilate_px=int(s3d_cfg.self_mask_dilate_px),
        bottom_frac=float(s3d_cfg.gripper_mask_bottom_frac),
    )
    lo_mm = float(s3d_cfg.min_depth_m) * 1000.0
    hi_mm = float(s3d_cfg.max_depth_m) * 1000.0
    valid = np.isfinite(mm_s) & (mm_s > lo_mm) & (mm_s < hi_mm) & (~self_mask)
    if np.any(valid):
        drop = neighbor_support_filter(
            mm_s, valid,
            tol_mm=float(s3d_cfg.neighbor_tol_mm),
            rel_tol=float(s3d_cfg.neighbor_rel_tol),
            min_count=int(s3d_cfg.neighbor_min_count),
        )
        valid &= ~drop

    plane_raw = _fit_raw_table_plane(mm_s, valid, K_s, T_raw, s3d_cfg)

    vs, us = np.nonzero(valid)
    if len(us) > 0:
        z_m = mm_s[vs, us].astype(np.float64) * 0.001
        pts_w = backproject_pixels(vs, us, z_m, K_s, T_raw)
        rgb_w = bgr_s[vs, us][:, ::-1].astype(np.float32) * (1.0 / 255.0)
        r_xy = np.hypot(pts_w[:, 0], pts_w[:, 1])
        in_box = (r_xy <= 1.25) & (pts_w[:, 2] >= -0.25) & (pts_w[:, 2] <= 0.65)
        pts_all = pts_w[in_box]
        rgb_all = rgb_w[in_box]
    else:
        pts_all = np.zeros((0, 3), dtype=np.float64)
        rgb_all = np.zeros((0, 3), dtype=np.float32)

    if len(pts_all) > 0 and plane_raw is not None:
        pn = np.asarray(plane_raw["n"], dtype=np.float64)
        pd = float(plane_raw["d"])
        h_all = (pts_all @ pn + pd).astype(np.float32)
    else:
        h_all = pts_all[:, 2].astype(np.float32) if len(pts_all) > 0 else np.zeros((0,), dtype=np.float32)

    fg_mask = (h_all >= float(fg_min_height_m)) & (h_all <= 0.35)
    if crop_fg_to_workspace and len(pts_all) > 0:
        wx0, wx1 = float(s3d_cfg.workspace_x_m[0]), float(s3d_cfg.workspace_x_m[1])
        wy0, wy1 = float(s3d_cfg.workspace_y_m[0]), float(s3d_cfg.workspace_y_m[1])
        fg_mask &= (
            (pts_all[:, 0] >= wx0) & (pts_all[:, 0] <= wx1)
            & (pts_all[:, 1] >= wy0) & (pts_all[:, 1] <= wy1)
        )
    pts_fg = pts_all[fg_mask]
    rgb_fg = rgb_all[fg_mask]

    mesh_cfg = Scene3DConfig(
        depth_stride=d_stride,
        mesh_stride=m_stride,
        min_depth_m=float(s3d_cfg.min_depth_m),
        max_depth_m=float(s3d_cfg.max_depth_m),
        mesh_tear_mm=float(s3d_cfg.mesh_tear_mm),
        mesh_tear_rel=float(s3d_cfg.mesh_tear_rel),
        workspace_x_m=(-1.15, 1.15),
        workspace_y_m=(-1.15, 1.15),
        workspace_z_m=(-0.20, 0.55),
        camera_box_size_m=s3d_cfg.camera_box_size_m,
        camera_box_offset_m=s3d_cfg.camera_box_offset_m,
    )
    edge_fn = lambda mm_arr, val_arr: val_arr & ~neighbor_support_filter(  # noqa: E731
        mm_arr, val_arr,
        tol_mm=float(s3d_cfg.neighbor_tol_mm),
        rel_tol=float(s3d_cfg.neighbor_rel_tol),
        min_count=int(s3d_cfg.neighbor_min_count),
    )
    mesh_verts, mesh_tris, _ = build_rgbd_surface_mesh(
        bgr_s, mm_s, K_s, T_raw, mesh_cfg,
        self_mask=self_mask, valid_mask=valid,
        edge_filter_fn=edge_fn, eff_min_h_m=float(fg_min_height_m),
    )
    rm = robot_model or _get_robot_model()
    robot_vis = build_robot_visual_state(
        q_fk if q_fk is not None else q_arr,
        T_he, T_raw, K_full, (int(h_img), int(w_img)),
        mesh_cfg, robot_model=rm, T_level=None,
    )

    return CapturedView(
        label=label,
        color_bgr=np.asarray(color_bgr, dtype=np.uint8),
        depth_mm=np.asarray(depth_mm, dtype=np.uint16),
        K=K_full, q6=q_arr, T_tcp=T_tcp, T_hand_eye=T_he,
        T_cam2base_raw=T_raw, dq_capture_deg=float(dq_capture_deg),
        wall_ts=float(time.time() if wall_ts is None else wall_ts),
        pts_all=pts_all, rgb_all=rgb_all, h_all=h_all,
        pts_fg=pts_fg, rgb_fg=rgb_fg, plane_raw=plane_raw,
        mesh_verts=mesh_verts, mesh_tris=mesh_tris, robot_vis=robot_vis,
    )


def _uniform_downsample(pts: np.ndarray, max_n: int) -> np.ndarray:
    if len(pts) <= max_n or max_n <= 0:
        return pts
    idx = np.linspace(0, len(pts) - 1, max_n, dtype=np.int64)
    return pts[idx]


def _symmetric_nn_stats(
    pts1: np.ndarray,
    pts2: np.ndarray,
    *,
    max_pts: int = 8000,
    max_dist_m: float = 0.050,
    use_cpp: bool = False,
) -> dict[str, Any]:
    """Mutual nearest-neighbor 3D/XY/Z residuals within max_dist_m."""
    p1 = _uniform_downsample(np.asarray(pts1, dtype=np.float64), max_pts)
    p2 = _uniform_downsample(np.asarray(pts2, dtype=np.float64), max_pts)
    if len(p1) < 20 or len(p2) < 20:
        return {"n_overlap": 0}
    if use_cpp:
        from cpp_core import require_cpp_geometry_3d  # noqa: PLC0415

        cc = require_cpp_geometry_3d()
        out = cc.symmetric_nn_stats_core(
            np.ascontiguousarray(p1, dtype=np.float64),
            np.ascontiguousarray(p2, dtype=np.float64),
            int(max_pts),
            float(max_dist_m),
        )
        return dict(out)

    t1 = cKDTree(p1)
    t2 = cKDTree(p2)
    d12, i12 = t2.query(p1, distance_upper_bound=float(max_dist_m))
    d21, i21 = t1.query(p2, distance_upper_bound=float(max_dist_m))

    m12 = np.isfinite(d12) & (i12 < len(p2))
    m21 = np.isfinite(d21) & (i21 < len(p1))
    if int(np.count_nonzero(m12)) < 20 or int(np.count_nonzero(m21)) < 20:
        return {"n_overlap": int(min(np.count_nonzero(m12), np.count_nonzero(m21)))}

    v12 = p2[i12[m12]] - p1[m12]
    v21 = p1[i21[m21]] - p2[m21]
    vecs = np.vstack([v12, v21])
    d3 = np.linalg.norm(vecs, axis=1) * 1000.0
    dxy = np.hypot(vecs[:, 0], vecs[:, 1]) * 1000.0
    dz = np.abs(vecs[:, 2]) * 1000.0
    return {
        "n_overlap": int(min(np.count_nonzero(m12), np.count_nonzero(m21))),
        "median_3d_mm": float(np.median(d3)),
        "p90_3d_mm": float(np.percentile(d3, 90)),
        "rms_3d_mm": float(np.sqrt(np.mean(d3 * d3))),
        "median_xy_mm": float(np.median(dxy)),
        "p90_xy_mm": float(np.percentile(dxy, 90)),
        "median_z_mm": float(np.median(dz)),
        "p90_z_mm": float(np.percentile(dz, 90)),
    }


def _estimate_trimmed_shift_mm(
    pts1: np.ndarray,
    pts2: np.ndarray,
    *,
    max_pts: int = 6000,
    max_dist_m: float = 0.045,
    iters: int = 15,
    use_cpp: bool = False,
) -> Optional[dict[str, Any]]:
    """Trimmed translation ICP estimating shift needed on View 2 to align View 1."""
    p1 = _uniform_downsample(np.asarray(pts1, dtype=np.float64), max_pts)
    p2 = _uniform_downsample(np.asarray(pts2, dtype=np.float64), max_pts)
    if len(p1) < 40 or len(p2) < 40:
        return None
    if use_cpp:
        from cpp_core import require_cpp_geometry_3d  # noqa: PLC0415

        out = require_cpp_geometry_3d().trimmed_icp_rigid(
            np.ascontiguousarray(p1), np.ascontiguousarray(p2),
            [float(max_dist_m)], max_iters=int(iters),
            bidirectional=False, step_mode="median",
            trim_pct=80.0, trim_floor_m=1e-4, min_pairs=30,
            eps_m=1e-5, translation_only=True,
        )
        shift_r = np.asarray(out["shift_xyz_m"], dtype=np.float64)
        post_m = out["post_median_3d_m"]
        return {
            "shift_xyz_mm": [round(float(v * 1000.0), 2) for v in shift_r],
            "shift_norm_mm": round(float(np.linalg.norm(shift_r) * 1000.0), 2),
            "post_median_3d_mm": round(float(post_m) * 1000.0, 2) if post_m is not None else None,
        }
    tree1 = cKDTree(p1)
    shift = np.zeros(3, dtype=np.float64)
    for _ in range(iters):
        d, idx = tree1.query(p2 + shift, distance_upper_bound=float(max_dist_m))
        m = np.isfinite(d) & (idx < len(p1))
        if int(np.count_nonzero(m)) < 30:
            break
        dists = d[m]
        keep_thr = float(np.percentile(dists, 80))
        km = m & (d <= max(keep_thr, 1e-4))
        diffs = p1[idx[km]] - (p2[km] + shift)
        step = np.median(diffs, axis=0)
        shift += step
        if float(np.linalg.norm(step)) < 1e-5:
            break
    d_post, idx_post = tree1.query(p2 + shift, distance_upper_bound=float(max_dist_m))
    m_post = np.isfinite(d_post) & (idx_post < len(p1))
    post_med_mm = float(np.median(d_post[m_post]) * 1000.0) if np.any(m_post) else None
    return {
        "shift_xyz_mm": [round(float(v * 1000.0), 2) for v in shift],
        "shift_norm_mm": round(float(np.linalg.norm(shift) * 1000.0), 2),
        "post_median_3d_mm": round(post_med_mm, 2) if post_med_mm is not None else None,
    }


def _plane_z_at(
    plane: Optional[dict[str, Any]], x: float, y: float, *, min_nz: float = 1e-6,
) -> Optional[float]:
    if plane is None:
        return None
    if abs(float(plane["n"][2])) < min_nz:
        return None
    return float(plane_height_at(plane, float(x), float(y)))


def evaluate_two_view_overlap(
    view1: CapturedView,
    view2: CapturedView,
    *,
    workspace_xy: Optional[tuple[tuple[float, float], tuple[float, float]]] = None,
    cpp_backend: bool = False,
) -> dict[str, Any]:
    """Compute quantitative static alignment diagnostics & clear pass/warn/fail verdict."""
    T1 = view1.T_cam2base_raw
    T2 = view2.T_cam2base_raw
    cam_baseline_mm = float(np.linalg.norm(T2[:3, 3] - T1[:3, 3]) * 1000.0)
    R_rel = T1[:3, :3].T @ T2[:3, :3]
    cos_ang = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    cam_rot_diff_deg = float(math.degrees(math.acos(cos_ang)))
    j1_diff_deg = None
    if view1.q6 is not None and view2.q6 is not None:
        j1_diff_deg = float(abs(math.degrees(float(view2.q6[0] - view1.q6[0]))))

    warnings_list: list[str] = []
    if cam_rot_diff_deg < 8.0 and cam_baseline_mm < 40.0:
        warnings_list.append("两视角差异偏小 (<8° / <40mm)，建议将 J1 再多转 25°~45° 后重拍")
    if max(view1.dq_capture_deg, view2.dq_capture_deg) > 0.10:
        warnings_list.append(
            f"抓拍瞬间关节仍有微动 (dq={max(view1.dq_capture_deg, view2.dq_capture_deg):.2f}°)"
        )

    plane_angle_deg: Optional[float] = None
    table_z_diff_mm: Optional[float] = None
    table_z_max_diff_mm: Optional[float] = None
    overlap_center_xy = (0.45, -0.15)
    lo_xy = hi_xy = None
    if len(view1.pts_all) > 0 and len(view2.pts_all) > 0:
        lo_xy = np.maximum(view1.pts_all[:, :2].min(axis=0), view2.pts_all[:, :2].min(axis=0))
        hi_xy = np.minimum(view1.pts_all[:, :2].max(axis=0), view2.pts_all[:, :2].max(axis=0))
        if workspace_xy is not None:
            ws_lo = np.asarray([workspace_xy[0][0], workspace_xy[1][0]], dtype=np.float64)
            ws_hi = np.asarray([workspace_xy[0][1], workspace_xy[1][1]], dtype=np.float64)
            lo_ws = np.maximum(lo_xy, ws_lo)
            hi_ws = np.minimum(hi_xy, ws_hi)
            if np.all(hi_ws - lo_ws > 0.05):
                lo_xy, hi_xy = lo_ws, hi_ws
        if np.all(hi_xy > lo_xy):
            c_xy = 0.5 * (lo_xy + hi_xy)
            overlap_center_xy = (float(c_xy[0]), float(c_xy[1]))
    if view1.plane_raw is not None and view2.plane_raw is not None:
        n1 = np.asarray(view1.plane_raw["n"], dtype=np.float64)
        n2 = np.asarray(view2.plane_raw["n"], dtype=np.float64)
        den = float(np.linalg.norm(n1) * np.linalg.norm(n2))
        if den > 1e-9:
            plane_angle_deg = float(math.degrees(math.acos(float(np.clip(abs(float(n1 @ n2)) / den, -1.0, 1.0)))))
        z1_c = _plane_z_at(view1.plane_raw, overlap_center_xy[0], overlap_center_xy[1])
        z2_c = _plane_z_at(view2.plane_raw, overlap_center_xy[0], overlap_center_xy[1])
        if z1_c is not None and z2_c is not None:
            table_z_diff_mm = float(abs(z1_c - z2_c) * 1000.0)
        if lo_xy is not None and hi_xy is not None:
            if np.all(hi_xy > lo_xy + 0.05):
                xs = np.linspace(float(lo_xy[0]) + 0.02, float(hi_xy[0]) - 0.02, 5)
                ys = np.linspace(float(lo_xy[1]) + 0.02, float(hi_xy[1]) - 0.02, 5)
                diffs = []
                for gx in xs:
                    for gy in ys:
                        za = _plane_z_at(view1.plane_raw, float(gx), float(gy))
                        zb = _plane_z_at(view2.plane_raw, float(gx), float(gy))
                        if za is not None and zb is not None:
                            diffs.append(abs(za - zb) * 1000.0)
                if diffs:
                    table_z_max_diff_mm = float(max(diffs))

    fg_stats = _symmetric_nn_stats(view1.pts_fg, view2.pts_fg, use_cpp=cpp_backend)
    scene_stats = _symmetric_nn_stats(view1.pts_all, view2.pts_all, use_cpp=cpp_backend)
    icp_est = None
    if fg_stats.get("n_overlap", 0) >= 60:
        icp_est = _estimate_trimmed_shift_mm(view1.pts_fg, view2.pts_fg, use_cpp=cpp_backend)

    has_fg = int(fg_stats.get("n_overlap", 0)) >= 80
    if not has_fg:
        warnings_list.append("重叠区前景物体点过少 (<80)，请确保两视角都能看到同一个桌面方块/水杯以充分检查 XY 重影")

    verdict_code = "TABLE_ONLY"
    verdict_title = "仅测到桌面 (缺少共同前景物体)"
    verdict_detail = "请在两视角共同视野内放 1~2 个明显物体后重拍，以同步检验水平 XY 与垂直 Z 重合度。"

    if has_fg:
        fg_med = float(fg_stats["median_3d_mm"])
        icp_norm = float(icp_est["shift_norm_mm"]) if icp_est is not None else fg_med
        ang = float(plane_angle_deg) if plane_angle_deg is not None else 0.0
        z_max = float(table_z_max_diff_mm) if table_z_max_diff_mm is not None else 0.0

        if fg_med <= 5.0 and icp_norm <= 5.0 and ang <= 0.8 and z_max <= 6.0:
            verdict_code = "PASS"
            verdict_title = "红青严丝合缝 (静态手眼一致)"
            verdict_detail = (
                f"前景中位错位 {fg_med:.1f} mm / ICP 偏移 {icp_norm:.1f} mm / 桌面法向差 {ang:.2f}°；"
                "静止状态下未发现静态标定偏差，161705 的 1.6° 波动主要来自动态时间差。"
            )
        elif fg_med > 8.0 or icp_norm > 8.0 or ang > 1.5 or z_max > 10.0:
            verdict_code = "FAIL"
            verdict_title = "存在明显重影/静态错位"
            verdict_detail = (
                f"前景中位错位 {fg_med:.1f} mm / ICP 偏移 {icp_norm:.1f} mm / 桌面法向差 {ang:.2f}° / "
                f"桌面最大高差 {z_max:.1f} mm，说明静止坐标链 (T_hand_eye 或关节零点) 存在偏差，建议复核手眼标定。"
            )
        else:
            verdict_code = "WARN"
            verdict_title = "存在轻微偏差 (介于 5~8 mm 边界)"
            verdict_detail = (
                f"前景中位错位 {fg_med:.1f} mm / ICP 偏移 {icp_norm:.1f} mm / 桌面法向差 {ang:.2f}°；"
                "建议换更大夹角或确认双视角无遮挡再复测一次。"
            )
    elif plane_angle_deg is not None and table_z_max_diff_mm is not None:
        if plane_angle_deg > 1.5 or table_z_max_diff_mm > 10.0:
            verdict_code = "FAIL"
            verdict_title = "桌面平面明显分叉 (重影警告)"
            verdict_detail = (
                f"两视角原始桌面法向差 {plane_angle_deg:.2f}°、重叠区最大高差 {table_z_max_diff_mm:.1f} mm，"
                "即使未放物体也已发现静态外参/零点倾斜偏差。"
            )

    def _plane_summary(v: CapturedView) -> Optional[dict[str, Any]]:
        if v.plane_raw is None:
            return None
        return {
            "raw_tilt_deg": round(float(v.plane_raw["tilt_deg"]), 3),
            "resid_sigma_mm": round(float(v.plane_raw.get("resid_sigma_mm", 0.0)), 2),
            "n_inliers": int(v.plane_raw.get("n_inliers", 0)),
            "n": [round(float(x), 5) for x in v.plane_raw["n"]],
            "d": round(float(v.plane_raw["d"]), 5),
        }

    return {
        "verdict_code": verdict_code,
        "verdict_title": verdict_title,
        "verdict_detail": verdict_detail,
        "warnings": warnings_list,
        "pose_diff": {
            "j1_diff_deg": round(j1_diff_deg, 2) if j1_diff_deg is not None else None,
            "cam_baseline_mm": round(cam_baseline_mm, 1),
            "cam_rot_diff_deg": round(cam_rot_diff_deg, 2),
        },
        "view1": {
            "q6_deg": [round(float(math.degrees(a)), 2) for a in view1.q6] if view1.q6 is not None else None,
            "dq_capture_deg": round(float(view1.dq_capture_deg), 4),
            "n_pts_all": int(len(view1.pts_all)),
            "n_pts_fg": int(len(view1.pts_fg)),
            "cam_xyz_m": [round(float(x), 4) for x in view1.T_cam2base_raw[:3, 3]],
            "plane_raw": _plane_summary(view1),
        },
        "view2": {
            "q6_deg": [round(float(math.degrees(a)), 2) for a in view2.q6] if view2.q6 is not None else None,
            "dq_capture_deg": round(float(view2.dq_capture_deg), 4),
            "n_pts_all": int(len(view2.pts_all)),
            "n_pts_fg": int(len(view2.pts_fg)),
            "cam_xyz_m": [round(float(x), 4) for x in view2.T_cam2base_raw[:3, 3]],
            "plane_raw": _plane_summary(view2),
        },
        "plane_consistency": {
            "normal_angle_deg": round(plane_angle_deg, 3) if plane_angle_deg is not None else None,
            "table_z_diff_center_mm": round(table_z_diff_mm, 2) if table_z_diff_mm is not None else None,
            "table_z_max_diff_mm": round(table_z_max_diff_mm, 2) if table_z_max_diff_mm is not None else None,
        },
        "foreground_overlap": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in fg_stats.items()},
        "scene_overlap": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in scene_stats.items()},
        "icp_shift": icp_est,
    }


def render_overlap_png(
    view1: CapturedView,
    view2: CapturedView,
    report: dict[str, Any],
    out_path: Path,
) -> Path:
    """Render a crisp additive Red+Cyan->White top/side diagnostic PNG."""
    W, H = 1360, 720
    panel_w, panel_h = 640, 580
    header_h = 96
    canvas = np.full((H, W, 3), (14, 18, 26), dtype=np.uint8)

    use_fg = len(view1.pts_fg) >= 40 and len(view2.pts_fg) >= 40
    focus_pts = (
        np.vstack([view1.pts_fg, view2.pts_fg])
        if use_fg
        else np.vstack([p for p in (view1.pts_all, view2.pts_all) if len(p) > 0])
    )
    if len(focus_pts) == 0:
        focus_pts = np.array([[0.42, -0.10, 0.02]], dtype=np.float64)

    x_lo, x_hi = np.percentile(focus_pts[:, 0], [2, 98])
    y_lo, y_hi = np.percentile(focus_pts[:, 1], [2, 98])
    cx, cy = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
    half_xy = max(0.18, 0.5 * max(x_hi - x_lo, y_hi - y_lo) + 0.06)

    def _proj_top(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = ((-pts[:, 1] - (-cy - half_xy)) / (2.0 * half_xy)) * (panel_w - 40) + 20
        v = ((cx + half_xy - pts[:, 0]) / (2.0 * half_xy)) * (panel_h - 40) + 20
        return np.rint(u).astype(np.int32), np.rint(v).astype(np.int32)

    b_xy = view2.T_cam2base_raw[:2, 3] - view1.T_cam2base_raw[:2, 3]
    bn = float(np.linalg.norm(b_xy))
    u_axis = (b_xy / bn) if bn > 1e-4 else np.array([0.0, 1.0], dtype=np.float64)
    u_vals_f = focus_pts[:, :2] @ u_axis
    u_lo, u_hi = np.percentile(u_vals_f, [2, 98])
    cu = 0.5 * (u_lo + u_hi)
    all_pts_comb = np.vstack([p for p in (view1.pts_all, view2.pts_all) if len(p) > 0])
    if len(all_pts_comb) > 0:
        u_all = all_pts_comb[:, :2] @ u_axis
        u_lo_a, u_hi_a = np.percentile(u_all, [3, 97])
        half_u = max(0.24, 0.5 * (u_hi_a - u_lo_a) + 0.04)
        cu = 0.5 * (u_lo_a + u_hi_a)
    else:
        half_u = 0.28
    z_lo, z_hi = -0.06, 0.24

    def _proj_side(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uu = pts[:, :2] @ u_axis
        px = ((uu - (cu - half_u)) / (2.0 * half_u)) * (panel_w - 40) + 20
        py = ((z_hi - pts[:, 2]) / (z_hi - z_lo)) * (panel_h - 40) + 20
        return np.rint(px).astype(np.int32), np.rint(py).astype(np.int32)

    def _draw_additive_panel(
        pts1_bg: np.ndarray, pts2_bg: np.ndarray,
        pts1_fg: np.ndarray, pts2_fg: np.ndarray,
        proj_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
        *, draw_z0_line: bool = False, title: str = "",
    ) -> np.ndarray:
        pan = np.full((panel_h, panel_w, 3), (12, 16, 24), dtype=np.uint8)
        step_px = max(12, int(round(0.05 / (2.0 * half_xy) * (panel_w - 40)))) if not draw_z0_line else 50
        for gx in range(20, panel_w - 19, step_px):
            cv2.line(pan, (gx, 20), (gx, panel_h - 20), (26, 34, 48), 1)
        for gy in range(20, panel_h - 19, step_px):
            cv2.line(pan, (20, gy), (panel_w - 20, gy), (26, 34, 48), 1)
        if draw_z0_line:
            _, z0_y = proj_fn(np.array([[cu * u_axis[0], cu * u_axis[1], 0.0]]))
            zy = int(z0_y[0])
            if 20 <= zy <= panel_h - 20:
                cv2.line(pan, (20, zy), (panel_w - 20, zy), (65, 85, 110), 1)
                cv2.putText(pan, "Z=0", (24, max(16, zy - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 145, 175), 1)

        r_buf = np.zeros((panel_h, panel_w), dtype=np.uint16)
        c_buf = np.zeros((panel_h, panel_w), dtype=np.uint16)

        def _splat(buf: np.ndarray, pts: np.ndarray, weight: int, radius: int) -> None:
            if len(pts) == 0:
                return
            ux, vy = proj_fn(pts)
            ok = (ux >= 2) & (ux < panel_w - 2) & (vy >= 2) & (vy < panel_h - 2)
            ux, vy = ux[ok], vy[ok]
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if radius > 0 and dx * dx + dy * dy > radius * radius:
                        continue
                    np.maximum.at(buf, (vy + dy, ux + dx), weight)

        _splat(r_buf, pts1_bg, 115, 0)
        _splat(c_buf, pts2_bg, 115, 0)
        _splat(r_buf, pts1_fg, 255, 1)
        _splat(c_buf, pts2_fg, 255, 1)

        out = pan.astype(np.int32)
        out[:, :, 2] += r_buf.astype(np.int32)
        out[:, :, 1] += c_buf.astype(np.int32)
        out[:, :, 0] += c_buf.astype(np.int32)
        res = np.clip(out, 0, 255).astype(np.uint8)
        cv2.rectangle(res, (19, 19), (panel_w - 20, panel_h - 20), (45, 62, 85), 1)
        cv2.putText(res, title, (26, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 232, 245), 1, cv2.LINE_AA)
        return res

    bg1 = view1.pts_all[view1.h_all < 0.012] if len(view1.pts_all) else np.zeros((0, 3))
    bg2 = view2.pts_all[view2.h_all < 0.012] if len(view2.pts_all) else np.zeros((0, 3))
    p_top = _draw_additive_panel(
        bg1, bg2, view1.pts_fg, view2.pts_fg, _proj_top,
        draw_z0_line=False,
        title=f"TOP XY (span {2.0*half_xy*1000:.0f}mm) | RED=V1  CYAN=V2  WHITE=Overlap",
    )
    sb_px = max(10, int(round(0.05 / (2.0 * half_xy) * (panel_w - 40))))
    cv2.line(p_top, (30, panel_h - 32), (30 + sb_px, panel_h - 32), (240, 240, 240), 2)
    cv2.putText(p_top, "50 mm", (30, panel_h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)

    p_side = _draw_additive_panel(
        bg1, bg2, view1.pts_fg, view2.pts_fg, _proj_side,
        draw_z0_line=True,
        title="SIDE VIEW along baseline (Table tilt & Z alignment)",
    )

    y_off = header_h
    canvas[y_off : y_off + panel_h, 24 : 24 + panel_w] = p_top
    canvas[y_off : y_off + panel_h, 40 + panel_w : 40 + 2 * panel_w] = p_side

    code = str(report.get("verdict_code", ""))
    hdr_col = (34, 197, 94) if code == "PASS" else ((11, 158, 245) if code in ("WARN", "TABLE_ONLY") else (68, 68, 239))
    fg = report.get("foreground_overlap") or {}
    pl = report.get("plane_consistency") or {}
    pd = report.get("pose_diff") or {}
    icp = report.get("icp_shift") or {}
    line1 = f"STATIC TWO-VIEW RAW FK*T_hand_eye OVERLAP CHECK   [{code}]"
    line2 = (
        f"Pose diff: dJ1={pd.get('j1_diff_deg')} deg, baseline={pd.get('cam_baseline_mm')} mm | "
        f"Plane dAng={pl.get('normal_angle_deg')} deg, dZ_max={pl.get('table_z_max_diff_mm')} mm"
    )
    line3 = (
        f"Foreground overlap (n={fg.get('n_overlap', 0)}): med3D={fg.get('median_3d_mm')} mm, "
        f"medXY={fg.get('median_xy_mm')} mm, medZ={fg.get('median_z_mm')} mm | "
        f"ICP shift={icp.get('shift_xyz_mm')} (|{icp.get('shift_norm_mm')}| mm)"
    )
    cv2.putText(canvas, line1, (26, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, hdr_col, 2, cv2.LINE_AA)
    cv2.putText(canvas, line2, (26, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (205, 220, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, line3, (26, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (205, 220, 235), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def _pack_pt7(view: Optional[CapturedView], max_pts: int = 45000) -> bytes:
    if view is None or len(view.pts_all) == 0:
        return b""
    idx = np.arange(len(view.pts_all))
    if len(idx) > max_pts:
        idx = np.linspace(0, len(idx) - 1, max_pts, dtype=np.int64)
    arr = np.empty((len(idx), 7), dtype=PT7_DTYPE)
    arr[:, :3] = view.pts_all[idx].astype(np.float32)
    arr[:, 3:6] = view.rgb_all[idx].astype(np.float32)
    arr[:, 6] = view.h_all[idx].astype(np.float32)
    return arr.tobytes()


def pack_views_binary(
    seq: int,
    view1: Optional[CapturedView],
    view2: Optional[CapturedView],
) -> bytes:
    """Pack both views' points + surface meshes into compact TVO1 binary packet."""
    p1 = _pack_pt7(view1)
    p2 = _pack_pt7(view2)
    n_p1 = len(p1) // 28
    n_p2 = len(p2) // 28
    mv1 = view1.mesh_verts if view1 is not None else np.zeros((0,), dtype=MESH_VERT_DTYPE)
    mt1 = view1.mesh_tris if view1 is not None else np.zeros((0, 3), dtype="<u4")
    mv2 = view2.mesh_verts if view2 is not None else np.zeros((0,), dtype=MESH_VERT_DTYPE)
    mt2 = view2.mesh_tris if view2 is not None else np.zeros((0, 3), dtype="<u4")
    hdr = OVERLAP_HEADER_STRUCT.pack(
        OVERLAP_BIN_MAGIC,
        int(seq) & 0xFFFFFFFF,
        n_p1, n_p2,
        int(len(mv1)), int(mt1.size), int(len(mv2)),
    )
    extra = struct.pack("<I", int(mt2.size))
    return (
        hdr + extra + p1 + p2
        + mv1.tobytes() + mt1.astype("<u4", copy=False).tobytes()
        + mv2.tobytes() + mt2.astype("<u4", copy=False).tobytes()
    )


def _save_view_npz(view: CapturedView, path: Path) -> None:
    np.savez_compressed(
        str(path),
        color_bgr=view.color_bgr,
        depth_mm=view.depth_mm,
        K=view.K,
        q6=(view.q6 if view.q6 is not None else np.array([], dtype=np.float64)),
        T_tcp=(view.T_tcp if view.T_tcp is not None else np.array([], dtype=np.float64)),
        T_hand_eye=(view.T_hand_eye if view.T_hand_eye is not None else np.array([], dtype=np.float64)),
        T_cam2base_raw=view.T_cam2base_raw,
        dq_capture_deg=np.array([view.dq_capture_deg], dtype=np.float64),
        wall_ts=np.array([view.wall_ts], dtype=np.float64),
    )


def save_overlap_session(
    view1: CapturedView,
    view2: CapturedView,
    report: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Save raw views, numeric report, and top/side overlap PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_view_npz(view1, out_dir / "view1.npz")
    _save_view_npz(view2, out_dir / "view2.npz")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    render_overlap_png(view1, view2, report, out_dir / "overlap_top_side.png")
    return out_dir


def _load_view_input(
    path: Path,
    cfg: dict[str, Any],
    T_hand_eye_override: Optional[np.ndarray],
    *,
    apply_comp: bool,
    label: str,
    robot_model: Optional[RobotModel],
    joint_offset_rad: Optional[np.ndarray] = None,
    crop_fg_to_workspace: bool = True,
) -> CapturedView:
    """Load either a saved view*.npz OR a Log/stop/<stamp>/ snapshot directory."""
    if path.is_file() and path.suffix == ".npz":
        d = np.load(str(path), allow_pickle=False)
        q6 = np.asarray(d["q6"], dtype=np.float64)
        q6_use = q6[:6] if q6.size >= 6 else None
        T_he_saved = np.asarray(d["T_hand_eye"], dtype=np.float64) if d["T_hand_eye"].size == 16 else None
        T_he = T_hand_eye_override if T_hand_eye_override is not None else T_he_saved
        T_fb = np.asarray(d["T_cam2base_raw"], dtype=np.float64) if d["T_cam2base_raw"].size == 16 else None
        dq = float(d["dq_capture_deg"][0]) if "dq_capture_deg" in d and d["dq_capture_deg"].size > 0 else 0.0
        ts = float(d["wall_ts"][0]) if "wall_ts" in d and d["wall_ts"].size > 0 else None
        return build_raw_view(
            d["color_bgr"], d["depth_mm"], d["K"], q6_use, T_he, cfg,
            T_cam2base_fallback=T_fb, apply_comp=apply_comp,
            robot_model=robot_model, label=label, dq_capture_deg=dq, wall_ts=ts,
            joint_offset_rad=joint_offset_rad,
            crop_fg_to_workspace=crop_fg_to_workspace,
        )

    info_path = path / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Expected .npz or snapshot dir with info.json: {path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    depth_mm = cv2.imread(str(path / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
    color_bgr = cv2.imread(str(path / "snapshot.png"), cv2.IMREAD_COLOR)
    if depth_mm is None or color_bgr is None:
        raise FileNotFoundError(f"Missing depth_mm.png or snapshot.png in {path}")
    K = np.asarray(info["K"], dtype=np.float64)
    T_he = T_hand_eye_override
    if T_he is None and info.get("T_hand_eye") is not None:
        T_he = np.asarray(info["T_hand_eye"], dtype=np.float64)
    q6_use = None
    ro = info.get("ready_observation")
    if isinstance(ro, dict) and ro.get("q_deg") is not None:
        arr = np.deg2rad(np.asarray(ro["q_deg"], dtype=np.float64).reshape(-1))
        if arr.size >= 6:
            q6_use = arr[:6]
    T_fb = np.asarray(info["T_cam2base"], dtype=np.float64) if info.get("T_cam2base") is not None else None
    return build_raw_view(
        color_bgr, depth_mm, K, q6_use, T_he, cfg,
        T_cam2base_fallback=T_fb, apply_comp=apply_comp,
        robot_model=robot_model, label=label, dq_capture_deg=0.0,
        joint_offset_rad=joint_offset_rad,
        crop_fg_to_workspace=crop_fg_to_workspace,
    )


def _parse_joint_offset_deg(text: str) -> np.ndarray:
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 6:
        raise ValueError(f"need 6 comma-separated deg values, got {text!r}")
    arr = np.array([float(p) for p in parts], dtype=np.float64)
    apply_vision_joint_offset(np.zeros(6), arr)
    return arr


def _config_joint_offset_deg(cfg: dict[str, Any]) -> Optional[np.ndarray]:
    raw = ((cfg.get("calibration") or {}).get("hand_eye_joint_offset_deg"))
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    apply_vision_joint_offset(np.zeros(6), arr)
    return arr


def _deg_array_to_rad(deg: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if deg is None:
        return None
    return np.radians(np.asarray(deg, dtype=np.float64).reshape(6))


def joint_offset_active(config: dict[str, Any]) -> bool:
    off = _config_joint_offset_deg(config)
    return off is not None and bool(np.any(np.abs(off) > 1e-12))


def _report_metrics_flat(rep: dict[str, Any]) -> dict[str, Any]:
    pc = rep.get("plane_consistency") or {}
    fg = rep.get("foreground_overlap") or {}
    sc = rep.get("scene_overlap") or {}
    icp = rep.get("icp_shift") or {}
    v1 = rep.get("view1") or {}
    v2 = rep.get("view2") or {}
    return {
        "verdict": rep.get("verdict_code"),
        "normal_angle_deg": pc.get("normal_angle_deg"),
        "table_z_diff_center_mm": pc.get("table_z_diff_center_mm"),
        "table_z_max_diff_mm": pc.get("table_z_max_diff_mm"),
        "raw_tilt_v1_deg": (v1.get("plane_raw") or {}).get("raw_tilt_deg"),
        "raw_tilt_v2_deg": (v2.get("plane_raw") or {}).get("raw_tilt_deg"),
        "fg_median_3d_mm": fg.get("median_3d_mm"),
        "fg_p90_3d_mm": fg.get("p90_3d_mm"),
        "scene_median_3d_mm": sc.get("median_3d_mm"),
        "icp_shift_norm_mm": icp.get("shift_norm_mm"),
    }


def _print_joint_offset_compare(
    rep_before: dict[str, Any],
    rep_after: dict[str, Any],
    offset_deg: np.ndarray,
    out_dir: Path,
) -> None:
    mb = _report_metrics_flat(rep_before)
    ma = _report_metrics_flat(rep_after)
    keys = [
        ("verdict", "结论"),
        ("normal_angle_deg", "桌面法向差 deg"),
        ("raw_tilt_v1_deg", "V1 raw_tilt deg"),
        ("raw_tilt_v2_deg", "V2 raw_tilt deg"),
        ("table_z_diff_center_mm", "桌面中心高差 mm"),
        ("table_z_max_diff_mm", "桌面最大高差 mm"),
        ("fg_median_3d_mm", "前景中位错位 mm"),
        ("fg_p90_3d_mm", "前景 P90 错位 mm"),
        ("scene_median_3d_mm", "全场景中位 mm"),
        ("icp_shift_norm_mm", "ICP 平移 mm"),
    ]
    print("\n================ 关节零偏软补偿对比 ================")
    print(f"offset_deg = [{', '.join(f'{v:+.3f}' for v in offset_deg)}]")
    print(f"{'指标':<22}{'补偿前':>12}{'补偿后':>12}")
    for key, label in keys:
        vb, va = mb.get(key), ma.get(key)
        fb = "n/a" if vb is None else (f"{vb:.3f}" if isinstance(vb, float) else str(vb))
        fa = "n/a" if va is None else (f"{va:.3f}" if isinstance(va, float) else str(va))
        print(f"{label:<22}{fb:>12}{fa:>12}")
    print(f"补偿后存档: {out_dir / 'report_joint_offset.json'} / {out_dir / 'overlap_joint_offset.png'}")
    print("====================================================\n")


def print_overlap_report(report: dict[str, Any], out_dir: Optional[Path] = None) -> None:
    pd = report["pose_diff"]
    pc = report["plane_consistency"]
    fg = report["foreground_overlap"]
    sc = report["scene_overlap"]
    icp = report.get("icp_shift") or {}
    v1 = report["view1"]
    v2 = report["view2"]
    print("\n================ 静止两视角原始 FK*HandEye 叠图体检 ================")
    print(f"结论 [{report['verdict_code']}]: {report['verdict_title']}")
    print(f"说明: {report['verdict_detail']}")
    print(f"视角差异: dJ1={pd.get('j1_diff_deg')}°  相机基线={pd.get('cam_baseline_mm')} mm  视角转角={pd.get('cam_rot_diff_deg')}°")
    t1 = (v1.get("plane_raw") or {}).get("raw_tilt_deg")
    t2 = (v2.get("plane_raw") or {}).get("raw_tilt_deg")
    print(f"视角 1 (红): raw_tilt={t1}°  抓拍抖动 dq={v1['dq_capture_deg']}°  前景点={v1['n_pts_fg']}")
    print(f"视角 2 (青): raw_tilt={t2}°  抓拍抖动 dq={v2['dq_capture_deg']}°  前景点={v2['n_pts_fg']}")
    print(
        f"桌面一致性: 法向夹角={pc.get('normal_angle_deg')}°  "
        f"中心高差={pc.get('table_z_diff_center_mm')} mm  重叠区最大高差={pc.get('table_z_max_diff_mm')} mm"
    )
    if fg.get("n_overlap", 0) > 0:
        print(
            f"前景物体重合 (n={fg['n_overlap']}): 3D中位={fg.get('median_3d_mm')} mm (P90={fg.get('p90_3d_mm')} mm) | "
            f"XY水平中位={fg.get('median_xy_mm')} mm | Z中位={fg.get('median_z_mm')} mm"
        )
    if icp:
        print(
            f"ICP 估计整体平移偏移 (V2->V1): dXYZ={icp.get('shift_xyz_mm')} mm "
            f"(|Δ|={icp.get('shift_norm_mm')} mm, 对齐后残差={icp.get('post_median_3d_mm')} mm)"
        )
    if sc.get("n_overlap", 0) > 0:
        print(f"全场景重合 (n={sc['n_overlap']}): 中位={sc.get('median_3d_mm')} mm (P90={sc.get('p90_3d_mm')} mm)")
    for w in report.get("warnings") or []:
        print(f"[WARN] {w}")
    if out_dir is not None:
        print(f"存档目录: {out_dir}")
        print(f"直观红青对比图: {out_dir / 'overlap_top_side.png'}")
    print("====================================================================\n")


def wait_until_still(
    read_q_fn: Callable[[], np.ndarray],
    *,
    window_s: float = 0.40,
    max_span_deg: float = 0.08,
    timeout_s: float = 3.0,
    abort_check: Optional[Callable[[], None]] = None,
) -> tuple[bool, float]:
    """Block until all 6 joints stay within max_span_deg over window_s."""
    hist: list[tuple[float, np.ndarray]] = []
    t_start = time.monotonic()
    last_span = 999.0
    while True:
        if abort_check is not None:
            abort_check()
        now = time.monotonic()
        q = np.asarray(read_q_fn(), dtype=np.float64)[:6]
        hist.append((now, q))
        hist = [(t, qi) for (t, qi) in hist if now - t <= window_s + 0.03]
        if len(hist) >= 4 and (hist[-1][0] - hist[0][0]) >= window_s * 0.85:
            qs = np.stack([qi for _, qi in hist], axis=0)
            span_deg = float(np.degrees(np.max(qs.max(axis=0) - qs.min(axis=0))))
            last_span = span_deg
            if span_deg <= max_span_deg:
                return True, span_deg
        if now - t_start >= timeout_s:
            return False, last_span
        time.sleep(0.02)


def capture_static_view(
    cam: Any,
    read_q_fn: Callable[[], np.ndarray],
    T_hand_eye: np.ndarray,
    cfg: dict[str, Any],
    *,
    label: str,
    drain_frames: int = 6,
    apply_comp: bool = True,
    robot_model: Optional[RobotModel] = None,
    abort_check: Optional[Callable[[], None]] = None,
    log: Callable[[str], None] = print,
    joint_offset_rad: Optional[np.ndarray] = None,
    crop_fg_to_workspace: bool = True,
) -> Optional[CapturedView]:
    """Wait for complete stillness, drain stale frames, bracket-read q & RGB-D."""
    log(f"[Capture {label}] 等待机械臂完全停稳...")
    still_ok, span_deg = wait_until_still(read_q_fn, abort_check=abort_check)
    if not still_ok:
        log(f"[Capture {label}][WARN] 未停稳 (窗口抖动 {span_deg:.2f}° > 0.08°)，请松手停稳后再试")
        return None

    read_cam_fn = getattr(cam, "get_latest_frame", None) or cam.get_frame
    for attempt in range(3):
        if abort_check is not None:
            abort_check()
        for _ in range(max(1, int(drain_frames))):
            cam.get_frame()
        q_before = np.asarray(read_q_fn(), dtype=np.float64)[:6]
        color_bgr, depth_mm = read_cam_fn()
        q_after = np.asarray(read_q_fn(), dtype=np.float64)[:6]
        if color_bgr is None or depth_mm is None:
            continue
        dq_deg = float(np.degrees(np.max(np.abs(q_after - q_before))))
        if dq_deg <= 0.08:
            q_mid = 0.5 * (q_before + q_after)
            view = build_raw_view(
                color_bgr, depth_mm, cam.K, q_mid, T_hand_eye, cfg,
                apply_comp=apply_comp, robot_model=robot_model, label=label,
                dq_capture_deg=dq_deg, joint_offset_rad=joint_offset_rad,
                crop_fg_to_workspace=crop_fg_to_workspace,
            )
            t_raw = view.plane_raw["raw_tilt_deg"] if view.plane_raw else None
            log(
                f"[Capture {label}] 已采集: J1={math.degrees(float(q_mid[0])):+.2f}° "
                f"dq={dq_deg:.3f}° raw_tilt={f'{t_raw:.2f}°' if t_raw is not None else 'N/A'} "
                f"前景点={len(view.pts_fg)}"
            )
            return view
        log(f"[Capture {label}] 第 {attempt + 1} 次抓拍期间检测到关节微动 ({dq_deg:.2f}°)，重试...")
        time.sleep(0.25)

    log(f"[Capture {label}][FAIL] 抓拍连续检测到关节晃动，已取消本次抓拍")
    return None


def render_synthetic_boxes(
    K: np.ndarray,
    image_shape: tuple[int, int],
    T_cam: np.ndarray,
    boxes: Sequence[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast test RGB-D for boxes on a flat table, keeping only first hits."""
    h, w = image_shape
    cam_o = T_cam[:3, 3]
    vs, us = np.mgrid[0:h, 0:w]
    d_cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones((h, w))], axis=-1)
    rays = d_cam @ T_cam[:3, :3].T
    t_tbl = np.divide(-cam_o[2], rays[..., 2], out=np.full((h, w), np.inf), where=rays[..., 2] < -1e-4)
    z_buf = np.where((t_tbl > 0.14) & (t_tbl < 1.2), t_tbl, np.inf)
    color = np.full((h, w, 3), (120, 125, 130), dtype=np.uint8)
    inv_r = 1.0 / np.where(np.abs(rays) > 1e-8, rays, 1e-8)
    for mn, mx, bgr in boxes:
        t0 = (np.asarray(mn) - cam_o) * inv_r
        t1 = (np.asarray(mx) - cam_o) * inv_r
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit = (tmax >= np.maximum(0.08, tmin)) & (tmin < z_buf)
        z_buf = np.where(hit, tmin, z_buf)
        color[hit] = bgr
    mm = np.where(np.isfinite(z_buf), np.rint(z_buf * 1000.0), 0.0).astype(np.uint16)
    return color, mm


def _build_synthetic_pair(
    *, err_tilt_deg: float = 0.0, err_shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[CapturedView, CapturedView, dict[str, Any]]:
    h, w = 240, 424
    K = np.array([[204.0, 0.0, 212.0], [0.0, 204.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rm = _get_robot_model()
    q1 = np.array([math.radians(8.0), math.radians(56.05), math.radians(75.90), math.radians(-59.96), 0.0, 0.0], dtype=np.float64)
    q2 = np.array([math.radians(42.0), math.radians(56.05), math.radians(75.90), math.radians(-59.96), 0.0, 0.0], dtype=np.float64)

    T_he_true = np.array([
        [-0.017, -0.522, 0.853, -0.107],
        [-0.997, 0.067, 0.022, 0.005],
        [-0.069, -0.850, -0.522, 0.109],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    u_svd, _, vt_svd = np.linalg.svd(T_he_true[:3, :3])
    T_he_true[:3, :3] = u_svd @ vt_svd
    if np.linalg.det(T_he_true[:3, :3]) < 0:
        u_svd[:, -1] *= -1
        T_he_true[:3, :3] = u_svd @ vt_svd

    th = math.radians(err_tilt_deg)
    R_err = np.array([
        [math.cos(th), 0.0, math.sin(th)],
        [0.0, 1.0, 0.0],
        [-math.sin(th), 0.0, math.cos(th)],
    ], dtype=np.float64)
    T_err = np.eye(4, dtype=np.float64)
    T_err[:3, :3] = R_err
    T_err[:3, 3] = np.asarray(err_shift_m, dtype=np.float64)
    T_he_used = T_he_true @ T_err

    boxes = (
        ((0.36, -0.22, 0.0), (0.42, -0.16, 0.055), (40, 80, 220)),
        ((0.43, -0.17, 0.0), (0.48, -0.10, 0.080), (210, 110, 40)),
    )

    def _render_view(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return render_synthetic_boxes(K, (h, w), compute_fk_tcp(q, robot_model=rm) @ T_he_true, boxes)

    cfg = {"calibration": {"hand_eye_compensation_m": {"x": 0.0, "y": 0.0, "z": 0.0}}}
    c1, d1 = _render_view(q1)
    c2, d2 = _render_view(q2)
    v1 = build_raw_view(c1, d1, K, q1, T_he_used, cfg, apply_comp=False, robot_model=rm, label="view1", depth_stride=1, mesh_stride=2)
    v2 = build_raw_view(c2, d2, K, q2, T_he_used, cfg, apply_comp=False, robot_model=rm, label="view2", depth_stride=1, mesh_stride=2)
    rep = evaluate_two_view_overlap(v1, v2)
    return v1, v2, rep


# ---------------------------------------------------------------------------
# NBV geometry engine
# ---------------------------------------------------------------------------

def _orbit_pose(aim: np.ndarray, azimuth: float, distance: float) -> np.ndarray:
    tilt = math.radians(_TILT_DEG)
    toward_camera = np.array([math.sin(tilt) * math.cos(azimuth), math.sin(tilt) * math.sin(azimuth), math.cos(tilt)])
    forward = -toward_camera
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    pose[:3, 3] = aim + distance * toward_camera
    return pose


def build_demo_pair(config: dict[str, Any]) -> tuple[CapturedView, CapturedView]:
    K = np.array([[204.0, 0.0, 212.0], [0.0, 204.0, 120.0], [0.0, 0.0, 1.0]])
    aim = (np.asarray(_DEMO_BOX[0]) + _DEMO_BOX[1]) / 2

    def render(azimuth: float, distance: float, label: str) -> CapturedView:
        pose = _orbit_pose(aim, azimuth, distance)
        color, depth = render_synthetic_boxes(K, (240, 424), pose, (_DEMO_BOX,))
        return build_raw_view(color, depth, K, None, None, config, T_cam2base_fallback=pose, label=label)

    return render(math.pi, 0.36, "primary"), render(math.radians(140.0), 0.32, "left")


def load_saved_view(path: Path, config: dict[str, Any]) -> CapturedView:
    with np.load(path, allow_pickle=False) as data:
        rgb, depth, K, T, dq = (data[key] for key in (
            "color_bgr", "depth_mm", "K", "T_cam2base_raw", "dq_capture_deg"
        ))
    if depth.dtype != np.uint16 or depth.ndim != 2 or min(depth.shape) < 2:
        raise ValueError(f"{path}: expected a uint16 millimeter depth image")
    if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3):
        raise ValueError(f"{path}: expected an aligned BGR image")
    K, T = np.asarray(K, dtype=np.float64), np.asarray(T, dtype=np.float64)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.allclose([K[0, 1], K[1, 0]], 0)):
        raise ValueError(f"{path}: invalid aligned pinhole intrinsics")
    if not _is_rigid_4x4(T):
        raise ValueError(f"{path}: expected a rigid T_cam2base_raw")
    if dq.shape != (1,) or not np.isfinite(dq[0]) or dq[0] < 0:
        raise ValueError(f"{path}: missing or invalid stillness measurement")
    return build_raw_view(
        rgb, depth, K, None, None, config, T_cam2base_fallback=T,
        label=path.stem, dq_capture_deg=float(dq[0]),
    )


def _static_plane(view: CapturedView, cfg: Scene3DConfig) -> bool:
    p = view.plane_raw
    if p is None or not math.isfinite(view.dq_capture_deg) or not 0 <= view.dq_capture_deg <= 0.08:
        return False
    return (np.isfinite([*p["n"], p["d"], p["tilt_deg"], p["resid_sigma_mm"]]).all()
            and p["n"][2] > 0 and abs(p["tilt_deg"]) <= cfg.plane_max_tilt_deg
            and p["resid_sigma_mm"] <= cfg.plane_max_sigma_mm)


def _alignment(a: CapturedView, b: Optional[CapturedView], cfg: Scene3DConfig) -> str:
    if b is None:
        return "MISSING"
    if not _static_plane(a, cfg) or not _static_plane(b, cfg):
        return "UNQUALIFIED"
    if np.linalg.norm(a.T_cam2base_raw[:3, 3] - b.T_cam2base_raw[:3, 3]) < 0.040:
        return "INSUFFICIENT_BASELINE"
    report = evaluate_two_view_overlap(a, b, cpp_backend=bool(getattr(cfg, "cpp_backend", False)))
    if report["verdict_code"] == "PASS":
        plane = report["plane_consistency"]
        if plane["table_z_max_diff_mm"] is None or plane["normal_angle_deg"] is None:
            return "UNQUALIFIED"
    return report["verdict_code"]


def _first_grid(view: CapturedView, cfg: Scene3DConfig) -> PlanningTriStateGrid:
    depth = view.depth_mm
    mask = SelfMaskTracker().compute(
        depth, enabled=cfg.self_mask_enabled, max_z_m=cfg.self_mask_max_z_m,
        dilate_px=cfg.self_mask_dilate_px * cfg.depth_stride,
        bottom_frac=cfg.gripper_mask_bottom_frac,
    )
    return build_planning_tristate_grid(
        depth, view.K, view.T_cam2base_raw, self_mask=mask,
        workspace_x_m=cfg.workspace_x_m, workspace_y_m=cfg.workspace_y_m,
        workspace_z_m=cfg.workspace_z_m, voxel_size_m=cfg.voxel_size_m,
        min_depth_m=cfg.min_depth_m, max_depth_m=cfg.max_depth_m,
        cpp_backend=bool(getattr(cfg, "cpp_backend", False)),
    )


def _inside(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return ((points >= lo) & (points <= hi)).all(axis=-1)


def _project_depth(view: CapturedView, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = view.T_cam2base_raw
    xyz = (points - T[:3, 3]) @ T[:3, :3]
    z = xyz[:, 2]
    h, w = view.depth_mm.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.rint(xyz[:, 0] * view.K[0, 0] / z + view.K[0, 2]).astype(np.int64)
        v = np.rint(xyz[:, 1] * view.K[1, 1] / z + view.K[1, 2]).astype(np.int64)
    in_frame = (z > 0.0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    z_img = np.full(len(points), np.nan, dtype=np.float64)
    if np.any(in_frame):
        z_img[in_frame] = view.depth_mm[v[in_frame], u[in_frame]].astype(np.float64) * 0.001
    return z, z_img


def covisible_target_stats(
    view1: CapturedView, view2: CapturedView, lo: np.ndarray, hi: np.ndarray,
    *, ray_tol_m: float = 0.035, free_tol_m: float = 0.015, pad_m: float = 0.035, max_nn_m: float = 0.035,
) -> dict[str, Any]:
    lo = np.asarray(lo, dtype=np.float64).reshape(3)
    hi = np.asarray(hi, dtype=np.float64).reshape(3)
    p1 = view1.pts_fg[_inside(view1.pts_fg, lo, hi)]
    p2 = view2.pts_fg[_inside(view2.pts_fg, lo, hi)]
    p2_pad = view2.pts_fg[_inside(view2.pts_fg, lo - pad_m, hi + pad_m)]

    out: dict[str, Any] = {
        "n_p1": int(len(p1)), "n_p2": int(len(p2)),
        "n_covis": 0, "median_3d_mm": None, "p90_3d_mm": None,
        "median_ray_dz_mm": None,
        "free_space_a": None, "free_space_b": None, "free_space_ratio": None,
    }
    if len(p2) > 0:
        z_c, z_img = _project_depth(view1, p2)
        covis = (z_img > 0.10) & (np.abs(z_c - z_img) <= ray_tol_m)
        p2_covis = p2[covis]
        out["n_covis"] = int(len(p2_covis))
        if len(p2_covis):
            dz = np.abs(z_c[covis] - z_img[covis]) * 1000.0
            out["median_ray_dz_mm"] = float(np.median(dz))
            if len(p1) > 0:
                d_nn, _ = cKDTree(p1).query(p2_covis, distance_upper_bound=float(max_nn_m))
                dd = d_nn[np.isfinite(d_nn)] * 1000.0
                if dd.size:
                    out["median_3d_mm"] = float(np.median(dd))
                    out["p90_3d_mm"] = float(np.percentile(dd, 90))
    if len(p1) > 0:
        z_a, z_img2 = _project_depth(view2, p1)
        m_a = z_img2 > 0.10
        out["free_space_a"] = (
            float(np.mean(z_a[m_a] < z_img2[m_a] - free_tol_m)) if np.any(m_a) else None)
    if len(p2_pad) > 0:
        z_b, z_img1 = _project_depth(view1, p2_pad)
        m_b = z_img1 > 0.10
        out["free_space_b"] = (
            float(np.mean(z_b[m_b] < z_img1[m_b] - free_tol_m)) if np.any(m_b) else None)
    fs = [v for v in (out["free_space_a"], out["free_space_b"]) if v is not None]
    out["free_space_ratio"] = max(fs) if fs else None
    return out


def evaluate_target_alignment(
    view1: CapturedView, view2: Optional[CapturedView],
    lo: np.ndarray, hi: np.ndarray, aim: np.ndarray, cfg: Scene3DConfig,
    *, refined: bool = False,
) -> tuple[str, dict[str, Any]]:
    if view2 is None:
        return "MISSING", {}
    if not _static_plane(view1, cfg) or not _static_plane(view2, cfg):
        return "UNQUALIFIED", {}
    if np.linalg.norm(view1.T_cam2base_raw[:3, 3] - view2.T_cam2base_raw[:3, 3]) < 0.040:
        return "INSUFFICIENT_BASELINE", {}

    aim = np.asarray(aim, dtype=np.float64).reshape(3)
    n1 = np.asarray(view1.plane_raw["n"], dtype=np.float64)
    n2 = np.asarray(view2.plane_raw["n"], dtype=np.float64)
    den = float(np.linalg.norm(n1) * np.linalg.norm(n2))
    normal_angle_deg = (
        float(math.degrees(math.acos(float(np.clip(abs(float(n1 @ n2)) / den, -1.0, 1.0)))))
        if den > 1e-9 else None)
    z1 = _plane_z_at(view1.plane_raw, float(aim[0]), float(aim[1]), min_nz=0.2)
    z2 = _plane_z_at(view2.plane_raw, float(aim[0]), float(aim[1]), min_nz=0.2)
    table_z_diff_mm = None if (z1 is None or z2 is None) else float(abs(z1 - z2) * 1000.0)
    covis = covisible_target_stats(view1, view2, lo, hi)
    metrics: dict[str, Any] = {
        "normal_angle_deg": normal_angle_deg,
        "table_z_diff_at_aim_mm": table_z_diff_mm,
        "covis": covis,
    }
    if normal_angle_deg is None or table_z_diff_mm is None:
        return "UNQUALIFIED", metrics
    if normal_angle_deg > 1.0 or table_z_diff_mm > 6.0:
        return "FAIL", metrics
    ray_lim_mm = 8.0 if refined else 6.0
    ok = (
        covis["n_covis"] >= 60
        and covis["median_3d_mm"] is not None and covis["median_3d_mm"] <= 5.0
        and covis["median_ray_dz_mm"] is not None and covis["median_ray_dz_mm"] <= ray_lim_mm
        and covis["free_space_ratio"] is not None and covis["free_space_ratio"] <= 0.30
    )
    return ("PASS" if ok else "FAIL"), metrics


def _indices(grid: PlanningTriStateGrid, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.floor((points - grid.origin_m) / grid.voxel_size_m).astype(np.int64)
    valid = ((idx >= 0) & (idx < np.asarray(grid.shape))).all(axis=-1)
    return idx, valid & _inside(points, grid.bounds_m[:, 0], grid.bounds_m[:, 1])


def _hint_rays(
    grid: PlanningTriStateGrid, a: CapturedView, pose: np.ndarray, shadow: np.ndarray, cfg: Scene3DConfig,
) -> int:
    origin = pose[:3, 3]
    xyz = (shadow - origin) @ pose[:3, :3]
    valid = (xyz[:, 2] >= cfg.min_depth_m) & (xyz[:, 2] <= cfg.max_depth_m)
    xyz, shadow = xyz[valid], shadow[valid]
    fx, fy = a.K[0, 0], a.K[1, 1]
    uv = xyz[:, :2] / xyz[:, 2:3] * [fx, fy] + a.K[:2, 2]
    h, w = a.depth_mm.shape
    m = cfg.top_clip_margin_px
    framed = ((uv >= [m, m]) & (uv < [w - m, h - m])).all(axis=1)
    if not framed.any():
        return 0
    uv, delta = uv[framed], shadow[framed] - origin
    bins = np.floor(uv / max(1, int(min(fx, fy) * grid.voxel_size_m / _DISTANCE_M))).astype(int)
    seen_bins: set[tuple[int, int]] = set()
    step = grid.voxel_size_m * 0.5
    for start in range(0, len(delta), 256):
        d = delta[start:start + 256]
        n = max(1, math.ceil(np.linalg.norm(d, axis=1).max() / step))
        samples = origin + d[:, None] * (np.arange(n)[None, :, None] / n)
        idx, in_bounds = _indices(grid, samples)
        blocked = np.zeros(in_bounds.shape, dtype=bool)
        blocked[in_bounds] = grid.states[tuple(idx[in_bounds].T)] == OCC
        seen_bins.update(map(tuple, bins[start:start + len(d)][~blocked.any(axis=1)]))
    return len(seen_bins)


def _suggest(
    grid: PlanningTriStateGrid, a: CapturedView, aim: np.ndarray,
    shadow: np.ndarray, cfg: Scene3DConfig,
) -> Optional[dict[str, Any]]:
    radial = a.T_cam2base_raw[:2, 3] - aim[:2]
    if not len(shadow) or np.linalg.norm(radial) < grid.voxel_size_m:
        return None
    yaw = math.atan2(radial[1], radial[0])
    if bool(getattr(cfg, "cpp_backend", False)):
        from cpp_core import require_cpp_geometry_3d  # noqa: PLC0415

        poses = [_orbit_pose(aim, yaw, _DISTANCE_M)]
        for sign in (-1, 1):
            poses.append(_orbit_pose(aim, yaw + sign * math.radians(_DELTA_AZIMUTH_DEG), _DISTANCE_M))
        h, w = a.depth_mm.shape
        counts = require_cpp_geometry_3d().nbv_visibility_gain_batch(
            np.ascontiguousarray(grid.states),
            np.ascontiguousarray(grid.bounds_m),
            float(grid.voxel_size_m),
            np.ascontiguousarray(shadow),
            np.ascontiguousarray(a.K),
            np.ascontiguousarray(np.stack(poses)),
            (int(h), int(w)),
            int(cfg.top_clip_margin_px),
            float(cfg.min_depth_m),
            float(cfg.max_depth_m),
            float(_DISTANCE_M),
            int(OCC),
        )
        best_rays = int(counts[0])
        best = None
        for side, pose, rays in (("left", poses[1], int(counts[1])), ("right", poses[2], int(counts[2]))):
            if rays > best_rays:
                best_rays = rays
                best = {"side": side, "rays": rays, "camera_xyz_m": pose[:3, 3].tolist(), "aim_xyz_m": aim.tolist()}
        return best
    best_rays = _hint_rays(grid, a, _orbit_pose(aim, yaw, _DISTANCE_M), shadow, cfg)
    best = None
    for side, sign in (("left", -1), ("right", 1)):
        pose = _orbit_pose(aim, yaw + sign * math.radians(_DELTA_AZIMUTH_DEG), _DISTANCE_M)
        rays = _hint_rays(grid, a, pose, shadow, cfg)
        if rays > best_rays:
            best_rays = rays
            best = {"side": side, "rays": rays, "camera_xyz_m": pose[:3, 3].tolist(), "aim_xyz_m": aim.tolist()}
    return best


def _target_bounds(obj: dict[str, Any], a: CapturedView, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = np.array(obj["min_xyz_m"], dtype=float)
    hi = np.array(obj["max_xyz_m"], dtype=float)
    aim = (lo + hi) / 2
    if a.plane_raw is not None:
        n = np.asarray(a.plane_raw["n"])
        if n[2] > 0:
            xy = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
            z = -(xy @ n[:2] + a.plane_raw["d"]) / n[2]
            lo[2] += z.min()
            hi[2] += z.max()
            aim[2] += z.mean()
    lo -= cell
    hi += cell
    return lo, hi, aim


def _new_points(grid: PlanningTriStateGrid, points: np.ndarray) -> np.ndarray:
    indices, valid = _indices(grid, points)
    ids, points = indices[valid], points[valid]
    unseen = np.isin(grid.states[tuple(ids.T)], (UNKNOWN_SHADOW, UNKNOWN_UNSEEN))
    _, take = np.unique(ids[unseen], axis=0, return_index=True)
    return points[unseen][take]


def build_preview_payload(
    a: CapturedView, b: Optional[CapturedView], objects: list[dict[str, Any]], cfg: Scene3DConfig, source: str,
    *,
    refined: bool = False, refine_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    # 20261130-02 T6：逐目标 evaluate_target_alignment（共视+双向自由空间），
    # 顶层 alignment 基础门禁失败透码，否则任一目标 PASS 即 PASS。
    if b is None:
        base_gate = "MISSING"
    elif not _static_plane(a, cfg) or not _static_plane(b, cfg):
        base_gate = "UNQUALIFIED"
    elif np.linalg.norm(a.T_cam2base_raw[:3, 3] - b.T_cam2base_raw[:3, 3]) < 0.040:
        base_gate = "INSUFFICIENT_BASELINE"
    else:
        base_gate = None
    grid = _first_grid(a, cfg)
    shadow = grid.origin_m + (np.argwhere(grid.states == UNKNOWN_SHADOW) + 0.5) * grid.voxel_size_m
    first_ok = _static_plane(a, cfg) and not grid.stats["depth_all_zero"]
    targets: dict[str, Any] = {}
    bounds = {o["id"]: _target_bounds(o, a, grid.voxel_size_m) for o in objects}
    any_pass = False
    for obj in objects:
        key = obj["id"]
        lo, hi, aim = bounds[key]
        points = np.empty((0, 3))
        suggestion = None
        covis = None
        if not first_ok:
            reason = "首帧缺少停稳、桌面或深度证据，不建议补看。"
        elif obj.get("transparent_suspect") or obj.get("top_clipped") or obj.get("multi_suspect"):
            reason = "目标深度、边界或分割不可靠，暂不合入第二帧。"
        else:
            suggestion = _suggest(grid, a, aim, shadow[_inside(shadow, lo, hi)], cfg)
            if b is None:
                reason = "没有第二视角录帧；未知区域保留。"
            elif base_gate is not None:
                reason = f"双帧校验 {base_gate}：不叠加第二帧。"
            else:
                code, metrics = evaluate_target_alignment(a, b, lo, hi, aim, cfg, refined=refined)
                covis = metrics.get("covis")
                if code != "PASS":
                    reason = f"双帧校验 {code}：不叠加第二帧。"
                else:
                    any_pass = True
                    p2 = b.pts_fg[_inside(b.pts_fg, lo, hi)]
                    for other, (other_lo, other_hi, _) in bounds.items():
                        if other != key:
                            p2 = p2[~_inside(p2, other_lo, other_hi)]
                    points = _new_points(grid, p2)
                    med = (covis or {}).get("median_3d_mm")
                    med_s = f"{med:.2f}" if med is not None else "n/a"
                    if not len(points):
                        reason = "第二帧在目标附近没有新增表面。"
                    elif refined and (refine_info or {}).get("applied"):
                        reason = (f"已配准（平移 {refine_info.get('shift_mm')} mm，共视残差 "
                                  f"{med_s} mm，仅作形貌观测）。")
                    else:
                        reason = f"直接通过（共视残差 {med_s} mm）：只叠加目标附近实际测得的新表面。"
        anchor = [float(aim[0]), float(aim[1]), float(hi[2])]
        rgb = np.broadcast_to([0.18, 0.83, 1.0], points.shape)
        label = f"{key} {obj['semantic_label']}".strip() if obj.get("semantic_label") else key
        targets[key] = {
            "label": label, "anchor_xyz_m": anchor, "suggestion": suggestion,
            "bounds_xyz_m": [lo.tolist(), hi.tolist()],
            "points_xyzrgb": np.column_stack((points, rgb)).astype(np.float32).ravel().tolist(),
            "new_voxels": len(points), "reason": reason, "covis": covis,
        }
    alignment = base_gate if base_gate is not None else ("PASS" if any_pass else "FAIL")
    return {
        "source": source, "alignment": alignment, "targets": targets,
        "first_camera_xyz_m": a.T_cam2base_raw[:3, 3].tolist(),
        "second_camera_xyz_m": b.T_cam2base_raw[:3, 3].tolist() if b is not None and alignment == "PASS" else None,
        "refine": refine_info,
    }


def tcp_from_camera(T_cam: np.ndarray, T_hand_eye: np.ndarray, config: dict[str, Any], apply_comp: bool = True) -> np.ndarray:
    comp = hand_eye_compensation_matrix(config) if apply_comp else np.eye(4)
    return np.linalg.inv(comp) @ np.asarray(T_cam, dtype=np.float64) @ np.linalg.inv(np.asarray(T_hand_eye, dtype=np.float64))


def _axis_rot(axis: np.ndarray, ang: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64) / max(1e-12, float(np.linalg.norm(axis)))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _min_rotation(f_from: np.ndarray, f_to: np.ndarray) -> np.ndarray:
    axis = np.cross(f_from, f_to)
    s, c = float(np.linalg.norm(axis)), float(np.clip(f_from @ f_to, -1.0, 1.0))
    return np.eye(3) if s < 1e-9 else _axis_rot(axis, math.atan2(s, c))


def optical_poses(
    view1: CapturedView,
    aim: np.ndarray,
    mode: Optional[str] = None,
    *,
    obj_top_z_m: Optional[float] = None,
    min_top_clear_m: float = MIN_TOP_CLEARANCE_M,
) -> list[tuple[str, np.ndarray, float]]:
    """(label, 4x4 camera pose with roll 0, camera displacement m) over the candidate grid (filtered by mode).

    20261130-02 T5: 给定 ``obj_top_z_m``（目标包围盒顶面 z）时按射线几何把
    候选距抬到顶面净空 >= ``min_top_clear_m`` 的最小有效距 dist_eff
    （同 (side, delta, tilt) 下重复 dist_eff 去重）；``None`` 逐位保持旧
    72 候选行为。"""
    keep = NBV_MODES[mode] if mode else (lambda d, t, r: True)
    aim = np.asarray(aim, dtype=np.float64)
    R1 = view1.T_cam2base_raw[:3, :3]
    radial = view1.T_cam2base_raw[:2, 3] - aim[:2]
    yaw0 = math.atan2(radial[1], radial[0])
    half_h = 0.0 if obj_top_z_m is None else max(0.0, float(obj_top_z_m) - float(aim[2]))
    out = []
    for delta in CAND_DELTA_DEG:
        for side, sign in (("左", -1.0), ("右", 1.0)):
            az = yaw0 + sign * math.radians(delta)
            for tilt in CAND_TILT_DEG:
                t = math.radians(tilt)
                toward = np.array([math.sin(t) * math.cos(az), math.sin(t) * math.sin(az), math.cos(t)])
                R = _min_rotation(R1[:, 2], -toward) @ R1
                if obj_top_z_m is None:
                    d_min_top = 0.0
                else:
                    hs = half_h * math.sin(t)
                    if hs >= min_top_clear_m:
                        d_min_top = half_h + min_top_clear_m
                    else:
                        d_min_top = half_h * math.cos(t) + math.sqrt(
                            max(0.0, min_top_clear_m ** 2 - hs * hs))
                seen_dist: set[float] = set()
                for dist in CAND_DIST_M:
                    if not keep(delta, tilt, dist):
                        continue
                    dist_eff = max(dist, d_min_top)
                    if dist_eff in seen_dist:
                        continue
                    seen_dist.add(dist_eff)
                    T = np.eye(4)
                    T[:3, :3] = R
                    T[:3, 3] = aim + dist_eff * toward
                    move = float(np.linalg.norm(T[:3, 3] - view1.T_cam2base_raw[:3, 3]))
                    out.append((f"{side}{delta:.0f}°/倾{tilt:.0f}°/{dist_eff * 100:.0f}cm", T, move))
    return out


def with_rolls(T: np.ndarray) -> Iterator[tuple[float, np.ndarray]]:
    fwd = T[:3, 2]
    for roll in CAND_ROLL_DEG:
        Tr = T.copy()
        Tr[:3, :3] = _axis_rot(fwd, math.radians(roll)) @ T[:3, :3]
        yield roll, Tr


def _trimmed_mean_75(v: np.ndarray) -> np.ndarray:
    """对称 75% 截断均值（每轴丢两端各 12.5% 取均值）——抗平桌面滑移、
    圆柱自转与平顶盒水平漂移卡死的中位替换。"""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    if v.shape[0] == 0:
        return np.zeros(3, dtype=np.float64)
    if v.shape[0] < 8:
        return v.mean(axis=0)
    lo_q = np.quantile(v, 0.125, axis=0)
    hi_q = np.quantile(v, 0.875, axis=0)
    out = np.zeros(3, dtype=np.float64)
    for j in range(3):
        sel = v[(v[:, j] >= lo_q[j]) & (v[:, j] <= hi_q[j]), j]
        out[j] = float(sel.mean()) if sel.size else float(np.median(v[:, j]))
    return out


def refine_second_view(
    view1: CapturedView, view2: CapturedView, aim: np.ndarray, config: dict[str, Any], cfg: Any,
    *,
    bounds: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> tuple[CapturedView, dict[str, Any]]:
    """目标受限对称 3-DOF 平移微配准（20261130-02 T6）。

    只在目标包围盒（bounds=None 时为 aim 周围 REFINE_RADIUS_M 局部盒）内
    做锁法向的双向最近邻平移估计，位移在目标 aim 处计算（杜绝底座原点
    杠杆臂虚报）；修正 <=18mm 才允许，复检仍走同一套共视+自由空间门禁。
    Returns (view to use, info); falls back to view2 as-is."""
    aim = np.asarray(aim, dtype=np.float64).reshape(3)
    if bounds is not None:
        lo_eff = np.asarray(bounds[0], dtype=np.float64).reshape(3)
        hi_eff = np.asarray(bounds[1], dtype=np.float64).reshape(3)
        pad = np.array([0.035, 0.035, 0.035], dtype=np.float64)
        sel_lo, sel_hi = lo_eff - pad, hi_eff + pad
        p1 = view1.pts_fg[_inside(view1.pts_fg, sel_lo, sel_hi)]
        p2 = view2.pts_fg[_inside(view2.pts_fg, sel_lo, sel_hi)]
    else:
        lo_eff = np.array([aim[0] - REFINE_RADIUS_M, aim[1] - REFINE_RADIUS_M, -0.02], dtype=np.float64)
        hi_eff = np.array([aim[0] + REFINE_RADIUS_M, aim[1] + REFINE_RADIUS_M, 0.35], dtype=np.float64)
        near = lambda p: p[np.hypot(p[:, 0] - aim[0], p[:, 1] - aim[1]) <= REFINE_RADIUS_M]  # noqa: E731
        p1, p2 = near(view1.pts_fg), near(view2.pts_fg)

    code_b, metrics_b = evaluate_target_alignment(view1, view2, lo_eff, hi_eff, aim, cfg, refined=False)
    info: dict[str, Any] = {"before": code_b, "before_covis": metrics_b, "applied": False, "rot_deg": 0.0}
    if code_b in ("PASS", "MISSING", "UNQUALIFIED", "INSUFFICIENT_BASELINE"):
        return view2, info
    if len(p1) < 60 or len(p2) < 60:
        info["reason"] = "目标前景有效点太少"
        return view2, info
    p1 = p1[np.linspace(0, len(p1) - 1, min(len(p1), 12000)).astype(int)]
    p2 = p2[np.linspace(0, len(p2) - 1, min(len(p2), 6000)).astype(int)]

    t_loc = np.zeros(3, dtype=np.float64)
    min_pairs = 30
    if bool(getattr(cfg, "cpp_backend", False)):
        from cpp_core import require_cpp_geometry_3d  # noqa: PLC0415

        out = require_cpp_geometry_3d().trimmed_icp_rigid(
            np.ascontiguousarray(p1), np.ascontiguousarray(p2),
            [float(g) for g in REFINE_GATES_M], max_iters=30,
            bidirectional=True, step_mode="trimmed_mean_75",
            trim_pct=80.0, trim_floor_m=1e-4, min_pairs=min_pairs,
            eps_m=1e-5, translation_only=True,
        )
        t_loc = np.asarray(out["shift_xyz_m"], dtype=np.float64)
        if bool(out["aborted"]):
            gate = REFINE_GATES_M[min(int(out["aborted_gate"]), len(REFINE_GATES_M) - 1)]
            info["reason"] = (
                f"重叠点不足（{int(out['n_pairs'])} 对 @ {gate * 1000:.0f} mm）")
            return view2, info
    else:
        tree1 = cKDTree(p1)
        for gate in REFINE_GATES_M:
            for _ in range(30):
                q2 = p2 + t_loc
                d12, idx2 = tree1.query(q2, distance_upper_bound=gate)
                m12 = np.isfinite(d12) & (idx2 < len(p1))
                tree_q = cKDTree(q2)
                d21, idx1 = tree_q.query(p1, distance_upper_bound=gate)
                m21 = np.isfinite(d21) & (idx1 < len(q2))
                if int(m12.sum()) < min_pairs or int(m21.sum()) < min_pairs:
                    info["reason"] = (
                        f"重叠点不足（{min(int(m12.sum()), int(m21.sum()))} 对 @ {gate * 1000:.0f} mm）")
                    return view2, info
                step = 0.5 * (
                    _trimmed_mean_75(p1[idx2[m12]] - q2[m12])
                    + _trimmed_mean_75(p1[m21] - q2[idx1[m21]])
                )
                t_loc = t_loc + step
                if float(np.linalg.norm(step)) < 1e-5:
                    break

    shift = float(np.linalg.norm(t_loc))
    info["shift_mm"] = round(shift * 1000, 2)
    if shift > REFINE_MAX_SHIFT_M:
        info["reason"] = (f"所需修正 {shift * 1000:.1f} mm 超出上限 "
                          f"{REFINE_MAX_SHIFT_M * 1000:.0f} mm")
        return view2, info
    T_loc = np.eye(4, dtype=np.float64)
    T_loc[:3, 3] = t_loc
    v = build_raw_view(view2.color_bgr, view2.depth_mm, view2.K, None, None, config,
                       T_cam2base_fallback=T_loc @ view2.T_cam2base_raw, label=view2.label + "_refined",
                       dq_capture_deg=view2.dq_capture_deg)
    v = replace(v, q6=view2.q6, T_tcp=view2.T_tcp, T_hand_eye=view2.T_hand_eye)
    code_a, metrics_a = evaluate_target_alignment(view1, v, lo_eff, hi_eff, aim, cfg, refined=True)
    info["after"] = code_a
    info["after_covis"] = metrics_a
    if code_a != "PASS":
        info["reason"] = f"修正后复检 {code_a}"
        return view2, info
    info["applied"] = True
    return v, info


def display_level_transform(view1: CapturedView, live_cfg: Any) -> np.ndarray:
    """Raw base -> the live 8766 leveled display frame."""
    from utils.base_frame_grasp import apply_plane_correction
    if not getattr(live_cfg, "plane_correction_enabled", False) or view1.plane_raw is None:
        return np.eye(4)
    T_corr, info = apply_plane_correction(view1.T_cam2base_raw, view1.plane_raw, 0.0,
                                          max_tilt_deg=float(live_cfg.plane_max_tilt_deg))
    return T_corr @ np.linalg.inv(view1.T_cam2base_raw) if info.get("applied") else np.eye(4)
