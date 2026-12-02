"""Close-range wrist visual servo controller and pre-close wrap check.

Pure math / config helpers are hardware-free and can be tested offline.
Live execution goes through dependency-injected callables in ServoContext.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from utils.base_frame_grasp import (
    centroid_to_base_xy,
    fingertip_floor_drop_m,
    mask_cloud_base,
    measure_protrusion_top_base,
    measure_top_surface_base,
    palm_housing_floor_drop_m,
    predict_pixel,
    reassociate_grasp,
)
from utils.ik_geometry import FingerGeom
from utils.ordinary_grasp import GraspPose, draw_grasp, estimate_grasps
from utils.transforms import pose6d_to_mat4


from utils.visual_servo_cfg import (  # noqa: F401
    AXES,
    OFFSET_SOURCES,
    ONESHOT_CONFIRM_MODES,
    SERVO_MODES,
    FrameMeasure,
    ServoAbort,
    ServoConfig,
    ServoConfigError,
    ServoContext,
    ServoLogger,
    ServoResult,
    Termination,
    _ServoRunState,
    _check_float,
    _check_int,
    _check_jerk6,
    _check_optional_float,
    _check_point2,
    _is_number,
    _servo_make_result,
    parse_servo_config,
)

def _require_finite(name: str, arr: Any) -> np.ndarray:
    try:
        out = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: 无法转为浮点数组 ({exc})") from exc
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: 包含非有限值 (NaN/Inf)")
    return out


def filter_axes(v3: Any, axes: str) -> np.ndarray:
    """Keep selected base axes (zero unselected components); always shape (3,)."""
    if axes not in AXES:
        raise ValueError(f"axes: 不支持 {axes!r}，仅允许 {AXES}")
    v = _require_finite("v3", v3).reshape(-1)
    if v.shape != (3,):
        raise ValueError(f"v3: 需要 3 元素向量，当前 shape={v.shape}")
    if axes == "xy":
        return np.array([v[0], v[1], 0.0], dtype=np.float64)
    return np.array([v[0], v[1], v[2]], dtype=np.float64)


def clamp_norm(v: Any, limit: float) -> np.ndarray:
    """Scale vector proportionally down to `limit` if its L2 norm exceeds `limit`."""
    vec = _require_finite("v", v).astype(np.float64, copy=True)
    lim = float(_require_finite("limit", limit))
    if lim <= 0.0:
        raise ValueError(f"limit: 必须大于 0，当前为 {lim}")
    n = float(np.linalg.norm(vec))
    if n <= lim:
        return vec
    return vec * (lim / n)


def cumulative_exceeded(step_norm: float, cum_norm: float, limit: float) -> bool:
    """Return True when cumulative executed path length reaches or exceeds `limit`."""
    s = float(_require_finite("step_norm", step_norm))
    c = float(_require_finite("cum_norm", cum_norm))
    lim = float(_require_finite("limit", limit))
    if s < 0.0 or c < 0.0 or lim <= 0.0:
        raise ValueError("cumulative_exceeded: step_norm/cum_norm 须非负，limit 须为正")
    return bool(c + s >= lim)


def cam_to_base_point(p_cam: Any, T_cam2base: Any) -> np.ndarray:
    """Transform a 3D point from camera frame to base frame."""
    p = _require_finite("p_cam", p_cam).reshape(-1)
    if p.shape != (3,):
        raise ValueError(f"p_cam: 需要 3 元素向量，当前 shape={p.shape}")
    T = _require_finite("T_cam2base", T_cam2base)
    if T.shape != (4, 4):
        raise ValueError(f"T_cam2base: 需要 (4, 4) 矩阵，当前 shape={T.shape}")
    return (T[:3, :3] @ p + T[:3, 3]).astype(np.float64)


def compute_offset(obj_base_xyz: Any, target_xyz: Any, axes: str) -> np.ndarray:
    """Compute base-frame offset vector of length len(axes) ('xy'->2, 'xyz'->3)."""
    obj = _require_finite("obj_base_xyz", obj_base_xyz).reshape(-1)
    tgt = _require_finite("target_xyz", target_xyz).reshape(-1)
    if obj.shape != (3,) or tgt.shape != (3,):
        raise ValueError("compute_offset: obj_base_xyz 和 target_xyz 必须为 3 元素向量")
    filtered = filter_axes(obj - tgt, axes)
    return filtered[: len(axes)].copy()


def compute_offset_from_cam(
    p_cam: Any, T_cam2base: Any, target_xyz: Any, axes: str
) -> np.ndarray:
    """Offline/online entry point: transform camera-frame point and compute offset."""
    p_base = cam_to_base_point(p_cam, T_cam2base)
    return compute_offset(p_base, target_xyz, axes)


def jaw_midline_px_at_depth(
    u_mid: float,
    z_cam: float,
    K: np.ndarray,
    T_hand_eye: Optional[np.ndarray],
    fingertip_beyond_tcp_m: float = 0.0,
) -> float:
    """Pixel u of the jaw midline re-anchored at camera depth ``z_cam``.

    The calibrated ``u_mid`` (finger_gap_px midpoint) was measured with the
    block face at the fingertip depth ``z_tip``; at a different depth the
    camera's ~8 mm offset from the jaw symmetry plane shifts the midline —
    a pure differential-parallax correction, NEVER the absolute hand-eye
    reprojection (which carries the unmeasured static hand-eye bias).

    Exact along the tool-x line through the fingertip midpoint:
    u_ref(z) = cx + (u_mid - cx) * z_tip/z + fx * e_tx.x/e_tx.z * (1 - z_tip/z).
    Returns ``u_mid`` unchanged when T_hand_eye is None, the geometry is
    degenerate, or ``z_cam <= 0``.
    """
    if T_hand_eye is None or float(z_cam) <= 0.0:
        return float(u_mid)
    try:
        T_tcp2cam = np.linalg.inv(np.asarray(T_hand_eye, dtype=np.float64))
        p_tip = (
            T_tcp2cam[:3, :3]
            @ np.array([float(fingertip_beyond_tcp_m), 0.0, 0.0])
            + T_tcp2cam[:3, 3]
        )
        z_tip = float(p_tip[2])
        e_tx = T_tcp2cam[:3, 0]
    except Exception:
        return float(u_mid)
    if not (z_tip > 0.05 and abs(float(e_tx[2])) > 0.1):
        return float(u_mid)
    K64 = np.asarray(K, dtype=np.float64)
    cx = float(K64[0, 2])
    fx = float(K64[0, 0])
    z = float(z_cam)
    return float(
        cx
        + (float(u_mid) - cx) * z_tip / z
        + fx * float(e_tx[0]) / float(e_tx[2]) * (1.0 - z_tip / z)
    )


def object_ref_from_grasp6d(
    grasp6d: tuple[float, ...], insertion_depth_m: float, z_lift_m: float = 0.0
) -> np.ndarray:
    """Compute expected object top-surface point by backing out along tool-X.

    ``z_lift_m`` removes any vertical fingertip clearance lift added purely for
    table clearance (tilt compensation), keeping the reference on the actual
    object top surface.
    """
    xg, yg, zg, rxg, ryg, rzg = (float(v) for v in grasp6d)
    tool_x = pose6d_to_mat4(0.0, 0.0, 0.0, rxg, ryg, rzg)[:3, 0]
    p = np.array([xg, yg, zg], dtype=np.float64) - tool_x * float(insertion_depth_m)
    p[2] -= float(z_lift_m)
    return p


def estimate_cam_depth_from_plane(
    center_px: Any,
    known_z_m: float,
    T_cam2base: Any,
    K: Any,
    fallback_point_base: Any = None,
) -> float:
    """Compute positive camera-frame Z depth from known object top-surface Z."""
    T = _require_finite("T_cam2base", T_cam2base)
    if T.shape != (4, 4):
        raise ValueError(f"T_cam2base: 需要 (4, 4) 矩阵，当前 shape={T.shape}")
    K_arr = _require_finite("K", K)
    if K_arr.shape != (3, 3):
        raise ValueError(f"K: 需要 (3, 3) 内参矩阵，当前 shape={K_arr.shape}")
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    if fx == 0.0 or fy == 0.0:
        raise ValueError("K: fx/fy 不能为 0")
    c_px = _require_finite("center_px", center_px).reshape(-1)
    if c_px.shape != (2,):
        raise ValueError("center_px: 必须为 2 元素坐标")
    z_plane = float(_require_finite("known_z_m", known_z_m))
    d_cam = np.array(
        [
            (c_px[0] - float(K_arr[0, 2])) / fx,
            (c_px[1] - float(K_arr[1, 2])) / fy,
            1.0,
        ],
        dtype=np.float64,
    )
    d_base = T[:3, :3] @ d_cam
    if abs(float(d_base[2])) > 1e-6:
        t = (z_plane - float(T[2, 3])) / float(d_base[2])
        if t > 0.0:
            return float(t)
    if fallback_point_base is not None:
        pt = _require_finite("fallback_point_base", fallback_point_base).reshape(-1)
        if pt.shape == (3,):
            p_cam = np.linalg.inv(T[:3, :3]) @ (pt - T[:3, 3])
            if float(p_cam[2]) > 0.0:
                return float(p_cam[2])
    raise ValueError("estimate_cam_depth_from_plane: 无法从已知顶面高度得到正相机深度")


def pixel_ref_offset(
    center_px: Any,
    ref_px: Any,
    depth_m: Optional[float],
    K: Any,
    R_cam2base: Any,
    *,
    known_z_m: Optional[float] = None,
    T_cam2base: Any = None,
    fallback_point_base: Any = None,
) -> np.ndarray:
    """Compute base-frame XY offset (shape (3,), z=0) by comparing against ref_px."""
    c_px = _require_finite("center_px", center_px).reshape(-1)
    r_px = _require_finite("ref_px", ref_px).reshape(-1)
    if c_px.shape != (2,) or r_px.shape != (2,):
        raise ValueError("pixel_ref_offset: center_px 和 ref_px 必须为 2 元素坐标")
    K_arr = _require_finite("K", K)
    if K_arr.shape != (3, 3):
        raise ValueError(f"K: 需要 (3, 3) 内参矩阵，当前 shape={K_arr.shape}")
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    if fx == 0.0 or fy == 0.0:
        raise ValueError("K: fx/fy 不能为 0")
    R = _require_finite("R_cam2base", R_cam2base)
    if R.shape != (3, 3):
        raise ValueError(f"R_cam2base: 需要 (3, 3) 旋转矩阵，当前 shape={R.shape}")
    if depth_m is not None:
        z = float(_require_finite("depth_m", depth_m))
        if z <= 0.0:
            raise ValueError(f"depth_m: 必须大于 0，当前为 {z}")
    else:
        if known_z_m is None or T_cam2base is None:
            raise ValueError("pixel_ref_offset: depth_m 缺失时必须提供 known_z_m 与 T_cam2base")
        z = estimate_cam_depth_from_plane(
            c_px, known_z_m, T_cam2base, K_arr, fallback_point_base=fallback_point_base
        )
    d_cam = np.array(
        [(c_px[0] - r_px[0]) * z / fx, (c_px[1] - r_px[1]) * z / fy, 0.0],
        dtype=np.float64,
    )
    return filter_axes(R @ d_cam, "xy")


def wrap_check_geom(
    short_edge_pts: Any,
    finger_gap_px: Any,
    margin_px: float,
) -> dict[str, Any]:
    """Check whether object short-edge endpoints lie inside the open finger gap."""
    pts = _require_finite("short_edge_pts", short_edge_pts)
    gap = _require_finite("finger_gap_px", finger_gap_px)
    if pts.shape != (2, 2):
        raise ValueError(f"short_edge_pts: 需要 (2, 2)，当前 shape={pts.shape}")
    if gap.shape != (2, 2):
        raise ValueError(f"finger_gap_px: 需要 (2, 2)，当前 shape={gap.shape}")
    margin = float(_require_finite("margin_px", margin_px))
    if margin < 0.0:
        raise ValueError(f"margin_px: 不能为负，当前为 {margin}")

    a, b = gap[0], gap[1]
    ab = b - a
    L = float(np.linalg.norm(ab))
    if L <= 1e-9:
        raise ValueError("finger_gap_px: 两指尖点不能重合")
    u = ab / L
    perp_n = np.array([-u[1], u[0]], dtype=np.float64)

    slacks: list[float] = []
    passed = True
    for p in pts:
        rel = p - a
        t = float(np.dot(rel, u))
        perp = abs(float(np.dot(rel, perp_n)))
        slacks.extend([t - margin, (L - margin) - t, (L / 2.0) - perp])
        if not (margin <= t <= L - margin and perp <= L / 2.0):
            passed = False

    return {
        "pass": bool(passed),
        "slack_px": float(min(slacks)),
        "L_px": L,
    }


def depth_wrap_check_geom(
    T_tcp: Any,
    pts_base: Any,
    obj_top_z_m: float,
    *,
    fingertip_beyond_tcp_m: float,
    finger_half_span_m: float,
    table_z_m: Optional[float],
    fingertip_clearance_m: float = 0.005,
    tip_level_tol_m: Optional[float] = None,
    min_overlap_m: Optional[float] = None,
    wrap_margin_m: Optional[float] = None,
    z_track_tol_m: Optional[float] = None,
    T_cmd: Optional[Any] = None,
) -> dict[str, Any]:
    """3D FK fingertip vs object point-cloud wrap check (conditions a/b/c)."""
    T = _require_finite("T_tcp", T_tcp)
    if T.shape != (4, 4):
        raise ValueError(f"T_tcp: 需要 (4, 4) 矩阵，当前 shape={T.shape}")
    if T_cmd is not None:
        T_c = _require_finite("T_cmd", T_cmd)
        if T_c.shape != (4, 4):
            raise ValueError(f"T_cmd: 需要 (4, 4) 矩阵，当前 shape={T_c.shape}")
    else:
        T_c = T
    pts = _require_finite("pts_base", pts_base)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 1:
        raise ValueError(f"pts_base: 需要 (N, 3) 非空点云，当前 shape={pts.shape}")
    top_z = float(_require_finite("obj_top_z_m", obj_top_z_m))
    beyond = float(_require_finite("fingertip_beyond_tcp_m", fingertip_beyond_tcp_m))
    half_span = float(_require_finite("finger_half_span_m", finger_half_span_m))
    if half_span <= 0.0:
        raise ValueError(f"finger_half_span_m: 必须大于 0，当前为 {half_span}")
    clearance = float(_require_finite("fingertip_clearance_m", fingertip_clearance_m))

    tcp_xyz = T[:3, 3]
    tool_x = T[:3, 0]
    tool_y = T[:3, 1]
    tip_plus = tcp_xyz + tool_x * beyond + tool_y * half_span
    tip_minus = tcp_xyz + tool_x * beyond - tool_y * half_span

    z_plus = float(tip_plus[2])
    z_minus = float(tip_minus[2])
    tip_level_diff_m = abs(z_plus - z_minus)

    tcp_cmd_xyz = T_c[:3, 3]
    tool_cmd_x = T_c[:3, 0]
    tool_cmd_y = T_c[:3, 1]
    tip_plus_cmd = tcp_cmd_xyz + tool_cmd_x * beyond + tool_cmd_y * half_span
    tip_minus_cmd = tcp_cmd_xyz + tool_cmd_x * beyond - tool_cmd_y * half_span
    z_plus_cmd = float(tip_plus_cmd[2])
    z_minus_cmd = float(tip_minus_cmd[2])
    min_tip_z_cmd = min(z_plus_cmd, z_minus_cmd)
    max_tip_z_cmd = max(z_plus_cmd, z_minus_cmd)

    if tip_level_tol_m is None:
        print("[Servo] depth wrap check (a) 跳过：tip_level_tol_m 未实测(null)")
        cond_a: Optional[bool] = None
        margin_a_m: Optional[float] = None
    else:
        tol = float(_require_finite("tip_level_tol_m", tip_level_tol_m))
        margin_a_m = tol - tip_level_diff_m
        cond_a = bool(tip_level_diff_m <= tol)

    max_tip_z = max(z_plus, z_minus)
    min_tip_z = min(z_plus, z_minus)
    overlap_m = top_z - max_tip_z

    if table_z_m is None:
        print("[Servo] depth wrap check (b-table) 跳过：table_z_m 未提供")
        clearance_margin_m: Optional[float] = None
        clearance_margin_cmd: Optional[float] = None
        cond_b_table: Optional[bool] = None
    else:
        tz = float(_require_finite("table_z_m", table_z_m))
        clearance_margin_cmd = min_tip_z_cmd - (tz + clearance)
        if z_track_tol_m is None:
            print("[Servo] depth wrap check (b-table): z_track_tol_m 未配置(null)，退回现有行为 (门槛为 table_z + fingertip_clearance)")
            effective_tol = 0.0
        else:
            effective_tol = float(_require_finite("z_track_tol_m", z_track_tol_m))
        clearance_margin_m = min_tip_z - (tz + clearance - effective_tol)
        if min_tip_z < tz:
            cond_b_table = False
        else:
            cond_b_table = bool(clearance_margin_m >= 0.0)

    if min_overlap_m is None:
        print("[Servo] depth wrap check (b-overlap) 跳过：min_overlap_m 未实测(null)")
        overlap_margin_m: Optional[float] = None
        cond_b_overlap: Optional[bool] = None
    else:
        mo = float(_require_finite("min_overlap_m", min_overlap_m))
        overlap_margin_m = overlap_m - mo
        cond_b_overlap = bool(overlap_margin_m >= 0.0)

    if cond_b_table is None and cond_b_overlap is None:
        cond_b: Optional[bool] = None
    else:
        cond_b = bool(
            (True if cond_b_table is None else cond_b_table)
            and (True if cond_b_overlap is None else cond_b_overlap)
        )

    y_xy = tool_y[:2]
    y_xy_norm = float(np.linalg.norm(y_xy))
    if y_xy_norm > 1e-6:
        u_y = y_xy / y_xy_norm
        s_pts = pts[:, :2] @ u_y
        s_min = float(np.min(s_pts))
        s_max = float(np.max(s_pts))
        s_plus = float(tip_plus[:2] @ u_y)
        s_minus = float(tip_minus[:2] @ u_y)
        tip_lo = min(s_plus, s_minus)
        tip_hi = max(s_plus, s_minus)
        side_lo = s_min - tip_lo
        side_hi = tip_hi - s_max
        if wrap_margin_m is None:
            print("[Servo] depth wrap check (c) 跳过：wrap_margin_m 未配置(null)")
            cond_c: Optional[bool] = None
            margin_c_m: Optional[float] = None
            wrap_lo_m: Optional[float] = None
            wrap_hi_m: Optional[float] = None
        else:
            wm = float(_require_finite("wrap_margin_m", wrap_margin_m))
            wrap_lo_m = side_lo - wm
            wrap_hi_m = side_hi - wm
            margin_c_m = min(wrap_lo_m, wrap_hi_m)
            cond_c = bool(margin_c_m >= 0.0)
    else:
        s_min = 0.0
        s_max = 0.0
        tip_lo = 0.0
        tip_hi = 0.0
        if wrap_margin_m is None:
            print("[Servo] depth wrap check (c) 跳过：wrap_margin_m 未配置(null)")
            cond_c = None
            margin_c_m = None
            wrap_lo_m = None
            wrap_hi_m = None
        else:
            cond_c = False
            margin_c_m = -half_span
            wrap_lo_m = -half_span
            wrap_hi_m = -half_span

    active = [c for c in (cond_a, cond_b, cond_c) if c is not None]
    passed = all(active) if active else True

    return {
        "pass": bool(passed),
        "tip_plus": [float(tip_plus[0]), float(tip_plus[1]), float(tip_plus[2])],
        "tip_minus": [float(tip_minus[0]), float(tip_minus[1]), float(tip_minus[2])],
        "tip_plus_meas": [float(tip_plus[0]), float(tip_plus[1]), float(tip_plus[2])],
        "tip_minus_meas": [float(tip_minus[0]), float(tip_minus[1]), float(tip_minus[2])],
        "tip_plus_cmd": [float(tip_plus_cmd[0]), float(tip_plus_cmd[1]), float(tip_plus_cmd[2])],
        "tip_minus_cmd": [float(tip_minus_cmd[0]), float(tip_minus_cmd[1]), float(tip_minus_cmd[2])],
        "tip_min_z_meas": float(min_tip_z),
        "tip_max_z_meas": float(max_tip_z),
        "tip_min_z_cmd": float(min_tip_z_cmd),
        "tip_max_z_cmd": float(max_tip_z_cmd),
        "obj_top_z_m": float(top_z),
        "obj_proj_range": [float(s_min), float(s_max)],
        "tip_proj_range": [float(tip_lo), float(tip_hi)],
        "tip_level_diff_m": float(tip_level_diff_m),
        "overlap_m": float(overlap_m),
        "margins_m": {
            "level": margin_a_m,
            "overlap": overlap_margin_m,
            "table_clearance": clearance_margin_m,
            "table_clearance_meas": clearance_margin_m,
            "table_clearance_cmd": clearance_margin_cmd,
            "wrap": margin_c_m,
            "wrap_lo": wrap_lo_m,
            "wrap_hi": wrap_hi_m,
        },
        "checks": {
            "a_tip_level": cond_a,
            "b_height": cond_b,
            "b_overlap": cond_b_overlap,
            "b_table_clearance": cond_b_table,
            "c_lateral_wrap": cond_c,
        },
    }



def measure_object_base(
    color: np.ndarray,
    depth_mm: np.ndarray,
    *,
    detect: Callable[[np.ndarray], list],
    K: np.ndarray,
    T_cam2base: np.ndarray,
    class_name: str,
    target_top_xyz: Any,
    max_reassoc_px: float,
    depth_quantile: float,
    sources: tuple[str, ...] = ("top_surface", "rgb_centroid"),
    any_class: bool = True,
    diag_out: Optional[dict[str, Any]] = None,
    erode_px: int = 3,
    top_band_m: float = 0.008,
    min_cloud_points: int = 30,
) -> Optional[FrameMeasure]:
    """Single-frame detect -> estimate_grasps -> reassociate -> base xyz.

    Shared by the servo loop and external callers. Re-associates over all
    detections that have a ``center_px`` (preferring ``class_name`` and falling
    back across classes when ``any_class=True``); ``g.is_valid`` only gates the
    depth-dependent ``top_surface`` and ``cam_position`` sources so depthless
    frames still fall back cleanly to ``rgb_centroid``.
    """
    results = detect(color)
    grasps = estimate_grasps(results, depth_mm, K, depth_quantile=depth_quantile)
    T = np.asarray(T_cam2base, dtype=np.float64)
    tgt = np.asarray(target_top_xyz, dtype=np.float64).reshape(3)
    pred = predict_pixel(tgt, T, K)

    if diag_out is not None:
        dets: list[dict[str, Any]] = []
        for g in grasps:
            c_px = getattr(g, "center_px", None)
            dist = (
                float(math.hypot(float(c_px[0]) - float(pred[0]), float(c_px[1]) - float(pred[1])))
                if (pred is not None and c_px is not None)
                else None
            )
            dets.append(
                {
                    "class_name": str(getattr(g, "class_name", "")),
                    "conf": float(getattr(g, "conf", 0.0)),
                    "center_px": (
                        None if c_px is None else [float(c_px[0]), float(c_px[1])]
                    ),
                    "dist_to_pred_px": dist,
                }
            )
        diag_out["predicted_px"] = (
            None if pred is None else (float(pred[0]), float(pred[1]))
        )
        diag_out["grasps"] = grasps
        diag_out["detections"] = dets

    with_center = [g for g in grasps if getattr(g, "center_px", None) is not None]
    if not with_center:
        return None

    pick = reassociate_grasp(
        with_center, class_name, pred, max_reassoc_px, any_class=any_class
    )
    if pick is None:
        return None

    for src in sources:
        if src == "top_surface":
            if pick.is_valid and getattr(pick, "mask", None) is not None:
                meas = measure_top_surface_base(
                    depth_mm, pick.mask, K, T,
                    erode_px=erode_px, band_m=top_band_m,
                    min_points=min_cloud_points)
                if meas is not None:
                    # 2026-11-22-06 T1: measure_top_surface_base returns
                    # "z_top" (quantile top-surface Z), never "z" — reading
                    # "z" always fell back to tgt[2] and made the confirm
                    # frame re-report the FIRST frame's dz (cum[2] then
                    # cancelled it exactly), forcing a duplicate Z move.
                    if "z_top" in meas and meas["z_top"] is not None:
                        z_val = float(meas["z_top"])
                    elif "z" in meas and meas["z"] is not None:
                        z_val = float(meas["z"])
                    else:
                        z_val = float(tgt[2])
                    xyz = np.array(
                        [float(meas["x"]), float(meas["y"]), z_val], dtype=np.float64
                    )
                    return FrameMeasure(
                        pick=pick,
                        xyz_base=xyz,
                        source="top_surface",
                        T_cam2base=T,
                        predicted_px=pred,
                        grasps=grasps,
                    )
        elif src == "cam_position":
            if pick.is_valid and getattr(pick, "position", None) is not None:
                xyz = cam_to_base_point(pick.position, T)
                return FrameMeasure(
                    pick=pick,
                    xyz_base=xyz,
                    source="cam_position",
                    T_cam2base=T,
                    predicted_px=pred,
                    grasps=grasps,
                )
        elif src == "rgb_centroid":
            cx, cy = centroid_to_base_xy(pick.center_px, float(tgt[2]), T, K)
            xyz = np.array([cx, cy, float(tgt[2])], dtype=np.float64)
            return FrameMeasure(
                pick=pick,
                xyz_base=xyz,
                source="rgb_centroid",
                T_cam2base=T,
                predicted_px=pred,
                grasps=grasps,
            )
        else:
            raise ValueError(f"Unknown measure source: {src!r}")
    return None




def _servo_live_floor_z(
    st: _ServoRunState,
    depth_img: Any,
    mask_img: Any,
    center_xyz: Any,
) -> Optional[float]:
    """S6 live-table hard floor as an ABSOLUTE base-frame Z."""
    if (
        not st.plane2d
        or st.ctx.measure_table_z_fn is None
        or depth_img is None
        or center_xyz is None
    ):
        return None
    try:
        tbl = st.ctx.measure_table_z_fn(depth_img, mask_img, center_xyz)
    except Exception as exc:
        print(f"[Servo][WARN] 实时桌面测量异常（{exc}）——放弃桌面硬下界")
        return None
    if tbl is None or not math.isfinite(float(tbl)):
        return None
    st.live_table_z = float(tbl)
    palm_need = st.palm_drop + float(st.cfg.oneshot_live_table_clear_m)
    tip_need = st.tip_drop + float(st.ctx.fingertip_clearance_m) + 0.001
    return float(tbl) + max(palm_need, tip_need)


def _clamp_plane2d_fwd(cfg: ServoConfig, d_fwd_raw: float) -> float:
    """Asymmetric horizontal u_fwd correction clamp (0 = legacy tool_x lock)."""
    fwd_lim = max(0.0, float(cfg.oneshot_fwd_limit_m))
    bwd_lim = fwd_lim if cfg.oneshot_bwd_limit_m is None else max(0.0, float(cfg.oneshot_bwd_limit_m))
    if fwd_lim <= 0.0 and bwd_lim <= 0.0:
        return 0.0
    return float(np.clip(float(d_fwd_raw), -bwd_lim, +fwd_lim))


def _servo_measure_plane2d(
    st: _ServoRunState,
    m: "FrameMeasure",
    depth_img: Any,
    T_cb: np.ndarray,
    zg_cur: float,
    target_cur: np.ndarray,
    diag_out: Optional[dict[str, Any]] = None,
) -> tuple[float, float, float, float, Optional[float]]:
    """S6 plane-2d residual at the CURRENT (possibly shifted) pose."""
    ctx = st.ctx
    cfg = st.cfg
    diff_cur = np.asarray(m.xyz_base, dtype=np.float64) - target_cur
    dy_raw = float(np.dot(diff_cur, st.u_lat))
    d_fwd_raw = float(np.dot(diff_cur, st.u_fwd))
    d_fwd_eff = _clamp_plane2d_fwd(cfg, d_fwd_raw)
    if cfg.finger_gap_px is not None and bool(ctx.jaw_is_full_open):
        z_cam = 0.0
        u_obj: Optional[float] = None
        if m.source in ("top_surface", "depth_protrusion"):
            try:
                p_top_cam = np.linalg.inv(T_cb[:3, :3]) @ (
                    np.asarray(m.xyz_base, dtype=np.float64) - T_cb[:3, 3]
                )
                if float(p_top_cam[2]) > 0.0:
                    z_cam = float(p_top_cam[2])
                    u_obj = (
                        float(ctx.K[0, 0]) * float(p_top_cam[0]) / z_cam
                        + float(ctx.K[0, 2])
                    )
            except Exception:
                z_cam = 0.0
                u_obj = None
        if u_obj is None:
            pos = getattr(m.pick, "position", None)
            try:
                if pos is not None and float(pos[2]) > 0.0:
                    z_cam = float(pos[2])
            except (TypeError, ValueError, IndexError):
                z_cam = 0.0
            if z_cam <= 0.0:
                try:
                    p_cam = np.linalg.inv(T_cb[:3, :3]) @ (
                        np.asarray(m.xyz_base, dtype=np.float64) - T_cb[:3, 3]
                    )
                    if float(p_cam[2]) > 0.0:
                        z_cam = float(p_cam[2])
                except Exception:
                    z_cam = 0.0
            cpx = getattr(m.pick, "center_px", None)
            if cpx is not None:
                u_obj = float(cpx[0])
        if diag_out is not None:
            diag_out["u_obj_px"] = None if u_obj is None else float(u_obj)
            diag_out["z_cam_m"] = float(z_cam)
        if z_cam > 0.0 and u_obj is not None and float(ctx.K[0, 0]) > 0.0:
            u_mid = 0.5 * (
                float(cfg.finger_gap_px[0][0])
                + float(cfg.finger_gap_px[1][0])
            )
            u_ref = jaw_midline_px_at_depth(
                u_mid, z_cam, ctx.K, ctx.T_hand_eye,
                ctx.fingertip_beyond_tcp_m,
            )
            if diag_out is not None:
                diag_out["u_ref_px"] = float(u_ref)
            d_cam = np.array(
                [
                    (float(u_obj) - u_ref) * z_cam / float(ctx.K[0, 0]),
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )
            dy_raw = float(np.dot(T_cb[:3, :3] @ d_cam, st.u_lat))
    z_want = float(m.xyz_base[2]) - float(cfg.oneshot_side_insertion_m)
    dz_reg = float(
        np.clip(
            z_want - float(zg_cur),
            -float(cfg.oneshot_z_down_limit_m),
            float(cfg.oneshot_z_up_limit_m),
        )
    )
    floor_z = _servo_live_floor_z(
        st, depth_img, getattr(m.pick, "mask", None), m.xyz_base,
    )
    dz_floor = (
        max(0.0, float(floor_z) - float(zg_cur))
        if floor_z is not None
        else 0.0
    )
    dz_eff = (
        max(dz_reg, float(floor_z) - float(zg_cur))
        if floor_z is not None
        else dz_reg
    )
    if diag_out is not None:
        diag_out.setdefault("u_obj_px", None)
        diag_out.setdefault("u_ref_px", None)
        diag_out.setdefault("z_cam_m", None)
        diag_out["dy_raw_m"] = float(dy_raw)
        diag_out["dz_reg_m"] = float(dz_reg)
        diag_out["dz_floor_m"] = float(dz_floor)
        diag_out["d_fwd_raw_m"] = float(d_fwd_raw)
        diag_out["d_fwd_eff_m"] = float(d_fwd_eff)
    return dy_raw, dz_reg, dz_eff, dz_floor, floor_z


def _servo_depth_fallback_measure(
    st: _ServoRunState,
    depth_img: Any,
    T_cb: np.ndarray,
    tgt: np.ndarray,
) -> Optional[FrameMeasure]:
    """RGB target_lost but depth usable -> pure-3D tabletop-protrusion."""
    ctx, cfg = st.ctx, st.cfg
    if not cfg.oneshot_depth_fallback or depth_img is None:
        return None
    try:
        meas = measure_protrusion_top_base(
            depth_img,
            ctx.K,
            T_cb,
            target_top_xyz=tgt,
            finger_gap_px=cfg.finger_gap_px,
            max_reassoc_px=cfg.max_reassoc_px,
        )
    except Exception as exc:
        print(f"[Servo][WARN] oneshot-2d: 深度兜底测量异常（{exc}）")
        return None
    if meas is None:
        return None
    print(
        "[Servo][WARN] oneshot-2d: RGB 未检出目标，"
        "启用 3D 深度桌面凸起兜底"
    )
    cpx = meas.get("center_px")
    ci = int(round(float(cpx[0]))) if cpx is not None else 0
    cj = int(round(float(cpx[1]))) if cpx is not None else 0
    rect = np.array(
        [[ci - 2, cj - 2], [ci + 2, cj - 2],
         [ci + 2, cj + 2], [ci - 2, cj + 2]],
        dtype=np.float32,
    )
    xyz = np.array(
        [float(meas["x"]), float(meas["y"]), float(meas["z_top"])],
        dtype=np.float64,
    )
    try:
        pos_cam = np.linalg.inv(T_cb[:3, :3]) @ (xyz - T_cb[:3, 3])
    except Exception:
        pos_cam = None
    pick = GraspPose(
        class_name=ctx.class_name,
        conf=None,
        bbox_xyxy=(ci - 2, cj - 2, ci + 2, cj + 2),
        center_px=(ci, cj),
        position=pos_cam,
        rotation=np.eye(3, dtype=np.float64),
        tcp_rotation=np.eye(3, dtype=np.float64),
        jaw_width_m=0.0,
        object_length_m=0.0,
        angle_deg=0.0,
        rect_points=rect,
        short_edge_points=np.array(
            [[ci - 2.0, float(cj)], [ci + 2.0, float(cj)]],
            dtype=np.float32,
        ),
        valid_depth_pixels=int(meas.get("n_used", 0)),
        mask=meas.get("mask"),
    )
    return FrameMeasure(
        pick=pick,
        xyz_base=xyz,
        source="depth_protrusion",
        T_cam2base=T_cb,
        predicted_px=predict_pixel(xyz, T_cb, ctx.K),
        grasps=[],
    )


def _servo_show_annotated(
    ctx: ServoContext,
    vis: Optional[np.ndarray],
    tag: str,
) -> None:
    cb = getattr(ctx, "on_annotated_frame", None)
    if cb is None or vis is None:
        return
    try:
        cb(np.asarray(vis), str(tag))
    except Exception:
        pass


def _servo_dwell_oneshot(ctx: ServoContext, min_s: float) -> Optional[dict[str, Any]]:
    if float(min_s) <= 0.0:
        return None
    if ctx.wait_still is not None:
        res = ctx.wait_still(float(min_s))
        ctx.estop_check()
        return res
    ctx.sleep(float(min_s))
    ctx.estop_check()
    return None


def _servo_grab_fresh_frame(
    ctx: ServoContext,
    drain_n: int = 0,
) -> tuple[Any, Any, dict[str, Any]]:
    for _ in range(max(0, int(drain_n))):
        ctx.get_frame()
        ctx.estop_check()
    color, depth = ctx.get_frame()
    return color, depth, {
        "frame_mono_s": round(float(time.monotonic()), 6),
        "drained_frames": int(drain_n),
    }


def _servo_iter_meta(
    frame_meta: Optional[dict[str, Any]],
    dwell: Optional[dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if frame_meta:
        out["frame_mono_s"] = frame_meta.get("frame_mono_s")
        out["drained_frames"] = frame_meta.get("drained_frames")
    if dwell:
        out["settle_s"] = dwell.get("elapsed_s")
        out["settle_ptp_deg"] = dwell.get("ptp_deg")
    return out


def _servo_rec(st: _ServoRunState, it_idx: int, *args: Any, **kwargs: Any) -> None:
    idx = int(it_idx)
    for k, v in _servo_iter_meta(
        st.frame_metas.get(idx), st.dwells.get(idx),
    ).items():
        kwargs.setdefault(k, v)
    st.logger.record_iter(idx, *args, **kwargs)


def _run_oneshot_plane2d_align(
    st: _ServoRunState,
    *,
    m: "FrameMeasure",
    depth: Any,
    vis0: Any,
    raw_axes: np.ndarray,
    dt_s: float,
    it: int,
    tool_x: np.ndarray,
    dy_raw: float,
    dz_eff: float,
    dz_floor: float,
    p2d_diag0: dict[str, Any],
) -> None:
    """Explicit pregrasp re-centring align leg + iter_1/iter_2 confirmation."""
    ctx, cfg, logger = st.ctx, st.cfg, st.logger
    xg, yg, zg, rxg, ryg, rzg = st.xg, st.yg, st.zg, st.rxg, st.ryg, st.rzg
    xp, yp, zp, rxp, ryp, rzp = st.xp, st.yp, st.zp, st.rxp, st.ryp, st.rzp

    _servo_show_annotated(ctx, vis0, "SERVO: ALIGN")
    adv_vec = (
        float(st.advance_tool_x_m) * st.R_g[:3, 0]
        if abs(float(st.advance_tool_x_m)) > 1e-9
        else np.zeros(3, dtype=np.float64)
    )
    dfwd_eff = float(p2d_diag0.get("d_fwd_eff_m", 0.0))
    horiz_norm = float(math.hypot(dy_raw, dfwd_eff))
    split_pending = bool(
        abs(dy_raw) > cfg.oneshot_limit_m
        or abs(dfwd_eff) > cfg.oneshot_limit_m
        or horiz_norm > cfg.oneshot_limit_m
    )
    if split_pending:
        dy_1 = float(0.5 * dy_raw)
        dfwd_1 = float(0.5 * dfwd_eff)
        h1_n = float(math.hypot(dy_1, dfwd_1))
        if h1_n > cfg.oneshot_limit_m and h1_n > 1e-9:
            sc = float(cfg.oneshot_limit_m) / h1_n
            dy_1 *= sc
            dfwd_1 *= sc
    else:
        dy_1 = float(dy_raw)
        dfwd_1 = float(dfwd_eff)
    step_1 = np.array(
        [
            dy_1 * float(st.u_lat[0]) + dfwd_1 * float(st.u_fwd[0]),
            dy_1 * float(st.u_lat[1]) + dfwd_1 * float(st.u_fwd[1]),
            float(dz_eff),
        ],
        dtype=np.float64,
    )
    if (
        float(np.linalg.norm(step_1)) < cfg.convergence_threshold_m
        and float(np.linalg.norm(adv_vec)) <= 1e-4
    ):
        _servo_show_annotated(ctx, vis0, "SERVO: CENTERED")
        _servo_rec(
            st, it, raw_axes, np.zeros(3, dtype=np.float64), dt_s, m.source,
            status="ok", center_px=m.pick.center_px,
            predicted_px=m.predicted_px, xyz_base_m=m.xyz_base,
            T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
        )
        st.converged = True
        st.reason = Termination.CONVERGED
        print("[Servo] oneshot-2d: 对正修正量处于死区——已居中")
        return

    if ctx.ik_precheck is not None and not ctx.ik_precheck(
        (xg + float(step_1[0]), yg + float(step_1[1]), zg + float(step_1[2]),
         rxg, ryg, rzg)
    ):
        step_half = np.array(
            [0.5 * float(step_1[0]), 0.5 * float(step_1[1]), float(step_1[2])],
            dtype=np.float64,
        )
        if (
            float(np.linalg.norm(step_half)) >= cfg.convergence_threshold_m
            and ctx.ik_precheck(
                (xg + float(step_half[0]), yg + float(step_half[1]),
                 zg + float(step_half[2]), rxg, ryg, rzg)
            )
        ):
            print("[Servo] oneshot-2d: 对正全量 IK 不可达，横向折半（Z 不折半）")
            step_1 = step_half
            split_pending = True
        elif dz_floor > 0.0 and ctx.ik_precheck(
            (xg, yg, zg + dz_floor, rxg, ryg, rzg)
        ):
            print("[Servo] oneshot-2d: 对正横向不可达，退化为纯 Z 安全抬升")
            step_1 = np.array([0.0, 0.0, dz_floor], dtype=np.float64)
            split_pending = True
        else:
            print("[Servo][WARN] oneshot-2d 对正修正点 IK 不可达，回退原 grasp6d")
            _servo_rec(
                st, it, raw_axes, np.zeros(3, dtype=np.float64), dt_s, m.source,
                note="ik_failed", status="ok", center_px=m.pick.center_px,
                predicted_px=m.predicted_px, xyz_base_m=m.xyz_base,
                T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
            )
            st.result_offset = (0.0, 0.0, float(dz_floor))
            st.result_applied = False
            st.reason = Termination.IK_FAILED
            return

    dur_1 = min(max(float(cfg.move_duration_s), 0.20), 1.0)
    adv_1 = np.zeros(3, dtype=np.float64) if split_pending else adv_vec
    if not ctx.move(
        (
            xp + float(step_1[0]) + float(adv_1[0]),
            yp + float(step_1[1]) + float(adv_1[1]),
            zp + float(step_1[2]) + float(adv_1[2]),
            rxp, ryp, rzp,
        ),
        dur_1,
    ):
        st.cum = step_1.copy()
        st.cum_norm = float(np.linalg.norm(step_1))
        st.converged = True
        st.reason = Termination.CONVERGED
        _servo_rec(
            st, it, raw_axes, step_1, dt_s, m.source,
            note="pregrasp_move_refused", status="ok",
            center_px=m.pick.center_px, predicted_px=m.predicted_px,
            xyz_base_m=m.xyz_base, T_cam2base=m.T_cam2base,
            plane2d_diag=p2d_diag0,
        )
        print("[Servo][WARN] oneshot-2d: pregrasp 对正移动被拒——偏移转交 S7 终点修正")
        return

    ctx.wait_motion(dur_1)
    skip_confirm_1 = (cfg.oneshot_confirm_mode == "split_only" and not split_pending)
    st.dwells[1] = None if skip_confirm_1 else _servo_dwell_oneshot(ctx, cfg.oneshot_settle_s)
    st.cum = step_1.copy()
    st.cum_norm = float(np.linalg.norm(step_1))
    st.pre_moved = True
    st.land_adv_done = bool(float(np.linalg.norm(adv_1)) > 1e-9)
    if not ctx.feedback_ok():
        _servo_rec(
            st, it, raw_axes, step_1, dt_s, m.source,
            note="feedback_lost", status="ok", center_px=m.pick.center_px,
            predicted_px=m.predicted_px, xyz_base_m=m.xyz_base,
            T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
        )
        st.reason = Termination.FEEDBACK_LOST
        return

    _servo_rec(
        st, it, raw_axes, step_1, dt_s, m.source,
        note="pregrasp_align", status="ok", center_px=m.pick.center_px,
        predicted_px=m.predicted_px, xyz_base_m=m.xyz_base,
        T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
    )
    print(
        "[Servo] oneshot-2d: pregrasp 对正移动 "
        f"{np.round(step_1 * 1000, 1).tolist()}mm"
        + ("（半步，待确认帧）" if split_pending else "")
    )
    if skip_confirm_1:
        _servo_show_annotated(ctx, vis0, "SERVO: CENTERED")
        st.converged = True
        st.reason = Termination.CONVERGED
        return

    # ---- iter_1: confirmation frame ----
    st.iterations_done = 2
    t_c1 = time.monotonic()
    color2, depth2, f1_meta = _servo_grab_fresh_frame(ctx, cfg.oneshot_drain_frames)
    st.frame_metas[1] = f1_meta
    if color2 is None or depth2 is None:
        _servo_rec(
            st, 1, None, None, time.monotonic() - t_c1, None,
            note="frame_failed", status="frame_failed",
        )
        st.converged = True
        st.reason = Termination.CONVERGED
        print("[Servo][WARN] oneshot-2d: 确认帧取帧失败——保留已对正位移进入 S7")
        return

    logger.save_frame(1, color2, depth2)
    T_cb2 = np.asarray(ctx.cam_to_base(), dtype=np.float64)
    target_cur = np.array(
        [float(st.target[0]) + float(st.cum[0]),
         float(st.target[1]) + float(st.cum[1]),
         float(st.target[2])],
        dtype=np.float64,
    )
    diag2: dict[str, Any] = {}
    m2 = measure_object_base(
        color2,
        depth2,
        detect=ctx.detect,
        K=ctx.K,
        T_cam2base=T_cb2,
        class_name=ctx.class_name,
        target_top_xyz=target_cur,
        max_reassoc_px=cfg.max_reassoc_px,
        depth_quantile=ctx.depth_quantile,
        sources=ctx.allowed_sources,
        any_class=True,
        diag_out=diag2,
        erode_px=ctx.mask_erode_px,
        top_band_m=ctx.top_band_m,
        min_cloud_points=ctx.min_cloud_points,
    )
    dt2 = time.monotonic() - t_c1
    if m2 is None:
        m2 = _servo_depth_fallback_measure(st, depth2, T_cb2, target_cur)
    if m2 is None:
        vis2 = logger.save_annotated(
            1, color2, None, cfg.ref_px,
            grasps=diag2.get("grasps"), predicted_px=diag2.get("predicted_px"),
            finger_gap_px=cfg.finger_gap_px,
        )
        _servo_show_annotated(ctx, vis2, "SERVO: CONFIRM")
        _servo_rec(
            st, 1, None, None, dt2, None,
            note="target_lost_confirm", status="target_lost",
            predicted_px=diag2.get("predicted_px"),
            detections=diag2.get("detections", []),
        )
        st.converged = True
        st.reason = Termination.CONVERGED
        return

    vis2 = logger.save_annotated(
        1, color2, m2, cfg.ref_px, finger_gap_px=cfg.finger_gap_px,
    )
    zg_cur = zg + float(st.cum[2])
    p2d_diag1: dict[str, Any] = {}
    dy_rem, dz_reg2, dz_eff2, _dz_floor2, floor_z2 = _servo_measure_plane2d(
        st, m2, depth2, T_cb2, zg_cur, target_cur, diag_out=p2d_diag1,
    )
    raw3_c = filter_axes(m2.xyz_base - target_cur, cfg.adjust_axes)
    p2d_diag1["dx_tool_x_m"] = float(
        raw3_c[0] * float(tool_x[0]) + raw3_c[1] * float(tool_x[1])
    )
    dfwd_rem = float(p2d_diag1.get("d_fwd_eff_m", 0.0))
    res2 = float(math.sqrt(dy_rem * dy_rem + dfwd_rem * dfwd_rem + dz_eff2 * dz_eff2))
    resid_arr = np.array([dfwd_rem, dy_rem, dz_eff2], dtype=np.float64)
    confirm_thr = (
        float(cfg.oneshot_confirm_threshold_m)
        if not split_pending
        else float(cfg.convergence_threshold_m)
    )
    if not split_pending and res2 < confirm_thr:
        _servo_show_annotated(ctx, vis2, "SERVO: CENTERED")
        _servo_rec(
            st, 1, resid_arr, np.zeros(3, dtype=np.float64), dt2, m2.source,
            status="ok", center_px=m2.pick.center_px,
            predicted_px=m2.predicted_px, xyz_base_m=m2.xyz_base,
            T_cam2base=m2.T_cam2base, plane2d_diag=p2d_diag1,
        )
        st.converged = True
        st.reason = Termination.CONVERGED
        print(f"[Servo] oneshot-2d: 确认帧残余 {res2 * 1000:.1f}mm < 死区——已居中")
        return

    _servo_show_annotated(ctx, vis2, "SERVO: CONFIRM")
    dy_2 = float(np.clip(dy_rem, -cfg.oneshot_limit_m, cfg.oneshot_limit_m))
    dfwd_2 = float(np.clip(dfwd_rem, -cfg.oneshot_limit_m, cfg.oneshot_limit_m))
    h2_n = float(math.hypot(dy_2, dfwd_2))
    if cfg.oneshot_limit_m > 0.0 and h2_n > cfg.oneshot_limit_m and h2_n > 1e-9:
        sc2 = float(cfg.oneshot_limit_m) / h2_n
        dy_2 *= sc2
        dfwd_2 *= sc2
    remain = max(0.0, float(cfg.cumulative_limit_m) - st.cum_norm)
    v2 = np.array([dy_2, dfwd_2, dz_reg2], dtype=np.float64)
    n2 = float(np.linalg.norm(v2))
    if remain <= 0.0:
        v2 = np.zeros(3, dtype=np.float64)
    elif n2 > remain:
        v2 = v2 * (remain / n2)
    dz_2 = (
        max(float(v2[2]), float(floor_z2) - zg_cur)
        if floor_z2 is not None
        else float(v2[2])
    )
    step_2 = np.array(
        [
            float(v2[0]) * float(st.u_lat[0]) + float(v2[1]) * float(st.u_fwd[0]),
            float(v2[0]) * float(st.u_lat[1]) + float(v2[1]) * float(st.u_fwd[1]),
            dz_2,
        ],
        dtype=np.float64,
    )
    adv_rem = np.zeros(3, dtype=np.float64) if st.land_adv_done else adv_vec
    if (
        float(np.linalg.norm(step_2)) < confirm_thr
        and float(np.linalg.norm(adv_rem)) <= 1e-4
    ):
        _servo_rec(
            st, 1, resid_arr, np.zeros(3, dtype=np.float64), dt2, m2.source,
            note="resid_deadband", status="ok", center_px=m2.pick.center_px,
            predicted_px=m2.predicted_px, xyz_base_m=m2.xyz_base,
            T_cam2base=m2.T_cam2base, plane2d_diag=p2d_diag1,
        )
        st.converged = True
        st.reason = Termination.CONVERGED
        return

    cand6d_2 = (
        xg + float(st.cum[0]) + float(step_2[0]),
        yg + float(st.cum[1]) + float(step_2[1]),
        zg + float(st.cum[2]) + float(step_2[2]),
        rxg, ryg, rzg,
    )
    if ctx.ik_precheck is not None and not ctx.ik_precheck(cand6d_2):
        _servo_rec(
            st, 1, resid_arr, np.zeros(3, dtype=np.float64), dt2, m2.source,
            note="resid_ik_failed", status="ok", center_px=m2.pick.center_px,
            predicted_px=m2.predicted_px, xyz_base_m=m2.xyz_base,
            T_cam2base=m2.T_cam2base, plane2d_diag=p2d_diag1,
        )
        print("[Servo][WARN] oneshot-2d: 残余补齐 IK 不可达——保留已对正位移")
        st.converged = True
        st.reason = Termination.CONVERGED
        return

    if not ctx.move(
        (
            xp + float(st.cum[0]) + float(step_2[0]) + float(adv_vec[0]),
            yp + float(st.cum[1]) + float(step_2[1]) + float(adv_vec[1]),
            zp + float(st.cum[2]) + float(step_2[2]) + float(adv_vec[2]),
            rxp, ryp, rzp,
        ),
        dur_1,
    ):
        _servo_rec(
            st, 1, resid_arr, np.zeros(3, dtype=np.float64), dt2, m2.source,
            note="resid_move_refused", status="ok", center_px=m2.pick.center_px,
            predicted_px=m2.predicted_px, xyz_base_m=m2.xyz_base,
            T_cam2base=m2.T_cam2base, plane2d_diag=p2d_diag1,
        )
        print("[Servo][WARN] oneshot-2d: 残余补齐移动被拒——保留已对正位移")
        st.converged = True
        st.reason = Termination.CONVERGED
        return

    ctx.wait_motion(dur_1)
    skip_final_confirm = (cfg.oneshot_confirm_mode == "split_only")
    st.dwells[2] = (
        None if skip_final_confirm else _servo_dwell_oneshot(ctx, cfg.oneshot_settle_s)
    )
    st.cum = st.cum + step_2
    st.cum_norm = float(np.linalg.norm(st.cum))
    st.land_adv_done = st.land_adv_done or bool(float(np.linalg.norm(adv_rem)) > 1e-9)
    if not ctx.feedback_ok():
        _servo_rec(
            st, 1, resid_arr, step_2, dt2, m2.source,
            note="feedback_lost", status="ok", center_px=m2.pick.center_px,
            predicted_px=m2.predicted_px, xyz_base_m=m2.xyz_base,
            T_cam2base=m2.T_cam2base, plane2d_diag=p2d_diag1,
        )
        st.reason = Termination.FEEDBACK_LOST
        return

    _servo_rec(
        st, 1, resid_arr, step_2, dt2, m2.source,
        note="pregrasp_align_resid", status="ok", center_px=m2.pick.center_px,
        predicted_px=m2.predicted_px, xyz_base_m=m2.xyz_base,
        T_cam2base=m2.T_cam2base, plane2d_diag=p2d_diag1,
    )
    print(f"[Servo] oneshot-2d: 残余补齐移动 {np.round(step_2 * 1000, 1).tolist()}mm")
    if skip_final_confirm:
        st.converged = True
        st.reason = Termination.CONVERGED
        return

    # ---- iter_2: final confirmation frame ----
    st.iterations_done = 3
    t_c2 = time.monotonic()
    color3, depth3, f2_meta = _servo_grab_fresh_frame(ctx, cfg.oneshot_drain_frames)
    st.frame_metas[2] = f2_meta
    if color3 is not None and depth3 is not None:
        logger.save_frame(2, color3, depth3)
        T_cb3 = np.asarray(ctx.cam_to_base(), dtype=np.float64)
        diag3: dict[str, Any] = {}
        target_cur2 = np.array(
            [float(st.target[0]) + float(st.cum[0]),
             float(st.target[1]) + float(st.cum[1]),
             float(st.target[2])],
            dtype=np.float64,
        )
        m3 = measure_object_base(
            color3,
            depth3,
            detect=ctx.detect,
            K=ctx.K,
            T_cam2base=T_cb3,
            class_name=ctx.class_name,
            target_top_xyz=target_cur2,
            max_reassoc_px=cfg.max_reassoc_px,
            depth_quantile=ctx.depth_quantile,
            sources=ctx.allowed_sources,
            any_class=True,
            diag_out=diag3,
            erode_px=ctx.mask_erode_px,
            top_band_m=ctx.top_band_m,
            min_cloud_points=ctx.min_cloud_points,
        )
        dt3 = time.monotonic() - t_c2
        if m3 is not None:
            vis3 = logger.save_annotated(
                2, color3, m3, cfg.ref_px, finger_gap_px=cfg.finger_gap_px,
            )
            _servo_show_annotated(ctx, vis3, "SERVO: CENTERED")
            p2d_diag2: dict[str, Any] = {}
            dy3, _dzr3, dz_e3, _dzf3, _fz3 = _servo_measure_plane2d(
                st, m3, depth3, T_cb3, zg + float(st.cum[2]), target_cur2,
                diag_out=p2d_diag2,
            )
            raw3_f = filter_axes(m3.xyz_base - target_cur2, cfg.adjust_axes)
            p2d_diag2["dx_tool_x_m"] = float(
                raw3_f[0] * float(tool_x[0]) + raw3_f[1] * float(tool_x[1])
            )
            res3 = float(math.hypot(dy3, dz_e3))
            _servo_rec(
                st, 2, np.array([0.0, dy3, dz_e3], dtype=np.float64),
                np.zeros(3, dtype=np.float64), dt3, m3.source,
                note=f"final_resid {res3 * 1000:.1f}mm", status="ok",
                center_px=m3.pick.center_px, predicted_px=m3.predicted_px,
                xyz_base_m=m3.xyz_base, T_cam2base=m3.T_cam2base,
                plane2d_diag=p2d_diag2,
            )
            print(f"[Servo] oneshot-2d: 终帧残余 {res3 * 1000:.1f}mm")
        else:
            vis3 = logger.save_annotated(
                2, color3, None, cfg.ref_px,
                grasps=diag3.get("grasps"), predicted_px=diag3.get("predicted_px"),
                finger_gap_px=cfg.finger_gap_px,
            )
            _servo_show_annotated(ctx, vis3, "SERVO: CONFIRM")
            _servo_rec(
                st, 2, None, None, dt3, None,
                note="target_lost_final", status="target_lost",
                predicted_px=diag3.get("predicted_px"),
                detections=diag3.get("detections", []),
            )
    st.converged = True
    st.reason = Termination.CONVERGED


def _run_oneshot_servo(st: _ServoRunState) -> None:
    """S6 oneshot mode: one still frame (plus optional plane2d align loop)."""
    ctx, cfg, logger = st.ctx, st.cfg, st.logger
    xg, yg, zg, rxg, ryg, rzg = st.xg, st.yg, st.zg, st.rxg, st.ryg, st.rzg
    st.dwells[0] = (
        _servo_dwell_oneshot(ctx, cfg.oneshot_settle_s) if not st.dry_run else None
    )
    diag: dict[str, Any] = {}
    t_iter0 = time.monotonic()
    color = depth = None
    for attempt in range(max(1, int(cfg.max_frame_failures))):
        st.iterations_done = attempt + 1
        color, depth, fmeta = _servo_grab_fresh_frame(ctx, cfg.oneshot_drain_frames)
        if color is None or depth is None:
            _servo_rec(
                st, attempt, None, None, time.monotonic() - t_iter0, None,
                note="frame_failed", status="frame_failed",
                **_servo_iter_meta(fmeta, st.dwells.get(0)),
            )
            print(f"[Servo][WARN] oneshot: 相机取帧失败 ({attempt + 1}/{cfg.max_frame_failures})")
            continue
        st.frame_metas[0] = fmeta
        break

    if color is None or depth is None:
        floor_z = _servo_live_floor_z(st, depth, None, st.target)
        dz_floor = max(0.0, floor_z - zg) if floor_z is not None else 0.0
        if dz_floor > 0.0:
            applied = False
            if ctx.ik_precheck is None or ctx.ik_precheck(
                (xg, yg, zg + dz_floor, rxg, ryg, rzg)
            ):
                st.cum = np.array([0.0, 0.0, dz_floor], dtype=np.float64)
                st.cum_norm = float(dz_floor)
                applied = True
                print(
                    f"[Servo] oneshot-2d: 取帧失败但桌面硬下界触发，"
                    f"纯 Z 安全抬升 {dz_floor * 1000:.1f}mm"
                )
            else:
                print("[Servo][WARN] oneshot-2d: 取帧失败且纯 Z 抬升 IK 不可达——不施加偏移")
            st.result_offset = (0.0, 0.0, float(dz_floor))
            st.result_applied = applied
        st.reason = Termination.FRAME_FAILED
        return

    it = st.iterations_done - 1
    logger.save_frame(it, color, depth)
    T_cam2base = np.asarray(ctx.cam_to_base(), dtype=np.float64)
    m = measure_object_base(
        color,
        depth,
        detect=ctx.detect,
        K=ctx.K,
        T_cam2base=T_cam2base,
        class_name=ctx.class_name,
        target_top_xyz=st.target,
        max_reassoc_px=cfg.max_reassoc_px,
        depth_quantile=ctx.depth_quantile,
        sources=ctx.allowed_sources,
        any_class=True,
        diag_out=diag,
        erode_px=ctx.mask_erode_px,
        top_band_m=ctx.top_band_m,
        min_cloud_points=ctx.min_cloud_points,
    )
    if m is None:
        m = _servo_depth_fallback_measure(st, depth, T_cam2base, st.target)
    if m is None:
        logger.save_annotated(
            it, color, None, cfg.ref_px,
            grasps=diag.get("grasps"), predicted_px=diag.get("predicted_px"),
        )
        _servo_rec(
            st, it, None, None, time.monotonic() - t_iter0, None,
            note="target_lost", status="target_lost",
            predicted_px=diag.get("predicted_px"),
            detections=diag.get("detections", []),
        )
        print("[Servo][WARN] oneshot: 目标丢失，按原 grasp6d 抓取")
        floor_z = _servo_live_floor_z(st, depth, None, st.target)
        dz_floor = max(0.0, floor_z - zg) if floor_z is not None else 0.0
        if dz_floor > 0.0:
            applied = False
            if ctx.ik_precheck is None or ctx.ik_precheck(
                (xg, yg, zg + dz_floor, rxg, ryg, rzg)
            ):
                st.cum = np.array([0.0, 0.0, dz_floor], dtype=np.float64)
                st.cum_norm = float(dz_floor)
                applied = True
                print(
                    f"[Servo] oneshot-2d: 目标丢失但桌面硬下界触发，"
                    f"纯 Z 安全抬升 {dz_floor * 1000:.1f}mm"
                )
            else:
                print("[Servo][WARN] oneshot-2d: 目标丢失且纯 Z 抬升 IK 不可达——不施加偏移")
            st.result_offset = (0.0, 0.0, float(dz_floor))
            st.result_applied = applied
        st.reason = Termination.TARGET_LOST
        return

    vis0 = logger.save_annotated(
        it, color, m, cfg.ref_px, finger_gap_px=cfg.finger_gap_px,
    )
    jw_raw = getattr(m.pick, "jaw_width_m", None)
    st.last_jaw_width_m = (
        float(jw_raw)
        if (
            getattr(m.pick, "is_valid", False)
            and jw_raw is not None
            and math.isfinite(float(jw_raw))
            and float(jw_raw) > 0.0
        )
        else None
    )
    conf_raw = getattr(m.pick, "conf", None)
    st.last_pick_conf = (
        float(conf_raw)
        if (conf_raw is not None and math.isfinite(float(conf_raw)))
        else None
    )

    if cfg.offset_source == "hand_eye":
        raw3 = filter_axes(m.xyz_base - st.target, cfg.adjust_axes)
    else:
        has_depth = (
            m.pick.is_valid
            and getattr(m.pick, "position", None) is not None
            and float(m.pick.position[2]) > 0.0
        )
        raw3 = pixel_ref_offset(
            m.pick.center_px,
            cfg.ref_px,
            float(m.pick.position[2]) if has_depth else None,
            ctx.K,
            T_cam2base[:3, :3],
            known_z_m=float(st.target[2]),
            T_cam2base=T_cam2base,
            fallback_point_base=st.target,
        )
    raw_axes = raw3[: st.n_axes]
    raw_norm = float(np.linalg.norm(raw3))
    st.last_raw_norm = raw_norm
    dt_s = time.monotonic() - t_iter0

    dz_floor = 0.0
    p2d_diag0: Optional[dict[str, Any]] = None

    if not st.plane2d and raw_norm < cfg.convergence_threshold_m:
        _servo_rec(
            st, it, raw_axes, np.zeros(st.result_n, dtype=np.float64), dt_s, m.source,
            status="ok", center_px=m.pick.center_px, predicted_px=m.predicted_px,
            xyz_base_m=m.xyz_base, T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
        )
        st.converged = True
        st.reason = Termination.CONVERGED
        print(
            f"[Servo] oneshot: 已在死区 err={raw_norm * 1000:.1f}mm "
            f"(< {cfg.convergence_threshold_m * 1000:.1f}mm)"
        )
        return

    if st.plane2d:
        tool_x = st.R_g[:3, 0]
        dx_t = float(raw3[0] * float(tool_x[0]) + raw3[1] * float(tool_x[1]))
        p2d_diag0 = {}
        dy_raw, _dz_reg, dz_eff, dz_floor, _floor_z = _servo_measure_plane2d(
            st, m, depth, T_cam2base, zg, st.target, diag_out=p2d_diag0,
        )
        p2d_diag0["dx_tool_x_m"] = float(dx_t)
        z_top_live = float(m.xyz_base[2])
        dfwd_raw = float(p2d_diag0.get("d_fwd_raw_m", 0.0))
        dfwd_eff = float(p2d_diag0.get("d_fwd_eff_m", 0.0))
        fwd_msg = (
            f"fwd={dfwd_raw * 1000:+.1f}->{dfwd_eff * 1000:+.1f}mm"
            if (cfg.oneshot_fwd_limit_m > 0.0 or (cfg.oneshot_bwd_limit_m or 0.0) > 0.0)
            else f"tool_x 锁定 {dx_t * 1000:+.1f}mm（不修）"
        )
        print(
            f"[Servo] oneshot-2d: {fwd_msg} "
            f"tool_y={dy_raw * 1000:+.1f}mm z_top={z_top_live * 1000:.1f}mm "
            f"dz={dz_eff * 1000:+.1f}mm floor={dz_floor * 1000:.1f}mm"
        )
        if cfg.oneshot_align_move and not st.dry_run:
            _run_oneshot_plane2d_align(
                st,
                m=m, depth=depth, vis0=vis0, raw_axes=raw_axes, dt_s=dt_s, it=it,
                tool_x=tool_x, dy_raw=dy_raw, dz_eff=dz_eff, dz_floor=dz_floor,
                p2d_diag0=p2d_diag0,
            )
            return

        dy_t = dy_raw
        dfwd_t = dfwd_eff
        if cfg.oneshot_limit_m > 0:
            dy_t = float(np.clip(dy_t, -cfg.oneshot_limit_m, cfg.oneshot_limit_m))
            dfwd_t = float(np.clip(dfwd_t, -cfg.oneshot_limit_m, cfg.oneshot_limit_m))
            hn = float(math.hypot(dy_t, dfwd_t))
            if hn > cfg.oneshot_limit_m and hn > 1e-9:
                sc = float(cfg.oneshot_limit_m) / hn
                dy_t *= sc
                dfwd_t *= sc
        step = np.array(
            [
                dy_t * float(st.u_lat[0]) + dfwd_t * float(st.u_fwd[0]),
                dy_t * float(st.u_lat[1]) + dfwd_t * float(st.u_fwd[1]),
                dz_eff,
            ],
            dtype=np.float64,
        )
        if float(np.linalg.norm(step)) < cfg.convergence_threshold_m:
            _servo_rec(
                st, it, raw_axes, np.zeros(3, dtype=np.float64), dt_s, m.source,
                status="ok", center_px=m.pick.center_px, predicted_px=m.predicted_px,
                xyz_base_m=m.xyz_base, T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
            )
            st.converged = True
            st.reason = Termination.CONVERGED
            print("[Servo] oneshot-2d: 平面修正量处于死区——已收敛")
            return
    else:
        step = clamp_norm(raw3, cfg.oneshot_limit_m)

    if st.dry_run:
        step_log = step if st.plane2d else step[: st.n_axes]
        _servo_rec(
            st, it, raw_axes, step_log, dt_s, m.source,
            note="dry_run", status="ok", center_px=m.pick.center_px,
            predicted_px=m.predicted_px, xyz_base_m=m.xyz_base,
            T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
        )
        print(
            f"[Servo][dry-run] oneshot: raw={np.round(raw_axes * 1000, 1).tolist()}mm "
            f"step={np.round(step_log * 1000, 1).tolist()}mm ({m.source})"
        )
        st.reason = Termination.DRY_RUN
        return

    if ctx.ik_precheck is not None:
        cand6d = (xg + float(step[0]), yg + float(step[1]), zg + float(step[2]),
                  rxg, ryg, rzg)
        if not ctx.ik_precheck(cand6d):
            if st.plane2d:
                step_half = np.array(
                    [0.5 * float(step[0]), 0.5 * float(step[1]), float(step[2])],
                    dtype=np.float64,
                )
                cand6d_h = (
                    xg + float(step_half[0]), yg + float(step_half[1]),
                    zg + float(step_half[2]), rxg, ryg, rzg,
                )
                if (
                    float(np.linalg.norm(step_half)) >= cfg.convergence_threshold_m
                    and ctx.ik_precheck(cand6d_h)
                ):
                    print("[Servo] oneshot-2d: 全量修正 IK 不可达，横向折半（Z 不折半）")
                    step = step_half
                elif dz_floor > 0.0 and ctx.ik_precheck(
                    (xg, yg, zg + dz_floor, rxg, ryg, rzg)
                ):
                    print("[Servo] oneshot-2d: 横向修正不可达，退化为纯 Z 安全抬升")
                    step = np.array([0.0, 0.0, dz_floor], dtype=np.float64)
                else:
                    print("[Servo][WARN] oneshot-2d 修正点 IK 不可达，回退原 grasp6d")
                    _servo_rec(
                        st, it, raw_axes, np.zeros(3, dtype=np.float64), dt_s, m.source,
                        note="ik_failed", status="ok", center_px=m.pick.center_px,
                        predicted_px=m.predicted_px, xyz_base_m=m.xyz_base,
                        T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
                    )
                    st.result_offset = (0.0, 0.0, float(dz_floor))
                    st.result_applied = False
                    st.reason = Termination.IK_FAILED
                    return
            else:
                half = 0.5 * step
                cand6d_h = (
                    xg + float(half[0]), yg + float(half[1]),
                    zg + float(half[2]), rxg, ryg, rzg,
                )
                if (
                    float(np.linalg.norm(half)) >= cfg.convergence_threshold_m
                    and ctx.ik_precheck(cand6d_h)
                ):
                    print("[Servo] oneshot: 全量修正 IK 不可达，采用折半修正")
                    step = half
                else:
                    print("[Servo][WARN] oneshot 修正点 IK 不可达，回退原 grasp6d")
                    _servo_rec(
                        st, it, raw_axes, np.zeros(st.n_axes, dtype=np.float64), dt_s, m.source,
                        note="ik_failed", status="ok", center_px=m.pick.center_px,
                        predicted_px=m.predicted_px, xyz_base_m=m.xyz_base,
                        T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
                    )
                    st.reason = Termination.IK_FAILED
                    return

    st.cum = step.copy()
    st.cum_norm = float(np.linalg.norm(step))
    st.converged = True
    st.reason = Termination.CONVERGED
    step_log = step if st.plane2d else step[: st.n_axes]
    _servo_rec(
        st, it, raw_axes, step_log, dt_s, m.source,
        status="ok", center_px=m.pick.center_px, predicted_px=m.predicted_px,
        xyz_base_m=m.xyz_base, T_cam2base=m.T_cam2base, plane2d_diag=p2d_diag0,
    )
    print(
        f"[Servo] oneshot: raw={np.round(raw_axes * 1000, 1).tolist()}mm "
        f"修正={np.round(step_log * 1000, 1).tolist()}mm ({m.source})"
    )


def run_visual_servo(
    ctx: ServoContext,
    cfg: ServoConfig,
    *,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    insertion_depth_m: float,
    logger: ServoLogger,
    dry_run: bool = False,
    z_lift_m: float = 0.0,
    object_top_xyz: Optional[Any] = None,
    # 2026-11-23 Phase-4 T4 (j1_aim_direct): deterministic geometric land
    # advance = d_land - d_cand. The single joint-PTP drop landed the arm
    # at pre6d_land = pre6d - this*tool_x; the same scalar is merged into
    # the executed align moves so the arm ends at pre6d + correction while
    # res.offset keeps a strictly-zero tool_x projection. Pure scalar —
    # never derived from the S6 point-cloud dx_tool_x channel.
    advance_tool_x_m: float = 0.0,
) -> ServoResult:
    """Execute the close-range visual servo loop at the pregrasp pose."""
    logger.set_config(cfg)
    n_axes = len(cfg.adjust_axes)
    xg, yg, zg, rxg, ryg, rzg = (float(v) for v in grasp6d)
    xp, yp, zp, rxp, ryp, rzp = (float(v) for v in pre6d)
    cmd_pre_xyz = np.array([xp, yp, zp], dtype=np.float64)
    cmd_pre_rpy = (rxp, ryp, rzp)
    if object_top_xyz is not None:
        target = _require_finite("object_top_xyz", object_top_xyz).reshape(3).copy()
    else:
        target = object_ref_from_grasp6d(grasp6d, insertion_depth_m, z_lift_m=z_lift_m)

    plane2d = bool(
        cfg.mode == "oneshot"
        and cfg.oneshot_plane_2d
        and cfg.offset_source == "hand_eye"
    )
    result_n = 3 if plane2d else n_axes
    R_g = pose6d_to_mat4(0.0, 0.0, 0.0, rxg, ryg, rzg) if plane2d else None
    palm_drop = palm_housing_floor_drop_m(R_g) if R_g is not None else 0.0
    tip_drop = (
        max(
            0.0,
            float(
                -np.min(
                    (
                        FingerGeom(
                            half_span_m=float(ctx.finger_half_span_m),
                            beyond_tcp_m=float(ctx.fingertip_beyond_tcp_m),
                            half_thickness_m=float(ctx.finger_half_thickness_m),
                        ).points_local()
                        @ R_g[:3, :3].T
                    )[:, 2]
                )
            ),
        )
        if R_g is not None else 0.0
    )
    u_lat = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if R_g is not None:
        _ty = R_g[:3, 1]
        _un = float(math.hypot(float(_ty[0]), float(_ty[1])))
        if _un > 1e-9:
            u_lat = np.array([float(_ty[0]) / _un, float(_ty[1]) / _un, 0.0], dtype=np.float64)
        else:
            u_lat = np.array([float(_ty[0]), float(_ty[1]), 0.0], dtype=np.float64)
        _tx = R_g[:3, 0]
        _fn = float(math.hypot(float(_tx[0]), float(_tx[1])))
        if _fn > 1e-9:
            u_fwd = np.array([float(_tx[0]) / _fn, float(_tx[1]) / _fn, 0.0], dtype=np.float64)
        else:
            u_fwd = np.zeros(3, dtype=np.float64)

    st = _ServoRunState(
        ctx=ctx, cfg=cfg, logger=logger, dry_run=dry_run,
        advance_tool_x_m=advance_tool_x_m, n_axes=n_axes,
        xg=xg, yg=yg, zg=zg, rxg=rxg, ryg=ryg, rzg=rzg,
        xp=xp, yp=yp, zp=zp, rxp=rxp, ryp=ryp, rzp=rzp,
        cmd_pre_xyz=cmd_pre_xyz, cmd_pre_rpy=cmd_pre_rpy, target=target,
        plane2d=plane2d, result_n=result_n, R_g=R_g,
        palm_drop=palm_drop, tip_drop=tip_drop, u_lat=u_lat,
        cum=np.zeros(3, dtype=np.float64),
        u_fwd=u_fwd,
    )

    try:
        if not dry_run and not ctx.estop_present():
            print("[Servo][ERROR] E-Stop 未安装或未激活，拒绝执行伺服运动")
            st.reason = Termination.ESTOP_INACTIVE
            return _servo_make_result(st)

        if not dry_run and not ctx.feedback_ok():
            print("[Servo][ERROR] 机械臂反馈无效，拒绝执行伺服运动")
            st.reason = Termination.FEEDBACK_LOST
            return _servo_make_result(st)

        if cfg.mode != "oneshot":
            raise ServoConfigError(f"mode: 仅允许 {SERVO_MODES}，当前为 {cfg.mode!r}")
        _run_oneshot_servo(st)

        return _servo_make_result(st)
    except BaseException:
        # EStopAbort (and any unexpected abort) still gets written to servo_log.json.
        st.reason = Termination.ESTOP
        raise
    finally:
        logger.write_summary(_servo_make_result(st))


def depth_wrap_check(
    ctx: ServoContext,
    cfg: ServoConfig,
    *,
    grasp6d: tuple[float, ...],
    insertion_depth_m: float,
    z_lift_m: float = 0.0,
    object_top_xyz: Optional[Any] = None,
    color: Optional[np.ndarray] = None,
    depth: Optional[np.ndarray] = None,
    measure: Optional[FrameMeasure] = None,
    T_cam2base: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    """Run FK fingertip vs depth point-cloud wrap check at the current grasp pose."""
    if ctx.get_tcp_pose is None:
        return None
    T_tcp_raw = ctx.get_tcp_pose()
    if T_tcp_raw is None:
        return None
    T_tcp = np.asarray(T_tcp_raw, dtype=np.float64)

    if color is None or depth is None:
        color, depth = ctx.get_frame()
        if color is None or depth is None:
            return {"pass": False, "status": "no_frame", "conf": None}

    if T_cam2base is None:
        T_cam2base = np.asarray(ctx.cam_to_base(), dtype=np.float64)

    if measure is None:
        if object_top_xyz is not None:
            target_top = _require_finite("object_top_xyz", object_top_xyz).reshape(3)
        else:
            target_top = object_ref_from_grasp6d(
                grasp6d, insertion_depth_m, z_lift_m=z_lift_m
            )
        measure = measure_object_base(
            color,
            depth,
            detect=ctx.detect,
            K=ctx.K,
            T_cam2base=T_cam2base,
            class_name=ctx.class_name,
            target_top_xyz=target_top,
            max_reassoc_px=cfg.max_reassoc_px,
            depth_quantile=ctx.depth_quantile,
            sources=ctx.allowed_sources,
            any_class=True,
            erode_px=ctx.mask_erode_px,
            top_band_m=ctx.top_band_m,
            min_cloud_points=ctx.min_cloud_points,
        )
        if measure is None:
            return {"pass": False, "status": "no_target", "conf": None}

    if not measure.pick.is_valid or getattr(measure.pick, "mask", None) is None:
        return {
            "pass": False,
            "status": "no_cloud",
            "conf": float(measure.pick.conf),
        }

    meas = measure_top_surface_base(
        depth,
        measure.pick.mask,
        ctx.K,
        T_cam2base,
        erode_px=ctx.mask_erode_px,
        band_m=ctx.top_band_m,
        min_points=ctx.min_cloud_points,
    )
    pts = mask_cloud_base(
        depth,
        measure.pick.mask,
        ctx.K,
        T_cam2base,
        erode_px=ctx.mask_erode_px,
        min_points=ctx.min_cloud_points,
    )
    if meas is None or pts is None:
        return {
            "pass": False,
            "status": "insufficient_cloud",
            "conf": float(measure.pick.conf),
        }

    T_cmd = pose6d_to_mat4(*grasp6d)
    geom = depth_wrap_check_geom(
        T_tcp,
        pts,
        meas["z_top"],
        fingertip_beyond_tcp_m=ctx.fingertip_beyond_tcp_m,
        finger_half_span_m=ctx.finger_half_span_m,
        table_z_m=ctx.table_z_m,
        fingertip_clearance_m=ctx.fingertip_clearance_m,
        tip_level_tol_m=cfg.tip_level_tol_m,
        min_overlap_m=cfg.min_overlap_m,
        wrap_margin_m=cfg.wrap_margin_m,
        z_track_tol_m=cfg.z_track_tol_m,
        T_cmd=T_cmd,
    )
    return {
        **geom,
        "conf": float(measure.pick.conf),
        "status": "ok",
    }


def wrap_check(
    ctx: ServoContext,
    cfg: ServoConfig,
    *,
    grasp6d: tuple[float, ...],
    insertion_depth_m: float,
    logger: ServoLogger,
    z_lift_m: float = 0.0,
    object_top_xyz: Optional[Any] = None,
    pixel_wrap_informative_only: bool = False,
) -> Optional[dict[str, Any]]:
    """Pre-close check at the grasp pose verifying object fits cleanly inside fingers."""
    use_depth = ctx.get_tcp_pose is not None
    use_pixel = cfg.finger_gap_px is not None
    if not use_depth and not use_pixel:
        print("[Servo] wrap check 跳过：get_tcp_pose 与 finger_gap_px 均未提供")
        return None

    color, depth = ctx.get_frame()
    if color is None or depth is None:
        return {
            "pass": False,
            "slack_px": None,
            "L_px": None,
            "conf": None,
            "status": "no_frame",
        }

    T_cam2base = np.asarray(ctx.cam_to_base(), dtype=np.float64)
    if object_top_xyz is not None:
        target_top = _require_finite("object_top_xyz", object_top_xyz).reshape(3)
    else:
        target_top = object_ref_from_grasp6d(grasp6d, insertion_depth_m, z_lift_m=z_lift_m)
    m = measure_object_base(
        color,
        depth,
        detect=ctx.detect,
        K=ctx.K,
        T_cam2base=T_cam2base,
        class_name=ctx.class_name,
        target_top_xyz=target_top,
        max_reassoc_px=cfg.max_reassoc_px,
        depth_quantile=ctx.depth_quantile,
        sources=ctx.allowed_sources,
        any_class=True,
        erode_px=ctx.mask_erode_px,
        top_band_m=ctx.top_band_m,
        min_cloud_points=ctx.min_cloud_points,
    )
    if m is None:
        return {
            "pass": False,
            "slack_px": None,
            "L_px": None,
            "conf": None,
            "status": "no_target",
        }

    pixel_geom = (
        wrap_check_geom(m.pick.short_edge_points, cfg.finger_gap_px, cfg.wrap_margin_px)
        if use_pixel
        else None
    )

    if use_depth:
        dres = depth_wrap_check(
            ctx,
            cfg,
            grasp6d=grasp6d,
            insertion_depth_m=insertion_depth_m,
            z_lift_m=z_lift_m,
            object_top_xyz=object_top_xyz,
            color=color,
            depth=depth,
            measure=m,
            T_cam2base=T_cam2base,
        )
        if dres is not None:
            if pixel_geom is not None:
                dres["pixel_wrap"] = pixel_geom
                if pixel_wrap_informative_only:
                    dres["pixel_wrap_informative_only"] = True
            return dres

    if pixel_geom is None:
        return None

    if pixel_wrap_informative_only:
        return {
            "pass": True,
            "pixel_wrap": pixel_geom,
            "pixel_wrap_informative_only": True,
            "conf": float(m.pick.conf),
            "status": "ok_pixel_informative",
        }

    return {
        **pixel_geom,
        "conf": float(m.pick.conf),
        "status": "ok",
    }
