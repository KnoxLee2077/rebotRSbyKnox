"""Base-frame grasp pose construction (far-range accuracy, task book T1/T2,
plus phase-2 H2 plane correction and G1 steepest attitude).

Local rig code — NOT part of the upstream snapshot; see the note next to
ALLOWED_LOCAL_MODS in scripts/verify_sources.py. Enabled via
grasp_pipeline.grasp.{approach_mode,measure_mode} in config/default.yaml;
both default to the legacy behaviour, which stays in
utils/transforms.py:transform_grasp_pose_to_base and is what scripts/main.py
calls when neither switch is flipped.

Why (docs/GRASP_FAR_ACCURACY_SWE.md E1/E2): the upstream path uses the camera
ray as the approach direction and applies insertion_depth along it — at
0.6 m reach that ray is only ~47 deg off horizontal, so the 26 mm insertion
shifts the grasp point ~18 mm outward in xy (near range: ~2 mm). It also
backprojects a single 2-D mask-centre pixel, which sits on the camera-near
face rather than the object centre. This module instead builds the pose in
the base frame — approach vertical (top_down) or a fixed pitch
(fixed_pitch), yaw from the object short axis projected onto the table
plane — and can measure the object position from the whole mask's point
cloud top surface (top_surface).

Point-cloud helpers are ported from the pre-purge vision stack
(tag backup/pre-purge-20261107, cited per function); the originals were
deleted in the wipe, this is the intended "git show then adapt" reuse.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import cv2
import numpy as np

try:
    from .vision_cloud_math import (  # noqa: F401
        _CPP_VISION_MODULE,
        _points_m,
        _py_canonicalize_parallel_gripper_tcp_rotation,
        _py_mat4_to_pose6d,
        _ransac_plane,
        _vision_cpp,
        apply_plane_correction,
        canonicalize_parallel_gripper_tcp_rotation,
        fit_table_plane_base,
        flying_pixels,
        mad_sigma,
        mask_cloud_base,
        mat4_to_pose6d,
        measure_local_table_z,
        plane_height_at,
        set_cpp_vision_enabled as _vcm_set_cpp_vision_enabled,
        trim_outliers,
    )
except ImportError:
    from vision_cloud_math import (  # noqa: F401
        _CPP_VISION_MODULE,
        _points_m,
        _py_canonicalize_parallel_gripper_tcp_rotation,
        _py_mat4_to_pose6d,
        _ransac_plane,
        _vision_cpp,
        apply_plane_correction,
        canonicalize_parallel_gripper_tcp_rotation,
        fit_table_plane_base,
        flying_pixels,
        mad_sigma,
        mask_cloud_base,
        mat4_to_pose6d,
        measure_local_table_z,
        plane_height_at,
        set_cpp_vision_enabled as _vcm_set_cpp_vision_enabled,
        trim_outliers,
    )


_USE_CPP_VISION = False


def set_cpp_vision_enabled(enabled: bool) -> None:
    """Opt-in switch for the C++ vision kernels (default: off)."""
    global _USE_CPP_VISION
    _USE_CPP_VISION = bool(enabled)
    _vcm_set_cpp_vision_enabled(enabled)


def measure_top_surface_base(
    depth_mm: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    erode_px: int = 3,
    band_m: float = 0.008,
    min_points: int = 30,
    top_quantile: float = 0.90,
    trim_min_width: float = 0.065,
) -> Optional[dict[str, Any]]:
    """Measure the object top surface in the base frame from ALL mask pixels.

    Erodes the mask (drops edge flying pixels), backprojects every remaining
    pixel, transforms the cloud to the base frame, MAD-trims z, then takes a
    high z quantile as the top height and the min-area-rect centre of the
    +/-band/2 points around it as xy (rect centre is distance-unbiased — an
    image-space median of a tilted face is not).

    Returns dict(x, y, z_top, n_top, n_used) in metres, or None when the cloud
    is too thin — the caller must then fall back to the legacy centre-pixel
    point explicitly (backup rule: an empty eroded interior means
    'insufficient', never 'measure the whole box').
    """
    pts = mask_cloud_base(
        depth_mm,
        mask,
        K,
        T_cam2base,
        erode_px=erode_px,
        min_points=min_points,
        trim_min_width=trim_min_width,
    )
    if pts is None:
        return None
    zb = pts[:, 2]

    z_top = float(np.quantile(zb, top_quantile))
    top_sel = np.abs(zb - z_top) <= float(band_m) / 2.0
    if int(top_sel.sum()) < 5:
        return None
    top_xy = pts[top_sel][:, :2].astype(np.float32)
    if int(top_sel.sum()) >= 8:
        # Geometric footprint centre: pixels are sampled uniformly in IMAGE
        # space, so a plain median is biased toward the camera-near half of
        # the tilted top face (~3-4 mm at 0.6 m). The min-area-rect centre is
        # the footprint's geometric centre and stays unbiased vs distance.
        (x, y), _, _ = cv2.minAreaRect(top_xy.reshape(-1, 1, 2))
    else:
        x, y = np.median(top_xy, axis=0).tolist()
    return {
        "x": float(x),
        "y": float(y),
        "z_top": z_top,
        "n_top": int(top_sel.sum()),
        "n_used": int(len(pts)),
    }


def measure_protrusion_top_base(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    target_top_xyz: Any,
    finger_gap_px: Optional[Any] = None,
    max_reassoc_px: float = 250.0,
    min_height_m: float = 0.012,
    max_height_m: float = 0.100,
    band_m: float = 0.008,
    min_points: int = 80,
) -> Optional[dict[str, Any]]:
    """Pure-3D depth fallback: locate a tabletop protrusion and measure its top.

    2026-11-23 Phase-3 T2 (real-hardware P2): an AprilTag / glare on the top
    face can blind the RGB detector while the depth ROI still measures the
    block cleanly (124502: 95.4% valid depth, +60.4 mm over table). Instead
    of a blind grasp, segment base-frame points standing ``min_height_m``
    .. ``max_height_m`` above the LOCAL table, keep the connected blob whose
    centroid re-associates with the planned target's predicted pixel, then
    reuse :func:`measure_top_surface_base` on that blob — same top-band /
    min-area-rect math as the RGB-mask path, never an RGB centroid.

    Returns dict(x, y, z_top, n_top, n_used, center_px, mask) or None —
    None means 'no protrusion found', the caller keeps target_lost.
    """
    if depth_mm is None or K is None or T_cam2base is None:
        return None
    mm = np.asarray(depth_mm, dtype=np.float32)
    if mm.ndim != 2:
        return None
    T = np.asarray(T_cam2base, dtype=np.float64)
    K64 = np.asarray(K, dtype=np.float64)
    valid = np.isfinite(mm) & (mm >= 100.0) & (mm <= 400.0)
    sel = valid & ~flying_pixels(mm, valid)
    h_img = int(mm.shape[0])
    if finger_gap_px is not None:
        try:
            v_thr = int(
                min(float(finger_gap_px[0][1]), float(finger_gap_px[1][1]))
            ) - 10
        except (TypeError, ValueError, IndexError):
            v_thr = h_img - int(round(0.28 * h_img))
    else:
        v_thr = h_img - int(round(0.28 * h_img))
    if 0 < v_thr < h_img:
        sel[v_thr:, :] = False
    vs, us = np.nonzero(sel)
    if len(us) < int(min_points):
        return None
    z_m = mm[vs, us].astype(np.float64) / 1000.0
    pts_cam = _points_m(us, vs, z_m, K64)
    pts_base = pts_cam @ T[:3, :3].T + T[:3, 3]

    z_tbl = measure_local_table_z(
        depth_mm, None, K64, T, target_top_xyz)
    if z_tbl is None or not math.isfinite(float(z_tbl)):
        z_tbl = float(np.quantile(pts_base[:, 2], 0.25))
    prot = (pts_base[:, 2] >= float(z_tbl) + float(min_height_m)) & (
        pts_base[:, 2] <= float(z_tbl) + float(max_height_m))
    if int(np.count_nonzero(prot)) < int(min_points):
        return None
    prot_img = np.zeros(mm.shape, dtype=np.uint8)
    prot_img[vs[prot], us[prot]] = 1
    prot_img = cv2.morphologyEx(
        prot_img, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(
        prot_img, connectivity=8)
    pred_px = predict_pixel(target_top_xyz, T, K64)
    if pred_px is None or n_cc <= 1:
        return None
    px, py = float(pred_px[0]), float(pred_px[1])
    best_i, best_d = -1, float(max_reassoc_px)
    for i in range(1, n_cc):
        if float(stats[i, cv2.CC_STAT_AREA]) < float(min_points):
            continue
        d = float(math.hypot(
            float(centroids[i][0]) - px, float(centroids[i][1]) - py))
        if d <= best_d:
            best_i, best_d = i, d
    if best_i < 0:
        return None
    cc_mask = (labels == best_i).astype(np.uint8)
    meas = measure_top_surface_base(
        depth_mm, cc_mask, K64, T,
        erode_px=0, band_m=band_m, min_points=min_points)
    if meas is None:
        return None
    meas["center_px"] = (float(centroids[best_i][0]), float(centroids[best_i][1]))
    meas["mask"] = cc_mask
    return meas


# ---------------------------------------------------------------------------
# G4: reach-aware candidate selection
# ---------------------------------------------------------------------------

def grasp_reach_xy(grasp: Any, T_cam2base: np.ndarray) -> float:
    """Base-frame horizontal distance of a detection's centre pixel point."""
    T = np.asarray(T_cam2base, dtype=np.float64)
    p = T[:3, :3] @ np.asarray(grasp.position, dtype=np.float64) + T[:3, 3]
    return float(math.hypot(p[0], p[1]))


def j1_needed_rad(obj_xy: Any) -> float:
    """J1 angle (rad) required to point towards base-frame obj_xy.
    Sign convention: J1 = -atan2(y, x), empirically verified on real rig
    (J1=+54.91° at ready (0.172, -0.246), J1=+97.96° at ready (-0.042, -0.296))."""
    return float(-math.atan2(float(obj_xy[1]), float(obj_xy[0])))


def j1_reach_margin_rad(obj_xy: Any, j1_lo: float, j1_hi: float) -> float:
    """Margin (rad) from required J1 to the nearest limit. Can be negative if out-of-range."""
    q1 = j1_needed_rad(obj_xy)
    return float(min(q1 - float(j1_lo), float(j1_hi) - q1))


def resolve_reach_limits(max_reach_m: Any, fallback_max_reach_m: Any) -> tuple[float, float]:
    """Resolve the two reach caps from grasp config (G4).

    ``max_reach_m``: candidate-selection limit — ``None`` -> the 0.45
    default, ``<= 0`` means unlimited (``select_grasp_within_reach``'s own
    convention).
    ``fallback_max_reach_m``: camera_ray fallback limit — ``None`` -> 0.45
    when the selection is unlimited, else ``min(selection, 0.45)``. The old
    inline ``min(max_reach, 0.45)`` collapsed to ``min(0, 0.45) = 0`` when
    ``max_reach_m: 0``, and 0 inside ``build_base_frame_grasp`` means
    unlimited — so an unlimited selection silently made the camera_ray
    fallback unlimited too (R1)."""
    sel = 0.45 if max_reach_m is None else float(max_reach_m)
    if fallback_max_reach_m is None:
        fb = 0.45 if sel <= 0 else min(sel, 0.45)
    else:
        fb = float(fallback_max_reach_m)
    return sel, fb


def filter_grasps_within_reach(
    grasps: list[Any],
    T_cam2base: Optional[np.ndarray],
    max_reach_m: float,
    *,
    j1_limits: Optional[tuple[float, float]] = None,
    j1_margin_rad: float = 0.0,
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
) -> tuple[list[Any], int]:
    """Filter grasps by validity, exclude_classes, reach, J1 limits and exclude_zones.

    Returns (kept_grasps, dropped_count). Shared by select_grasp_within_reach
    and VLM Set-of-Mark target selection so physical reach/J1 gates stay identical.
    """
    if not grasps:
        return [], 0
    if exclude_zones or exclude_classes:
        try:
            from .place_plan import is_excluded_class, point_in_exclude_zones
        except ImportError:
            from utils.place_plan import is_excluded_class, point_in_exclude_zones
    else:
        is_excluded_class = None  # type: ignore[assignment]
        point_in_exclude_zones = None  # type: ignore[assignment]

    valid_grasps = [g for g in grasps if getattr(g, "is_valid", True)]
    dropped = len(grasps) - len(valid_grasps)
    kept = valid_grasps
    if T_cam2base is not None or exclude_classes:
        T = None if T_cam2base is None else np.asarray(T_cam2base, dtype=np.float64)
        new_kept = []
        for g in valid_grasps:
            if exclude_classes and is_excluded_class(getattr(g, "class_name", ""), exclude_classes):
                continue
            if T is not None:
                pos = getattr(g, "position", None)
                if pos is None:
                    continue
                p = T[:3, :3] @ np.asarray(pos, dtype=np.float64) + T[:3, 3]
                reach = float(math.hypot(p[0], p[1]))
                if max_reach_m > 0.0 and reach > max_reach_m:
                    continue
                if j1_limits is not None:
                    margin = j1_reach_margin_rad((p[0], p[1]), j1_limits[0], j1_limits[1])
                    if margin < j1_margin_rad:
                        continue
                if exclude_zones and point_in_exclude_zones((float(p[0]), float(p[1])), exclude_zones) is not None:
                    continue
            new_kept.append(g)
        dropped = len(grasps) - len(new_kept)
        kept = new_kept
    return kept, dropped


def select_grasp_within_reach(
    grasps: list[Any],
    T_cam2base: Optional[np.ndarray],
    max_reach_m: float,
    *,
    conf_eps: float = 0.05,
    j1_limits: Optional[tuple[float, float]] = None,
    j1_margin_rad: float = 0.0,
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
) -> tuple[Optional[Any], Optional[float], int]:
    """Like select_best_grasp but reach-aware (G4): drops candidates whose
    base-frame xy reach exceeds `max_reach_m` (0 = unlimited), and drops
    candidates whose J1 margin to limit is less than `j1_margin_rad` if
    `j1_limits` is provided, plus any detection inside `exclude_zones` or
    matching `exclude_classes`. Among the near-top-confidence picks prefers
    the NEAREST one. Returns (best, reach_m, dropped_count)."""
    kept, dropped = filter_grasps_within_reach(
        grasps,
        T_cam2base,
        max_reach_m,
        j1_limits=j1_limits,
        j1_margin_rad=j1_margin_rad,
        exclude_zones=exclude_zones,
        exclude_classes=exclude_classes,
    )
    if not kept:
        return None, None, dropped
    best_conf = max(g.conf for g in kept)
    cands = [g for g in kept if g.conf >= best_conf - conf_eps]
    if T_cam2base is not None:
        best = min(cands, key=lambda g: (grasp_reach_xy(g, T_cam2base), -g.conf))
        return best, grasp_reach_xy(best, T_cam2base), dropped
    best = max(cands, key=lambda g: g.conf)
    return best, None, dropped


def get_ik_motion_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read grasp_pipeline.grasp.ik_candidates.motion (with legacy top-level fallback)."""
    gp = ((cfg or {}).get("grasp_pipeline") or {}).get("grasp") or {}
    ik_cfg = gp.get("ik_candidates") or (cfg or {}).get("ik_candidates") or {}
    return dict(ik_cfg.get("motion") or {})


def get_end_margin_deg(cfg: dict[str, Any]) -> float:
    """Read ik_candidates.motion.end_margin_deg, falling back to MotionLimits.end_margin_deg."""
    try:
        from .ik_candidates import MotionLimits
    except ImportError:
        from ik_candidates import MotionLimits
    mcfg = get_ik_motion_cfg(cfg)
    val = mcfg.get("end_margin_deg")
    return float(MotionLimits.end_margin_deg if val is None else val)


def get_branch_tol_deg(cfg: dict[str, Any]) -> float:
    """Read ik_candidates.motion.branch_tol_deg, falling back to MotionLimits.branch_tol_deg."""
    try:
        from .ik_candidates import MotionLimits
    except ImportError:
        from ik_candidates import MotionLimits
    mcfg = get_ik_motion_cfg(cfg)
    val = mcfg.get("branch_tol_deg")
    return float(MotionLimits.branch_tol_deg if val is None else val)


def evaluate_table_span_j1(
    left_deg: float,
    right_deg: float,
    j1_lo_rad: float,
    j1_hi_rad: float,
    end_margin_deg: float,
) -> dict[str, Any]:
    """Evaluate measured tabletop J1 boundaries against usable limits + suggest base rotation."""
    left_d = float(left_deg)
    right_d = float(right_deg)
    lo_d = math.degrees(float(j1_lo_rad))
    hi_d = math.degrees(float(j1_hi_rad))
    margin_d = float(end_margin_deg)
    usable_lo_d = lo_d + margin_d
    usable_hi_d = hi_d - margin_d

    span_d = abs(right_d - left_d)
    center_d = 0.5 * (left_d + right_d)
    suggested_rot_d = -center_d

    def _usable_margin(ang_d: float) -> float:
        return float(min(ang_d - usable_lo_d, usable_hi_d - ang_d))

    left_margin_d = _usable_margin(left_d)
    right_margin_d = _usable_margin(right_d)
    left_out = left_margin_d < 0.0
    right_out = right_margin_d < 0.0

    post_left_d = left_d + suggested_rot_d
    post_right_d = right_d + suggested_rot_d
    post_min_margin_d = min(_usable_margin(post_left_d), _usable_margin(post_right_d))

    warnings: list[str] = []
    if left_out:
        warnings.append(
            f"[WARN] 桌面左侧 {left_d:.1f}° 超出 J1 可达范围，请转底座或重新测量"
            f"（可用范围 [{usable_lo_d:+.1f}°, {usable_hi_d:+.1f}°]，余量 {left_margin_d:+.1f}°）"
        )
    if right_out:
        warnings.append(
            f"[WARN] 桌面右侧 {right_d:.1f}° 超出 J1 可达范围，请转底座或重新测量"
            f"（可用范围 [{usable_lo_d:+.1f}°, {usable_hi_d:+.1f}°]，余量 {right_margin_d:+.1f}°）"
        )

    return {
        "left_j1_deg": left_d,
        "right_j1_deg": right_d,
        "span_deg": span_d,
        "center_j1_deg": center_d,
        "suggested_base_rotation_deg": suggested_rot_d,
        "j1_lo_deg": lo_d,
        "j1_hi_deg": hi_d,
        "end_margin_deg": margin_d,
        "usable_lo_deg": usable_lo_d,
        "usable_hi_deg": usable_hi_d,
        "left_margin_deg": left_margin_d,
        "right_margin_deg": right_margin_d,
        "left_out_of_range": left_out,
        "right_out_of_range": right_out,
        "post_rotation_left_deg": post_left_d,
        "post_rotation_right_deg": post_right_d,
        "post_rotation_min_margin_deg": post_min_margin_d,
        "warnings": warnings,
    }


def check_workspace_startup(
    cfg: dict[str, Any],
    *,
    model: Any = None,
    j1_limits_rad: Optional[tuple[float, float]] = None,
    log: Any = print,
) -> dict[str, Any]:
    """Task 2.1/2.2 startup check: validate configured table_span_j1_deg & ready_pose alignment.

    Never raises or aborts startup; only prints warnings.
    """
    robot_cfg = (cfg or {}).get("robot") or {}
    ws_cfg = robot_cfg.get("workspace") or {}
    span_cfg = ws_cfg.get("table_span_j1_deg")
    if span_cfg is None:
        return {"checked": False, "reason": "table_span_j1_deg is null"}
    if not isinstance(span_cfg, (list, tuple)) or len(span_cfg) != 2:
        log(f"[WARN] robot.workspace.table_span_j1_deg 格式无效 ({span_cfg!r})，跳过范围检查")
        return {"checked": False, "reason": "invalid_format"}

    left_d, right_d = float(span_cfg[0]), float(span_cfg[1])
    if j1_limits_rad is not None:
        j1_lo_rad, j1_hi_rad = float(j1_limits_rad[0]), float(j1_limits_rad[1])
    else:
        if model is None:
            from reBotArm_control_py.kinematics.robot_model import load_robot_model
            model = load_robot_model()
        j1_lo_rad = float(model.lowerPositionLimit[0])
        j1_hi_rad = float(model.upperPositionLimit[0])

    end_margin_d = get_end_margin_deg(cfg)
    span_eval = evaluate_table_span_j1(left_d, right_d, j1_lo_rad, j1_hi_rad, end_margin_d)
    for w in span_eval["warnings"]:
        log(w)

    ready_cfg = robot_cfg.get("ready_pose") or {}
    rx = float(ready_cfg.get("x", 0.25))
    ry = float(ready_cfg.get("y", 0.0))
    if math.hypot(rx, ry) > 1e-6:
        ready_j1_deg = math.degrees(j1_needed_rad((rx, ry)))
    else:
        ready_j1_deg = -math.degrees(float(ready_cfg.get("yaw", 0.0)))

    tol_raw = ws_cfg.get("ready_center_tol_deg")
    tol_deg = 30.0 if tol_raw is None else float(tol_raw)
    center_d = span_eval["center_j1_deg"]
    center_diff_deg = abs(((ready_j1_deg - center_d + 180.0) % 360.0) - 180.0)
    ready_off = center_diff_deg > tol_deg
    if ready_off:
        log(
            f"[WARN] ready_pose 方位角对应的 J1 ({ready_j1_deg:+.1f}°) 偏离桌面中心 ({center_d:+.1f}°) "
            f"{center_diff_deg:.1f}°（超过提示阈值 {tol_deg:.1f}°），建议更新 ready_pose 或用 --free-j1 对准中心"
        )

    return {
        "checked": True,
        **span_eval,
        "ready_j1_deg": ready_j1_deg,
        "ready_center_tol_deg": tol_deg,
        "ready_center_diff_deg": center_diff_deg,
        "ready_off_center": ready_off,
    }


def check_ik_templates_j1(
    templates: Any,
    target_xy: Any,
    branch_tol_deg: float,
    *,
    log: Any = print,
) -> list[dict[str, Any]]:
    """Task 2.3: warn (without mutating templates) if |q_taught[0] - j1_needed| > branch_tol_deg."""
    needed_deg = math.degrees(j1_needed_rad(target_xy))
    tol = float(branch_tol_deg)
    mismatches: list[dict[str, Any]] = []
    for tpl in templates:
        name = getattr(tpl, "name", None) if not isinstance(tpl, dict) else tpl.get("name")
        qt = getattr(tpl, "q_taught_deg", None) if not isinstance(tpl, dict) else tpl.get("q_taught_deg")
        if qt is None or len(qt) < 1:
            continue
        q1_t = float(qt[0])
        diff = abs(q1_t - needed_deg)
        if diff > tol:
            log(
                f"模板 {name} 的 J1 示教姿态与当前底座朝向不符，请重新 --teach"
                f"（q_taught[0]={q1_t:+.1f}°, 目标需要 J1={needed_deg:+.1f}°, 差={diff:.1f}° > branch_tol={tol:.1f}°）"
            )
            mismatches.append({
                "name": name,
                "q1_taught_deg": q1_t,
                "j1_needed_deg": needed_deg,
                "diff_deg": diff,
                "branch_tol_deg": tol,
            })
    return mismatches


# ---------------------------------------------------------------------------
# G2/G3: re-observation pose + association helpers
# ---------------------------------------------------------------------------

def _observe_mat4(
    target_base: np.ndarray,
    cam_dist_m: float,
    T_hand_eye: np.ndarray,
) -> np.ndarray:
    """Return desired TCP 4x4 matrix that places the optical axis through ``target_base``."""
    p = np.asarray(target_base, dtype=np.float64)
    T_he = np.asarray(T_hand_eye, dtype=np.float64)
    az = math.atan2(float(p[1]), float(p[0]))
    # Desired camera frame in base: optical axis = cam +Z straight down;
    # rotate cam_x, cam_y in XY so R_cam @ tool_x_in_cam points outward [ca, sa].
    ca, sa = math.cos(az), math.sin(az)
    vx, vy = float(T_he[0, 0]), float(T_he[0, 1])
    vn = math.hypot(vx, vy)
    if vn > 1e-6:
        vx, vy = vx / vn, vy / vn
        cx_x = vx * ca - vy * sa
        cx_y = vy * ca + vx * sa
    else:
        cx_x, cx_y = ca, sa
    cam_x = np.array([cx_x, cx_y, 0.0])
    cam_y = np.array([cx_y, -cx_x, 0.0])  # right-handed: cam_x x cam_y = cam_z = -Z
    cam_z = np.array([0.0, 0.0, -1.0])
    T_cam = np.eye(4)
    T_cam[:3, :3] = np.column_stack([cam_x, cam_y, cam_z])
    T_cam[:3, 3] = p + np.array([0.0, 0.0, float(cam_dist_m)])
    return T_cam @ np.linalg.inv(T_he)


def observe_pose_for(
    target_base: np.ndarray,
    cam_dist_m: float,
    T_hand_eye: np.ndarray,
) -> tuple[float, ...]:
    """TCP 6d pose that puts the camera optical axis through `target_base`
    with the camera `cam_dist_m` directly above it (G2).

    The camera sits ~11cm off the TCP and its axis is ~31.5 deg off tool-x,
    so the TCP pose is solved via T_tcp = T_cam_desired @ inv(T_hand_eye).
    Chooses the camera in-plane azimuth from `T_hand_eye` so the resulting
    tool-x XY projection aligns with the arm's outward radial direction
    (keeping the wrist untwisted instead of hitting J4/J6 limits).
    """
    return mat4_to_pose6d(_observe_mat4(target_base, cam_dist_m, T_hand_eye))


def _side_observe_mat4(
    target_base: np.ndarray,
    cam_dist_m: float,
    T_hand_eye: np.ndarray,
    tilt_from_vertical_deg: float = 35.0,
    *,
    approach_azimuth_rad: Optional[float] = None,
    azimuth_blend: float = 0.5,
    max_azimuth_offset_deg: float = 35.0,
) -> np.ndarray:
    """Return desired TCP 4x4 matrix for tilted --side / optical-axis observation."""
    p = np.asarray(target_base, dtype=np.float64)
    T_he = np.asarray(T_hand_eye, dtype=np.float64)
    tilt = math.radians(float(tilt_from_vertical_deg))
    ox, oy = float(p[0]), float(p[1])
    az_radial = math.atan2(oy, ox) if math.hypot(ox, oy) >= 1e-6 else 0.0
    if approach_azimuth_rad is None \
            or not math.isfinite(float(approach_azimuth_rad)) \
            or float(azimuth_blend) <= 0.0:
        az = az_radial
    else:
        blend = min(max(float(azimuth_blend), 0.0), 1.0)
        lim = math.radians(max(float(max_azimuth_offset_deg), 0.0))
        delta = float(np.clip(
            _ang_diff(float(approach_azimuth_rad), az_radial) * blend,
            -lim, +lim))
        az = az_radial + delta
    ca, sa = math.cos(az), math.sin(az)

    cam_z = np.array([math.sin(tilt) * ca, math.sin(tilt) * sa, -math.cos(tilt)])
    cam_pos = p - cam_z * float(cam_dist_m)

    cam_x = np.cross(np.array([0.0, 0.0, 1.0]), cam_z)
    nx = float(np.linalg.norm(cam_x))
    if nx < 1e-9:
        return _observe_mat4(p, float(cam_dist_m), T_he)
    cam_x /= nx
    cam_y = np.cross(cam_z, cam_x)

    theta = math.atan2(float(T_he[0, 0]), float(T_he[0, 1]))
    ct, st = math.cos(theta), math.sin(theta)
    cam_x, cam_y = ct * cam_x + st * cam_y, -st * cam_x + ct * cam_y

    T_cam = np.eye(4)
    T_cam[:3, :3] = np.column_stack([cam_x, cam_y, cam_z])
    T_cam[:3, 3] = cam_pos
    return T_cam @ np.linalg.inv(T_he)


def side_observe_pose_for(
    target_base: np.ndarray,
    cam_dist_m: float,
    T_hand_eye: np.ndarray,
    tilt_from_vertical_deg: float = 35.0,
    *,
    approach_azimuth_rad: Optional[float] = None,
    azimuth_blend: float = 0.5,
    max_azimuth_offset_deg: float = 35.0,
) -> tuple[float, ...]:
    """TCP 6d pose for --side observation: the camera looks at `target_base`
    from behind/above along the base->object radial, with the optical axis
    `tilt_from_vertical_deg` off straight-down (0 -> degenerates to
    observe_pose_for, 90 -> level view).

    Why: the straight-down observe pose sits at the opposite end of the
    wrist's range from a ~75-deg side pregrasp (~289 deg of joint travel
    between them) and its near-vertical wrist runs out of joint margin past
    r~0.56 m (observe_ik_failed). Tilting the optical axis toward the
    approach direction parks the wrist halfway toward the side-grasp
    branch, keeping the reobserve move IK-solvable at full reach and the
    observe->pregrasp leg short.

    `approach_azimuth_rad` (2026-11-21 --side ready preplan): the winning
    approach azimuth from the ready-position candidate selection. The pure
    radial azimuth is rotated toward it by `azimuth_blend` (default 0.5 =
    halfway), clamped to +/-`max_azimuth_offset_deg` — an obliquely-placed
    block whose approach sits ~30deg off radial no longer forces the wrist
    to unwind through a near-radial observe before turning back to the
    pregrasp branch (170318: 221deg joint travel -> ~141deg). None /
    non-finite / blend<=0 keeps the historical pure-radial pose
    bit-identical. The camera still aims at the target either way —
    cam_pos = target - cam_z*cam_dist by construction.

    Camera position = target - cam_z*cam_dist (inward-radial and above).
    cam_x starts azimuth-tangent (cross(up, cam_z)); the in-plane roll
    about cam_z is then set by theta = atan2(T_he[0,0], T_he[0,1]) — the
    same "tool_x XY tangent-free" alignment observe_pose_for uses, which
    reduces to its exact frame at tilt=0.
    """
    return mat4_to_pose6d(_side_observe_mat4(
        target_base, cam_dist_m, T_hand_eye, tilt_from_vertical_deg,
        approach_azimuth_rad=approach_azimuth_rad,
        azimuth_blend=azimuth_blend,
        max_azimuth_offset_deg=max_azimuth_offset_deg,
    ))


def predict_pixel(point_base: np.ndarray, T_cam2base: np.ndarray, K: np.ndarray) -> Optional[tuple[float, float]]:
    """Project a base-frame point into pixels of the CURRENT camera pose."""
    T = np.asarray(T_cam2base, dtype=np.float64)
    p_cam = np.linalg.inv(T[:3, :3]) @ (np.asarray(point_base, dtype=np.float64) - T[:3, 3])
    if p_cam[2] <= 1e-6:
        return None
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    return (fx * p_cam[0] / p_cam[2] + cx, fy * p_cam[1] / p_cam[2] + cy)


def reassociate_grasp(
    grasps: list[Any],
    class_name: str,
    predicted_px: Optional[tuple[float, float]],
    max_dist_px: float,
    any_class: bool = False,
) -> Optional[Any]:
    """Instance nearest to `predicted_px` within `max_dist_px` (G2/G3/servo).
    predicted_px=None -> (0, 0). When `any_class=True`, prefers same-class within
    `max_dist_px`, falling back to any class within `max_dist_px` (YOLOE often
    flips close-range labels like 'orange rectangular block' vs 'red rectangular
    block' / 'small red block' on the same object)."""
    pred = (0.0, 0.0) if predicted_px is None else predicted_px

    def _pick(cands: list[Any]) -> Optional[Any]:
        if not cands:
            return None
        best = min(
            cands,
            key=lambda g: math.hypot(g.center_px[0] - pred[0], g.center_px[1] - pred[1]),
        )
        dist = math.hypot(best.center_px[0] - pred[0], best.center_px[1] - pred[1])
        return best if dist <= max_dist_px else None

    same = [g for g in grasps if g.class_name == class_name]
    hit = _pick(same)
    if hit is not None or not any_class:
        return hit
    return _pick(list(grasps))


def reassociate_grasp_base_xy(
    grasps: Sequence[Any],
    T_cam2base: np.ndarray,
    target_base_xy: tuple[float, float],
    *,
    class_name: Optional[str] = None,
    max_dist_m: float = 0.08,
) -> tuple[Optional[Any], Optional[float], Optional[float]]:
    """Re-associate a locked target by base-frame XY distance after an arm
    rotation (e.g. J1-Aim). Never switches to another distant/nearer block:
    returns (None, None, None) when no valid candidate falls within ``max_dist_m``.
    Among near-coincident detections (within 15 mm of closest), prefers matching
    ``class_name``, then smaller XY distance, then higher confidence."""
    if not grasps or T_cam2base is None:
        return None, None, None
    T = np.asarray(T_cam2base, dtype=np.float64)
    tx, ty = float(target_base_xy[0]), float(target_base_xy[1])
    hits: list[tuple[Any, float, float]] = []
    for g in grasps:
        if not getattr(g, "is_valid", True):
            continue
        pos = getattr(g, "position", None)
        if pos is None:
            continue
        p = T[:3, :3] @ np.asarray(pos, dtype=np.float64) + T[:3, 3]
        dist_xy = float(math.hypot(float(p[0]) - tx, float(p[1]) - ty))
        if dist_xy <= float(max_dist_m):
            reach_m = float(math.hypot(float(p[0]), float(p[1])))
            hits.append((g, reach_m, dist_xy))
    if not hits:
        return None, None, None
    min_d = min(h[2] for h in hits)
    cls_norm = str(class_name or "").strip()
    chosen, reach_m, dist_xy = min(
        hits,
        key=lambda h: (
            0 if (h[2] <= min_d + 0.015 and cls_norm
                  and str(getattr(h[0], "class_name", "")).strip() == cls_norm) else 1,
            h[2],
            -float(getattr(h[0], "conf", 0.0) or 0.0),
        ),
    )
    return chosen, reach_m, dist_xy


def centroid_to_base_xy(
    center_px: tuple[float, float],
    known_z_m: float,
    T_cam2base: np.ndarray,
    K: np.ndarray,
) -> tuple[float, float]:
    """Back-project a pixel onto the horizontal plane z=known_z_m (fallback
    for G3 when depth is invalid at the pregrasp distance)."""
    T = np.asarray(T_cam2base, dtype=np.float64)
    u, v = float(center_px[0]), float(center_px[1])
    d_cam = np.array([(u - float(K[0, 2])) / float(K[0, 0]),
                      (v - float(K[1, 2])) / float(K[1, 1]), 1.0])
    d_base = T[:3, :3] @ d_cam
    c = T[:3, 3]
    t = (float(known_z_m) - c[2]) / d_base[2]
    p = c + t * d_base
    return (float(p[0]), float(p[1]))


# ---------------------------------------------------------------------------
# T1: grasp pose built in the base frame
# ---------------------------------------------------------------------------

def _ang_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _short_axis_xy(grasp: Any, R_cb: np.ndarray) -> Optional[np.ndarray]:
    """Object short axis (grasp open axis) projected onto the base XY plane."""
    rotation = getattr(grasp, "rotation", None)
    if rotation is None:
        return None
    open_base = R_cb[:3, :3] @ np.asarray(rotation, dtype=np.float64)[:, 1]
    n = float(np.hypot(open_base[0], open_base[1]))
    if n < 1e-6:
        return None
    return np.array([open_base[0] / n, open_base[1] / n, 0.0])


def _tcp_rotation_top_down(open_xy: np.ndarray) -> np.ndarray:
    """Tool-x straight down; tool-y along the projected short axis."""
    tcp_x = np.array([0.0, 0.0, -1.0])
    tcp_y = np.asarray(open_xy, dtype=np.float64)
    tcp_z = np.cross(tcp_x, tcp_y)
    return np.column_stack([tcp_x, tcp_y, tcp_z])


def _tcp_rotation_fixed_pitch(open_xy: np.ndarray, pitch: float, j1_azimuth: float) -> np.ndarray:
    """Tool-x at `pitch` below horizontal, leaning in the J1-radial plane.

    The short axis fixes yaw as theta_s +/- 90 deg; the two options lean the
    tool toward vs away from the base. Pick the one closer to the J1 azimuth
    (outward), matching the camera-ray geometry it replaces.
    """
    theta_s = math.atan2(float(open_xy[1]), float(open_xy[0]))
    cands = [theta_s - math.pi / 2.0, theta_s + math.pi / 2.0]
    psi = min(cands, key=lambda c: abs(_ang_diff(c, j1_azimuth)))
    cp, sp = math.cos(pitch), math.sin(pitch)
    tcp_x = np.array([cp * math.cos(psi), cp * math.sin(psi), -sp])
    tcp_y = np.asarray(open_xy, dtype=np.float64)
    tcp_y = tcp_y - float(np.dot(tcp_y, tcp_x)) * tcp_x
    tcp_y /= max(np.linalg.norm(tcp_y), 1e-9)
    tcp_z = np.cross(tcp_x, tcp_y)
    return np.column_stack([tcp_x, tcp_y, tcp_z])


def _tilted_rotation(open_xy: np.ndarray, tilt_rad: float, tilt_azimuth: float) -> np.ndarray:
    """Tool-x `tilt_rad` away from straight-down along azimuth `tilt_azimuth`;
    tool-y is the (horizontal) open axis — fingertips stay level by
    construction (|tool_y.z| == 0 within float noise)."""
    st, ct = math.sin(tilt_rad), math.cos(tilt_rad)
    tcp_x = np.array([st * math.cos(tilt_azimuth), st * math.sin(tilt_azimuth), -ct])
    tcp_y = np.asarray(open_xy, dtype=np.float64)
    tcp_y = tcp_y - float(np.dot(tcp_y, tcp_x)) * tcp_x
    tcp_y /= max(np.linalg.norm(tcp_y), 1e-9)
    tcp_z = np.cross(tcp_x, tcp_y)
    return np.column_stack([tcp_x, tcp_y, tcp_z])


# ---------------------------------------------------------------------------
# G1: steepest reachable attitude — horizontal open axis, minimal tilt
# ---------------------------------------------------------------------------

def make_controller_ik_check(controller: Any, *, min_joint_margin_rad: float = math.radians(10.0),
                             planner_backend: Optional[str] = None):
    """IK feasibility check on the SAME chain the real move_to_traj uses:
    solve_ik single-seeded from the given q (the controller seeds with the
    current measured joints, never with random restarts). A pose also fails
    when any joint lands within `min_joint_margin_rad` of its limit — the
    trajectory CLIK tracker's intermediate waypoints need headroom.

    Returns check(T_target_4x4, q_seed) -> Optional[q]: the joint solution
    (same length as controller._n) or None. Lazy imports so this module never
    hard-requires pinocchio / the control SDK.

    20261124-01 T4: ``planner_backend`` selects the solver implementation.
    ``None`` (default) reads the process-wide backend resolved once by
    ``cpp_backend.resolve_backend``/``set_planner_backend`` (main.py,
    pre-power-on) — "python" keeps the exact legacy body. "cpp" delegates
    each call to ``cpp_core.IkPlannerCore.solve_ik_checked`` (bitwise port
    of the same solve_ik + margin gate) and hangs ``_cpp_planner`` on the
    returned check so downstream batch paths (geodesic_q_samples /
    densify_joint_samples / _check_leg_clearance) can take the C++ route;
    ``_py_peer`` keeps the plain-Python check for the winner recheck.
    """
    from reBotArm_control_py.kinematics.inverse_kinematics import pos_rot_to_se3, solve_ik

    model = controller._model
    data = controller._data
    fid = controller._end_frame_id
    params = controller._ik_solver_params
    n = controller._n
    lo = model.lowerPositionLimit[:n] + min_joint_margin_rad
    hi = model.upperPositionLimit[:n] - min_joint_margin_rad

    def _check_py(T_target: np.ndarray, q_seed: np.ndarray) -> Optional[np.ndarray]:
        T = np.asarray(T_target, dtype=np.float64)
        target = pos_rot_to_se3(T[:3, 3].copy(), T[:3, :3].copy())
        r = solve_ik(model, data, fid, target, np.asarray(q_seed, dtype=np.float64), params, controlled_joints=n)
        if not r.success:
            _check_py.last_reason = "no_ik"
            return None
        q = np.asarray(r.q[:n], dtype=np.float64)
        bad = np.nonzero((q < lo) | (q > hi))[0]
        if bad.size:
            _check_py.last_reason = f"limit J{int(bad[0]) + 1}"
            return None
        _check_py.last_reason = ""
        return q

    _check_py.last_reason = ""

    backend = planner_backend
    if backend is None:
        try:
            from utils import cpp_backend as _cb
            backend = _cb.active_planner_backend()
        except Exception:
            backend = "python"
    cpp = None
    if str(backend).lower() == "cpp":
        # resolve_backend already refused an unavailable cpp pre-power-on;
        # a build failure here is surfaced, not silently downgraded.
        from utils import cpp_backend as _cb
        cpp = _cb.build_planner(controller, float(min_joint_margin_rad))

    if cpp is None:
        return _check_py

    def check(T_target: np.ndarray, q_seed: np.ndarray) -> Optional[np.ndarray]:
        q, reason = cpp.solve_ik_checked(
            np.asarray(T_target, dtype=np.float64),
            np.asarray(q_seed, dtype=np.float64))
        check.last_reason = str(reason)
        return q

    check.last_reason = ""
    check._cpp_planner = cpp
    check._py_peer = _check_py
    return check


def _steepest_axis_candidates(grasp: Any, open_xy: np.ndarray, *,
                              j1_azimuth: float, square_ratio: float,
                              max_open_m: float) -> tuple[list[tuple[str, np.ndarray]], float]:
    """Ordered (label, open-axis) list the steepest search tries, plus the
    object aspect ratio (shared by _solve_steepest and the attitude pool so
    both enumerate candidates in exactly the same order)."""
    jaw = float(getattr(grasp, "jaw_width_m", 0.0) or 0.0)
    obj_len = float(getattr(grasp, "object_length_m", 0.0) or 0.0)
    ratio = obj_len / jaw if jaw > 1e-6 and obj_len > 0 else float("inf")

    cands: list[tuple[str, np.ndarray]] = [("short", open_xy)]
    if 0.0 < obj_len <= max_open_m:
        cands.append(("long", np.array([-open_xy[1], open_xy[0], 0.0])))

    def axis_outward_az(oxy: np.ndarray) -> float:
        th = math.atan2(float(oxy[1]), float(oxy[0]))
        return min((th - math.pi / 2.0, th + math.pi / 2.0), key=lambda c: abs(_ang_diff(c, j1_azimuth)))

    # Only near-square objects reorder axes by outward alignment; elongated
    # blocks keep "short" as candidate #0 at every tilt and try "long" second.
    if ratio < square_ratio:
        cands.sort(key=lambda c: abs(_ang_diff(axis_outward_az(c[1]), j1_azimuth)))
    return cands, ratio


def _iter_steepest_poses(
    target: np.ndarray,
    open_xy: np.ndarray,
    grasp: Any,
    *,
    j1_azimuth: float,
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    z_floor_m: float,
    fingertip_beyond_tcp_m: float,
    max_tilt_deg: float,
    step_deg: float,
    square_ratio: float,
    max_open_m: float,
    finger_half_thickness_m: float = 0.008,
):
    """Yield one pose dict per (tilt, open axis, lean direction) the steepest
    search evaluates, in the exact order ``_solve_steepest`` tries them.

    Pure geometry — no IK. Each dict carries tilt_rad/tilt_deg, axis/dir
    labels, the canonicalised TCP rotation ``R``, the grasp/pregrasp/midpoint
    transforms ``T_g``/``T_p``/``T_m`` and the table-floor diagnostics
    (``floor_z``, ``clamped``, ``raw_pz``). Shared by ``_solve_steepest``
    (first feasible wins) and utils/attitude_candidates.py (full scored pool).
    """
    cands, _ratio = _steepest_axis_candidates(
        grasp, open_xy, j1_azimuth=j1_azimuth,
        square_ratio=square_ratio, max_open_m=max_open_m)

    tilts = [math.radians(t) for t in np.arange(0.0, max_tilt_deg + 1e-9, step_deg)]
    for tilt in tilts:
        for label, oxy in cands:
            th = math.atan2(float(oxy[1]), float(oxy[0]))
            outward = min((th - math.pi / 2.0, th + math.pi / 2.0), key=lambda c: abs(_ang_diff(c, j1_azimuth)))
            inward = th + math.pi / 2.0 if abs(_ang_diff(outward, th - math.pi / 2.0)) < 1e-9 else th - math.pi / 2.0
            azimuths = [("outward", outward)] if tilt < 1e-12 else [("outward", outward), ("inward", inward)]
            for dir_label, psi in azimuths:
                R = canonicalize_parallel_gripper_tcp_rotation(_tilted_rotation(oxy, tilt, psi))
                T_g, T_p, T_m, floor_z, clamped, raw_pz = _poses_for_rotation(
                    R, target,
                    pregrasp_offset_m=pregrasp_offset_m,
                    insertion_depth_m=insertion_depth_m,
                    z_floor_m=z_floor_m,
                    fingertip_beyond_tcp_m=fingertip_beyond_tcp_m,
                    finger_half_thickness_m=finger_half_thickness_m)
                yield {
                    "tilt_rad": float(tilt),
                    "tilt_deg": float(math.degrees(tilt)),
                    "axis": label,
                    "dir": dir_label,
                    "open_xy": np.asarray(oxy, dtype=np.float64),
                    "R": R,
                    "T_g": T_g,
                    "T_p": T_p,
                    "T_m": T_m,
                    "floor_z": float(floor_z),
                    "clamped": bool(clamped),
                    "raw_pz": float(raw_pz),
                }


# URDF gripper_end_0 (pla7_green.STL) front-lower housing corner in gripper_end (TCP) frame:
# v_tcp = (-0.0831, ±0.0125, ±0.0340) m -> half height 34 mm, rear offset 83 mm behind TCP.
PALM_HOUSING_HALF_Z_M: float = 0.034
PALM_HOUSING_BACK_X_M: float = 0.083
PALM_HOUSING_HALF_Y_M: float = 0.0125


def fingertip_floor_drop_m(
    R: np.ndarray,
    fingertip_beyond_tcp_m: float = 0.0,
    finger_half_thickness_m: float = 0.008,
) -> float:
    """Vertical drop (m) of the lowest fingertip/body edge below TCP (shared with _poses_for_rotation)."""
    R_arr = np.asarray(R, dtype=np.float64)
    tool_x = R_arr[:, 0]
    tool_z = R_arr[:, 2]
    return float(
        float(fingertip_beyond_tcp_m) * abs(float(tool_x[2]))
        + float(finger_half_thickness_m) * abs(float(tool_z[2]))
    )


def palm_housing_floor_drop_m(
    R: np.ndarray,
    palm_half_z_m: float = PALM_HOUSING_HALF_Z_M,
    palm_back_x_m: float = PALM_HOUSING_BACK_X_M,
) -> float:
    """Vertical drop (m) of the gripper front housing bottom corner below TCP.

    In TCP frame the front housing bottom corners sit at (-palm_back_x_m, ±y, ±palm_half_z_m).
    Their base-Z offset relative to TCP is (-palm_back_x_m * tool_x[2] - palm_half_z_m * |tool_z[2]|),
    so the drop below TCP is max(0, palm_half_z_m * |tool_z[2]| + palm_back_x_m * tool_x[2]).
    """
    R_arr = np.asarray(R, dtype=np.float64)
    tool_x = R_arr[:, 0]
    tool_z = R_arr[:, 2]
    return float(
        max(0.0, float(palm_half_z_m) * abs(float(tool_z[2])) + float(palm_back_x_m) * float(tool_x[2]))
    )


def _poses_for_rotation(
    R: np.ndarray,
    target: np.ndarray,
    *,
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    z_floor_m: float,
    fingertip_beyond_tcp_m: float,
    finger_half_thickness_m: float = 0.008,
    forward_push_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, float]:
    """(T_grasp, T_pre, T_mid, floor_z, clamped, raw_pz) for one TCP rotation.

    Shared pose construction of the steepest/parametric family: grasp point =
    measured top centre pushed `insertion_depth_m` straight down base -Z,
    raised only as far as the fingertip floor demands; pregrasp backs off
    along -tool_x; midpoint sits halfway between the two positions.

    ``forward_push_m`` (2026-11-22 --side task book T2, default 0 = legacy
    bit-identical) slides the grasp point horizontally along the infeed
    direction by ``forward_push_m * |tool_x[:2]|`` = ``forward_push_m *
    sin(tilt)`` — the finger pad then lands on the block centre instead of
    the fingertip vertex (pla_left.STL origin sits at the tip, -18 mm off
    the pad centre: the 194028/194048 empty-grasp scrape). tilt=0 gives
    tool_x[:2]=0 so vertical poses are strictly unchanged. ``T_p``/``T_m``
    are built from the shifted ``p_g`` as usual.
    """
    tool_x = R[:, 0]
    tool_z = R[:, 2]
    p_g = np.asarray(target, dtype=np.float64).copy()
    p_g[2] -= float(insertion_depth_m)
    # The fingertips extend `fingertip_beyond_tcp_m` along +tool_x
    # past the TCP, so the lowest fingertip sits at
    # p_g.z - L*|tool_x.z| = p_g.z - L*cos(tilt). Clamp the TCP so
    # that point stays above the measured table + clearance.
    # (L pending the H0 --stop measurement on a known-height block;
    # L=0 reproduces the old TCP-at-tip floor.)
    # 2026-11-21 --side task book (T2-A): the finger BODY also extends
    # finger_half_thickness_m along +/-tool_z — at tilt the old formula
    # missed t/2*|tool_z.z| (~7.5 mm at 70 deg, 81% of the true margin),
    # letting lateral candidates floor-clamp too low. tilt~0 -> tool_z.z~0
    # -> the new term vanishes and the vertical floor is unchanged.
    floor_z = z_floor_m + fingertip_floor_drop_m(R, fingertip_beyond_tcp_m, finger_half_thickness_m)
    raw_pz = float(p_g[2])
    clamped = raw_pz < floor_z
    if clamped:
        p_g[2] = floor_z
    if float(forward_push_m) != 0.0:
        p_g[:2] += tool_x[:2] * float(forward_push_m)
    T_g = np.eye(4)
    T_g[:3, :3] = R
    T_g[:3, 3] = p_g
    T_p = np.eye(4)
    T_p[:3, :3] = R
    T_p[:3, 3] = p_g - tool_x * float(pregrasp_offset_m)
    T_m = np.eye(4)
    T_m[:3, :3] = R
    T_m[:3, 3] = 0.5 * (T_p[:3, 3] + T_g[:3, 3])
    return T_g, T_p, T_m, float(floor_z), bool(clamped), float(raw_pz)


def _solve_steepest(
    target: np.ndarray,
    open_xy: np.ndarray,
    grasp: Any,
    *,
    j1_azimuth: float,
    ik_check: Any,
    q_seed: np.ndarray,
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    z_floor_m: float,
    fingertip_beyond_tcp_m: float,
    max_tilt_deg: float,
    step_deg: float,
    square_ratio: float,
    max_open_m: float,
    finger_half_thickness_m: float = 0.008,
) -> tuple[Optional[tuple[float, ...]], Optional[tuple[float, ...]], dict[str, Any]]:
    """Minimal tilt from vertical such that pregrasp, grasp and the midpoint
    of the descent are all IK-reachable on the execution chain.

    Axes: the short axis is always first; whenever ``object_length_m <= max_open_m``
    the long axis is appended as second candidate so short-axis failures (e.g.
    radial short edge at the edge of workspace) can still succeed horizontally
    along the long axis. Outward-lean alignment sorting is used only for
    near-square objects (``ratio < square_ratio``); otherwise short stays first.
    Fails -> (None, None, info).
    """
    _cands, ratio = _steepest_axis_candidates(
        grasp, open_xy, j1_azimuth=j1_azimuth,
        square_ratio=square_ratio, max_open_m=max_open_m)

    info: dict[str, Any] = {"search": [], "ratio": ratio}
    for pose in _iter_steepest_poses(
            target, open_xy, grasp,
            j1_azimuth=j1_azimuth,
            pregrasp_offset_m=pregrasp_offset_m,
            insertion_depth_m=insertion_depth_m,
            z_floor_m=z_floor_m,
            fingertip_beyond_tcp_m=fingertip_beyond_tcp_m,
            max_tilt_deg=max_tilt_deg, step_deg=step_deg,
            square_ratio=square_ratio, max_open_m=max_open_m,
            finger_half_thickness_m=finger_half_thickness_m):
        q_pre = ik_check(pose["T_p"], q_seed)
        ok = q_pre is not None
        q_g = ik_check(pose["T_g"], q_pre) if ok else None
        ok = q_g is not None
        q_m = ik_check(pose["T_m"], q_pre) if ok else None
        ok = q_m is not None
        info["search"].append({
            "tilt_deg": round(pose["tilt_deg"], 1),
            "axis": pose["axis"],
            "dir": pose["dir"],
            "ok": bool(ok),
        })
        if ok:
            info.update(tilt_deg=round(pose["tilt_deg"], 1), tilt_dir=pose["dir"],
                        open_axis=pose["axis"], z_floor_m=pose["floor_z"],
                        chosen_open_dir_xy=pose["open_xy"][:2].tolist(),
                        calculated_grasp_z_m=pose["raw_pz"],
                        z_clamped=pose["clamped"])
            return mat4_to_pose6d(pose["T_g"]), mat4_to_pose6d(pose["T_p"]), info

    info["rejected"] = "object too far or unfavourable orientation — move it closer or rotate it"
    return None, None, info


def build_base_frame_grasp(
    grasp: Any,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    approach_mode: str = "top_down",
    measure_mode: str = "center_pixel",
    ready_pitch_rad: float = 0.7,
    fixed_pitch_rad: Optional[float] = None,
    pregrasp_offset_m: float = 0.08,
    insertion_depth_m: float = 0.026,
    table_z_m: float = 0.0,
    min_base_z_m: float = -0.01,
    fingertip_clearance_m: float = 0.005,
    top_band_m: float = 0.008,
    erode_px: int = 3,
    min_cloud_points: int = 30,
    ik_check: Any = None,
    q_seed: Optional[np.ndarray] = None,
    steepest_max_tilt_deg: float = 40.0,
    steepest_step_deg: float = 5.0,
    steepest_square_ratio: float = 1.3,
    steepest_max_open_m: float = 0.075,
    steepest_fallback: str = "camera_ray",
    fallback_max_reach_m: Optional[float] = None,
    fingertip_beyond_tcp_m: float = 0.0,
    finger_half_thickness_m: Optional[float] = None,
    table_plane: Optional[dict[str, Any]] = None,
    max_reach_m: float = 0.45,
) -> tuple[Optional[tuple[float, ...]], Optional[tuple[float, ...]], dict[str, Any]]:
    """Compose (grasp6d, pregrasp6d, info) in the base frame.

    approach_mode:  camera_ray | top_down | fixed_pitch | steepest
    measure_mode:   center_pixel | top_surface

    Insertion depth pushes the measured point straight down base -Z for the
    new approach modes (the grip point should sit under the measured top
    centre, not shifted sideways along the approach); for camera_ray it stays
    along the camera-ray tool-x, identical to the upstream convention.
    Pregrasp always backs off along tool-x.

    `steepest` (G1) searches the minimal tilt from vertical with a HORIZONTAL
    open axis that the execution IK chain can reach (pregrasp -> midpoint ->
    grasp, single-seeded like move_to_traj). It requires `ik_check` and
    `q_seed` and returns (None, None, info) with info["rejected"] when no
    tilt is reachable — callers must NOT fall back to a rolled attitude.
    """
    R_cb = np.asarray(T_cam2base, dtype=np.float64)
    info: dict[str, Any] = {"approach_mode": approach_mode, "measure_mode": measure_mode}

    meas = None
    if measure_mode == "top_surface" and getattr(grasp, "mask", None) is not None:
        meas = measure_top_surface_base(
            depth_mm,
            grasp.mask,
            K,
            R_cb,
            erode_px=erode_px,
            band_m=top_band_m,
            min_points=min_cloud_points,
        )
    if meas is not None:
        target = np.array([meas["x"], meas["y"], meas["z_top"]])
        info["measure"] = {"source": "top_surface", **meas}
    else:
        target = R_cb[:3, :3] @ np.asarray(grasp.position, dtype=np.float64) + R_cb[:3, 3]
        info["measure"] = {"source": "center_pixel"}
        if measure_mode == "top_surface":
            info["measure"]["fallback"] = "insufficient_cloud"

    info["object_top_xyz_m"] = [float(target[0]), float(target[1]), float(target[2])]

    j1_azimuth = math.atan2(float(target[1]), float(target[0]))
    info["j1_azimuth_rad"] = j1_azimuth

    open_xy: Optional[np.ndarray] = None
    if approach_mode == "camera_ray":
        R_tcp = canonicalize_parallel_gripper_tcp_rotation(R_cb[:3, :3] @ np.asarray(grasp.tcp_rotation, dtype=np.float64))
    else:
        open_xy = _short_axis_xy(grasp, R_cb)
        if open_xy is None:
            # Degenerate projection (short axis near-vertical in base frame):
            # use the tangent direction at the object's azimuth.
            open_xy = np.array([-math.sin(j1_azimuth), math.cos(j1_azimuth), 0.0])
            info["yaw_fallback"] = "radial_tangent"
        if approach_mode == "top_down":
            R_raw = _tcp_rotation_top_down(open_xy)
        elif approach_mode == "fixed_pitch":
            pitch = float(fixed_pitch_rad) if fixed_pitch_rad is not None else float(ready_pitch_rad)
            R_raw = _tcp_rotation_fixed_pitch(open_xy, pitch, j1_azimuth)
            info["fixed_pitch_rad"] = pitch
        elif approach_mode == "steepest":
            if ik_check is None or q_seed is None:
                raise ValueError("approach_mode 'steepest' requires ik_check and q_seed")
            fb_mode = str(steepest_fallback).strip().lower()
            if fb_mode not in ("camera_ray", "reject"):
                raise ValueError(f"unknown steepest_fallback {steepest_fallback!r}")
            table_z_eff = (plane_height_at(table_plane, float(target[0]), float(target[1]))
                           if table_plane is not None else float(table_z_m))
            z_floor = max(table_z_eff + float(fingertip_clearance_m), float(min_base_z_m))
            info["z_floor_table_m"] = table_z_eff
            # T2-A: None -> the yaml-measured 8 mm (callers that know their
            # configured value pass it explicitly; the old missing-term bug
            # must not silently persist on un-plumbed paths).
            fht_eff = (0.008 if finger_half_thickness_m is None
                       else float(finger_half_thickness_m))
            grasp6d, pre6d, st_info = _solve_steepest(
                target, open_xy, grasp,
                j1_azimuth=j1_azimuth, ik_check=ik_check, q_seed=q_seed,
                pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
                z_floor_m=z_floor, fingertip_beyond_tcp_m=fingertip_beyond_tcp_m,
                max_tilt_deg=steepest_max_tilt_deg, step_deg=steepest_step_deg,
                square_ratio=steepest_square_ratio, max_open_m=steepest_max_open_m,
                finger_half_thickness_m=fht_eff)
            info.update(st_info)
            info["open_dir_xy"] = st_info.pop("chosen_open_dir_xy", open_xy[:2].tolist())
            if grasp6d is not None or fb_mode == "reject":
                return grasp6d, pre6d, info
            eff_fallback_reach = fallback_max_reach_m if fallback_max_reach_m is not None else max_reach_m
            target_reach_xy = float(math.hypot(target[0], target[1]))
            if eff_fallback_reach is not None and eff_fallback_reach > 0.0 and target_reach_xy > eff_fallback_reach:
                info["rejected"] = f"reach {target_reach_xy:.3f}m exceeds fallback_max_reach_m {eff_fallback_reach:.3f}m"
                return None, None, info
            info["fallback"] = "camera_ray"
            info["fallback_reason"] = st_info.get("rejected", "no reachable attitude")
            tcp_rot = getattr(grasp, "tcp_rotation", None)
            if tcp_rot is None:
                tcp_rot = getattr(grasp, "rotation", None)
            if tcp_rot is None:
                raise ValueError("camera_ray fallback requires grasp.tcp_rotation")
            R_tcp = canonicalize_parallel_gripper_tcp_rotation(
                R_cb[:3, :3] @ np.asarray(tcp_rot, dtype=np.float64)
            )
        else:
            raise ValueError(f"unknown approach_mode {approach_mode!r}")
        if info.get("fallback") != "camera_ray":
            R_tcp = canonicalize_parallel_gripper_tcp_rotation(R_raw)
    info["open_dir_xy"] = open_xy[:2].tolist() if open_xy is not None else None

    tool_x = R_tcp[:, 0]
    p_grasp = np.asarray(target, dtype=np.float64).copy()
    if approach_mode == "camera_ray" or info.get("fallback") == "camera_ray":
        p_grasp += tool_x * float(insertion_depth_m)
    else:
        p_grasp[2] -= float(insertion_depth_m)

    raw_pz = float(p_grasp[2])
    clamped = False
    if meas is not None:
        # H2: measured table plane (when fitted) replaces the constant as the
        # z-floor source — fixes targets computed below a tilted table.
        table_z_eff = (plane_height_at(table_plane, float(target[0]), float(target[1]))
                       if table_plane is not None else float(table_z_m))
        z_floor = max(table_z_eff + float(fingertip_clearance_m), float(min_base_z_m))
        if p_grasp[2] < z_floor:
            info["z_clamp_detail"] = {"raw": float(p_grasp[2]), "floor": z_floor}
            p_grasp[2] = z_floor
            clamped = True

    info["calculated_grasp_z_m"] = raw_pz
    info["z_clamped"] = bool(clamped)

    p_pre = p_grasp - tool_x * float(pregrasp_offset_m)

    T_grasp = np.eye(4)
    T_grasp[:3, :3] = R_tcp
    T_grasp[:3, 3] = p_grasp
    T_pre = np.eye(4)
    T_pre[:3, :3] = R_tcp
    T_pre[:3, 3] = p_pre

    grasp6d = mat4_to_pose6d(T_grasp)
    pre6d = mat4_to_pose6d(T_pre)
    info["grasp6d"] = grasp6d
    info["pregrasp6d"] = pre6d
    info["target_xyz_m"] = p_grasp.tolist()
    return grasp6d, pre6d, info


def locate_tabletop_protrusion_base(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    table_z_m: float = 0.0,
    min_height_m: float = 0.015,
    max_height_m: float = 0.140,
    min_reach_m: float = 0.14,
    max_reach_m: float = 0.62,
    band_m: float = 0.010,
    min_points: int = 60,
    seed_xy: Optional[Sequence[float]] = None,
) -> Optional[dict[str, Any]]:
    """Pure-3D tabletop object top-surface locator shared by teleop & SmolVLA handoff."""
    if depth_mm is None or K is None or T_cam2base is None:
        return None
    mm = np.asarray(depth_mm, dtype=np.float32)
    if mm.ndim != 2 or mm.size == 0:
        return None
    T = np.asarray(T_cam2base, dtype=np.float64)
    K64 = np.asarray(K, dtype=np.float64)
    if T.shape != (4, 4) or K64.shape != (3, 3):
        return None
    valid = np.isfinite(mm) & (mm >= 120.0) & (mm <= 950.0)
    sel = valid & ~flying_pixels(mm, valid)
    vs, us = np.nonzero(sel)
    if len(us) < int(min_points):
        return None
    z_m = mm[vs, us].astype(np.float64) / 1000.0
    pts_cam = _points_m(us, vs, z_m, K64)
    pts_base = pts_cam @ T[:3, :3].T + T[:3, 3]
    r_xy = np.hypot(pts_base[:, 0], pts_base[:, 1])
    in_ws = (r_xy >= float(min_reach_m)) & (r_xy <= float(max_reach_m))
    if int(np.count_nonzero(in_ws)) < int(min_points):
        return None

    ws_pts = pts_base[in_ws]
    ws_vs = vs[in_ws]
    ws_us = us[in_ws]
    # Use low-quantile support plane near configured table_z_m.
    z_q20 = float(np.quantile(ws_pts[:, 2], 0.20))
    z_tbl = z_q20 if abs(z_q20 - float(table_z_m)) <= 0.06 else float(table_z_m)
    prot = (ws_pts[:, 2] >= z_tbl + float(min_height_m)) & (ws_pts[:, 2] <= z_tbl + float(max_height_m))
    if int(np.count_nonzero(prot)) < int(min_points):
        return None

    prot_img = np.zeros(mm.shape, dtype=np.uint8)
    prot_img[ws_vs[prot], ws_us[prot]] = 1
    prot_img = cv2.morphologyEx(prot_img, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(prot_img, connectivity=8)
    if n_cc <= 1:
        return None

    best_score = -math.inf
    best_res: Optional[dict[str, Any]] = None
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < int(min_points):
            continue
        ys, xs = np.nonzero(labels == cid)
        zc = mm[ys, xs].astype(np.float64) / 1000.0
        pts_c = _points_m(xs, ys, zc, K64) @ T[:3, :3].T + T[:3, 3]
        z_top = float(np.quantile(pts_c[:, 2], 0.90))
        top_sel = np.abs(pts_c[:, 2] - z_top) <= float(band_m) * 0.5
        if int(np.count_nonzero(top_sel)) < 5:
            continue
        top_xy = pts_c[top_sel, :2]
        cx, cy = float(np.median(top_xy[:, 0])), float(np.median(top_xy[:, 1]))
        score = float(area)
        if seed_xy is not None:
            dist = math.hypot(cx - float(seed_xy[0]), cy - float(seed_xy[1]))
            score -= 200.0 * dist
        if score > best_score:
            best_score = score
            best_res = {
                "x": cx,
                "y": cy,
                "z_top": z_top,
                "table_z_m": z_tbl,
                "n_points": area,
                "center_px": (float(np.mean(xs)), float(np.mean(ys))),
            }
    return best_res


def plan_standard_handoff_pose(
    obj_xyz_base: Sequence[float],
    *,
    seed_q: Sequence[float],
    cpp_planner: Any,
    T_hand_eye: Optional[np.ndarray] = None,
    finger_pts: Optional[np.ndarray] = None,
    housing_pts: Optional[np.ndarray] = None,
    handoff_height_m: float = 0.12,
    table_z_m: float = 0.0,
    joint_margin_deg: float = 8.0,
    min_sv: float = 0.025,
    floor_extra_margin_m: float = 0.04,
    camera_min_z_m: float = 0.08,
    open_xy: Optional[Sequence[float]] = None,
    tilt_candidates_deg: Sequence[float] = (0.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0),
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    """Shared standard 12 cm handoff pose & IK solver for teleop H-key and SmolVLA Stage 0."""
    obj = np.asarray(obj_xyz_base, dtype=np.float64).reshape(-1)
    if obj.shape != (3,) or not np.all(np.isfinite(obj)):
        return None, None, {"ok": False, "reason": "invalid_obj_xyz"}
    seed = np.asarray(seed_q, dtype=np.float64).reshape(-1)
    if seed.shape != (6,) or not np.all(np.isfinite(seed)):
        return None, None, {"ok": False, "reason": "invalid_seed_q"}
    reach_xy = math.hypot(float(obj[0]), float(obj[1]))
    if not (0.12 <= reach_xy <= 0.65):
        return None, None, {"ok": False, "reason": f"reach_out_of_range({reach_xy:.3f}m)"}
    if cpp_planner is None:
        return None, None, {"ok": False, "reason": "no_cpp_planner"}

    z_handoff = max(float(obj[2]) + float(handoff_height_m), float(table_z_m) + float(handoff_height_m))
    p_handoff = np.array([float(obj[0]), float(obj[1]), z_handoff], dtype=np.float64)
    az = math.atan2(float(obj[1]), float(obj[0]))
    if open_xy is None:
        open_vec = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
    else:
        ov = np.asarray(open_xy, dtype=np.float64).reshape(-1)[:2]
        nrm = float(np.linalg.norm(ov))
        if nrm < 1e-9 or not np.all(np.isfinite(ov)):
            open_vec = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
        else:
            open_vec = np.array([float(ov[0]) / nrm, float(ov[1]) / nrm, 0.0], dtype=np.float64)

    cand_rots: list[tuple[float, str, np.ndarray]] = []
    for tdeg in tilt_candidates_deg:
        tf = float(tdeg)
        if abs(tf) <= 1e-3:
            cand_rots.append((0.0, "top_down", _tcp_rotation_top_down(open_vec)))
        else:
            tr = math.radians(tf)
            cand_rots.append((tf, "outward", _tilted_rotation(open_vec, tr, az)))
            cand_rots.append((tf, "inward", _tilted_rotation(open_vec, tr, az + math.pi)))

    margin_rad = math.radians(float(joint_margin_deg))
    radial_seed = np.array([az, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    seeds = [seed, radial_seed]
    last_reason = "no_ik"
    T_he = np.eye(4) if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64)
    table_plane = ("plane", np.array([0.0, 0.0, -1.0], dtype=np.float64), float(table_z_m))

    for tilt_deg, dir_tag, R_cand in cand_rots:
        T_cand = np.eye(4, dtype=np.float64)
        T_cand[:3, :3] = R_cand
        T_cand[:3, 3] = p_handoff
        for s in seeds:
            q_raw, reason = cpp_planner.solve_ik_checked(T_cand, s, margin_rad)
            if q_raw is None:
                last_reason = str(reason or "no_ik")
                continue
            q_sol = np.asarray(q_raw, dtype=np.float64).reshape(6)
            if hasattr(cpp_planner, "margin_deg") and float(cpp_planner.margin_deg(q_sol)) < float(joint_margin_deg) - 1e-3:
                last_reason = "joint_margin"
                continue
            if hasattr(cpp_planner, "task_sv_min") and float(cpp_planner.task_sv_min(q_sol)) < float(min_sv):
                last_reason = "singular_sv"
                continue
            if finger_pts is not None and housing_pts is not None and hasattr(cpp_planner, "check_points_batch"):
                qs = np.vstack([seed, 0.5 * (seed + q_sol), q_sol])
                clr = np.asarray(
                    cpp_planner.check_points_batch(
                        qs, finger_pts, housing_pts, ("link5", "link6"), T_he, table_plane,
                    ),
                    dtype=np.float64,
                )
                fmin = float(clr[:, 0].min())
                bmin = float(clr[:, 1].min())
                cmin = float(clr[:, 2].min()) if clr.shape[1] >= 3 else math.inf
                if fmin < float(floor_extra_margin_m) * 0.5:
                    last_reason = f"finger_clr({fmin * 1000:.0f}mm)"
                    continue
                if bmin < float(floor_extra_margin_m) * 0.5:
                    last_reason = f"body_clr({bmin * 1000:.0f}mm)"
                    continue
                if math.isfinite(cmin) and cmin < float(camera_min_z_m) * 0.5:
                    last_reason = f"cam_clr({cmin * 1000:.0f}mm)"
                    continue
            return T_cand, q_sol, {
                "ok": True,
                "tilt_deg": float(tilt_deg),
                "tilt_dir": dir_tag,
                "p_handoff": p_handoff.tolist(),
                "obj_xyz_base": obj.tolist(),
                "table_z_m": float(table_z_m),
            }
    return None, None, {"ok": False, "reason": last_reason, "p_handoff": p_handoff.tolist()}


def plan_optical_axis_retreat_pose(
    seed_q: Sequence[float],
    *,
    cpp_planner: Any,
    T_hand_eye: np.ndarray,
    fk_tcp_fn: Any = None,
    target_base: Optional[Sequence[float]] = None,
    retreat_obs_dist_m: float = 0.30,
    table_z_m: float = 0.0,
    tilt_candidates_deg: Sequence[float] = (35.0, 25.0, 15.0, 0.0),
    finger_pts: Optional[np.ndarray] = None,
    housing_pts: Optional[np.ndarray] = None,
    joint_margin_deg: float = 8.0,
    min_sv: float = 0.025,
    floor_extra_margin_m: float = 0.04,
    camera_min_z_m: float = 0.08,
    corridor_check_fn: Any = None,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
    """Solve an optical-axis partial-retreat pose at ``retreat_obs_dist_m``.

    Explicitly locks ``azimuth_blend=0.0`` inside ``_side_observe_mat4`` so the
    6-DoF wrist stays in the radial plane and never triggers J5/J6 twisting.
    """
    seed = np.asarray(seed_q, dtype=np.float64).reshape(-1)
    if seed.shape != (6,) or not np.all(np.isfinite(seed)):
        return None, None, {"ok": False, "reason": "invalid_seed_q"}
    T_he = np.asarray(T_hand_eye, dtype=np.float64)
    if T_he.shape != (4, 4) or not np.all(np.isfinite(T_he)):
        return None, None, {"ok": False, "reason": "invalid_T_hand_eye"}
    d_obs = float(retreat_obs_dist_m)
    if not math.isfinite(d_obs) or not (0.15 <= d_obs <= 0.80):
        return None, None, {"ok": False, "reason": "invalid_retreat_obs_dist_m"}
    if not math.isfinite(float(table_z_m)):
        return None, None, {"ok": False, "reason": "invalid_table_z_m"}
    if cpp_planner is None:
        return None, None, {"ok": False, "reason": "no_cpp_planner"}

    if target_base is None:
        fk = fk_tcp_fn if callable(fk_tcp_fn) else getattr(cpp_planner, "fk_tcp", None)
        if not callable(fk):
            return None, None, {"ok": False, "reason": "no_fk_tcp"}
        T_tcp = np.asarray(fk(seed), dtype=np.float64)
        if T_tcp.shape != (4, 4) or not np.all(np.isfinite(T_tcp)):
            return None, None, {"ok": False, "reason": "invalid_fk_tcp"}
        T_cam = T_tcp @ T_he
        cam_z = T_cam[:3, 2]
        if float(cam_z[2]) < -0.10:
            t_hit = float(np.clip((float(table_z_m) - float(T_cam[2, 3])) / float(cam_z[2]), 0.08, 0.65))
            anchor = T_cam[:3, 3] + t_hit * cam_z
            anchor = np.array([float(anchor[0]), float(anchor[1]), float(table_z_m)], dtype=np.float64)
        else:
            anchor = np.array([float(T_tcp[0, 3]), float(T_tcp[1, 3]), float(table_z_m)], dtype=np.float64)
        r_xy = math.hypot(float(anchor[0]), float(anchor[1]))
        if r_xy < 1e-6:
            return None, None, {"ok": False, "reason": "degenerate_anchor_xy"}
        r_clamped = float(np.clip(r_xy, 0.15, 0.60))
        if abs(r_clamped - r_xy) > 1e-9:
            scale = r_clamped / r_xy
            anchor[0] *= scale
            anchor[1] *= scale
    else:
        anchor = np.asarray(target_base, dtype=np.float64).reshape(-1)
        if anchor.shape != (3,) or not np.all(np.isfinite(anchor)):
            return None, None, {"ok": False, "reason": "invalid_target_base"}
        r_xy = math.hypot(float(anchor[0]), float(anchor[1]))
        if not (0.12 <= r_xy <= 0.65):
            return None, None, {"ok": False, "reason": f"reach_out_of_range({r_xy:.3f}m)"}

    az = math.atan2(float(anchor[1]), float(anchor[0]))
    margin_rad = math.radians(float(joint_margin_deg))
    radial_seed = np.array([az, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    seeds = [seed, radial_seed]
    table_plane = ("plane", np.array([0.0, 0.0, -1.0], dtype=np.float64), float(table_z_m))
    last_reason = "no_ik"

    for tdeg in tilt_candidates_deg:
        tf = float(tdeg)
        T_cand = _side_observe_mat4(
            anchor,
            d_obs,
            T_he,
            tilt_from_vertical_deg=tf,
            approach_azimuth_rad=None,
            azimuth_blend=0.0,
        )
        for s in seeds:
            q_raw, reason = cpp_planner.solve_ik_checked(T_cand, s, margin_rad)
            if q_raw is None:
                last_reason = str(reason or "no_ik")
                continue
            q_sol = np.asarray(q_raw, dtype=np.float64).reshape(6)
            if hasattr(cpp_planner, "margin_deg") and float(cpp_planner.margin_deg(q_sol)) < float(joint_margin_deg) - 1e-3:
                last_reason = "joint_margin"
                continue
            if hasattr(cpp_planner, "task_sv_min") and float(cpp_planner.task_sv_min(q_sol)) < float(min_sv):
                last_reason = "singular_sv"
                continue
            if finger_pts is not None and housing_pts is not None and hasattr(cpp_planner, "check_points_batch"):
                qs = np.vstack([seed, 0.5 * (seed + q_sol), q_sol])
                clr = np.asarray(
                    cpp_planner.check_points_batch(
                        qs, finger_pts, housing_pts, ("link5", "link6"), T_he, table_plane,
                    ),
                    dtype=np.float64,
                )
                fmin = float(clr[:, 0].min())
                bmin = float(clr[:, 1].min())
                cmin = float(clr[:, 2].min()) if clr.shape[1] >= 3 else math.inf
                if fmin < float(floor_extra_margin_m) * 0.5:
                    last_reason = f"finger_clr({fmin * 1000:.0f}mm)"
                    continue
                if bmin < float(floor_extra_margin_m) * 0.5:
                    last_reason = f"body_clr({bmin * 1000:.0f}mm)"
                    continue
                if math.isfinite(cmin) and cmin < float(camera_min_z_m) * 0.5:
                    last_reason = f"cam_clr({cmin * 1000:.0f}mm)"
                    continue
            if corridor_check_fn is not None:
                try:
                    if not bool(corridor_check_fn(seed, q_sol)):
                        last_reason = "corridor_blocked"
                        continue
                except Exception as exc:
                    last_reason = f"corridor_error:{exc}"
                    continue
            return T_cand, q_sol, {
                "ok": True,
                "tilt_deg": tf,
                "retreat_obs_dist_m": d_obs,
                "anchor_base": anchor.tolist(),
                "table_z_m": float(table_z_m),
                "azimuth_blend": 0.0,
            }
    return None, None, {"ok": False, "reason": last_reason, "anchor_base": anchor.tolist()}
