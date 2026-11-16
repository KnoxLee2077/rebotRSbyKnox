"""Close-range wrist visual servo controller and pre-close wrap check.

Pure math / config helpers are hardware-free and can be tested offline.
Live execution goes through dependency-injected callables in ServoContext.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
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
    mask_cloud_base,
    measure_top_surface_base,
    predict_pixel,
    reassociate_grasp,
)
from utils.ordinary_grasp import draw_grasp, estimate_grasps
from utils.transforms import pose6d_to_mat4

AXES = ("xy", "xyz")
OFFSET_SOURCES = ("hand_eye", "pixel_ref")


class ServoConfigError(ValueError):
    """Configuration validation error whose message starts with the parameter name."""


@dataclass(frozen=True)
class ServoConfig:
    enabled: bool = False
    convergence_threshold_m: float = 0.003      # (0, 0.050]
    max_iterations: int = 3                      # [1, 10] int (bool rejected)
    per_step_limit_m: float = 0.015              # (0, 0.050]
    cumulative_limit_m: float = 0.025            # [per_step_limit_m, 0.100]
    adjust_axes: str = "xy"                      # "xy" | "xyz"
    settle_time_s: float = 0.3                   # [0.0, 5.0]
    max_frame_failures: int = 3                  # [1, 10] int (bool rejected)
    max_reassoc_px: float = 80.0                 # (0, 500]
    move_duration_s: float = 0.5                 # clamped to [0.3, 1.0] at runtime
    offset_source: str = "hand_eye"              # "hand_eye" | "pixel_ref"
    ref_px: Optional[tuple[float, float]] = None
    finger_gap_px: Optional[tuple[tuple[float, float], tuple[float, float]]] = None
    wrap_margin_px: float = 4.0                  # [0, 50]
    tip_level_tol_m: Optional[float] = None      # (0, 0.100], null disables cond (a)
    min_overlap_m: Optional[float] = None        # (0, 0.100], null disables cond (b) overlap
    wrap_margin_m: Optional[float] = None        # [0, 0.050], null disables cond (c)
    z_track_tol_m: Optional[float] = None        # [0.0, 0.050], null falls back to table_z + clearance


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _check_float(
    cfg: dict[str, Any],
    name: str,
    default: float,
    lo: float,
    hi: float,
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    if name not in cfg or cfg[name] is None:
        return float(default)
    val = cfg[name]
    if not _is_number(val):
        raise ServoConfigError(f"{name}: 必须是有限数字，当前为 {val!r}")
    f = float(val)
    if not np.isfinite(f):
        raise ServoConfigError(f"{name}: 不能为 NaN 或 Inf")
    lo_ok = f >= lo if lo_inclusive else f > lo
    hi_ok = f <= hi if hi_inclusive else f < hi
    if not (lo_ok and hi_ok):
        lb = "[" if lo_inclusive else "("
        rb = "]" if hi_inclusive else ")"
        raise ServoConfigError(f"{name}: {f} 超出有效范围 {lb}{lo}, {hi}{rb}")
    return f


def _check_int(cfg: dict[str, Any], name: str, default: int, lo: int, hi: int) -> int:
    if name not in cfg or cfg[name] is None:
        return int(default)
    val = cfg[name]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ServoConfigError(f"{name}: 必须是整数（不能是 bool/float），当前为 {val!r}")
    if val < lo or val > hi:
        raise ServoConfigError(f"{name}: {val} 超出有效范围 [{lo}, {hi}]")
    return int(val)


def _check_optional_float(
    cfg: dict[str, Any],
    name: str,
    default: Optional[float],
    lo: float,
    hi: float,
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> Optional[float]:
    if name not in cfg:
        return default
    if cfg[name] is None:
        return None
    return _check_float(
        cfg,
        name,
        0.0,
        lo,
        hi,
        lo_inclusive=lo_inclusive,
        hi_inclusive=hi_inclusive,
    )


def _check_point2(val: Any, name: str) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ServoConfigError(f"{name}: 必须是长度为 2 的像素坐标 [u, v]")
    u, v = val
    if not (_is_number(u) and _is_number(v)):
        raise ServoConfigError(f"{name}: 坐标必须是有限数字")
    uf, vf = float(u), float(v)
    if not (np.isfinite(uf) and np.isfinite(vf)):
        raise ServoConfigError(f"{name}: 坐标不能为 NaN 或 Inf")
    return (uf, vf)


def parse_servo_config(cfg: Optional[dict[str, Any]]) -> ServoConfig:
    """Validate and parse grasp_pipeline.grasp.visual_servo."""
    if cfg is None:
        return ServoConfig(enabled=False)
    if not isinstance(cfg, dict):
        raise ServoConfigError(f"visual_servo: 配置必须是 dict，当前为 {type(cfg).__name__}")

    if "enabled" in cfg and cfg["enabled"] is not None:
        if not isinstance(cfg["enabled"], bool):
            raise ServoConfigError(f"enabled: 必须是 bool，当前为 {cfg['enabled']!r}")
        enabled = cfg["enabled"]
    else:
        enabled = False

    conv = _check_float(
        cfg, "convergence_threshold_m", 0.003, 0.0, 0.050, lo_inclusive=False
    )
    max_iter = _check_int(cfg, "max_iterations", 3, 1, 10)
    per_step = _check_float(
        cfg, "per_step_limit_m", 0.015, 0.0, 0.050, lo_inclusive=False
    )
    cum_limit = _check_float(
        cfg, "cumulative_limit_m", 0.025, 0.0, 0.100, lo_inclusive=False
    )
    if cum_limit < per_step:
        raise ServoConfigError(
            f"cumulative_limit_m: {cum_limit} 不能小于 per_step_limit_m ({per_step})"
        )

    axes = cfg.get("adjust_axes", "xy")
    if axes is None:
        axes = "xy"
    if not isinstance(axes, str) or axes not in AXES:
        raise ServoConfigError(f"adjust_axes: 仅允许 {AXES}，当前为 {axes!r}")

    settle = _check_float(cfg, "settle_time_s", 0.3, 0.0, 5.0)
    max_fail = _check_int(cfg, "max_frame_failures", 3, 1, 10)
    max_reassoc = _check_float(cfg, "max_reassoc_px", 80.0, 0.0, 500.0, lo_inclusive=False)

    if "move_duration_s" not in cfg or cfg["move_duration_s"] is None:
        move_dur = 0.5
    else:
        md = cfg["move_duration_s"]
        if not _is_number(md):
            raise ServoConfigError(f"move_duration_s: 必须是有限数字，当前为 {md!r}")
        move_dur = float(md)
        if not np.isfinite(move_dur) or move_dur <= 0.0:
            raise ServoConfigError(f"move_duration_s: 必须为正有限数字，当前为 {md!r}")

    offset_source = cfg.get("offset_source", "hand_eye")
    if offset_source is None:
        offset_source = "hand_eye"
    if not isinstance(offset_source, str) or offset_source not in OFFSET_SOURCES:
        raise ServoConfigError(
            f"offset_source: 仅允许 {OFFSET_SOURCES}，当前为 {offset_source!r}"
        )

    raw_ref = cfg.get("ref_px")
    ref_px: Optional[tuple[float, float]] = None
    if raw_ref is not None:
        ref_px = _check_point2(raw_ref, "ref_px")

    if offset_source == "pixel_ref" and ref_px is None:
        raise ServoConfigError(
            "ref_px: pixel_ref 需要示教参考像素，当前为 null（未实测）"
        )
    if offset_source == "pixel_ref" and axes == "xyz":
        raise ServoConfigError("adjust_axes: pixel_ref 仅支持 'xy'，不支持 'xyz'")

    wrap_margin = _check_float(cfg, "wrap_margin_px", 4.0, 0.0, 50.0)
    tip_level_tol = _check_optional_float(
        cfg, "tip_level_tol_m", None, 0.0, 0.100, lo_inclusive=False
    )
    min_overlap = _check_optional_float(
        cfg, "min_overlap_m", None, 0.0, 0.100, lo_inclusive=False
    )
    wrap_margin_m = _check_optional_float(
        cfg, "wrap_margin_m", None, 0.0, 0.050, lo_inclusive=True
    )
    z_track_tol_m = _check_optional_float(
        cfg, "z_track_tol_m", None, 0.0, 0.050, lo_inclusive=True
    )

    raw_gap = cfg.get("finger_gap_px")
    finger_gap_px: Optional[tuple[tuple[float, float], tuple[float, float]]] = None
    if raw_gap is not None:
        if not isinstance(raw_gap, (list, tuple)) or len(raw_gap) != 2:
            raise ServoConfigError("finger_gap_px: 必须是 2x2 像素坐标 [[u1, v1], [u2, v2]]")
        p1 = _check_point2(raw_gap[0], "finger_gap_px")
        p2 = _check_point2(raw_gap[1], "finger_gap_px")
        dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if dist <= 2.0 * wrap_margin:
            raise ServoConfigError(
                f"finger_gap_px: 两指尖距离 {dist:.2f}px 必须大于 2*wrap_margin_px ({2.0 * wrap_margin:.2f}px)"
            )
        finger_gap_px = (p1, p2)

    return ServoConfig(
        enabled=enabled,
        convergence_threshold_m=conv,
        max_iterations=max_iter,
        per_step_limit_m=per_step,
        cumulative_limit_m=cum_limit,
        adjust_axes=axes,
        settle_time_s=settle,
        max_frame_failures=max_fail,
        max_reassoc_px=max_reassoc,
        move_duration_s=move_dur,
        offset_source=offset_source,
        ref_px=ref_px,
        finger_gap_px=finger_gap_px,
        wrap_margin_px=wrap_margin,
        tip_level_tol_m=tip_level_tol,
        min_overlap_m=min_overlap,
        wrap_margin_m=wrap_margin_m,
        z_track_tol_m=z_track_tol_m,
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


@dataclass
class FrameMeasure:
    pick: Any                       # GraspPose
    xyz_base: np.ndarray            # (3,)
    source: str                     # "top_surface" | "cam_position" | "rgb_centroid"
    T_cam2base: np.ndarray
    predicted_px: Optional[tuple[float, float]]
    grasps: list                    # all GraspPose detections for visualization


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
) -> Optional[FrameMeasure]:
    """Single-frame detect -> estimate_grasps -> reassociate -> base xyz.

    Shared by G3 pregrasp_adjust and the visual servo loop. Re-associates over all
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
                meas = measure_top_surface_base(depth_mm, pick.mask, K, T)
                if meas is not None:
                    z_val = float(meas["z"]) if "z" in meas else float(tgt[2])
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


@dataclass
class ServoContext:
    get_frame: Callable[[], tuple[Optional[np.ndarray], Optional[np.ndarray]]]
    detect: Callable[[np.ndarray], list]
    cam_to_base: Callable[[], np.ndarray]
    move: Callable[[tuple[float, ...], float], bool]
    wait_motion: Callable[[float], None]
    feedback_ok: Callable[[], bool]
    estop_check: Callable[[], None]
    estop_present: Callable[[], bool]
    sleep: Callable[[float], None] = time.sleep
    K: np.ndarray = None  # type: ignore[assignment]
    depth_quantile: float = 0.5
    class_name: str = ""
    get_tcp_pose: Optional[Callable[[], Optional[np.ndarray]]] = None
    fingertip_beyond_tcp_m: float = 0.0
    finger_half_span_m: float = 0.04
    table_z_m: Optional[float] = None
    fingertip_clearance_m: float = 0.005
    mask_erode_px: int = 3
    top_band_m: float = 0.008
    min_cloud_points: int = 30


class Termination(str, Enum):
    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"
    TARGET_LOST = "target_lost"
    FRAME_FAILED = "frame_failed"
    IK_FAILED = "ik_failed"
    CUMULATIVE_LIMIT = "cumulative_limit"
    # Extensions beyond Req 6.5 enumeration (see design.md Error Handling)
    ESTOP_INACTIVE = "estop_inactive"
    FEEDBACK_LOST = "feedback_lost"
    ESTOP = "estop"
    DRY_RUN = "dry_run"


class ServoAbort(RuntimeError):
    """Raised by the servo hook on safety-critical terminations requiring hold-in-place."""

    def __init__(self, reason: Termination) -> None:
        self.reason = reason
        super().__init__(f"Servo aborted ({reason.value})")


@dataclass
class ServoResult:
    offset: tuple[float, ...]
    reason: Termination
    converged: bool
    iterations: int
    cum_norm_m: float
    final_grasp6d: tuple[float, ...]
    last_jaw_width_m: Optional[float] = None
    last_pick_conf: Optional[float] = None


class ServoLogger:
    """Save per-iteration images and servo_log.json under `<session>/servo`."""

    def __init__(self, root: Path, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = bool(enabled)
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)
        self._iterations: list[dict[str, Any]] = []
        self._config_dict: dict[str, Any] = {}
        self._metadata: dict[str, Any] = {}

    def set_metadata(self, **kwargs: Any) -> None:
        self._metadata.update(kwargs)

    def set_config(self, cfg: ServoConfig) -> None:
        self._config_dict = asdict(cfg)

    def save_frame(self, it: int, color: np.ndarray, depth_mm: np.ndarray) -> None:
        if not self.enabled:
            return
        cv2.imwrite(str(self.root / f"iter_{it}_color.png"), np.asarray(color))
        cv2.imwrite(
            str(self.root / f"iter_{it}_depth.png"),
            np.asarray(depth_mm).astype(np.uint16),
        )

    def save_annotated(
        self,
        it: int,
        color: np.ndarray,
        m: Optional[FrameMeasure],
        ref_px: Optional[tuple[float, float]],
        *,
        grasps: Optional[list] = None,
        predicted_px: Optional[tuple[float, float]] = None,
    ) -> None:
        if not self.enabled:
            return
        vis = np.asarray(color).copy()
        draw_list = m.grasps if m is not None else (grasps or [])
        pred_pt = m.predicted_px if m is not None else predicted_px
        for g in draw_list:
            draw_grasp(vis, g)
        if pred_pt is not None:
            px_i = (int(round(pred_pt[0])), int(round(pred_pt[1])))
            cv2.circle(vis, px_i, 7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(
                vis, px_i, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA
            )
        if ref_px is not None:
            rx, ry = int(round(ref_px[0])), int(round(ref_px[1]))
            cv2.drawMarker(
                vis, (rx, ry), (255, 255, 0), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA
            )
        cv2.imwrite(str(self.root / f"iter_{it}_annotated.png"), vis)

    def record_iter(
        self,
        it: int,
        raw: Any,
        step: Any,
        dt_s: float,
        source: Optional[str],
        note: str = "",
        *,
        status: str = "ok",
        center_px: Optional[tuple[float, float]] = None,
        predicted_px: Optional[tuple[float, float]] = None,
        detections: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        entry: dict[str, Any] = {
            "iter": int(it),
            "status": status,
            "raw_offset_m": None if raw is None else [float(x) for x in raw],
            "step_m": None if step is None else [float(x) for x in step],
            "source": source,
            "center_px": (
                None
                if center_px is None
                else [float(center_px[0]), float(center_px[1])]
            ),
            "predicted_px": (
                None
                if predicted_px is None
                else [float(predicted_px[0]), float(predicted_px[1])]
            ),
            "dt_s": round(float(dt_s), 6),
        }
        if detections is not None:
            entry["detections"] = detections
        if note:
            entry["note"] = note
        self._iterations.append(entry)

    def summary_dict(
        self, result: ServoResult, wrap: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        out = {
            "config": dict(self._config_dict),
            "iterations": list(self._iterations),
            "cum_norm_m": float(result.cum_norm_m),
            "converged": bool(result.converged),
            "iterations_done": int(result.iterations),
            "reason": result.reason.value,
            "final_grasp6d": [float(v) for v in result.final_grasp6d],
            "wrap_check": wrap,
        }
        out.update(self._metadata)
        return out

    def write_summary(
        self, result: ServoResult, wrap: Optional[dict[str, Any]] = None
    ) -> None:
        if not self.enabled:
            return
        payload = self.summary_dict(result, wrap=wrap)
        (self.root / "servo_log.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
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

    cum = np.zeros(3, dtype=np.float64)
    cum_norm = 0.0
    fail_count = 0
    iterations_done = 0
    reason = Termination.MAX_ITERATIONS
    converged = False
    last_raw_norm: Optional[float] = None
    last_jaw_width_m: Optional[float] = None
    last_pick_conf: Optional[float] = None

    def _make_result() -> ServoResult:
        final_grasp = (
            xg + float(cum[0]),
            yg + float(cum[1]),
            zg + float(cum[2]),
            rxg,
            ryg,
            rzg,
        )
        return ServoResult(
            offset=tuple(float(cum[i]) for i in range(n_axes)),
            reason=reason,
            converged=converged,
            iterations=iterations_done,
            cum_norm_m=float(cum_norm),
            final_grasp6d=final_grasp,
            last_jaw_width_m=last_jaw_width_m,
            last_pick_conf=last_pick_conf,
        )

    try:
        if not dry_run and not ctx.estop_present():
            print("[Servo][ERROR] E-Stop 未安装或未激活，拒绝执行伺服运动")
            reason = Termination.ESTOP_INACTIVE
            return _make_result()

        if not dry_run and not ctx.feedback_ok():
            print("[Servo][ERROR] 机械臂反馈无效，拒绝执行伺服运动")
            reason = Termination.FEEDBACK_LOST
            return _make_result()

        for it in range(cfg.max_iterations):
            t_iter0 = time.monotonic()
            iterations_done = it + 1

            color, depth = ctx.get_frame()
            if color is None or depth is None:
                last_jaw_width_m = None
                last_pick_conf = None
                fail_count += 1
                logger.record_iter(
                    it,
                    None,
                    None,
                    time.monotonic() - t_iter0,
                    None,
                    note="frame_failed",
                    status="frame_failed",
                )
                print(
                    f"[Servo][WARN] iter {it}: 相机取帧失败 ({fail_count}/{cfg.max_frame_failures})"
                )
                if fail_count >= cfg.max_frame_failures:
                    reason = Termination.FRAME_FAILED
                    break
                continue

            fail_count = 0
            logger.save_frame(it, color, depth)

            T_cam2base = np.asarray(ctx.cam_to_base(), dtype=np.float64)
            diag: dict[str, Any] = {}
            m = measure_object_base(
                color,
                depth,
                detect=ctx.detect,
                K=ctx.K,
                T_cam2base=T_cam2base,
                class_name=ctx.class_name,
                target_top_xyz=target,
                max_reassoc_px=cfg.max_reassoc_px,
                depth_quantile=ctx.depth_quantile,
                sources=("top_surface", "cam_position", "rgb_centroid"),
                any_class=True,
                diag_out=diag,
            )
            if m is None:
                last_jaw_width_m = None
                last_pick_conf = None
                logger.save_annotated(
                    it,
                    color,
                    None,
                    cfg.ref_px,
                    grasps=diag.get("grasps"),
                    predicted_px=diag.get("predicted_px"),
                )
                logger.record_iter(
                    it,
                    None,
                    None,
                    time.monotonic() - t_iter0,
                    None,
                    note="target_lost",
                    status="target_lost",
                    predicted_px=diag.get("predicted_px"),
                    detections=diag.get("detections", []),
                )
                print(f"[Servo][WARN] iter {it}: 目标丢失，终止伺服")
                reason = Termination.TARGET_LOST
                break

            logger.save_annotated(it, color, m, cfg.ref_px)
            jw_raw = getattr(m.pick, "jaw_width_m", None)
            last_jaw_width_m = (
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
            last_pick_conf = (
                float(conf_raw)
                if (conf_raw is not None and math.isfinite(float(conf_raw)))
                else None
            )

            if cfg.offset_source == "hand_eye":
                raw3 = filter_axes(m.xyz_base - target, cfg.adjust_axes)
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
                    known_z_m=float(target[2]),
                    T_cam2base=T_cam2base,
                    fallback_point_base=target,
                )
            raw_axes = raw3[:n_axes]
            raw_norm = float(np.linalg.norm(raw3))
            last_raw_norm = raw_norm

            if raw_norm < cfg.convergence_threshold_m:
                logger.record_iter(
                    it,
                    raw_axes,
                    np.zeros(n_axes, dtype=np.float64),
                    time.monotonic() - t_iter0,
                    m.source,
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                )
                converged = True
                reason = Termination.CONVERGED
                print(
                    f"[Servo] iter {it}: 已收敛 err={raw_norm * 1000:.1f}mm "
                    f"(< {cfg.convergence_threshold_m * 1000:.1f}mm)"
                )
                break

            step = clamp_norm(raw3, cfg.per_step_limit_m)
            hit_cum_limit = False
            if cumulative_exceeded(
                float(np.linalg.norm(step)), cum_norm, cfg.cumulative_limit_m
            ):
                remain = max(0.0, float(cfg.cumulative_limit_m) - cum_norm)
                if remain < 1e-4:
                    logger.record_iter(
                        it,
                        raw_axes,
                        np.zeros(n_axes, dtype=np.float64),
                        time.monotonic() - t_iter0,
                        m.source,
                        note="cumulative_limit",
                        status="ok",
                        center_px=m.pick.center_px,
                        predicted_px=m.predicted_px,
                    )
                    reason = Termination.CUMULATIVE_LIMIT
                    print(
                        f"[Servo] iter {it}: 达到累积上限 {cfg.cumulative_limit_m * 1000:.1f}mm"
                    )
                    break
                step = clamp_norm(step, remain)
                hit_cum_limit = True

            if dry_run:
                logger.record_iter(
                    it,
                    raw_axes,
                    step[:n_axes],
                    time.monotonic() - t_iter0,
                    m.source,
                    note="dry_run",
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                )
                print(
                    f"[Servo][dry-run] iter {it}: raw={np.round(raw_axes * 1000, 1).tolist()}mm "
                    f"step={np.round(step[:n_axes] * 1000, 1).tolist()}mm ({m.source})"
                )
                reason = Termination.DRY_RUN
                break

            p_xyz = cmd_pre_xyz + cum + step
            pose_cmd = (
                float(p_xyz[0]),
                float(p_xyz[1]),
                float(p_xyz[2]),
                cmd_pre_rpy[0],
                cmd_pre_rpy[1],
                cmd_pre_rpy[2],
            )
            dur = min(max(float(cfg.move_duration_s), 0.3), 1.0)
            if not ctx.move(pose_cmd, dur):
                logger.record_iter(
                    it,
                    raw_axes,
                    np.zeros(n_axes, dtype=np.float64),
                    time.monotonic() - t_iter0,
                    m.source,
                    note="ik_failed",
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                )
                print(f"[Servo][WARN] iter {it}: 微调 IK 失败，终止伺服")
                reason = Termination.IK_FAILED
                break

            ctx.wait_motion(dur)
            if cfg.settle_time_s > 0.0:
                ctx.sleep(cfg.settle_time_s)
            ctx.estop_check()

            step_norm = float(np.linalg.norm(step))
            cum = cum + step
            cum_norm = min(float(cfg.cumulative_limit_m), cum_norm + step_norm)
            target = target + step

            if not ctx.feedback_ok():
                logger.record_iter(
                    it,
                    raw_axes,
                    step[:n_axes],
                    time.monotonic() - t_iter0,
                    m.source,
                    note="feedback_lost",
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                )
                print("[Servo][ERROR] 运动后反馈丢失，保持最后有效构型，终止伺服")
                reason = Termination.FEEDBACK_LOST
                break

            logger.record_iter(
                it,
                raw_axes,
                step[:n_axes],
                time.monotonic() - t_iter0,
                m.source,
                status="ok",
                center_px=m.pick.center_px,
                predicted_px=m.predicted_px,
            )
            print(
                f"[Servo] iter {it}: step={np.round(step[:n_axes] * 1000, 1).tolist()}mm "
                f"cum={cum_norm * 1000:.1f}mm ({m.source})"
            )
            if hit_cum_limit:
                reason = Termination.CUMULATIVE_LIMIT
                print(
                    f"[Servo] iter {it}: 达到累积上限 {cfg.cumulative_limit_m * 1000:.1f}mm"
                )
                break
        else:
            reason = Termination.MAX_ITERATIONS
            final_mm = (
                (last_raw_norm * 1000.0) if last_raw_norm is not None else float("nan")
            )
            print(f"[Servo][WARN] 未收敛 final={final_mm:.1f}mm")

        return _make_result()
    except BaseException:
        # EStopAbort (and any unexpected abort) still gets written to servo_log.json.
        reason = Termination.ESTOP
        raise
    finally:
        logger.write_summary(_make_result())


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
            sources=("top_surface", "cam_position", "rgb_centroid"),
            any_class=True,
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
        sources=("top_surface", "cam_position", "rgb_centroid"),
        any_class=True,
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
