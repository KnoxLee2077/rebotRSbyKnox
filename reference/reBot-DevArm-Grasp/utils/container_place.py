"""L3 cylinder-container placement geometry (task book 20261201-05 Phase 1).

Pure offline planning/perception helpers for the pen-holder drop pipeline.  This
module deliberately has no runtime orchestration dependency: it imports only
stdlib, NumPy and the shared gripper floor-drop primitives from
``utils.base_frame_grasp``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

try:
    from .base_frame_grasp import (
        PALM_HOUSING_BACK_X_M,
        PALM_HOUSING_HALF_Z_M,
        fingertip_floor_drop_m,
        palm_housing_floor_drop_m,
    )
except ImportError:  # pragma: no cover - flat scripts/sys.path fallback
    from utils.base_frame_grasp import (
        PALM_HOUSING_BACK_X_M,
        PALM_HOUSING_HALF_Z_M,
        fingertip_floor_drop_m,
        palm_housing_floor_drop_m,
    )


_WHERE = "pick_and_place.container"
_RIM_TOP_BAND_M = 0.022
_RIM_TOP_PAD_M = 0.008
_LOCKED_Z_BAND_M = 0.025
_LOCKED_ANNULUS_HALF_WIDTH_M = 0.022
_HUBER_DELTA_M = 0.004
_MAX_OBJECT_POINTS = 2048
_MAX_IN_HAND_TCP_X_M = 0.065


@dataclass(frozen=True)
class ContainerPlaceConfig:
    in_hand_depth_range_m: tuple[float, float] = (0.08, 0.24)
    rim_depth_range_m: tuple[float, float] = (0.14, 0.45)
    place_tilt_range_deg: tuple[float, float] = (15.0, 25.0)
    hover_above_rim_m: float = 0.060
    min_tip_clear_m: float = 0.015
    block_bottom_above_rim_m: float = 0.005
    exit_clear_m: float = 0.050
    converge_tol_m: float = 0.003
    reverify_threshold_m: float = 0.010
    max_step_m: float = 0.030
    max_refine_iters: int = 2
    min_rim_inliers: int = 120
    min_arc_span_deg: float = 90.0
    max_residual_mad_m: float = 0.005
    finger_box_x_range_m: tuple[float, float] = (-0.055, 0.012)
    finger_pad_thickness_m: float = 0.018
    finger_width_y_pad_m: float = 0.005
    finger_z_half_m: float = 0.014
    min_in_hand_pts: int = 40
    min_radial_clearance_m: float = 0.004
    block_low_percentile: float = 1.0
    cavity_warn_high_frac: float = 0.25
    cavity_warn_below_rim_m: float = 0.030
    cpp_backend: bool = False


@dataclass(frozen=True)
class CylinderRimEstimate:
    ok: bool
    reason: str
    center_xy_m: tuple[float, float]
    radius_m: float
    z_rim_m: float
    inlier_count: int
    arc_span_deg: float
    residual_mad_m: float
    cavity_high_frac: float
    cavity_fill_warn: bool


@dataclass(frozen=True)
class InHandObjectEstimate:
    present: bool
    reason: str
    n_pts: int
    points_tcp_m: np.ndarray
    center_tcp_m: np.ndarray
    protrusion_below_tcp_m: float
    horiz_radius_m: float
    clearance_m: float
    # Same-frame camera centre is retained so Stage-4 alignment can compare
    # object and rim in one camera observation before rotating the delta to base.
    # Optional solely so synthetic tests/users can construct the spec'd first
    # eight fields positionally; inspect_in_hand_object always populates it.
    center_cam_m: Optional[np.ndarray] = None


@dataclass(frozen=True)
class AlignmentStepDecision:
    action: str
    delta_xy_base_m: tuple[float, float]
    step_norm_m: float
    next_iter_idx: int
    reason: str


@dataclass(frozen=True)
class ContainerDropPlan:
    ok: bool
    reason: str
    T_hover: Optional[np.ndarray]
    T_release: Optional[np.ndarray]
    T_exit: Optional[np.ndarray]
    tilt_deg: float
    tip_floor_drop_m: float
    palm_floor_drop_m: float
    block_drop_below_tcp_m: float
    z_tcp_release_m: float
    q_hover: Optional[np.ndarray]
    q_release: Optional[np.ndarray]
    q_exit: Optional[np.ndarray]


def _fail_value(key: str, msg: str) -> ValueError:
    return ValueError(f"{_WHERE}.{key} {msg}")


def _finite_number(raw: dict[str, Any], key: str, default: float) -> float:
    val = raw.get(key, default)
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise _fail_value(key, f"must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise _fail_value(key, f"must be finite, got {val!r}")
    return out


def _finite_bool(raw: dict[str, Any], key: str, default: bool) -> bool:
    val = raw.get(key, default)
    if not isinstance(val, (bool, np.bool_)):
        raise _fail_value(key, f"must be a bool, got {val!r}")
    return bool(val)


def _finite_int(raw: dict[str, Any], key: str, default: int) -> int:
    val = raw.get(key, default)
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise _fail_value(key, f"must be an integer, got {val!r}")
    return int(val)


def _finite_range(raw: dict[str, Any], key: str, default: tuple[float, float]) -> tuple[float, float]:
    val = raw.get(key, default)
    if isinstance(val, (str, bytes)) or not hasattr(val, "__iter__"):
        raise _fail_value(key, f"must be a two-element finite range, got {val!r}")
    try:
        items = list(val)
    except TypeError as exc:
        raise _fail_value(key, f"must be a two-element finite range, got {val!r}") from exc
    if len(items) != 2:
        raise _fail_value(key, f"must have exactly two elements, got {val!r}")
    out: list[float] = []
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise _fail_value(key, f"must contain only finite numbers, got {val!r}")
        f = float(item)
        if not math.isfinite(f):
            raise _fail_value(key, f"must contain only finite numbers, got {val!r}")
        out.append(f)
    if not out[0] < out[1]:
        raise _fail_value(key, f"must be ordered lo < hi, got {val!r}")
    return (out[0], out[1])


def parse_container_place_config(raw: Any) -> ContainerPlaceConfig:
    """Strict fail-closed parser for the future ``pick_and_place.container`` node."""
    if raw is None:
        raw_d: dict[str, Any] = {}
    elif isinstance(raw, dict):
        raw_d = dict(raw)
    else:
        raise ValueError(f"{_WHERE} must be a mapping, got {type(raw).__name__}")

    _retired_key = "rust_" + "backend"
    if _retired_key in raw_d:
        raise ValueError(f"{_WHERE}.{_retired_key} was retired in 20261208-03a; use {_WHERE}.cpp_backend")

    allowed = set(ContainerPlaceConfig.__dataclass_fields__)
    unknown = sorted(set(raw_d) - allowed)
    if unknown:
        raise ValueError(f"{_WHERE} unknown key(s): {', '.join(unknown)}")

    cfg = ContainerPlaceConfig(
        in_hand_depth_range_m=_finite_range(raw_d, "in_hand_depth_range_m", ContainerPlaceConfig.in_hand_depth_range_m),
        rim_depth_range_m=_finite_range(raw_d, "rim_depth_range_m", ContainerPlaceConfig.rim_depth_range_m),
        place_tilt_range_deg=_finite_range(raw_d, "place_tilt_range_deg", ContainerPlaceConfig.place_tilt_range_deg),
        hover_above_rim_m=_finite_number(raw_d, "hover_above_rim_m", ContainerPlaceConfig.hover_above_rim_m),
        min_tip_clear_m=_finite_number(raw_d, "min_tip_clear_m", ContainerPlaceConfig.min_tip_clear_m),
        block_bottom_above_rim_m=_finite_number(raw_d, "block_bottom_above_rim_m", ContainerPlaceConfig.block_bottom_above_rim_m),
        exit_clear_m=_finite_number(raw_d, "exit_clear_m", ContainerPlaceConfig.exit_clear_m),
        converge_tol_m=_finite_number(raw_d, "converge_tol_m", ContainerPlaceConfig.converge_tol_m),
        reverify_threshold_m=_finite_number(raw_d, "reverify_threshold_m", ContainerPlaceConfig.reverify_threshold_m),
        max_step_m=_finite_number(raw_d, "max_step_m", ContainerPlaceConfig.max_step_m),
        max_refine_iters=_finite_int(raw_d, "max_refine_iters", ContainerPlaceConfig.max_refine_iters),
        min_rim_inliers=_finite_int(raw_d, "min_rim_inliers", ContainerPlaceConfig.min_rim_inliers),
        min_arc_span_deg=_finite_number(raw_d, "min_arc_span_deg", ContainerPlaceConfig.min_arc_span_deg),
        max_residual_mad_m=_finite_number(raw_d, "max_residual_mad_m", ContainerPlaceConfig.max_residual_mad_m),
        finger_box_x_range_m=_finite_range(raw_d, "finger_box_x_range_m", ContainerPlaceConfig.finger_box_x_range_m),
        finger_pad_thickness_m=_finite_number(raw_d, "finger_pad_thickness_m", ContainerPlaceConfig.finger_pad_thickness_m),
        finger_width_y_pad_m=_finite_number(raw_d, "finger_width_y_pad_m", ContainerPlaceConfig.finger_width_y_pad_m),
        finger_z_half_m=_finite_number(raw_d, "finger_z_half_m", ContainerPlaceConfig.finger_z_half_m),
        min_in_hand_pts=_finite_int(raw_d, "min_in_hand_pts", ContainerPlaceConfig.min_in_hand_pts),
        min_radial_clearance_m=_finite_number(raw_d, "min_radial_clearance_m", ContainerPlaceConfig.min_radial_clearance_m),
        block_low_percentile=_finite_number(raw_d, "block_low_percentile", ContainerPlaceConfig.block_low_percentile),
        cavity_warn_high_frac=_finite_number(raw_d, "cavity_warn_high_frac", ContainerPlaceConfig.cavity_warn_high_frac),
        cavity_warn_below_rim_m=_finite_number(raw_d, "cavity_warn_below_rim_m", ContainerPlaceConfig.cavity_warn_below_rim_m),
        cpp_backend=_finite_bool(raw_d, "cpp_backend", ContainerPlaceConfig.cpp_backend),
    )

    def require(cond: bool, key: str, msg: str) -> None:
        if not cond:
            raise _fail_value(key, msg)

    require(0.02 <= cfg.in_hand_depth_range_m[0] and cfg.in_hand_depth_range_m[1] <= 1.0,
            "in_hand_depth_range_m", "must lie inside [0.02, 1.0] m")
    require(0.02 <= cfg.rim_depth_range_m[0] and cfg.rim_depth_range_m[1] <= 2.0,
            "rim_depth_range_m", "must lie inside [0.02, 2.0] m")
    require(0.0 <= cfg.place_tilt_range_deg[0] and cfg.place_tilt_range_deg[1] <= 75.0,
            "place_tilt_range_deg", "must lie inside [0, 75] deg")
    require(0.0 <= cfg.hover_above_rim_m <= 0.20, "hover_above_rim_m", "must lie in [0, 0.20] m")
    require(0.0 <= cfg.min_tip_clear_m <= 0.08, "min_tip_clear_m", "must lie in [0, 0.08] m")
    require(0.0 <= cfg.block_bottom_above_rim_m <= 0.05, "block_bottom_above_rim_m", "must lie in [0, 0.05] m")
    require(0.0 <= cfg.exit_clear_m <= 0.20, "exit_clear_m", "must lie in [0, 0.20] m")
    require(0.0 < cfg.converge_tol_m < cfg.reverify_threshold_m < cfg.max_step_m <= 0.12,
            "converge_tol_m", "must satisfy 0 < converge_tol_m < reverify_threshold_m < max_step_m <= 0.12")
    require(1 <= cfg.max_refine_iters <= 6, "max_refine_iters", "must lie in [1, 6]")
    require(3 <= cfg.min_rim_inliers <= 20000, "min_rim_inliers", "must lie in [3, 20000]")
    require(10.0 <= cfg.min_arc_span_deg <= 360.0, "min_arc_span_deg", "must lie in [10, 360] deg")
    require(0.0005 <= cfg.max_residual_mad_m <= 0.030, "max_residual_mad_m", "must lie in [0.0005, 0.030] m")
    require(-0.20 <= cfg.finger_box_x_range_m[0] and cfg.finger_box_x_range_m[1] <= 0.12,
            "finger_box_x_range_m", "must lie inside [-0.20, 0.12] m")
    require(0.0 <= cfg.finger_pad_thickness_m <= 0.06, "finger_pad_thickness_m", "must lie in [0, 0.06] m")
    require(0.0 <= cfg.finger_width_y_pad_m <= 0.03, "finger_width_y_pad_m", "must lie in [0, 0.03] m")
    require(0.0 <= cfg.finger_z_half_m <= 0.06, "finger_z_half_m", "must lie in [0, 0.06] m")
    require(1 <= cfg.min_in_hand_pts <= 5000, "min_in_hand_pts", "must lie in [1, 5000]")
    require(0.0 <= cfg.min_radial_clearance_m <= 0.03, "min_radial_clearance_m", "must lie in [0, 0.03] m")
    require(0.0 <= cfg.block_low_percentile <= 20.0, "block_low_percentile", "must lie in [0, 20] percent")
    require(0.0 <= cfg.cavity_warn_high_frac <= 1.0, "cavity_warn_high_frac", "must lie in [0, 1]")
    require(0.0 <= cfg.cavity_warn_below_rim_m <= 0.12, "cavity_warn_below_rim_m", "must lie in [0, 0.12] m")
    return cfg


def _rim_failure(reason: str, *, center_xy_m: tuple[float, float] | None = None,
                 radius_m: float = float("nan"), z_rim_m: float = float("nan"),
                 inlier_count: int = 0, arc_span_deg: float = 0.0,
                 residual_mad_m: float = float("nan"), cavity_high_frac: float = 0.0,
                 cavity_fill_warn: bool = False) -> CylinderRimEstimate:
    nan = float("nan")
    return CylinderRimEstimate(
        ok=False,
        reason=str(reason),
        center_xy_m=(nan, nan) if center_xy_m is None else (float(center_xy_m[0]), float(center_xy_m[1])),
        radius_m=float(radius_m),
        z_rim_m=float(z_rim_m),
        inlier_count=int(inlier_count),
        arc_span_deg=float(arc_span_deg),
        residual_mad_m=float(residual_mad_m),
        cavity_high_frac=float(cavity_high_frac),
        cavity_fill_warn=bool(cavity_fill_warn),
    )


def _as_points3(points: Any, name: str) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must be an (N, 3) point array, got shape={arr.shape}")
    if arr.shape[0] == 0:
        return arr.copy()
    return arr[np.all(np.isfinite(arr), axis=1)].copy()


def _xy2(xy: Any, name: str) -> tuple[float, float]:
    if isinstance(xy, (str, bytes)):
        raise ValueError(f"{name} must be a finite (x, y) pair")
    try:
        vals = list(xy)
    except TypeError as exc:
        raise ValueError(f"{name} must be a finite (x, y) pair") from exc
    if len(vals) != 2 or not all(math.isfinite(float(v)) for v in vals):
        raise ValueError(f"{name} must be a finite (x, y) pair")
    return (float(vals[0]), float(vals[1]))


def _kasa_circle(xy: np.ndarray) -> tuple[np.ndarray, float]:
    if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] < 3:
        raise ValueError("Kasa circle fit needs at least three (x, y) points")
    x = xy[:, 0]
    y = xy[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    center = 0.5 * sol[:2]
    rad2 = float(sol[2] + center @ center)
    if not np.all(np.isfinite(center)) or not math.isfinite(rad2) or rad2 <= 0.0:
        raise ValueError("degenerate circle fit")
    return np.asarray(center, dtype=np.float64), float(math.sqrt(rad2))


def _mad(vals: np.ndarray) -> float:
    if len(vals) == 0:
        return float("nan")
    med = float(np.median(vals))
    return float(np.median(np.abs(vals - med)))


def _arc_span_deg(xy: np.ndarray, center_xy: np.ndarray) -> float:
    """Angular coverage after 5-degree-bin density filtering of sparse fliers."""
    if len(xy) < 2:
        return 0.0
    ang = np.degrees(np.arctan2(xy[:, 1] - float(center_xy[1]), xy[:, 0] - float(center_xy[0]))) % 360.0
    nbin = 72  # 5 deg/bin
    idx = np.floor(ang / 5.0).astype(int) % nbin
    counts = np.bincount(idx, minlength=nbin)
    min_count = 1 if len(xy) < 40 else 2
    dense = counts[idx] >= min_count
    if int(np.count_nonzero(dense)) < 2:
        return 0.0
    dense_ang = np.sort(ang[dense])
    gaps = np.diff(np.r_[dense_ang, dense_ang[0] + 360.0])
    return float(max(0.0, 360.0 - float(np.max(gaps))))


def _cavity_fill_stats(points: np.ndarray, center_xy: np.ndarray, radius_m: float,
                       z_rim_m: float, table_z_m: Optional[float], cfg: ContainerPlaceConfig) -> tuple[float, bool]:
    r = np.hypot(points[:, 0] - float(center_xy[0]), points[:, 1] - float(center_xy[1]))
    z = points[:, 2]
    zlo = float(table_z_m) + 0.005 if table_z_m is not None else -float("inf")
    inside = (
        (r < 0.60 * float(radius_m))
        & (z >= zlo)
        & (z <= float(z_rim_m) + 0.030)
    )
    den = int(np.count_nonzero(inside))
    if den <= 0:
        return 0.0, False
    high = inside & (z > float(z_rim_m) - float(cfg.cavity_warn_below_rim_m))
    frac = float(np.count_nonzero(high)) / float(den)
    return frac, bool(frac > float(cfg.cavity_warn_high_frac))


def _validate_rim_result(points: np.ndarray, q_in: np.ndarray, center: np.ndarray, radius: float,
                         z_rim: float, residual_mad: float, table_z_m: Optional[float],
                         cfg: ContainerPlaceConfig) -> CylinderRimEstimate:
    arc = _arc_span_deg(q_in[:, :2], center)
    n_in = int(len(q_in))
    cavity_frac, cavity_warn = _cavity_fill_stats(points, center, radius, z_rim, table_z_m, cfg)
    common = dict(
        center_xy_m=(float(center[0]), float(center[1])),
        radius_m=float(radius),
        z_rim_m=float(z_rim),
        inlier_count=n_in,
        arc_span_deg=float(arc),
        residual_mad_m=float(residual_mad),
        cavity_high_frac=float(cavity_frac),
        cavity_fill_warn=bool(cavity_warn),
    )
    if not (0.015 <= float(radius) <= 0.120):
        return _rim_failure("radius_out_of_bounds", **common)
    if n_in < int(cfg.min_rim_inliers):
        return _rim_failure("insufficient_rim_inliers", **common)
    if float(arc) < float(cfg.min_arc_span_deg):
        return _rim_failure("arc_span_too_small", **common)
    if not math.isfinite(float(residual_mad)) or float(residual_mad) > float(cfg.max_residual_mad_m):
        return _rim_failure("residual_mad_too_large", **common)
    return CylinderRimEstimate(ok=True, reason="ok", **common)


def _rim_from_dict(d: dict[str, Any]) -> CylinderRimEstimate:
    cxy = d["center_xy_m"]
    return CylinderRimEstimate(
        ok=bool(d["ok"]),
        reason=str(d["reason"]),
        center_xy_m=(float(cxy[0]), float(cxy[1])),
        radius_m=float(d["radius_m"]),
        z_rim_m=float(d["z_rim_m"]),
        inlier_count=int(d["inlier_count"]),
        arc_span_deg=float(d["arc_span_deg"]),
        residual_mad_m=float(d["residual_mad_m"]),
        cavity_high_frac=float(d["cavity_high_frac"]),
        cavity_fill_warn=bool(d["cavity_fill_warn"]),
    )


def fit_cylinder_rim(
    points_base: np.ndarray,
    rough_xy_m: tuple[float, float],
    table_z_m: float,
    cfg: ContainerPlaceConfig,
    *,
    prior_radius_m: Optional[float] = None,
    prior_height_m: Optional[float] = None,
    use_cpp: Optional[bool] = None,
) -> CylinderRimEstimate:
    """Stage-0 free 3-DOF rim fit ``(cx, cy, R)`` from base-frame points.

    The fit is restricted to a cylindrical ROI around the taught rough centre and
    to the top 22 mm height band, then iteratively Kasa-fitted with radial MAD
    trimming.  Cavity fill is diagnostic-only and never affects ``ok``.
    """
    pts = _as_points3(points_base, "points_base")
    rough = _xy2(rough_xy_m, "rough_xy_m")
    if not math.isfinite(float(table_z_m)):
        raise ValueError("table_z_m must be finite")
    if prior_radius_m is not None:
        if not math.isfinite(float(prior_radius_m)) or float(prior_radius_m) <= 0.0:
            raise ValueError("prior_radius_m must be positive and finite when provided")
    if prior_height_m is not None:
        if not math.isfinite(float(prior_height_m)) or float(prior_height_m) <= 0.0:
            raise ValueError("prior_height_m must be positive and finite when provided")
    cpp_on = bool(getattr(cfg, "cpp_backend", False)) if use_cpp is None else bool(use_cpp)
    if cpp_on:
        from cpp_core import require_cpp_geometry_3d  # noqa: PLC0415

        cc = require_cpp_geometry_3d()
        res = cc.fit_cylinder_rim_core(
            np.ascontiguousarray(pts, dtype=np.float64),
            (float(rough[0]), float(rough[1])),
            float(table_z_m),
            int(cfg.min_rim_inliers),
            float(cfg.min_arc_span_deg),
            float(cfg.max_residual_mad_m),
            float(cfg.cavity_warn_high_frac),
            float(cfg.cavity_warn_below_rim_m),
            None if prior_radius_m is None else float(prior_radius_m),
            None if prior_height_m is None else float(prior_height_m),
        )
        return _rim_from_dict(dict(res))
    if prior_radius_m is not None:
        radial_window = float(prior_radius_m) + 0.040
    else:
        radial_window = 0.085
    if prior_height_m is not None:
        z_top = float(table_z_m) + float(prior_height_m)
    else:
        r0 = np.hypot(pts[:, 0] - rough[0], pts[:, 1] - rough[1]) if len(pts) else np.array([])
        seed = pts[(r0 < radial_window) & (pts[:, 2] > float(table_z_m) + 0.02) & (pts[:, 2] < float(table_z_m) + 0.25)] if len(pts) else pts
        if len(seed) < 3:
            return _rim_failure("no_rim_band_points")
        z_top = float(np.percentile(seed[:, 2], 90.0))

    rr = np.hypot(pts[:, 0] - rough[0], pts[:, 1] - rough[1]) if len(pts) else np.array([])
    zlo = z_top - _RIM_TOP_BAND_M
    zhi = z_top + _RIM_TOP_PAD_M
    band = pts[(rr < radial_window) & (pts[:, 2] >= zlo) & (pts[:, 2] <= zhi)] if len(pts) else pts
    if len(band) < 3:
        return _rim_failure("no_rim_band_points")

    inliers = np.ones(len(band), dtype=bool)
    center = np.array(rough, dtype=np.float64)
    radius = float(prior_radius_m or 0.0425)
    try:
        for _ in range(3):
            center, radius = _kasa_circle(band[inliers, :2])
            r = np.hypot(band[:, 0] - center[0], band[:, 1] - center[1])
            residual = r - radius
            active = residual[inliers]
            med = float(np.median(active))
            mad = float(np.median(np.abs(active - med)))
            tol = max(0.004, 3.0 * mad)
            new_inliers = np.abs(residual - med) <= tol
            if int(np.count_nonzero(new_inliers)) < 3:
                break
            if np.array_equal(new_inliers, inliers):
                inliers = new_inliers
                break
            inliers = new_inliers
        center, radius = _kasa_circle(band[inliers, :2])
    except (ValueError, np.linalg.LinAlgError):
        return _rim_failure("rim_fit_failed")

    q_in = band[inliers]
    if len(q_in) < 3:
        return _rim_failure("insufficient_rim_inliers", center_xy_m=(float(center[0]), float(center[1])), radius_m=radius)
    r_in = np.hypot(q_in[:, 0] - center[0], q_in[:, 1] - center[1])
    residual = r_in - radius
    residual_mad = _mad(residual)
    z_rim = float(np.percentile(q_in[:, 2], 90.0))
    return _validate_rim_result(pts, q_in, center, radius, z_rim, residual_mad, float(table_z_m), cfg)


def fit_rim_locked_radius(
    points_base: np.ndarray,
    init_xy_m: tuple[float, float],
    fixed_radius_m: float,
    z_rim_hint_m: float,
    cfg: ContainerPlaceConfig,
    *,
    use_cpp: Optional[bool] = None,
) -> CylinderRimEstimate:
    """Stage-4 locked-radius Huber/IRLS rim-centre fit.

    Only ``(cx, cy)`` are optimized.  The radius locked from Stage 0 prevents a
    partially occluded rim arc from collapsing into the held block/finger clutter.
    """
    pts = _as_points3(points_base, "points_base")
    init = np.array(_xy2(init_xy_m, "init_xy_m"), dtype=np.float64)
    if not math.isfinite(float(fixed_radius_m)) or not (0.015 <= float(fixed_radius_m) <= 0.120):
        raise ValueError("fixed_radius_m must be finite and inside [0.015, 0.120] m")
    if not math.isfinite(float(z_rim_hint_m)):
        raise ValueError("z_rim_hint_m must be finite")
    cpp_on = bool(getattr(cfg, "cpp_backend", False)) if use_cpp is None else bool(use_cpp)
    if cpp_on:
        from cpp_core import require_cpp_geometry_3d  # noqa: PLC0415

        cc = require_cpp_geometry_3d()
        res = cc.fit_rim_locked_radius_core(
            np.ascontiguousarray(pts, dtype=np.float64),
            (float(init[0]), float(init[1])),
            float(fixed_radius_m),
            float(z_rim_hint_m),
            int(cfg.min_rim_inliers),
            float(cfg.min_arc_span_deg),
            float(cfg.max_residual_mad_m),
            float(cfg.cavity_warn_high_frac),
            float(cfg.cavity_warn_below_rim_m),
        )
        return _rim_from_dict(dict(res))
    radius = float(fixed_radius_m)
    if len(pts) == 0:
        return _rim_failure("no_rim_band_points", center_xy_m=(float(init[0]), float(init[1])), radius_m=radius,
                            z_rim_m=float(z_rim_hint_m))

    d0 = np.hypot(pts[:, 0] - init[0], pts[:, 1] - init[1])
    roi = (
        (d0 < max(0.085, radius + 0.045))
        & (np.abs(pts[:, 2] - float(z_rim_hint_m)) <= _LOCKED_Z_BAND_M)
        & (np.abs(d0 - radius) <= _LOCKED_ANNULUS_HALF_WIDTH_M)
    )
    q = pts[roi]
    if len(q) < 3:
        return _rim_failure("no_rim_band_points", center_xy_m=(float(init[0]), float(init[1])), radius_m=radius,
                            z_rim_m=float(z_rim_hint_m), inlier_count=int(len(q)))

    center = init.copy()
    converged = False
    try:
        for _ in range(25):
            r = np.maximum(np.hypot(q[:, 0] - center[0], q[:, 1] - center[1]), 1e-9)
            residual = r - radius
            abs_r = np.abs(residual)
            weights = np.ones_like(residual)
            huber = abs_r > _HUBER_DELTA_M
            weights[huber] = _HUBER_DELTA_M / abs_r[huber]
            # Lower horizontal mesh wires belong to the tapered wall, while
            # points above the hint are usually held-object/flying clutter.
            # Peak the height weight at the rim hint and taper both sides.
            zfrac = np.abs(q[:, 2] - float(z_rim_hint_m)) / _LOCKED_Z_BAND_M
            zweight = 0.35 + 0.65 * np.clip(1.0 - zfrac, 0.0, 1.0)
            weights = weights * zweight
            J = np.column_stack([(center[0] - q[:, 0]) / r, (center[1] - q[:, 1]) / r])
            JW = J * weights[:, None]
            H = JW.T @ J + 1e-9 * np.eye(2)
            g = JW.T @ residual
            step = np.linalg.solve(H, -g)
            step_norm = float(np.linalg.norm(step))
            if step_norm > 0.020:
                step *= 0.020 / step_norm
                step_norm = 0.020
            center = center + step
            if not np.all(np.isfinite(center)):
                return _rim_failure("locked_fit_not_converged", center_xy_m=(float(init[0]), float(init[1])), radius_m=radius,
                                    z_rim_m=float(z_rim_hint_m), inlier_count=int(len(q)))
            if step_norm < 1e-7:
                converged = True
                break
    except np.linalg.LinAlgError:
        return _rim_failure("locked_fit_not_converged", center_xy_m=(float(init[0]), float(init[1])), radius_m=radius,
                            z_rim_m=float(z_rim_hint_m), inlier_count=int(len(q)))
    if not converged:
        return _rim_failure("locked_fit_not_converged", center_xy_m=(float(center[0]), float(center[1])), radius_m=radius,
                            z_rim_m=float(z_rim_hint_m), inlier_count=int(len(q)))

    r = np.hypot(q[:, 0] - center[0], q[:, 1] - center[1])
    residual = r - radius
    med = float(np.median(residual))
    mad = float(np.median(np.abs(residual - med)))
    tol = max(0.006, 3.0 * mad)
    inl = np.abs(residual - med) <= tol
    q_in = q[inl]
    if len(q_in) < 3:
        return _rim_failure("insufficient_rim_inliers", center_xy_m=(float(center[0]), float(center[1])), radius_m=radius,
                            z_rim_m=float(z_rim_hint_m), inlier_count=int(len(q_in)))
    residual_in = np.hypot(q_in[:, 0] - center[0], q_in[:, 1] - center[1]) - radius
    residual_mad = _mad(residual_in)
    z_rim = float(np.percentile(q_in[:, 2], 90.0))
    # The locked Stage-4 signature has no table plane.  Cavity statistics are
    # therefore evaluated only over the already close-depth ROI (no fabricated
    # table height); Stage-0 remains the authoritative fill-level estimate.
    z_for_stats = z_rim if math.isfinite(z_rim) else float(z_rim_hint_m)
    return _validate_rim_result(pts, q_in, center, radius, z_for_stats, residual_mad, None, cfg)


def _empty_in_hand(reason: str) -> InHandObjectEstimate:
    empty = np.empty((0, 3), dtype=np.float32)
    nan3 = np.array([float("nan"), float("nan"), float("nan")], dtype=np.float64)
    return InHandObjectEstimate(
        present=False,
        reason=str(reason),
        n_pts=0,
        points_tcp_m=empty,
        center_tcp_m=nan3.copy(),
        protrusion_below_tcp_m=0.0,
        horiz_radius_m=0.0,
        clearance_m=float("inf"),
        center_cam_m=nan3.copy(),
    )


def _valid_mat4(T: Any, name: str) -> np.ndarray:
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite (4, 4) transform")
    return arr


def inspect_in_hand_object(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2tcp: np.ndarray,
    jaw_gap_m: float,
    cfg: ContainerPlaceConfig,
    *,
    R_inner_m: Optional[float] = None,
    use_cpp: Optional[bool] = None,
) -> InHandObjectEstimate:
    """Extract the held block in TCP coordinates while subtracting finger boxes.

    ``depth_mm`` is the same camera depth frame used for rim refinement.  Only
    the independent close-range window ``cfg.in_hand_depth_range_m`` is used.
    """
    depth = np.asarray(depth_mm, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError("depth_mm must be a non-empty 2D array")
    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.shape != (3, 3) or not np.all(np.isfinite(K_arr)):
        raise ValueError("K must be a finite (3, 3) matrix")
    T = _valid_mat4(T_cam2tcp, "T_cam2tcp")
    if not math.isfinite(float(jaw_gap_m)) or float(jaw_gap_m) < 0.0:
        raise ValueError("jaw_gap_m must be a finite non-negative number")
    if R_inner_m is not None and (not math.isfinite(float(R_inner_m)) or float(R_inner_m) <= 0.0):
        raise ValueError("R_inner_m must be positive and finite when provided")

    cpp_on = bool(getattr(cfg, "cpp_backend", False)) if use_cpp is None else bool(use_cpp)
    if cpp_on:
        from cpp_core import require_cpp_geometry_3d  # noqa: PLC0415

        cc = require_cpp_geometry_3d()
        res = cc.inspect_in_hand_object_core(
            np.ascontiguousarray(depth, dtype=np.float32),
            np.ascontiguousarray(K_arr, dtype=np.float64),
            np.ascontiguousarray(T, dtype=np.float64),
            float(jaw_gap_m),
            (float(cfg.in_hand_depth_range_m[0]), float(cfg.in_hand_depth_range_m[1])),
            (float(cfg.finger_box_x_range_m[0]), float(cfg.finger_box_x_range_m[1])),
            float(cfg.finger_pad_thickness_m),
            float(cfg.finger_z_half_m),
            float(PALM_HOUSING_BACK_X_M),
            float(_MAX_IN_HAND_TCP_X_M),
            int(cfg.min_in_hand_pts),
            float(cfg.min_radial_clearance_m),
            None if R_inner_m is None else float(R_inner_m),
            int(_MAX_OBJECT_POINTS),
        )
        return InHandObjectEstimate(
            present=bool(res["present"]),
            reason=str(res["reason"]),
            n_pts=int(res["n_pts"]),
            points_tcp_m=np.asarray(res["points_tcp_m"], dtype=np.float32),
            center_tcp_m=np.asarray(res["center_tcp_m"], dtype=np.float64),
            protrusion_below_tcp_m=float(res["protrusion_below_tcp_m"]),
            horiz_radius_m=float(res["horiz_radius_m"]),
            clearance_m=float(res["clearance_m"]),
            center_cam_m=np.asarray(res["center_cam_m"], dtype=np.float64),
        )

    lo, hi = (float(cfg.in_hand_depth_range_m[0]), float(cfg.in_hand_depth_range_m[1]))
    z_m = depth.astype(np.float64) * 0.001
    valid = np.isfinite(z_m) & (z_m >= lo) & (z_m <= hi)
    if not np.any(valid):
        return _empty_in_hand("object_missing_or_slipped")
    vs, us = np.nonzero(valid)
    z = z_m[vs, us]
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
    pts_cam = np.stack([(us.astype(np.float64) - cx) * z / fx,
                        (vs.astype(np.float64) - cy) * z / fy,
                        z], axis=1)
    pts_tcp = pts_cam @ T[:3, :3].T + T[:3, 3]

    half_gap = max(0.0, 0.5 * float(jaw_gap_m))
    xlo, xhi = float(cfg.finger_box_x_range_m[0]), float(cfg.finger_box_x_range_m[1])
    y_inner = max(0.0, half_gap - 0.002)
    y_outer = half_gap + float(cfg.finger_pad_thickness_m)
    in_x = (pts_tcp[:, 0] >= xlo) & (pts_tcp[:, 0] <= xhi)
    abs_y = np.abs(pts_tcp[:, 1])
    in_y = (abs_y >= y_inner) & (abs_y <= y_outer)
    in_z = np.abs(pts_tcp[:, 2]) <= float(cfg.finger_z_half_m)
    finger = in_x & in_y & in_z
    palm = pts_tcp[:, 0] < -float(PALM_HOUSING_BACK_X_M)
    too_far = pts_tcp[:, 0] > float(_MAX_IN_HAND_TCP_X_M)
    keep = ~(finger | palm | too_far)
    obj_tcp = pts_tcp[keep]
    obj_cam = pts_cam[keep]
    if len(obj_tcp) < int(cfg.min_in_hand_pts):
        return _empty_in_hand("object_missing_or_slipped")

    # Compactness trim: one robust MAD pass per TCP axis removes sparse flying
    # pixels without shrinking the true rectangular block envelope.
    med0 = np.median(obj_tcp, axis=0)
    mad0 = np.median(np.abs(obj_tcp - med0[None, :]), axis=0)
    tol = np.maximum(0.008, 3.5 * mad0)
    compact = np.all(np.abs(obj_tcp - med0[None, :]) <= tol[None, :], axis=1)
    if int(np.count_nonzero(compact)) >= max(3, int(math.ceil(0.5 * int(cfg.min_in_hand_pts)))):
        obj_tcp = obj_tcp[compact]
        obj_cam = obj_cam[compact]
    if len(obj_tcp) < int(cfg.min_in_hand_pts):
        return _empty_in_hand("object_missing_or_slipped")

    center_tcp = np.median(obj_tcp, axis=0).astype(np.float64)
    center_cam = np.median(obj_cam, axis=0).astype(np.float64)
    protrusion = max(0.0, float(np.percentile(obj_tcp[:, 0], 95.0)))
    # tool_x is the finger/protrusion axis, not a horizontal container-clearance
    # axis.  The conservative horizontal envelope therefore uses the two axes
    # transverse to it (opening direction y and width/depth direction z).
    # Robust 95th percentile resists single flying depth pixels at object/finger borders
    # while preserving the true wide-object envelope check.
    horiz_radius = float(
        np.percentile(
            np.hypot(obj_tcp[:, 1] - center_tcp[1], obj_tcp[:, 2] - center_tcp[2]),
            95.0,
        )
    )
    clearance = float("inf") if R_inner_m is None else float(R_inner_m) - horiz_radius
    reason = "ok"
    if R_inner_m is not None and clearance < float(cfg.min_radial_clearance_m):
        reason = "object_too_wide"

    stride = max(1, int(math.ceil(len(obj_tcp) / float(_MAX_OBJECT_POINTS))))
    pts_out = np.ascontiguousarray(obj_tcp[::stride].astype(np.float32))
    return InHandObjectEstimate(
        present=True,
        reason=reason,
        n_pts=int(len(obj_tcp)),
        points_tcp_m=pts_out,
        center_tcp_m=center_tcp,
        protrusion_below_tcp_m=float(protrusion),
        horiz_radius_m=float(horiz_radius),
        clearance_m=float(clearance),
        center_cam_m=center_cam,
    )


def _alignment_abort(delta: tuple[float, float], step: float, iter_idx: int, reason: str) -> AlignmentStepDecision:
    return AlignmentStepDecision(
        action="abort_no_release",
        delta_xy_base_m=(float(delta[0]), float(delta[1])),
        step_norm_m=float(step),
        next_iter_idx=int(iter_idx),
        reason=str(reason),
    )


def compute_same_frame_alignment(
    obj_est: InHandObjectEstimate,
    rim_est: CylinderRimEstimate,
    T_cam2base: np.ndarray,
    cfg: ContainerPlaceConfig,
    *,
    iter_idx: int = 0,
) -> AlignmentStepDecision:
    """Decide the Stage-4 horizontal correction from one camera observation.

    ``iter_idx`` is the number of correction moves already executed.  The object
    centre is reprojected with the same ``T_cam2base`` as the rim measurement so
    hand-eye translation errors largely cancel in the relative delta.
    """
    if isinstance(iter_idx, bool) or not isinstance(iter_idx, (int, np.integer)):
        raise ValueError("iter_idx must be a non-negative integer")
    iter_idx = int(iter_idx)
    T = _valid_mat4(T_cam2base, "T_cam2base")
    zero = (0.0, 0.0)
    if iter_idx < 0:
        return _alignment_abort(zero, float("nan"), iter_idx, "invalid_iter_idx")
    if not bool(obj_est.present):
        return _alignment_abort(zero, float("nan"), iter_idx, "object_missing_or_slipped")
    if str(obj_est.reason) == "object_too_wide":
        return _alignment_abort(zero, float("nan"), iter_idx, "object_too_wide")
    if not bool(rim_est.ok):
        return _alignment_abort(zero, float("nan"), iter_idx, f"rim_unavailable:{rim_est.reason}")

    center_cam_raw = getattr(obj_est, "center_cam_m", None)
    if center_cam_raw is None:
        # Compatibility fallback for manually constructed synthetic estimates
        # which only carry the eight task-book fields.  Production estimates
        # from inspect_in_hand_object always use center_cam_m.
        center_cam_raw = getattr(obj_est, "center_tcp_m", None)
    center_cam = np.asarray(center_cam_raw, dtype=np.float64) if center_cam_raw is not None else np.array([])
    if center_cam.shape != (3,) or not np.all(np.isfinite(center_cam)):
        return _alignment_abort(zero, float("nan"), iter_idx, "missing_same_frame_object_center")
    obj_base = T[:3, :3] @ center_cam + T[:3, 3]
    delta_arr = np.array([float(rim_est.center_xy_m[0]) - float(obj_base[0]),
                          float(rim_est.center_xy_m[1]) - float(obj_base[1])], dtype=np.float64)
    if not np.all(np.isfinite(delta_arr)):
        return _alignment_abort(zero, float("nan"), iter_idx, "nonfinite_alignment")
    delta = (float(delta_arr[0]), float(delta_arr[1]))
    step = float(np.linalg.norm(delta_arr))

    if step > float(cfg.max_step_m):
        return _alignment_abort(delta, step, iter_idx, "offset_exceeds_max_step")
    if step <= float(cfg.converge_tol_m):
        return AlignmentStepDecision("converged", delta, step, iter_idx, "converged")
    if iter_idx >= int(cfg.max_refine_iters):
        return _alignment_abort(delta, step, iter_idx, "refine_iters_exceeded")
    if step <= float(cfg.reverify_threshold_m):
        return AlignmentStepDecision("refine_once", delta, step, iter_idx + 1, "small_offset_refine")
    if iter_idx == 0:
        return AlignmentStepDecision("refine_and_reverify", delta, step, 1, "large_offset_initial_refine")
    return _alignment_abort(delta, step, iter_idx, "reverify_large_offset_abort")


def _container_tcp_rotation(tilt_rad: float, tilt_azimuth_rad: float) -> np.ndarray:
    """No-roll container pose: tool_y stays horizontal, tool_x tilts toward azimuth."""
    st, ct = math.sin(float(tilt_rad)), math.cos(float(tilt_rad))
    psi = float(tilt_azimuth_rad)
    tool_x = np.array([st * math.cos(psi), st * math.sin(psi), -ct], dtype=np.float64)
    tool_y = np.array([-math.sin(psi), math.cos(psi), 0.0], dtype=np.float64)
    tool_y -= float(np.dot(tool_y, tool_x)) * tool_x
    tool_y /= max(float(np.linalg.norm(tool_y)), 1e-12)
    tool_z = np.cross(tool_x, tool_y)
    tool_z /= max(float(np.linalg.norm(tool_z)), 1e-12)
    return np.column_stack([tool_x, tool_y, tool_z])


def _mat4(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(p, dtype=np.float64)
    return T


def _drop_failure(reason: str, tilt_deg: float) -> ContainerDropPlan:
    return ContainerDropPlan(
        ok=False,
        reason=str(reason),
        T_hover=None,
        T_release=None,
        T_exit=None,
        tilt_deg=float(tilt_deg),
        tip_floor_drop_m=float("nan"),
        palm_floor_drop_m=float("nan"),
        block_drop_below_tcp_m=float("nan"),
        z_tcp_release_m=float("nan"),
        q_hover=None,
        q_release=None,
        q_exit=None,
    )


def _yaw_candidates(center_xy_m: tuple[float, float]) -> list[float]:
    x, y = float(center_xy_m[0]), float(center_xy_m[1])
    base = math.atan2(y, x) if math.hypot(x, y) > 1e-9 else 0.0
    offsets = (0.0, math.pi, math.pi / 2.0, -math.pi / 2.0,
               math.pi / 4.0, -math.pi / 4.0, 3.0 * math.pi / 4.0, -3.0 * math.pi / 4.0)
    out: list[float] = []
    for off in offsets:
        yaw = base + off
        if not any(abs((yaw - old + math.pi) % (2.0 * math.pi) - math.pi) < 1e-9 for old in out):
            out.append(yaw)
    return out


def _call_ik_check(ik_check: Any, T: np.ndarray, q_seed: np.ndarray) -> Optional[np.ndarray]:
    q = ik_check(T, q_seed)
    if q is None:
        return None
    arr = np.asarray(q, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        return None
    return arr.copy()


def build_container_drop_poses(
    rim_est: CylinderRimEstimate,
    obj_est: InHandObjectEstimate,
    table_z_m: float,
    cfg: ContainerPlaceConfig,
    *,
    target_tilt_deg: float = 20.0,
    ik_check: Any = None,
    q_seed: Optional[np.ndarray] = None,
    fingertip_beyond_tcp_m: float = 0.005,
    finger_half_thickness_m: float = 0.008,
) -> ContainerDropPlan:
    """Build hover/release/exit poses with both block-bottom and gripper constraints.

    The block lower bound is computed by rotating the actual retained TCP point
    cloud with the planned ``R`` — never by a ``protrusion * cos(tilt)``
    shortcut, which would miss the ``half_width * sin(tilt)`` contribution of a
    wide block.
    """
    if not math.isfinite(float(target_tilt_deg)):
        raise ValueError("target_tilt_deg must be finite")
    if (isinstance(fingertip_beyond_tcp_m, (bool, np.bool_))
            or not isinstance(fingertip_beyond_tcp_m, (int, float, np.integer, np.floating))
            or not math.isfinite(float(fingertip_beyond_tcp_m))
            or float(fingertip_beyond_tcp_m) < 0.0):
        raise ValueError(f"fingertip_beyond_tcp_m must be finite >= 0, got {fingertip_beyond_tcp_m!r}")
    if (isinstance(finger_half_thickness_m, (bool, np.bool_))
            or not isinstance(finger_half_thickness_m, (int, float, np.integer, np.floating))
            or not math.isfinite(float(finger_half_thickness_m))
            or float(finger_half_thickness_m) < 0.0):
        raise ValueError(f"finger_half_thickness_m must be finite >= 0, got {finger_half_thickness_m!r}")
    if not (float(cfg.place_tilt_range_deg[0]) <= float(target_tilt_deg) <= float(cfg.place_tilt_range_deg[1])):
        raise ValueError(
            f"target_tilt_deg must lie inside place_tilt_range_deg "
            f"[{cfg.place_tilt_range_deg[0]}, {cfg.place_tilt_range_deg[1]}], got {target_tilt_deg!r}")
    if not math.isfinite(float(table_z_m)):
        raise ValueError("table_z_m must be finite")
    if not bool(rim_est.ok):
        return _drop_failure(f"rim_unavailable:{rim_est.reason}", float(target_tilt_deg))
    if not bool(obj_est.present):
        return _drop_failure("object_missing_or_slipped", float(target_tilt_deg))
    if str(obj_est.reason) == "object_too_wide":
        return _drop_failure("object_too_wide", float(target_tilt_deg))
    pts_tcp = np.asarray(obj_est.points_tcp_m, dtype=np.float64)
    if pts_tcp.ndim != 2 or pts_tcp.shape[1] != 3 or len(pts_tcp) == 0 or not np.all(np.isfinite(pts_tcp)):
        return _drop_failure("object_points_empty", float(target_tilt_deg))
    center_tcp = np.asarray(obj_est.center_tcp_m, dtype=np.float64)
    if center_tcp.shape != (3,) or not np.all(np.isfinite(center_tcp)):
        return _drop_failure("object_center_invalid", float(target_tilt_deg))

    seed = np.zeros(6, dtype=np.float64) if q_seed is None else np.asarray(q_seed, dtype=np.float64).copy()
    if seed.ndim != 1 or not np.all(np.isfinite(seed)):
        raise ValueError("q_seed must be a finite 1D array when provided")

    tilt = math.radians(float(target_tilt_deg))
    last_reason = "ik_unreachable"
    for yaw in _yaw_candidates(rim_est.center_xy_m):
        R = _container_tcp_rotation(tilt, yaw)
        z_rel = (pts_tcp @ R.T)[:, 2]
        low = float(np.percentile(z_rel, float(cfg.block_low_percentile)))
        block_drop = max(0.0, -low)
        z_from_block = float(rim_est.z_rim_m) + block_drop + float(cfg.block_bottom_above_rim_m)
        tip_drop = float(fingertip_floor_drop_m(
            R,
            fingertip_beyond_tcp_m=float(fingertip_beyond_tcp_m),
            finger_half_thickness_m=float(finger_half_thickness_m),
        ))
        palm_drop = float(palm_housing_floor_drop_m(R))
        z_from_gripper = float(rim_est.z_rim_m) + max(tip_drop, palm_drop) + float(cfg.min_tip_clear_m)
        z_release = max(z_from_block, z_from_gripper)
        if not math.isfinite(z_release) or z_release <= float(table_z_m):
            last_reason = "release_height_invalid"
            continue

        center_offset_base = R @ center_tcp
        xy_tcp = np.array([
            float(rim_est.center_xy_m[0]) - float(center_offset_base[0]),
            float(rim_est.center_xy_m[1]) - float(center_offset_base[1]),
        ], dtype=np.float64)
        p_release = np.array([xy_tcp[0], xy_tcp[1], z_release], dtype=np.float64)
        p_hover = np.array([xy_tcp[0], xy_tcp[1], z_release + float(cfg.hover_above_rim_m)], dtype=np.float64)
        p_exit = np.array([xy_tcp[0], xy_tcp[1], z_release + float(cfg.exit_clear_m)], dtype=np.float64)
        T_release = _mat4(R, p_release)
        T_hover = _mat4(R, p_hover)
        T_exit = _mat4(R, p_exit)

        q_hover = q_release = q_exit = None
        if ik_check is not None:
            try:
                q_hover = _call_ik_check(ik_check, T_hover, seed)
                if q_hover is None:
                    last_reason = "ik_hover_unreachable"
                    continue
                q_release = _call_ik_check(ik_check, T_release, q_hover)
                if q_release is None:
                    last_reason = "ik_release_unreachable"
                    continue
                q_exit = _call_ik_check(ik_check, T_exit, q_release)
                if q_exit is None:
                    last_reason = "ik_exit_unreachable"
                    continue
            except Exception:
                last_reason = "ik_check_error"
                continue

        return ContainerDropPlan(
            ok=True,
            reason="ok",
            T_hover=T_hover,
            T_release=T_release,
            T_exit=T_exit,
            tilt_deg=float(target_tilt_deg),
            tip_floor_drop_m=float(tip_drop),
            palm_floor_drop_m=float(palm_drop),
            block_drop_below_tcp_m=float(block_drop),
            z_tcp_release_m=float(z_release),
            q_hover=q_hover,
            q_release=q_release,
            q_exit=q_exit,
        )
    return _drop_failure(last_reason, float(target_tilt_deg))
