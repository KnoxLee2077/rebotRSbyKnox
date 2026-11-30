"""L3 Pick-and-Place geometry, drop-zone routing, slot layout, exclusion & tray parsing.

Task book 20261127-05 T1 & T3 (strictly L3 — imports only stdlib/numpy/cv2 and
L0/L1/L3 primitives; never imports L2/L4).
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Optional, Sequence

import cv2
import numpy as np
import scipy.ndimage as ndi

try:
    from .common_utils import detection_count
    from .ordinary_grasp import _detection_meta
    from .base_frame_grasp import (
        _points_m,
        _tcp_rotation_top_down,
        _tilted_rotation,
        fingertip_floor_drop_m,
        flying_pixels,
        j1_needed_rad,
        j1_reach_margin_rad,
        palm_housing_floor_drop_m,
        PALM_HOUSING_BACK_X_M,
        PALM_HOUSING_HALF_Y_M,
        PALM_HOUSING_HALF_Z_M,
        predict_pixel,
    )
    from .transforms import pose6d_to_mat4
    from .ik_geometry import FingerGeom
    from . import global_cam_bridge as gcb
except ImportError:  # scripts run with PROJECT_ROOT on sys.path
    from utils.common_utils import detection_count
    from utils.ordinary_grasp import _detection_meta
    from utils.base_frame_grasp import (
        _points_m,
        _tcp_rotation_top_down,
        _tilted_rotation,
        fingertip_floor_drop_m,
        flying_pixels,
        j1_needed_rad,
        j1_reach_margin_rad,
        palm_housing_floor_drop_m,
        PALM_HOUSING_BACK_X_M,
        PALM_HOUSING_HALF_Y_M,
        PALM_HOUSING_HALF_Z_M,
        predict_pixel,
    )
    from utils.transforms import pose6d_to_mat4
    from utils.ik_geometry import FingerGeom
    from utils import global_cam_bridge as gcb


DEFAULT_TRAY_CLASSES: tuple[str, ...] = (
    "tray",
    "plastic tray",
    "box",
    "blue tray",
    "gray tray",
)


@dataclass
class DropZone:
    name: str
    xy_base_m: tuple[float, float]
    tray_wall_m: float = 0.035
    tray_bottom_m: float = 0.005
    exclude_radius_m: float = 0.13
    exclude_half_xy_m: Optional[tuple[float, float]] = None
    grid_shape: tuple[int, int] = (2, 2)
    slot_spacing_m: float = 0.055
    yaw_rad: float = 0.0
    match_keywords: tuple[str, ...] = ()
    source: str = "static"
    surface_z_m: Optional[float] = None


@dataclass
class PlacePosePlan:
    zone: DropZone
    slot_index: int
    slot_xy_m: tuple[float, float]
    T_pre_place: np.ndarray
    T_place: np.ndarray
    T_exit: np.ndarray
    tilt_deg: float
    z_floor_guard_m: float
    q_pre_seed: Optional[np.ndarray]
    q_place: Optional[np.ndarray]
    q_exit: Optional[np.ndarray]
    ok: bool
    reason: str = ""
    T_retract: Optional[np.ndarray] = None
    q_retract: Optional[np.ndarray] = None
    surface_z_m: Optional[float] = None
    z_rel_m: Optional[float] = None
    yaw_rad: float = 0.0
    aligned_primary: bool = True
    referee_score: float = 0.0
    referee_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class DynamicVisionConfig:
    tray_classes: tuple[str, ...] = DEFAULT_TRAY_CLASSES
    tray_routing: dict[str, str] = field(default_factory=dict)
    min_area_px: float = 12000.0
    max_reach_m: float = 0.55
    min_reach_m: float = 0.20
    refresh_each_cycle: bool = True
    fallback_static: bool = True


@dataclass
class AutoClearConfig:
    max_cycles: int = 12
    max_consecutive_failures: int = 2
    inter_cycle_settle_s: float = 0.25


@dataclass
class PlaceClosedLoopConfig:
    """Wrist-RGBD closed-loop placement geometry and motion gates.

    These values are inert unless pick-and-place is explicitly enabled.  The
    defaults encode the 2026-11-27 anti-creep and no-blind-drop constraints.
    """
    enabled: bool = True
    rust_backend: bool = False
    roi_radius_m: float = 0.11
    grid_resolution_m: float = 0.005
    cloud_stride_px: int = 2
    min_depth_m: float = 0.22
    max_depth_m: float = 0.65
    self_occlusion_depth_m: float = 0.32
    self_occlusion_center_px_720: tuple[float, float] = (687.0, 532.0)
    self_occlusion_half_xy_px_720: tuple[float, float] = (115.0, 90.0)
    observe_target_v_range_px_720: tuple[float, float] = (300.0, 400.0)
    min_center_held_v_sep_px: float = 150.0
    observe_distance_range_m: tuple[float, float] = (0.38, 0.45)
    observe_backoff_range_m: tuple[float, float] = (0.14, 0.18)
    observe_z_range_m: tuple[float, float] = (0.20, 0.26)
    observe_tilt_backtrack_deg: float = 8.0
    place_tilt_backtrack_deg: float = 10.0
    surface_percentile: float = 0.20
    min_coverage: float = 0.35
    surface_hint_max_dev_m: float = 0.025
    taught_surface_hint_max_dev_m: float = 0.015
    obstacle_height_m: float = 0.010
    flatness_max_range_m: float = 0.012
    cell_height_quantile: float = 0.75
    fit_local_plane: bool = True
    max_plane_tilt_deg: float = 12.0
    primary_yaw_offsets_deg: tuple[float, ...] = (0.0, 90.0)
    extra_yaw_offsets_deg: tuple[float, ...] = (30.0, 60.0, 120.0, 150.0)
    referee_min_margin_deg: float = 8.0
    referee_min_sv: float = 0.03
    referee_min_table_clear_m: float = 0.003
    w_visual: float = 1.0
    w_align: float = 0.15
    w_twist: float = 0.60
    w_margin: float = 0.40
    w_sing: float = 0.30
    w_path: float = 0.35
    object_margin_m: float = 0.008
    open_side_clearance_m: float = 0.012
    retreat_clearance_m: float = 0.018
    default_object_length_m: float = 0.040
    default_jaw_width_m: float = 0.030
    release_extra_clearance_m: float = 0.0035
    z_rel_min_m: float = 0.012
    z_rel_max_m: float = 0.060
    wallfree_pre_clear_m: float = 0.060
    descend_max_line_dev_m: float = 0.012
    transfer_lin_vel_m_s: float = 0.12
    transfer_min_duration_s: float = 0.50
    cartesian_min_lin_vel_m_s: float = 0.10
    retract_min_tilt_deg: float = 40.0
    retract_distance_m: float = 0.030


@dataclass
class PlaceGraspContext:
    final_grasp6d: Optional[tuple[float, ...]] = None
    grasp_tilt_deg: Optional[float] = None
    grasp_z_m: Optional[float] = None
    live_table_z_m: Optional[float] = None
    jaw_width_m: Optional[float] = None
    object_length_m: Optional[float] = None
    q_grasp: Optional[tuple[float, ...]] = None


@dataclass
class PlaceObservationCandidate:
    T_tcp: np.ndarray
    tilt_deg: float
    backoff_m: float
    tcp_z_m: float
    center_px: tuple[float, float]
    center_distance_m: float
    roi_visible_frac: float
    score: float
    q_ik: Optional[np.ndarray] = None


@dataclass
class PlaceSurfaceCandidate:
    xy_m: tuple[float, float]
    score: float
    flatness_range_m: float
    yaw_rad: float = 0.0
    aligned_primary: bool = True
    visual_score: float = 0.0
    z_surface_local_m: Optional[float] = None


@dataclass
class PlaceSurfaceDecision:
    ok: bool
    reason: str
    z_surface_m: Optional[float] = None
    candidates: list[PlaceSurfaceCandidate] = field(default_factory=list)
    coverage: float = 0.0
    occupied_frac: float = 0.0
    roi_points: int = 0
    plane_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    plane_d: float = 0.0
    plane_tilt_deg: float = 0.0

    def plane_z_at(self, x: float, y: float) -> Optional[float]:
        nz = float(self.plane_normal[2])
        if abs(nz) > 1e-6 and (
            abs(float(self.plane_normal[0])) > 1e-9
            or abs(float(self.plane_normal[1])) > 1e-9
            or abs(float(self.plane_d)) > 1e-12
        ):
            return float(
                -(
                    float(self.plane_normal[0]) * float(x)
                    + float(self.plane_normal[1]) * float(y)
                    + float(self.plane_d)
                ) / nz
            )
        return self.z_surface_m


@dataclass
class PlaceConfig:
    enabled: bool = False
    mode: str = "static"
    zones_file: str = "config/place_zones.json"
    default_zone: str = "right_tray"
    zones: dict[str, DropZone] = field(default_factory=dict)
    direct_carry_from_grasp: bool = True
    place_tilt_sweep_deg: tuple[float, ...] = (0.0, 15.0, 25.0)
    object_height_m: float = 0.035
    release_height_m: float = 0.022
    pre_clear_m: float = 0.090
    exit_clear_m: float = 0.060
    place_descend_lin_vel_m_s: float = 0.12
    place_descend_min_duration_s: float = 0.50
    pre_place_settle_s: float = 0.08
    place_settle_s: float = 0.08
    release_settle_s: float = 0.12
    carry_vel_scale: float = 1.35
    exit_vel_scale: float = 1.50
    slot_overflow_policy: str = "wrap"
    dynamic_vision: DynamicVisionConfig = field(default_factory=DynamicVisionConfig)
    auto_clear: AutoClearConfig = field(default_factory=AutoClearConfig)
    closed_loop: PlaceClosedLoopConfig = field(default_factory=PlaceClosedLoopConfig)


TRISTATE_UNKNOWN_UNSEEN = 0
TRISTATE_FREE = 1
TRISTATE_OCC = 2
TRISTATE_UNKNOWN_SHADOW = 3
UNKNOWN_UNSEEN = TRISTATE_UNKNOWN_UNSEEN
FREE = TRISTATE_FREE
OCC = TRISTATE_OCC
UNKNOWN_SHADOW = TRISTATE_UNKNOWN_SHADOW


@dataclass
class PlanningTriStateGrid:
    """Single-view planning grid: free/occupied/shadow/unseen are distinct."""

    UNKNOWN_UNSEEN: ClassVar[int] = TRISTATE_UNKNOWN_UNSEEN
    FREE: ClassVar[int] = TRISTATE_FREE
    OCC: ClassVar[int] = TRISTATE_OCC
    UNKNOWN_SHADOW: ClassVar[int] = TRISTATE_UNKNOWN_SHADOW

    grid: np.ndarray
    occ_raw: np.ndarray
    origin_m: np.ndarray
    voxel_size_m: float
    bounds_m: np.ndarray
    K: np.ndarray
    T_cam2base_raw: np.ndarray
    min_depth_m: float
    max_depth_m: float
    inflation_m: float
    stats: dict[str, Any] = field(default_factory=dict)
    rust_backend: bool = False

    @property
    def states(self) -> np.ndarray:
        return self.grid

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.grid.shape)

    def voxel_center(self, idx: Sequence[int]) -> np.ndarray:
        ii = np.asarray(idx, dtype=np.int64)
        return self.origin_m + (ii.astype(np.float64) + 0.5) * self.voxel_size_m

    def as_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "origin_m": [float(v) for v in self.origin_m],
            "voxel_size_m": float(self.voxel_size_m),
            "inflation_m": float(self.inflation_m),
            "stats": dict(self.stats),
        }


def build_planning_tristate_grid(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base_raw: np.ndarray,
    *,
    workspace_x_m: tuple[float, float] = (0.10, 0.78),
    workspace_y_m: tuple[float, float] = (-0.50, 0.40),
    workspace_z_m: tuple[float, float] = (-0.02, 0.38),
    voxel_size_m: float = 0.008,
    inflation_m: float = 0.0,
    min_depth_m: float = 0.14,
    max_depth_m: float = 0.95,
    self_mask: Optional[np.ndarray] = None,
    rust_backend: bool = False,
) -> PlanningTriStateGrid:
    """Build a planning-only tri-state voxel grid from raw camera geometry.

    The transform is the unlevelled camera-to-base transform. Depth holes,
    out-of-frustum space and self-masked pixels remain UNKNOWN_UNSEEN; observed
    ray space before the first hit is FREE, space behind it is UNKNOWN_SHADOW,
    and measured/inflated surface voxels are OCC.

    ``rust_backend=True`` dispatches the identical computation to the L1 Rust
    kernel ``build_planning_tristate_grid_core`` (fail-closed via
    ``require_rust_core()``); the numpy path below stays the <1e-9 parity
    reference.
    """
    dm = np.asarray(depth_mm)
    if dm.ndim != 2 or dm.size == 0:
        raise ValueError("depth_mm must be a non-empty 2D array")
    dm = dm.astype(np.float64) * 0.001
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T_cam2base_raw, dtype=np.float64)
    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        raise ValueError("K must be a finite 3x3 matrix")
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("T_cam2base_raw must be a finite 4x4 matrix")
    if float(K[0, 0]) <= 0.0 or float(K[1, 1]) <= 0.0:
        raise ValueError("K focal lengths must be positive")
    vs = float(voxel_size_m)
    if not math.isfinite(vs) or vs <= 0.0:
        raise ValueError("voxel_size_m must be positive")
    inflation = float(inflation_m)
    if not math.isfinite(inflation) or inflation < 0.0:
        raise ValueError("inflation_m must be finite and >= 0")
    lo_d, hi_d = float(min_depth_m), float(max_depth_m)
    if not (math.isfinite(lo_d) and math.isfinite(hi_d) and 0.0 < lo_d < hi_d):
        raise ValueError("min_depth_m/max_depth_m must satisfy 0 < min < max")
    bounds = np.asarray([workspace_x_m, workspace_y_m, workspace_z_m], dtype=np.float64)
    if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("workspace bounds must be finite (lo, hi) pairs")
    if self_mask is not None:
        sm = np.asarray(self_mask, dtype=bool)
        if sm.shape != dm.shape:
            raise ValueError(f"self_mask shape {sm.shape} != depth shape {dm.shape}")
    else:
        sm = np.zeros(dm.shape, dtype=bool)

    if rust_backend:
        from rust_core import require_rust_core  # noqa: PLC0415

        out = require_rust_core().build_planning_tristate_grid_core(
            np.ascontiguousarray(depth_mm, dtype=np.float64),
            np.ascontiguousarray(K, dtype=np.float64),
            np.ascontiguousarray(T, dtype=np.float64),
            (float(bounds[0, 0]), float(bounds[0, 1])),
            (float(bounds[1, 0]), float(bounds[1, 1])),
            (float(bounds[2, 0]), float(bounds[2, 1])),
            vs, inflation, lo_d, hi_d,
            None if self_mask is None else np.ascontiguousarray(sm),
        )
        shape = tuple(int(v) for v in out["shape"])
        stats = {
            k: (bool(v) if k == "depth_all_zero" else int(v))
            for k, v in dict(out["stats"]).items()
        }
        return PlanningTriStateGrid(
            grid=np.asarray(out["grid"], dtype=np.uint8).reshape(shape),
            occ_raw=np.asarray(out["occ_raw"], dtype=bool).reshape(shape),
            origin_m=np.asarray(out["origin_m"], dtype=np.float64),
            voxel_size_m=vs,
            bounds_m=bounds,
            K=K,
            T_cam2base_raw=T,
            min_depth_m=lo_d,
            max_depth_m=hi_d,
            inflation_m=inflation,
            stats=stats,
            rust_backend=True,
        )

    nxyz = np.maximum(1, np.ceil((bounds[:, 1] - bounds[:, 0]) / vs).astype(np.int64))
    origin = bounds[:, 0].copy()
    axes = [origin[d] + (np.arange(int(nxyz[d]), dtype=np.float64) + 0.5) * vs for d in range(3)]
    xx, yy, zz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    centers = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)
    R, t = T[:3, :3], T[:3, 3]
    pc = (centers - t[None, :]) @ R
    zc = pc[:, 2]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    h, w = dm.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        uf = fx * pc[:, 0] / zc + cx
        vf = fy * pc[:, 1] / zc + cy
    finite_proj = np.isfinite(uf) & np.isfinite(vf) & (zc > 1e-9)
    ui = np.zeros(len(centers), dtype=np.int64)
    vi = np.zeros(len(centers), dtype=np.int64)
    ui[finite_proj] = np.floor(uf[finite_proj] + 0.5).astype(np.int64)
    vi[finite_proj] = np.floor(vf[finite_proj] + 0.5).astype(np.int64)
    in_img = finite_proj & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)

    valid_depth_img = np.isfinite(dm) & (dm >= lo_d) & (dm <= hi_d) & (~sm)
    flat_valid = valid_depth_img.reshape(-1)
    flat_depth = dm.reshape(-1)
    pix = vi * w + ui
    valid_at_pix = np.zeros(len(centers), dtype=bool)
    depth_at = np.zeros(len(centers), dtype=np.float64)
    valid_at_pix[in_img] = flat_valid[pix[in_img]]
    depth_at[in_img] = flat_depth[pix[in_img]]
    observed = in_img & valid_at_pix

    tau = 0.5 * vs
    dz = zc - depth_at
    surface = observed & (np.abs(dz) <= tau)
    free = observed & (dz < -tau)
    shadow = observed & (dz > tau)
    state = np.zeros(len(centers), dtype=np.uint8)
    state[free] = TRISTATE_FREE
    state[shadow] = TRISTATE_UNKNOWN_SHADOW
    state[surface] = TRISTATE_OCC
    occ_raw = surface.reshape(tuple(int(v) for v in nxyz))
    hit_v, hit_u = np.nonzero(valid_depth_img)
    if len(hit_v):
        zhit = dm[hit_v, hit_u]
        pts_cam = np.stack((
            (hit_u.astype(np.float64) - cx) * zhit / fx,
            (hit_v.astype(np.float64) - cy) * zhit / fy,
            zhit,
        ), axis=1)
        pts_base = pts_cam @ R.T + t[None, :]
        hit_idx = np.floor((pts_base - origin[None, :]) / vs).astype(np.int64)
        in_grid_hit = np.all((hit_idx >= 0) & (hit_idx < nxyz[None, :]), axis=1)
        if np.any(in_grid_hit):
            occ_raw[tuple(hit_idx[in_grid_hit, d] for d in range(3))] = True
    if inflation > 0.0 and np.any(occ_raw):
        dist = ndi.distance_transform_edt(~occ_raw, sampling=vs)
        occ = dist <= inflation + 1e-12
    else:
        occ = occ_raw
    state3 = state.reshape(tuple(int(v) for v in nxyz))
    state3[occ] = TRISTATE_OCC

    stats = {
        "voxels": int(state3.size),
        "unknown_unseen": int(np.count_nonzero(state3 == TRISTATE_UNKNOWN_UNSEEN)),
        "free": int(np.count_nonzero(state3 == TRISTATE_FREE)),
        "occ": int(np.count_nonzero(state3 == TRISTATE_OCC)),
        "occ_raw": int(np.count_nonzero(occ_raw)),
        "unknown_shadow": int(np.count_nonzero(state3 == TRISTATE_UNKNOWN_SHADOW)),
        "valid_depth_px": int(np.count_nonzero(valid_depth_img)),
        "self_mask_px": int(np.count_nonzero(sm)),
        "depth_all_zero": bool(not np.any(valid_depth_img)),
    }
    return PlanningTriStateGrid(
        grid=state3,
        occ_raw=occ_raw,
        origin_m=origin,
        voxel_size_m=vs,
        bounds_m=bounds,
        K=K,
        T_cam2base_raw=T,
        min_depth_m=lo_d,
        max_depth_m=hi_d,
        inflation_m=inflation,
        stats=stats,
    )


@dataclass
class CorridorAuditReport:
    rigid_verdict: str
    corridor_verdict: str
    overall_verdict: str
    occ_hits: int = 0
    unk_shadow_hits: int = 0
    unk_unseen_hits: int = 0
    out_of_bounds_hits: int = 0
    free_hits: int = 0
    origin_blind_hits: int = 0
    per_part_stats: dict[str, Any] = field(default_factory=dict)
    rigid_hits: list[str] = field(default_factory=list)
    checked_samples: int = 0
    densified_samples: int = 0
    step_deg: float = 2.0
    max_swept_disp_m: float = 0.0
    max_vertex_step_m: float = 0.0
    refine_iterations: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        return self.overall_verdict

    def as_dict(self) -> dict[str, Any]:
        return {
            "rigid_verdict": self.rigid_verdict,
            "corridor_verdict": self.corridor_verdict,
            "overall_verdict": self.overall_verdict,
            "occ_hits": int(self.occ_hits),
            "unk_shadow_hits": int(self.unk_shadow_hits),
            "unk_unseen_hits": int(self.unk_unseen_hits),
            "out_of_bounds_hits": int(self.out_of_bounds_hits),
            "free_hits": int(self.free_hits),
            "origin_blind_hits": int(self.origin_blind_hits),
            "per_part_stats": dict(self.per_part_stats),
            "rigid_hits": list(self.rigid_hits),
            "checked_samples": int(self.checked_samples),
            "densified_samples": int(self.densified_samples),
            "step_deg": float(self.step_deg),
            "max_swept_disp_m": float(self.max_swept_disp_m),
            "max_vertex_step_m": float(self.max_vertex_step_m),
            "diagnostics": dict(self.diagnostics),
        }


def _overall_audit_verdict(rigid: str, corridor: str) -> str:
    if rigid == "BLOCKED" or corridor == "BLOCKED":
        return "BLOCKED"
    if rigid != "PASS" or corridor != "PASS":
        return "UNKNOWN"
    return "PASS"


def _geometry_box_local(geometry: Any) -> Optional[tuple[np.ndarray, np.ndarray]]:
    half = getattr(geometry, "halfSide", None)
    if half is not None:
        half_arr = np.asarray(half, dtype=np.float64).reshape(3)
        return np.zeros(3, dtype=np.float64), 2.0 * half_arr
    try:
        verts = np.asarray(geometry.vertices(), dtype=np.float64)
    except Exception:
        return None
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0 or not np.all(np.isfinite(verts)):
        return None
    lo = np.min(verts, axis=0)
    hi = np.max(verts, axis=0)
    size = np.maximum(hi - lo, 1e-4)
    return 0.5 * (lo + hi), size


_AUDIT_BASE_COLLISION_CACHE: dict[str, Any] = {}


def _base_audit_collision_model() -> tuple[Any, Any, Optional[str]]:
    if "robot" in _AUDIT_BASE_COLLISION_CACHE:
        return (_AUDIT_BASE_COLLISION_CACHE["cm"], _AUDIT_BASE_COLLISION_CACHE["robot"],
                _AUDIT_BASE_COLLISION_CACHE["error"])
    try:
        try:
            from .rs_kinematics import CollisionModel, RobotModel
        except ImportError:  # pragma: no cover - flat import inside scripts
            from rs_kinematics import CollisionModel, RobotModel
        robot = RobotModel(gripper_q=(0.04, 0.04))
        cm = CollisionModel(robot, missing_geometry=())
        err = None if cm.geom is not None else f"collision geom load failed: {getattr(cm, 'load_error', '?')}"
    except Exception as exc:
        robot, cm, err = None, None, str(exc)
    _AUDIT_BASE_COLLISION_CACHE.update({"robot": robot, "cm": cm, "error": err})
    return cm, robot, err


def _clone_base_collision_model(base_cm: Any, robot: Any) -> Any:
    pin = robot.pin
    try:
        from .rs_kinematics import CollisionModel
    except ImportError:  # pragma: no cover
        from rs_kinematics import CollisionModel
    clone = object.__new__(CollisionModel)
    clone.robot = robot
    clone.missing_geometry = ()
    clone.disabled_pairs = tuple(base_cm.disabled_pairs)
    clone.geom = pin.GeometryModel(base_cm.geom)
    clone.gdata = pin.GeometryData(clone.geom)
    clone.active = np.asarray(base_cm.active, dtype=np.int64).copy()
    return clone


def _build_audit_collision_model(planner: Any, bracket_cfg: Optional[dict[str, Any]],
                                 held_box_m: Optional[Sequence[float]],
                                 T_obj_in_gripper: Optional[np.ndarray]) -> tuple[Any, Any, Optional[str]]:
    try:
        try:
            from .arm_planner import PROVISIONAL_CAM_BRACKET_BOX_LINK6
        except ImportError:  # pragma: no cover - flat import inside scripts
            from arm_planner import PROVISIONAL_CAM_BRACKET_BOX_LINK6
        base_cm, robot, err = _base_audit_collision_model()
        if base_cm is None:
            return None, robot, err or "collision model unavailable"
        cm = _clone_base_collision_model(base_cm, robot)
        old_cm, old_robot = getattr(planner, "_cm", None), getattr(planner, "_col_robot", None)
        planner._cm = cm
        planner._col_robot = robot
        try:
            planner._attach_bracket(dict(bracket_cfg or PROVISIONAL_CAM_BRACKET_BOX_LINK6))
            if held_box_m is not None:
                planner.attach_held_object_box(cm, robot, held_box_m, T_obj_in_gripper)
        finally:
            planner._cm = old_cm
            planner._col_robot = old_robot
        return cm, robot, None
    except Exception as exc:
        return None, None, str(exc)


def _collision_hits_with_cm(planner: Any, cm: Any, q: np.ndarray, scene: Any) -> list[str]:
    old_cm = getattr(planner, "_cm", None)
    planner._cm = cm
    try:
        return list(planner._collision_check_q(q, scene, "none"))
    finally:
        planner._cm = old_cm


def _swept_part_templates(cm: Any, include_held: bool) -> list[dict[str, Any]]:
    by_name = {go.name: (i, go) for i, go in enumerate(cm.geom.geometryObjects)}
    wanted = [("gripper_end", "gripper_end_0"), ("camera_bracket", "camera_bracket"), ("link5", "link5_0")]
    if include_held:
        held_names = sorted(n for n in by_name if n == "held_object" or n.startswith("held_object_"))
        if held_names:
            wanted.insert(0, ("held_object", held_names[0]))
    out = []
    signs = (np.indices((2, 2, 2)).reshape(3, 8).T * 2 - 1).astype(np.float64)
    for label, geom_name in wanted:
        got = by_name.get(geom_name)
        if got is None:
            continue
        gid, go = got
        local = _geometry_box_local(go.geometry)
        if local is None:
            continue
        center, size = local
        corners_local = center[None, :] + signs * (np.asarray(size, dtype=np.float64)[None, :] * 0.5)
        out.append({
            "label": label,
            "geom_name": geom_name,
            "gid": int(gid),
            "center_local": np.asarray(center, dtype=np.float64),
            "size_m": np.asarray(size, dtype=np.float64),
            "corners_local": corners_local,
        })
    return out


def _world_part_boxes(cm: Any, parts: Sequence[dict[str, Any]], q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    cm._update(np.asarray(q, dtype=np.float64))
    out = {}
    for part in parts:
        T = np.asarray(cm.gdata.oMg[int(part["gid"])].homogeneous, dtype=np.float64)
        R = T[:3, :3]
        center = R @ part["center_local"] + T[:3, 3]
        corners = part["corners_local"] @ R.T + T[:3, 3]
        out[str(part["label"])] = (R, center, part["size_m"], corners)
    return out


def _interval_vertex_steps(cm: Any, parts: Sequence[dict[str, Any]], qs: np.ndarray) -> np.ndarray:
    if len(qs) < 2:
        return np.zeros(0, dtype=np.float64)
    steps = np.zeros(len(qs) - 1, dtype=np.float64)
    prev: dict[str, np.ndarray] = {}
    for i, q in enumerate(qs):
        boxes = _world_part_boxes(cm, parts, q)
        cur = {name: val[3] for name, val in boxes.items()}
        if i:
            for name, corners in cur.items():
                if name in prev:
                    steps[i - 1] = max(steps[i - 1], float(np.max(np.linalg.norm(corners - prev[name], axis=1))))
        prev = cur
    return steps


def _densify_for_swept_boxes(cm: Any, parts: Sequence[dict[str, Any]], q_traj: np.ndarray,
                             *, step_deg: float, max_swept_disp_m: float) -> tuple[np.ndarray, float, int]:
    try:
        from .arm_planner import densify_joint_traj
    except ImportError:  # pragma: no cover
        from arm_planner import densify_joint_traj
    seq = densify_joint_traj(q_traj, step_deg=step_deg, max_subdiv=4096)
    iterations = 0
    steps = _interval_vertex_steps(cm, parts, seq)
    while len(steps) and float(np.max(steps)) > max_swept_disp_m and iterations < 10 and len(seq) < 20000:
        out = [seq[0]]
        for i in range(len(seq) - 1):
            ratio = float(steps[i]) / max(max_swept_disp_m, 1e-12)
            n = min(8, max(1, int(math.ceil(ratio))))
            for k in range(1, n + 1):
                out.append(seq[i] + (seq[i + 1] - seq[i]) * (float(k) / float(n)))
        seq = np.asarray(out, dtype=np.float64)
        iterations += 1
        steps = _interval_vertex_steps(cm, parts, seq)
    return seq, (float(np.max(steps)) if len(steps) else 0.0), iterations


def _obb_grid_counts(grid: PlanningTriStateGrid, R: np.ndarray, center: np.ndarray,
                     size_m: np.ndarray) -> dict[str, int]:
    vs = float(grid.voxel_size_m)
    half = np.asarray(size_m, dtype=np.float64) * 0.5
    tol = half + 0.5 * vs
    world_half = np.abs(np.asarray(R, dtype=np.float64)) @ tol
    lo_f = (center - world_half - grid.origin_m) / vs - 0.5
    hi_f = (center + world_half - grid.origin_m) / vs - 0.5
    lo = np.ceil(lo_f - 1e-9).astype(np.int64)
    hi = np.floor(hi_f + 1e-9).astype(np.int64)
    counts = {"free": 0, "occ": 0, "shadow": 0, "unseen": 0, "out": 0, "intersecting": 0}
    if np.any(hi < lo):
        counts["out"] = 1
        return counts
    ranges = [np.arange(int(lo[d]), int(hi[d]) + 1, dtype=np.int64) for d in range(3)]
    ii, jj, kk = np.meshgrid(ranges[0], ranges[1], ranges[2], indexing="ij")
    centers = np.stack((
        grid.origin_m[0] + (ii.astype(np.float64) + 0.5) * vs,
        grid.origin_m[1] + (jj.astype(np.float64) + 0.5) * vs,
        grid.origin_m[2] + (kk.astype(np.float64) + 0.5) * vs,
    ), axis=-1).reshape(-1, 3)
    local = (centers - center[None, :]) @ R
    inside = np.all(np.abs(local) <= tol[None, :] + 1e-12, axis=1)
    if not np.any(inside):
        counts["out"] = 1
        return counts
    ii_f = ii.reshape(-1)[inside]
    jj_f = jj.reshape(-1)[inside]
    kk_f = kk.reshape(-1)[inside]
    counts["intersecting"] = int(len(ii_f))
    sx, sy, sz = (int(v) for v in grid.grid.shape)
    in_grid = (ii_f >= 0) & (ii_f < sx) & (jj_f >= 0) & (jj_f < sy) & (kk_f >= 0) & (kk_f < sz)
    counts["out"] = int(np.count_nonzero(~in_grid))
    if np.any(in_grid):
        vals = grid.grid[ii_f[in_grid], jj_f[in_grid], kk_f[in_grid]]
        counts["free"] = int(np.count_nonzero(vals == TRISTATE_FREE))
        counts["occ"] = int(np.count_nonzero(vals == TRISTATE_OCC))
        counts["shadow"] = int(np.count_nonzero(vals == TRISTATE_UNKNOWN_SHADOW))
        counts["unseen"] = int(np.count_nonzero(vals == TRISTATE_UNKNOWN_UNSEEN))
    return counts


def audit_trajectory_corridor(
    q_traj: np.ndarray,
    planner: Any,
    grid: PlanningTriStateGrid,
    *,
    held_box_m: Optional[Sequence[float]] = None,
    T_obj_in_gripper: Optional[np.ndarray] = None,
    bracket_cfg: Optional[dict[str, Any]] = None,
    step_deg: float = 2.0,
    max_swept_disp_m: Optional[float] = None,
    table_z_m: float = 0.0,
    rust_backend: Optional[bool] = None,
) -> CorridorAuditReport:
    """Audit a joint path through independent rigid-collision and voxel-corridor channels."""
    pts = np.asarray(q_traj, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 6 or not np.all(np.isfinite(pts)):
        raise ValueError("q_traj must be a finite (N, 6) array")
    if not isinstance(grid, PlanningTriStateGrid):
        raise TypeError("grid must be a PlanningTriStateGrid")
    step = float(step_deg)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step_deg must be positive")
    sweep = float(max_swept_disp_m) if max_swept_disp_m is not None else 0.5 * float(grid.voxel_size_m)
    if not math.isfinite(sweep) or sweep <= 0.0:
        raise ValueError("max_swept_disp_m must be positive")

    cm, _robot, err = _build_audit_collision_model(planner, bracket_cfg, held_box_m, T_obj_in_gripper)
    if cm is None:
        rep = CorridorAuditReport(
            rigid_verdict="UNCHECKED",
            corridor_verdict="UNKNOWN",
            overall_verdict="UNKNOWN",
            step_deg=step,
            max_swept_disp_m=sweep,
            diagnostics={"collision_model_error": err or "unknown"},
        )
        return rep

    parts = _swept_part_templates(cm, held_box_m is not None)
    dense, max_vertex_step, refine_iterations = _densify_for_swept_boxes(
        cm, parts, pts, step_deg=step, max_swept_disp_m=sweep,
    )

    try:
        from .rs_kinematics import Scene
    except ImportError:  # pragma: no cover
        from rs_kinematics import Scene
    scene = Scene.tabletop(float(table_z_m), thickness=1.0)
    rigid_hits: list[str] = []
    first_rigid_sample: Optional[int] = None
    for si, q in enumerate(dense):
        hits = _collision_hits_with_cm(planner, cm, q, scene)
        if hits:
            first_rigid_sample = si
            rigid_hits = [f"{h} @sample{si}" for h in hits[:8]]
            break
    rigid_verdict = "BLOCKED" if rigid_hits else "PASS"

    per_part: dict[str, dict[str, int]] = {
        str(p["label"]): {
            "occ_hits": 0, "unk_shadow_hits": 0, "unk_unseen_hits": 0,
            "out_of_bounds_hits": 0, "free_hits": 0, "occ_samples": 0,
            "unknown_samples": 0,
        }
        for p in parts
    }
    totals = {"occ": 0, "shadow": 0, "unseen": 0, "out": 0, "free": 0, "origin_blind": 0}
    first_unknown_sample: Optional[int] = None
    first_occ_sample: Optional[int] = None

    # T4: when the grid was built by the Rust backend (or the caller forces it),
    # all swept-part OBBs are evaluated in a single obb_grid_counts_batch call;
    # the sequential accumulation below is replayed verbatim so first_*_sample
    # tracking stays bit-identical to the _obb_grid_counts reference path.
    use_rust_obb = bool(getattr(grid, "rust_backend", False)) if rust_backend is None else bool(rust_backend)
    all_boxes: Optional[list[dict[str, Any]]] = None
    obb_lookup: dict[tuple[int, str], dict[str, int]] = {}
    if use_rust_obb:
        from rust_core import require_rust_core  # noqa: PLC0415

        r_mats: list[np.ndarray] = []
        centers_l: list[np.ndarray] = []
        sizes_l: list[np.ndarray] = []
        order: list[tuple[int, str]] = []
        all_boxes = []
        for si, q in enumerate(dense):
            boxes = _world_part_boxes(cm, parts, q)
            all_boxes.append(boxes)
            for part in parts:
                label = str(part["label"])
                if label not in boxes:
                    continue
                R, center, size, _corners = boxes[label]
                order.append((si, label))
                r_mats.append(np.asarray(R, dtype=np.float64))
                centers_l.append(np.asarray(center, dtype=np.float64))
                sizes_l.append(np.asarray(size, dtype=np.float64))
        if order:
            arr = np.asarray(require_rust_core().obb_grid_counts_batch(
                np.ascontiguousarray(grid.grid, dtype=np.uint8),
                (float(grid.origin_m[0]), float(grid.origin_m[1]), float(grid.origin_m[2])),
                float(grid.voxel_size_m),
                np.ascontiguousarray(np.stack(r_mats)),
                np.ascontiguousarray(np.stack(centers_l)),
                np.ascontiguousarray(np.stack(sizes_l)),
            ), dtype=np.int64)
            for (si_o, label_o), row in zip(order, arr):
                obb_lookup[(si_o, label_o)] = {
                    "free": int(row[0]), "occ": int(row[1]), "shadow": int(row[2]),
                    "unseen": int(row[3]), "out": int(row[4]), "intersecting": int(row[5]),
                }

    for si, q in enumerate(dense):
        boxes = all_boxes[si] if all_boxes is not None else _world_part_boxes(cm, parts, q)
        for part in parts:
            label = str(part["label"])
            if label not in boxes:
                continue
            c = obb_lookup.get((si, label))
            if c is None:
                R, center, size, _corners = boxes[label]
                c = _obb_grid_counts(grid, R, center, size)
            st = per_part[label]
            st["occ_hits"] += c["occ"]
            st["unk_shadow_hits"] += c["shadow"]
            st["unk_unseen_hits"] += c["unseen"] + c["out"]
            st["out_of_bounds_hits"] += c["out"]
            st["free_hits"] += c["free"]
            if c["occ"]:
                st["occ_samples"] += 1
                if first_occ_sample is None:
                    first_occ_sample = si
            if c["shadow"] or c["unseen"] or c["out"]:
                st["unknown_samples"] += 1
                if first_unknown_sample is None:
                    first_unknown_sample = si
            totals["occ"] += c["occ"]
            totals["shadow"] += c["shadow"]
            totals["unseen"] += c["unseen"] + c["out"]
            totals["out"] += c["out"]
            totals["free"] += c["free"]
            if si == 0:
                totals["origin_blind"] += c["unseen"] + c["out"]

    if totals["occ"] > 0:
        corridor_verdict = "BLOCKED"
    elif totals["shadow"] + totals["unseen"] + totals["out"] > 0 or totals["free"] == 0:
        corridor_verdict = "UNKNOWN"
    else:
        corridor_verdict = "PASS"
    overall = _overall_audit_verdict(rigid_verdict, corridor_verdict)
    diagnostics = {
        "first_rigid_sample": first_rigid_sample,
        "first_occ_sample": first_occ_sample,
        "first_unknown_sample": first_unknown_sample,
        "swept_parts": [str(p["label"]) for p in parts],
        "refine_iterations": int(refine_iterations),
        "held_box_m": None if held_box_m is None else [float(v) for v in held_box_m],
        "bracket_cfg": dict(bracket_cfg) if bracket_cfg is not None else "PROVISIONAL_CAM_BRACKET_BOX_LINK6",
    }
    return CorridorAuditReport(
        rigid_verdict=rigid_verdict,
        corridor_verdict=corridor_verdict,
        overall_verdict=overall,
        occ_hits=int(totals["occ"]),
        unk_shadow_hits=int(totals["shadow"]),
        unk_unseen_hits=int(totals["unseen"]),
        out_of_bounds_hits=int(totals["out"]),
        free_hits=int(totals["free"]),
        origin_blind_hits=int(totals["origin_blind"]),
        per_part_stats=per_part,
        rigid_hits=rigid_hits,
        checked_samples=int(len(dense)),
        densified_samples=int(len(dense)),
        step_deg=step,
        max_swept_disp_m=sweep,
        max_vertex_step_m=max_vertex_step,
        refine_iterations=int(refine_iterations),
        diagnostics=diagnostics,
    )


def _num(val: Any, name: str, *, min_val: Optional[float] = None, max_val: Optional[float] = None,
         strict_pos: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)) or val is None:
        raise ValueError(f"pick_and_place.{name} must be a finite number, got {val!r}")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"pick_and_place.{name} must be numeric, got {val!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"pick_and_place.{name} must be finite, got {val!r}")
    if strict_pos and f <= 0.0:
        raise ValueError(f"pick_and_place.{name} must be > 0, got {f}")
    if min_val is not None and f < min_val:
        raise ValueError(f"pick_and_place.{name} must be >= {min_val}, got {f}")
    if max_val is not None and f > max_val:
        raise ValueError(f"pick_and_place.{name} must be <= {max_val}, got {f}")
    return f


def _default_zones() -> dict[str, DropZone]:
    return {
        "left_tray": DropZone(
            name="left_tray",
            xy_base_m=(0.30, 0.22),
            tray_wall_m=0.035,
            tray_bottom_m=0.005,
            exclude_radius_m=0.13,
            grid_shape=(2, 2),
            slot_spacing_m=0.055,
            yaw_rad=0.0,
            match_keywords=("red", "orange"),
            source="static",
        ),
        "right_tray": DropZone(
            name="right_tray",
            xy_base_m=(0.30, -0.22),
            tray_wall_m=0.035,
            tray_bottom_m=0.005,
            exclude_radius_m=0.13,
            grid_shape=(2, 2),
            slot_spacing_m=0.055,
            yaw_rad=0.0,
            match_keywords=(),
            source="static",
        ),
    }


def _parse_zone(name: str, raw: dict[str, Any], *, source: str = "static") -> DropZone:
    if not isinstance(raw, dict):
        raise ValueError(f"pick_and_place.zones[{name!r}] must be a mapping")
    xy = raw.get("xy_base_m")
    if not isinstance(xy, (list, tuple)) or len(xy) != 2:
        raise ValueError(f"pick_and_place.zones[{name!r}].xy_base_m must be [x, y]")
    zx = _num(xy[0], f"zones.{name}.xy_base_m[0]")
    zy = _num(xy[1], f"zones.{name}.xy_base_m[1]")
    grid = raw.get("grid_shape", [2, 2])
    if not isinstance(grid, (list, tuple)) or len(grid) != 2:
        raise ValueError(f"pick_and_place.zones[{name!r}].grid_shape must be [rows, cols]")
    if any(isinstance(v, (bool, np.bool_)) for v in grid):
        raise ValueError(f"pick_and_place.zones[{name!r}].grid_shape must be integers")
    rows, cols = int(grid[0]), int(grid[1])
    if rows < 1 or cols < 1:
        raise ValueError(f"pick_and_place.zones[{name!r}].grid_shape must be >= 1")
    half_xy = raw.get("exclude_half_xy_m")
    parsed_half: Optional[tuple[float, float]] = None
    if half_xy is not None:
        if not isinstance(half_xy, (list, tuple)) or len(half_xy) != 2:
            raise ValueError(f"pick_and_place.zones[{name!r}].exclude_half_xy_m must be [hx, hy]")
        parsed_half = (
            _num(half_xy[0], f"zones.{name}.exclude_half_xy_m[0]", strict_pos=True),
            _num(half_xy[1], f"zones.{name}.exclude_half_xy_m[1]", strict_pos=True),
        )
    kws = tuple(str(k).strip() for k in (raw.get("match_keywords") or ()) if str(k).strip())
    surface_z_raw = raw.get("surface_z_m")
    surface_z = (
        None if surface_z_raw is None
        else _num(surface_z_raw, f"zones.{name}.surface_z_m", min_val=-0.20, max_val=0.50)
    )
    return DropZone(
        name=str(name),
        xy_base_m=(zx, zy),
        tray_wall_m=_num(raw.get("tray_wall_m", 0.035), f"zones.{name}.tray_wall_m", min_val=0.0),
        tray_bottom_m=_num(raw.get("tray_bottom_m", 0.005), f"zones.{name}.tray_bottom_m", min_val=0.0),
        exclude_radius_m=_num(raw.get("exclude_radius_m", 0.13), f"zones.{name}.exclude_radius_m", strict_pos=True),
        exclude_half_xy_m=parsed_half,
        grid_shape=(rows, cols),
        slot_spacing_m=_num(raw.get("slot_spacing_m", 0.055), f"zones.{name}.slot_spacing_m", min_val=0.0),
        yaw_rad=_num(raw.get("yaw_rad", 0.0), f"zones.{name}.yaw_rad"),
        match_keywords=kws,
        source=str(raw.get("source", source)),
        surface_z_m=surface_z,
    )


def resolve_zones_path(zones_file: str, project_root: Optional[Path] = None) -> Path:
    p = Path(str(zones_file)).expanduser()
    if p.is_absolute() or project_root is None:
        return p
    return Path(project_root) / p


def load_taught_zones(path: Path) -> dict[str, DropZone]:
    p = Path(path)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    raw_zones = data.get("zones") if isinstance(data, dict) else None
    if not isinstance(raw_zones, dict):
        return {}
    out: dict[str, DropZone] = {}
    for name, raw in raw_zones.items():
        if isinstance(raw, dict):
            out[str(name)] = _parse_zone(str(name), raw, source="taught")
    return out


def save_taught_zone(path: Path, zone: DropZone) -> Path:
    """Atomically persist a taught DropZone into ``place_zones.json``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("zones"), dict):
                existing = dict(loaded["zones"])
        except Exception:
            existing = {}

    existing[zone.name] = {
        "xy_base_m": [float(zone.xy_base_m[0]), float(zone.xy_base_m[1])],
        "tray_wall_m": float(zone.tray_wall_m),
        "tray_bottom_m": float(zone.tray_bottom_m),
        "exclude_radius_m": float(zone.exclude_radius_m),
        "exclude_half_xy_m": (
            None if zone.exclude_half_xy_m is None
            else [float(zone.exclude_half_xy_m[0]), float(zone.exclude_half_xy_m[1])]
        ),
        "grid_shape": [int(zone.grid_shape[0]), int(zone.grid_shape[1])],
        "slot_spacing_m": float(zone.slot_spacing_m),
        "yaw_rad": float(zone.yaw_rad),
        "match_keywords": list(zone.match_keywords),
        "source": "taught",
        "surface_z_m": None if zone.surface_z_m is None else float(zone.surface_z_m),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    payload = {
        "schema": "rebotrs-place-zones-1",
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "zones": existing,
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)
    return p


def _tuple2_num(raw: Any, name: str, default: tuple[float, float], *, min_val: Optional[float] = None,
                max_val: Optional[float] = None, strict_pos: bool = False) -> tuple[float, float]:
    vals = default if raw is None else raw
    if not isinstance(vals, (list, tuple)) or len(vals) != 2:
        raise ValueError(f"pick_and_place.{name} must be [a, b]")
    return (
        _num(vals[0], f"{name}[0]", min_val=min_val, max_val=max_val, strict_pos=strict_pos),
        _num(vals[1], f"{name}[1]", min_val=min_val, max_val=max_val, strict_pos=strict_pos),
    )


def _tuple_deg_list(raw: Any, name: str, default: tuple[float, ...], *, allow_empty: bool = False) -> tuple[float, ...]:
    vals = default if raw is None else raw
    if not isinstance(vals, (list, tuple)):
        raise ValueError(f"pick_and_place.{name} must be a list of angles (deg)")
    if len(vals) == 0 and not allow_empty:
        raise ValueError(f"pick_and_place.{name} must be non-empty")
    return tuple(_num(v, f"{name}[{i}]", min_val=-180.0, max_val=180.0) for i, v in enumerate(vals))


def _parse_closed_loop_config(raw: Any) -> PlaceClosedLoopConfig:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("pick_and_place.closed_loop must be a mapping")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("pick_and_place.closed_loop.enabled must be bool")
    rust_backend = raw.get("rust_backend", False)
    if not isinstance(rust_backend, bool):
        raise ValueError("pick_and_place.closed_loop.rust_backend must be bool")
    fit_local_plane = raw.get("fit_local_plane", True)
    if not isinstance(fit_local_plane, bool):
        raise ValueError("pick_and_place.closed_loop.fit_local_plane must be bool")
    backoff = _tuple2_num(
        raw.get("observe_backoff_range_m"), "closed_loop.observe_backoff_range_m",
        (0.14, 0.18), strict_pos=True,
    )
    zrange = _tuple2_num(
        raw.get("observe_z_range_m"), "closed_loop.observe_z_range_m",
        (0.20, 0.26), strict_pos=True,
    )
    distrange = _tuple2_num(
        raw.get("observe_distance_range_m"), "closed_loop.observe_distance_range_m",
        (0.38, 0.45), strict_pos=True,
    )
    vrange = _tuple2_num(
        raw.get("observe_target_v_range_px_720"), "closed_loop.observe_target_v_range_px_720",
        (300.0, 400.0), min_val=0.0,
    )
    if backoff[1] < backoff[0] or zrange[1] < zrange[0] or distrange[1] < distrange[0] or vrange[1] < vrange[0]:
        raise ValueError("pick_and_place.closed_loop ranges must be ordered [min, max]")
    stride = raw.get("cloud_stride_px", 2)
    if isinstance(stride, bool) or int(stride) < 1 or int(stride) > 8:
        raise ValueError(f"pick_and_place.closed_loop.cloud_stride_px must be 1..8, got {stride!r}")
    return PlaceClosedLoopConfig(
        enabled=enabled,
        rust_backend=rust_backend,
        roi_radius_m=_num(raw.get("roi_radius_m", 0.11), "closed_loop.roi_radius_m", min_val=0.06, max_val=0.16),
        grid_resolution_m=_num(raw.get("grid_resolution_m", 0.005), "closed_loop.grid_resolution_m", min_val=0.003, max_val=0.012),
        cloud_stride_px=int(stride),
        min_depth_m=_num(raw.get("min_depth_m", 0.22), "closed_loop.min_depth_m", min_val=0.12, max_val=0.45),
        max_depth_m=_num(raw.get("max_depth_m", 0.65), "closed_loop.max_depth_m", strict_pos=True),
        self_occlusion_depth_m=_num(raw.get("self_occlusion_depth_m", 0.32), "closed_loop.self_occlusion_depth_m", strict_pos=True),
        self_occlusion_center_px_720=_tuple2_num(
            raw.get("self_occlusion_center_px_720"), "closed_loop.self_occlusion_center_px_720", (687.0, 532.0),
        ),
        self_occlusion_half_xy_px_720=_tuple2_num(
            raw.get("self_occlusion_half_xy_px_720"), "closed_loop.self_occlusion_half_xy_px_720", (115.0, 90.0), strict_pos=True,
        ),
        observe_target_v_range_px_720=vrange,
        min_center_held_v_sep_px=_num(raw.get("min_center_held_v_sep_px", 150.0), "closed_loop.min_center_held_v_sep_px", min_val=0.0),
        observe_distance_range_m=distrange,
        observe_backoff_range_m=backoff,
        observe_z_range_m=zrange,
        observe_tilt_backtrack_deg=_num(raw.get("observe_tilt_backtrack_deg", 8.0), "closed_loop.observe_tilt_backtrack_deg", min_val=0.0, max_val=30.0),
        place_tilt_backtrack_deg=_num(raw.get("place_tilt_backtrack_deg", 10.0), "closed_loop.place_tilt_backtrack_deg", min_val=0.0, max_val=30.0),
        surface_percentile=_num(raw.get("surface_percentile", 0.20), "closed_loop.surface_percentile", min_val=0.05, max_val=0.45),
        min_coverage=_num(raw.get("min_coverage", 0.35), "closed_loop.min_coverage", min_val=0.05, max_val=0.95),
        surface_hint_max_dev_m=_num(raw.get("surface_hint_max_dev_m", 0.025), "closed_loop.surface_hint_max_dev_m", strict_pos=True),
        taught_surface_hint_max_dev_m=_num(raw.get("taught_surface_hint_max_dev_m", 0.015), "closed_loop.taught_surface_hint_max_dev_m", strict_pos=True),
        obstacle_height_m=_num(raw.get("obstacle_height_m", 0.010), "closed_loop.obstacle_height_m", min_val=0.004, max_val=0.030),
        flatness_max_range_m=_num(raw.get("flatness_max_range_m", 0.012), "closed_loop.flatness_max_range_m", min_val=0.002, max_val=0.030),
        cell_height_quantile=_num(raw.get("cell_height_quantile", 0.75), "closed_loop.cell_height_quantile", min_val=0.20, max_val=0.95),
        fit_local_plane=fit_local_plane,
        max_plane_tilt_deg=_num(raw.get("max_plane_tilt_deg", 12.0), "closed_loop.max_plane_tilt_deg", min_val=0.0, max_val=25.0),
        primary_yaw_offsets_deg=_tuple_deg_list(raw.get("primary_yaw_offsets_deg"), "closed_loop.primary_yaw_offsets_deg", (0.0, 90.0)),
        extra_yaw_offsets_deg=_tuple_deg_list(raw.get("extra_yaw_offsets_deg"), "closed_loop.extra_yaw_offsets_deg", (30.0, 60.0, 120.0, 150.0), allow_empty=True),
        referee_min_margin_deg=_num(raw.get("referee_min_margin_deg", 8.0), "closed_loop.referee_min_margin_deg", min_val=0.0, max_val=45.0),
        referee_min_sv=_num(raw.get("referee_min_sv", 0.03), "closed_loop.referee_min_sv", min_val=0.0, max_val=0.50),
        referee_min_table_clear_m=_num(raw.get("referee_min_table_clear_m", 0.003), "closed_loop.referee_min_table_clear_m", min_val=-0.010, max_val=0.050),
        w_visual=_num(raw.get("w_visual", 1.0), "closed_loop.w_visual", min_val=0.0),
        w_align=_num(raw.get("w_align", 0.15), "closed_loop.w_align", min_val=0.0),
        w_twist=_num(raw.get("w_twist", 0.60), "closed_loop.w_twist", min_val=0.0),
        w_margin=_num(raw.get("w_margin", 0.40), "closed_loop.w_margin", min_val=0.0),
        w_sing=_num(raw.get("w_sing", 0.30), "closed_loop.w_sing", min_val=0.0),
        w_path=_num(raw.get("w_path", 0.35), "closed_loop.w_path", min_val=0.0),
        object_margin_m=_num(raw.get("object_margin_m", 0.008), "closed_loop.object_margin_m", min_val=0.0, max_val=0.030),
        open_side_clearance_m=_num(raw.get("open_side_clearance_m", 0.012), "closed_loop.open_side_clearance_m", min_val=0.0, max_val=0.040),
        retreat_clearance_m=_num(raw.get("retreat_clearance_m", 0.018), "closed_loop.retreat_clearance_m", min_val=0.0, max_val=0.050),
        default_object_length_m=_num(raw.get("default_object_length_m", 0.040), "closed_loop.default_object_length_m", strict_pos=True),
        default_jaw_width_m=_num(raw.get("default_jaw_width_m", 0.030), "closed_loop.default_jaw_width_m", strict_pos=True),
        release_extra_clearance_m=_num(raw.get("release_extra_clearance_m", 0.0035), "closed_loop.release_extra_clearance_m", min_val=0.0, max_val=0.015),
        z_rel_min_m=_num(raw.get("z_rel_min_m", 0.012), "closed_loop.z_rel_min_m", min_val=0.0),
        z_rel_max_m=_num(raw.get("z_rel_max_m", 0.060), "closed_loop.z_rel_max_m", strict_pos=True),
        wallfree_pre_clear_m=_num(raw.get("wallfree_pre_clear_m", 0.060), "closed_loop.wallfree_pre_clear_m", min_val=0.035, max_val=0.100),
        descend_max_line_dev_m=_num(raw.get("descend_max_line_dev_m", 0.012), "closed_loop.descend_max_line_dev_m", min_val=0.010, max_val=0.012),
        transfer_lin_vel_m_s=_num(raw.get("transfer_lin_vel_m_s", 0.12), "closed_loop.transfer_lin_vel_m_s", min_val=0.10, max_val=0.20),
        transfer_min_duration_s=_num(raw.get("transfer_min_duration_s", 0.50), "closed_loop.transfer_min_duration_s", min_val=0.25, max_val=1.20),
        cartesian_min_lin_vel_m_s=_num(raw.get("cartesian_min_lin_vel_m_s", 0.10), "closed_loop.cartesian_min_lin_vel_m_s", min_val=0.10, max_val=0.20),
        retract_min_tilt_deg=_num(raw.get("retract_min_tilt_deg", 40.0), "closed_loop.retract_min_tilt_deg", min_val=0.0, max_val=80.0),
        retract_distance_m=_num(raw.get("retract_distance_m", 0.030), "closed_loop.retract_distance_m", min_val=0.010, max_val=0.080),
    )


def parse_place_config(
    cfg: dict[str, Any],
    *,
    project_root: Optional[Path] = None,
) -> PlaceConfig:
    """Parse and validate ``pick_and_place`` config with safe defaults when omitted."""
    raw = (cfg or {}).get("pick_and_place")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("pick_and_place must be a mapping")

    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"pick_and_place.enabled must be bool, got {enabled!r}")
    mode = str(raw.get("mode", "static")).strip().lower()
    if mode not in ("static", "dynamic"):
        raise ValueError(f"pick_and_place.mode must be 'static' or 'dynamic', got {mode!r}")

    overflow = str(raw.get("slot_overflow_policy", "wrap")).strip().lower()
    if overflow not in ("wrap", "stop"):
        raise ValueError(f"pick_and_place.slot_overflow_policy must be 'wrap' or 'stop', got {overflow!r}")

    raw_tilts = raw.get("place_tilt_sweep_deg", [0.0, 15.0, 25.0])
    if not isinstance(raw_tilts, (list, tuple)) or len(raw_tilts) == 0:
        raise ValueError("pick_and_place.place_tilt_sweep_deg must be a non-empty list")
    tilts = tuple(
        _num(t, f"place_tilt_sweep_deg[{i}]", min_val=0.0, max_val=35.0)
        for i, t in enumerate(raw_tilts)
    )

    if "zones" in raw:
        raw_zones = raw.get("zones")
        if not isinstance(raw_zones, dict) or len(raw_zones) == 0:
            raise ValueError("pick_and_place.zones must be a non-empty mapping")
        zones = {str(k): _parse_zone(str(k), v) for k, v in raw_zones.items()}
    else:
        zones = _default_zones()

    zones_file = str(raw.get("zones_file", "config/place_zones.json"))
    taught = load_taught_zones(resolve_zones_path(zones_file, project_root))
    for zname, tz in taught.items():
        if zname in zones and not tz.match_keywords and zones[zname].match_keywords:
            tz.match_keywords = zones[zname].match_keywords
        zones[zname] = tz

    default_zone = str(raw.get("default_zone", "right_tray" if "right_tray" in zones else next(iter(zones))))
    if default_zone not in zones:
        raise ValueError(f"pick_and_place.default_zone {default_zone!r} not in zones {list(zones)}")

    direct_carry = raw.get("direct_carry_from_grasp", True)
    if not isinstance(direct_carry, bool):
        raise ValueError("pick_and_place.direct_carry_from_grasp must be bool")

    dv_raw = raw.get("dynamic_vision") or {}
    if not isinstance(dv_raw, dict):
        raise ValueError("pick_and_place.dynamic_vision must be a mapping")
    dv_classes = tuple(
        str(c).strip() for c in (dv_raw.get("tray_classes") or DEFAULT_TRAY_CLASSES) if str(c).strip()
    )
    dv_routing = {str(k): str(v) for k, v in (dv_raw.get("tray_routing") or {}).items()}
    dv_min_r = _num(dv_raw.get("min_reach_m", 0.20), "dynamic_vision.min_reach_m", min_val=0.0)
    dv_max_r = _num(dv_raw.get("max_reach_m", 0.55), "dynamic_vision.max_reach_m", strict_pos=True)
    if dv_max_r <= dv_min_r:
        raise ValueError("pick_and_place.dynamic_vision.max_reach_m must exceed min_reach_m")
    dv = DynamicVisionConfig(
        tray_classes=dv_classes,
        tray_routing=dv_routing,
        min_area_px=_num(dv_raw.get("min_area_px", 12000.0), "dynamic_vision.min_area_px", min_val=0.0),
        max_reach_m=dv_max_r,
        min_reach_m=dv_min_r,
        refresh_each_cycle=bool(dv_raw.get("refresh_each_cycle", True)),
        fallback_static=bool(dv_raw.get("fallback_static", True)),
    )

    ac_raw = raw.get("auto_clear") or {}
    if not isinstance(ac_raw, dict):
        raise ValueError("pick_and_place.auto_clear must be a mapping")
    mc = ac_raw.get("max_cycles", 12)
    mcf = ac_raw.get("max_consecutive_failures", 2)
    if isinstance(mc, bool) or int(mc) < 1:
        raise ValueError(f"pick_and_place.auto_clear.max_cycles must be >= 1, got {mc!r}")
    if isinstance(mcf, bool) or int(mcf) < 1:
        raise ValueError(f"pick_and_place.auto_clear.max_consecutive_failures must be >= 1, got {mcf!r}")
    ac = AutoClearConfig(
        max_cycles=int(mc),
        max_consecutive_failures=int(mcf),
        inter_cycle_settle_s=_num(
            ac_raw.get("inter_cycle_settle_s", 0.25),
            "auto_clear.inter_cycle_settle_s",
            min_val=0.0,
        ),
    )
    cl = _parse_closed_loop_config(raw.get("closed_loop"))
    if cl.z_rel_max_m <= cl.z_rel_min_m:
        raise ValueError("pick_and_place.closed_loop.z_rel_max_m must exceed z_rel_min_m")
    if cl.max_depth_m <= cl.min_depth_m:
        raise ValueError("pick_and_place.closed_loop.max_depth_m must exceed min_depth_m")

    return PlaceConfig(
        enabled=enabled,
        mode=mode,
        zones_file=zones_file,
        default_zone=default_zone,
        zones=zones,
        direct_carry_from_grasp=direct_carry,
        place_tilt_sweep_deg=tilts,
        object_height_m=_num(raw.get("object_height_m", 0.035), "object_height_m", min_val=0.0),
        release_height_m=_num(raw.get("release_height_m", 0.022), "release_height_m", min_val=0.0),
        pre_clear_m=_num(raw.get("pre_clear_m", 0.090), "pre_clear_m", min_val=0.0),
        exit_clear_m=_num(raw.get("exit_clear_m", 0.060), "exit_clear_m", min_val=0.0),
        place_descend_lin_vel_m_s=_num(
            raw.get("place_descend_lin_vel_m_s", 0.12), "place_descend_lin_vel_m_s", strict_pos=True,
        ),
        place_descend_min_duration_s=_num(
            raw.get("place_descend_min_duration_s", 0.50), "place_descend_min_duration_s", strict_pos=True,
        ),
        pre_place_settle_s=_num(raw.get("pre_place_settle_s", 0.08), "pre_place_settle_s", min_val=0.0),
        place_settle_s=_num(raw.get("place_settle_s", 0.08), "place_settle_s", min_val=0.0),
        release_settle_s=_num(raw.get("release_settle_s", 0.12), "release_settle_s", min_val=0.0),
        carry_vel_scale=_num(raw.get("carry_vel_scale", 1.35), "carry_vel_scale", strict_pos=True),
        exit_vel_scale=_num(raw.get("exit_vel_scale", 1.50), "exit_vel_scale", strict_pos=True),
        slot_overflow_policy=overflow,
        dynamic_vision=dv,
        auto_clear=ac,
        closed_loop=cl,
    )


def route_drop_zone(
    class_name: str,
    zones: dict[str, DropZone],
    default_zone: str,
    *,
    forced_zone: Optional[str] = None,
) -> DropZone:
    """Route detected object class to a target DropZone via keywords or forced_zone."""
    if not zones:
        raise ValueError("No drop zones configured")
    if forced_zone is not None:
        if forced_zone not in zones:
            raise ValueError(f"Unknown forced drop zone {forced_zone!r}")
        return zones[forced_zone]
    cls_l = " ".join(str(class_name or "").strip().lower().split())
    best_zone: Optional[DropZone] = None
    best_len = -1
    for z in zones.values():
        for kw in z.match_keywords:
            kw_l = kw.strip().lower()
            if kw_l and kw_l in cls_l and len(kw_l) > best_len:
                best_len = len(kw_l)
                best_zone = z
    if best_zone is not None:
        return best_zone
    if default_zone in zones:
        return zones[default_zone]
    return next(iter(zones.values()))


def compute_slot_xy(zone: DropZone, slot_index: int) -> tuple[float, float]:
    """Compute staggered grid drop coordinates (base x, y) inside ``zone``."""
    rows = max(1, int(zone.grid_shape[0]))
    cols = max(1, int(zone.grid_shape[1]))
    cap = rows * cols
    idx = int(slot_index) % cap
    r = idx // cols
    c = idx % cols
    lx = (float(r) - 0.5 * float(rows - 1)) * float(zone.slot_spacing_m)
    ly = (float(c) - 0.5 * float(cols - 1)) * float(zone.slot_spacing_m)
    cy = math.cos(float(zone.yaw_rad))
    sy = math.sin(float(zone.yaw_rad))
    return (
        float(zone.xy_base_m[0]) + cy * lx - sy * ly,
        float(zone.xy_base_m[1]) + sy * lx + cy * ly,
    )


def grasp_tilt_from_pose6d(pose6d: Optional[Sequence[float]]) -> Optional[float]:
    """Extract tool-X deviation from straight-down (deg) from a final grasp pose."""
    if pose6d is None or len(pose6d) < 6:
        return None
    try:
        T = pose6d_to_mat4(*[float(v) for v in pose6d[:6]])
        tool_x_z = float(T[:3, 0][2])
        return float(math.degrees(math.acos(max(-1.0, min(1.0, -tool_x_z)))))
    except Exception:
        return None


def gripper_open_xy_from_pose6d(pose6d: Optional[Sequence[float]]) -> Optional[tuple[float, float]]:
    if pose6d is None or len(pose6d) < 6:
        return None
    try:
        T = pose6d_to_mat4(*[float(v) for v in pose6d[:6]])
        xy = np.asarray(T[:2, 1], dtype=np.float64)
        n = float(np.linalg.norm(xy))
        if not math.isfinite(n) or n < 1e-6:
            return None
        xy /= n
        return (float(xy[0]), float(xy[1]))
    except Exception:
        return None


def retargeted_open_xy_from_pose6d(
    pose6d: Optional[Sequence[float]],
    target_xy_m: tuple[float, float],
    *,
    yaw_offset_rad: float = 0.0,
) -> Optional[tuple[float, float]]:
    open_xy = gripper_open_xy_from_pose6d(pose6d)
    if open_xy is None or pose6d is None or len(pose6d) < 2:
        return open_xy
    try:
        open_ang = math.atan2(float(open_xy[1]), float(open_xy[0]))
        gr = math.hypot(float(pose6d[0]), float(pose6d[1]))
        tgt = np.asarray(target_xy_m, dtype=np.float64).reshape(2)
        tr = float(np.linalg.norm(tgt))
        if gr < 1e-6 or tr < 1e-6:
            return open_xy
        grasp_az = math.atan2(float(pose6d[1]), float(pose6d[0]))
        target_az = math.atan2(float(tgt[1]), float(tgt[0]))
        delta = (open_ang - (grasp_az + math.pi / 2.0) + math.pi) % (2.0 * math.pi) - math.pi
        out_ang = target_az + math.pi / 2.0 + float(yaw_offset_rad) + delta
        return (float(math.cos(out_ang)), float(math.sin(out_ang)))
    except Exception:
        return open_xy


def _zone_contains_xy(zone: DropZone, xy: np.ndarray, *, margin_m: float = 0.0) -> bool:
    dx = float(xy[0]) - float(zone.xy_base_m[0])
    dy = float(xy[1]) - float(zone.xy_base_m[1])
    if zone.exclude_half_xy_m is not None:
        cy, sy = math.cos(float(zone.yaw_rad)), math.sin(float(zone.yaw_rad))
        lx = cy * dx + sy * dy
        ly = -sy * dx + cy * dy
        return (
            abs(lx) <= float(zone.exclude_half_xy_m[0]) + float(margin_m)
            and abs(ly) <= float(zone.exclude_half_xy_m[1]) + float(margin_m)
        )
    return math.hypot(dx, dy) <= float(zone.exclude_radius_m) + float(margin_m)


def solve_place_observe_candidates(
    zone: DropZone,
    *,
    surface_z_m: float,
    grasp_tilt_deg: Optional[float],
    T_hand_eye: np.ndarray,
    K: np.ndarray,
    image_shape: tuple[int, int],
    place_cfg: PlaceConfig,
    T_compensation: Optional[np.ndarray] = None,
    open_xy_m: Optional[tuple[float, float]] = None,
    q_grasp: Optional[Sequence[float]] = None,
    final_grasp6d: Optional[Sequence[float]] = None,
    ik_check: Optional[Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]]] = None,
    cpp_planner: Optional[Any] = None,
) -> list[PlaceObservationCandidate]:
    """Rank wrist-camera observation poses looking at the placement area.

    Moves TCP behind the target without colliding with it, preferring clear
    ROI visibility plus lower joint-space swing from ``q_grasp`` when given.
    """
    cl = place_cfg.closed_loop
    center = np.array([float(zone.xy_base_m[0]), float(zone.xy_base_m[1]), float(surface_z_m)], dtype=np.float64)
    radial_len = max(1e-9, math.hypot(center[0], center[1]))
    radial = np.array([center[0] / radial_len, center[1] / radial_len, 0.0], dtype=np.float64)
    j1_az = math.atan2(center[1], center[0])
    if open_xy_m is not None:
        open2 = np.asarray(open_xy_m, dtype=np.float64).reshape(2)
        n_open = float(np.linalg.norm(open2))
        open_xy = np.array([float(open2[0]) / max(n_open, 1e-9), float(open2[1]) / max(n_open, 1e-9), 0.0], dtype=np.float64)
    else:
        open_ang = j1_az + math.pi / 2.0 + float(zone.yaw_rad)
        open_xy = np.array([math.cos(open_ang), math.sin(open_ang), 0.0], dtype=np.float64)
    base_tilt = float(grasp_tilt_deg) if grasp_tilt_deg is not None and math.isfinite(float(grasp_tilt_deg)) else 55.0
    base_tilt = max(0.0, min(80.0, base_tilt))

    max_back = float(cl.observe_tilt_backtrack_deg)
    offsets = [0.0]
    step = 2.0
    while step <= max_back + 1e-9:
        offsets.extend((-step, step))
        step += 2.0
    tilts: list[float] = []
    for off in offsets:
        t = base_tilt + off
        if 0.0 <= t <= 80.0 and all(abs(t - old) > 1e-6 for old in tilts):
            tilts.append(t)

    h, w = int(image_shape[0]), int(image_shape[1])
    sx_scale = float(w) / 1280.0
    sy_scale = float(h) / 720.0
    held_u = float(cl.self_occlusion_center_px_720[0]) * sx_scale
    held_v = float(cl.self_occlusion_center_px_720[1]) * sy_scale
    held_hu = float(cl.self_occlusion_half_xy_px_720[0]) * sx_scale
    held_hv = float(cl.self_occlusion_half_xy_px_720[1]) * sy_scale
    target_mid_v = 0.5 * (float(cl.observe_target_v_range_px_720[0]) + float(cl.observe_target_v_range_px_720[1])) * sy_scale
    dist_mid = 0.5 * (float(cl.observe_distance_range_m[0]) + float(cl.observe_distance_range_m[1]))
    grasp_xyz = (
        np.array([float(final_grasp6d[0]), float(final_grasp6d[1]), float(final_grasp6d[2])], dtype=np.float64)
        if final_grasp6d is not None and len(final_grasp6d) >= 3
        else None
    )

    r_roi = min(float(zone.exclude_radius_m), float(cl.roi_radius_m))
    roi_offsets = [-r_roi, -0.5 * r_roi, 0.0, 0.5 * r_roi, r_roi]
    tangent = np.array([-radial[1], radial[0], 0.0], dtype=np.float64)

    def _collect(
        dr_vals: np.ndarray,
        z_vals: np.ndarray,
        *,
        dr_target: Optional[float],
    ) -> list[PlaceObservationCandidate]:
        cands: list[PlaceObservationCandidate] = []
        z_mid = 0.5 * (float(z_vals[0]) + float(z_vals[-1]))
        for tilt_deg in tilts:
            t_f = float(tilt_deg)
            R = (
                _tcp_rotation_top_down(open_xy)
                if abs(t_f) < 1e-6
                else _tilted_rotation(open_xy, math.radians(t_f), j1_az)
            )
            for dr in dr_vals:
                xy_tcp = center[:2] - radial[:2] * float(dr)
                for z_tcp in z_vals:
                    T_tcp = np.eye(4, dtype=np.float64)
                    T_tcp[:3, :3] = R
                    T_tcp[:3, 3] = [float(xy_tcp[0]), float(xy_tcp[1]), float(z_tcp)]
                    T_cam = T_tcp @ np.asarray(T_hand_eye, dtype=np.float64)
                    if T_compensation is not None:
                        T_cam = np.asarray(T_compensation, dtype=np.float64) @ T_cam
                    center_pix = predict_pixel(center, T_cam, K)
                    if center_pix is None:
                        continue
                    cu, cv = float(center_pix[0]), float(center_pix[1])
                    if not (0.0 <= cu < w and 0.0 <= cv < h):
                        continue
                    if abs(cv - held_v) < float(cl.min_center_held_v_sep_px) * sy_scale:
                        continue
                    cam_dist = float(np.linalg.norm(center - T_cam[:3, 3]))
                    if cam_dist < float(cl.observe_distance_range_m[0]) * 0.82 or cam_dist > float(cl.observe_distance_range_m[1]) * 1.18:
                        continue

                    visible = 0
                    total = 0
                    for rr in roi_offsets:
                        for tt in roi_offsets:
                            if math.hypot(rr, tt) > r_roi + 1e-9:
                                continue
                            total += 1
                            p = center + radial * float(rr) + tangent * float(tt)
                            pix = predict_pixel(p, T_cam, K)
                            if pix is not None and 0.0 <= pix[0] < w and 0.0 <= pix[1] < h:
                                outside_held = (
                                    abs(float(pix[0]) - held_u) > held_hu
                                    or abs(float(pix[1]) - held_v) > held_hv
                                )
                                if outside_held:
                                    visible += 1
                    if total == 0:
                        continue
                    vis_frac = float(visible) / float(total)
                    v_score = abs(cv - target_mid_v) / max(1.0, sy_scale)
                    dr_pen = 0.0 if dr_target is None else 25.0 * abs(float(dr) - float(dr_target))
                    reach_pen = 0.0
                    if grasp_xyz is not None:
                        # Slightly favour larger reach (smaller backoff) when closer to grasp reach
                        reach_pen = 18.0 * abs(math.hypot(float(xy_tcp[0]), float(xy_tcp[1])) - math.hypot(float(grasp_xyz[0]), float(grasp_xyz[1])))
                    score = (
                        100.0 * vis_frac
                        - 0.75 * v_score
                        - 180.0 * abs(cam_dist - dist_mid)
                        - dr_pen
                        - reach_pen
                        - 20.0 * abs(float(z_tcp) - z_mid)
                        - 4.0 * abs(t_f - base_tilt)
                    )
                    cands.append(PlaceObservationCandidate(
                        T_tcp=T_tcp,
                        tilt_deg=t_f,
                        backoff_m=float(dr),
                        tcp_z_m=float(z_tcp),
                        center_px=(cu, cv),
                        center_distance_m=cam_dist,
                        roi_visible_frac=vis_frac,
                        score=float(score),
                    ))
        cands.sort(key=lambda c: -c.score)
        return cands

    out: list[PlaceObservationCandidate] = []
    if base_tilt >= 40.0:
        dr_primary = np.linspace(float(cl.observe_backoff_range_m[0]), float(cl.observe_backoff_range_m[1]), 5)
        z_primary = np.linspace(float(cl.observe_z_range_m[0]), float(cl.observe_z_range_m[1]), 5)
        out = _collect(
            dr_primary,
            z_primary,
            dr_target=0.5 * (float(cl.observe_backoff_range_m[0]) + float(cl.observe_backoff_range_m[1])),
        )
    if not out:
        dr_expanded = np.linspace(-0.04, float(cl.observe_backoff_range_m[1]), 9)
        z_expanded = np.linspace(float(cl.observe_z_range_m[0]), max(float(cl.observe_z_range_m[1]), 0.30), 6)
        out = _collect(dr_expanded, z_expanded, dr_target=None)

    if out and q_grasp is not None and (cpp_planner is not None or ik_check is not None):
        qg = np.asarray(q_grasp, dtype=np.float64).reshape(-1)[:6]
        n_eval = min(len(out), 80)
        for cand in out[:n_eval]:
            q_sol: Optional[np.ndarray] = None
            if cpp_planner is not None:
                q_raw, _ = cpp_planner.solve_ik_checked(cand.T_tcp, qg, None)
                if q_raw is not None:
                    q_sol = np.asarray(cpp_planner.wrap_j6(np.asarray(q_raw, dtype=np.float64), qg), dtype=np.float64)
            elif ik_check is not None:
                q_raw = ik_check(cand.T_tcp, qg)
                if q_raw is not None:
                    q_sol = np.asarray(q_raw, dtype=np.float64).reshape(-1)[:6]
            if q_sol is None:
                cand.score -= 5000.0
                continue
            cand.q_ik = q_sol
            dq = q_sol[:6] - qg
            j23_swing = abs(float(dq[1])) + 0.8 * abs(float(dq[2])) if q_sol.size >= 3 and qg.size >= 3 else 0.0
            dq_norm = float(np.linalg.norm(dq))
            dq_inf = float(np.max(np.abs(dq))) if dq.size else 0.0
            cand.score -= 18.0 * j23_swing + 10.0 * dq_norm + 8.0 * dq_inf
        for cand in out[n_eval:]:
            cand.score -= 6000.0
        out.sort(key=lambda c: -c.score)
    return out


@dataclass
class _PreparedPlaceSurface:
    zone: DropZone
    center_xy: np.ndarray
    radial: np.ndarray
    j1_az: float
    len_0: np.ndarray
    open_0: np.ndarray
    uu: np.ndarray
    vv: np.ndarray
    XY: np.ndarray
    inside: np.ndarray
    known: np.ndarray
    obstacle: np.ndarray
    H_res_smooth: np.ndarray
    blocked_strict: np.ndarray
    obstacle_only: np.ndarray
    coverage: float
    occupied_frac: float
    roi_points: int
    z_surface_m: float
    plane_normal: tuple[float, float, float]
    plane_d: float
    plane_tilt_deg: float


def _plane_eval(n: np.ndarray, d: float, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return -(float(n[0]) * xs + float(n[1]) * ys + float(d)) / max(1e-9, float(n[2]))


def _fit_tilted_plane_from_cells(
    X: np.ndarray,
    Y: np.ndarray,
    H: np.ndarray,
    known_mask: np.ndarray,
    cl: PlaceClosedLoopConfig,
    zlo: float,
    z_flat: float,
) -> tuple[tuple[float, float, float], float, float]:
    if not cl.fit_local_plane:
        return (0.0, 0.0, 1.0), -float(z_flat), 0.0

    ys_all = Y[known_mask]
    xs_all = X[known_mask]
    zs_all = H[known_mask]
    if len(zs_all) < 12:
        return (0.0, 0.0, 1.0), -float(z_flat), 0.0

    # Pass 1: wide low band captures tilted empty tables cleanly while rejecting
    # tall placed objects; Pass 2 tightens residuals around that tilted plane.
    inliers = zs_all <= float(zlo) + 0.022
    if int(np.count_nonzero(inliers)) < 12:
        order = np.argsort(zs_all)
        inliers = np.zeros_like(zs_all, dtype=bool)
        inliers[order[:min(len(zs_all), max(12, len(zs_all) // 2))]] = True

    def _fit_ls(mask: np.ndarray) -> Optional[tuple[np.ndarray, float]]:
        if int(np.count_nonzero(mask)) < 12:
            return None
        px = xs_all[mask]
        py = ys_all[mask]
        pz = zs_all[mask]
        if float(np.ptp(px)) < 0.03 or float(np.ptp(py)) < 0.03:
            return None
        A = np.column_stack([px, py, np.ones_like(px)])
        try:
            coef, *_ = np.linalg.lstsq(A, pz, rcond=None)
        except Exception:
            return None
        n = np.array([-float(coef[0]), -float(coef[1]), 1.0], dtype=np.float64)
        n /= max(1e-9, float(np.linalg.norm(n)))
        if n[2] < 0.0:
            n = -n
        pts = np.column_stack([px, py, pz])
        d = -float(n @ np.mean(pts, axis=0))
        return n, d

    fit1 = _fit_ls(inliers)
    if fit1 is None:
        return (0.0, 0.0, 1.0), -float(z_flat), 0.0
    n1, d1 = fit1
    res1 = zs_all - _plane_eval(n1, d1, xs_all, ys_all)
    res_hi = min(0.014, float(cl.obstacle_height_m) + 0.002)
    inliers2 = (res1 >= -0.015) & (res1 <= res_hi)
    fit2 = _fit_ls(inliers2) or fit1
    n, d = fit2
    tilt_rad = math.acos(max(-1.0, min(1.0, float(n[2]))))
    tilt_deg = math.degrees(tilt_rad)
    if not math.isfinite(tilt_deg) or tilt_deg > float(cl.max_plane_tilt_deg):
        return (0.0, 0.0, 1.0), -float(z_flat), 0.0
    return (float(n[0]), float(n[1]), float(n[2])), float(d), float(tilt_deg)


def _median_known_3x3(H_res: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Suppress isolated 1-cell sensor noise for sub-obstacle roughness only."""
    nv, nu = H_res.shape
    src = np.where(known, H_res, np.nan).astype(np.float64)
    padded = np.pad(src, 1, mode="constant", constant_values=np.nan)
    stack = np.stack(
        [padded[dy:dy + nv, dx:dx + nu] for dy in range(3) for dx in range(3)],
        axis=0,
    )
    cnt = np.sum(np.isfinite(stack), axis=0)
    med = src.copy()
    valid = cnt >= 3
    if np.any(valid):
        med[valid] = np.nanmedian(stack[:, valid], axis=0)
    return np.where(known, np.where(np.isfinite(med), med, src), 0.0).astype(np.float32)


def _resolve_ref_axes(
    center_xy: np.ndarray,
    zone: DropZone,
    open_xy_m: Optional[tuple[float, float]],
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    c_len = max(1e-9, math.hypot(float(center_xy[0]), float(center_xy[1])))
    radial = np.array([float(center_xy[0]) / c_len, float(center_xy[1]) / c_len], dtype=np.float64)
    j1_az = math.atan2(float(center_xy[1]), float(center_xy[0]))
    if open_xy_m is not None:
        open_0 = np.asarray(open_xy_m, dtype=np.float64).reshape(2)
    else:
        open_ang = j1_az + math.pi / 2.0 + float(zone.yaw_rad)
        open_0 = np.array([math.cos(open_ang), math.sin(open_ang)], dtype=np.float64)
    n_open = float(np.linalg.norm(open_0))
    if n_open < 1e-9:
        open_0 = np.array([-radial[1], radial[0]], dtype=np.float64)
    else:
        open_0 = open_0 / n_open
    len_0 = np.array([-open_0[1], open_0[0]], dtype=np.float64)
    if float(np.dot(len_0, radial)) < 0.0:
        len_0 = -len_0
    return radial, j1_az, len_0, open_0


def _prepare_place_surface_cloud(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    zone: DropZone,
    *,
    place_cfg: PlaceConfig,
    surface_hint_z_m: Optional[float] = None,
    open_xy_m: Optional[tuple[float, float]] = None,
) -> tuple[Optional[_PreparedPlaceSurface], PlaceSurfaceDecision]:
    cl = place_cfg.closed_loop
    if depth_mm is None or K is None or T_cam2base is None:
        return None, PlaceSurfaceDecision(False, "observe_depth_invalid")
    mm = np.asarray(depth_mm, dtype=np.float32)
    if mm.ndim != 2 or mm.size == 0:
        return None, PlaceSurfaceDecision(False, "observe_depth_invalid")
    K_arr = np.asarray(K, dtype=np.float64)
    T_cb = np.asarray(T_cam2base, dtype=np.float64)
    if K_arr.shape != (3, 3) or T_cb.shape != (4, 4):
        return None, PlaceSurfaceDecision(False, "observe_depth_invalid")

    h, w = mm.shape
    valid = np.isfinite(mm) & (mm >= float(cl.min_depth_m) * 1000.0) & (mm <= float(cl.max_depth_m) * 1000.0)
    if int(np.count_nonzero(valid)) < 200:
        return None, PlaceSurfaceDecision(False, "observe_depth_invalid")
    fly = flying_pixels(mm, valid)
    if fly is None:
        fly = np.zeros_like(valid, dtype=bool)
    sel = valid & ~np.asarray(fly, dtype=bool)

    yy, xx = np.indices(mm.shape)
    sx_scale = float(w) / 1280.0
    sy_scale = float(h) / 720.0
    held_u = float(cl.self_occlusion_center_px_720[0]) * sx_scale
    held_v = float(cl.self_occlusion_center_px_720[1]) * sy_scale
    held_hu = float(cl.self_occlusion_half_xy_px_720[0]) * sx_scale
    held_hv = float(cl.self_occlusion_half_xy_px_720[1]) * sy_scale
    self_mask = (
        (mm < float(cl.self_occlusion_depth_m) * 1000.0)
        & (np.abs(xx - held_u) <= held_hu)
        & (np.abs(yy - held_v) <= held_hv)
    )
    sel &= ~self_mask
    stride = max(1, int(cl.cloud_stride_px))
    sub = np.zeros_like(sel)
    sub[::stride, ::stride] = sel[::stride, ::stride]
    vs, us = np.nonzero(sub)
    if len(us) < 100:
        return None, PlaceSurfaceDecision(False, "observe_depth_invalid")

    z_m = mm[vs, us].astype(np.float64) / 1000.0
    center_xy = np.asarray(zone.xy_base_m, dtype=np.float64)
    radial, j1_az, len_0, open_0 = _resolve_ref_axes(center_xy, zone, open_xy_m)
    if zone.exclude_half_xy_m is not None:
        rx = float(zone.exclude_half_xy_m[0])
        ry = float(zone.exclude_half_xy_m[1])
    else:
        rx = ry = min(float(zone.exclude_radius_m), float(cl.roi_radius_m))
    res = float(cl.grid_resolution_m)
    nu = max(5, int(math.floor((2.0 * rx) / res)) + 1)
    nv = max(5, int(math.floor((2.0 * ry) / res)) + 1)

    rust_mod = None
    if bool(getattr(cl, "rust_backend", False)):
        from rust_core import require_rust_core  # noqa: PLC0415

        rust_mod = require_rust_core()
        gb = rust_mod.place_grid_build(
            np.ascontiguousarray(us.astype(np.int64)),
            np.ascontiguousarray(vs.astype(np.int64)),
            np.ascontiguousarray(z_m, dtype=np.float64),
            np.ascontiguousarray(K_arr, dtype=np.float64),
            np.ascontiguousarray(T_cb, dtype=np.float64),
            (float(center_xy[0]), float(center_xy[1])),
            float(zone.yaw_rad),
            (
                (float(zone.exclude_half_xy_m[0]), float(zone.exclude_half_xy_m[1]))
                if zone.exclude_half_xy_m is not None
                else None
            ),
            float(zone.exclude_radius_m),
            float(cl.roi_radius_m),
            (float(len_0[0]), float(len_0[1])),
            (float(open_0[0]), float(open_0[1])),
            int(nu),
            int(nv),
            float(res),
            float(rx),
            float(ry),
            float(cl.cell_height_quantile),
            float(cl.surface_percentile),
            float(cl.self_occlusion_depth_m),
        )
        roi_count = int(gb["roi_count"])
        roi_pts_count = int(gb["pts_base_count"])
        inside_idx_count = int(gb["inside_idx_count"])
        denom = int(gb["denom"])
        coverage = float(gb["coverage"])
        if roi_count < 80:
            return None, PlaceSurfaceDecision(False, "observe_depth_invalid", roi_points=roi_count)
        if roi_pts_count < 80 or inside_idx_count < 80:
            return None, PlaceSurfaceDecision(False, "observe_depth_invalid", roi_points=roi_pts_count)
        if denom <= 0:
            return None, PlaceSurfaceDecision(False, "observe_depth_invalid")
        if coverage < float(cl.min_coverage):
            return None, PlaceSurfaceDecision(
                False, "observe_depth_invalid", coverage=coverage, roi_points=roi_pts_count
            )
        H = np.asarray(gb["H"], dtype=np.float64).reshape((nv, nu)).copy()
        counts = np.asarray(gb["counts"], dtype=np.int32).reshape((nv, nu)).copy()
        inside = np.asarray(gb["inside"], dtype=bool).reshape((nv, nu))
        known_raw = np.asarray(gb["known_raw"], dtype=bool).reshape((nv, nu))
        XY = np.asarray(gb["XY"], dtype=np.float64).reshape((nv, nu, 2))
        uu = np.asarray(gb["uu"], dtype=np.float64)
        vv = np.asarray(gb["vv"], dtype=np.float64)
    else:
        pts_cam = _points_m(us, vs, z_m, K_arr)
        pts_base = pts_cam @ T_cb[:3, :3].T + T_cb[:3, 3]
        dxy = pts_base[:, :2] - center_xy
        if zone.exclude_half_xy_m is not None:
            cy, sy = math.cos(float(zone.yaw_rad)), math.sin(float(zone.yaw_rad))
            lx = cy * dxy[:, 0] + sy * dxy[:, 1]
            ly = -sy * dxy[:, 0] + cy * dxy[:, 1]
            roi = (np.abs(lx) <= float(zone.exclude_half_xy_m[0])) & (np.abs(ly) <= float(zone.exclude_half_xy_m[1]))
        else:
            r_roi = min(float(zone.exclude_radius_m), float(cl.roi_radius_m))
            roi = np.hypot(dxy[:, 0], dxy[:, 1]) <= r_roi
        if int(np.count_nonzero(roi)) < 80:
            return None, PlaceSurfaceDecision(False, "observe_depth_invalid", roi_points=int(np.count_nonzero(roi)))

        pts_base = pts_base[roi]
        depth_roi = z_m[roi]
        z0 = float(np.percentile(pts_base[:, 2], float(cl.surface_percentile) * 100.0))
        near_high_self = (depth_roi < float(cl.self_occlusion_depth_m)) & (pts_base[:, 2] > z0 + 0.080)
        if np.any(near_high_self):
            pts_base = pts_base[~near_high_self]
        if len(pts_base) < 80:
            return None, PlaceSurfaceDecision(False, "observe_depth_invalid", roi_points=len(pts_base))

        rel = pts_base[:, :2] - center_xy
        pu = rel @ len_0
        pv = rel @ open_0
        iu = np.floor((pu + rx) / res).astype(int)
        iv = np.floor((pv + ry) / res).astype(int)
        inside_idx = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
        if int(np.count_nonzero(inside_idx)) < 80:
            return None, PlaceSurfaceDecision(False, "observe_depth_invalid", roi_points=len(pts_base))
        iu = iu[inside_idx]
        iv = iv[inside_idx]
        zvals = pts_base[inside_idx, 2]
        roi_pts_count = len(pts_base)

        H = np.full((nv, nu), -np.inf, dtype=np.float64)
        counts = np.zeros((nv, nu), dtype=np.int32)
        lin = (iv * nu + iu).astype(np.int64)
        order = np.lexsort((zvals, lin))
        lin_s = lin[order]
        z_s = zvals[order]
        uniq, start_idx, cell_counts = np.unique(lin_s, return_index=True, return_counts=True)
        ranks = np.clip(
            np.floor(float(cl.cell_height_quantile) * np.maximum(cell_counts - 1, 0)).astype(np.int64),
            0,
            np.maximum(cell_counts - 1, 0),
        )
        H.reshape(-1)[uniq] = z_s[start_idx + ranks]
        counts.reshape(-1)[uniq] = cell_counts.astype(np.int32)

        uu = (np.arange(nu, dtype=np.float64) + 0.5) * res - rx
        vv = (np.arange(nv, dtype=np.float64) + 0.5) * res - ry
        U, V = np.meshgrid(uu, vv)
        XY = center_xy + U[..., None] * len_0 + V[..., None] * open_0
        inside = np.array([_zone_contains_xy(zone, xy) for xy in XY.reshape(-1, 2)], dtype=bool).reshape(nv, nu)
        known_raw = np.isfinite(H) & (counts > 0)
        denom = int(np.count_nonzero(inside))
        if denom <= 0:
            return None, PlaceSurfaceDecision(False, "observe_depth_invalid")
        coverage = float(np.count_nonzero(inside & known_raw)) / float(denom)
        if coverage < float(cl.min_coverage):
            return None, PlaceSurfaceDecision(
                False, "observe_depth_invalid", coverage=coverage, roi_points=roi_pts_count
            )

    known = known_raw.copy()
    for _ in range(2):
        known_f = known.astype(np.float32)
        cnt = cv2.boxFilter(known_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        h0 = np.where(known, H, 0.0).astype(np.float32)
        sm = cv2.boxFilter(h0, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
        fill = inside & ~known & (cnt >= 5.0)
        if not np.any(fill):
            break
        H[fill] = (sm[fill] / cnt[fill]).astype(np.float64)
        counts[fill] = 1
        known[fill] = True

    inside_known = inside & known
    known_heights = H[inside_known]
    zlo = float(np.percentile(known_heights, float(cl.surface_percentile) * 100.0))
    surface_band = known_heights[known_heights <= zlo + 0.008]
    z_flat = float(np.median(surface_band if len(surface_band) >= 3 else known_heights))

    plane_n, plane_d, plane_tilt_deg = _fit_tilted_plane_from_cells(
        XY[..., 0], XY[..., 1], H, inside_known, cl, zlo, z_flat,
    )
    Z_plane = _plane_eval(np.asarray(plane_n, dtype=np.float64), plane_d, XY[..., 0], XY[..., 1])
    z_surface = float(_plane_eval(
        np.asarray(plane_n, dtype=np.float64), plane_d,
        np.array(center_xy[0]), np.array(center_xy[1]),
    ))
    if surface_hint_z_m is not None and math.isfinite(float(surface_hint_z_m)):
        hint_tol = float(cl.surface_hint_max_dev_m)
        if (
            zone.surface_z_m is not None
            and math.isfinite(float(zone.surface_z_m))
            and abs(float(surface_hint_z_m) - float(zone.surface_z_m)) <= 1e-9
        ):
            hint_tol = min(hint_tol, float(cl.taught_surface_hint_max_dev_m))
        if abs(z_surface - float(surface_hint_z_m)) > hint_tol:
            return None, PlaceSurfaceDecision(
                False, "observe_depth_invalid",
                z_surface_m=z_surface, coverage=coverage, roi_points=roi_pts_count,
                plane_normal=plane_n, plane_d=plane_d, plane_tilt_deg=plane_tilt_deg,
            )

    if rust_mod is not None:
        gf = rust_mod.place_grid_finish(
            np.ascontiguousarray(H.reshape(-1), dtype=np.float64),
            np.ascontiguousarray(known.reshape(-1), dtype=bool),
            np.ascontiguousarray(inside.reshape(-1), dtype=bool),
            np.ascontiguousarray(Z_plane.reshape(-1), dtype=np.float64),
            int(nu),
            int(nv),
            float(cl.obstacle_height_m),
        )
        obstacle = np.asarray(gf["obstacle"], dtype=bool).reshape((nv, nu))
        occupied_frac = float(gf["occupied_frac"])
        H_res_smooth = np.asarray(gf["h_res_smooth"], dtype=np.float64).reshape((nv, nu))
        blocked_strict = np.asarray(gf["blocked_strict"], dtype=np.float32).reshape((nv, nu))
        obstacle_only = np.asarray(gf["obstacle_only"], dtype=np.float32).reshape((nv, nu))
    else:
        H_res = np.where(known, H - Z_plane, 0.0)
        obs_raw = known & (H_res > float(cl.obstacle_height_m))
        # Suppress isolated 1-cell stereo ripples near obstacle_height_m while preserving
        # genuine multi-cell objects and extreme isolated tall spikes (>2x threshold).
        obs_nb = cv2.boxFilter(
            obs_raw.astype(np.float32), -1, (3, 3),
            normalize=False, borderType=cv2.BORDER_CONSTANT,
        )
        obstacle = obs_raw & ((obs_nb >= 2.0) | (H_res > 2.0 * float(cl.obstacle_height_m)))
        occupied_frac = float(np.count_nonzero(inside & obstacle)) / float(denom)
        H_res_smooth = _median_known_3x3(H_res, known)

        unknown_or_obstacle = (~known) | obstacle
        blocked_strict = np.where(inside & unknown_or_obstacle, 1.0, 0.0).astype(np.float32)
        blocked_strict[~inside] = 1.0
        obstacle_only = np.where(obstacle, 1.0, 0.0).astype(np.float32)

    return _PreparedPlaceSurface(
        zone=zone,
        center_xy=center_xy,
        radial=radial,
        j1_az=j1_az,
        len_0=len_0,
        open_0=open_0,
        uu=uu,
        vv=vv,
        XY=XY,
        inside=inside,
        known=known,
        obstacle=obstacle,
        H_res_smooth=H_res_smooth,
        blocked_strict=blocked_strict,
        obstacle_only=obstacle_only,
        coverage=coverage,
        occupied_frac=occupied_frac,
        roi_points=roi_pts_count,
        z_surface_m=z_surface,
        plane_normal=plane_n,
        plane_d=plane_d,
        plane_tilt_deg=plane_tilt_deg,
    ), PlaceSurfaceDecision(
        True, "ok", z_surface_m=z_surface, coverage=coverage, occupied_frac=occupied_frac,
        roi_points=roi_pts_count, plane_normal=plane_n, plane_d=plane_d, plane_tilt_deg=plane_tilt_deg,
    )


def _surface_yaw_masks(
    yaw_offset_rad: float,
    *,
    half_len: float,
    half_open: float,
    finger_u_min: float,
    finger_u_max: float,
    finger_v_rad: float,
    palm_u_min: float,
    palm_u_max: float,
    palm_v_rad: float,
    res: float,
    r_box: int,
    half_res: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Strict footprint + soft-clearance kernels for one yaw offset."""
    offs = (np.arange(-r_box, r_box + 1, dtype=np.float64)) * res
    ox_base, oy_base = np.meshgrid(offs, offs)  # grid aligned with (len_0, open_0)
    cy, sy = math.cos(yaw_offset_rad), math.sin(yaw_offset_rad)
    # Rotate candidate footprint by +yaw_offset_rad relative to (len_0, open_0):
    # cell offset (ox_base, oy_base) projected onto rotated (len_axis, open_axis).
    pu = ox_base * cy + oy_base * sy
    pv = -ox_base * sy + oy_base * cy

    strict_mask = ((np.abs(pu) <= half_len + 1e-6) & (np.abs(pv) <= half_open + 1e-6)).astype(np.float32)
    if float(np.sum(strict_mask)) < 1.0:
        strict_mask[r_box, r_box] = 1.0

    # Soft clearance kernel: known raised obstacles only (open sides + rear palm corridor).
    soft_finger = (pu >= finger_u_min - half_res) & (pu <= finger_u_max + half_res) & (np.abs(pv) <= finger_v_rad + half_res)
    soft_palm = (pu >= palm_u_min - half_res) & (pu <= palm_u_max + half_res) & (np.abs(pv) <= palm_v_rad + half_res)
    soft_mask = (soft_finger | soft_palm).astype(np.float32)
    return strict_mask, soft_mask


def _evaluate_surface_yaw(
    surf: _PreparedPlaceSurface,
    *,
    yaw_offset_rad: float,
    aligned_primary: bool,
    place_cfg: PlaceConfig,
    preferred_xy_m: Optional[tuple[float, float]] = None,
    grasp_tilt_deg: Optional[float] = None,
    jaw_width_m: Optional[float] = None,
    object_length_m: Optional[float] = None,
    finger_half_thickness_m: float = 0.008,
) -> tuple[list[PlaceSurfaceCandidate], bool]:
    cl = place_cfg.closed_loop
    res = float(cl.grid_resolution_m)
    half_res = 0.5 * res
    nv, nu = surf.inside.shape

    obj_len = float(object_length_m) if object_length_m is not None and math.isfinite(float(object_length_m)) else float(cl.default_object_length_m)
    jaw_w = float(jaw_width_m) if jaw_width_m is not None and math.isfinite(float(jaw_width_m)) else float(cl.default_jaw_width_m)
    obj_len = max(0.015, min(0.12, obj_len))
    jaw_w = max(0.015, min(0.12, jaw_w))
    half_len = 0.5 * obj_len + float(cl.object_margin_m)
    half_open = 0.5 * jaw_w + float(finger_half_thickness_m) + float(cl.object_margin_m)

    if int(math.ceil((2.0 * half_len) / res)) >= max(nu, nv) or int(math.ceil((2.0 * half_open) / res)) >= max(nu, nv):
        return [], True

    retract_eff = float(cl.retract_distance_m) if grasp_tilt_deg is not None and abs(float(grasp_tilt_deg)) >= float(cl.retract_min_tilt_deg) else 0.0
    retreat_eff = float(cl.retreat_clearance_m) if retract_eff > 0.0 else 0.0
    finger_u_min = -(half_len + retract_eff + retreat_eff)
    finger_u_max = half_len
    finger_v_rad = half_open + float(cl.open_side_clearance_m)

    tilt_abs_rad = math.radians(abs(float(grasp_tilt_deg)) if grasp_tilt_deg is not None else 0.0)
    palm_x_proj = float(PALM_HOUSING_BACK_X_M) * abs(math.sin(tilt_abs_rad))
    palm_z_proj = float(PALM_HOUSING_HALF_Z_M) * abs(math.cos(tilt_abs_rad))
    palm_u_min = -palm_x_proj - palm_z_proj - retract_eff - float(cl.object_margin_m) - retreat_eff
    palm_u_max = -palm_x_proj + palm_z_proj + float(cl.object_margin_m)
    palm_v_rad = float(PALM_HOUSING_HALF_Y_M) + float(cl.object_margin_m)

    max_extent = max(abs(finger_u_min), abs(finger_u_max), abs(palm_u_min), abs(palm_u_max), finger_v_rad, palm_v_rad) + res
    r_box = max(2, int(math.ceil(max_extent / res)))
    strict_mask, soft_mask = _surface_yaw_masks(
        float(yaw_offset_rad),
        half_len=half_len, half_open=half_open,
        finger_u_min=finger_u_min, finger_u_max=finger_u_max, finger_v_rad=finger_v_rad,
        palm_u_min=palm_u_min, palm_u_max=palm_u_max, palm_v_rad=palm_v_rad,
        res=res, r_box=r_box, half_res=half_res,
    )

    flat_thr = float(cl.flatness_max_range_m)
    if bool(getattr(cl, "rust_backend", False)):
        from rust_core import require_rust_core  # noqa: PLC0415

        if preferred_xy_m is not None:
            px, py = float(preferred_xy_m[0]), float(preferred_xy_m[1])
        else:
            px, py = float(surf.center_xy[0]), float(surf.center_xy[1])
        cx0, cy0 = float(surf.center_xy[0]), float(surf.center_xy[1])
        pn = np.asarray(surf.plane_normal, dtype=np.float64)
        batch = require_rust_core().place_evaluate_yaws_batch(
            np.ascontiguousarray(surf.inside),
            np.ascontiguousarray(surf.blocked_strict),
            np.ascontiguousarray(surf.obstacle_only),
            np.ascontiguousarray(surf.H_res_smooth, dtype=np.float64),
            np.ascontiguousarray(surf.XY),
            np.ascontiguousarray(strict_mask[None, :, :]),
            np.ascontiguousarray(soft_mask[None, :, :]),
            flat_thr,
            (px, py),
            (cx0, cy0),
            (float(pn[0]), float(pn[1]), float(pn[2])),
            float(surf.plane_d),
        )
        res0 = batch[0]
        cands_rs: list[PlaceSurfaceCandidate] = []
        for row, col, sc, ro, zl, vi in zip(
            res0["rows"], res0["cols"], res0["scores"], res0["roughs"], res0["z_locals"], res0["vis"],
        ):
            ri, ci = int(row), int(col)
            cands_rs.append(PlaceSurfaceCandidate(
                xy_m=(float(surf.XY[ri, ci, 0]), float(surf.XY[ri, ci, 1])),
                score=float(sc),
                flatness_range_m=float(ro),
                yaw_rad=float(yaw_offset_rad),
                aligned_primary=bool(aligned_primary),
                visual_score=float(vi),
                z_surface_local_m=float(zl),
            ))
        return cands_rs, False

    strict_pad = cv2.copyMakeBorder(surf.blocked_strict, r_box, r_box, r_box, r_box, cv2.BORDER_CONSTANT, value=1.0)
    strict_sum = cv2.filter2D(strict_pad, -1, strict_mask, anchor=(r_box, r_box), borderType=cv2.BORDER_CONSTANT)[r_box:r_box + nv, r_box:r_box + nu]

    soft_pad = cv2.copyMakeBorder(surf.obstacle_only, r_box, r_box, r_box, r_box, cv2.BORDER_CONSTANT, value=0.0)
    soft_sum = cv2.filter2D(soft_pad, -1, soft_mask, anchor=(r_box, r_box), borderType=cv2.BORDER_CONSTANT)[r_box:r_box + nv, r_box:r_box + nu]

    k_strict = (strict_mask > 0.5).astype(np.uint8)
    nz_r, nz_c = np.nonzero(k_strict)
    r0, r1 = int(nz_r.min()), int(nz_r.max()) + 1
    c0, c1 = int(nz_c.min()), int(nz_c.max()) + 1
    k_tight = k_strict[r0:r1, c0:c1]
    k_anchor = (r_box - c0, r_box - r0)
    h_pad = cv2.copyMakeBorder(surf.H_res_smooth, r_box, r_box, r_box, r_box, cv2.BORDER_REPLICATE)
    local_max = cv2.dilate(h_pad, k_tight, anchor=k_anchor)[r_box:r_box + nv, r_box:r_box + nu]
    local_min = cv2.erode(h_pad, k_tight, anchor=k_anchor)[r_box:r_box + nv, r_box:r_box + nu]
    local_range = local_max - local_min

    geom_ok = surf.inside & (strict_sum < 0.5) & (soft_sum < 0.5)
    need_trim = geom_ok & (local_range > flat_thr)
    if np.any(need_trim) and len(nz_r) >= 4:
        rr, cc = np.nonzero(need_trim)
        # nz_r, nz_c index k_strict (center (r_box, r_box)), so row + nz_r maps directly to h_pad.
        patch_vals = h_pad[rr[:, None] + nz_r[None, :], cc[:, None] + nz_c[None, :]]
        q_lo, q_hi = np.percentile(patch_vals, [5.0, 95.0], axis=1)
        local_range[rr, cc] = (q_hi - q_lo).astype(np.float32)

    free = geom_ok & (local_range <= flat_thr)
    free_v, free_u = np.nonzero(free)
    if len(free_u) == 0:
        return [], False

    if preferred_xy_m is not None:
        px, py = float(preferred_xy_m[0]), float(preferred_xy_m[1])
    else:
        px, py = float(surf.center_xy[0]), float(surf.center_xy[1])
    cx0, cy0 = float(surf.center_xy[0]), float(surf.center_xy[1])
    pn = np.asarray(surf.plane_normal, dtype=np.float64)

    cands: list[PlaceSurfaceCandidate] = []
    for row, col in zip(free_v, free_u):
        wx = float(surf.XY[row, col, 0])
        wy = float(surf.XY[row, col, 1])
        dpref = math.hypot(wx - px, wy - py)
        dcen = math.hypot(wx - cx0, wy - cy0)
        rough = float(local_range[row, col])
        cost = 2.0 * dpref + 0.45 * dcen + 12.0 * rough
        vis_score = float(1.0 / (1.0 + 3.0 * cost))
        z_local = float(_plane_eval(pn, surf.plane_d, np.array(wx), np.array(wy)))
        cands.append(PlaceSurfaceCandidate(
            xy_m=(wx, wy),
            score=float(cost),
            flatness_range_m=rough,
            yaw_rad=float(yaw_offset_rad),
            aligned_primary=bool(aligned_primary),
            visual_score=vis_score,
            z_surface_local_m=z_local,
        ))
    cands.sort(key=lambda c: c.score)
    return cands, False


def analyze_place_depth(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    zone: DropZone,
    *,
    place_cfg: PlaceConfig,
    preferred_xy_m: Optional[tuple[float, float]] = None,
    surface_hint_z_m: Optional[float] = None,
    grasp_tilt_deg: Optional[float] = None,
    jaw_width_m: Optional[float] = None,
    object_length_m: Optional[float] = None,
    finger_half_thickness_m: float = 0.008,
    open_xy_m: Optional[tuple[float, float]] = None,
) -> PlaceSurfaceDecision:
    """Build an anti-noise tilted-plane height map and select free drop cells."""
    surf, dec0 = _prepare_place_surface_cloud(
        depth_mm, K, T_cam2base, zone,
        place_cfg=place_cfg, surface_hint_z_m=surface_hint_z_m, open_xy_m=open_xy_m,
    )
    if surf is None:
        return dec0
    cands, too_big = _evaluate_surface_yaw(
        surf, yaw_offset_rad=0.0, aligned_primary=True, place_cfg=place_cfg,
        preferred_xy_m=preferred_xy_m, grasp_tilt_deg=grasp_tilt_deg,
        jaw_width_m=jaw_width_m, object_length_m=object_length_m,
        finger_half_thickness_m=finger_half_thickness_m,
    )
    if not cands:
        reason = "placement_area_full" if (too_big or surf.occupied_frac > 0.55) else "no_free_slot"
        return PlaceSurfaceDecision(
            False, reason, z_surface_m=surf.z_surface_m, coverage=surf.coverage,
            occupied_frac=surf.occupied_frac, roi_points=surf.roi_points,
            plane_normal=surf.plane_normal, plane_d=surf.plane_d, plane_tilt_deg=surf.plane_tilt_deg,
        )
    return PlaceSurfaceDecision(
        True, "ok", z_surface_m=surf.z_surface_m, candidates=cands[:8],
        coverage=surf.coverage, occupied_frac=surf.occupied_frac, roi_points=surf.roi_points,
        plane_normal=surf.plane_normal, plane_d=surf.plane_d, plane_tilt_deg=surf.plane_tilt_deg,
    )


def analyze_place_depth_multi_yaw(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    zone: DropZone,
    *,
    place_cfg: PlaceConfig,
    preferred_xy_m: Optional[tuple[float, float]] = None,
    surface_hint_z_m: Optional[float] = None,
    grasp_tilt_deg: Optional[float] = None,
    jaw_width_m: Optional[float] = None,
    object_length_m: Optional[float] = None,
    finger_half_thickness_m: float = 0.008,
    open_xy_m: Optional[tuple[float, float]] = None,
    max_candidates: int = 24,
) -> PlaceSurfaceDecision:
    """Multi-yaw anti-noise depth slot scan returning spatially diverse candidates."""
    surf, dec0 = _prepare_place_surface_cloud(
        depth_mm, K, T_cam2base, zone,
        place_cfg=place_cfg, surface_hint_z_m=surface_hint_z_m, open_xy_m=open_xy_m,
    )
    if surf is None:
        return dec0
    cl = place_cfg.closed_loop
    tilted_retract = grasp_tilt_deg is not None and abs(float(grasp_tilt_deg)) >= float(cl.retract_min_tilt_deg)

    def _dot_radial(ang_deg: float) -> float:
        r = math.radians(ang_deg)
        lx = math.cos(r) * surf.len_0[0] - math.sin(r) * surf.len_0[1]
        ly = math.sin(r) * surf.len_0[0] + math.cos(r) * surf.len_0[1]
        return float(lx * surf.radial[0] + ly * surf.radial[1])

    def _ordered_branches(deg: float, is_primary: bool) -> list[tuple[float, bool]]:
        a1 = ((float(deg) + 180.0) % 360.0) - 180.0
        branches = [a1]
        if tilted_retract:
            a2 = ((a1 + 360.0) % 360.0) - 180.0
            if abs(a2 - a1) > 1e-3:
                branches.append(a2)
        branches.sort(key=lambda d: -_dot_radial(d))
        return [(b, is_primary) for b in branches]

    yaw_schedule: list[tuple[float, bool]] = []
    seen_deg: list[float] = []
    for is_prim, seq in ((True, cl.primary_yaw_offsets_deg), (False, cl.extra_yaw_offsets_deg)):
        for deg in seq:
            for br, prim_flag in _ordered_branches(float(deg), is_prim):
                if all(abs(((br - s + 180.0) % 360.0) - 180.0) > 1.0 for s in seen_deg):
                    seen_deg.append(br)
                    yaw_schedule.append((br, prim_flag))

    pooled: list[PlaceSurfaceCandidate] = []
    pooled_outward_dot: list[float] = []
    any_too_big = False
    for deg, is_prim in yaw_schedule:
        ycands, too_big = _evaluate_surface_yaw(
            surf, yaw_offset_rad=math.radians(deg), aligned_primary=is_prim, place_cfg=place_cfg,
            preferred_xy_m=preferred_xy_m, grasp_tilt_deg=grasp_tilt_deg,
            jaw_width_m=jaw_width_m, object_length_m=object_length_m,
            finger_half_thickness_m=finger_half_thickness_m,
        )
        if too_big:
            any_too_big = True
        picked: list[PlaceSurfaceCandidate] = []
        for c in ycands:
            if all(math.hypot(c.xy_m[0] - p.xy_m[0], c.xy_m[1] - p.xy_m[1]) >= 0.020 for p in picked):
                picked.append(c)
                if len(picked) >= 3:
                    break
        pooled.extend(picked)
        pooled_outward_dot.extend([_dot_radial(float(deg))] * len(picked))

    if not pooled:
        reason = "placement_area_full" if (any_too_big or surf.occupied_frac > 0.55) else "no_free_slot"
        return PlaceSurfaceDecision(
            False, reason, z_surface_m=surf.z_surface_m, coverage=surf.coverage,
            occupied_frac=surf.occupied_frac, roi_points=surf.roi_points,
            plane_normal=surf.plane_normal, plane_d=surf.plane_d, plane_tilt_deg=surf.plane_tilt_deg,
        )

    if tilted_retract:
        order = sorted(
            range(len(pooled)),
            key=lambda i: (
                0 if pooled_outward_dot[i] >= -0.25 else 1,
                -(
                    float(pooled[i].visual_score)
                    + (0.08 * float(cl.w_align) if pooled[i].aligned_primary else 0.0)
                ),
            ),
        )
        pooled = [pooled[i] for i in order]
    else:
        pooled.sort(
            key=lambda c: -(float(c.visual_score) + (0.08 * float(cl.w_align) if c.aligned_primary else 0.0)),
        )
    return PlaceSurfaceDecision(
        True, "ok", z_surface_m=surf.z_surface_m, candidates=pooled[:max(1, int(max_candidates))],
        coverage=surf.coverage, occupied_frac=surf.occupied_frac, roi_points=surf.roi_points,
        plane_normal=surf.plane_normal, plane_d=surf.plane_d, plane_tilt_deg=surf.plane_tilt_deg,
    )


def extract_object_in_tcp_rotation(final_grasp6d: Optional[Sequence[float]]) -> Optional[np.ndarray]:
    """Build R_obj^tcp from the final grasp pose without modifying the grasp pipeline."""
    if final_grasp6d is None or len(final_grasp6d) < 6:
        return None
    try:
        T_tcp = pose6d_to_mat4(*[float(v) for v in final_grasp6d[:6]])
    except Exception:
        return None
    R_tcp = np.asarray(T_tcp[:3, :3], dtype=np.float64)
    y_obj = np.array([R_tcp[0, 1], R_tcp[1, 1], 0.0], dtype=np.float64)
    yn = float(np.linalg.norm(y_obj))
    if yn < 1e-6:
        yaw = float(final_grasp6d[5])
        y_obj = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
    else:
        y_obj /= yn
    z_obj = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_obj = np.cross(y_obj, z_obj)
    xn = float(np.linalg.norm(x_obj))
    if xn < 1e-6:
        return None
    x_obj /= xn
    hx = np.array([R_tcp[0, 0], R_tcp[1, 0], 0.0], dtype=np.float64)
    if float(np.linalg.norm(hx)) > 1e-6 and float(np.dot(hx, x_obj)) < 0.0:
        x_obj = -x_obj
        y_obj = -y_obj
    R_obj_grasp = np.column_stack([x_obj, y_obj, z_obj])
    return R_tcp.T @ R_obj_grasp


def _compose_place_rotation(
    open_xy: np.ndarray,
    tilt_deg: float,
    j1_az: float,
    *,
    R_obj_in_tcp: Optional[np.ndarray] = None,
    surface_normal: Optional[Sequence[float]] = None,
    tilt_delta_rad: float = 0.0,
) -> np.ndarray:
    if R_obj_in_tcp is None:
        t_deg = float(tilt_deg)
        return (
            _tcp_rotation_top_down(open_xy)
            if abs(t_deg) < 1e-6
            else _tilted_rotation(open_xy, math.radians(t_deg), j1_az)
        )
    if surface_normal is not None:
        nz = np.asarray(surface_normal, dtype=np.float64).reshape(3)
        nn = float(np.linalg.norm(nz))
        nz = np.array([0.0, 0.0, 1.0], dtype=np.float64) if nn < 1e-6 else (nz / nn)
        if nz[2] < 0.0:
            nz = -nz
    else:
        nz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_hint = np.array([float(open_xy[0]), float(open_xy[1]), 0.0], dtype=np.float64)
    # Match outward tool_x half-plane used during grasp/depth kernel checks.
    x_hint = np.cross(y_hint, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    radial_hint = np.array([math.cos(j1_az), math.sin(j1_az), 0.0], dtype=np.float64)
    if float(np.dot(x_hint, radial_hint)) < -0.999999 and float(np.linalg.norm(y_hint)) < 1e-6:
        x_hint = radial_hint
    xp = x_hint - float(np.dot(x_hint, nz)) * nz
    xpn = float(np.linalg.norm(xp))
    if xpn < 1e-6:
        xp = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        xp = xp - float(np.dot(xp, nz)) * nz
        xpn = max(1e-9, float(np.linalg.norm(xp)))
    xp /= xpn
    yp = np.cross(nz, xp)
    yp /= max(1e-9, float(np.linalg.norm(yp)))
    R_obj_place = np.column_stack([xp, yp, nz])
    R_tcp = R_obj_place @ np.asarray(R_obj_in_tcp, dtype=np.float64).T
    if abs(float(tilt_delta_rad)) > 1e-9:
        c_d, s_d = math.cos(float(tilt_delta_rad)), math.sin(float(tilt_delta_rad))
        K_y = np.array([
            [0.0, -yp[2], yp[1]],
            [yp[2], 0.0, -yp[0]],
            [-yp[1], yp[0], 0.0],
        ], dtype=np.float64)
        R_delta = np.eye(3, dtype=np.float64) + s_d * K_y + (1.0 - c_d) * (K_y @ K_y)
        R_tcp = R_delta @ R_tcp
    return R_tcp


def _tilt_backtrack_candidates(
    base_tilt: float,
    max_backtrack_deg: float,
) -> list[float]:
    max_back = max(0.0, min(30.0, float(max_backtrack_deg)))
    offsets = [0.0]
    step = 2.0
    while step <= max_back + 1e-9:
        offsets.extend((-step, step))
        step += 2.0
    out: list[float] = []
    for off in offsets:
        t = base_tilt + off
        if 0.0 <= t <= 80.0 and all(abs(t - old) > 1e-6 for old in out):
            out.append(t)
    return out


def _compose_trial_pose_tuple(
    *,
    sx: float,
    sy: float,
    support_z: float,
    table_z_m: float,
    zone: DropZone,
    place_cfg: PlaceConfig,
    R_tcp: np.ndarray,
    t_deg: float,
    z_rel: Optional[float],
    tip_beyond: float,
    fht: float,
    tip_clear: float,
    follow_grasp_tilt: bool,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, float]:
    cl = place_cfg.closed_loop
    tip_drop = fingertip_floor_drop_m(R_tcp, tip_beyond, fht)
    palm_drop = palm_housing_floor_drop_m(R_tcp)
    z_floor_guard = support_z + max(tip_drop + tip_clear, palm_drop + 0.009)
    if z_rel is not None:
        z_place = max(support_z + z_rel + float(cl.release_extra_clearance_m), z_floor_guard)
    else:
        z_place = max(support_z + float(place_cfg.release_height_m), z_floor_guard)
    if float(zone.tray_wall_m) <= 1e-9:
        z_pre = z_place + float(cl.wallfree_pre_clear_m)
        z_exit = max(z_pre, z_place + float(place_cfg.exit_clear_m))
    else:
        z_pre = max(
            z_place + 0.06,
            float(table_z_m)
            + float(zone.tray_wall_m)
            + float(place_cfg.object_height_m)
            + float(place_cfg.pre_clear_m),
        )
        z_exit = max(
            z_pre,
            float(table_z_m) + float(zone.tray_wall_m) + float(place_cfg.exit_clear_m),
        )

    def _make_T(z: float) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_tcp
        T[:3, 3] = [sx, sy, float(z)]
        return T

    T_pre = _make_T(z_pre)
    T_place = _make_T(z_place)
    T_exit = _make_T(z_exit)
    T_retract: Optional[np.ndarray] = None
    if follow_grasp_tilt and t_deg >= float(cl.retract_min_tilt_deg):
        back_xy = -np.asarray(R_tcp[:2, 0], dtype=np.float64)
        bn = float(np.linalg.norm(back_xy))
        if bn > 1e-9:
            back_xy /= bn
            T_retract = T_place.copy()
            T_retract[:2, 3] += back_xy * float(cl.retract_distance_m)
            T_retract[2, 3] += 0.008
    return T_pre, T_place, T_retract, T_exit, float(z_floor_guard)


def build_place_poses(
    zone: DropZone,
    slot_index: int,
    *,
    table_z_m: float,
    place_cfg: PlaceConfig,
    grasp_cfg: dict[str, Any],
    ik_check: Optional[Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]]] = None,
    q_seed_base: Optional[np.ndarray] = None,
    slot_xy_override_m: Optional[tuple[float, float]] = None,
    surface_z_m: Optional[float] = None,
    grasp_tilt_deg: Optional[float] = None,
    grasp_z_m: Optional[float] = None,
    grasp_live_table_z_m: Optional[float] = None,
    max_tilt_backtrack_deg: Optional[float] = None,
    open_xy_m: Optional[tuple[float, float]] = None,
    R_obj_in_tcp: Optional[np.ndarray] = None,
    surface_normal: Optional[Sequence[float]] = None,
    yaw_offset_rad: float = 0.0,
) -> PlacePosePlan:
    """Build (T_pre_place, T_place, T_exit) with floor/tray-wall guards & IK check."""
    if slot_xy_override_m is not None:
        sx, sy = float(slot_xy_override_m[0]), float(slot_xy_override_m[1])
    else:
        sx, sy = compute_slot_xy(zone, slot_index)
    j1_az = math.atan2(sy, sx)
    if open_xy_m is not None:
        open2 = np.asarray(open_xy_m, dtype=np.float64).reshape(2)
        n_open = float(np.linalg.norm(open2))
        open_xy = np.array([float(open2[0]) / max(n_open, 1e-9), float(open2[1]) / max(n_open, 1e-9), 0.0], dtype=np.float64)
    else:
        open_ang = j1_az + math.pi / 2.0 + float(zone.yaw_rad) + float(yaw_offset_rad)
        open_xy = np.array([math.cos(open_ang), math.sin(open_ang), 0.0], dtype=np.float64)
    if open_xy_m is not None and abs(float(yaw_offset_rad)) > 1e-9:
        c_y, s_y = math.cos(float(yaw_offset_rad)), math.sin(float(yaw_offset_rad))
        open_xy = np.array([c_y * open_xy[0] - s_y * open_xy[1], s_y * open_xy[0] + c_y * open_xy[1], 0.0], dtype=np.float64)

    att_cfg_raw = (grasp_cfg or {}).get("attitude_select") or {}
    ik_cfg_raw = (grasp_cfg or {}).get("ik_candidates") or {}
    tip_beyond = float((grasp_cfg or {}).get("fingertip_beyond_tcp_m", 0.005) or 0.0)
    fht = float(
        att_cfg_raw.get("finger_half_thickness_m")
        or ik_cfg_raw.get("finger_half_thickness_m")
        or 0.008
    )
    tip_clear = float((grasp_cfg or {}).get("fingertip_clearance_m", 0.005))
    cl = place_cfg.closed_loop
    tray_floor_z = float(table_z_m) + float(zone.tray_bottom_m)
    support_z = (
        float(surface_z_m)
        if surface_z_m is not None and math.isfinite(float(surface_z_m))
        else tray_floor_z
    )
    follow_grasp_tilt = grasp_tilt_deg is not None and math.isfinite(float(grasp_tilt_deg))

    seed0: Optional[np.ndarray] = None
    if q_seed_base is not None:
        seed0 = np.asarray(q_seed_base, dtype=np.float64).copy()
        if seed0.size >= 1:
            seed0[0] = j1_needed_rad((sx, sy))
    elif ik_check is not None:
        seed0 = np.array([j1_needed_rad((sx, sy)), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    if follow_grasp_tilt:
        base_tilt = max(0.0, min(80.0, float(grasp_tilt_deg)))
        max_back = float(cl.place_tilt_backtrack_deg if max_tilt_backtrack_deg is None else max_tilt_backtrack_deg)
        tilt_candidates = _tilt_backtrack_candidates(base_tilt, max_back)
    else:
        base_tilt = float(place_cfg.place_tilt_sweep_deg[0]) if place_cfg.place_tilt_sweep_deg else 0.0
        tilt_candidates = [float(t) for t in place_cfg.place_tilt_sweep_deg]

    z_rel: Optional[float] = None
    if (
        grasp_z_m is not None
        and grasp_live_table_z_m is not None
        and math.isfinite(float(grasp_z_m))
        and math.isfinite(float(grasp_live_table_z_m))
    ):
        z_rel = max(
            float(cl.z_rel_min_m),
            min(float(cl.z_rel_max_m), float(grasp_z_m) - float(grasp_live_table_z_m)),
        )

    last_plan: Optional[PlacePosePlan] = None
    for tilt_deg in tilt_candidates:
        t_deg = float(tilt_deg)
        R = _compose_place_rotation(
            open_xy,
            t_deg,
            j1_az,
            R_obj_in_tcp=R_obj_in_tcp,
            surface_normal=surface_normal,
            tilt_delta_rad=math.radians(t_deg - base_tilt) if R_obj_in_tcp is not None else 0.0,
        )
        eff_t_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 0]))))) if R_obj_in_tcp is not None else t_deg
        T_pre, T_place, T_retract, T_exit, z_floor_guard = _compose_trial_pose_tuple(
            sx=sx, sy=sy, support_z=support_z, table_z_m=table_z_m, zone=zone,
            place_cfg=place_cfg, R_tcp=R, t_deg=eff_t_deg, z_rel=z_rel,
            tip_beyond=tip_beyond, fht=fht, tip_clear=tip_clear,
            follow_grasp_tilt=follow_grasp_tilt,
        )

        if ik_check is None:
            return PlacePosePlan(
                zone=zone,
                slot_index=int(slot_index),
                slot_xy_m=(sx, sy),
                T_pre_place=T_pre,
                T_place=T_place,
                T_exit=T_exit,
                tilt_deg=eff_t_deg,
                z_floor_guard_m=z_floor_guard,
                q_pre_seed=None,
                q_place=None,
                q_exit=None,
                ok=True,
                reason="ok_no_ik",
                T_retract=T_retract,
                surface_z_m=support_z,
                z_rel_m=z_rel,
                yaw_rad=float(yaw_offset_rad),
            )

        q_pre = ik_check(T_pre, seed0)
        q_place = ik_check(T_place, q_pre) if q_pre is not None else None
        q_retract = ik_check(T_retract, q_place) if (T_retract is not None and q_place is not None) else None
        q_exit_seed = q_retract if q_retract is not None else q_place
        q_exit = ik_check(T_exit, q_exit_seed) if q_exit_seed is not None else None
        if q_pre is not None and q_place is not None and q_exit is not None and (T_retract is None or q_retract is not None):
            return PlacePosePlan(
                zone=zone,
                slot_index=int(slot_index),
                slot_xy_m=(sx, sy),
                T_pre_place=T_pre,
                T_place=T_place,
                T_exit=T_exit,
                tilt_deg=eff_t_deg,
                z_floor_guard_m=z_floor_guard,
                q_pre_seed=np.asarray(q_pre, dtype=np.float64),
                q_place=np.asarray(q_place, dtype=np.float64),
                q_exit=np.asarray(q_exit, dtype=np.float64),
                ok=True,
                reason="ok",
                T_retract=T_retract,
                q_retract=None if q_retract is None else np.asarray(q_retract, dtype=np.float64),
                surface_z_m=support_z,
                z_rel_m=z_rel,
                yaw_rad=float(yaw_offset_rad),
            )
        last_plan = PlacePosePlan(
            zone=zone,
            slot_index=int(slot_index),
            slot_xy_m=(sx, sy),
            T_pre_place=T_pre,
            T_place=T_place,
            T_exit=T_exit,
            tilt_deg=eff_t_deg,
            z_floor_guard_m=z_floor_guard,
            q_pre_seed=None if q_pre is None else np.asarray(q_pre, dtype=np.float64),
            q_place=None,
            q_exit=None,
            ok=False,
            reason=f"ik_failed_at_tilt_{t_deg:.0f}deg",
            T_retract=T_retract,
            surface_z_m=support_z,
            z_rel_m=z_rel,
            yaw_rad=float(yaw_offset_rad),
        )

    assert last_plan is not None
    last_plan.reason = f"ik_unreachable_tilts_{list(tilt_candidates)}"
    return last_plan


def select_best_place_plan(
    zone: DropZone,
    slot_index: int,
    surface_decision: PlaceSurfaceDecision,
    *,
    table_z_m: float,
    place_cfg: PlaceConfig,
    grasp_cfg: dict[str, Any],
    grasp_context: PlaceGraspContext,
    q_obs: Optional[Sequence[float]] = None,
    cpp_planner: Optional[Any] = None,
    ik_check: Optional[Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]]] = None,
    T_hand_eye: Optional[np.ndarray] = None,
    R_obj_in_tcp: Optional[np.ndarray] = None,
    open_xy_0: Optional[tuple[float, float]] = None,
) -> tuple[Optional[PlacePosePlan], dict[str, Any]]:
    """Evaluate multi-yaw visual candidates with C++ IkPlannerCore kinematics & clearance."""
    stats: dict[str, Any] = {
        "checked": 0,
        "ik_ok": 0,
        "kept": 0,
        "reject_reasons": {},
    }
    if not surface_decision.ok or not surface_decision.candidates:
        return None, stats

    cl = place_cfg.closed_loop
    if R_obj_in_tcp is None:
        R_obj_in_tcp = extract_object_in_tcp_rotation(grasp_context.final_grasp6d)
    grasp_tilt = grasp_context.grasp_tilt_deg
    if grasp_tilt is None:
        grasp_tilt = grasp_tilt_from_pose6d(grasp_context.final_grasp6d)
    follow_grasp_tilt = grasp_tilt is not None and math.isfinite(float(grasp_tilt))

    att_cfg_raw = (grasp_cfg or {}).get("attitude_select") or {}
    ik_cfg_raw = (grasp_cfg or {}).get("ik_candidates") or {}
    tip_beyond = float((grasp_cfg or {}).get("fingertip_beyond_tcp_m", 0.005) or 0.0)
    fht = float(
        att_cfg_raw.get("finger_half_thickness_m")
        or ik_cfg_raw.get("finger_half_thickness_m")
        or 0.008
    )
    tip_clear = float((grasp_cfg or {}).get("fingertip_clearance_m", 0.005))
    finger_pts = FingerGeom(
        half_span_m=float((grasp_cfg or {}).get("finger_half_span_m", 0.04) or 0.04),
        beyond_tcp_m=tip_beyond,
        finger_len_m=float((grasp_cfg or {}).get("finger_length_m", 0.042) or 0.042),
        half_thickness_m=fht,
    ).points_local()
    housing_pts = np.array([[-0.08, 0.0, 0.0], [-0.12, 0.0, 0.0]], dtype=np.float64)
    n_surf = np.asarray(surface_decision.plane_normal, dtype=np.float64).reshape(3)
    d_plane = float(surface_decision.plane_d)
    plane_ready = abs(float(n_surf[2])) > 1e-6 and (
        abs(float(n_surf[0])) > 1e-9 or abs(float(n_surf[1])) > 1e-9 or abs(d_plane) > 1e-12
    )
    z_surf_fallback = float(surface_decision.z_surface_m or table_z_m)
    if not plane_ready:
        n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        d_plane = -z_surf_fallback
    T_he_arr = None if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64)

    q_obs_vec = None if q_obs is None else np.asarray(q_obs, dtype=np.float64).reshape(-1)[:6]
    base_tilt = max(0.0, min(80.0, float(grasp_tilt))) if follow_grasp_tilt else (
        float(place_cfg.place_tilt_sweep_deg[0]) if place_cfg.place_tilt_sweep_deg else 0.0
    )
    tilt_candidates = (
        _tilt_backtrack_candidates(base_tilt, float(cl.place_tilt_backtrack_deg))
        if follow_grasp_tilt
        else [float(t) for t in place_cfg.place_tilt_sweep_deg]
    )

    z_rel: Optional[float] = None
    if (
        grasp_context.grasp_z_m is not None
        and grasp_context.live_table_z_m is not None
        and math.isfinite(float(grasp_context.grasp_z_m))
        and math.isfinite(float(grasp_context.live_table_z_m))
    ):
        z_rel = max(
            float(cl.z_rel_min_m),
            min(float(cl.z_rel_max_m), float(grasp_context.grasp_z_m) - float(grasp_context.live_table_z_m)),
        )

    if open_xy_0 is None:
        open_xy_0 = retargeted_open_xy_from_pose6d(
            grasp_context.final_grasp6d,
            zone.xy_base_m,
            yaw_offset_rad=zone.yaw_rad,
        )
    _, _, _, open_ref_vec = _resolve_ref_axes(
        np.asarray(zone.xy_base_m, dtype=np.float64), zone, open_xy_0,
    )

    def _reject(reason: str) -> None:
        r = str(reason or "rejected")
        stats["reject_reasons"][r] = int(stats["reject_reasons"].get(r, 0)) + 1

    best_plan: Optional[PlacePosePlan] = None
    best_score = -1e18
    retract_asym = follow_grasp_tilt and abs(float(base_tilt)) >= float(cl.retract_min_tilt_deg)

    for sc in surface_decision.candidates:
        sx, sy = float(sc.xy_m[0]), float(sc.xy_m[1])
        j1_az = math.atan2(sy, sx)
        support_z = float(
            sc.z_surface_local_m
            if sc.z_surface_local_m is not None
            else (surface_decision.plane_z_at(sx, sy) or z_surf_fallback)
        )
        yaw_tests = [float(sc.yaw_rad)]
        if not retract_asym:
            # Top-down / low-tilt grabs are symmetric under 180 deg wrist flip;
            # C++ referee selects whichever needs lower wrist twist.
            yaw_tests.append(float(sc.yaw_rad) + math.pi)

        for yaw_t in yaw_tests:
            c_y, s_y = math.cos(yaw_t), math.sin(yaw_t)
            open_xy = np.array([
                c_y * open_ref_vec[0] - s_y * open_ref_vec[1],
                s_y * open_ref_vec[0] + c_y * open_ref_vec[1],
                0.0,
            ], dtype=np.float64)

            seed0 = (
                q_obs_vec.copy()
                if q_obs_vec is not None and q_obs_vec.size >= 6
                else np.array([j1_needed_rad((sx, sy)), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            )
            seed0[0] = j1_needed_rad((sx, sy))

            for tilt_deg in tilt_candidates:
                stats["checked"] += 1
                t_deg = float(tilt_deg)
                R = _compose_place_rotation(
                    open_xy, t_deg, j1_az,
                    R_obj_in_tcp=R_obj_in_tcp,
                    surface_normal=n_surf,
                    tilt_delta_rad=math.radians(t_deg - base_tilt) if R_obj_in_tcp is not None else 0.0,
                )
                eff_t_deg = (
                    math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 0])))))
                    if R_obj_in_tcp is not None else t_deg
                )
                T_pre, T_place, T_retract, T_exit, z_floor_guard = _compose_trial_pose_tuple(
                    sx=sx, sy=sy, support_z=support_z, table_z_m=table_z_m, zone=zone,
                    place_cfg=place_cfg, R_tcp=R, t_deg=eff_t_deg, z_rel=z_rel,
                    tip_beyond=tip_beyond, fht=fht, tip_clear=tip_clear,
                    follow_grasp_tilt=follow_grasp_tilt,
                )

                q_pre: Optional[np.ndarray] = None
                q_place: Optional[np.ndarray] = None
                q_retract: Optional[np.ndarray] = None
                q_exit: Optional[np.ndarray] = None

                if cpp_planner is not None:
                    q_pre_raw, r1 = cpp_planner.solve_ik_checked(T_pre, seed0, None)
                    if q_pre_raw is None:
                        _reject(r1 or "ik_pre")
                        continue
                    q_pre = np.asarray(cpp_planner.wrap_j6(np.asarray(q_pre_raw, dtype=np.float64), seed0), dtype=np.float64)

                    q_place_raw, r2 = cpp_planner.solve_ik_checked(T_place, q_pre, None)
                    if q_place_raw is None:
                        _reject(r2 or "ik_place")
                        continue
                    q_place = np.asarray(cpp_planner.wrap_j6(np.asarray(q_place_raw, dtype=np.float64), q_pre), dtype=np.float64)

                    if T_retract is not None:
                        q_ret_raw, r3 = cpp_planner.solve_ik_checked(T_retract, q_place, None)
                        if q_ret_raw is None:
                            _reject(r3 or "ik_retract")
                            continue
                        q_retract = np.asarray(cpp_planner.wrap_j6(np.asarray(q_ret_raw, dtype=np.float64), q_place), dtype=np.float64)

                    q_exit_seed = q_retract if q_retract is not None else q_place
                    q_exit_raw, r4 = cpp_planner.solve_ik_checked(T_exit, q_exit_seed, None)
                    if q_exit_raw is None:
                        _reject(r4 or "ik_exit")
                        continue
                    q_exit = np.asarray(cpp_planner.wrap_j6(np.asarray(q_exit_raw, dtype=np.float64), q_exit_seed), dtype=np.float64)

                    stats["ik_ok"] += 1
                    qs_list = [q_pre, q_place] + ([q_retract] if q_retract is not None else []) + [q_exit]
                    qs_arr = np.asarray(qs_list, dtype=np.float64)
                    margin_val = min(float(cpp_planner.margin_deg(q)) for q in qs_list)
                    if margin_val < float(cl.referee_min_margin_deg):
                        _reject("margin_deg")
                        continue
                    sv_val = min(float(cpp_planner.task_sv_min(q_pre)), float(cpp_planner.task_sv_min(q_place)))
                    if sv_val < float(cl.referee_min_sv):
                        _reject("singular_sv")
                        continue
                    pts_clr = np.asarray(
                        cpp_planner.check_points_batch(
                            qs_arr, finger_pts, housing_pts, ("link5", "link6"),
                            T_he_arr, ("plane", n_surf, float(d_plane)),
                        ),
                        dtype=np.float64,
                    )
                    finite_vals = pts_clr[np.isfinite(pts_clr)]
                    min_clear = float(np.min(finite_vals)) if finite_vals.size > 0 else 1.0
                    if min_clear < float(cl.referee_min_table_clear_m):
                        _reject("table_clearance")
                        continue
                elif ik_check is not None:
                    q_pre_r = ik_check(T_pre, seed0)
                    q_place_r = ik_check(T_place, q_pre_r) if q_pre_r is not None else None
                    q_ret_r = ik_check(T_retract, q_place_r) if (T_retract is not None and q_place_r is not None) else None
                    q_exit_seed = q_ret_r if q_ret_r is not None else q_place_r
                    q_exit_r = ik_check(T_exit, q_exit_seed) if q_exit_seed is not None else None
                    if q_pre_r is None or q_place_r is None or q_exit_r is None or (T_retract is not None and q_ret_r is None):
                        _reject("ik_fallback")
                        continue
                    q_pre = np.asarray(q_pre_r, dtype=np.float64)
                    q_place = np.asarray(q_place_r, dtype=np.float64)
                    q_retract = None if q_ret_r is None else np.asarray(q_ret_r, dtype=np.float64)
                    q_exit = np.asarray(q_exit_r, dtype=np.float64)
                    stats["ik_ok"] += 1
                    margin_val = 20.0
                    sv_val = 0.12
                    min_clear = 0.010
                else:
                    stats["ik_ok"] += 1
                    margin_val = 20.0
                    sv_val = 0.12
                    min_clear = 0.010

                stats["kept"] += 1
                if q_obs_vec is not None and q_place is not None and q_obs_vec.size >= 6 and q_place.size >= 6:
                    twist_rad = float(np.linalg.norm(q_place[3:6] - q_obs_vec[3:6]))
                    path_rad = float(np.linalg.norm(q_place[:6] - q_obs_vec[:6]))
                else:
                    twist_rad = 0.0
                    path_rad = 0.0

                score = (
                    float(cl.w_visual) * float(sc.visual_score)
                    + (float(cl.w_align) if sc.aligned_primary else 0.0)
                    - float(cl.w_twist) * twist_rad
                    + float(cl.w_margin) * min(2.0, margin_val / 25.0)
                    + float(cl.w_sing) * min(1.5, sv_val / 0.15)
                    - float(cl.w_path) * path_rad
                    - 0.05 * abs(eff_t_deg - base_tilt)
                )
                metrics = {
                    "visual_score": round(float(sc.visual_score), 4),
                    "aligned_primary": bool(sc.aligned_primary),
                    "yaw_deg": round(math.degrees(yaw_t), 2),
                    "twist_rad": round(twist_rad, 4),
                    "path_rad": round(path_rad, 4),
                    "margin_deg": round(margin_val, 2),
                    "sv_min": round(sv_val, 4),
                    "table_clear_m": round(min_clear, 4),
                    "tilt_deg": round(eff_t_deg, 2),
                }
                if score > best_score:
                    best_score = score
                    best_plan = PlacePosePlan(
                        zone=zone,
                        slot_index=int(slot_index),
                        slot_xy_m=(sx, sy),
                        T_pre_place=T_pre,
                        T_place=T_place,
                        T_exit=T_exit,
                        tilt_deg=eff_t_deg,
                        z_floor_guard_m=z_floor_guard,
                        q_pre_seed=q_pre,
                        q_place=q_place,
                        q_exit=q_exit,
                        ok=True,
                        reason="ok",
                        T_retract=T_retract,
                        q_retract=q_retract,
                        surface_z_m=support_z,
                        z_rel_m=z_rel,
                        yaw_rad=float(yaw_t),
                        aligned_primary=bool(sc.aligned_primary),
                        referee_score=float(score),
                        referee_metrics=metrics,
                    )
                break  # keep first IK-valid tilt offset near grasp attitude per (xy, yaw)

    return best_plan, stats


def _zone_field(zone: Any, attr: str, default: Any = None) -> Any:
    if isinstance(zone, dict):
        return zone.get(attr, default)
    return getattr(zone, attr, default)


def point_in_exclude_zones(
    xy_base: tuple[float, float],
    exclude_zones: Sequence[Any],
) -> Optional[str]:
    """Return matching zone name if ``xy_base`` lies inside an exclusion zone."""
    if not exclude_zones:
        return None
    px, py = float(xy_base[0]), float(xy_base[1])
    for z in exclude_zones:
        xy = _zone_field(z, "xy_base_m")
        if xy is None or len(xy) < 2:
            continue
        zx, zy = float(xy[0]), float(xy[1])
        zname = str(_zone_field(z, "name", "drop_zone"))
        half_xy = _zone_field(z, "exclude_half_xy_m")
        if half_xy is not None and len(half_xy) == 2:
            yaw = float(_zone_field(z, "yaw_rad", 0.0) or 0.0)
            dx, dy = px - zx, py - zy
            cy, sy = math.cos(yaw), math.sin(yaw)
            lx = cy * dx + sy * dy
            ly = -sy * dx + cy * dy
            if abs(lx) <= float(half_xy[0]) and abs(ly) <= float(half_xy[1]):
                return zname
        else:
            rad = float(_zone_field(z, "exclude_radius_m", 0.13) or 0.0)
            if rad > 0.0 and math.hypot(px - zx, py - zy) <= rad:
                return zname
    return None


def _norm_class(name: str) -> str:
    return " ".join(str(name or "").strip().lower().split())


def is_excluded_class(class_name: str, exclude_classes: Sequence[str]) -> bool:
    """Case-insensitive normalized class exclusion check (avoids picking trays)."""
    if not exclude_classes:
        return False
    cn = _norm_class(class_name)
    if not cn:
        return False
    return any(cn == _norm_class(ec) for ec in exclude_classes if _norm_class(ec))


@dataclass
class _TrayCandidate:
    class_name: str
    conf: float
    xy: tuple[float, float]


def _bind_tray_candidates(
    cands: list[_TrayCandidate],
    place_cfg: PlaceConfig,
    *,
    source: str,
) -> list[DropZone]:
    if not cands or not place_cfg.zones:
        return []
    dv = place_cfg.dynamic_vision
    routing_pairs = sorted(
        ((_norm_class(k), str(v)) for k, v in dv.tray_routing.items() if _norm_class(k)),
        key=lambda kv: -len(kv[0]),
    )
    routing_exact = dict(routing_pairs)
    bound: dict[str, _TrayCandidate] = {}
    unrouted: list[_TrayCandidate] = []

    for c in sorted(cands, key=lambda item: -item.conf):
        cn = _norm_class(c.class_name)
        target_name = routing_exact.get(cn)
        if not target_name:
            for rk, zv in routing_pairs:
                if rk in cn:
                    target_name = zv
                    break
        if target_name and target_name in place_cfg.zones:
            if target_name not in bound:
                bound[target_name] = c
        else:
            unrouted.append(c)

    avail_names = [nm for nm in place_cfg.zones if nm not in bound]
    if unrouted and avail_names:
        if len(unrouted) == 1 and place_cfg.default_zone in avail_names:
            bound[place_cfg.default_zone] = unrouted[0]
        elif len(unrouted) >= 2 and "left_tray" in avail_names and "right_tray" in avail_names:
            top2 = sorted(unrouted[:2], key=lambda c: -c.xy[1])
            bound["left_tray"] = top2[0]
            bound["right_tray"] = top2[1]
            rem_c = unrouted[2:]
            rem_z = [nm for nm in avail_names if nm not in ("left_tray", "right_tray")]
            for nm, cand in zip(rem_z, rem_c):
                bound[nm] = cand
        else:
            sorted_c = sorted(unrouted, key=lambda c: -c.xy[1])
            sorted_z = sorted(avail_names, key=lambda nm: -place_cfg.zones[nm].xy_base_m[1])
            for nm, cand in zip(sorted_z, sorted_c):
                bound[nm] = cand

    out: list[DropZone] = []
    for zname, tmpl in place_cfg.zones.items():
        if zname not in bound:
            continue
        cand = bound[zname]
        out.append(DropZone(
            name=tmpl.name,
            xy_base_m=(float(cand.xy[0]), float(cand.xy[1])),
            tray_wall_m=tmpl.tray_wall_m,
            tray_bottom_m=tmpl.tray_bottom_m,
            exclude_radius_m=tmpl.exclude_radius_m,
            exclude_half_xy_m=tmpl.exclude_half_xy_m,
            grid_shape=tmpl.grid_shape,
            slot_spacing_m=tmpl.slot_spacing_m,
            yaw_rad=tmpl.yaw_rad,
            match_keywords=tmpl.match_keywords,
            source=source,
            surface_z_m=tmpl.surface_z_m,
        ))
    return out


def detect_dynamic_trays_from_global(
    yolo_results: Sequence[Any],
    intr: gcb.GlobalIntrinsics,
    T_global2base: np.ndarray,
    *,
    z_plane_m: float,
    place_cfg: PlaceConfig,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
) -> list[DropZone]:
    """Resolve dynamic tray DropZones from global-camera YOLO detections."""
    dv = place_cfg.dynamic_vision
    if not yolo_results or not dv.tray_classes:
        return []
    for _r0 in yolo_results:
        _osh = getattr(_r0, "orig_shape", None)
        if _osh is not None and len(_osh) >= 2:
            intr = gcb.adapt_intrinsics_to_frame(intr, _osh[:2])
            break
    shape = (intr.height, intr.width)
    cands: list[_TrayCandidate] = []
    for res in yolo_results:
        try:
            n = detection_count(res)
        except Exception:
            n = 0
        for i in range(n):
            try:
                cname, conf, bbox = _detection_meta(res, i)
            except Exception:
                continue
            if not is_excluded_class(cname, dv.tray_classes):
                continue
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if float(area) < float(dv.min_area_px):
                continue
            img_shape = tuple(getattr(res, "orig_shape", shape)[:2]) or shape
            res_intr = gcb.adapt_intrinsics_to_frame(intr, img_shape)
            u, v = gcb._det_center_px(res, i, (x1, y1, x2, y2), img_shape, mask_y_quantile=0.5)
            hit = gcb.ray_plane_xy_base(u, v, res_intr, T_global2base, z_plane_m)
            if hit is None:
                continue
            reach = math.hypot(hit[0], hit[1])
            if reach < float(dv.min_reach_m) or reach > float(dv.max_reach_m):
                continue
            if j1_reach_margin_rad(hit, float(j1_limits[0]), float(j1_limits[1])) < float(j1_margin_rad):
                continue
            cands.append(_TrayCandidate(class_name=str(cname), conf=float(conf), xy=(float(hit[0]), float(hit[1]))))
    return _bind_tray_candidates(cands, place_cfg, source="dynamic_global")


def detect_dynamic_trays_from_wrist(
    snap_grasps: Sequence[Any],
    T_cam2base: Optional[np.ndarray],
    *,
    place_cfg: PlaceConfig,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
) -> list[DropZone]:
    """Wrist-camera fallback solver for dynamic tray DropZones."""
    dv = place_cfg.dynamic_vision
    if T_cam2base is None or not snap_grasps or not dv.tray_classes:
        return []
    T = np.asarray(T_cam2base, dtype=np.float64)
    cands: list[_TrayCandidate] = []
    for g in snap_grasps:
        pos = getattr(g, "position", None)
        if pos is None:
            continue
        cname = str(getattr(g, "class_name", ""))
        if not is_excluded_class(cname, dv.tray_classes):
            continue
        bbox = getattr(g, "bbox_xyxy", None)
        if bbox is not None and len(bbox) == 4:
            bw = max(0, int(bbox[2]) - int(bbox[0]))
            bh = max(0, int(bbox[3]) - int(bbox[1]))
            if (bw > 0 or bh > 0) and float(bw * bh) < float(dv.min_area_px):
                continue
        p = T[:3, :3] @ np.asarray(pos, dtype=np.float64) + T[:3, 3]
        xy = (float(p[0]), float(p[1]))
        reach = math.hypot(xy[0], xy[1])
        if reach < float(dv.min_reach_m) or reach > float(dv.max_reach_m):
            continue
        if j1_reach_margin_rad(xy, float(j1_limits[0]), float(j1_limits[1])) < float(j1_margin_rad):
            continue
        cands.append(_TrayCandidate(
            class_name=cname,
            conf=float(getattr(g, "conf", 0.0)),
            xy=xy,
        ))
    return _bind_tray_candidates(cands, place_cfg, source="dynamic_wrist")
