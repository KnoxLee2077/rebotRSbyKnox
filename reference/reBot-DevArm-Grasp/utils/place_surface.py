"""L3 place-surface types, depth-cloud preparation & multi-yaw clearance scoring (20261130-03 T8)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Optional, Sequence

import cv2
import numpy as np
import scipy.ndimage as ndi

try:
    from .base_frame_grasp import (
        _points_m,
        PALM_HOUSING_BACK_X_M,
        PALM_HOUSING_HALF_Y_M,
        PALM_HOUSING_HALF_Z_M,
        flying_pixels,
        predict_pixel,
    )
    from .ik_geometry import FingerGeom
    from .container_place import ContainerPlaceConfig
except ImportError:  # pragma: no cover
    from utils.base_frame_grasp import (
        _points_m,
        PALM_HOUSING_BACK_X_M,
        PALM_HOUSING_HALF_Y_M,
        PALM_HOUSING_HALF_Z_M,
        flying_pixels,
        predict_pixel,
    )
    from utils.ik_geometry import FingerGeom
    from utils.container_place import ContainerPlaceConfig


DEFAULT_TRAY_CLASSES: tuple[str, ...] = (
    "tray",
    "plastic tray",
    "plate",
    "bowl",
    "box",
    "bin",
    "basket",
    "container",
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
    kind: str = "tray"
    container_radius_m: Optional[float] = None
    container_height_m: Optional[float] = None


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
    corridor_native_backend: bool = False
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
    ready_depth_mm: Optional[np.ndarray] = None
    ready_T_cam2base: Optional[np.ndarray] = None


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
    container_enabled: bool = False
    container: ContainerPlaceConfig = field(default_factory=ContainerPlaceConfig)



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


def _surface_yaw_geom_params(
    surf: _PreparedPlaceSurface,
    place_cfg: PlaceConfig,
    *,
    grasp_tilt_deg: Optional[float] = None,
    jaw_width_m: Optional[float] = None,
    object_length_m: Optional[float] = None,
    finger_half_thickness_m: float = 0.008,
) -> dict[str, Any]:
    """Compute yaw-independent footprint, clearance corridor, and kernel radius."""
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

    too_big = (
        int(math.ceil((2.0 * half_len) / res)) >= max(nu, nv)
        or int(math.ceil((2.0 * half_open) / res)) >= max(nu, nv)
    )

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
    return {
        "half_len": half_len,
        "half_open": half_open,
        "finger_u_min": finger_u_min,
        "finger_u_max": finger_u_max,
        "finger_v_rad": finger_v_rad,
        "palm_u_min": palm_u_min,
        "palm_u_max": palm_u_max,
        "palm_v_rad": palm_v_rad,
        "res": res,
        "r_box": r_box,
        "half_res": half_res,
        "too_big": too_big,
    }


def _call_rust_place_yaws(
    surf: _PreparedPlaceSurface,
    strict_masks: np.ndarray,
    soft_masks: np.ndarray,
    *,
    cl: Any,
    preferred_xy_m: Optional[tuple[float, float]],
) -> list[dict[str, Any]]:
    from rust_core import require_rust_core  # noqa: PLC0415

    if preferred_xy_m is not None:
        px, py = float(preferred_xy_m[0]), float(preferred_xy_m[1])
    else:
        px, py = float(surf.center_xy[0]), float(surf.center_xy[1])
    cx0, cy0 = float(surf.center_xy[0]), float(surf.center_xy[1])
    pn = np.asarray(surf.plane_normal, dtype=np.float64)
    return list(require_rust_core().place_evaluate_yaws_batch(
        np.ascontiguousarray(surf.inside),
        np.ascontiguousarray(surf.blocked_strict),
        np.ascontiguousarray(surf.obstacle_only),
        np.ascontiguousarray(surf.H_res_smooth, dtype=np.float64),
        np.ascontiguousarray(surf.XY),
        np.ascontiguousarray(strict_masks, dtype=np.float32),
        np.ascontiguousarray(soft_masks, dtype=np.float32),
        float(cl.flatness_max_range_m),
        (px, py),
        (cx0, cy0),
        (float(pn[0]), float(pn[1]), float(pn[2])),
        float(surf.plane_d),
    ))


def _unpack_yaw_batch_result(
    surf: _PreparedPlaceSurface,
    res_dict: dict[str, Any],
    *,
    yaw_offset_rad: float,
    aligned_primary: bool,
) -> list[PlaceSurfaceCandidate]:
    cands: list[PlaceSurfaceCandidate] = []
    for row, col, sc, ro, zl, vi in zip(
        res_dict["rows"],
        res_dict["cols"],
        res_dict["scores"],
        res_dict["roughs"],
        res_dict["z_locals"],
        res_dict["vis"],
    ):
        ri, ci = int(row), int(col)
        cands.append(PlaceSurfaceCandidate(
            xy_m=(float(surf.XY[ri, ci, 0]), float(surf.XY[ri, ci, 1])),
            score=float(sc),
            flatness_range_m=float(ro),
            yaw_rad=float(yaw_offset_rad),
            aligned_primary=bool(aligned_primary),
            visual_score=float(vi),
            z_surface_local_m=float(zl),
        ))
    return cands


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
    nv, nu = surf.inside.shape
    geom = _surface_yaw_geom_params(
        surf, place_cfg,
        grasp_tilt_deg=grasp_tilt_deg,
        jaw_width_m=jaw_width_m,
        object_length_m=object_length_m,
        finger_half_thickness_m=finger_half_thickness_m,
    )
    if geom["too_big"]:
        return [], True

    r_box = int(geom["r_box"])
    strict_mask, soft_mask = _surface_yaw_masks(
        float(yaw_offset_rad),
        half_len=geom["half_len"], half_open=geom["half_open"],
        finger_u_min=geom["finger_u_min"], finger_u_max=geom["finger_u_max"], finger_v_rad=geom["finger_v_rad"],
        palm_u_min=geom["palm_u_min"], palm_u_max=geom["palm_u_max"], palm_v_rad=geom["palm_v_rad"],
        res=geom["res"], r_box=r_box, half_res=geom["half_res"],
    )

    flat_thr = float(cl.flatness_max_range_m)
    if bool(getattr(cl, "rust_backend", False)):
        batch = _call_rust_place_yaws(
            surf, strict_mask[None, :, :], soft_mask[None, :, :],
            cl=cl, preferred_xy_m=preferred_xy_m,
        )
        return _unpack_yaw_batch_result(
            surf, batch[0],
            yaw_offset_rad=float(yaw_offset_rad),
            aligned_primary=bool(aligned_primary),
        ), False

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
    per_yaw_cands: list[tuple[float, list[PlaceSurfaceCandidate]]] = []
    if bool(getattr(cl, "rust_backend", False)) and yaw_schedule:
        geom = _surface_yaw_geom_params(
            surf, place_cfg,
            grasp_tilt_deg=grasp_tilt_deg,
            jaw_width_m=jaw_width_m,
            object_length_m=object_length_m,
            finger_half_thickness_m=finger_half_thickness_m,
        )
        if geom["too_big"]:
            any_too_big = True
        else:
            strict_masks: list[np.ndarray] = []
            soft_masks: list[np.ndarray] = []
            for deg, _ in yaw_schedule:
                sm, sf = _surface_yaw_masks(
                    math.radians(deg),
                    half_len=geom["half_len"], half_open=geom["half_open"],
                    finger_u_min=geom["finger_u_min"], finger_u_max=geom["finger_u_max"], finger_v_rad=geom["finger_v_rad"],
                    palm_u_min=geom["palm_u_min"], palm_u_max=geom["palm_u_max"], palm_v_rad=geom["palm_v_rad"],
                    res=geom["res"], r_box=geom["r_box"], half_res=geom["half_res"],
                )
                strict_masks.append(sm)
                soft_masks.append(sf)
            batch = _call_rust_place_yaws(
                surf, np.stack(strict_masks), np.stack(soft_masks),
                cl=cl, preferred_xy_m=preferred_xy_m,
            )
            for (deg, is_prim), res_j in zip(yaw_schedule, batch):
                per_yaw_cands.append((
                    deg,
                    _unpack_yaw_batch_result(
                        surf, res_j,
                        yaw_offset_rad=math.radians(deg),
                        aligned_primary=is_prim,
                    ),
                ))
    else:
        for deg, is_prim in yaw_schedule:
            ycands, too_big = _evaluate_surface_yaw(
                surf, yaw_offset_rad=math.radians(deg), aligned_primary=is_prim, place_cfg=place_cfg,
                preferred_xy_m=preferred_xy_m, grasp_tilt_deg=grasp_tilt_deg,
                jaw_width_m=jaw_width_m, object_length_m=object_length_m,
                finger_half_thickness_m=finger_half_thickness_m,
            )
            if too_big:
                any_too_big = True
            per_yaw_cands.append((deg, ycands))

    for deg, ycands in per_yaw_cands:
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
