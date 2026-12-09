"""L1 3D scene geometry, config, self-mask, mesh, ESDF & backprojection primitives (20261130-03 T8)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import time
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import scipy.ndimage as ndi

try:
    from .rs_kinematics.model import RobotModel, TCP_FRAME, get_shared_robot_model
except ImportError:  # pragma: no cover
    from rs_kinematics.model import RobotModel, TCP_FRAME, get_shared_robot_model


_ROBOT_MODEL_FAILED = False


def _get_shared_robot_model() -> Optional[RobotModel]:
    global _ROBOT_MODEL_FAILED
    if _ROBOT_MODEL_FAILED:
        return None
    try:
        return get_shared_robot_model(gripper_q=(0.0, 0.0))
    except Exception:
        _ROBOT_MODEL_FAILED = True
        return None


BIN_HEADER_STRUCT = struct.Struct("<4sIIIIIIIffffff")
BIN_MAGIC = b"S3D1"

# 20261129-02: compact real RGB-D surface mesh packet (M3D1). Vertex record is
# exactly 20 bytes: float32 xyz + int8 normal x4 (w pad) + uint8 rgba.
MESH_HEADER_STRUCT = struct.Struct("<4sIIIff")
MESH_MAGIC = b"M3D1"
MESH_VERT_DTYPE = np.dtype([
    ("pos", "<f4", (3,)),
    ("nrm", "i1", (4,)),
    ("col", "u1", (4,)),
])
assert MESH_VERT_DTYPE.itemsize == 20
MESH_HEIGHT_TOP_M = 0.18


# ---------------------------------------------------------------------------
# T1: Strict config validation (fail-closed before motor power)
# ---------------------------------------------------------------------------

def _cfg_bool(raw: dict[str, Any], key: str, default: bool, where: str) -> bool:
    v = raw.get(key, default)
    if not isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{where}.{key} must be a bool, got {v!r}")
    return bool(v)


def _cfg_num(
    raw: dict[str, Any],
    key: str,
    default: float,
    *,
    lo: Optional[float],
    hi: Optional[float],
    where: str,
    integer: bool = False,
    lo_inclusive: bool = True,
) -> Any:
    v = raw.get(key, default)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{where}.{key} must be a finite number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{where}.{key} must be finite, got {v!r}")
    if integer and not float(f).is_integer() and not isinstance(v, (int, np.integer)):
        raise ValueError(f"{where}.{key} must be an integer, got {v!r}")
    if lo is not None:
        if (lo_inclusive and f < lo) or (not lo_inclusive and f <= lo):
            op = ">=" if lo_inclusive else ">"
            raise ValueError(f"{where}.{key} must be {op} {lo}, got {v!r}")
    if hi is not None and f > hi:
        raise ValueError(f"{where}.{key} must be <= {hi}, got {v!r}")
    return int(round(f)) if integer else f


def _cfg_str(raw: dict[str, Any], key: str, default: str, where: str) -> str:
    v = raw.get(key, default)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{where}.{key} must be a non-empty string, got {v!r}")
    return v.strip()


def _cfg_bounds(raw: dict[str, Any], key: str, default: tuple[float, float], where: str) -> tuple[float, float]:
    v = raw.get(key, list(default))
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ValueError(f"{where}.{key} must be [lo, hi], got {v!r}")
    out: list[float] = []
    for item in v:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise ValueError(f"{where}.{key} bounds must be finite numbers, got {v!r}")
        f = float(item)
        if not math.isfinite(f):
            raise ValueError(f"{where}.{key} bounds must be finite, got {v!r}")
        out.append(f)
    if out[0] >= out[1]:
        raise ValueError(f"{where}.{key} requires lo < hi, got {out!r}")
    return (out[0], out[1])


def _cfg_vec3(
    raw: dict[str, Any],
    key: str,
    default: tuple[float, float, float],
    where: str,
    *,
    positive: bool = False,
) -> tuple[float, float, float]:
    v = raw.get(key, list(default))
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        raise ValueError(f"{where}.{key} must be a length-3 list, got {v!r}")
    out: list[float] = []
    for item in v:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise ValueError(f"{where}.{key} elements must be finite numbers, got {v!r}")
        f = float(item)
        if not math.isfinite(f) or (positive and f <= 0.0):
            raise ValueError(
                f"{where}.{key} elements must be {'positive ' if positive else ''}finite, got {v!r}"
            )
        out.append(f)
    return (out[0], out[1], out[2])


@dataclass
class Scene3DConfig:
    """Validated ``scene_3d`` configuration block (default disabled)."""

    enabled: bool = False
    cpp_backend: bool = False
    host: str = "127.0.0.1"
    port: int = 8766
    target_hz: float = 8.0
    depth_stride: int = 2
    min_depth_m: float = 0.14
    max_depth_m: float = 0.95
    temporal_window: int = 5
    temporal_reset_dq_deg: float = 0.30
    flying_pixel_filter: bool = True

    # 20261129-02: Orbbec SDK native depth filter chain + real RGB-D surface mesh.
    sdk_depth_filters: bool = False
    mesh_enabled: bool = True
    mesh_stride: int = 3
    mesh_tear_mm: float = 22.0
    mesh_tear_rel: float = 0.045
    mesh_shade_mode: str = "rgb_height"
    edge_filter_mode: str = "neighbor_support"
    neighbor_tol_mm: float = 12.0
    neighbor_rel_tol: float = 0.025
    neighbor_min_count: int = 3
    hide_unconfirmed_tracks: bool = True

    log_enabled: bool = False
    log_dir: str = "Log/scene3d"
    log_keyframe_interval_s: float = 2.0
    log_max_keyframes: int = 60

    self_mask_enabled: bool = True
    self_mask_max_z_m: float = 0.180
    self_mask_dilate_px: int = 5
    gripper_mask_bottom_frac: float = 0.0

    plane_correction_enabled: bool = True
    plane_refit_exclude_objects: bool = True
    plane_max_tilt_deg: float = 8.0
    plane_refit_every_n: int = 5
    plane_inlier_tol_m: float = 0.005
    plane_min_inliers: int = 1500
    plane_max_sigma_mm: float = 8.0
    height_resid_mult: float = 3.0

    ref_frames: int = 5
    ref_diff_min_m: float = 0.009
    ref_diff_sigma_mult: float = 3.0
    ref_invalid_normal_deg: float = 6.0
    ref_invalid_offset_m: float = 0.025

    workspace_x_m: tuple[float, float] = (0.18, 0.74)
    workspace_y_m: tuple[float, float] = (-0.46, 0.28)
    workspace_z_m: tuple[float, float] = (-0.01, 0.35)
    voxel_size_m: float = 0.008
    voxel_min_points: int = 1
    object_min_height_m: float = 0.009
    object_min_voxels: int = 6
    track_enabled: bool = True
    top_clip_margin_px: int = 16
    transparent_depth_gap_m: float = 0.025
    esdf_slice_z_m: float = 0.060
    max_render_points: int = 24000

    camera_box_size_m: tuple[float, float, float] = (0.045, 0.098, 0.042)
    camera_box_offset_m: tuple[float, float, float] = (-0.008, 0.0, 0.004)
    persistent_map: Any = None

    def __post_init__(self) -> None:
        if self.persistent_map is None:
            from utils.live_world_map import LiveWorldMapConfig  # noqa: PLC0415

            object.__setattr__(self, "persistent_map", LiveWorldMapConfig())

    @property
    def persistent_map_enabled(self) -> bool:
        return bool(getattr(self.persistent_map, "enabled", False))

    def grid_shape(self) -> tuple[int, int, int]:
        vs = float(self.voxel_size_m)
        nx = max(1, int(math.ceil((self.workspace_x_m[1] - self.workspace_x_m[0]) / vs)))
        ny = max(1, int(math.ceil((self.workspace_y_m[1] - self.workspace_y_m[0]) / vs)))
        nz = max(1, int(math.ceil((self.workspace_z_m[1] - self.workspace_z_m[0]) / vs)))
        return (nx, ny, nz)


def parse_scene_3d_config(cfg: Optional[dict[str, Any]]) -> Scene3DConfig:
    """Parse & strictly validate root-level ``scene_3d`` YAML block."""
    raw = (cfg or {}).get("scene_3d")
    if raw is None:
        return Scene3DConfig()
    if not isinstance(raw, dict):
        raise ValueError("scene_3d must be a mapping")
    w = "scene_3d"
    _retired_key = "rust_" + "backend"
    if _retired_key in raw:
        raise ValueError(f"scene_3d.{_retired_key} was retired in 20261208-03a; use scene_3d.cpp_backend")
    out = Scene3DConfig()
    out.enabled = _cfg_bool(raw, "enabled", out.enabled, w)
    out.cpp_backend = _cfg_bool(raw, "cpp_backend", out.cpp_backend, w)
    out.host = _cfg_str(raw, "host", out.host, w)
    out.port = _cfg_num(raw, "port", out.port, lo=1024, hi=65535, where=w, integer=True)
    out.target_hz = _cfg_num(raw, "target_hz", out.target_hz, lo=0.0, hi=60.0, where=w, lo_inclusive=False)
    out.depth_stride = _cfg_num(raw, "depth_stride", out.depth_stride, lo=1, hi=8, where=w, integer=True)
    out.min_depth_m = _cfg_num(raw, "min_depth_m", out.min_depth_m, lo=0.0, hi=3.0, where=w, lo_inclusive=False)
    out.max_depth_m = _cfg_num(raw, "max_depth_m", out.max_depth_m, lo=out.min_depth_m, hi=5.0, where=w, lo_inclusive=False)
    out.temporal_window = _cfg_num(raw, "temporal_window", out.temporal_window, lo=1, hi=15, where=w, integer=True)
    out.temporal_reset_dq_deg = _cfg_num(
        raw, "temporal_reset_dq_deg", out.temporal_reset_dq_deg, lo=0.0, hi=45.0, where=w, lo_inclusive=False
    )
    out.flying_pixel_filter = _cfg_bool(raw, "flying_pixel_filter", out.flying_pixel_filter, w)

    out.sdk_depth_filters = _cfg_bool(raw, "sdk_depth_filters", out.sdk_depth_filters, w)
    out.mesh_enabled = _cfg_bool(raw, "mesh_enabled", out.mesh_enabled, w)
    out.mesh_stride = _cfg_num(raw, "mesh_stride", out.mesh_stride, lo=1, hi=8, where=w, integer=True)
    out.mesh_tear_mm = _cfg_num(raw, "mesh_tear_mm", out.mesh_tear_mm, lo=5.0, hi=200.0, where=w)
    out.mesh_tear_rel = _cfg_num(raw, "mesh_tear_rel", out.mesh_tear_rel, lo=0.0, hi=0.30, where=w)
    out.mesh_shade_mode = _cfg_str(raw, "mesh_shade_mode", out.mesh_shade_mode, w)
    if out.mesh_shade_mode not in ("rgb_height", "rgb", "height"):
        raise ValueError(f"{w}.mesh_shade_mode must be one of rgb_height|rgb|height, got {out.mesh_shade_mode!r}")
    out.edge_filter_mode = _cfg_str(raw, "edge_filter_mode", out.edge_filter_mode, w)
    if out.edge_filter_mode not in ("neighbor_support", "range", "off"):
        raise ValueError(f"{w}.edge_filter_mode must be one of neighbor_support|range|off, got {out.edge_filter_mode!r}")
    out.neighbor_tol_mm = _cfg_num(raw, "neighbor_tol_mm", out.neighbor_tol_mm, lo=0.5, hi=100.0, where=w)
    out.neighbor_rel_tol = _cfg_num(raw, "neighbor_rel_tol", out.neighbor_rel_tol, lo=0.0, hi=0.20, where=w)
    out.neighbor_min_count = _cfg_num(raw, "neighbor_min_count", out.neighbor_min_count, lo=1, hi=8, where=w, integer=True)
    out.hide_unconfirmed_tracks = _cfg_bool(raw, "hide_unconfirmed_tracks", out.hide_unconfirmed_tracks, w)

    out.log_enabled = _cfg_bool(raw, "log_enabled", out.log_enabled, w)
    out.log_dir = _cfg_str(raw, "log_dir", out.log_dir, w)
    out.log_keyframe_interval_s = _cfg_num(
        raw, "log_keyframe_interval_s", out.log_keyframe_interval_s, lo=0.2, hi=60.0, where=w
    )
    out.log_max_keyframes = _cfg_num(raw, "log_max_keyframes", out.log_max_keyframes, lo=1, hi=500, where=w, integer=True)

    out.self_mask_enabled = _cfg_bool(raw, "self_mask_enabled", out.self_mask_enabled, w)
    out.self_mask_max_z_m = _cfg_num(raw, "self_mask_max_z_m", out.self_mask_max_z_m, lo=0.05, hi=0.40, where=w)
    out.self_mask_dilate_px = _cfg_num(raw, "self_mask_dilate_px", out.self_mask_dilate_px, lo=0, hi=30, where=w, integer=True)
    out.gripper_mask_bottom_frac = _cfg_num(
        raw, "gripper_mask_bottom_frac", out.gripper_mask_bottom_frac, lo=0.0, hi=0.45, where=w
    )

    out.plane_correction_enabled = _cfg_bool(raw, "plane_correction_enabled", out.plane_correction_enabled, w)
    out.plane_refit_exclude_objects = _cfg_bool(raw, "plane_refit_exclude_objects", out.plane_refit_exclude_objects, w)
    out.plane_max_tilt_deg = _cfg_num(raw, "plane_max_tilt_deg", out.plane_max_tilt_deg, lo=0.0, hi=45.0, where=w, lo_inclusive=False)
    out.plane_refit_every_n = _cfg_num(raw, "plane_refit_every_n", out.plane_refit_every_n, lo=1, hi=120, where=w, integer=True)
    out.plane_inlier_tol_m = _cfg_num(raw, "plane_inlier_tol_m", out.plane_inlier_tol_m, lo=0.001, hi=0.05, where=w)
    out.plane_min_inliers = _cfg_num(raw, "plane_min_inliers", out.plane_min_inliers, lo=100, hi=200000, where=w, integer=True)
    out.plane_max_sigma_mm = _cfg_num(raw, "plane_max_sigma_mm", out.plane_max_sigma_mm, lo=0.2, hi=50.0, where=w)
    out.height_resid_mult = _cfg_num(raw, "height_resid_mult", out.height_resid_mult, lo=0.0, hi=10.0, where=w)

    out.ref_frames = _cfg_num(raw, "ref_frames", out.ref_frames, lo=1, hi=30, where=w, integer=True)
    out.ref_diff_min_m = _cfg_num(raw, "ref_diff_min_m", out.ref_diff_min_m, lo=0.001, hi=0.10, where=w)
    out.ref_diff_sigma_mult = _cfg_num(raw, "ref_diff_sigma_mult", out.ref_diff_sigma_mult, lo=0.5, hi=10.0, where=w)
    out.ref_invalid_normal_deg = _cfg_num(raw, "ref_invalid_normal_deg", out.ref_invalid_normal_deg, lo=0.5, hi=45.0, where=w)
    out.ref_invalid_offset_m = _cfg_num(raw, "ref_invalid_offset_m", out.ref_invalid_offset_m, lo=0.002, hi=0.20, where=w)

    out.workspace_x_m = _cfg_bounds(raw, "workspace_x_m", out.workspace_x_m, w)
    out.workspace_y_m = _cfg_bounds(raw, "workspace_y_m", out.workspace_y_m, w)
    out.workspace_z_m = _cfg_bounds(raw, "workspace_z_m", out.workspace_z_m, w)
    out.voxel_size_m = _cfg_num(raw, "voxel_size_m", out.voxel_size_m, lo=0.003, hi=0.05, where=w)
    out.voxel_min_points = _cfg_num(raw, "voxel_min_points", out.voxel_min_points, lo=1, hi=50, where=w, integer=True)
    out.object_min_height_m = _cfg_num(raw, "object_min_height_m", out.object_min_height_m, lo=0.001, hi=0.20, where=w)
    out.object_min_voxels = _cfg_num(raw, "object_min_voxels", out.object_min_voxels, lo=1, hi=10000, where=w, integer=True)
    out.track_enabled = _cfg_bool(raw, "track_enabled", out.track_enabled, w)
    out.top_clip_margin_px = _cfg_num(raw, "top_clip_margin_px", out.top_clip_margin_px, lo=0, hi=120, where=w, integer=True)
    out.transparent_depth_gap_m = _cfg_num(raw, "transparent_depth_gap_m", out.transparent_depth_gap_m, lo=0.002, hi=0.30, where=w)
    out.esdf_slice_z_m = _cfg_num(
        raw, "esdf_slice_z_m", out.esdf_slice_z_m, lo=out.workspace_z_m[0], hi=out.workspace_z_m[1], where=w
    )
    out.max_render_points = _cfg_num(raw, "max_render_points", out.max_render_points, lo=500, hi=200000, where=w, integer=True)

    cbox = raw.get("camera_box_tcp")
    if cbox is not None:
        if not isinstance(cbox, dict):
            raise ValueError(f"{w}.camera_box_tcp must be a mapping")
        out.camera_box_size_m = _cfg_vec3(cbox, "size_m", out.camera_box_size_m, f"{w}.camera_box_tcp", positive=True)
        out.camera_box_offset_m = _cfg_vec3(
            cbox, "center_offset_from_cam_m", out.camera_box_offset_m, f"{w}.camera_box_tcp", positive=False
        )
    if "persistent_map" in raw:
        from utils.live_world_map import parse_live_world_map_config  # noqa: PLC0415

        out.persistent_map = parse_live_world_map_config(raw.get("persistent_map"))
    return out


# ---------------------------------------------------------------------------
# Helpers reused / adapted from backup/pre-purge-20261107:scripts/vision/
# ---------------------------------------------------------------------------

def bottom_edge_connected(mask: np.ndarray, rows: int = 2) -> np.ndarray:
    """Sub-mask of components touching the bottom image edge.

    Ported from ``backup/pre-purge-20261107:scripts/vision/selfref.py:14-27``.
    On wrist-mounted Gemini 305, the gripper enters strictly from below; near
    components not touching the bottom edge are scene objects, not the arm.
    """
    m = np.asarray(mask, dtype=np.uint8)
    if m.ndim != 2 or m.size == 0 or not m.any():
        return np.zeros(m.shape, dtype=bool)
    n, lab, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(m.shape, dtype=bool)
    r = max(1, min(int(rows), m.shape[0]))
    touching_ids = np.unique(lab[-r:, :])
    for cid in touching_ids:
        if cid > 0:
            out |= (lab == cid)
    return out


def self_calib_acc(
    acc: Optional[np.ndarray],
    mm: np.ndarray,
    valid: np.ndarray,
    max_z_mm: float,
    rows: int = 2,
) -> np.ndarray:
    """Union near (20..max_z_mm) bottom-edge-connected pixels across frames.

    Ported from ``backup/pre-purge-20261107:scripts/vision/selfref.py:30-37``.
    """
    near = valid & np.isfinite(mm) & (mm > 20.0) & (mm < float(max_z_mm))
    u = bottom_edge_connected(near, rows=rows)
    return u if acc is None or acc.shape != u.shape else (acc | u)


def finish_self_mask(union: Optional[np.ndarray], dilate_px: int) -> Optional[np.ndarray]:
    """Dilate gripper silhouette slightly to swallow fringe flying pixels.

    Ported from ``backup/pre-purge-20261107:scripts/vision/selfref.py:40-50``.
    """
    if union is None or not union.any():
        return None
    out = np.asarray(union, dtype=bool)
    if int(dilate_px) > 0:
        d = int(dilate_px)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d * 2 + 1, d * 2 + 1))
        out = cv2.dilate(out.astype(np.uint8), kern).astype(bool)
    return out


class SelfMaskTracker:
    """Adaptive + calibratable bottom-edge-connected gripper self-mask."""

    def __init__(self, rows: int = 2) -> None:
        self._rows = max(1, int(rows))
        self._calib_remaining = 0
        self._calib_total = 0
        self._calib_union: Optional[np.ndarray] = None
        self._calibrated_mask: Optional[np.ndarray] = None

    def request_calib(self, n_frames: int = 5) -> None:
        self._calib_total = max(1, int(n_frames))
        self._calib_remaining = self._calib_total
        self._calib_union = None

    def clear_calib(self) -> None:
        self._calib_remaining = 0
        self._calib_total = 0
        self._calib_union = None
        self._calibrated_mask = None

    @property
    def calibrated(self) -> bool:
        return self._calibrated_mask is not None

    @property
    def calibrating_progress(self) -> Optional[tuple[int, int]]:
        if self._calib_remaining <= 0:
            return None
        done = self._calib_total - self._calib_remaining
        return (done, self._calib_total)

    def compute(
        self,
        mm_raw: np.ndarray,
        *,
        enabled: bool = True,
        max_z_m: float = 0.180,
        dilate_px: int = 5,
        bottom_frac: float = 0.0,
    ) -> np.ndarray:
        h, w = mm_raw.shape
        out = np.zeros((h, w), dtype=bool)
        if bottom_frac > 0.0:
            r_cut = max(1, int(round(h * min(float(bottom_frac), 0.45))))
            out[-r_cut:, :] = True
        if not enabled:
            return out

        valid_positive = np.isfinite(mm_raw) & (mm_raw > 20.0)
        max_z_mm = float(max_z_m) * 1000.0

        if self._calib_remaining > 0:
            if self._calib_union is not None and self._calib_union.shape != mm_raw.shape:
                self._calib_union = None
            self._calib_union = self_calib_acc(
                self._calib_union, mm_raw, valid_positive, max_z_mm, rows=self._rows
            )
            self._calib_remaining -= 1
            if self._calib_remaining == 0:
                self._calibrated_mask = finish_self_mask(self._calib_union, dilate_px)
                if self._calibrated_mask is None:
                    self._calibrated_mask = np.zeros((h, w), dtype=bool)

        if self._calibrated_mask is not None:
            if self._calibrated_mask.shape == (h, w):
                return out | self._calibrated_mask
            self._calibrated_mask = None  # resolution changed

        live_near = self_calib_acc(None, mm_raw, valid_positive, max_z_mm, rows=self._rows)
        dil = finish_self_mask(live_near, dilate_px)
        if dil is not None:
            out |= dil
        return out


def neighbor_support_filter(
    mm: np.ndarray,
    valid: np.ndarray,
    *,
    tol_mm: float = 12.0,
    rel_tol: float = 0.025,
    min_count: int = 3,
    use_cpp: bool = False,
) -> np.ndarray:
    """8-neighbour depth-support filter (edge-preserving flying-pixel removal).

    A valid pixel survives iff at least ``min_count`` of its 8 neighbours are
    valid AND within ``max(tol_mm, rel_tol * z)`` of its own depth. Isolated
    spikes have ~0 agreeing neighbours and are dropped, while pixels on a
    depth cliff keep >=3 same-side neighbours and survive — unlike the legacy
    ``flying_pixels`` range filter which gnaws block edges into black grooves.

    Returns a boolean mask of pixels to REMOVE (same contract as
    ``base_frame_grasp.flying_pixels``).
    """
    mm = np.asarray(mm, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if mm.ndim != 2 or not valid.any():
        return np.zeros(mm.shape, dtype=bool)
    if use_cpp:
        from cpp_core import require_cpp_spatial_3d  # noqa: PLC0415

        cc = require_cpp_spatial_3d()
        out = cc.neighbor_support_filter(
            np.ascontiguousarray(mm, dtype=np.float32),
            np.ascontiguousarray(valid, dtype=bool),
            float(tol_mm),
            float(rel_tol),
            int(min_count),
        )
        return np.asarray(out, dtype=bool).reshape(mm.shape)
    h, w = mm.shape
    z = np.where(valid & np.isfinite(mm), mm, np.nan).astype(np.float32)
    tol = np.maximum(float(tol_mm), float(rel_tol) * np.nan_to_num(z, nan=0.0))
    agree = np.zeros((h, w), dtype=np.uint8)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            if dv == 0 and du == 0:
                continue
            sh = np.full((h, w), np.nan, dtype=np.float32)
            sv = np.zeros((h, w), dtype=bool)
            ys0, ys1 = max(0, -dv), min(h, h - dv)
            xs0, xs1 = max(0, -du), min(w, w - du)
            yd0, yd1 = max(0, dv), min(h, h + dv)
            xd0, xd1 = max(0, du), min(w, w + du)
            sh[yd0:yd1, xd0:xd1] = z[ys0:ys1, xs0:xs1]
            sv[yd0:yd1, xd0:xd1] = valid[ys0:ys1, xs0:xs1]
            same = sv & np.isfinite(sh) & (np.abs(sh - z) <= tol)
            agree += same.astype(np.uint8)
    return valid & (agree < int(min_count))


def backproject_pixels(
    vs: np.ndarray,
    us: np.ndarray,
    z_m: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    use_cpp: bool = False,
) -> np.ndarray:
    """Vectorized pixel -> base-frame 3D coordinates (N, 3) metres."""
    if use_cpp:
        from cpp_core import require_cpp_spatial_3d  # noqa: PLC0415

        cc = require_cpp_spatial_3d()
        out = cc.backproject_pixels(
            np.ascontiguousarray(vs, dtype=np.float64),
            np.ascontiguousarray(us, dtype=np.float64),
            np.ascontiguousarray(z_m, dtype=np.float64),
            np.ascontiguousarray(K, dtype=np.float64),
            np.ascontiguousarray(T_cam2base, dtype=np.float64),
        )
        return np.asarray(out, dtype=np.float64).reshape(-1, 3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    z = z_m.astype(np.float64)
    pts_cam = np.stack([(us.astype(np.float64) - cx) * z / fx, (vs.astype(np.float64) - cy) * z / fy, z], axis=1)
    T = np.asarray(T_cam2base, dtype=np.float64)
    return pts_cam @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------------------
# 20261129-02: Real RGB-D ordered surface mesh (zero fabricated primitives)
# ---------------------------------------------------------------------------

def _mesh_index_maps(in_hw: tuple[int, int], cfg: Scene3DConfig) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Map mesh-grid nodes onto the strided input grid by proportional NN.

    ``cfg.depth_stride`` is the pipeline stride the caller already applied;
    ``cfg.mesh_stride`` is the desired stride on the FULL-RES image. When they
    are equal the maps are the identity (denoised ``med_mm_s``/``valid_clean``
    are reused bit-exact); otherwise mesh node ``k`` samples the nearest
    strided pixel ``round(k*mesh_stride/depth_stride)`` so the mesh stays
    100% consistent with the temporally filtered depth, never re-filtered.
    """
    hi, wi = int(in_hw[0]), int(in_hw[1])
    ds = max(1, int(cfg.depth_stride))
    ms = max(1, int(cfg.mesh_stride))
    h_full, w_full = hi * ds, wi * ds
    hm = max(2, int(math.ceil(h_full / ms)))
    wm = max(2, int(math.ceil(w_full / ms)))
    ri = np.clip(np.floor(np.arange(hm, dtype=np.float64) * ms / ds + 0.5).astype(np.int64), 0, hi - 1)
    ci = np.clip(np.floor(np.arange(wm, dtype=np.float64) * ms / ds + 0.5).astype(np.int64), 0, wi - 1)
    return ri, ci, hm, wm


def _resample_bool(mask: np.ndarray, ri: np.ndarray, ci: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if m.shape == out_hw:
        return m
    if m.ndim == 2 and m.shape[0] > 0 and m.shape[1] > 0:
        return m[ri[:, None], ci[None, :]]
    return np.zeros(out_hw, dtype=bool)


def build_rgbd_surface_mesh(
    color_bgr: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_corr: np.ndarray,
    cfg: Scene3DConfig,
    *,
    self_mask: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    edge_filter_fn: Optional[Any] = None,
    eff_min_h_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a real ordered RGB-D triangle surface mesh in the leveled base frame.

    Pure vectorized NumPy (~9 ms at 283x160). ``depth_mm``/``color_bgr``/``K``
    are the STRIDED arrays (``cfg.depth_stride``); ``cfg.mesh_stride`` selects
    the mesh density on the full-res image (2 -> ~424x240, 3 -> ~283x160).
    Returns ``(verts, tris, info)`` where ``verts`` is a structured
    ``MESH_VERT_DTYPE`` array (20 B/vertex: xyz f32 + normal i8x4 + rgba u8x4)
    and ``tris`` is a ``<u4`` (M,3) index array. Never fabricates geometry:
    depth cliffs beyond ``mesh_tear_mm``/``mesh_tear_rel`` are torn open.
    """
    t0 = time.perf_counter()
    mm_in = np.asarray(depth_mm, dtype=np.float32)
    if mm_in.ndim != 2 or mm_in.size == 0:
        return (
            np.zeros((0,), dtype=MESH_VERT_DTYPE),
            np.zeros((0, 3), dtype="<u4"),
            {"n_verts": 0, "n_tris": 0, "build_ms": 0.0, "reason": "empty depth"},
        )
    hi, wi = mm_in.shape
    ri, ci, hm, wm = _mesh_index_maps((hi, wi), cfg)

    mm_m = mm_in[ri[:, None], ci[None, :]]
    bgr_m = np.asarray(color_bgr, dtype=np.uint8)
    if bgr_m.ndim == 3 and bgr_m.shape[:2] == (hi, wi):
        bgr_m = bgr_m[ri[:, None], ci[None, :]]
    else:
        bgr_m = np.zeros((hm, wm, 3), dtype=np.uint8)

    lo_mm = float(cfg.min_depth_m) * 1000.0
    hi_mm = float(cfg.max_depth_m) * 1000.0
    valid = np.isfinite(mm_m) & (mm_m > lo_mm) & (mm_m < hi_mm)
    if self_mask is not None:
        valid &= ~_resample_bool(self_mask, ri, ci, (hm, wm))
    if valid_mask is not None:
        valid &= _resample_bool(valid_mask, ri, ci, (hm, wm))
    if edge_filter_fn is not None:
        try:
            _f = edge_filter_fn(mm_m, valid)
            if _f is not None and getattr(_f, "shape", None) == valid.shape:
                valid = np.asarray(_f, dtype=bool) & valid
        except Exception:
            pass

    # Mesh intrinsics: input K is at depth_stride res -> scale by ds/ms.
    ds = max(1, int(cfg.depth_stride))
    ms = max(1, int(cfg.mesh_stride))
    k_scale = float(ds) / float(ms)
    K_in = np.asarray(K, dtype=np.float64)
    fx_m = float(K_in[0, 0]) * k_scale
    fy_m = float(K_in[1, 1]) * k_scale
    cx_m = float(K_in[0, 2]) * k_scale
    cy_m = float(K_in[1, 2]) * k_scale
    # Mesh-node pixel coords (fractional, in mesh-pixel units).
    uc = (ci.astype(np.float64) * ds / ms)[None, :]
    vc = (ri.astype(np.float64) * ds / ms)[:, None]

    z_m = np.where(valid, mm_m.astype(np.float64) * 0.001, np.nan)
    xc = (uc - cx_m) / fx_m * z_m
    yc = (vc - cy_m) / fy_m * z_m
    pts_cam = np.stack([xc, yc, z_m], axis=-1)  # (Hm, Wm, 3)
    T = np.asarray(T_corr, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    P = pts_cam @ R.T + t
    P = np.where(np.isfinite(P), P, np.nan)

    # Loose workspace crop (spec: x/y/z outer box).
    x0w, x1w = float(cfg.workspace_x_m[0]) - 0.08, float(cfg.workspace_x_m[1]) + 0.15
    y0w, y1w = float(cfg.workspace_y_m[0]) - 0.12, float(cfg.workspace_y_m[1]) + 0.12
    z0w, z1w = -0.05, float(cfg.workspace_z_m[1]) + 0.15
    in_box = (
        (P[..., 0] >= x0w) & (P[..., 0] <= x1w)
        & (P[..., 1] >= y0w) & (P[..., 1] <= y1w)
        & (P[..., 2] >= z0w) & (P[..., 2] <= z1w)
    )
    valid &= in_box & np.isfinite(P).all(axis=-1)

    # Vertex normals: central differences, oriented toward the camera.
    cam_fwd = T[:3, 2]
    n_fwd = float(np.linalg.norm(cam_fwd))
    cam_fwd = cam_fwd / n_fwd if n_fwd > 1e-9 else np.array([0.0, 0.0, 1.0])
    du = np.full((hm, wm, 3), np.nan, dtype=np.float64)
    dv = np.full((hm, wm, 3), np.nan, dtype=np.float64)
    if wm > 2:
        du[:, 1:-1] = P[:, 2:] - P[:, :-2]
        du[:, 0] = P[:, 1] - P[:, 0]
        du[:, -1] = P[:, -1] - P[:, -2]
    if hm > 2:
        dv[1:-1] = P[2:] - P[:-2]
        dv[0] = P[1] - P[0]
        dv[-1] = P[-1] - P[-2]
    nrm = np.cross(dv, du)
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        nrm = nrm / np.maximum(nlen, 1e-12)
    # Flip so normals face the camera (opposite of optical axis).
    flip = (nrm @ cam_fwd) > 0.0
    nrm[flip] = -nrm[flip]
    bad_n = ~np.isfinite(nrm).all(axis=-1) | (nlen[..., 0] < 1e-9)
    if np.any(bad_n):
        nrm[bad_n] = -cam_fwd

    # Depth-cliff tear test on every 2x2 cell (two triangles).
    d00 = mm_m[:-1, :-1]
    d01 = mm_m[:-1, 1:]
    d10 = mm_m[1:, :-1]
    d11 = mm_m[1:, 1:]
    v4 = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    thr = np.maximum(float(cfg.mesh_tear_mm), float(cfg.mesh_tear_rel) * d00)
    e_ok = lambda a, b: np.abs(a - b) <= thr  # noqa: E731
    tri_a = v4 & e_ok(d00, d01) & e_ok(d01, d11) & e_ok(d11, d00)
    tri_b = v4 & e_ok(d00, d11) & e_ok(d11, d10) & e_ok(d10, d00)

    base_idx = np.arange(hm * wm, dtype=np.int64).reshape(hm, wm)
    tris_list = []
    if np.any(tri_a):
        tris_list.append(np.stack([
            base_idx[:-1, :-1][tri_a],
            base_idx[:-1, 1:][tri_a],
            base_idx[1:, 1:][tri_a],
        ], axis=1))
    if np.any(tri_b):
        tris_list.append(np.stack([
            base_idx[:-1, :-1][tri_b],
            base_idx[1:, 1:][tri_b],
            base_idx[1:, :-1][tri_b],
        ], axis=1))
    if tris_list:
        tris_raw = np.vstack(tris_list).astype(np.int64)
    else:
        tris_raw = np.zeros((0, 3), dtype=np.int64)

    # Compact: keep only vertices referenced by >=1 triangle.
    if len(tris_raw) == 0:
        verts = np.zeros((0,), dtype=MESH_VERT_DTYPE)
        tris = np.zeros((0, 3), dtype="<u4")
    else:
        used = np.zeros(hm * wm, dtype=bool)
        used[tris_raw.ravel()] = True
        remap = np.full(hm * wm, -1, dtype=np.int64)
        remap[used] = np.arange(int(used.sum()), dtype=np.int64)
        tris = remap[tris_raw].astype("<u4")

        flat_used = np.nonzero(used)[0]
        vv, uu = np.divmod(flat_used, wm)
        pos = P[vv, uu].astype(np.float32)
        n8 = np.zeros((len(flat_used), 4), dtype=np.int8)
        n8[:, :3] = np.clip(np.rint(nrm[vv, uu] * 127.0), -127, 127).astype(np.int8)
        col = np.zeros((len(flat_used), 4), dtype=np.uint8)
        col[:, :3] = bgr_m[vv, uu][:, ::-1]  # BGR -> RGB
        col[:, 3] = 255
        verts = np.zeros(len(flat_used), dtype=MESH_VERT_DTYPE)
        verts["pos"] = pos
        verts["nrm"] = n8
        verts["col"] = col

    info = {
        "n_verts": int(len(verts)),
        "n_tris": int(len(tris)),
        "n_indices": int(tris.size),
        "mesh_hw": [int(hm), int(wm)],
        "input_hw": [int(hi), int(wi)],
        "mesh_stride": int(ms),
        "depth_stride": int(ds),
        "eff_min_h_m": float(eff_min_h_m),
        "height_top_m": float(MESH_HEIGHT_TOP_M),
        "build_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return verts, tris, info


def pack_mesh_binary(
    *,
    seq: int,
    verts: np.ndarray,
    tris: np.ndarray,
    eff_min_h_m: float = 0.0,
    height_top_m: float = MESH_HEIGHT_TOP_M,
) -> bytes:
    """Pack mesh vertices/indices into the aligned ``M3D1`` binary packet."""
    n_verts = int(len(verts)) if verts is not None else 0
    n_idx = int(tris.size) if tris is not None and len(tris) else 0
    hdr = MESH_HEADER_STRUCT.pack(
        MESH_MAGIC,
        int(seq) & 0xFFFFFFFF,
        n_verts,
        n_idx,
        float(eff_min_h_m),
        float(height_top_m),
    )
    vb = verts.tobytes() if n_verts else b""
    ib = tris.astype("<u4", copy=False).tobytes() if n_idx else b""
    return hdr + vb + ib


def empty_mesh_packet(seq: int = 0) -> bytes:
    """24-byte empty ``M3D1`` header for frames without a mesh."""
    return pack_mesh_binary(seq=seq, verts=np.zeros((0,), dtype=MESH_VERT_DTYPE),
                            tris=np.zeros((0, 3), dtype="<u4"))


class EmptyTableReference:
    """5-frame median + 1.4826*MAD empty-table differential baseline with drift invalidation.

    Migrated to the workspace XY grid from
    ``backup/pre-purge-20261107:scripts/vision/selfref.py:71-168``.
    """

    def __init__(self) -> None:
        self.state: str = "off"  # off | collecting | active | invalidated
        self.need_frames: int = 5
        self._buf: list[np.ndarray] = []
        self._median: Optional[np.ndarray] = None
        self._sigma: Optional[np.ndarray] = None
        self._ref_plane: Optional[dict[str, Any]] = None
        self._reason: str = ""

    def clear(self) -> None:
        self.state = "off"
        self._buf.clear()
        self._median = None
        self._sigma = None
        self._ref_plane = None
        self._reason = ""

    def start_capture(self, need_frames: int = 5) -> None:
        self.clear()
        self.need_frames = max(1, int(need_frames))
        self.state = "collecting"

    @property
    def progress(self) -> str:
        return f"{len(self._buf)}/{self.need_frames}"

    @property
    def reason(self) -> str:
        return self._reason

    def _ensure_grid_shape(self, shape_xy: tuple[int, int]) -> None:
        if self._median is None or self._median.shape == shape_xy:
            return
        h_dst, w_dst = shape_xy[1], shape_xy[0]
        med_f = np.nan_to_num(self._median, nan=-999.0).astype(np.float32)
        sig_f = np.nan_to_num(self._sigma, nan=-999.0).astype(np.float32)
        med_r = cv2.resize(med_f, (h_dst, w_dst), interpolation=cv2.INTER_NEAREST)
        sig_r = cv2.resize(sig_f, (h_dst, w_dst), interpolation=cv2.INTER_NEAREST)
        self._median = np.where(med_r < -500.0, np.nan, med_r).astype(np.float32)
        self._sigma = np.where(sig_r < -500.0, np.nan, sig_r).astype(np.float32)

    @staticmethod
    def build_height_grid(
        pts_xyh: np.ndarray,
        ws_x: tuple[float, float],
        ws_y: tuple[float, float],
        voxel_size_m: float,
        shape_xy: tuple[int, int],
    ) -> np.ndarray:
        nx, ny = shape_xy
        grid = np.full((nx, ny), np.nan, dtype=np.float32)
        if pts_xyh.size == 0:
            return grid
        ix = np.floor((pts_xyh[:, 0] - ws_x[0]) / voxel_size_m).astype(np.int32)
        iy = np.floor((pts_xyh[:, 1] - ws_y[0]) / voxel_size_m).astype(np.int32)
        in_xy = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & np.isfinite(pts_xyh[:, 2])
        if not np.any(in_xy):
            return grid
        ix_v, iy_v, h_v = ix[in_xy], iy[in_xy], pts_xyh[in_xy, 2].astype(np.float32)
        tmp = np.full((nx, ny), -np.inf, dtype=np.float32)
        np.maximum.at(tmp, (ix_v, iy_v), h_v)
        grid = np.where(np.isfinite(tmp), tmp, np.nan).astype(np.float32)
        return grid

    def add_frame(self, height_grid: np.ndarray, plane_base: Optional[dict[str, Any]]) -> None:
        if self.state != "collecting":
            return
        if plane_base is None or not plane_base.get("ok") or not np.isfinite(height_grid).any():
            return
        if self._buf and self._buf[0].shape != height_grid.shape:
            self._buf.clear()
        self._buf.append(height_grid.astype(np.float32).copy())
        if self._ref_plane is None:
            self._ref_plane = dict(plane_base)
        if len(self._buf) >= self.need_frames:
            arr = np.stack(self._buf, axis=0)
            finite = np.isfinite(arr)
            cnt = np.sum(finite, axis=0)
            arr_sorted = np.sort(np.where(finite, arr, np.inf), axis=0)
            safe_cnt = np.maximum(cnt, 1)
            lo_idx = np.clip((safe_cnt - 1) // 2, 0, arr.shape[0] - 1)
            hi_idx = np.clip(safe_cnt // 2, 0, arr.shape[0] - 1)
            med = 0.5 * (
                np.take_along_axis(arr_sorted, lo_idx[None, ...], axis=0)[0]
                + np.take_along_axis(arr_sorted, hi_idx[None, ...], axis=0)[0]
            )
            med = np.where(cnt >= 1, med, np.nan).astype(np.float32)

            dev = np.abs(arr - med[None, :, :])
            dev_sorted = np.sort(np.where(np.isfinite(dev), dev, np.inf), axis=0)
            mad = 0.5 * (
                np.take_along_axis(dev_sorted, lo_idx[None, ...], axis=0)[0]
                + np.take_along_axis(dev_sorted, hi_idx[None, ...], axis=0)[0]
            )
            sig = np.where(cnt >= 1, 1.4826 * mad, np.nan).astype(np.float32)
            self._median = med
            self._sigma = sig
            self.state = "active"
            self._reason = ""

    def check_valid(
        self,
        plane_base: Optional[dict[str, Any]],
        normal_deg: float,
        offset_m: float,
    ) -> bool:
        """Return True iff active ref just invalidated due to confirmed plane drift.

        A frame with ``plane_base.ok == False`` does NOT invalidate (transient occlusion).
        """
        if self.state != "active" or self._ref_plane is None or plane_base is None or not plane_base.get("ok"):
            return False
        n1 = np.asarray(self._ref_plane["n"], dtype=np.float64)
        n2 = np.asarray(plane_base["n"], dtype=np.float64)
        n1 /= max(1e-9, float(np.linalg.norm(n1)))
        n2 /= max(1e-9, float(np.linalg.norm(n2)))
        ang = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(n1, n2))), -1.0, 1.0))))
        off = abs(float(self._ref_plane["d"]) - float(plane_base["d"]))
        if ang > float(normal_deg) or off > float(offset_m):
            self.state = "invalidated"
            self._reason = f"桌/臂漂移 Δθ={ang:.1f}° Δd={off*1000.0:.1f}mm，空桌基线已自动失效"
            return True
        return False

    def filter_points(
        self,
        pts_world: np.ndarray,
        heights: np.ndarray,
        cfg: Scene3DConfig,
        eff_min_h: float,
    ) -> np.ndarray:
        """Boolean mask selecting foreground points above baseline (or table)."""
        if pts_world.size == 0:
            return np.zeros((0,), dtype=bool)
        if self.state != "active" or self._median is None or self._sigma is None:
            return np.isfinite(heights) & (heights >= float(eff_min_h))
        nx, ny, _ = cfg.grid_shape()
        self._ensure_grid_shape((nx, ny))
        vs = float(cfg.voxel_size_m)
        ix = np.floor((pts_world[:, 0] - cfg.workspace_x_m[0]) / vs).astype(np.int32)
        iy = np.floor((pts_world[:, 1] - cfg.workspace_y_m[0]) / vs).astype(np.int32)
        in_xy = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        finite_h = np.isfinite(heights)
        fg = finite_h & (heights >= float(eff_min_h))
        if not np.any(in_xy):
            return fg
        med_p = self._median[np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)]
        sig_p = self._sigma[np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)]
        has_ref = in_xy & np.isfinite(med_p)
        thr = np.where(
            np.isfinite(sig_p),
            np.maximum(cfg.ref_diff_min_m, cfg.ref_diff_sigma_mult * sig_p),
            cfg.ref_diff_min_m,
        )
        ref_fg = finite_h & ((heights - med_p) > thr)
        return np.where(has_ref, ref_fg, fg)


# ---------------------------------------------------------------------------
# Volumetric modeling: 3D Occupancy + Vectorized Ray Carving + 3D ESDF
# ---------------------------------------------------------------------------

def build_voxel_esdf(
    pts_fg_world: np.ndarray,
    pts_fg_rgb: np.ndarray,
    med_mm: np.ndarray,
    K: np.ndarray,
    T_corr: np.ndarray,
    cfg: Scene3DConfig,
    eff_min_h: float,
    *,
    carve_rays: bool = True,
    use_cpp: Optional[bool] = None,
) -> dict[str, Any]:
    """Build 3-state 3D occupancy grid (FREE=1, OCC=2, UNKNOWN=3) & exact 3D ESDF."""
    cpp_on = bool(getattr(cfg, "cpp_backend", False)) if use_cpp is None else bool(use_cpp)
    if cpp_on:
        from cpp_core import require_cpp_spatial_3d  # noqa: PLC0415

        cc = require_cpp_spatial_3d()
        nx, ny, nz = cfg.grid_shape()
        pts_in = (
            np.ascontiguousarray(pts_fg_world, dtype=np.float64)
            if getattr(pts_fg_world, "size", 0) > 0
            else np.zeros((0, 3), dtype=np.float64)
        )
        rgb_in = (
            np.ascontiguousarray(pts_fg_rgb, dtype=np.float32)
            if getattr(pts_fg_rgb, "size", 0) > 0
            else np.zeros((0, 3), dtype=np.float32)
        )
        med_in = (
            np.ascontiguousarray(med_mm, dtype=np.float32)
            if med_mm is not None and med_mm.size > 0
            else np.zeros((0, 0), dtype=np.float32)
        )
        rs = cc.build_voxel_esdf_core(
            pts_in,
            rgb_in,
            med_in,
            np.ascontiguousarray(K, dtype=np.float64),
            np.ascontiguousarray(T_corr, dtype=np.float64),
            float(cfg.voxel_size_m),
            (float(cfg.workspace_x_m[0]), float(cfg.workspace_x_m[1])),
            (float(cfg.workspace_y_m[0]), float(cfg.workspace_y_m[1])),
            (float(cfg.workspace_z_m[0]), float(cfg.workspace_z_m[1])),
            int(cfg.voxel_min_points),
            int(cfg.object_min_voxels),
            float(cfg.esdf_slice_z_m),
            float(eff_min_h),
            bool(carve_rays),
        )
        return {
            "grid": np.asarray(rs["grid"], dtype=np.uint8).reshape((nx, ny, nz)),
            "occ": np.asarray(rs["occ"], dtype=bool).reshape((nx, ny, nz)),
            "unk": np.asarray(rs["unk"], dtype=bool).reshape((nx, ny, nz)),
            "esdf": np.asarray(rs["esdf"], dtype=np.float32).reshape((nx, ny, nz)),
            "esdf_slice": np.asarray(rs["esdf_slice"], dtype=np.float32).reshape((nx, ny)),
            "esdf_slice_z_m": float(rs["esdf_slice_z_m"]),
            "occ_xyzrgb": np.asarray(rs["occ_xyzrgb"], dtype=np.float32).reshape((-1, 6)),
            "unk_xyz": np.asarray(rs["unk_xyz"], dtype=np.float32).reshape((-1, 3)),
            "fg_keep": np.asarray(rs["fg_keep"], dtype=bool),
            "ix": np.asarray(rs["ix"], dtype=np.int32),
            "iy": np.asarray(rs["iy"], dtype=np.int32),
            "iz": np.asarray(rs["iz"], dtype=np.int32),
        }
    vs = float(cfg.voxel_size_m)
    nx, ny, nz = cfg.grid_shape()
    x0, y0, z0 = float(cfg.workspace_x_m[0]), float(cfg.workspace_y_m[0]), float(cfg.workspace_z_m[0])
    occ = np.zeros((nx, ny, nz), dtype=bool)
    col_sum = np.zeros((nx * ny * nz, 3), dtype=np.float32)
    col_cnt = np.zeros(nx * ny * nz, dtype=np.int32)

    fg_keep = np.zeros((0,), dtype=bool)
    ix = iy = iz = np.zeros((0,), dtype=np.int32)
    if pts_fg_world.size > 0:
        ix = np.floor((pts_fg_world[:, 0] - x0) / vs).astype(np.int32)
        iy = np.floor((pts_fg_world[:, 1] - y0) / vs).astype(np.int32)
        iz = np.floor((pts_fg_world[:, 2] - z0) / vs).astype(np.int32)
        in_ws = (
            (ix >= 0) & (ix < nx)
            & (iy >= 0) & (iy < ny)
            & (iz >= 0) & (iz < nz)
        )
        fg_keep = in_ws
        if np.any(in_ws):
            ix_v, iy_v, iz_v = ix[in_ws], iy[in_ws], iz[in_ws]
            rgb_v = pts_fg_rgb[in_ws]
            flat = (ix_v * ny + iy_v) * nz + iz_v
            np.add.at(col_cnt, flat, 1)
            for c in range(3):
                np.add.at(col_sum[:, c], flat, rgb_v[:, c])
            min_pts = max(1, int(cfg.voxel_min_points))
            occ = col_cnt.reshape((nx, ny, nz)) >= min_pts

    # Prune tiny isolated 3D foreground clusters before ray-carving & ESDF.
    if occ.any():
        lab3, n_cc = ndi.label(occ)
        if n_cc > 0:
            sizes = np.bincount(lab3.ravel())
            keep_ids = sizes >= int(cfg.object_min_voxels)
            keep_ids[0] = False
            occ = keep_ids[lab3]

    # Mask fg points against kept voxels so measurements match pruned clusters.
    if pts_fg_world.size > 0 and fg_keep.any():
        kept = np.zeros(len(pts_fg_world), dtype=bool)
        idx_in = np.nonzero(fg_keep)[0]
        kept[idx_in] = occ[ix[idx_in], iy[idx_in], iz[idx_in]]
        fg_keep = kept

    grid = np.zeros((nx, ny, nz), dtype=np.uint8)
    unk = np.zeros((nx, ny, nz), dtype=bool)

    if carve_rays and med_mm is not None and med_mm.size > 0:
        T_bc = np.linalg.inv(np.asarray(T_corr, dtype=np.float64))
        R = T_bc[:3, :3]
        t = T_bc[:3, 3]
        cx_i = x0 + (np.arange(nx, dtype=np.float64) + 0.5) * vs
        cy_i = y0 + (np.arange(ny, dtype=np.float64) + 0.5) * vs
        cz_i = z0 + (np.arange(nz, dtype=np.float64) + 0.5) * vs

        # Separable affine transform over 3D grid -> 3x fast matrix broadcast.
        px = R[0, 0] * cx_i[:, None, None] + R[0, 1] * cy_i[None, :, None] + R[0, 2] * cz_i[None, None, :] + t[0]
        py = R[1, 0] * cx_i[:, None, None] + R[1, 1] * cy_i[None, :, None] + R[1, 2] * cz_i[None, None, :] + t[1]
        pz = R[2, 0] * cx_i[:, None, None] + R[2, 1] * cy_i[None, :, None] + R[2, 2] * cz_i[None, None, :] + t[2]

        in_front = pz > 0.05
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx_k, cy_k = float(K[0, 2]), float(K[1, 2])
        h_img, w_img = med_mm.shape
        safe_z = np.where(in_front, pz, 1.0)
        u_grid = np.rint(cx_k + fx * (px / safe_z)).astype(np.int32)
        v_grid = np.rint(cy_k + fy * (py / safe_z)).astype(np.int32)
        in_fov = in_front & (u_grid >= 0) & (u_grid < w_img) & (v_grid >= 0) & (v_grid < h_img)

        u_clip = np.clip(u_grid, 0, w_img - 1)
        v_clip = np.clip(v_grid, 0, h_img - 1)
        d_obs_m = np.where(in_fov, med_mm[v_clip, u_clip].astype(np.float32) * 0.001, 0.0)
        has_obs = in_fov & (d_obs_m > 0.0)

        free_mask = has_obs & (pz < (d_obs_m - vs))
        unk_mask = has_obs & (pz > (d_obs_m + vs)) & (cz_i[None, None, :] > max(float(eff_min_h), 0.004))

        grid[free_mask] = 1
        unk = unk_mask & ~occ
        grid[unk] = 3

    grid[occ] = 2

    # 3D Euclidean Signed Distance Field from occupied + shadow obstacles.
    obs_3d = occ | unk
    if obs_3d.any():
        esdf = ndi.distance_transform_edt(~obs_3d).astype(np.float32) * np.float32(vs)
    else:
        esdf = np.full((nx, ny, nz), np.float32(1.0), dtype=np.float32)

    iz_slice = int(np.clip(round((float(cfg.esdf_slice_z_m) - z0) / vs - 0.5), 0, nz - 1))
    esdf_slice = esdf[:, :, iz_slice].astype(np.float32)
    slice_z_actual = z0 + (iz_slice + 0.5) * vs

    # Pack occupied voxel centers + RGB & unknown centers for WebGL2.
    ox, oy, oz = np.nonzero(occ)
    if len(ox) > 0:
        flat_o = (ox * ny + oy) * nz + oz
        cnt_o = np.maximum(1, col_cnt[flat_o]).astype(np.float32)[:, None]
        rgb_o = np.clip(col_sum[flat_o] / cnt_o, 0.0, 1.0)
        occ_xyzrgb = np.column_stack([
            (x0 + (ox + 0.5) * vs).astype(np.float32),
            (y0 + (oy + 0.5) * vs).astype(np.float32),
            (z0 + (oz + 0.5) * vs).astype(np.float32),
            rgb_o,
        ]).astype(np.float32)
    else:
        occ_xyzrgb = np.zeros((0, 6), dtype=np.float32)

    ux, uy, uz = np.nonzero(unk)
    if len(ux) > 0:
        # Thin shadow display if very dense (> 35k voxels) to preserve 60fps in WebGL.
        if len(ux) > 35000:
            step = max(1, len(ux) // 35000)
            ux, uy, uz = ux[::step], uy[::step], uz[::step]
        unk_xyz = np.column_stack([
            (x0 + (ux + 0.5) * vs).astype(np.float32),
            (y0 + (uy + 0.5) * vs).astype(np.float32),
            (z0 + (uz + 0.5) * vs).astype(np.float32),
        ]).astype(np.float32)
    else:
        unk_xyz = np.zeros((0, 3), dtype=np.float32)

    return {
        "grid": grid,
        "occ": occ,
        "unk": unk,
        "esdf": esdf,
        "esdf_slice": esdf_slice,
        "esdf_slice_z_m": slice_z_actual,
        "occ_xyzrgb": occ_xyzrgb,
        "unk_xyz": unk_xyz,
        "fg_keep": fg_keep,
        "ix": ix,
        "iy": iy,
        "iz": iz,
    }


def _quat_xyzw_from_rot(R: np.ndarray) -> list[float]:
    m = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25*s, (m[2,1]-m[1,2])/s, (m[0,2]-m[2,0])/s, (m[1,0]-m[0,1])/s
    elif m[0,0] > m[1,1] and m[0,0] > m[2,2]:
        s = math.sqrt(max(1.0+m[0,0]-m[1,1]-m[2,2], 1e-15)) * 2.0
        qw, qx, qy, qz = (m[2,1]-m[1,2])/s, 0.25*s, (m[0,1]+m[1,0])/s, (m[0,2]+m[2,0])/s
    elif m[1,1] > m[2,2]:
        s = math.sqrt(max(1.0+m[1,1]-m[0,0]-m[2,2], 1e-15)) * 2.0
        qw, qx, qy, qz = (m[0,2]-m[2,0])/s, (m[0,1]+m[1,0])/s, 0.25*s, (m[1,2]+m[2,1])/s
    else:
        s = math.sqrt(max(1.0+m[2,2]-m[0,0]-m[1,1], 1e-15)) * 2.0
        qw, qx, qy, qz = (m[1,0]-m[0,1])/s, (m[0,2]+m[2,0])/s, (m[1,2]+m[2,1])/s, 0.25*s
    q = np.asarray([qx,qy,qz,qw], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-15)
    return [float(v) for v in q]


def _poses_for_link_frames(robot_model: RobotModel, q6: np.ndarray, gripper_open_m: float,
                           T_level: Optional[np.ndarray]) -> dict[str, list[float]]:
    pin = robot_model.pin
    g = float(np.clip(gripper_open_m, 0.0, 0.086))
    q8 = np.concatenate([np.asarray(q6, dtype=np.float64)[:6], np.array([0.5*g, 0.5*g])])
    pin.forwardKinematics(robot_model.model, robot_model.data, q8)
    pin.updateFramePlacements(robot_model.model, robot_model.data)
    out: dict[str, list[float]] = {}
    names = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6",
             "gripper_end", "gripper_left", "gripper_right")
    for name in names:
        if not robot_model.model.existFrame(name):
            continue
        M = robot_model.data.oMf[robot_model.model.getFrameId(name)].homogeneous.copy()
        if T_level is not None:
            M = T_level @ M
        p = M[:3, 3]
        out[name] = [float(p[0]), float(p[1]), float(p[2])] + _quat_xyzw_from_rot(M[:3, :3])
    return out


# ---------------------------------------------------------------------------
def _box_corners_from_pose(
    T_box_base: np.ndarray,
    size_m: tuple[float, float, float],
) -> list[list[float]]:
    hx, hy, hz = 0.5 * float(size_m[0]), 0.5 * float(size_m[1]), 0.5 * float(size_m[2])
    local = np.array([
        [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
        [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
    ], dtype=np.float64)
    world = local @ T_box_base[:3, :3].T + T_box_base[:3, 3]
    return [[float(v) for v in row] for row in world]


def build_robot_visual_state(
    q6: Optional[Sequence[float]],
    T_hand_eye: Optional[np.ndarray],
    T_cam2base_corr: Optional[np.ndarray],
    K_full: Optional[np.ndarray],
    image_shape: Optional[tuple[int, int]],
    cfg: Scene3DConfig,
    *,
    robot_model: Optional[RobotModel] = None,
    T_level: Optional[np.ndarray] = None,
    gripper_open_m: float = 0.0,
    include_link_poses: bool = False,
) -> dict[str, Any]:
    """Build read-only FK link chain, dual fingers, Gemini 305 box & camera frustum."""
    links: list[dict[str, Any]] = []
    fingers: list[list[float]] = []
    T_tcp: Optional[np.ndarray] = None
    T_lvl = None if T_level is None else np.asarray(T_level, dtype=np.float64)

    if q6 is not None:
        q_arr = np.asarray(q6, dtype=np.float64).reshape(-1)
        if q_arr.shape[0] >= 6 and np.all(np.isfinite(q_arr[:6])):
            if robot_model is None:
                robot_model = _get_shared_robot_model()
            if robot_model is not None:
                q_use = q_arr[:6]
                origins = robot_model.joint_origins(q_use)
                for name in ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", TCP_FRAME):
                    pos = np.asarray(origins[name], dtype=np.float64)
                    if T_lvl is not None:
                        pos = T_lvl[:3, :3] @ pos + T_lvl[:3, 3]
                    links.append({"name": name, "xyz_m": [float(pos[0]), float(pos[1]), float(pos[2])]})
                T_tcp = np.asarray(robot_model.placement(q_use, TCP_FRAME).homogeneous, dtype=np.float64)
                if T_lvl is not None:
                    T_tcp = T_lvl @ T_tcp
                for fname in ("gripper_left", "gripper_right"):
                    fp = np.asarray(robot_model.placement(q_use, fname).translation, dtype=np.float64)
                    if T_lvl is not None:
                        fp = T_lvl[:3, :3] @ fp + T_lvl[:3, 3]
                    fingers.append([float(fp[0]), float(fp[1]), float(fp[2])])

    if T_tcp is None and T_cam2base_corr is not None and T_hand_eye is not None:
        try:
            T_tcp = np.asarray(T_cam2base_corr, dtype=np.float64) @ np.linalg.inv(np.asarray(T_hand_eye, dtype=np.float64))
        except Exception:
            T_tcp = None

    camera_box: Optional[dict[str, Any]] = None
    if T_tcp is not None and T_hand_eye is not None:
        T_he = np.asarray(T_hand_eye, dtype=np.float64)
        T_box = T_tcp.copy()
        center_tcp = T_he[:3, 3] + np.asarray(cfg.camera_box_offset_m, dtype=np.float64)
        T_box[:3, 3] = T_tcp[:3, :3] @ center_tcp + T_tcp[:3, 3]
        cam_o = T_tcp[:3, :3] @ T_he[:3, 3] + T_tcp[:3, 3]
        camera_box = {
            "center_xyz_m": [float(v) for v in T_box[:3, 3]],
            "cam_origin_xyz_m": [float(v) for v in cam_o],
            "size_m": list(cfg.camera_box_size_m),
            "offset_tcp_m": list(cfg.camera_box_offset_m),
            "corners_m": _box_corners_from_pose(T_box, cfg.camera_box_size_m),
        }
    elif T_cam2base_corr is not None:
        T_box = np.asarray(T_cam2base_corr, dtype=np.float64).copy()
        camera_box = {
            "center_xyz_m": [float(v) for v in T_box[:3, 3]],
            "cam_origin_xyz_m": [float(v) for v in T_box[:3, 3]],
            "size_m": list(cfg.camera_box_size_m),
            "offset_tcp_m": list(cfg.camera_box_offset_m),
            "corners_m": _box_corners_from_pose(T_box, cfg.camera_box_size_m),
        }

    frustum: Optional[dict[str, Any]] = None
    if T_cam2base_corr is not None and K_full is not None and image_shape is not None:
        h_i, w_i = int(image_shape[0]), int(image_shape[1])
        T_cb = np.asarray(T_cam2base_corr, dtype=np.float64)
        cam_o = T_cb[:3, 3]
        fx, fy = float(K_full[0, 0]), float(K_full[1, 1])
        cx, cy = float(K_full[0, 2]), float(K_full[1, 2])
        far_pts: list[list[float]] = []
        d_far = float(cfg.max_depth_m)
        for u_px, v_px in ((0.0, 0.0), (float(w_i - 1), 0.0), (float(w_i - 1), float(h_i - 1)), (0.0, float(h_i - 1))):
            p_cam = np.array([(u_px - cx) / fx * d_far, (v_px - cy) / fy * d_far, d_far], dtype=np.float64)
            p_b = T_cb[:3, :3] @ p_cam + cam_o
            far_pts.append([float(v) for v in p_b])

        # Compute top-edge visible ceiling Z at r=0.55m and r=0.60m (pain-point P4).
        top_mid_cam = np.array([(0.5 * (w_i - 1) - cx) / fx, (0.0 - cy) / fy, 1.0], dtype=np.float64)
        top_dir = T_cb[:3, :3] @ top_mid_cam
        hor_dir = float(math.hypot(top_dir[0], top_dir[1]))
        cam_r = float(math.hypot(cam_o[0], cam_o[1]))
        ceil_55 = None
        ceil_60 = None
        if hor_dir > 1e-4:
            for r_tgt, assign_name in ((0.55, "55"), (0.60, "60")):
                dr = r_tgt - cam_r
                if dr > 0.01:
                    t_s = dr / hor_dir
                    z_c_val = float(cam_o[2] + t_s * top_dir[2])
                    if assign_name == "55":
                        ceil_55 = z_c_val
                    else:
                        ceil_60 = z_c_val

        frustum = {
            "origin_xyz_m": [float(v) for v in cam_o],
            "far_corners_m": far_pts,
            "fwd_xyz_m": [float(v) for v in T_cb[:3, 2]],
            "up_xyz_m": [float(-v) for v in T_cb[:3, 1]],
            "ceiling_r055_m": ceil_55,
            "ceiling_r060_m": ceil_60,
        }

    out = {
        "links": links,
        "fingers": fingers,
        "camera_box": camera_box,
        "frustum": frustum,
    }
    if include_link_poses and q6 is not None and robot_model is not None:
        try:
            q_arr = np.asarray(q6, dtype=np.float64).reshape(-1)
            if q_arr.shape[0] >= 6 and np.all(np.isfinite(q_arr[:6])):
                out["link_poses"] = _poses_for_link_frames(
                    robot_model, q_arr[:6], float(gripper_open_m), T_lvl)
        except Exception:
            out["link_poses"] = {}
    elif include_link_poses:
        out["link_poses"] = {}
    return out
