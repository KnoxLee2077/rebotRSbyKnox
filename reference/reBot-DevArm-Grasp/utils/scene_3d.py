"""L3 real-time 3D desktop scene modeling foundation (task book 20261128-05 Rev.1).

Pure read-only perception & modeling kernel (NO motors, NO grasp planning, NO UI/HTTP,
NO L2/L4 imports). Absorbs 4 hardware-validated vision algorithms from
``backup/pre-purge-20261107:scripts/vision/{selfref,table_segmentation,depth_metrics,tracking}.py``
on top of the live C++/Python ``base_frame_grasp`` and ``RobotModel`` primitives:

1. Precision bottom-edge-connected gripper self-masking (preserves inter-finger gap & side table);
2. Two-pass object-excluded table RANSAC leveling + MAD residual QC;
3. 5-frame median + 1.4826*MAD empty-table difference baseline + drift invalidation;
4. 3D occupancy/shadow ray-carving, 3D ESDF, height-map watershed split, MAD outlier trimming,
   stable cross-frame ``O01/O02`` ID tracking, and ``top_clipped`` / transparent guardrails.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any, Optional, Sequence

import cv2
import numpy as np
import scipy.ndimage as ndi

try:
    from .base_frame_grasp import (
        apply_plane_correction,
        fit_table_plane_base,
        flying_pixels,
        mad_sigma,
        plane_height_at,
        trim_outliers,
    )
    from .rs_kinematics.model import RobotModel, TCP_FRAME
except ImportError:  # pragma: no cover - flat import when utils/ is on sys.path
    from base_frame_grasp import (
        apply_plane_correction,
        fit_table_plane_base,
        flying_pixels,
        mad_sigma,
        plane_height_at,
        trim_outliers,
    )
    from rs_kinematics.model import RobotModel, TCP_FRAME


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
    rust_backend: bool = False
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
    out = Scene3DConfig()
    out.enabled = _cfg_bool(raw, "enabled", out.enabled, w)
    out.rust_backend = _cfg_bool(raw, "rust_backend", out.rust_backend, w)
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
    use_rust: bool = False,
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
    if use_rust:
        from rust_core import require_rust_core  # noqa: PLC0415

        rc = require_rust_core()
        out = rc.neighbor_support_filter(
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


class DepthTemporalDenoiser:
    """5-frame valid-depth temporal median denoiser + motion reset + edge filter."""

    def __init__(
        self,
        *,
        window: int = 5,
        reset_dq_deg: float = 0.30,
        min_depth_m: float = 0.14,
        max_depth_m: float = 0.95,
        rust_backend: bool = False,
    ) -> None:
        self.window = max(1, int(window))
        self.reset_dq_deg = float(reset_dq_deg)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.rust_backend = bool(rust_backend)
        self._buf: deque[np.ndarray] = deque(maxlen=self.window)
        self._shape: Optional[tuple[int, int]] = None
        self._last_q: Optional[np.ndarray] = None
        self._rust_tm = None
        if self.rust_backend:
            from rust_core import require_rust_core  # noqa: PLC0415

            self._rust_tm = require_rust_core().TemporalMedian(
                self.window, self.min_depth_m, self.max_depth_m
            )

    def reset(self) -> None:
        self._buf.clear()
        if self._rust_tm is not None:
            self._rust_tm.reset()

    def push(
        self,
        mm_raw: np.ndarray,
        q6: Optional[Sequence[float]] = None,
        *,
        self_mask: Optional[np.ndarray] = None,
        enable_temporal: bool = True,
        enable_flying: bool = True,
        flying_ks: int = 5,
        flying_abs_mm: float = 15.0,
        flying_rel: float = 0.04,
        edge_filter: str = "range",
        neighbor_tol_mm: float = 12.0,
        neighbor_rel_tol: float = 0.025,
        neighbor_min_count: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        mm = np.asarray(mm_raw, dtype=np.float32)
        motion_reset = False
        if q6 is not None:
            q_arr = np.asarray(q6, dtype=np.float64).reshape(-1)
            if q_arr.shape[0] >= 6 and np.all(np.isfinite(q_arr[:6])):
                q_c = q_arr[:6]
                if self._last_q is not None:
                    dq_deg = float(np.degrees(np.max(np.abs(q_c - self._last_q))))
                    if dq_deg > self.reset_dq_deg:
                        self.reset()
                        motion_reset = True
                self._last_q = q_c.copy()

        if self._shape is not None and self._shape != mm.shape:
            self.reset()
        self._shape = mm.shape

        lo_mm = self.min_depth_m * 1000.0
        hi_mm = self.max_depth_m * 1000.0
        raw_valid = np.isfinite(mm) & (mm > lo_mm) & (mm < hi_mm)
        raw_noself_valid = raw_valid & (~self_mask if self_mask is not None else True)
        raw_mm_out = np.where(raw_noself_valid, mm, 0.0).astype(np.float32)

        if enable_temporal and self.window > 1 and self._rust_tm is not None:
            med_flat, val_flat = self._rust_tm.push(np.ascontiguousarray(mm, dtype=np.float32))
            med_mm = np.asarray(med_flat, dtype=np.float32).reshape(mm.shape)
            valid_med = np.asarray(val_flat, dtype=bool).reshape(mm.shape)
            buf_fill = int(self._rust_tm.count)
        elif enable_temporal and self.window > 1:
            self._buf.append(np.where(raw_valid, mm, np.nan).astype(np.float32))
            buf_len = len(self._buf)
            buf_fill = buf_len
            if buf_len >= 2:
                arr = np.stack(list(self._buf), axis=0)  # (T, H, W)
                cnt = np.sum(np.isfinite(arr), axis=0)
                need = max(1, int(math.ceil(buf_len / 2.0)))
                arr_sorted = np.sort(np.where(np.isfinite(arr), arr, np.inf), axis=0)
                safe_cnt = np.maximum(cnt, 1)
                lo_idx = np.clip((safe_cnt - 1) // 2, 0, buf_len - 1)
                hi_idx = np.clip(safe_cnt // 2, 0, buf_len - 1)
                med_vals = 0.5 * (
                    np.take_along_axis(arr_sorted, lo_idx[None, ...], axis=0)[0]
                    + np.take_along_axis(arr_sorted, hi_idx[None, ...], axis=0)[0]
                )
                valid_med = cnt >= need
                med_mm = np.where(valid_med, med_vals, 0.0).astype(np.float32)
            else:
                valid_med = raw_valid.copy()
                med_mm = np.where(valid_med, mm, 0.0).astype(np.float32)
        else:
            if not enable_temporal:
                self.reset()
            buf_fill = len(self._buf)
            valid_med = raw_valid.copy()
            med_mm = np.where(valid_med, mm, 0.0).astype(np.float32)

        valid_clean = valid_med.copy()
        if self_mask is not None:
            valid_clean &= ~self_mask

        flying_removed = 0
        edge_mode = str(edge_filter or "range")
        if enable_flying and valid_clean.any() and edge_mode != "off":
            if edge_mode == "neighbor_support":
                fp = neighbor_support_filter(
                    med_mm,
                    valid_clean,
                    tol_mm=float(neighbor_tol_mm),
                    rel_tol=float(neighbor_rel_tol),
                    min_count=int(neighbor_min_count),
                    use_rust=self.rust_backend,
                )
            else:
                fp = flying_pixels(
                    med_mm, valid_clean, ks=max(3, int(flying_ks)),
                    abs_mm=float(flying_abs_mm), rel=float(flying_rel),
                )
            if fp is not None:
                flying_removed = int(np.count_nonzero(fp))
                valid_clean &= ~fp
                med_mm = np.where(valid_clean, med_mm, 0.0).astype(np.float32)

        stats = {
            "raw_valid_count": int(np.count_nonzero(raw_noself_valid)),
            "denoised_valid_count": int(np.count_nonzero(valid_clean)),
            "flying_removed": flying_removed,
            "edge_filter_mode": edge_mode if enable_flying else "off",
            "self_mask_px": int(np.count_nonzero(self_mask)) if self_mask is not None else 0,
            "buffer_fill": buf_fill,
            "buffer_cap": self.window if enable_temporal else 1,
            "motion_reset": motion_reset,
        }
        return raw_mm_out, raw_noself_valid, med_mm, valid_clean, stats


def backproject_pixels(
    vs: np.ndarray,
    us: np.ndarray,
    z_m: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    use_rust: bool = False,
) -> np.ndarray:
    """Vectorized pixel -> base-frame 3D coordinates (N, 3) metres."""
    if use_rust:
        from rust_core import require_rust_core  # noqa: PLC0415

        rc = require_rust_core()
        out = rc.backproject_pixels(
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


class DesktopFoundationCalibrator:
    """Two-pass object-excluded table RANSAC leveling + MAD residual QC.

    Reuses ``base_frame_grasp.fit_table_plane_base``, ``apply_plane_correction``,
    and ``mad_sigma``; object-excluded second pass mirrors
    ``backup/pre-purge-20261107:scripts/vision/table_segmentation.py:280-302``.
    """

    def __init__(self) -> None:
        self._frame_idx = 0
        self._last_plane: Optional[dict[str, Any]] = None
        self._last_stats: dict[str, Any] = {}
        self._last_T_cb: Optional[np.ndarray] = None
        self._last_sig: Optional[tuple[Any, ...]] = None

    @staticmethod
    def _plane_angle_deg(n1: Sequence[float], n2: Sequence[float]) -> float:
        a = np.asarray(n1, dtype=np.float64)
        b = np.asarray(n2, dtype=np.float64)
        den = float(np.linalg.norm(a) * np.linalg.norm(b))
        if den < 1e-9:
            return 180.0
        dot = abs(float(np.clip(float(a @ b) / den, -1.0, 1.0)))
        return float(np.degrees(np.arccos(dot)))

    def calibrate(
        self,
        med_mm: np.ndarray,
        valid_clean: np.ndarray,
        K: np.ndarray,
        T_cam2base: np.ndarray,
        cfg: Scene3DConfig,
        *,
        moved: bool = False,
    ) -> tuple[np.ndarray, Optional[dict[str, Any]], dict[str, Any]]:
        T_in = np.asarray(T_cam2base, dtype=np.float64)
        vs, us = np.nonzero(valid_clean)
        sig = (
            cfg.plane_correction_enabled,
            cfg.plane_refit_exclude_objects,
            round(cfg.plane_max_tilt_deg, 3),
            round(cfg.plane_inlier_tol_m, 4),
            int(cfg.plane_min_inliers),
            round(cfg.plane_max_sigma_mm, 2),
        )
        T_moved = (
            moved
            or self._last_T_cb is None
            or float(np.max(np.abs(T_in - self._last_T_cb))) > 2e-3
            or self._last_sig != sig
        )
        need_fit = T_moved or self._last_plane is None or (self._frame_idx % max(1, cfg.plane_refit_every_n) == 0)
        self._frame_idx += 1
        self._last_T_cb = T_in.copy()
        self._last_sig = sig

        if len(us) < cfg.plane_min_inliers:
            stats = {
                "plane_ok": False,
                "raw_tilt_deg": None,
                "corrected_tilt_deg": None,
                "rmse_mm": None,
                "resid_sigma_mm": None,
                "p95_mm": None,
                "n_inliers": int(len(us)),
                "refit_two_pass": False,
                "applied_correction": False,
                "reason": f"有效点不足 {len(us)}<{cfg.plane_min_inliers}",
            }
            return T_in.copy(), None, stats

        z_m = med_mm[vs, us].astype(np.float64) / 1000.0
        pts_base = backproject_pixels(vs, us, z_m, K, T_in)

        p_fit: Optional[dict[str, Any]]
        two_pass = False
        if need_fit:
            p1 = fit_table_plane_base(
                med_mm,
                K,
                T_in,
                exclude_mask=~valid_clean,
                max_depth_m=cfg.max_depth_m,
                tol_m=cfg.plane_inlier_tol_m,
                min_inliers=cfg.plane_min_inliers,
            )
            p_fit = p1
            if p1 is not None and cfg.plane_refit_exclude_objects:
                n1 = np.asarray(p1["n"], dtype=np.float64)
                d1 = float(p1["d"])
                h1 = pts_base @ n1 + d1
                above = h1 >= (2.0 * cfg.plane_inlier_tol_m)
                if np.any(above):
                    excl2 = (~valid_clean).copy()
                    excl2[vs[above], us[above]] = True
                    if int(np.count_nonzero(~excl2)) >= cfg.plane_min_inliers:
                        p2 = fit_table_plane_base(
                            med_mm,
                            K,
                            T_in,
                            exclude_mask=excl2,
                            max_depth_m=cfg.max_depth_m,
                            tol_m=cfg.plane_inlier_tol_m,
                            min_inliers=cfg.plane_min_inliers,
                        )
                        if p2 is not None:
                            p_fit = p2
                            two_pass = True
            self._last_plane = dict(p_fit) if p_fit is not None else None
            if self._last_plane is not None:
                self._last_plane["two_pass"] = two_pass
        else:
            p_fit = self._last_plane
            two_pass = bool(p_fit.get("two_pass", False)) if p_fit is not None else False

        if p_fit is None:
            stats = {
                "plane_ok": False,
                "raw_tilt_deg": None,
                "corrected_tilt_deg": None,
                "rmse_mm": None,
                "resid_sigma_mm": None,
                "p95_mm": None,
                "n_inliers": 0,
                "refit_two_pass": False,
                "applied_correction": False,
                "reason": "RANSAC 桌面拟合失败",
            }
            return T_in.copy(), None, stats

        n_f = np.asarray(p_fit["n"], dtype=np.float64)
        d_f = float(p_fit["d"])
        resid = np.abs(pts_base @ n_f + d_f)
        inl = resid < cfg.plane_inlier_tol_m
        inl_res = resid[inl] if inl.any() else resid
        _, sig_m = mad_sigma(inl_res)
        sig_mm = sig_m * 1000.0
        rmse_mm = float(np.sqrt(np.mean(inl_res ** 2))) * 1000.0
        p95_mm = float(np.percentile(inl_res, 95)) * 1000.0
        raw_tilt = float(p_fit["tilt_deg"])
        n_inl = int(np.count_nonzero(inl))

        plane_out = dict(p_fit)
        plane_out["resid_sigma_mm"] = sig_mm
        plane_out["n_inliers"] = n_inl
        plane_out["ok"] = (sig_mm <= cfg.plane_max_sigma_mm) and (raw_tilt <= cfg.plane_max_tilt_deg) and (n_inl >= cfg.plane_min_inliers)

        if not plane_out["ok"]:
            why = (
                f"MAD σ={sig_mm:.1f}>{cfg.plane_max_sigma_mm:.1f}mm"
                if sig_mm > cfg.plane_max_sigma_mm
                else (
                    f"倾角={raw_tilt:.1f}°>{cfg.plane_max_tilt_deg:.1f}°"
                    if raw_tilt > cfg.plane_max_tilt_deg
                    else f"内点={n_inl}<{cfg.plane_min_inliers}"
                )
            )
            stats = {
                "plane_ok": False,
                "raw_tilt_deg": raw_tilt,
                "corrected_tilt_deg": raw_tilt,
                "rmse_mm": rmse_mm,
                "resid_sigma_mm": sig_mm,
                "p95_mm": p95_mm,
                "n_inliers": n_inl,
                "refit_two_pass": two_pass,
                "applied_correction": False,
                "reason": why,
            }
            return T_in.copy(), plane_out, stats

        if cfg.plane_correction_enabled:
            T_corr, cinfo = apply_plane_correction(
                T_in, p_fit, table_z_m=0.0, max_tilt_deg=cfg.plane_max_tilt_deg
            )
            if cinfo.get("applied"):
                # Measure residual normal tilt after rotation in corrected frame.
                pts_corr = backproject_pixels(vs[inl], us[inl], z_m[inl], K, T_corr)
                if len(pts_corr) >= 3:
                    ctr = pts_corr.mean(axis=0)
                    _, _, vt = np.linalg.svd(pts_corr - ctr, full_matrices=False)
                    n_corr = vt[-1]
                    if n_corr[2] < 0:
                        n_corr = -n_corr
                    corr_tilt = self._plane_angle_deg(n_corr, (0.0, 0.0, 1.0))
                else:
                    corr_tilt = 0.0
            else:
                corr_tilt = raw_tilt
            stats = {
                "plane_ok": True,
                "raw_tilt_deg": raw_tilt,
                "corrected_tilt_deg": corr_tilt,
                "rmse_mm": rmse_mm,
                "resid_sigma_mm": sig_mm,
                "p95_mm": p95_mm,
                "n_inliers": n_inl,
                "refit_two_pass": two_pass,
                "applied_correction": bool(cinfo.get("applied")),
                "reason": "",
            }
            return T_corr, plane_out, stats

        stats = {
            "plane_ok": True,
            "raw_tilt_deg": raw_tilt,
            "corrected_tilt_deg": raw_tilt,
            "rmse_mm": rmse_mm,
            "resid_sigma_mm": sig_mm,
            "p95_mm": p95_mm,
            "n_inliers": n_inl,
            "refit_two_pass": two_pass,
            "applied_correction": False,
            "reason": "",
        }
        return T_in.copy(), plane_out, stats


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
    use_rust: Optional[bool] = None,
) -> dict[str, Any]:
    """Build 3-state 3D occupancy grid (FREE=1, OCC=2, UNKNOWN=3) & exact 3D ESDF."""
    rust_on = bool(getattr(cfg, "rust_backend", False)) if use_rust is None else bool(use_rust)
    if rust_on:
        from rust_core import require_rust_core  # noqa: PLC0415

        rc = require_rust_core()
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
        rs = rc.build_voxel_esdf_core(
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


# ---------------------------------------------------------------------------
# 3D Object segmentation (connected components + trim_outliers), tracking, guardrails
# ---------------------------------------------------------------------------


class Object3DTracker:
    """Cross-frame XY footprint IoU + centroid distance tracker (O01, O02, ...).

    Ported from ``backup/pre-purge-20261107:scripts/vision/tracking.py`` and
    hardened with a TENTATIVE pool (20261129-02): first-seen blobs live under
    negative temp ids and only consume ``next_id`` after ``confirm_n`` hits
    inside the ``confirm_m`` window, so 1-2 frame flicker noise can no longer
    burn object IDs (the live ``O457`` explosion). Unconfirmed tracks report
    ``confirmed=False`` and ``T##`` labels; the worker hides them on steady
    streams when ``hide_unconfirmed_tracks`` is on.
    """

    def __init__(
        self,
        prefix: str = "O",
        *,
        iou_thr: float = 0.25,
        max_centroid_dist_m: float = 0.060,
        max_missed: int = 8,
        confirm_m: int = 6,
        confirm_n: int = 4,
    ) -> None:
        self.prefix = prefix
        self.iou_thr = float(iou_thr)
        self.max_centroid_dist_m = float(max_centroid_dist_m)
        self.max_missed = int(max_missed)
        self.confirm_m = int(confirm_m)
        self.confirm_n = int(confirm_n)
        self.next_id = 1
        self.tracks: dict[int, dict[str, Any]] = {}
        self._frames: list[int] = []
        self._next_tentative = -1
        self.tentative_dropped_total = 0
        self.promoted_total = 0

    def reset(self) -> None:
        self.next_id = 1
        self.tracks.clear()
        self._frames.clear()
        self._next_tentative = -1
        self.tentative_dropped_total = 0
        self.promoted_total = 0

    def update(
        self,
        masks_xy: list[np.ndarray],
        centroids_xy_m: list[tuple[float, float]],
        seq: Optional[int] = None,
    ) -> list[tuple[int, str, int, bool]]:
        """Match current 2D masks to tracks; return ``[(cand_idx, label, tid, confirmed)]``."""
        new_frame = seq is not None and seq not in self._frames
        if new_frame:
            self._frames.append(int(seq))
            self._frames = self._frames[-self.confirm_m:]

        pairs: list[tuple[float, int, int]] = []
        for tid, tr in self.tracks.items():
            tr_m = tr["mask"]
            if masks_xy and tr_m.shape != masks_xy[0].shape:
                continue
            tr_c = tr["centroid_m"]
            for ci, m in enumerate(masks_xy):
                dist = float(math.hypot(tr_c[0] - centroids_xy_m[ci][0], tr_c[1] - centroids_xy_m[ci][1]))
                inter = int(np.logical_and(tr_m, m).sum())
                union = int(np.logical_or(tr_m, m).sum()) if inter > 0 else 0
                iou = (inter / union) if union > 0 else 0.0
                if iou >= self.iou_thr or dist <= self.max_centroid_dist_m:
                    score = float(iou) + max(0.0, 1.0 - dist / max(1e-6, self.max_centroid_dist_m)) * 0.25
                    pairs.append((score, tid, ci))

        pairs.sort(reverse=True)
        used_t: set[int] = set()
        used_c: set[int] = set()
        assign: dict[int, int] = {}
        for _score, tid, ci in pairs:
            if tid in used_t or ci in used_c:
                continue
            used_t.add(tid)
            used_c.add(ci)
            assign[ci] = tid

        results: list[tuple[int, str, int, bool]] = []
        seen_tids: set[int] = set()
        for ci, m in enumerate(masks_xy):
            tid = assign.get(ci)
            tr = self.tracks.get(tid) if tid is not None else None
            if tr is None:
                tid = self._next_tentative
                self._next_tentative -= 1
                tr = {
                    "mask": None,
                    "centroid_m": None,
                    "missed": 0,
                    "hits": [],
                    "confirmed": False,
                }
                self.tracks[tid] = tr
            tr["mask"] = m.copy()
            tr["centroid_m"] = centroids_xy_m[ci]
            tr["missed"] = 0
            if new_frame and seq is not None:
                tr["hits"].append(int(seq))
                tr["hits"] = [s for s in tr["hits"] if s in self._frames]
            n_hits = sum(1 for s in tr["hits"] if s in self._frames)
            if not tr["confirmed"] and n_hits >= self.confirm_n:
                # Promote: burn a real O## id only now.
                real_tid = self.next_id
                self.next_id += 1
                del self.tracks[tid]
                tr["confirmed"] = True
                self.tracks[real_tid] = tr
                tid = real_tid
                self.promoted_total += 1
            label = f"{self.prefix}{abs(tid):02d}" if tr["confirmed"] else f"T{abs(tid):02d}"
            seen_tids.add(tid)
            results.append((ci, label, tid, bool(tr["confirmed"])))

        if new_frame:
            for tid in list(self.tracks):
                tr = self.tracks[tid]
                tr["hits"] = [s for s in tr["hits"] if s in self._frames]
                if tid not in seen_tids:
                    tr["missed"] += 1
                    if tr["missed"] > self.max_missed:
                        del self.tracks[tid]
                        if not tr["confirmed"]:
                            self.tentative_dropped_total += 1
        return results


def _ray_table_ground_point(
    u: float,
    v: float,
    K_full: np.ndarray,
    T_corr: np.ndarray,
    table_z_m: float = 0.0,
) -> Optional[np.ndarray]:
    """Intersect camera ray at pixel ``(u, v)`` with plane ``z = table_z_m``."""
    fx, fy = float(K_full[0, 0]), float(K_full[1, 1])
    cx, cy = float(K_full[0, 2]), float(K_full[1, 2])
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    ray_base = T_corr[:3, :3] @ ray_cam
    cam_o = T_corr[:3, 3]
    if abs(ray_base[2]) < 1e-6:
        return None
    t_hit = (float(table_z_m) - cam_o[2]) / ray_base[2]
    if t_hit <= 0.05 or t_hit > 3.0:
        return None
    return cam_o + t_hit * ray_base


def extract_3d_objects(
    vox: dict[str, Any],
    pts_fg_world: np.ndarray,
    pts_fg_heights: np.ndarray,
    pts_fg_uv_full: np.ndarray,
    cfg: Scene3DConfig,
    *,
    K_full: Optional[np.ndarray] = None,
    T_corr: Optional[np.ndarray] = None,
    grasps: Optional[Sequence[Any]] = None,
    tracker: Optional[Object3DTracker] = None,
    seq: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Extract watershed-split, outlier-trimmed, tracked 3D objects + guardrails."""
    occ: np.ndarray = vox["occ"]
    nx, ny, nz = occ.shape
    vs = float(cfg.voxel_size_m)
    x0, y0, z0 = float(cfg.workspace_x_m[0]), float(cfg.workspace_y_m[0]), float(cfg.workspace_z_m[0])

    # Build 2D height map (metres above table) from kept foreground points or occupied voxels.
    fg_keep = vox["fg_keep"]
    pts_w = pts_fg_world[fg_keep] if pts_fg_world.size > 0 and fg_keep.any() else np.zeros((0, 3), dtype=np.float64)
    pts_h = pts_fg_heights[fg_keep] if pts_fg_heights.size > 0 and fg_keep.any() else np.zeros((0,), dtype=np.float64)
    pts_uv = pts_fg_uv_full[fg_keep] if pts_fg_uv_full.size > 0 and fg_keep.any() else np.zeros((0, 2), dtype=np.float32)

    if len(pts_w) > 0:
        pt_ix = np.clip(vox["ix"][fg_keep], 0, nx - 1)
        pt_iy = np.clip(vox["iy"][fg_keep], 0, ny - 1)
    else:
        pt_ix = pt_iy = np.zeros((0,), dtype=np.int32)

    h_xy = np.zeros((nx, ny), dtype=np.float32)
    fg_xy = np.any(occ, axis=2)
    if fg_xy.any():
        # Highest occupied Z center per (ix, iy) guarantees consistency with occ.
        z_idx = np.arange(nz, dtype=np.int32)[None, None, :]
        top_iz = np.max(np.where(occ, z_idx, -1), axis=2)
        h_xy = np.where(top_iz >= 0, np.maximum(0.0, z0 + (top_iz + 1.0) * vs), 0.0).astype(np.float32)
        if len(pts_h) > 0:
            tmp_h = np.zeros((nx, ny), dtype=np.float32)
            np.maximum.at(tmp_h, (pt_ix, pt_iy), np.maximum(0.0, pts_h).astype(np.float32))
            h_xy = np.where(tmp_h > 0.0, tmp_h, h_xy)

    h_xy_mm = h_xy * 1000.0
    n_cc, lab_cc, _, _ = cv2.connectedComponentsWithStats(fg_xy.astype(np.uint8), connectivity=8)

    raw_blobs: list[tuple[np.ndarray, bool]] = []
    for cid in range(1, n_cc):
        comp = lab_cc == cid
        if int(occ[comp].sum()) < int(cfg.object_min_voxels):
            continue
        raw_blobs.append((comp, False))

    # Build metric summaries for each blob.
    items: list[dict[str, Any]] = []
    masks_xy: list[np.ndarray] = []
    cents_xy: list[tuple[float, float]] = []

    pt_flat_xy = pt_ix * ny + pt_iy if len(pt_ix) > 0 else np.zeros((0,), dtype=np.int32)
    for mask_xy, multi_suspect in raw_blobs:
        n_vox = int(occ[mask_xy].sum())
        if n_vox < int(cfg.object_min_voxels):
            continue
        blob_flat = np.nonzero(mask_xy.ravel())[0]
        if len(pt_flat_xy) > 0:
            sel_pt = np.isin(pt_flat_xy, blob_flat)
            c_pts = pts_w[sel_pt]
            c_h = pts_h[sel_pt]
            c_uv = pts_uv[sel_pt]
        else:
            c_pts = np.zeros((0, 3), dtype=np.float64)
            c_h = np.zeros((0,), dtype=np.float64)
            c_uv = np.zeros((0, 2), dtype=np.float32)

        if len(c_pts) >= 5:
            top_band = c_h[c_h >= float(np.percentile(c_h, 75))]
            if len(top_band) >= 4:
                keep_top, _ = trim_outliers(top_band, mult=2.5, min_width=max(0.010, vs))
                upper_cap = float(top_band[keep_top].max()) if keep_top.any() else float(c_h.max())
            else:
                upper_cap = float(c_h.max())
            valid_top = c_h <= (upper_cap + 1e-6)
            c_pts_clean = c_pts[valid_top] if int(np.count_nonzero(valid_top)) >= 3 else c_pts
            c_h_clean = c_h[valid_top] if int(np.count_nonzero(valid_top)) >= 3 else c_h
            # Also trim minor XY fringe outliers lightly.
            keep_x, _ = trim_outliers(c_pts_clean[:, 0], mult=3.0, min_width=max(0.020, 2 * vs))
            keep_y, _ = trim_outliers(c_pts_clean[:, 1], mult=3.0, min_width=max(0.020, 2 * vs))
            if int(np.count_nonzero(keep_x & keep_y)) >= 3:
                c_pts_clean = c_pts_clean[keep_x & keep_y]
                c_h_clean = c_h_clean[keep_x & keep_y]
            min_x, min_y = float(c_pts_clean[:, 0].min()), float(c_pts_clean[:, 1].min())
            max_x, max_y = float(c_pts_clean[:, 0].max()), float(c_pts_clean[:, 1].max())
            min_z = float(max(0.0, float(np.percentile(c_h_clean, 2)) - cfg.object_min_height_m))
            max_z = float(max(c_h_clean.max(), min_z + vs))
        elif len(c_pts) > 0:
            min_x, min_y = float(c_pts[:, 0].min()), float(c_pts[:, 1].min())
            max_x, max_y = float(c_pts[:, 0].max()), float(c_pts[:, 1].max())
            min_z = float(max(0.0, c_h.min() - cfg.object_min_height_m))
            max_z = float(max(c_h.max(), min_z + vs))
            c_pts_clean = c_pts
        else:
            ox_b, oy_b, oz_b = np.nonzero(occ & mask_xy[:, :, None])
            min_x, max_x = x0 + float(ox_b.min()) * vs, x0 + float(ox_b.max() + 1) * vs
            min_y, max_y = y0 + float(oy_b.min()) * vs, y0 + float(oy_b.max() + 1) * vs
            min_z, max_z = float(max(0.0, z0 + float(oz_b.min()) * vs)), float(z0 + float(oz_b.max() + 1) * vs)
            c_pts_clean = np.column_stack([
                x0 + (ox_b + 0.5) * vs, y0 + (oy_b + 0.5) * vs, z0 + (oz_b + 0.5) * vs
            ])

        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        cz = 0.5 * (min_z + max_z)
        w_m = max(vs, max_x - min_x)
        l_m = max(vs, max_y - min_y)
        h_m = max(vs, max_z)

        top_clipped = bool(len(c_uv) > 0 and float(c_uv[:, 1].min()) <= float(cfg.top_clip_margin_px))
        masks_xy.append(mask_xy)
        cents_xy.append((cx, cy))
        items.append({
            "id": "",
            "confirmed": True,
            "track_id": 0,
            "semantic_label": "",
            "center_xyz_m": [cx, cy, cz],
            "min_xyz_m": [min_x, min_y, min_z],
            "max_xyz_m": [max_x, max_y, max_z],
            "size_wlh_m": [w_m, l_m, h_m],
            "n_voxels": n_vox,
            "multi_suspect": bool(multi_suspect),
            "top_clipped": top_clipped,
            "transparent_suspect": False,
            "ground_cylinder": None,
            "_pts_clean": c_pts_clean,
        })

    # Assign stable tracking IDs (or deterministic single-frame IDs).
    if cfg.track_enabled and tracker is not None:
        tracked = tracker.update(masks_xy, cents_xy, seq=seq)
        for ci, label, tid, confirmed in tracked:
            items[ci]["id"] = label
            items[ci]["track_id"] = tid
            items[ci]["confirmed"] = confirmed
    else:
        order = sorted(range(len(items)), key=lambda i: (-items[i]["n_voxels"], items[i]["center_xyz_m"][0]))
        for idx, oi in enumerate(order, start=1):
            items[oi]["id"] = f"O{idx:02d}"
            items[oi]["track_id"] = idx
            items[oi]["confirmed"] = True

    # Attach optional YOLO semantic label + transparent-object RGB grounding guardrail.
    if grasps and K_full is not None and T_corr is not None:
        cam_xy = T_corr[:2, 3]
        used_grasps: set[int] = set()
        for gi, g in enumerate(grasps):
            cls_name = str(getattr(g, "class_name", "") or "").strip()
            g_pos = getattr(g, "position", None)
            g_bbox = getattr(g, "bbox_xyxy", None)
            g_mask = getattr(g, "mask", None)

            # Determine RGB bottom pixel contact onto tabletop (z = 0).
            p_ground: Optional[np.ndarray] = None
            w_rgb_m = 0.06
            if g_mask is not None and np.asarray(g_mask).any():
                ys_m, xs_m = np.nonzero(np.asarray(g_mask) > 0)
                v_bot = float(np.percentile(ys_m, 98))
                bot_sel = ys_m >= (v_bot - 3.0)
                u_mid = float(np.mean(xs_m[bot_sel]))
                p_ground = _ray_table_ground_point(u_mid, v_bot, K_full, T_corr, 0.0)
                if p_ground is not None:
                    u_l, u_r = float(xs_m[bot_sel].min()), float(xs_m[bot_sel].max())
                    p_l = _ray_table_ground_point(u_l, v_bot, K_full, T_corr, 0.0)
                    p_r = _ray_table_ground_point(u_r, v_bot, K_full, T_corr, 0.0)
                    if p_l is not None and p_r is not None:
                        w_rgb_m = max(0.03, float(np.linalg.norm(p_r[:2] - p_l[:2])))
            elif g_bbox is not None and len(g_bbox) == 4:
                x1, y1, x2, y2 = [float(b) for b in g_bbox]
                u_mid = 0.5 * (x1 + x2)
                p_ground = _ray_table_ground_point(u_mid, y2, K_full, T_corr, 0.0)
                if p_ground is not None:
                    p_l = _ray_table_ground_point(x1, y2, K_full, T_corr, 0.0)
                    p_r = _ray_table_ground_point(x2, y2, K_full, T_corr, 0.0)
                    if p_l is not None and p_r is not None:
                        w_rgb_m = max(0.03, float(np.linalg.norm(p_r[:2] - p_l[:2])))

            g_xy = None
            if g_pos is not None:
                p_b = T_corr[:3, :3] @ np.asarray(g_pos, dtype=np.float64) + T_corr[:3, 3]
                g_xy = p_b[:2]
            elif p_ground is not None:
                g_xy = p_ground[:2]

            if g_xy is None:
                continue

            best_i = -1
            best_d = 0.12
            for ii, it in enumerate(items):
                c_xy = np.asarray(it["center_xyz_m"][:2], dtype=np.float64)
                d_c = float(np.linalg.norm(c_xy - g_xy))
                if d_c < best_d:
                    best_d = d_c
                    best_i = ii

            if best_i >= 0:
                used_grasps.add(gi)
                it = items[best_i]
                if cls_name and not it["semantic_label"]:
                    it["semantic_label"] = cls_name
                if g_bbox is not None and len(g_bbox) == 4 and float(g_bbox[1]) <= float(cfg.top_clip_margin_px):
                    it["top_clipped"] = True
                if p_ground is not None:
                    v_ray = p_ground[:2] - cam_xy
                    norm_ray = float(np.linalg.norm(v_ray))
                    if norm_ray > 1e-4:
                        u_ray = v_ray / norm_ray
                        dist_ground = norm_ray
                        c_pts_clean = it["_pts_clean"]
                        proj_d = (c_pts_clean[:, :2] - cam_xy) @ u_ray
                        dist_depth = float(np.percentile(proj_d, 10))
                        if dist_depth - dist_ground > cfg.transparent_depth_gap_m:
                            it["transparent_suspect"] = True
                            it["ground_cylinder"] = {
                                "cx": float(p_ground[0]),
                                "cy": float(p_ground[1]),
                                "radius_m": float(max(0.025, 0.5 * w_rgb_m)),
                                "height_m": float(max(it["size_wlh_m"][2], 0.18)),
                            }

            elif p_ground is not None:
                # Zero-depth fallback for clear bottle whose depth completely dropped out.
                x0_ws, x1_ws = cfg.workspace_x_m
                y0_ws, y1_ws = cfg.workspace_y_m
                if x0_ws <= p_ground[0] <= x1_ws and y0_ws <= p_ground[1] <= y1_ws:
                    used_grasps.add(gi)
                    rad = float(max(0.028, 0.5 * w_rgb_m))
                    est_h = 0.20 if (g_bbox is not None and g_bbox[1] <= cfg.top_clip_margin_px) else 0.16
                    items.append({
                        "id": f"G{len(used_grasps):02d}",
                        "confirmed": False,
                        "track_id": 0,
                        "semantic_label": cls_name or "transparent",
                        "center_xyz_m": [float(p_ground[0]), float(p_ground[1]), 0.5 * est_h],
                        "min_xyz_m": [float(p_ground[0] - rad), float(p_ground[1] - rad), 0.0],
                        "max_xyz_m": [float(p_ground[0] + rad), float(p_ground[1] + rad), est_h],
                        "size_wlh_m": [2.0 * rad, 2.0 * rad, est_h],
                        "n_voxels": 0,
                        "multi_suspect": False,
                        "top_clipped": bool(g_bbox is not None and g_bbox[1] <= cfg.top_clip_margin_px),
                        "transparent_suspect": True,
                        "ground_cylinder": {
                            "cx": float(p_ground[0]),
                            "cy": float(p_ground[1]),
                            "radius_m": rad,
                            "height_m": est_h,
                        },
                        "_pts_clean": np.zeros((0, 3)),
                    })

    for it in items:
        it.pop("_pts_clean", None)
    items.sort(key=lambda it: it["id"])
    return items


# ---------------------------------------------------------------------------
# Robot kinematic links + Gemini 305 collision box + camera frustum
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

    return {
        "links": links,
        "fingers": fingers,
        "camera_box": camera_box,
        "frustum": frustum,
    }


_ROBOT_MODEL_LOCK = threading.Lock()
_SHARED_ROBOT_MODEL: Optional[RobotModel] = None
_ROBOT_MODEL_FAILED = False


def _get_shared_robot_model() -> Optional[RobotModel]:
    global _SHARED_ROBOT_MODEL, _ROBOT_MODEL_FAILED
    if _ROBOT_MODEL_FAILED:
        return None
    with _ROBOT_MODEL_LOCK:
        if _SHARED_ROBOT_MODEL is not None:
            return _SHARED_ROBOT_MODEL
        try:
            _SHARED_ROBOT_MODEL = RobotModel()
            return _SHARED_ROBOT_MODEL
        except Exception:
            _ROBOT_MODEL_FAILED = True
            return None


# ---------------------------------------------------------------------------
# 20261129-02: Scene3DLogger — structured diagnostic recorder (Log/scene3d/)
# ---------------------------------------------------------------------------

class Scene3DLogger:
    """Per-session diagnostic recorder for the 3D scene pipeline.

    Layout under ``<log_dir>/<YYYYMMDD-HHMMSS>/``:
      ``frames.jsonl``     one JSON object per processed frame
      ``keyframes/kf_XXXX/`` ``snapshot.png`` + ``depth_mm.png`` + ``info.json``
      ``summary.json``     session totals written on ``close()``

    All disk I/O happens on the capacity-1 worker thread (never the 500 Hz
    control loop); ``OSError`` is captured into ``warnings`` and the hard
    ``max_keyframes`` cap prevents runaway disk usage.
    """

    def __init__(
        self,
        log_dir: Any,
        *,
        keyframe_interval_s: float = 2.0,
        max_keyframes: int = 60,
    ) -> None:
        self._root = Path(log_dir)
        if not self._root.is_absolute():
            # scene_3d.py lives in utils/ -> parent is the DevArm-Grasp root.
            self._root = Path(__file__).resolve().parents[1] / self._root
        self._interval_s = max(0.2, float(keyframe_interval_s))
        self._max_kf = max(1, int(max_keyframes))
        self._session_dir: Optional[Path] = None
        self._frames_fh: Any = None
        self._frame_count = 0
        self._kf_count = 0
        self._last_kf_mono = 0.0
        self._t0_mono = 0.0
        self._closed = False
        self.warnings: list[str] = []
        self.keyframe_reasons: list[str] = []

    @property
    def active(self) -> bool:
        return self._session_dir is not None and not self._closed

    @property
    def session_dir(self) -> Optional[Path]:
        return self._session_dir

    @property
    def frames_count(self) -> int:
        return self._frame_count

    @property
    def keyframes_count(self) -> int:
        return self._kf_count

    def status_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.active,
            "dir": str(self._session_dir) if self._session_dir is not None else "",
            "frames": int(self._frame_count),
            "keyframes": int(self._kf_count),
            "max_keyframes": int(self._max_kf),
            "warnings": list(self.warnings[-5:]),
        }

    def start(self) -> Optional[Path]:
        """Create ``<log_dir>/<stamp>/`` eagerly so the path is known upfront."""
        if self._session_dir is not None:
            return self._session_dir
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = self._root / stamp
        n = 1
        while base.exists():
            n += 1
            base = self._root / f"{stamp}_{n:02d}"
        try:
            (base / "keyframes").mkdir(parents=True, exist_ok=True)
            self._frames_fh = open(base / "frames.jsonl", "a", encoding="utf-8")
        except OSError as exc:
            self.warnings.append(f"录包目录创建失败: {exc}")
            return None
        self._session_dir = base
        self._t0_mono = time.monotonic()
        return base

    def record_frame(self, payload: dict[str, Any]) -> bool:
        """Append one JSONL frame record (cheap; called on worker thread)."""
        if self._frames_fh is None:
            return False
        try:
            self._frames_fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            self._frame_count += 1
            return True
        except (OSError, ValueError) as exc:
            self.warnings.append(f"frames.jsonl 写入失败: {exc}")
            return False

    def flush(self) -> None:
        try:
            if self._frames_fh is not None:
                self._frames_fh.flush()
        except OSError:
            pass

    def maybe_keyframe(
        self,
        color_bgr: Optional[np.ndarray],
        depth_mm: Optional[np.ndarray],
        info: dict[str, Any],
        *,
        force: bool = False,
    ) -> bool:
        """Write ``kf_XXXX/`` on periodic interval, anomaly, or manual force."""
        if self._session_dir is None or self._closed:
            return False
        if self._kf_count >= self._max_kf:
            return False
        now = time.monotonic()
        anomaly = bool(info.get("anomaly"))
        periodic = (now - self._last_kf_mono) >= self._interval_s
        if not (force or anomaly or periodic):
            return False
        reason = str(info.get("reason") or ("anomaly" if anomaly else ("periodic" if periodic else "manual")))
        kf_dir = self._session_dir / "keyframes" / f"kf_{self._kf_count + 1:04d}"
        try:
            kf_dir.mkdir(parents=True, exist_ok=True)
            if color_bgr is not None:
                cv2.imwrite(str(kf_dir / "snapshot.png"), color_bgr)
            if depth_mm is not None:
                cv2.imwrite(str(kf_dir / "depth_mm.png"), depth_mm)
            kf_info = dict(info)
            kf_info["reason"] = reason
            kf_info["seq"] = int(info.get("seq", self._frame_count))
            (kf_dir / "info.json").write_text(
                json.dumps(kf_info, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
        except OSError as exc:
            self.warnings.append(f"关键帧写盘失败: {exc}")
            return False
        self._kf_count += 1
        self._last_kf_mono = now
        self.keyframe_reasons.append(reason)
        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._frames_fh is not None:
                self._frames_fh.flush()
                self._frames_fh.close()
        except OSError:
            pass
        self._frames_fh = None
        if self._session_dir is not None:
            summary = {
                "session_dir": str(self._session_dir),
                "frames": int(self._frame_count),
                "keyframes": int(self._kf_count),
                "keyframe_reasons": list(self.keyframe_reasons),
                "duration_s": round(time.monotonic() - self._t0_mono, 2) if self._t0_mono else 0.0,
                "warnings": list(self.warnings),
            }
            try:
                (self._session_dir / "summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except OSError as exc:
                self.warnings.append(f"summary.json 写盘失败: {exc}")


# ---------------------------------------------------------------------------
# Binary serializer + Async Snapshot Worker
# ---------------------------------------------------------------------------

def _downsample_points(arr: np.ndarray, max_points: int) -> np.ndarray:
    if len(arr) <= max_points:
        return arr.astype(np.float32, copy=False)
    step = float(len(arr)) / float(max_points)
    idx = np.floor(np.arange(max_points) * step).astype(np.int64)
    return arr[idx].astype(np.float32, copy=False)


def pack_scene_binary(
    *,
    seq: int,
    denoised_xyzrgb: np.ndarray,
    raw_xyzrgb: np.ndarray,
    occ_xyzrgb: np.ndarray,
    unk_xyz: np.ndarray,
    esdf_slice: np.ndarray,
    esdf_z_m: float,
    cfg: Scene3DConfig,
) -> bytes:
    """Pack point clouds, voxels, and 2D ESDF slice into an aligned S3D1 binary packet."""
    den = np.ascontiguousarray(denoised_xyzrgb.reshape(-1, 6), dtype=np.float32) if len(denoised_xyzrgb) else np.zeros((0, 6), dtype=np.float32)
    raw = np.ascontiguousarray(raw_xyzrgb.reshape(-1, 6), dtype=np.float32) if len(raw_xyzrgb) else np.zeros((0, 6), dtype=np.float32)
    occ = np.ascontiguousarray(occ_xyzrgb.reshape(-1, 6), dtype=np.float32) if len(occ_xyzrgb) else np.zeros((0, 6), dtype=np.float32)
    unk = np.ascontiguousarray(unk_xyz.reshape(-1, 3), dtype=np.float32) if len(unk_xyz) else np.zeros((0, 3), dtype=np.float32)
    esdf_2d = np.ascontiguousarray(esdf_slice, dtype=np.float32)
    enx, eny = int(esdf_2d.shape[0]), int(esdf_2d.shape[1])

    hdr = BIN_HEADER_STRUCT.pack(
        BIN_MAGIC,
        int(seq) & 0xFFFFFFFF,
        len(den),
        len(raw),
        len(occ),
        len(unk),
        enx,
        eny,
        float(esdf_z_m),
        float(cfg.voxel_size_m),
        float(cfg.workspace_x_m[0]),
        float(cfg.workspace_y_m[0]),
        float(cfg.workspace_x_m[1]),
        float(cfg.workspace_y_m[1]),
    )
    return hdr + den.tobytes() + raw.tobytes() + occ.tobytes() + unk.tobytes() + esdf_2d.tobytes()


@dataclass(frozen=True)
class Scene3DSnapshot:
    """Immutable read-only snapshot produced by ``Scene3DWorker``."""

    seq: int
    stamp_mono: float
    latency_ms: float
    fps: float
    state_dict: dict[str, Any]
    binary_packet: bytes
    mesh_packet: bytes = b""
    plane_stats: dict[str, Any] = field(default_factory=dict)
    objects: list[dict[str, Any]] = field(default_factory=list)
    mesh_rgb_source: Optional[tuple[np.ndarray, np.ndarray]] = None


class Scene3DWorker:
    """Capacity-1 non-blocking 3D modeling daemon thread."""

    def __init__(
        self,
        cfg: Scene3DConfig,
        *,
        robot_model: Optional[RobotModel] = None,
        on_sdk_filter_toggle: Optional[Any] = None,
        initial_sdk_filters_active: Optional[Sequence[str]] = None,
    ) -> None:
        self._base_cfg = replace(cfg)
        self._cfg = replace(cfg)
        self._robot_model = robot_model
        self._on_sdk_filter_toggle = on_sdk_filter_toggle
        self._sdk_filters_enabled = bool(cfg.sdk_depth_filters)
        self._sdk_filters_active: list[str] = (
            [str(x) for x in initial_sdk_filters_active]
            if (self._sdk_filters_enabled and initial_sdk_filters_active)
            else []
        )
        self._show_raw = False
        self._cv = threading.Condition()
        self._closed = False
        self._paused = False
        self._pending: Optional[tuple[Any, ...]] = None
        self._cached_frame: Optional[tuple[Any, ...]] = None
        self._reprocess_requested = False

        self._latest: Optional[Scene3DSnapshot] = None
        self._seq = 0
        self._last_submit_mono = 0.0
        self._last_done_mono = 0.0
        self._fps_ema = 0.0
        self._last_q_prev: Optional[np.ndarray] = None

        self._self_mask = SelfMaskTracker(rows=2)
        self._denoiser = DepthTemporalDenoiser(
            window=self._cfg.temporal_window,
            reset_dq_deg=self._cfg.temporal_reset_dq_deg,
            min_depth_m=self._cfg.min_depth_m,
            max_depth_m=self._cfg.max_depth_m,
            rust_backend=bool(getattr(self._cfg, "rust_backend", False)),
        )
        self._calibrator = DesktopFoundationCalibrator()
        self._empty_ref = EmptyTableReference()
        self._tracker = Object3DTracker()
        self._force_keyframe = False

        self._logger = Scene3DLogger(
            self._cfg.log_dir,
            keyframe_interval_s=self._cfg.log_keyframe_interval_s,
            max_keyframes=self._cfg.log_max_keyframes,
        )
        if cfg.log_enabled:
            self._logger.start()

        self._th = threading.Thread(target=self._run, name="scene-3d-worker", daemon=True)
        self._th.start()

    @property
    def cfg(self) -> Scene3DConfig:
        with self._cv:
            return replace(self._cfg)

    def current_options(self) -> dict[str, Any]:
        with self._cv:
            return self._options_dict_locked()

    def _options_dict_locked(self) -> dict[str, Any]:
        return {
            "show_raw": bool(self._show_raw),
            "enable_temporal": self._cfg.temporal_window > 1,
            "enable_flying": bool(self._cfg.flying_pixel_filter),
            "self_mask_enabled": bool(self._cfg.self_mask_enabled),
            "enable_plane_correction": bool(self._cfg.plane_correction_enabled),
            "plane_refit_exclude_objects": bool(self._cfg.plane_refit_exclude_objects),
            "track_enabled": bool(self._cfg.track_enabled),
            "voxel_size_m": float(self._cfg.voxel_size_m),
            "esdf_slice_z_m": float(self._cfg.esdf_slice_z_m),
            "gripper_mask_bottom_frac": float(self._cfg.gripper_mask_bottom_frac),
            "camera_box_tcp": {
                "size_m": list(self._cfg.camera_box_size_m),
                "center_offset_from_cam_m": list(self._cfg.camera_box_offset_m),
            },
            "sdk_depth_filters": bool(self._sdk_filters_enabled),
            "sdk_filters_active": list(self._sdk_filters_active),
            "mesh_enabled": bool(self._cfg.mesh_enabled),
            "mesh_stride": int(self._cfg.mesh_stride),
            "mesh_shade_mode": str(self._cfg.mesh_shade_mode),
            "edge_filter_mode": str(self._cfg.edge_filter_mode),
            "hide_unconfirmed_tracks": bool(self._cfg.hide_unconfirmed_tracks),
            "log_enabled": bool(self._logger.active),
            "log_frames": int(self._logger.frames_count),
            "log_keyframes": int(self._logger.keyframes_count),
            "log_dir": str(self._logger.session_dir) if self._logger.session_dir is not None else "",
        }

    def update_options(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate & apply live UI option toggles; wakes worker immediately."""
        if not isinstance(patch, dict):
            raise ValueError("options patch must be a dict")
        with self._cv:
            new_cfg = replace(self._cfg)
            show_raw = self._show_raw
            if "show_raw" in patch:
                if not isinstance(patch["show_raw"], bool):
                    raise ValueError("show_raw must be bool")
                show_raw = bool(patch["show_raw"])
            if "enable_temporal" in patch:
                if not isinstance(patch["enable_temporal"], bool):
                    raise ValueError("enable_temporal must be bool")
                new_cfg.temporal_window = max(2, self._base_cfg.temporal_window) if patch["enable_temporal"] else 1
                self._denoiser.window = new_cfg.temporal_window
                if new_cfg.temporal_window == 1:
                    self._denoiser.reset()
            if "enable_flying" in patch:
                if not isinstance(patch["enable_flying"], bool):
                    raise ValueError("enable_flying must be bool")
                new_cfg.flying_pixel_filter = bool(patch["enable_flying"])
            if "self_mask_enabled" in patch:
                if not isinstance(patch["self_mask_enabled"], bool):
                    raise ValueError("self_mask_enabled must be bool")
                new_cfg.self_mask_enabled = bool(patch["self_mask_enabled"])
            if "enable_plane_correction" in patch:
                if not isinstance(patch["enable_plane_correction"], bool):
                    raise ValueError("enable_plane_correction must be bool")
                new_cfg.plane_correction_enabled = bool(patch["enable_plane_correction"])
            if "plane_refit_exclude_objects" in patch:
                if not isinstance(patch["plane_refit_exclude_objects"], bool):
                    raise ValueError("plane_refit_exclude_objects must be bool")
                new_cfg.plane_refit_exclude_objects = bool(patch["plane_refit_exclude_objects"])
            if "track_enabled" in patch:
                if not isinstance(patch["track_enabled"], bool):
                    raise ValueError("track_enabled must be bool")
                new_cfg.track_enabled = bool(patch["track_enabled"])
                if not new_cfg.track_enabled:
                    self._tracker.reset()
            if "voxel_size_m" in patch:
                new_cfg.voxel_size_m = _cfg_num(patch, "voxel_size_m", new_cfg.voxel_size_m, lo=0.003, hi=0.05, where="options")
            if "esdf_slice_z_m" in patch:
                new_cfg.esdf_slice_z_m = _cfg_num(
                    patch, "esdf_slice_z_m", new_cfg.esdf_slice_z_m,
                    lo=new_cfg.workspace_z_m[0], hi=new_cfg.workspace_z_m[1], where="options",
                )
            if "gripper_mask_bottom_frac" in patch:
                new_cfg.gripper_mask_bottom_frac = _cfg_num(
                    patch, "gripper_mask_bottom_frac", new_cfg.gripper_mask_bottom_frac, lo=0.0, hi=0.45, where="options"
                )
            if "camera_box_tcp" in patch:
                cbox = patch["camera_box_tcp"]
                if not isinstance(cbox, dict):
                    raise ValueError("camera_box_tcp must be dict")
                if "size_m" in cbox:
                    new_cfg.camera_box_size_m = _cfg_vec3(cbox, "size_m", new_cfg.camera_box_size_m, "camera_box_tcp", positive=True)
                if "center_offset_from_cam_m" in cbox:
                    new_cfg.camera_box_offset_m = _cfg_vec3(
                        cbox, "center_offset_from_cam_m", new_cfg.camera_box_offset_m, "camera_box_tcp", positive=False
                    )
            if "mesh_enabled" in patch:
                if not isinstance(patch["mesh_enabled"], bool):
                    raise ValueError("mesh_enabled must be bool")
                new_cfg.mesh_enabled = bool(patch["mesh_enabled"])
            if "mesh_stride" in patch:
                new_cfg.mesh_stride = _cfg_num(patch, "mesh_stride", new_cfg.mesh_stride, lo=1, hi=8, where="options", integer=True)
            if "mesh_shade_mode" in patch:
                mode = patch["mesh_shade_mode"]
                if mode not in ("rgb_height", "rgb", "height"):
                    raise ValueError("mesh_shade_mode must be rgb_height|rgb|height")
                new_cfg.mesh_shade_mode = str(mode)
            if "edge_filter_mode" in patch:
                mode = patch["edge_filter_mode"]
                if mode not in ("neighbor_support", "range", "off"):
                    raise ValueError("edge_filter_mode must be neighbor_support|range|off")
                new_cfg.edge_filter_mode = str(mode)
            if "hide_unconfirmed_tracks" in patch:
                if not isinstance(patch["hide_unconfirmed_tracks"], bool):
                    raise ValueError("hide_unconfirmed_tracks must be bool")
                new_cfg.hide_unconfirmed_tracks = bool(patch["hide_unconfirmed_tracks"])
            self._cfg = new_cfg
            self._show_raw = show_raw
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()
            return self._options_dict_locked()

    def set_sdk_depth_filters(self, enabled: bool) -> dict[str, Any]:
        """Hot-swap the Orbbec SDK depth filter chain via the mounted callback.

        Fail-safe: if no callback is mounted or the driver call raises, the
        flag is kept but ``sdk_filters_active`` stays empty — raw depth keeps
        flowing and ``last_frame_meta`` records the degradation.
        """
        enabled = bool(enabled)
        active: list[str] = []
        err: Optional[str] = None
        if enabled and self._on_sdk_filter_toggle is not None:
            try:
                res = self._on_sdk_filter_toggle(True)
                if isinstance(res, (list, tuple)):
                    active = [str(x) for x in res]
            except Exception as exc:  # noqa: BLE001 - fail-safe degrade to raw depth
                err = str(exc)
        elif not enabled and self._on_sdk_filter_toggle is not None:
            try:
                self._on_sdk_filter_toggle(False)
            except Exception:
                pass
        with self._cv:
            self._sdk_filters_enabled = enabled
            self._sdk_filters_active = active if enabled else []
            self._cv.notify_all()
        out = {"enabled": enabled, "active": list(self._sdk_filters_active), "error": err}
        return out

    def sdk_filter_status(self) -> dict[str, Any]:
        with self._cv:
            return {
                "enabled": bool(self._sdk_filters_enabled),
                "active": list(self._sdk_filters_active),
            }

    def logging_status(self) -> dict[str, Any]:
        with self._cv:
            return self._logger.status_dict()

    def start_recording(self) -> dict[str, Any]:
        """Start (or resume) the diagnostic session recorder."""
        with self._cv:
            cfg = self._cfg
            if self._logger._closed or self._logger._session_dir is None:
                self._logger = Scene3DLogger(
                    cfg.log_dir,
                    keyframe_interval_s=cfg.log_keyframe_interval_s,
                    max_keyframes=cfg.log_max_keyframes,
                )
            path = self._logger.start()
            self._cv.notify_all()
            return {"active": self._logger.active, "dir": str(path) if path else ""}

    def stop_recording(self) -> dict[str, Any]:
        """Flush frames.jsonl and write summary.json; session dir is kept."""
        with self._cv:
            self._logger.close()
            self._logger._closed = True
            self._cv.notify_all()
            return self._logger.status_dict()

    def capture_diagnostic_frame(self) -> dict[str, Any]:
        """Force one anomaly keyframe on the next processed frame."""
        with self._cv:
            self._force_keyframe = True
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()
            return {"queued": self._cached_frame is not None}

    def request_self_mask_calib(self) -> None:
        with self._cv:
            self._self_mask.request_calib(self._cfg.ref_frames)
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def clear_self_mask(self) -> None:
        with self._cv:
            self._self_mask.clear_calib()
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def request_empty_table_calib(self) -> None:
        with self._cv:
            self._empty_ref.start_capture(self._cfg.ref_frames)
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def clear_empty_table(self) -> None:
        with self._cv:
            self._empty_ref.clear()
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def submit(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: Optional[np.ndarray],
        q6: Optional[Sequence[float]] = None,
        *,
        grasps: Optional[Sequence[Any]] = None,
        T_hand_eye: Optional[np.ndarray] = None,
        force: bool = False,
    ) -> bool:
        """Capacity-1 non-blocking submission; drops older unconsumed frame."""
        if color_bgr is None or depth_mm is None or K is None:
            return False
        now = time.monotonic()
        with self._cv:
            if self._closed or self._paused:
                return False
            min_dt = 1.0 / max(0.5, float(self._cfg.target_hz))
            if not force and (now - self._last_submit_mono) < min_dt and self._pending is not None:
                return False
            self._last_submit_mono = now
            self._pending = (
                np.asarray(color_bgr).copy(),
                np.asarray(depth_mm).copy(),
                np.asarray(K, dtype=np.float64).copy(),
                None if T_cam2base is None else np.asarray(T_cam2base, dtype=np.float64).copy(),
                None if q6 is None else np.asarray(q6, dtype=np.float64).copy(),
                list(grasps) if grasps is not None else None,
                None if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64).copy(),
            )
            self._cv.notify_all()
            return True

    def get_latest(self) -> Optional[Scene3DSnapshot]:
        with self._cv:
            return self._latest

    def quiesce(self, *, clear_temporal: bool = True) -> None:
        with self._cv:
            self._paused = True
            self._pending = None
            self._reprocess_requested = False
            if clear_temporal:
                self._denoiser.reset()
            self._cv.notify_all()

    def resume(self) -> None:
        with self._cv:
            self._paused = False
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._pending = None
            self._reprocess_requested = False
            self._cv.notify_all()
        try:
            self._logger.close()
        except Exception:
            pass
        if self._th.is_alive() and self._th is not threading.current_thread():
            self._th.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            item: Optional[tuple[Any, ...]] = None
            with self._cv:
                while not self._closed:
                    if self._paused:
                        self._cv.wait()
                        continue
                    if self._pending is not None:
                        item = self._pending
                        self._pending = None
                        self._cached_frame = item
                        self._reprocess_requested = False
                        break
                    if self._reprocess_requested and self._cached_frame is not None:
                        item = self._cached_frame
                        self._reprocess_requested = False
                        break
                    self._cv.wait()
                if self._closed:
                    return
            if item is None:
                continue
            try:
                snap = self._process_item(item)
            except Exception as exc:
                snap = self._error_snapshot(f"建模异常: {exc}")
            with self._cv:
                self._latest = snap

    def _error_snapshot(self, msg: str) -> Scene3DSnapshot:
        with self._cv:
            self._seq += 1
            seq = self._seq
            cfg = replace(self._cfg)
            opts = self._options_dict_locked()
        zero_esdf = np.zeros((2, 2), dtype=np.float32)
        pkt = pack_scene_binary(
            seq=seq,
            denoised_xyzrgb=np.zeros((0, 6), dtype=np.float32),
            raw_xyzrgb=np.zeros((0, 6), dtype=np.float32),
            occ_xyzrgb=np.zeros((0, 6), dtype=np.float32),
            unk_xyz=np.zeros((0, 3), dtype=np.float32),
            esdf_slice=zero_esdf,
            esdf_z_m=cfg.esdf_slice_z_m,
            cfg=cfg,
        )
        return Scene3DSnapshot(
            seq=seq,
            stamp_mono=time.monotonic(),
            latency_ms=0.0,
            fps=0.0,
            state_dict={"seq": seq, "warnings": [msg], "options": opts, "objects": []},
            binary_packet=pkt,
            mesh_packet=empty_mesh_packet(seq),
        )

    def _process_item(self, item: tuple[Any, ...]) -> Scene3DSnapshot:
        t0 = time.perf_counter()
        color_bgr, depth_mm, K_full, T_cb, q6, grasps, T_he = item
        with self._cv:
            cfg = replace(self._cfg)
            show_raw = self._show_raw
            self._seq += 1
            seq = self._seq
            opts = self._options_dict_locked()

        warnings_list: list[str] = []
        stride = max(1, int(cfg.depth_stride))
        mm_s = np.asarray(depth_mm[::stride, ::stride], dtype=np.float32)
        bgr_s = np.asarray(color_bgr[::stride, ::stride], dtype=np.uint8)
        K_s = np.asarray(K_full, dtype=np.float64).copy()
        K_s[0, 0] /= stride
        K_s[1, 1] /= stride
        K_s[0, 2] /= stride
        K_s[1, 2] /= stride

        # Step 1: Self-mask BEFORE min_depth_m clipping (gripper is at 110..175 mm).
        self_mask = self._self_mask.compute(
            mm_s,
            enabled=cfg.self_mask_enabled,
            max_z_m=cfg.self_mask_max_z_m,
            dilate_px=cfg.self_mask_dilate_px,
            bottom_frac=cfg.gripper_mask_bottom_frac,
        )

        # Step 2: Temporal median + adaptive edge filter (neighbor_support|range|off).
        raw_mm_s, raw_valid, med_mm_s, valid_clean, den_stats = self._denoiser.push(
            mm_s,
            q6,
            self_mask=self_mask,
            enable_temporal=(cfg.temporal_window > 1),
            enable_flying=cfg.flying_pixel_filter,
            flying_ks=(3 if stride >= 2 else 5),
            edge_filter=cfg.edge_filter_mode,
            neighbor_tol_mm=cfg.neighbor_tol_mm,
            neighbor_rel_tol=cfg.neighbor_rel_tol,
            neighbor_min_count=cfg.neighbor_min_count,
        )

        T_in = np.eye(4, dtype=np.float64) if T_cb is None else T_cb
        if T_cb is None:
            warnings_list.append("手眼矩阵/机械臂位姿缺失，按相机默认外参显示")

        # Step 3: Two-pass table leveling & MAD QC.
        moved = bool(den_stats.get("motion_reset", False))
        T_corr, plane_base, plane_stats = self._calibrator.calibrate(
            med_mm_s, valid_clean, K_s, T_in, cfg, moved=moved
        )
        if not plane_stats.get("plane_ok") and plane_stats.get("reason"):
            warnings_list.append(f"桌面校准受限: {plane_stats['reason']}")

        resid_mm = plane_stats.get("resid_sigma_mm")
        resid_m = (float(resid_mm) * 0.001) if resid_mm is not None else 0.0
        eff_min_h = max(cfg.object_min_height_m, cfg.height_resid_mult * resid_m)

        # Step 3b: Real ordered RGB-D surface mesh (zero fabricated geometry).
        mesh_verts = np.zeros((0,), dtype=MESH_VERT_DTYPE)
        mesh_tris = np.zeros((0, 3), dtype="<u4")
        mesh_info: dict[str, Any] = {"enabled": bool(cfg.mesh_enabled)}
        mesh_packet = b""
        if cfg.mesh_enabled:
            if getattr(cfg, "rust_backend", False):
                try:
                    from rust_core import require_rust_core  # noqa: PLC0415

                    rc = require_rust_core()
                    raw_pkt, raw_info = rc.build_mesh_packed(
                        np.ascontiguousarray(bgr_s, dtype=np.uint8),
                        np.ascontiguousarray(med_mm_s, dtype=np.float32),
                        np.ascontiguousarray(K_s, dtype=np.float64),
                        np.ascontiguousarray(T_corr, dtype=np.float64),
                        int(cfg.depth_stride),
                        int(cfg.mesh_stride),
                        float(cfg.min_depth_m),
                        float(cfg.max_depth_m),
                        float(cfg.mesh_tear_mm),
                        float(cfg.mesh_tear_rel),
                        (float(cfg.workspace_x_m[0]), float(cfg.workspace_x_m[1])),
                        (float(cfg.workspace_y_m[0]), float(cfg.workspace_y_m[1])),
                        (float(cfg.workspace_z_m[0]), float(cfg.workspace_z_m[1])),
                        np.ascontiguousarray(self_mask, dtype=bool) if self_mask is not None else None,
                        np.ascontiguousarray(valid_clean, dtype=bool) if valid_clean is not None else None,
                        bool(cfg.edge_filter_mode == "neighbor_support"),
                        float(cfg.neighbor_tol_mm),
                        float(cfg.neighbor_rel_tol),
                        int(cfg.neighbor_min_count),
                        float(eff_min_h),
                        int(seq),
                    )
                    mesh_packet = bytes(raw_pkt)
                    mesh_info = dict(raw_info)
                    mesh_info["enabled"] = True
                except Exception as exc:  # noqa: BLE001 - mesh failure must not kill the frame
                    mesh_info = {"enabled": True, "error": str(exc), "n_verts": 0, "n_tris": 0}
                    mesh_packet = pack_mesh_binary(
                        seq=seq, verts=mesh_verts, tris=mesh_tris, eff_min_h_m=float(eff_min_h)
                    )
            else:
                edge_fn = None
                if cfg.edge_filter_mode == "neighbor_support":
                    def edge_fn(mm_arr: np.ndarray, val_arr: np.ndarray) -> np.ndarray:
                        drop = neighbor_support_filter(
                            mm_arr,
                            val_arr,
                            tol_mm=float(cfg.neighbor_tol_mm),
                            rel_tol=float(cfg.neighbor_rel_tol),
                            min_count=int(cfg.neighbor_min_count),
                        )
                        return val_arr & ~drop
                try:
                    mesh_verts, mesh_tris, mesh_info = build_rgbd_surface_mesh(
                        bgr_s,
                        med_mm_s,
                        K_s,
                        T_corr,
                        cfg,
                        self_mask=self_mask,
                        valid_mask=valid_clean,
                        edge_filter_fn=edge_fn,
                        eff_min_h_m=float(eff_min_h),
                    )
                except Exception as exc:  # noqa: BLE001 - mesh failure must not kill the frame
                    mesh_info = {"enabled": True, "error": str(exc), "n_verts": 0, "n_tris": 0}
                    mesh_verts = np.zeros((0,), dtype=MESH_VERT_DTYPE)
                    mesh_tris = np.zeros((0, 3), dtype="<u4")
                mesh_packet = pack_mesh_binary(
                    seq=seq,
                    verts=mesh_verts,
                    tris=mesh_tris,
                    eff_min_h_m=float(eff_min_h),
                )

        # Step 4: Backproject denoised (and optional raw) clouds into corrected world frame.
        vs_c, us_c = np.nonzero(valid_clean)
        if len(us_c) > 0:
            z_c = med_mm_s[vs_c, us_c].astype(np.float64) * 0.001
            pts_w = backproject_pixels(vs_c, us_c, z_c, K_s, T_corr, use_rust=bool(getattr(cfg, "rust_backend", False)))
            rgb_w = bgr_s[vs_c, us_c][:, ::-1].astype(np.float32) * (1.0 / 255.0)
            uv_full = np.column_stack([us_c.astype(np.float32) * stride, vs_c.astype(np.float32) * stride])
            if not cfg.plane_correction_enabled and plane_base is not None and plane_base.get("ok"):
                pn_x, pn_y, pn_z = [float(v) for v in plane_base["n"]]
                if abs(pn_z) > 1e-6:
                    z_tbl = -(pn_x * pts_w[:, 0] + pn_y * pts_w[:, 1] + float(plane_base["d"])) / pn_z
                    heights_w = pts_w[:, 2] - z_tbl
                else:
                    heights_w = pts_w[:, 2]
            else:
                heights_w = pts_w[:, 2]
        else:
            pts_w = np.zeros((0, 3), dtype=np.float64)
            rgb_w = np.zeros((0, 3), dtype=np.float32)
            uv_full = np.zeros((0, 2), dtype=np.float32)
            heights_w = np.zeros((0,), dtype=np.float64)

        if show_raw:
            vs_r, us_r = np.nonzero(raw_valid)
            if len(us_r) > 0:
                z_r = raw_mm_s[vs_r, us_r].astype(np.float64) * 0.001
                pts_r = backproject_pixels(vs_r, us_r, z_r, K_s, T_corr, use_rust=bool(getattr(cfg, "rust_backend", False))).astype(np.float32)
                rgb_r = bgr_s[vs_r, us_r][:, ::-1].astype(np.float32) * (1.0 / 255.0)
                raw_xyzrgb = _downsample_points(np.column_stack([pts_r, rgb_r]), min(16000, cfg.max_render_points))
            else:
                raw_xyzrgb = np.zeros((0, 6), dtype=np.float32)
        else:
            raw_xyzrgb = np.zeros((0, 6), dtype=np.float32)

        # Step 5: Empty-table 5-frame median+MAD reference state machine & drift check.
        nx, ny, _ = cfg.grid_shape()
        if self._empty_ref.state == "collecting" and len(pts_w) > 0:
            xyh = np.column_stack([pts_w[:, 0], pts_w[:, 1], heights_w])
            h_grid = self._empty_ref.build_height_grid(xyh, cfg.workspace_x_m, cfg.workspace_y_m, cfg.voxel_size_m, (nx, ny))
            self._empty_ref.add_frame(h_grid, plane_base)
        if self._empty_ref.check_valid(plane_base, cfg.ref_invalid_normal_deg, cfg.ref_invalid_offset_m):
            warnings_list.append(self._empty_ref.reason)
        elif self._empty_ref.state == "invalidated" and self._empty_ref.reason:
            warnings_list.append(self._empty_ref.reason)

        fg_mask = self._empty_ref.filter_points(pts_w, heights_w, cfg, eff_min_h)
        pts_fg = pts_w[fg_mask]
        rgb_fg = rgb_w[fg_mask]
        h_fg = heights_w[fg_mask]
        uv_fg = uv_full[fg_mask]

        # Step 6: 3D Occupancy + Vectorized Ray Carving + 3D ESDF.
        vox = build_voxel_esdf(pts_fg, rgb_fg, med_mm_s, K_s, T_corr, cfg, eff_min_h, carve_rays=True)

        # Prioritize kept foreground points + workspace-cropped tabletop points for crisp visualization.
        fg_keep = vox["fg_keep"]
        if pts_fg.size > 0 and fg_keep.any():
            fg_render = _downsample_points(
                np.column_stack([pts_fg[fg_keep].astype(np.float32), rgb_fg[fg_keep]]),
                cfg.max_render_points,
            )
        else:
            fg_render = np.zeros((0, 6), dtype=np.float32)
        rem_pts = max(0, int(cfg.max_render_points) - len(fg_render))
        bg_mask = ~fg_mask
        if rem_pts > 0 and bg_mask.any():
            bg_pts = pts_w[bg_mask]
            bg_rgb = rgb_w[bg_mask]
            x0, x1 = float(cfg.workspace_x_m[0]), float(cfg.workspace_x_m[1])
            y0, y1 = float(cfg.workspace_y_m[0]), float(cfg.workspace_y_m[1])
            z0, z1 = float(cfg.workspace_z_m[0]), float(cfg.workspace_z_m[1])
            in_box = (
                (bg_pts[:, 0] >= x0 - 0.04) & (bg_pts[:, 0] <= x1 + 0.06)
                & (bg_pts[:, 1] >= y0 - 0.05) & (bg_pts[:, 1] <= y1 + 0.05)
                & (bg_pts[:, 2] >= z0 - 0.02) & (bg_pts[:, 2] <= z1 + 0.08)
            )
            if in_box.any():
                bg_render = _downsample_points(
                    np.column_stack([bg_pts[in_box].astype(np.float32), bg_rgb[in_box]]),
                    rem_pts,
                )
            else:
                bg_render = np.zeros((0, 6), dtype=np.float32)
        else:
            bg_render = np.zeros((0, 6), dtype=np.float32)

        if len(fg_render) > 0 and len(bg_render) > 0:
            denoised_xyzrgb = np.vstack([fg_render, bg_render])
        elif len(fg_render) > 0:
            denoised_xyzrgb = fg_render
        elif len(bg_render) > 0:
            denoised_xyzrgb = bg_render
        elif len(pts_w) > 0:
            denoised_xyzrgb = _downsample_points(
                np.column_stack([pts_w.astype(np.float32), rgb_w]),
                cfg.max_render_points,
            )
        else:
            denoised_xyzrgb = np.zeros((0, 6), dtype=np.float32)

        # Step 7: Unsupervised 3D objects + Watershed split + Tracker + Guardrails.
        objects = extract_3d_objects(
            vox,
            pts_fg,
            h_fg,
            uv_fg,
            cfg,
            K_full=K_full,
            T_corr=T_corr,
            grasps=grasps,
            tracker=(self._tracker if cfg.track_enabled else None),
            seq=seq,
        )
        # Hide flicker-noise tentative tracks on steady live streams (offline
        # single frames still show them since seq < confirm_n).
        if cfg.hide_unconfirmed_tracks and cfg.track_enabled and seq >= max(1, self._tracker.confirm_n):
            objects = [o for o in objects if bool(o.get("confirmed", True))]

        # Step 8: Robot FK links + Gemini 305 collision box + Frustum (aligned to leveled frame).
        T_level = None
        if plane_stats.get("applied_correction"):
            try:
                T_level = T_corr @ np.linalg.inv(T_in)
            except Exception:
                T_level = None
        robot_vis = build_robot_visual_state(
            q6, T_he, T_corr, K_full, (int(color_bgr.shape[0]), int(color_bgr.shape[1])),
            cfg, robot_model=self._robot_model, T_level=T_level,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        now_mono = time.monotonic()
        if self._last_done_mono > 0.0:
            inst_fps = 1.0 / max(1e-3, now_mono - self._last_done_mono)
            self._fps_ema = inst_fps if self._fps_ema <= 0.0 else (0.75 * self._fps_ema + 0.25 * inst_fps)
        self._last_done_mono = now_mono

        pkt = pack_scene_binary(
            seq=seq,
            denoised_xyzrgb=denoised_xyzrgb,
            raw_xyzrgb=raw_xyzrgb,
            occ_xyzrgb=vox["occ_xyzrgb"],
            unk_xyz=vox["unk_xyz"],
            esdf_slice=vox["esdf_slice"],
            esdf_z_m=float(vox["esdf_slice_z_m"]),
            cfg=cfg,
        )
        calib_prog = self._self_mask.calibrating_progress
        mesh_state: dict[str, Any] = {
            "enabled": bool(cfg.mesh_enabled),
            "stride": int(cfg.mesh_stride),
            "shade_mode": str(cfg.mesh_shade_mode),
            "n_verts": int(mesh_info.get("n_verts", 0)),
            "n_tris": int(mesh_info.get("n_tris", 0)),
            "build_ms": float(mesh_info.get("build_ms", 0.0)),
            "mesh_hw": list(mesh_info.get("mesh_hw", [0, 0])),
            "error": mesh_info.get("error"),
        }
        state_dict = {
            "seq": seq,
            "fps": round(self._fps_ema, 1),
            "latency_ms": round(latency_ms, 1),
            "eff_min_h_mm": round(eff_min_h * 1000.0, 1),
            "workspace": {
                "x_m": list(cfg.workspace_x_m),
                "y_m": list(cfg.workspace_y_m),
                "z_m": list(cfg.workspace_z_m),
                "voxel_size_m": float(cfg.voxel_size_m),
                "esdf_slice_z_m": round(float(vox["esdf_slice_z_m"]), 4),
            },
            "plane": plane_stats,
            "ref": {
                "state": self._empty_ref.state,
                "progress": self._empty_ref.progress,
                "reason": self._empty_ref.reason,
            },
            "self_mask": {
                "enabled": cfg.self_mask_enabled,
                "calibrated": self._self_mask.calibrated,
                "calibrating": (f"{calib_prog[0]}/{calib_prog[1]}" if calib_prog else ""),
                "mask_px": den_stats["self_mask_px"],
            },
            "denoiser": den_stats,
            "mesh": mesh_state,
            "sdk_depth_filters": {
                "enabled": bool(self._sdk_filters_enabled),
                "active": list(self._sdk_filters_active),
            },
            "counts": {
                "denoised_pts": int(len(denoised_xyzrgb)),
                "raw_pts": int(len(raw_xyzrgb)),
                "occ_voxels": int(len(vox["occ_xyzrgb"])),
                "unk_voxels": int(len(vox["unk_xyz"])),
                "objects": len(objects),
                "mesh_verts": int(mesh_info.get("n_verts", 0)),
                "mesh_tris": int(mesh_info.get("n_tris", 0)),
            },
            "objects": objects,
            "robot": robot_vis,
            "options": opts,
            "warnings": warnings_list,
        }

        # 20261129-02: structured diagnostic recording (frames.jsonl + keyframes).
        force_kf = self._force_keyframe
        self._force_keyframe = False
        if self._logger.active:
            log_payload = {
                "seq": seq,
                "wall_ts": time.time(),
                "latency_ms": round(latency_ms, 2),
                "fps": round(self._fps_ema, 1),
                "plane": {
                    "ok": bool(plane_stats.get("plane_ok")),
                    "tilt_deg": plane_stats.get("corrected_tilt_deg"),
                    "resid_sigma_mm": plane_stats.get("resid_sigma_mm"),
                    "applied": bool(plane_stats.get("applied_correction")),
                },
                "denoiser": {
                    "raw_valid": den_stats.get("raw_valid_count"),
                    "denoised_valid": den_stats.get("denoised_valid_count"),
                    "flying_removed": den_stats.get("flying_removed"),
                    "edge_filter_mode": den_stats.get("edge_filter_mode"),
                    "motion_reset": bool(den_stats.get("motion_reset")),
                },
                "mesh": {
                    "stride": int(cfg.mesh_stride),
                    "n_verts": int(mesh_info.get("n_verts", 0)),
                    "n_tris": int(mesh_info.get("n_tris", 0)),
                    "build_ms": float(mesh_info.get("build_ms", 0.0)),
                },
                "sdk_depth_filters": {
                    "enabled": bool(self._sdk_filters_enabled),
                    "active": list(self._sdk_filters_active),
                },
                "counts": state_dict["counts"],
                "objects": [
                    {
                        "id": o.get("id"),
                        "confirmed": bool(o.get("confirmed")),
                        "size_wlh_m": o.get("size_wlh_m"),
                        "n_voxels": o.get("n_voxels"),
                        "top_clipped": bool(o.get("top_clipped")),
                        "transparent_suspect": bool(o.get("transparent_suspect")),
                        "multi_suspect": bool(o.get("multi_suspect")),
                        "semantic_label": o.get("semantic_label"),
                    }
                    for o in objects[:64]
                ],
                "warnings": list(warnings_list),
            }
            self._logger.record_frame(log_payload)
            anomaly = (
                bool(warnings_list)
                or not bool(plane_stats.get("plane_ok"))
                or (bool(cfg.mesh_enabled) and int(mesh_info.get("n_tris", 0)) == 0 and int(den_stats.get("denoised_valid_count", 0)) > 2000)
            )
            self._logger.maybe_keyframe(
                color_bgr,
                depth_mm,
                {
                    "seq": seq,
                    "anomaly": anomaly,
                    "reason": "manual" if force_kf else ("anomaly" if anomaly else "periodic"),
                    "warnings": list(warnings_list),
                    "plane": state_dict["plane"],
                    "mesh": state_dict["mesh"],
                    "counts": state_dict["counts"],
                    # Replay-able by scene_3d_offline_viewer --snapshot <kf_dir>.
                    "K": np.asarray(K_full, dtype=np.float64).tolist(),
                    "T_cam2base": np.asarray(T_corr, dtype=np.float64).tolist(),
                },
                force=force_kf,
            )
            self._logger.flush()

        mesh_rgb_source = None
        if (int(mesh_info.get("n_tris", 0)) > 0 and color_bgr.dtype == np.uint8
                and color_bgr.shape == (*depth_mm.shape, 3)):
            h, w = depth_mm.shape
            # The mesh already lives in the corrected world frame. Project it
            # back into the aligned, full-resolution source image.
            R = T_corr[:3, :3].T
            world_to_cam = np.column_stack((R, -R @ T_corr[:3, 3]))
            pinhole = np.array([
                [K_full[0, 0] / w, 0.0, (K_full[0, 2] + 0.5) / w],
                [0.0, K_full[1, 1] / h, (K_full[1, 2] + 0.5) / h],
                [0.0, 0.0, 1.0],
            ])
            projection = (pinhole @ world_to_cam).astype(np.float32)
            if np.isfinite(projection).all():
                mesh_rgb_source = (color_bgr, projection)

        return Scene3DSnapshot(
            seq=seq,
            stamp_mono=now_mono,
            latency_ms=latency_ms,
            fps=self._fps_ema,
            state_dict=state_dict,
            binary_packet=pkt,
            mesh_packet=mesh_packet,
            plane_stats=plane_stats,
            objects=objects,
            mesh_rgb_source=mesh_rgb_source,
        )
