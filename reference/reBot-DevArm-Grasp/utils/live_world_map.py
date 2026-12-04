"""L1 persistent 3D occupancy world map + strict Python/Rust parity facade.

Task book 20261201-02 (T4/T5) & Batch 3 (N9):
- Maintains a multi-view Log-Odds voxel grid in un-leveled ``T_cam2base_raw``
  frame so objects remain in memory when the wrist camera looks away.
- Enforces a front-of-surface ``no_carve_band_m`` to protect thin walls (e.g.
  5 mm tray walls) from depth jitter across views.
- Gates frame integration by joint velocity ``max_qd_rad_s`` (still / moving /
  skip_fast) and computes lazy 3D EDT / ESDF only when queries/exports arrive.
- Default disabled everywhere; opt-in ``use_rust=True`` verifies
  ``PersistentWorldMapCore`` fail-closed via ``rust_core.require_rust_live_map``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

MAP_UNSEEN = 0
MAP_FREE = 1
MAP_OCC = 2
MAP_SHADOW = 3
MAP_STALE = 4

_WHERE = "scene_3d.persistent_map"


@dataclass(frozen=True)
class LiveWorldMapConfig:
    enabled: bool = False
    voxel_size_m: float = 0.008
    workspace_x_m: tuple[float, float] = (0.14, 0.74)
    workspace_y_m: tuple[float, float] = (-0.46, 0.34)
    workspace_z_m: tuple[float, float] = (-0.02, 0.38)
    min_depth_m: float = 0.14
    max_depth_m: float = 0.95
    l_occ: int = 24
    l_free: int = 18
    l_min: int = -100
    l_max: int = 100
    occ_thresh: int = 20
    free_thresh: int = -15
    no_carve_band_m: float = 0.016
    still_qd_rad_s: float = 0.04
    skip_qd_rad_s: float = 0.80
    moving_weight_scale: float = 0.35
    inflation_m: float = 0.014
    extra_latency_ms: float = 0.0
    memory_tint_scale: float = 0.55
    max_render_voxels: int = 24000

    def grid_shape(self) -> tuple[int, int, int]:
        vs = float(self.voxel_size_m)
        nx = max(1, int(math.ceil((self.workspace_x_m[1] - self.workspace_x_m[0]) / vs)))
        ny = max(1, int(math.ceil((self.workspace_y_m[1] - self.workspace_y_m[0]) / vs)))
        nz = max(1, int(math.ceil((self.workspace_z_m[1] - self.workspace_z_m[0]) / vs)))
        return (nx, ny, nz)


def _bool_val(raw: dict[str, Any], key: str, default: bool) -> bool:
    v = raw.get(key, default)
    if not isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{_WHERE}.{key} must be a bool, got {v!r}")
    return bool(v)


def _num_val(
    raw: dict[str, Any],
    key: str,
    default: float,
    *,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    integer: bool = False,
) -> Any:
    v = raw.get(key, default)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{_WHERE}.{key} must be a finite number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{_WHERE}.{key} must be finite, got {v!r}")
    if integer and not isinstance(v, (int, np.integer)) and not f.is_integer():
        raise ValueError(f"{_WHERE}.{key} must be an integer, got {v!r}")
    if lo is not None and f < lo:
        raise ValueError(f"{_WHERE}.{key} must be >= {lo}, got {v!r}")
    if hi is not None and f > hi:
        raise ValueError(f"{_WHERE}.{key} must be <= {hi}, got {v!r}")
    return int(round(f)) if integer else f


def _bounds_val(raw: dict[str, Any], key: str, default: tuple[float, float]) -> tuple[float, float]:
    v = raw.get(key, default)
    if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
        raise ValueError(f"{_WHERE}.{key} must be [lo, hi], got {v!r}")
    items = list(v)
    if len(items) != 2:
        raise ValueError(f"{_WHERE}.{key} must have length 2, got {v!r}")
    out: list[float] = []
    for it in items:
        if isinstance(it, (bool, np.bool_)) or not isinstance(it, (int, float, np.integer, np.floating)):
            raise ValueError(f"{_WHERE}.{key} must contain finite numbers, got {v!r}")
        f = float(it)
        if not math.isfinite(f):
            raise ValueError(f"{_WHERE}.{key} must be finite, got {v!r}")
        out.append(f)
    if not (out[0] < out[1]):
        raise ValueError(f"{_WHERE}.{key} requires lo < hi, got {v!r}")
    return (out[0], out[1])


def parse_live_world_map_config(raw: Any) -> LiveWorldMapConfig:
    """Strict fail-closed parser for ``scene_3d.persistent_map``."""
    if raw is None:
        raw_d: dict[str, Any] = {}
    elif isinstance(raw, dict):
        raw_d = dict(raw)
    else:
        raise ValueError(f"{_WHERE} must be a mapping, got {type(raw).__name__}")

    allowed = set(LiveWorldMapConfig.__dataclass_fields__)
    unknown = sorted(set(raw_d) - allowed)
    if unknown:
        raise ValueError(f"{_WHERE} unknown key(s): {', '.join(unknown)}")

    cfg = LiveWorldMapConfig(
        enabled=_bool_val(raw_d, "enabled", LiveWorldMapConfig.enabled),
        voxel_size_m=_num_val(raw_d, "voxel_size_m", LiveWorldMapConfig.voxel_size_m, lo=0.004, hi=0.025),
        workspace_x_m=_bounds_val(raw_d, "workspace_x_m", LiveWorldMapConfig.workspace_x_m),
        workspace_y_m=_bounds_val(raw_d, "workspace_y_m", LiveWorldMapConfig.workspace_y_m),
        workspace_z_m=_bounds_val(raw_d, "workspace_z_m", LiveWorldMapConfig.workspace_z_m),
        min_depth_m=_num_val(raw_d, "min_depth_m", LiveWorldMapConfig.min_depth_m, lo=0.02, hi=2.0),
        max_depth_m=_num_val(raw_d, "max_depth_m", LiveWorldMapConfig.max_depth_m, lo=0.10, hi=5.0),
        l_occ=_num_val(raw_d, "l_occ", LiveWorldMapConfig.l_occ, lo=1, hi=100, integer=True),
        l_free=_num_val(raw_d, "l_free", LiveWorldMapConfig.l_free, lo=1, hi=100, integer=True),
        l_min=_num_val(raw_d, "l_min", LiveWorldMapConfig.l_min, lo=-127, hi=-1, integer=True),
        l_max=_num_val(raw_d, "l_max", LiveWorldMapConfig.l_max, lo=1, hi=127, integer=True),
        occ_thresh=_num_val(raw_d, "occ_thresh", LiveWorldMapConfig.occ_thresh, lo=1, hi=127, integer=True),
        free_thresh=_num_val(raw_d, "free_thresh", LiveWorldMapConfig.free_thresh, lo=-127, hi=-1, integer=True),
        no_carve_band_m=_num_val(raw_d, "no_carve_band_m", LiveWorldMapConfig.no_carve_band_m, lo=0.0, hi=0.10),
        still_qd_rad_s=_num_val(raw_d, "still_qd_rad_s", LiveWorldMapConfig.still_qd_rad_s, lo=0.0, hi=2.0),
        skip_qd_rad_s=_num_val(raw_d, "skip_qd_rad_s", LiveWorldMapConfig.skip_qd_rad_s, lo=0.01, hi=10.0),
        moving_weight_scale=_num_val(raw_d, "moving_weight_scale", LiveWorldMapConfig.moving_weight_scale, lo=0.0, hi=1.0),
        inflation_m=_num_val(raw_d, "inflation_m", LiveWorldMapConfig.inflation_m, lo=0.0, hi=0.040),
        extra_latency_ms=_num_val(raw_d, "extra_latency_ms", LiveWorldMapConfig.extra_latency_ms, lo=0.0, hi=100.0),
        memory_tint_scale=_num_val(raw_d, "memory_tint_scale", LiveWorldMapConfig.memory_tint_scale, lo=0.0, hi=1.0),
        max_render_voxels=_num_val(raw_d, "max_render_voxels", LiveWorldMapConfig.max_render_voxels, lo=100, hi=500000, integer=True),
    )

    if cfg.min_depth_m >= cfg.max_depth_m:
        raise ValueError(f"{_WHERE}.min_depth_m must be < max_depth_m")
    if cfg.still_qd_rad_s > cfg.skip_qd_rad_s:
        raise ValueError(f"{_WHERE}.still_qd_rad_s must be <= skip_qd_rad_s")
    if cfg.no_carve_band_m < 1.5 * cfg.voxel_size_m - 1e-12:
        raise ValueError(
            f"{_WHERE}.no_carve_band_m ({cfg.no_carve_band_m}) must be >= 1.5 * voxel_size_m ({1.5 * cfg.voxel_size_m})"
        )
    return cfg


def _validate_k_t(K: Any, T: Any) -> tuple[np.ndarray, np.ndarray]:
    k_arr = np.asarray(K, dtype=np.float64)
    t_arr = np.asarray(T, dtype=np.float64)
    if k_arr.shape != (3, 3) or not np.all(np.isfinite(k_arr)):
        raise ValueError("K must have finite shape (3, 3)")
    if abs(float(k_arr[0, 0])) <= 1e-12 or abs(float(k_arr[1, 1])) <= 1e-12:
        raise ValueError("K must have non-zero fx/fy")
    if t_arr.shape != (4, 4) or not np.all(np.isfinite(t_arr)):
        raise ValueError("T_cam2base_raw must have finite shape (4, 4)")
    return k_arr, t_arr


class PyPersistentWorldMap:
    """Pure Python/NumPy/SciPy reference implementation of the multi-view Log-Odds map."""

    def __init__(self, cfg: LiveWorldMapConfig) -> None:
        self.cfg = cfg
        self.nx, self.ny, self.nz = cfg.grid_shape()
        self.total = self.nx * self.ny * self.nz
        self.vs = float(cfg.voxel_size_m)
        self.origin = np.array(
            [float(cfg.workspace_x_m[0]), float(cfg.workspace_y_m[0]), float(cfg.workspace_z_m[0])],
            dtype=np.float64,
        )
        cx = self.origin[0] + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.vs
        cy = self.origin[1] + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.vs
        cz = self.origin[2] + (np.arange(self.nz, dtype=np.float64) + 0.5) * self.vs
        gx, gy, gz = np.meshgrid(cx, cy, cz, indexing="ij")
        self._centers = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        self.log_odds = np.zeros(self.total, dtype=np.int8)
        self.state = np.full(self.total, MAP_UNSEEN, dtype=np.uint8)
        self.rgb = np.zeros((self.total, 3), dtype=np.uint8)
        self.last_seen_seq = np.zeros(self.total, dtype=np.uint32)
        self.occ_inflated = np.zeros(self.total, dtype=bool)
        self.esdf_m = np.ones(self.total, dtype=np.float32)
        self.dirty_edt = False
        self.seq = 0
        self.n_skipped_fast = 0
        self.last_integrate_ms = 0.0
        self.last_edt_ms = 0.0

    def integrate_frame(
        self,
        depth_mm: np.ndarray,
        color_bgr: Optional[np.ndarray],
        K: np.ndarray,
        T_cam2base_raw: np.ndarray,
        *,
        self_mask: Optional[np.ndarray] = None,
        max_qd_rad_s: Optional[float] = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        dm = np.asarray(depth_mm, dtype=np.float64)
        if dm.ndim != 2 or dm.size == 0:
            raise ValueError("depth_mm must be non-empty 2D")
        h, w = dm.shape
        K_arr, T_arr = _validate_k_t(K, T_cam2base_raw)
        bgr = None
        if color_bgr is not None:
            bgr = np.asarray(color_bgr, dtype=np.uint8)
            if bgr.shape != (h, w, 3):
                raise ValueError("color_bgr shape must match depth_mm (H, W, 3)")
        sm = np.zeros((h, w), dtype=bool)
        if self_mask is not None:
            sm_a = np.asarray(self_mask, dtype=bool)
            if sm_a.shape != (h, w):
                raise ValueError("self_mask shape must match depth_mm")
            sm = sm_a

        if max_qd_rad_s is not None and math.isfinite(float(max_qd_rad_s)) and float(max_qd_rad_s) > float(self.cfg.skip_qd_rad_s):
            self.n_skipped_fast += 1
            ms = (time.perf_counter() - t0) * 1000.0
            return {
                "mode": "skipped",
                "weight": 0.0,
                "seq": int(self.seq),
                "n_occ_cells": int(np.count_nonzero(self.state == MAP_OCC)),
                "n_free_cells": int(np.count_nonzero(self.state == MAP_FREE)),
                "n_skipped_fast": int(self.n_skipped_fast),
                "integrate_ms": float(ms),
            }

        if max_qd_rad_s is not None and math.isfinite(float(max_qd_rad_s)) and float(max_qd_rad_s) > float(self.cfg.still_qd_rad_s):
            mode = "moving"
            weight = float(self.cfg.moving_weight_scale)
        else:
            mode = "still"
            weight = 1.0

        d_occ = int(round(self.cfg.l_occ * weight))
        d_free = int(round(self.cfg.l_free * weight))
        self.seq += 1
        cur_seq = int(self.seq)

        dm_m = dm * 0.001
        valid_img = np.isfinite(dm_m) & (dm_m >= float(self.cfg.min_depth_m)) & (dm_m <= float(self.cfg.max_depth_m)) & (~sm)

        R, t = T_arr[:3, :3], T_arr[:3, 3]
        pc = (self._centers - t[None, :]) @ R
        zc = pc[:, 2]
        fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
        cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
        with np.errstate(divide="ignore", invalid="ignore"):
            uf = fx * pc[:, 0] / zc + cx
            vf = fy * pc[:, 1] / zc + cy
        fin = np.isfinite(uf) & np.isfinite(vf) & (zc > 1e-9)
        ui = np.zeros(self.total, dtype=np.int64)
        vi = np.zeros(self.total, dtype=np.int64)
        ui[fin] = np.floor(uf[fin] + 0.5).astype(np.int64)
        vi[fin] = np.floor(vf[fin] + 0.5).astype(np.int64)
        in_img = fin & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)

        flat_valid = valid_img.reshape(-1)
        flat_depth = dm_m.reshape(-1)
        pix = vi * w + ui
        obs = in_img.copy()
        obs[in_img] = flat_valid[pix[in_img]]

        tau = 0.5 * self.vs
        dz = np.zeros(self.total, dtype=np.float64)
        dz[obs] = zc[obs] - flat_depth[pix[obs]]

        hit_mask = obs & (np.abs(dz) <= tau)
        free_mask = obs & (dz < -float(self.cfg.no_carve_band_m))
        shadow_mask = obs & (dz > tau)

        l_min = int(self.cfg.l_min)
        l_max = int(self.cfg.l_max)
        lo_i32 = self.log_odds.astype(np.int32)
        if np.any(hit_mask):
            lo_i32[hit_mask] = np.clip(lo_i32[hit_mask] + d_occ, l_min, l_max)
            self.last_seen_seq[hit_mask] = cur_seq
            if bgr is not None:
                bgr_flat = bgr.reshape(-1, 3)
                self.rgb[hit_mask] = bgr_flat[pix[hit_mask]][:, ::-1]
        if np.any(free_mask):
            lo_i32[free_mask] = np.clip(lo_i32[free_mask] - d_free, l_min, l_max)
            self.last_seen_seq[free_mask] = cur_seq

        hit_this_frame = hit_mask.copy()
        hv, hu = np.nonzero(valid_img)
        if len(hv):
            zh = dm_m[hv, hu]
            xc = (hu.astype(np.float64) - cx) * zh / fx
            yc = (hv.astype(np.float64) - cy) * zh / fy
            p_base = np.column_stack([xc, yc, zh]) @ R.T + t[None, :]
            idx3 = np.floor((p_base - self.origin[None, :]) / self.vs).astype(np.int64)
            in_ws = (
                (idx3[:, 0] >= 0) & (idx3[:, 0] < self.nx)
                & (idx3[:, 1] >= 0) & (idx3[:, 1] < self.ny)
                & (idx3[:, 2] >= 0) & (idx3[:, 2] < self.nz)
            )
            if np.any(in_ws):
                flat_h = (idx3[in_ws, 0] * self.ny + idx3[in_ws, 1]) * self.nz + idx3[in_ws, 2]
                need = ~hit_this_frame[flat_h]
                if np.any(need):
                    flat_new = flat_h[need]
                    uniq_f, first_pos = np.unique(flat_new, return_index=True)
                    hit_this_frame[uniq_f] = True
                    lo_i32[uniq_f] = np.clip(lo_i32[uniq_f] + d_occ, l_min, l_max)
                    self.last_seen_seq[uniq_f] = cur_seq
                    if bgr is not None:
                        hv_need = hv[in_ws][need][first_pos]
                        hu_need = hu[in_ws][need][first_pos]
                        self.rgb[uniq_f] = bgr[hv_need, hu_need][:, ::-1]

        self.log_odds = lo_i32.astype(np.int8)
        was_occ = self.state == MAP_OCC
        new_state = self.state.copy()
        new_state[lo_i32 >= int(self.cfg.occ_thresh)] = MAP_OCC
        new_state[lo_i32 <= int(self.cfg.free_thresh)] = MAP_FREE
        mid_unseen = (lo_i32 < int(self.cfg.occ_thresh)) & (lo_i32 > int(self.cfg.free_thresh)) & (self.state == MAP_UNSEEN) & shadow_mask
        new_state[mid_unseen] = MAP_SHADOW
        self.state = new_state
        is_occ = self.state == MAP_OCC
        if not np.array_equal(was_occ, is_occ):
            self.dirty_edt = True

        ms = (time.perf_counter() - t0) * 1000.0
        self.last_integrate_ms = ms
        return {
            "mode": mode,
            "weight": float(weight),
            "seq": int(self.seq),
            "n_occ_cells": int(np.count_nonzero(is_occ)),
            "n_free_cells": int(np.count_nonzero(self.state == MAP_FREE)),
            "n_skipped_fast": int(self.n_skipped_fast),
            "integrate_ms": float(ms),
        }

    def _obb_mask(self, r_mat: Any, center: Sequence[float], size_m: Sequence[float]) -> np.ndarray:
        R = np.asarray(r_mat, dtype=np.float64)
        c = np.asarray(center, dtype=np.float64)
        s = np.asarray(size_m, dtype=np.float64)
        if R.shape != (3, 3) or c.shape != (3,) or s.shape != (3,):
            raise ValueError("OBB args must be R(3,3), center(3), size_m(3)")
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(c)) and np.all(np.isfinite(s))):
            raise ValueError("OBB args must be finite")
        tol = s * 0.5 + 0.5 * self.vs
        local = (self._centers - c[None, :]) @ R
        return (
            (np.abs(local[:, 0]) <= tol[0] + 1e-12)
            & (np.abs(local[:, 1]) <= tol[1] + 1e-12)
            & (np.abs(local[:, 2]) <= tol[2] + 1e-12)
        )

    def carve_obb(self, r_mat: Any, center: Sequence[float], size_m: Sequence[float]) -> None:
        m = self._obb_mask(r_mat, center, size_m)
        if np.any(m):
            self.log_odds[m] = int(self.cfg.l_min)
            self.state[m] = MAP_FREE
            self.last_seen_seq[m] = int(self.seq)
            self.dirty_edt = True

    def stamp_obb(
        self, r_mat: Any, center: Sequence[float], size_m: Sequence[float], *, rgb: tuple[int, int, int] = (220, 140, 40)
    ) -> None:
        m = self._obb_mask(r_mat, center, size_m)
        if np.any(m):
            self.log_odds[m] = int(self.cfg.l_max)
            self.state[m] = MAP_OCC
            self.rgb[m] = np.array([int(rgb[0]), int(rgb[1]), int(rgb[2])], dtype=np.uint8)
            self.last_seen_seq[m] = int(self.seq)
            self.dirty_edt = True

    def mark_stale_box(self, lo_xyz: Sequence[float], hi_xyz: Sequence[float]) -> int:
        lo = np.asarray(lo_xyz, dtype=np.float64)
        hi = np.asarray(hi_xyz, dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("lo_xyz and hi_xyz must be finite 3D vectors")
        in_box = np.all((self._centers >= lo[None, :]) & (self._centers <= hi[None, :]), axis=1)
        active = (self.state == MAP_OCC) | (self.state == MAP_FREE)
        m = in_box & active
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            if np.any(m & (self.state == MAP_OCC)):
                self.dirty_edt = True
            self.state[m] = MAP_STALE
            self.log_odds[m] = 0
        return cnt

    def _ensure_edt(self) -> None:
        if not self.dirty_edt:
            return
        t0 = time.perf_counter()
        occ3 = (self.state == MAP_OCC).reshape((self.nx, self.ny, self.nz))
        if np.any(occ3):
            dist = ndi.distance_transform_edt(~occ3, sampling=self.vs)
            d_flat = dist.reshape(-1)
            self.esdf_m = d_flat.astype(np.float32)
            self.occ_inflated = d_flat <= (float(self.cfg.inflation_m) + 1e-12)
        else:
            self.esdf_m.fill(1.0)
            self.occ_inflated.fill(False)
        self.dirty_edt = False
        self.last_edt_ms = (time.perf_counter() - t0) * 1000.0

    def query_obb_batch(
        self,
        r_mats: np.ndarray,
        centers: np.ndarray,
        sizes: np.ndarray,
        *,
        use_inflated: bool = True,
    ) -> np.ndarray:
        self._ensure_edt()
        rm = np.asarray(r_mats, dtype=np.float64)
        ct = np.asarray(centers, dtype=np.float64)
        sz = np.asarray(sizes, dtype=np.float64)
        n = rm.shape[0]
        if rm.ndim != 3 or rm.shape[1:] != (3, 3) or ct.shape != (n, 3) or sz.shape != (n, 3):
            raise ValueError("r_mats (N,3,3), centers (N,3), sizes (N,3) shape mismatch")
        q_grid = self.state.copy()
        if use_inflated:
            q_grid[self.occ_inflated] = MAP_OCC
        out = np.zeros((n, 6), dtype=np.int64)
        dims = np.array([self.nx, self.ny, self.nz], dtype=np.int64)
        for idx in range(n):
            R = rm[idx]
            c = ct[idx]
            s = sz[idx]
            tol = s * 0.5 + 0.5 * self.vs
            wh = np.abs(R) @ tol
            lo = np.ceil((c - wh - self.origin) / self.vs - 0.5 - 1e-9).astype(np.int64)
            hi = np.floor((c + wh - self.origin) / self.vs - 0.5 + 1e-9).astype(np.int64)
            if np.any(hi < lo):
                out[idx, 4] = 1
                continue
            ii = np.arange(int(lo[0]), int(hi[0]) + 1, dtype=np.int64)
            jj = np.arange(int(lo[1]), int(hi[1]) + 1, dtype=np.int64)
            kk = np.arange(int(lo[2]), int(hi[2]) + 1, dtype=np.int64)
            gi, gj, gk = np.meshgrid(ii, jj, kk, indexing="ij")
            gi, gj, gk = gi.ravel(), gj.ravel(), gk.ravel()
            dx = self.origin[0] + (gi + 0.5) * self.vs - c[0]
            dy = self.origin[1] + (gj + 0.5) * self.vs - c[1]
            dz = self.origin[2] + (gk + 0.5) * self.vs - c[2]
            loc = np.column_stack([dx, dy, dz]) @ R
            inter = (
                (np.abs(loc[:, 0]) <= tol[0] + 1e-12)
                & (np.abs(loc[:, 1]) <= tol[1] + 1e-12)
                & (np.abs(loc[:, 2]) <= tol[2] + 1e-12)
            )
            n_int = int(np.count_nonzero(inter))
            if n_int == 0:
                out[idx, 4] = 1
                continue
            gi, gj, gk = gi[inter], gj[inter], gk[inter]
            in_g = (gi >= 0) & (gi < dims[0]) & (gj >= 0) & (gj < dims[1]) & (gk >= 0) & (gk < dims[2])
            out_cnt = int(np.count_nonzero(~in_g))
            if np.any(in_g):
                flat_i = (gi[in_g] * self.ny + gj[in_g]) * self.nz + gk[in_g]
                vals = q_grid[flat_i]
                f_cnt = int(np.count_nonzero(vals == MAP_FREE))
                o_cnt = int(np.count_nonzero(vals == MAP_OCC))
                s_cnt = int(np.count_nonzero(vals == MAP_SHADOW))
                u_cnt = int(vals.size - f_cnt - o_cnt - s_cnt)
            else:
                f_cnt = o_cnt = s_cnt = u_cnt = 0
            out[idx] = [f_cnt, o_cnt, s_cnt, u_cnt, out_cnt, n_int]
        return out

    def export_display(
        self,
        esdf_slice_z_m: float = 0.060,
        *,
        T_level: Optional[np.ndarray] = None,
        min_height_m: float = 0.009,
    ) -> dict[str, Any]:
        if not math.isfinite(float(esdf_slice_z_m)) or not math.isfinite(float(min_height_m)):
            raise ValueError("esdf_slice_z_m and min_height_m must be finite")
        tl = None
        if T_level is not None:
            tl = np.asarray(T_level, dtype=np.float64)
            if tl.shape != (4, 4) or not np.all(np.isfinite(tl)):
                raise ValueError("T_level must have finite shape (4, 4)")

        self._ensure_edt()
        occ_idx = np.nonzero((self.state == MAP_OCC) & (self._centers[:, 2] >= float(min_height_m)))[0]
        if len(occ_idx) > int(self.cfg.max_render_voxels):
            step = max(1, len(occ_idx) // int(self.cfg.max_render_voxels))
            occ_idx = occ_idx[::step]
        if len(occ_idx):
            pts_o = self._centers[occ_idx]
            if tl is not None:
                pts_o = pts_o @ tl[:3, :3].T + tl[:3, 3]
            cols = self.rgb[occ_idx].astype(np.float32) * (1.0 / 255.0)
            mem = self.last_seen_seq[occ_idx] < int(self.seq)
            if np.any(mem):
                tint = np.float32(self.cfg.memory_tint_scale)
                cols[mem, 0] = np.clip(cols[mem, 0] * tint * np.float32(0.85), 0.0, 1.0)
                cols[mem, 1] = np.clip(cols[mem, 1] * tint * np.float32(0.95), 0.0, 1.0)
                cols[mem, 2] = np.clip(cols[mem, 2] * tint + np.float32(0.14), 0.0, 1.0)
            occ_xyzrgb = np.column_stack([pts_o.astype(np.float32), cols]).astype(np.float32)
        else:
            occ_xyzrgb = np.zeros((0, 6), dtype=np.float32)

        unk_idx = np.nonzero(self.state == MAP_SHADOW)[0]
        if len(unk_idx) > 35000:
            step = max(1, len(unk_idx) // 35000)
            unk_idx = unk_idx[::step]
        if len(unk_idx):
            pts_u = self._centers[unk_idx]
            if tl is not None:
                pts_u = pts_u @ tl[:3, :3].T + tl[:3, 3]
            unk_xyz = pts_u.astype(np.float32)
        else:
            unk_xyz = np.zeros((0, 3), dtype=np.float32)

        iz = int(np.clip(np.rint((float(esdf_slice_z_m) - self.origin[2]) / self.vs - 0.5), 0, self.nz - 1))
        slice_z_actual = float(self.origin[2] + (iz + 0.5) * self.vs)
        esdf_slice = self.esdf_m.reshape((self.nx, self.ny, self.nz))[:, :, iz].copy()
        return {
            "occ_xyzrgb": np.ascontiguousarray(occ_xyzrgb, dtype=np.float32),
            "unk_xyz": np.ascontiguousarray(unk_xyz, dtype=np.float32),
            "esdf_slice": np.ascontiguousarray(esdf_slice, dtype=np.float32),
            "esdf_slice_z_m": slice_z_actual,
        }

    def reset(self) -> None:
        self.log_odds.fill(0)
        self.state.fill(MAP_UNSEEN)
        self.rgb.fill(0)
        self.last_seen_seq.fill(0)
        self.occ_inflated.fill(False)
        self.esdf_m.fill(1.0)
        self.dirty_edt = False
        self.seq = 0
        self.n_skipped_fast = 0

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "python",
            "seq": int(self.seq),
            "shape": [self.nx, self.ny, self.nz],
            "voxels": int(self.total),
            "unseen": int(np.count_nonzero(self.state == MAP_UNSEEN)),
            "free": int(np.count_nonzero(self.state == MAP_FREE)),
            "occ": int(np.count_nonzero(self.state == MAP_OCC)),
            "shadow": int(np.count_nonzero(self.state == MAP_SHADOW)),
            "stale": int(np.count_nonzero(self.state == MAP_STALE)),
            "n_skipped_fast": int(self.n_skipped_fast),
            "dirty_edt": bool(self.dirty_edt),
            "last_integrate_ms": float(self.last_integrate_ms),
            "last_edt_ms": float(self.last_edt_ms),
        }

    def snapshot_arrays(self) -> dict[str, Any]:
        return {
            "log_odds": self.log_odds.copy(),
            "state": self.state.copy(),
            "last_seen_seq": self.last_seen_seq.copy(),
            "shape": [self.nx, self.ny, self.nz],
        }


class PersistentWorldMap:
    """Unified multi-view world map facade (Python baseline default; Rust opt-in)."""

    def __init__(self, cfg: LiveWorldMapConfig, *, use_rust: bool = False) -> None:
        self.cfg = cfg
        self.use_rust = bool(use_rust)
        if self.use_rust:
            from rust_core import require_rust_live_map  # noqa: PLC0415

            rc = require_rust_live_map()
            self._impl: Any = rc.PersistentWorldMapCore(
                (float(cfg.workspace_x_m[0]), float(cfg.workspace_x_m[1])),
                (float(cfg.workspace_y_m[0]), float(cfg.workspace_y_m[1])),
                (float(cfg.workspace_z_m[0]), float(cfg.workspace_z_m[1])),
                float(cfg.voxel_size_m),
                float(cfg.min_depth_m),
                float(cfg.max_depth_m),
                int(cfg.l_occ),
                int(cfg.l_free),
                int(cfg.l_min),
                int(cfg.l_max),
                int(cfg.occ_thresh),
                int(cfg.free_thresh),
                float(cfg.no_carve_band_m),
                float(cfg.still_qd_rad_s),
                float(cfg.skip_qd_rad_s),
                float(cfg.moving_weight_scale),
                float(cfg.inflation_m),
                float(cfg.memory_tint_scale),
                int(cfg.max_render_voxels),
            )
        else:
            self._impl = PyPersistentWorldMap(cfg)

    def integrate_frame(
        self,
        depth_mm: np.ndarray,
        color_bgr: Optional[np.ndarray],
        K: np.ndarray,
        T_cam2base_raw: np.ndarray,
        *,
        self_mask: Optional[np.ndarray] = None,
        max_qd_rad_s: Optional[float] = None,
    ) -> dict[str, Any]:
        if self.use_rust:
            dm = np.ascontiguousarray(depth_mm, dtype=np.float64)
            bgr = None if color_bgr is None else np.ascontiguousarray(color_bgr, dtype=np.uint8)
            sm = None if self_mask is None else np.ascontiguousarray(self_mask, dtype=bool)
            qd = None if max_qd_rad_s is None else float(max_qd_rad_s)
            return dict(
                self._impl.integrate_frame(
                    dm, bgr, np.ascontiguousarray(K, dtype=np.float64),
                    np.ascontiguousarray(T_cam2base_raw, dtype=np.float64), sm, qd,
                )
            )
        return self._impl.integrate_frame(
            depth_mm, color_bgr, K, T_cam2base_raw, self_mask=self_mask, max_qd_rad_s=max_qd_rad_s
        )

    def carve_obb(self, r_mat: Any, center: Sequence[float], size_m: Sequence[float]) -> None:
        if self.use_rust:
            self._impl.carve_obb(
                np.ascontiguousarray(r_mat, dtype=np.float64),
                tuple(float(v) for v in center),
                tuple(float(v) for v in size_m),
            )
        else:
            self._impl.carve_obb(r_mat, center, size_m)

    def stamp_obb(
        self, r_mat: Any, center: Sequence[float], size_m: Sequence[float], *, rgb: tuple[int, int, int] = (220, 140, 40)
    ) -> None:
        if self.use_rust:
            self._impl.stamp_obb(
                np.ascontiguousarray(r_mat, dtype=np.float64),
                tuple(float(v) for v in center),
                tuple(float(v) for v in size_m),
                tuple(int(v) for v in rgb),
            )
        else:
            self._impl.stamp_obb(r_mat, center, size_m, rgb=rgb)

    def mark_stale_box(self, lo_xyz: Sequence[float], hi_xyz: Sequence[float]) -> int:
        if self.use_rust:
            return int(self._impl.mark_stale_box(tuple(float(v) for v in lo_xyz), tuple(float(v) for v in hi_xyz)))
        return self._impl.mark_stale_box(lo_xyz, hi_xyz)

    def query_obb_batch(
        self,
        r_mats: np.ndarray,
        centers: np.ndarray,
        sizes: np.ndarray,
        *,
        use_inflated: bool = True,
    ) -> np.ndarray:
        if self.use_rust:
            return np.asarray(
                self._impl.query_obb_batch(
                    np.ascontiguousarray(r_mats, dtype=np.float64),
                    np.ascontiguousarray(centers, dtype=np.float64),
                    np.ascontiguousarray(sizes, dtype=np.float64),
                    bool(use_inflated),
                ),
                dtype=np.int64,
            )
        return self._impl.query_obb_batch(r_mats, centers, sizes, use_inflated=use_inflated)

    def export_display(
        self,
        esdf_slice_z_m: float = 0.060,
        *,
        T_level: Optional[np.ndarray] = None,
        min_height_m: float = 0.009,
    ) -> dict[str, Any]:
        if self.use_rust:
            tl = None if T_level is None else np.ascontiguousarray(T_level, dtype=np.float64)
            return dict(self._impl.export_display(float(esdf_slice_z_m), tl, float(min_height_m)))
        return self._impl.export_display(esdf_slice_z_m, T_level=T_level, min_height_m=min_height_m)

    def reset(self) -> None:
        self._impl.reset()

    def stats(self) -> dict[str, Any]:
        return dict(self._impl.stats())

    def snapshot_arrays(self) -> dict[str, Any]:
        return dict(self._impl.snapshot_arrays())
