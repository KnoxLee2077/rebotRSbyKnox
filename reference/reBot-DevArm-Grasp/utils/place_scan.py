"""L3 empty-gripper static place-scan configuration, temporal depth fusion, and cache rules.

Task book 20261201-01 T2A.1 (pure stdlib + NumPy; zero imports from other ``utils.*``
modules so L3 layering stays acyclic).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

_ALLOWED_SCAN_KEYS = frozenset({
    "mode",
    "frames",
    "drain_frames",
    "dwell_s",
    "capture_timeout_s",
    "max_tcp_drift_mm",
    "max_joint_drift_deg",
    "rescan_every_n",
    "max_age_s",
    "distance_range_m",
    "backoff_range_m",
    "z_range_m",
    "tilt_deg",
    "tilt_backtrack_deg",
})


def _scan_num(
    val: Any,
    key: str,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_pos: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)) or val is None:
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be a finite number, got {val!r}")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be numeric, got {val!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be finite, got {val!r}")
    if strict_pos and f <= 0.0:
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be > 0, got {f}")
    if min_val is not None and f < min_val:
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be >= {min_val}, got {f}")
    if max_val is not None and f > max_val:
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be <= {max_val}, got {f}")
    return f


def _scan_int(
    val: Any,
    key: str,
    *,
    min_val: int,
    max_val: int,
) -> int:
    if isinstance(val, (bool, np.bool_, float, np.floating)) or val is None:
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be an integer, got {val!r}")
    if not isinstance(val, (int, np.integer)):
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be an integer, got {val!r}")
    iv = int(val)
    if iv < min_val or iv > max_val:
        raise ValueError(
            f"pick_and_place.closed_loop.scan.{key} must be in [{min_val}, {max_val}], got {iv}"
        )
    return iv


def _scan_range2(
    raw: Any,
    key: str,
    default: tuple[float, float],
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
    strict_pos: bool = False,
) -> tuple[float, float]:
    vals = default if raw is None else raw
    if not isinstance(vals, (list, tuple)) or len(vals) != 2:
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must be [min, max], got {vals!r}")
    lo = _scan_num(vals[0], f"{key}[0]", min_val=min_val, max_val=max_val, strict_pos=strict_pos)
    hi = _scan_num(vals[1], f"{key}[1]", min_val=min_val, max_val=max_val, strict_pos=strict_pos)
    if hi < lo:
        raise ValueError(f"pick_and_place.closed_loop.scan.{key} must satisfy max >= min, got [{lo}, {hi}]")
    return (lo, hi)


@dataclass(frozen=True)
class PlaceScanConfig:
    """Validated configuration for empty-gripper static tray scanning."""

    mode: str = "holding"
    frames: int = 10
    drain_frames: int = 2
    dwell_s: float = 0.30
    capture_timeout_s: float = 1.50
    max_tcp_drift_mm: float = 1.0
    max_joint_drift_deg: float = 0.30
    rescan_every_n: int = 1
    max_age_s: float = 1800.0
    distance_range_m: tuple[float, float] = (0.38, 0.45)
    backoff_range_m: tuple[float, float] = (0.14, 0.18)
    z_range_m: tuple[float, float] = (0.20, 0.26)
    tilt_deg: float = 45.0
    tilt_backtrack_deg: float = 16.0


def parse_place_scan_config(raw: Any) -> PlaceScanConfig:
    """Parse and strictly fail-closed validate ``pick_and_place.closed_loop.scan``."""
    if raw is None:
        return PlaceScanConfig()
    if not isinstance(raw, dict):
        raise ValueError("pick_and_place.closed_loop.scan must be a mapping")
    for k in raw:
        if str(k) not in _ALLOWED_SCAN_KEYS:
            raise ValueError(f"pick_and_place.closed_loop.scan.{k} is unknown")

    mode_raw = raw.get("mode", "holding")
    if not isinstance(mode_raw, str):
        raise ValueError(f"pick_and_place.closed_loop.scan.mode must be str, got {mode_raw!r}")
    mode = mode_raw.strip().lower()
    if mode not in ("holding", "empty_cached"):
        raise ValueError(
            f"pick_and_place.closed_loop.scan.mode must be 'holding' or 'empty_cached', got {mode_raw!r}"
        )

    frames = _scan_int(raw.get("frames", 10), "frames", min_val=5, max_val=30)
    drain_frames = _scan_int(raw.get("drain_frames", 2), "drain_frames", min_val=0, max_val=10)
    dwell_s = _scan_num(raw.get("dwell_s", 0.30), "dwell_s", min_val=0.10, max_val=2.0)
    capture_timeout_s = _scan_num(
        raw.get("capture_timeout_s", 1.50), "capture_timeout_s", min_val=0.50, max_val=5.0
    )
    max_tcp_drift_mm = _scan_num(
        raw.get("max_tcp_drift_mm", 1.0), "max_tcp_drift_mm", strict_pos=True, max_val=20.0
    )
    max_joint_drift_deg = _scan_num(
        raw.get("max_joint_drift_deg", 0.30), "max_joint_drift_deg", strict_pos=True, max_val=10.0
    )
    rescan_every_n = _scan_int(
        raw.get("rescan_every_n", 1), "rescan_every_n", min_val=1, max_val=1
    )
    max_age_s = _scan_num(
        raw.get("max_age_s", 1800.0), "max_age_s", strict_pos=True, max_val=86400.0
    )
    distance_range_m = _scan_range2(
        raw.get("distance_range_m"), "distance_range_m", (0.38, 0.45), min_val=0.10, max_val=1.0
    )
    backoff_range_m = _scan_range2(
        raw.get("backoff_range_m"), "backoff_range_m", (0.14, 0.18), strict_pos=True, max_val=0.50
    )
    z_range_m = _scan_range2(
        raw.get("z_range_m"), "z_range_m", (0.20, 0.26), min_val=0.20, max_val=0.60
    )
    tilt_deg = _scan_num(raw.get("tilt_deg", 45.0), "tilt_deg", min_val=40.0, max_val=80.0)
    tilt_backtrack_deg = _scan_num(
        raw.get("tilt_backtrack_deg", 16.0), "tilt_backtrack_deg", min_val=0.0, max_val=30.0
    )
    return PlaceScanConfig(
        mode=mode,
        frames=frames,
        drain_frames=drain_frames,
        dwell_s=dwell_s,
        capture_timeout_s=capture_timeout_s,
        max_tcp_drift_mm=max_tcp_drift_mm,
        max_joint_drift_deg=max_joint_drift_deg,
        rescan_every_n=rescan_every_n,
        max_age_s=max_age_s,
        distance_range_m=distance_range_m,
        backoff_range_m=backoff_range_m,
        z_range_m=z_range_m,
        tilt_deg=tilt_deg,
        tilt_backtrack_deg=tilt_backtrack_deg,
    )


@dataclass
class PlaceScanCache:
    """Cached multi-frame median scan of one DropZone captured with an empty gripper."""

    zone_sig: tuple[Any, ...]
    depth_mm: np.ndarray
    K: np.ndarray
    T_cam2base: np.ndarray
    T_tcp: np.ndarray
    q: np.ndarray
    stamp_mono: float
    stamp_wall: float
    epoch: int
    n_frames: int
    valid_frac: float
    depth_std_mm: float
    tcp_drift_mm: float
    center_distance_m: float
    backoff_m: float
    tcp_z_m: float
    used_extended_grid: bool
    z_surface_m: Optional[float]
    coverage: float
    occupied_frac: float
    plane_tilt_deg: float
    tray_full: bool = False
    placed_since_scan: int = 0
    record_dir: Optional[str] = None


def _zone_attr(zone: Any, name: str, default: Any = None) -> Any:
    if isinstance(zone, dict):
        return zone.get(name, default)
    return getattr(zone, name, default)


def _q1e6(val: float) -> int:
    return int(round(float(val) * 1e6))


def zone_signature(zone: Any) -> tuple[Any, ...]:
    """Build a canonical quantized signature of a DropZone's geometry/pose."""
    xy = _zone_attr(zone, "xy_base_m", (0.0, 0.0))
    surf = _zone_attr(zone, "surface_z_m", None)
    half_xy = _zone_attr(zone, "exclude_half_xy_m", None)
    return (
        str(_zone_attr(zone, "name", "")),
        (_q1e6(xy[0]), _q1e6(xy[1])),
        _q1e6(_zone_attr(zone, "yaw_rad", 0.0)),
        None if surf is None else _q1e6(surf),
        _q1e6(_zone_attr(zone, "exclude_radius_m", 0.0)),
        None if half_xy is None else (_q1e6(half_xy[0]), _q1e6(half_xy[1])),
        _q1e6(_zone_attr(zone, "tray_wall_m", 0.0)),
        _q1e6(_zone_attr(zone, "tray_bottom_m", 0.0)),
    )


def fuse_depth_frames(
    frames: Sequence[np.ndarray],
    *,
    min_depth_m: float,
    max_depth_m: float,
    use_cpp: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Compute valid-only per-pixel temporal median (matching ``DepthTemporalDenoiser``).

    Returns ``(median_mm [float32], valid_frac, depth_std_mm)``. Invalid pixels
    (fewer than ``ceil(T/2)`` finite in-range samples) are zeroed in ``median_mm``.
    ``use_cpp=True`` dispatches the temporal median pass to ``cpp_core.TemporalMedian``
    (fail-closed if unavailable).
    """
    if not frames:
        raise ValueError("frames must be non-empty")
    if not (math.isfinite(float(min_depth_m)) and math.isfinite(float(max_depth_m))):
        raise ValueError("min_depth_m and max_depth_m must be finite")
    if float(max_depth_m) <= float(min_depth_m):
        raise ValueError("max_depth_m must exceed min_depth_m")

    cc = None
    if use_cpp:
        from cpp_core import require_cpp_spatial_3d  # noqa: PLC0415

        cc = require_cpp_spatial_3d()

    arr_list: list[np.ndarray] = []
    ref_shape: Optional[tuple[int, int]] = None
    for idx, frame in enumerate(frames):
        f32 = np.asarray(frame, dtype=np.float32)
        if f32.ndim != 2 or f32.size == 0:
            raise ValueError(f"frame[{idx}] must be a non-empty 2D depth map, got shape={f32.shape}")
        if ref_shape is None:
            ref_shape = (int(f32.shape[0]), int(f32.shape[1]))
        elif (int(f32.shape[0]), int(f32.shape[1])) != ref_shape:
            raise ValueError(f"frame[{idx}] shape {f32.shape} does not match {ref_shape}")
        arr_list.append(f32)

    lo_mm = float(min_depth_m) * 1000.0
    hi_mm = float(max_depth_m) * 1000.0
    t_len = len(arr_list)

    if t_len == 1:
        mm0 = arr_list[0]
        valid_med = np.isfinite(mm0) & (mm0 > lo_mm) & (mm0 < hi_mm)
        med_mm = np.where(valid_med, mm0, 0.0).astype(np.float32)
        valid_frac = float(np.count_nonzero(valid_med)) / float(med_mm.size)
        return med_mm, valid_frac, 0.0

    raw = np.stack(arr_list, axis=0)
    raw_valid = np.isfinite(raw) & (raw > lo_mm) & (raw < hi_mm)
    cnt = np.sum(raw_valid, axis=0)
    if cc is not None:
        tm = cc.TemporalMedian(t_len, float(min_depth_m), float(max_depth_m))
        med_flat = valid_flat = None
        for f32 in arr_list:
            med_flat, valid_flat = tm.push(np.ascontiguousarray(f32, dtype=np.float32))
        med_mm = np.asarray(med_flat, dtype=np.float32).reshape(ref_shape)
        valid_med = np.asarray(valid_flat, dtype=bool).reshape(ref_shape)
    else:
        arr = np.where(raw_valid, raw, np.nan).astype(np.float32)
        need = max(1, int(math.ceil(t_len / 2.0)))
        arr_sorted = np.sort(np.where(np.isfinite(arr), arr, np.inf), axis=0)
        safe_cnt = np.maximum(cnt, 1)
        lo_idx = np.clip((safe_cnt - 1) // 2, 0, t_len - 1)
        hi_idx = np.clip(safe_cnt // 2, 0, t_len - 1)
        med_vals = 0.5 * (
            np.take_along_axis(arr_sorted, lo_idx[None, ...], axis=0)[0]
            + np.take_along_axis(arr_sorted, hi_idx[None, ...], axis=0)[0]
        )
        valid_med = cnt >= need
        med_mm = np.where(valid_med, med_vals, 0.0).astype(np.float32)
    valid_frac = float(np.count_nonzero(valid_med)) / float(med_mm.size)

    multi = valid_med & (cnt >= 2)
    if np.any(multi):
        v_sub = raw_valid[:, multi]
        a_sub = np.where(v_sub, raw[:, multi].astype(np.float64), 0.0)
        c_sub = cnt[multi].astype(np.float64)
        mean_sub = np.sum(a_sub, axis=0) / c_sub
        ss_sub = np.sum(np.where(v_sub, (a_sub - mean_sub[None, :]) ** 2, 0.0), axis=0)
        px_std = np.sqrt(ss_sub / np.maximum(c_sub - 1.0, 1.0))
        depth_std_mm = float(np.median(px_std))
    else:
        depth_std_mm = 0.0

    return med_mm, valid_frac, depth_std_mm


def scan_cache_stale_reason(
    cache: Optional[PlaceScanCache],
    zone: Any,
    scan_cfg: PlaceScanConfig,
    *,
    now_mono: float,
    epoch: int,
    image_shape: Optional[tuple[int, int]] = None,
) -> Optional[str]:
    """Return None when cache is valid for use, else the exact invalidation reason."""
    if cache is None:
        return "missing"
    if cache.zone_sig != zone_signature(zone):
        return "zone_changed"
    if int(cache.epoch) != int(epoch):
        return "epoch"
    if image_shape is not None:
        exp_shape = (int(image_shape[0]), int(image_shape[1]))
        if tuple(int(s) for s in cache.depth_mm.shape[:2]) != exp_shape:
            return "shape"
    age = float(now_mono) - float(cache.stamp_mono)
    if not math.isfinite(age) or age < 0.0 or age > float(scan_cfg.max_age_s):
        return "expired"
    if int(cache.placed_since_scan) >= int(scan_cfg.rescan_every_n):
        return "count"
    return None


def resolve_scan_zones(
    zones: dict[str, Any],
    forced_zone: Optional[str],
    default_zone: str,
) -> tuple[list[str], list[str]]:
    """Determine which zones to pre-scan and flag keyword-routable unscanned zones."""
    if not zones:
        return [], []
    if forced_zone is not None and str(forced_zone).strip() != "":
        fz = str(forced_zone).strip()
        if fz not in zones:
            raise ValueError(f"Unknown forced drop zone {fz!r}")
        return [fz], []

    scan_zones: list[str] = []
    unscanned_keyword_zones: list[str] = []
    for name, z in zones.items():
        zname = str(name)
        src = str(_zone_attr(z, "source", "static"))
        if src == "taught" or zname == default_zone:
            scan_zones.append(zname)
            continue
        kws = _zone_attr(z, "match_keywords", ()) or ()
        if any(str(k).strip() for k in kws):
            unscanned_keyword_zones.append(zname)
    return scan_zones, unscanned_keyword_zones
