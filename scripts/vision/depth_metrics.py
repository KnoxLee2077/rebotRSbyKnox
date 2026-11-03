"""Measurement-side depth helpers for the wrist RGB-D stream.

Rules honoured here:
* depth scale comes from the SDK frame; an invalid scale raises, never
  silently treated as 1.0;
* masks are restored to full RGB resolution with NEAREST before use;
* measurement happens inside the eroded instance mask only — if erosion
  empties the region the result is "insufficient", we never fall back to
  measuring the whole box (which would be table depth);
* z_mm / height_mm are None -> the UI prints N/A.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import MeasureCfg
from .scene import InstanceMetrics, PlaneState

_RAY_CACHE: dict = {}


def rays(shape: tuple, k: dict):
    """Per-pixel (x/z, y/z) for intrinsics k rescaled to `shape`, plus scaled fx."""
    key = (shape, round(k["fx"], 6), round(k["fy"], 6),
           round(k["cx"], 6), round(k["cy"], 6))
    if key not in _RAY_CACHE:
        h, w = shape
        sx, sy = w / k["width"], h / k["height"]
        u = (np.arange(w, dtype=np.float32) - k["cx"] * sx) / (k["fx"] * sx)
        v = (np.arange(h, dtype=np.float32) - k["cy"] * sy) / (k["fy"] * sy)
        _RAY_CACHE.clear()
        _RAY_CACHE[key] = (np.broadcast_to(u, (h, w)),
                           np.broadcast_to(v[:, None], (h, w)),
                           float(k["fx"]) * sx)
    return _RAY_CACHE[key]


def depth_scale_of(frame) -> float:
    """SDK depth scale. Missing/invalid is an error — guessing 1.0 would be
    a silent unit bug (this sensor's raw unit is 0.1 mm)."""
    try:
        s = float(frame.get_depth_scale())
    except Exception as exc:
        raise RuntimeError(f"depth frame has no usable scale: {exc}") from None
    if not np.isfinite(s) or s <= 0:
        raise RuntimeError(f"invalid depth scale {s!r}; refusing to guess 1.0")
    return s


def frame_depth_mm(frame) -> np.ndarray:
    """Aligned depth frame -> float32 millimetres, strict scale."""
    raw = np.frombuffer(frame.get_data(), dtype=np.uint16)
    try:
        raw = raw.reshape(frame.get_height(), frame.get_width())
    except ValueError:
        raise RuntimeError("depth buffer does not match declared frame shape") from None
    return raw.astype(np.float32) * depth_scale_of(frame)


def valid_mask(mm: np.ndarray) -> np.ndarray:
    """Original measurement validity: measured, finite, positive."""
    return np.isfinite(mm) & (mm > 0)


def signed_height_mm(mm: np.ndarray, k: dict, plane: PlaneState) -> np.ndarray:
    """Signed distance (mm) of each valid pixel's 3-D point to the plane.
    NaN where depth is invalid."""
    rx, ry, _ = rays(mm.shape, k)
    hgt = mm * (plane.n[0] * rx + plane.n[1] * ry + plane.n[2]) + plane.d
    return np.where(valid_mask(mm), hgt, np.nan)


def points_mm(us, vs, z_mm, k: dict, shape) -> np.ndarray:
    """Backproject pixel coords + mm depths -> (N, 3) millimetres, camera frame."""
    rx, ry, _ = rays(shape, k)
    return np.stack((rx[vs, us] * z_mm, ry[vs, us] * z_mm, z_mm), axis=1)


def restore_mask(mask: np.ndarray, out_shape: tuple, src_rect: tuple | None = None) -> np.ndarray:
    """Restore a mask produced at lower resolution (or on a crop) to the full
    RGB frame. Nearest-neighbour only — interpolating a binary mask invents
    partial coverage that then gets measured as real depth.

    mask:      (h, w) any dtype, nonzero = inside
    out_shape: (H, W) of the RGB frame the mask must line up with
    src_rect:  optional (x, y, w, h) region of the original image that was
               fed to the model (letterbox/crop); mask is resized into that
               rect and placed on an otherwise-empty canvas.
    """
    m = (mask > 0).astype(np.uint8)
    H, W = out_shape
    if src_rect is not None:
        x, y, w, h = [int(round(v)) for v in src_rect]
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w <= 0 or h <= 0:
            return np.zeros((H, W), bool)
        resized = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        out = np.zeros((H, W), np.uint8)
        out[y:y + h, x:x + w] = resized
        return out.astype(bool)
    if m.shape == (H, W):
        return m.astype(bool)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)


def mad_sigma(x: np.ndarray) -> tuple[float, float]:
    med = float(np.median(x))
    return med, 1.4826 * float(np.median(np.abs(x - med)))


def trim_outliers(z: np.ndarray, mult: float, min_width: float) -> tuple[np.ndarray, float]:
    """Boolean keep-mask rejecting points far from the median (MAD-based)."""
    med, sig = mad_sigma(z)
    half = max(min_width, mult * sig)
    return np.abs(z - med) <= half, med


def measure_instance(mm: np.ndarray, valid: np.ndarray, interior: np.ndarray,
                     k: dict | None, plane: PlaneState | None,
                     cfg: MeasureCfg, degraded: bool = False) -> InstanceMetrics:
    """Measure one candidate. Returns status:
      ok              — all fields filled;
      degraded        — measured on the UNERODED mask because the eroded
                        interior was too small; values filled but not 'ok'
                        quality (lock updates must not treat it as good);
      insufficient    — not enough usable depth; z/height are None (UI: N/A);
      empty_interior  — eroded mask empty (small object); must not be measured
                        from the bounding box because that would be table depth.
    `degraded` marks the caller's fallback decision — it never makes bad
    data look good.
    """
    total = int(interior.sum())
    if total < cfg.min_interior_px:
        return InstanceMetrics("empty_interior", "掩膜内缩后为空", interior_px=total)
    sel = interior & valid
    n = int(sel.sum())
    ratio = n / total
    if n < cfg.min_valid_px or ratio < cfg.min_valid_ratio:
        return InstanceMetrics(
            "insufficient",
            f"有效深度不足 ratio={ratio:.2f} n={n}",
            valid_depth_ratio=ratio, interior_px=total)
    vs, us = np.nonzero(sel)
    z = mm[vs, us].astype(np.float64)
    keep, _ = trim_outliers(z, cfg.outlier_mad_mult, cfg.outlier_min_width_mm)
    if int(keep.sum()) < max(5, cfg.min_valid_px // 3):
        return InstanceMetrics("insufficient", "离群剔除后余量不足",
                               valid_depth_ratio=ratio, interior_px=total)
    z_mm = float(np.median(z[keep]))
    height_mm = None
    pt_cam_m = None
    if k is not None:
        pts_mm = points_mm(us[keep], vs[keep], z[keep], k, mm.shape)
        if plane is not None and plane.ok:
            h = pts_mm @ plane.n + plane.d
            height_mm = float(np.percentile(h, cfg.height_percentile))
        rep = np.median(pts_mm, axis=0)
        pt_cam_m = tuple(float(v) * 1e-3 for v in rep)  # metres, camera frame
    return InstanceMetrics(
        "degraded" if degraded else "ok",
        "interior 过小，已用未腐蚀掩膜测量" if degraded else "",
        z_mm=z_mm, height_mm=height_mm,
        valid_depth_ratio=ratio, interior_px=total,
        surface_point_camera_m=pt_cam_m)
