"""Robust target-depth estimation (taskbook section 8.4).

NEVER read a single center pixel. Flow:
1. Depth must already be aligned to the RGB coordinate system (pipeline enforces).
2. Sample inside the (eroded) red-target mask to avoid contour edges.
3. Exclude 0 / NaN / Inf / out-of-range values. All inputs are meters.
4. Median + MAD-based outlier rejection.
5. If valid samples < min_samples: retry a bounded number of times with a
   growing bbox-center window; otherwise return depth_invalid.
6. Optional temporal median smoothing with a staleness limit; reset on
   target loss so stale depths are never reported indefinitely.
"""

from __future__ import annotations

import logging
from collections import deque

import cv2
import numpy as np

from dofbot_rgbd.config import DepthConfig
from dofbot_rgbd.models import DepthEstimate

logger = logging.getLogger(__name__)


def valid_depth_mask(depth_m: np.ndarray, min_m: float, max_m: float) -> np.ndarray:
    """Pixels usable for depth statistics: finite, >0, within the configured range."""
    return np.isfinite(depth_m) & (depth_m > 0.0) & (depth_m >= min_m) & (depth_m <= max_m)


class DepthEstimator:
    def __init__(self, config: DepthConfig):
        self._cfg = config
        self._history: deque = deque(maxlen=max(1, config.smoothing_window))

    # ------------------------------------------------------------ sampling

    def _sample(self, depth_m: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
        """Return valid depth values (meters) inside region_mask."""
        # NOTE: uint8 & bool stays uint8 in numpy; an uint8 array used as an
        # index is INTEGER indexing, not boolean masking. Convert explicitly.
        combined = region_mask.astype(bool) & valid_depth_mask(
            depth_m, self._cfg.min_m, self._cfg.max_m
        )
        return depth_m[combined]

    def _erode_mask(self, mask: np.ndarray) -> np.ndarray:
        n = self._cfg.mask_erode_iterations
        if n <= 0:
            return mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.erode(mask, kernel, iterations=n)

    def _fallback_window_mask(
        self, mask: np.ndarray, bbox_xywh: tuple[int, int, int, int] | None, fraction: float
    ) -> np.ndarray:
        """Bbox-center window intersected with the target mask."""
        if bbox_xywh is None:
            return mask
        x, y, w, h = bbox_xywh
        cx, cy = x + w // 2, y + h // 2
        ww = max(2, int(w * fraction))
        wh = max(2, int(h * fraction))
        win = np.zeros_like(mask)
        win[max(cy - wh // 2, 0) : cy + wh // 2, max(cx - ww // 2, 0) : cx + ww // 2] = 255
        return cv2.bitwise_and(mask, win)

    # ------------------------------------------------------------- public

    def estimate(
        self,
        depth_m: np.ndarray,
        mask: np.ndarray,
        frame_number: int,
        bbox_xywh: tuple[int, int, int, int] | None = None,
    ) -> DepthEstimate:
        """Estimate the target depth (meters). Returns invalid result with a
        reason instead of raising when samples are insufficient."""
        if depth_m.shape != mask.shape:
            return DepthEstimate(
                valid=False,
                reason=f"depth shape {depth_m.shape} != mask shape {mask.shape}",
            )

        eroded = self._erode_mask(mask)
        values = self._sample(depth_m, eroded)
        fallback_used = False
        attempts = 0
        while len(values) < self._cfg.min_samples and attempts <= self._cfg.max_fallback_attempts:
            fraction = self._cfg.fallback_window_fraction * (attempts + 1)
            win = self._fallback_window_mask(mask, bbox_xywh, min(fraction, 1.0))
            new_values = self._sample(depth_m, win)
            fallback_used = True
            if len(new_values) > len(values):
                values = new_values
            attempts += 1

        if len(values) == 0:
            return DepthEstimate(
                valid=False,
                fallback_used=fallback_used,
                reason="no valid depth samples inside target region",
            )
        if len(values) < self._cfg.min_samples:
            return DepthEstimate(
                valid=False,
                sample_count=int(len(values)),
                fallback_used=fallback_used,
                reason=(
                    f"only {len(values)} valid depth samples inside target region "
                    f"(need >= {self._cfg.min_samples}); raw SDK depth values must be "
                    "multiplied by depth_scale, check camera.depth_scale_unit"
                ),
            )

        # median + MAD outlier rejection
        median0 = float(np.median(values))
        mad = float(np.median(np.abs(values - median0)))
        threshold = self._cfg.mad_scale * max(mad, 1e-6)
        inliers = values[np.abs(values - median0) <= threshold]
        if len(inliers) < self._cfg.min_samples:
            return DepthEstimate(
                valid=False,
                sample_count=int(len(inliers)),
                fallback_used=fallback_used,
                reason=(
                    f"only {len(inliers)} inliers after MAD filtering (need >= "
                    f"{self._cfg.min_samples}); target surface may not be planar"
                ),
            )
        raw_median = float(np.median(inliers))
        mad_final = float(np.median(np.abs(inliers - raw_median)))

        # temporal smoothing: median over a short window; staleness check
        if self._history and frame_number - self._history[-1][0] > self._cfg.max_stale_frames:
            self._history.clear()
        self._history.append((frame_number, raw_median))
        smoothed = float(np.median([v for _, v in self._history]))

        return DepthEstimate(
            valid=True,
            depth_m=smoothed,
            raw_median_m=raw_median,
            sample_count=int(len(inliers)),
            mad_m=mad_final,
            fallback_used=fallback_used,
        )

    def reset(self) -> None:
        """Forget the smoothing history (call when the target is lost)."""
        self._history.clear()
