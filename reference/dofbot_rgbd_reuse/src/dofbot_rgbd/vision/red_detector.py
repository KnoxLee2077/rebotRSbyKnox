"""Red color-blob detection in BGR images.

Algorithm (taskbook section 8.3):
1. BGR -> HSV.
2. Red hue wraps around the HSV circle, so TWO configurable hue ranges
   are applied and unioned.
3. Optional gaussian blur + morphological open/close on the mask.
4. Contours filtered by min/max area, fill ratio and aspect ratio.
5. Largest valid contour wins; candidate count is reported for debugging.
6. Center via image moments; safe fallback to bbox center when m00 == 0.
7. Horizontal region (left/center/right) from NORMALIZED image width
   (config center_band), never from hard-coded pixel thresholds.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from dofbot_rgbd.config import DetectionConfig
from dofbot_rgbd.models import TargetDetection

logger = logging.getLogger(__name__)


def horizontal_region(u: int, width: int, center_band: tuple[float, float]) -> str:
    """Classify a pixel column into left/center/right using normalized width."""
    if u is None or width <= 0:
        return "none"
    t = u / float(width)
    lo, hi = center_band
    if t < lo:
        return "left"
    if t <= hi:
        return "center"
    return "right"


def _odd_kernel(size: int) -> tuple[int, int] | None:
    return None if size <= 0 else (size, size)


class RedDetector:
    def __init__(self, config: DetectionConfig):
        self._cfg = config
        self._ranges = config.hsv_ranges_np()

    # ------------------------------------------------------------------

    def build_mask(self, hsv: np.ndarray) -> np.ndarray:
        """Union of all configured HSV ranges -> uint8 mask."""
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for low, high in self._ranges:
            part = cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8))
            cv2.bitwise_or(mask, part, dst=mask)
        return mask

    def postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        cfg = self._cfg
        k = _odd_kernel(cfg.gaussian_blur_ksize)
        if k is not None:
            mask = cv2.GaussianBlur(mask, k, 0)
            _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        open_k = _odd_kernel(cfg.morph_open_ksize)
        close_k = _odd_kernel(cfg.morph_close_ksize)
        if open_k is not None:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, open_k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=cfg.morph_iterations)
        if close_k is not None:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, close_k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=cfg.morph_iterations)
        return mask

    # ------------------------------------------------------------------

    def detect(self, color_bgr: np.ndarray) -> TargetDetection:
        """Detect the dominant red blob in a BGR image."""
        if color_bgr is None or color_bgr.ndim != 3 or color_bgr.shape[2] != 3:
            raise ValueError(
                f"color_bgr must be a BGR image (H, W, 3), "
                f"got shape {getattr(color_bgr, 'shape', None)}"
            )
        h, w = color_bgr.shape[:2]
        hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
        mask = self.postprocess_mask(self.build_mask(hsv))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self._cfg.min_area_px:
                continue
            if self._cfg.max_area_px > 0 and area > self._cfg.max_area_px:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 0 or bh <= 0:
                continue
            bbox_area = float(bw * bh)
            fill_ratio = area / bbox_area
            if fill_ratio < self._cfg.min_fill_ratio:
                continue
            ar_lo, ar_hi = self._cfg.aspect_ratio
            aspect = bw / bh
            if not (ar_lo <= aspect <= ar_hi):
                continue
            candidates.append((area, fill_ratio, cnt, (x, y, bw, bh)))

        n_candidates = len(candidates)
        if n_candidates == 0:
            return TargetDetection(found=False, candidate_count=0, mask=mask)

        candidates.sort(key=lambda c: c[0], reverse=True)  # largest area first
        area, fill_ratio, cnt, (x, y, bw, bh) = candidates[0]

        moments = cv2.moments(cnt)
        if moments["m00"] > 0.0:
            u = int(round(moments["m10"] / moments["m00"]))
            v = int(round(moments["m01"] / moments["m00"]))
        else:  # degenerate contour: fall back to bbox center
            u, v = x + bw // 2, y + bh // 2
        u = int(np.clip(u, 0, w - 1))
        v = int(np.clip(v, 0, h - 1))

        # heuristic quality in [0,1]: fill ratio weighted with blob size;
        # it is NOT a machine-learning confidence score.
        size_score = float(np.clip(area / (w * h * 0.02), 0.0, 1.0))
        quality = float(np.clip(0.6 * fill_ratio + 0.4 * size_score, 0.0, 1.0))

        return TargetDetection(
            found=True,
            center_uv=(u, v),
            bbox_xywh=(x, y, bw, bh),
            contour_area_px=area,
            mask_area_px=float(np.count_nonzero(mask)),
            horizontal_region=horizontal_region(u, w, self._cfg.center_band),
            quality=quality,
            candidate_count=n_candidates,
            mask=mask,
        )
