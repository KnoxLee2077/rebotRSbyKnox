"""Drawing helpers for view / snapshots. Pure OpenCV, no GUI calls here."""

from __future__ import annotations

import cv2
import numpy as np

from dofbot_rgbd.models import TargetDetection

_TEXT = {
    "left": "LEFT",
    "center": "CENTER",
    "right": "RIGHT",
    "none": "NONE",
}


def depth_pseudocolor(depth_m: np.ndarray, min_m: float, max_m: float) -> np.ndarray:
    """Map a meters depth map to a BGR pseudocolor image (JET).

    Invalid pixels (0, NaN, Inf) are rendered black; values are clamped to
    [min_m, max_m]. For visualization only -- NEVER use this as measurement data.
    """
    valid = np.isfinite(depth_m) & (depth_m > 0)
    scaled = np.zeros_like(depth_m, dtype=np.float32)
    np.clip(depth_m, min_m, max_m, out=scaled, where=valid)
    norm = (scaled - min_m) / max(max_m - min_m, 1e-9)
    u8 = (np.clip(norm, 0.0, 1.0) * 255).astype(np.uint8)
    colored = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    colored[~valid] = (0, 0, 0)
    return colored


def blend_depth_overlay(
    color_bgr: np.ndarray, depth_m: np.ndarray, min_m: float, max_m: float, alpha: float = 0.45
) -> np.ndarray:
    """Blend the pseudocolored depth over the color image (alignment check view)."""
    pseudo = depth_pseudocolor(depth_m, min_m, max_m)
    valid = np.isfinite(depth_m) & (depth_m > 0)
    mask = np.where(valid, 255, 0).astype(np.uint8)
    masked = cv2.bitwise_and(pseudo, pseudo, mask=mask)
    overlay = cv2.addWeighted(color_bgr, 1.0 - alpha, masked, alpha, 0)
    overlay[~valid] = color_bgr[~valid]
    return overlay


def annotate_detection(
    img_bgr: np.ndarray,
    detection: TargetDetection | None,
    status_text: str | None = None,
    extra_lines: list | None = None,
    crosshair: bool = True,
) -> np.ndarray:
    """Draw bbox, center crosshair, u/v, region and status onto a copy of the image."""
    out = img_bgr.copy()
    if detection is not None and detection.found:
        x, y, w, h = detection.bbox_xywh
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        u, v = detection.center_uv
        if crosshair:
            cv2.line(out, (u - 12, v), (u + 12, v), (0, 255, 255), 2)
            cv2.line(out, (u, v - 12), (u, v + 12), (0, 255, 255), 2)
        cv2.putText(
            out,
            f"uv=({u},{v}) {_TEXT.get(detection.horizontal_region, '?')}",
            (x, max(y - 8, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )
    if status_text:
        cv2.putText(out, status_text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    for i, line in enumerate(extra_lines or []):
        cv2.putText(
            out, str(line), (8, 44 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
    return out


def make_panel(annotated: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    """Side-by-side panel: annotated color | depth overlay."""
    h = min(annotated.shape[0], overlay.shape[0])
    a = annotated[:h] if annotated.shape[0] >= h else cv2.resize(annotated, (annotated.shape[1], h))
    o = overlay[:h] if overlay.shape[0] >= h else cv2.resize(overlay, (overlay.shape[1], h))
    return np.hstack([a, o])
