"""Core data models.

Unit conventions (see README.md):
- depth maps and all 3D points are in **meters**;
- timestamps in **milliseconds** (device time, not wall clock);
- pixel coordinates are integer, origin at the top-left of the image.

An invalid status NEVER carries fake numeric results: depth_m /
point_camera_m etc. stay None unless status == ok.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

_SCHEMA_VERSION = 1


class ObservationStatus(str, enum.Enum):
    OK = "ok"
    TARGET_NOT_FOUND = "target_not_found"
    DEPTH_INVALID = "depth_invalid"
    SYNC_ERROR = "sync_error"
    CAMERA_TIMEOUT = "camera_timeout"
    CAMERA_ERROR = "camera_error"


@dataclass
class CameraIntrinsics:
    """Pinhole intrinsics. `stream` records which image the values describe:

    - "color"          : intrinsics of the raw color image;
    - "depth"          : intrinsics of the raw depth image;
    - "color_aligned"  : intrinsics of the depth image after D2C alignment
                         (== color image geometry; REQUIRED for deprojection here).
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = "none"  # e.g. "none", "Brown-Conrady"; vendor-specific names ok
    distortion_coeffs: tuple[float, ...] = ()
    stream: str = "color_aligned"

    def is_valid(self) -> bool:
        return (
            self.width > 0
            and self.height > 0
            and all(math.isfinite(v) and v > 0 for v in (self.fx, self.fy))
            and all(math.isfinite(v) for v in (self.cx, self.cy))
        )

    def matches_shape(self, height: int, width: int) -> bool:
        return self.height == height and self.width == width

    def as_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "distortion_model": self.distortion_model,
            "distortion_coeffs": list(self.distortion_coeffs),
            "stream": self.stream,
        }


@dataclass
class RgbdFrame:
    """One synchronized RGB-D frame.

    `depth` is float32 (H, W) in **meters**, aligned to the color image when
    `is_depth_aligned_to_color` is true. `alignment_verified` is only true
    after the documented on-device visual alignment check; the backend
    initializes it from config and it stays false until a human confirms.
    """

    color_bgr: np.ndarray  # uint8 (H, W, 3)
    depth: np.ndarray  # float32 (H, W), meters
    color_timestamp_ms: float
    depth_timestamp_ms: float
    frame_number: int
    intrinsics: CameraIntrinsics
    is_depth_aligned_to_color: bool = False
    alignment_verified: bool = False
    alignment_method: str = "none"  # "hardware" | "software" | "none"
    depth_scale: float = 1.0  # informational: raw * scale (see camera config unit)

    @property
    def sync_delta_ms(self) -> float:
        return abs(self.color_timestamp_ms - self.depth_timestamp_ms)


@dataclass
class TargetDetection:
    """2D red-target detection result in the color image."""

    found: bool
    center_uv: tuple[int, int] | None = None
    bbox_xywh: tuple[int, int, int, int] | None = None  # x, y, w, h
    contour_area_px: float = 0.0
    mask_area_px: float = 0.0
    horizontal_region: str = "none"  # "left" | "center" | "right" | "none"
    quality: float = 0.0  # heuristic score in [0,1]; NOT a machine-learning confidence
    candidate_count: int = 0
    mask: np.ndarray | None = None  # uint8 (H, W), same size as color image

    def as_dict(self) -> dict:
        return {
            "found": self.found,
            "center_uv": list(self.center_uv) if self.center_uv is not None else None,
            "bbox_xywh": list(self.bbox_xywh) if self.bbox_xywh is not None else None,
            "contour_area_px": self.contour_area_px,
            "mask_area_px": self.mask_area_px,
            "horizontal_region": self.horizontal_region,
            "quality": round(self.quality, 4),
            "candidate_count": self.candidate_count,
        }


@dataclass
class DepthEstimate:
    """Robust depth result. `depth_m` is the (optionally smoothed) final value."""

    valid: bool
    depth_m: float | None = None
    raw_median_m: float | None = None  # median of this frame's inliers, before smoothing
    sample_count: int = 0
    mad_m: float | None = None
    fallback_used: bool = False
    reason: str = ""  # human-readable reason when invalid


@dataclass
class TargetObservation3D:
    """One frame's complete observation. Consumed by later modules
    (hand-eye calibration, arm control) via JSONL."""

    status: ObservationStatus
    detection: TargetDetection
    depth_m: float | None = None
    point_camera_m: tuple[float, float, float] | None = None
    valid_depth_sample_count: int = 0
    depth_mad_m: float | None = None
    depth_fallback_used: bool = False
    timestamp_ms: float = 0.0
    frame_number: int = -1
    sync_delta_ms: float | None = None

    def to_dict(self) -> dict:
        return {
            "schema_version": _SCHEMA_VERSION,
            "timestamp_ms": self.timestamp_ms,
            "frame_number": self.frame_number,
            "status": self.status.value,
            "detection": self.detection.as_dict(),
            "depth_m": self.depth_m,
            "point_camera_m": list(self.point_camera_m) if self.point_camera_m else None,
            "valid_depth_sample_count": self.valid_depth_sample_count,
            "depth_mad_m": self.depth_mad_m,
            "depth_fallback_used": self.depth_fallback_used,
            "sync_delta_ms": self.sync_delta_ms,
        }

    def terminal_line(self, fps: float | None = None) -> str:
        """One-line summary, mirrors the taskbook example format."""
        d = self.detection
        if self.status == ObservationStatus.OK:
            u, v = d.center_uv
            x, y, z = self.point_camera_m
            line = (
                f"frame={self.frame_number} status={self.status.value} "
                f"region={d.horizontal_region} "
                f"uv=({u},{v}) depth={self.depth_m:.3f}m "
                f"camera_xyz=({x:.3f},{y:.3f},{z:.3f})m samples={self.valid_depth_sample_count}"
            )
        elif self.status == ObservationStatus.SYNC_ERROR:
            u, v = d.center_uv if d.center_uv else ("?", "?")
            line = (
                f"frame={self.frame_number} status={self.status.value} "
                f"sync_delta={self.sync_delta_ms:.1f}ms uv=({u},{v})"
            )
        else:
            line = f"frame={self.frame_number} status={self.status.value}"
        if fps is not None:
            line += f" fps={fps:.1f}"
        return line


def make_detection_not_found() -> TargetDetection:
    return TargetDetection(found=False, horizontal_region="none")


def make_observation(
    status: ObservationStatus,
    frame_number: int = -1,
    timestamp_ms: float = 0.0,
    detection: TargetDetection | None = None,
    sync_delta_ms: float | None = None,
) -> TargetObservation3D:
    """Factory for non-ok observations; numeric fields stay None."""
    return TargetObservation3D(
        status=status,
        detection=detection if detection is not None else make_detection_not_found(),
        timestamp_ms=timestamp_ms,
        frame_number=frame_number,
        sync_delta_ms=sync_delta_ms,
    )
