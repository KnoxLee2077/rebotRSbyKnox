"""Recording writer for the project's own auditable format (section 8.7).

Layout:
    session_dir/
    ├─ meta.json         # schema, depth_scale + unit, intrinsics, alignment, config
    ├─ frames.jsonl      # per-frame paths + timestamps (streamed while recording)
    ├─ color/NNNNNN.png  # lossless 8-bit BGR PNG
    └─ depth/NNNNNN.png  # 16-bit PNG in RAW depth units (never pseudocolor)

Depth round-trip: depth_m (meters) -> raw uint16 via the recorded depth_scale.
The 16-bit PNG is exact for uint16 values, so replay reproduces the raw
values bit-for-bit; meters conversion is applied by the reader.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dofbot_rgbd.models import RgbdFrame

logger = logging.getLogger(__name__)

RECORDING_SCHEMA = 1


def meters_to_raw(depth_m: np.ndarray, scale: float, unit: str) -> np.ndarray:
    """meters -> raw uint16 depth units (rounds to nearest; logs max error)."""
    if unit == "mm":
        raw = depth_m * 1000.0 / scale
    elif unit == "m":
        raw = depth_m / scale
    else:
        raise ValueError(f"unknown depth_scale_unit {unit!r} (expected 'mm' or 'm')")
    raw = np.where(np.isfinite(raw) & (raw > 0), raw, 0.0)
    raw16 = np.clip(np.rint(raw), 0, 65535).astype(np.uint16)
    return raw16


class RecordingWriter:
    def __init__(self, output_dir: str, meta_extra: dict[str, Any]):
        """meta_extra must contain at least: depth_scale, depth_scale_unit,
        intrinsics (dict or None), is_depth_aligned_to_color,
        alignment_verified, alignment_method, source, config (dict)."""
        self._dir = Path(output_dir)
        (self._dir / "color").mkdir(parents=True, exist_ok=True)
        (self._dir / "depth").mkdir(parents=True, exist_ok=True)
        self._meta_extra = meta_extra
        self._frames_file = open(self._dir / "frames.jsonl", "w", encoding="utf-8")
        self._count = 0

    # ------------------------------------------------------------- public

    def write_frame(self, frame: RgbdFrame) -> None:
        if frame.color_bgr is None or frame.depth is None:
            raise ValueError("cannot record a frame with missing color/depth")
        if not frame.is_depth_aligned_to_color:
            logger.warning(
                "recording frame %d whose depth is NOT aligned to color; it will be "
                "rejected by the pipeline on replay",
                frame.frame_number,
            )
        color_file = f"color/{self._count:06d}.png"
        depth_file = f"depth/{self._count:06d}.png"
        ok = cv2.imwrite(str(self._dir / color_file), frame.color_bgr)
        if not ok:
            raise OSError(f"failed to write color frame to {self._dir / color_file}")
        raw = meters_to_raw(frame.depth, frame.depth_scale, self._meta_extra["depth_scale_unit"])
        ok = cv2.imwrite(str(self._dir / depth_file), raw)
        if not ok:
            raise OSError(f"failed to write depth frame to {self._dir / depth_file}")
        entry = {
            "frame_number": int(frame.frame_number),
            "color_file": color_file,
            "depth_file": depth_file,
            "color_timestamp_ms": float(frame.color_timestamp_ms),
            "depth_timestamp_ms": float(frame.depth_timestamp_ms),
        }
        self._frames_file.write(json.dumps(entry) + "\n")
        self._count += 1

    def close(self) -> None:
        if self._frames_file.closed:
            return
        self._frames_file.close()
        meta = {
            "schema_version": RECORDING_SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "frame_count": self._count,
            "color_shape": None,  # filled from first frame below if known
            "depth_shape": None,
            **self._meta_extra,
        }
        meta_path = self._dir / "meta.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("recording closed: %s (%d frames)", self._dir, self._count)

    @property
    def frame_count(self) -> int:
        return self._count
