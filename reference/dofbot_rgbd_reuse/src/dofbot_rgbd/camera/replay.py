"""Replay backend: reads the project's own recording format (section 8.7).

Recording layout (see io/recorder.py):

    session_dir/
    ├─ meta.json         # schema, depth_scale + unit, intrinsics, alignment, config
    ├─ frames.jsonl      # one line per frame: paths + timestamps
    ├─ color/NNNNNN.png  # lossless 8-bit BGR
    └─ depth/NNNNNN.png  # lossless 16-bit PNG (raw depth units) or .npy

Replay reconstructs meters: depth_m = raw * depth_scale * unit_factor.
RGB/Depth pairing is preserved through frames.jsonl; sync deltas are
recomputed from the recorded timestamps (so a sync-error frame recorded
on the device still shows up as sync_error during replay).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from dofbot_rgbd.camera.base import CameraBackend, CameraOpenError
from dofbot_rgbd.models import CameraIntrinsics, RgbdFrame

logger = logging.getLogger(__name__)

RECORDING_SCHEMA = 1


def _scale_to_meters(raw: np.ndarray, scale: float, unit: str) -> np.ndarray:
    """raw * scale -> meters. unit is 'mm' (v1 SDK convention) or 'm'."""
    if unit == "mm":
        return (raw.astype(np.float32) * scale) / 1000.0
    if unit == "m":
        return raw.astype(np.float32) * scale
    raise ValueError(f"unknown depth_scale_unit {unit!r} (expected 'mm' or 'm')")


class ReplayCameraBackend(CameraBackend):
    name = "replay"

    def __init__(self, input_dir: str, fps: float = 0.0, loop: bool = False):
        self._input = Path(input_dir)
        self._fps = fps  # 0 = as fast as possible
        self._loop = loop
        self._meta: dict[str, Any] = {}
        self._frames: list = []
        self._index = 0
        self._last_ts: float | None = None
        self._opened = False

    # ------------------------------------------------------------- open/close

    def open(self) -> None:
        meta_path = self._input / "meta.json"
        frames_path = self._input / "frames.jsonl"
        if not meta_path.is_file() or not frames_path.is_file():
            raise CameraOpenError(
                f"'{self._input}' is not a dofbot_rgbd recording "
                    "(missing meta.json / frames.jsonl). "
                "Create one with: python -m dofbot_rgbd.cli record --output <dir>"
            )
        try:
            self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with open(frames_path, encoding="utf-8") as f:
                self._frames = [json.loads(line) for line in f if line.strip()]
        except (json.JSONDecodeError, OSError) as e:
            raise CameraOpenError(f"failed to read recording '{self._input}': {e}") from None
        schema = self._meta.get("schema_version")
        if schema != RECORDING_SCHEMA:
            raise CameraOpenError(
                f"recording schema {schema!r} is not supported by this version "
                f"(supported: {RECORDING_SCHEMA}); re-record or upgrade the reader"
            )
        if not self._frames:
            raise CameraOpenError(f"recording '{self._input}' contains no frames")
        self._index = 0
        self._last_ts = None
        self._opened = True
        logger.info("replay: opened %s (%d frames)", self._input, len(self._frames))

    def close(self) -> None:
        self._opened = False

    # ------------------------------------------------------------- frames

    def _read_frame_entry(self, entry: dict) -> RgbdFrame:
        color_path = self._input / entry["color_file"]
        depth_path = self._input / entry["depth_file"]
        color = cv2.imread(str(color_path), cv2.IMREAD_UNCHANGED)
        if color is None:
            raise CameraOpenError(f"replay: cannot read color frame '{color_path}'")
        if color.ndim == 2:
            color = cv2.cvtColor(color, cv2.COLOR_GRAY2BGR)
        if depth_path.suffix == ".npy":
            raw = np.load(str(depth_path))
        else:
            raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise CameraOpenError(f"replay: cannot read depth frame '{depth_path}'")
        if raw.dtype != np.uint16:
            raise CameraOpenError(
                f"replay: depth file '{depth_path}' has dtype {raw.dtype}, "
                "expected uint16 (raw depth); never store pseudocolor depth"
            )
        depth_m = _scale_to_meters(raw, self._meta["depth_scale"], self._meta["depth_scale_unit"])

        intr = self._meta.get("intrinsics")
        intrinsics = (
            CameraIntrinsics(**intr) if intr else CameraIntrinsics(0, 0, 0.0, 0.0, 0.0, 0.0)
        )
        return RgbdFrame(
            color_bgr=color,
            depth=depth_m,
            color_timestamp_ms=float(entry["color_timestamp_ms"]),
            depth_timestamp_ms=float(entry["depth_timestamp_ms"]),
            frame_number=int(entry["frame_number"]),
            intrinsics=intrinsics,
            is_depth_aligned_to_color=bool(self._meta.get("is_depth_aligned_to_color", False)),
            alignment_verified=bool(self._meta.get("alignment_verified", False)),
            alignment_method=str(self._meta.get("alignment_method", "none")),
            depth_scale=float(self._meta["depth_scale"]),
        )

    def get_frame(self) -> RgbdFrame | None:
        if not self._opened:
            raise CameraOpenError("replay backend not opened")
        if self._fps > 0 and self._last_ts is not None:
            wait = max(0.0, (1.0 / self._fps) - (time.monotonic() - self._last_ts))
            if wait > 0:
                time.sleep(wait)
        if self._index >= len(self._frames):
            if self._loop:
                self._index = 0
            else:
                return None  # end of recording (not an error)
        entry = self._frames[self._index]
        self._index += 1
        self._last_ts = time.monotonic()
        return self._read_frame_entry(entry)

    def iter_frames(self) -> Iterator[RgbdFrame]:
        """Explicit iterator over all frames (no pacing, no looping)."""
        for entry in self._frames:
            yield self._read_frame_entry(entry)

    # ------------------------------------------------------------- meta

    def get_intrinsics(self) -> CameraIntrinsics | None:
        intr = self._meta.get("intrinsics")
        return CameraIntrinsics(**intr) if intr else None

    def probe_info(self) -> dict:
        return {
            "backend": self.name,
            "recording_dir": str(self._input),
            "schema_version": self._meta.get("schema_version"),
            "frame_count": len(self._frames),
            "color_shape": self._meta.get("color_shape"),
            "depth_shape": self._meta.get("depth_shape"),
            "depth_scale": self._meta.get("depth_scale"),
            "depth_scale_unit": self._meta.get("depth_scale_unit"),
            "is_depth_aligned_to_color": self._meta.get("is_depth_aligned_to_color"),
            "alignment_verified": self._meta.get("alignment_verified"),
            "alignment_method": self._meta.get("alignment_method"),
            "intrinsics": self._meta.get("intrinsics"),
            "source": self._meta.get("source"),
            "config": self._meta.get("config"),
        }
