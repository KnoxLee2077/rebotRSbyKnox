"""Wrist-camera acquisition thread for rs_object_view.

Reuses rs_cam_view's pipeline setup (stream config, frame sync, alignment,
color decode) so there is exactly one copy of the Orbbec capture code.
Measurement depth is the RAW aligned depth + strict SDK scale; SDK filters
only feed the display branch.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
import rs_cam_view  # noqa: E402  shared capture code
from pyorbbecsdk import AlignFilter, OBStreamType, Pipeline  # noqa: E402

from .depth_metrics import frame_depth_mm, valid_mask  # noqa: E402
from .scene import FramePacket  # noqa: E402


class WristCapture(threading.Thread):
    def __init__(self, use_display_filters: bool = True):
        super().__init__(daemon=True, name="wrist-capture")
        self.use_display_filters = use_display_filters
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self.error: str | None = None
        self.fps = 0.0
        self._seq = 0
        self.hung = False               # device dead → skip SDK teardown
        self._last_frame_t = 0.0

    def latest(self) -> FramePacket | None:
        with self._lock:
            return self._latest

    def run(self):
        pipe = Pipeline()
        started = False
        try:
            rs_cam_view._start(pipe)
            started = True
            align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
            filters = rs_cam_view._depth_filters(pipe) if self.use_display_filters else []
            count, tick = 0, time.monotonic()
            self._last_frame_t = time.monotonic()
            while not self.stop_event.is_set():
                frames = pipe.wait_for_frames(500)
                if frames is None:
                    if self._last_frame_t and \
                            time.monotonic() - self._last_frame_t > 10:
                        self.hung = True
                        self.error = 'device hung: no frames 10s'
                        break
                    continue
                self._last_frame_t = time.monotonic()
                aligned = align.process(frames)
                if aligned is None:
                    continue
                fset = aligned.as_frame_set()
                color, depth = fset.get_color_frame(), fset.get_depth_frame()
                if color is None or depth is None:
                    continue
                # measurement branch first: raw aligned depth + strict scale
                mm = frame_depth_mm(depth)
                valid = valid_mask(mm)
                # display branch: SDK filters applied to a copy of the frame
                dview = depth
                for f in filters:
                    out = f.process(dview)
                    if out is not None:
                        dview = out.as_depth_frame()
                mm_view = frame_depth_mm(dview) if dview is not depth else mm
                rgb = rs_cam_view._color_bgr(color)
                if rgb is None:
                    continue
                if mm.shape != rgb.shape[:2]:
                    continue  # never mix mismatched planes; alignment bug
                try:
                    hw_ts = float(depth.get_timestamp())
                except Exception:
                    hw_ts = None
                self._seq += 1
                pkt = FramePacket(self._seq, time.monotonic(), hw_ts, rgb,
                                  mm, valid, mm_view,
                                  rs_cam_view._intrinsics(color))
                with self._lock:
                    self._latest = pkt
                count += 1
                now = time.monotonic()
                if now - tick >= 1.0:
                    self.fps = count / (now - tick)
                    count, tick = 0, now
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if started and not self.hung:
                try:
                    pipe.stop()
                except Exception:
                    pass

    def close(self):
        self.stop_event.set()
        if self.is_alive():
            self.join(timeout=3)
        if self.hung:
            # The Orbbec SDK destructor aborts (std::terminate) when the USB
            # session is already dead — bypass all C++ teardown and let the
            # kernel reclaim the file descriptors.
            import os
            os._exit(1)
