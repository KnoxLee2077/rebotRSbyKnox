"""End-to-end pipeline: frame -> detection -> depth -> 3D point.

State handling rules (taskbook section 10):
- camera timeout: limited retries per frame, then a bounded number of
  consecutive failures before a fatal CameraFailure (never an infinite
  "fake working" loop);
- sync_error frames never produce 3D points;
- target loss resets the depth smoother so stale depths are never emitted;
- depth_invalid frames never produce 3D points (None, not 0s);
- status logging is rate-limited and only logs transitions loudly.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from dofbot_rgbd import __version__
from dofbot_rgbd.camera.base import CameraBackend, CameraOpenError
from dofbot_rgbd.config import Config
from dofbot_rgbd.depth.estimator import DepthEstimator
from dofbot_rgbd.geometry.deproject import deproject, validate_frame
from dofbot_rgbd.io.jsonl_writer import JsonlWriter
from dofbot_rgbd.models import (
    ObservationStatus,
    TargetObservation3D,
    make_observation,
)
from dofbot_rgbd.vision.annotate import (
    annotate_detection,
    blend_depth_overlay,
    depth_pseudocolor,
    make_panel,
)
from dofbot_rgbd.vision.red_detector import RedDetector

logger = logging.getLogger(__name__)


class CameraFailure(Exception):
    """Fatal camera problem (disconnected, too many consecutive failures)."""


class GuiUnavailableError(Exception):
    """cv2 GUI could not be created (headless opencv / no DISPLAY)."""


@dataclass
class RunStats:
    frames: int = 0
    duration_s: float = 0.0
    fps: float = 0.0
    status_counts: dict[str, int] = field(default_factory=dict)
    sync_errors: int = 0

    def bump(self, status: str) -> None:
        self.status_counts[status] = self.status_counts.get(status, 0) + 1

    def summary(self) -> str:
        parts = [f"{k}={v}" for k, v in sorted(self.status_counts.items())]
        return (
            f"frames={self.frames} fps={self.fps:.1f} duration={self.duration_s:.1f}s "
            f"status_counts{{{', '.join(parts)}}}"
        )


class _StatusLogger:
    """Logs status transitions immediately, repeats at most once per interval."""

    def __init__(self, interval_s: float):
        self._interval = interval_s
        self._last: dict[str, float] = {}

    def log(self, status: str, frame_number: int, detail: str = "") -> None:
        now = time.monotonic()
        last = self._last.get(status, 0.0)
        if now - last < self._interval:
            return
        self._last[status] = now
        logger.info("status=%s frame=%d %s", status, frame_number, detail)


class Pipeline:
    def __init__(
        self,
        backend: CameraBackend,
        config: Config,
        detector: RedDetector | None = None,
        estimator: DepthEstimator | None = None,
        jsonl: JsonlWriter | None = None,
    ):
        self._backend = backend
        self._cfg = config
        self._detector = detector or RedDetector(config.detection)
        self._estimator = estimator or DepthEstimator(config.depth)
        self._jsonl = jsonl
        if jsonl is not None:
            # first line of every JSONL output: units, frame and config snapshot
            jsonl.write_meta(
                {
                    "schema_version": 1,
                    "units": "meters",
                    "frame": "camera_optical",
                    "config_hash": config.config_hash(),
                    "config": config.snapshot_dict(),
                    "program_version": __version__,
                }
            )
        self._status_logger = _StatusLogger(config.runtime.status_log_interval_s)
        self._consecutive_failures = 0
        self._intrinsics_checked = False
        self._fps = 0.0
        self._last_frame_time: float | None = None
        self._last_status: str | None = None
        self._last_frame = None
        self._last_frame_number = -1
        self._closed = False

    # ------------------------------------------------------------------ api

    def step(self) -> TargetObservation3D:
        """Process one frame. Raises CameraFailure on fatal camera problems."""
        t0 = time.monotonic()
        frame = self._backend.get_frame()
        if frame is None:
            self._consecutive_failures += 1
            if self._consecutive_failures > self._cfg.camera.max_consecutive_failures:
                raise CameraFailure(
                    f"camera delivered no frame for {self._consecutive_failures} consecutive "
                    f"attempts (max {self._cfg.camera.max_consecutive_failures}); giving up. "
                    "Check the USB cable / camera power, or re-run `probe`."
                )
            obs = make_observation(
                ObservationStatus.CAMERA_TIMEOUT, frame_number=self._last_frame_number
            )
            self._publish(obs)
            return obs
        self._consecutive_failures = 0
        self._last_frame_number = frame.frame_number
        self._last_frame = frame

        # one-time setup validation: refuse to run with unusable geometry
        if not self._intrinsics_checked:
            problems = validate_frame(frame)
            if problems:
                raise CameraFailure(
                    "frame geometry is unusable for deprojection:\n  - "
                    + "\n  - ".join(problems)
                    + "\nFix camera intrinsics/alignment config, then restart."
                )
            self._intrinsics_checked = True

        # timestamp sync gate: no 3D output for out-of-sync frame pairs
        if frame.sync_delta_ms > self._cfg.camera.max_sync_delta_ms:
            detection = self._detector.detect(frame.color_bgr)
            obs = make_observation(
                ObservationStatus.SYNC_ERROR,
                frame_number=frame.frame_number,
                timestamp_ms=frame.color_timestamp_ms,
                detection=detection,
                sync_delta_ms=frame.sync_delta_ms,
            )
            self._publish(obs)
            return obs

        detection = self._detector.detect(frame.color_bgr)
        if not detection.found:
            self._estimator.reset()  # never keep stale depths after target loss
            obs = make_observation(
                ObservationStatus.TARGET_NOT_FOUND,
                frame_number=frame.frame_number,
                timestamp_ms=frame.color_timestamp_ms,
                detection=detection,
                sync_delta_ms=frame.sync_delta_ms,
            )
            self._publish(obs)
            return obs

        estimate = self._estimator.estimate(
            frame.depth, detection.mask, frame.frame_number, detection.bbox_xywh
        )
        if not estimate.valid:
            obs = make_observation(
                ObservationStatus.DEPTH_INVALID,
                frame_number=frame.frame_number,
                timestamp_ms=frame.color_timestamp_ms,
                detection=detection,
                sync_delta_ms=frame.sync_delta_ms,
            )
            obs.valid_depth_sample_count = estimate.sample_count
            self._status_logger.log("depth_invalid", frame.frame_number, estimate.reason)
            self._publish(obs)
            return obs

        h, w = frame.color_bgr.shape[:2]
        try:
            point = deproject(detection.center_uv, estimate.depth_m, frame.intrinsics, h, w)
        except ValueError as e:  # defensive: preconditions were checked above
            logger.error("unexpected deprojection failure: %s", e)
            obs = make_observation(
                ObservationStatus.DEPTH_INVALID,
                frame_number=frame.frame_number,
                timestamp_ms=frame.color_timestamp_ms,
                detection=detection,
                sync_delta_ms=frame.sync_delta_ms,
            )
            self._publish(obs)
            return obs

        obs = TargetObservation3D(
            status=ObservationStatus.OK,
            detection=detection,
            depth_m=estimate.depth_m,
            point_camera_m=point,
            valid_depth_sample_count=estimate.sample_count,
            depth_mad_m=estimate.mad_m,
            depth_fallback_used=estimate.fallback_used,
            timestamp_ms=frame.color_timestamp_ms,
            frame_number=frame.frame_number,
            sync_delta_ms=frame.sync_delta_ms,
        )
        self._publish(obs)
        self._update_fps(t0)
        return obs

    # -------------------------------------------------------------- helpers

    def _publish(self, obs: TargetObservation3D) -> None:
        if obs.status.value != self._last_status:
            if self._last_status is not None:
                logger.info("status transition: %s -> %s", self._last_status, obs.status.value)
            self._last_status = obs.status.value
        if self._jsonl is not None:
            self._jsonl.write_observation(obs)

    def _update_fps(self, t0: float) -> None:
        if self._last_frame_time is not None:
            dt = t0 - self._last_frame_time
            if dt > 0:
                inst = 1.0 / dt
                self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_frame_time = t0

    @property
    def fps(self) -> float:
        return self._fps

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._backend.close()
        except Exception:  # noqa: BLE001
            logger.debug("backend close failed", exc_info=True)
        if self._jsonl is not None:
            self._jsonl.close()

    # ---------------------------------------------------------------- run

    def run(
        self,
        max_frames: int | None = None,
        on_observation: Callable[[TargetObservation3D], None] | None = None,
        display: bool = False,
        snapshot_dir: str | None = None,
    ) -> RunStats:
        """Run the pipeline until max_frames / quit key / fatal error.

        display=True opens cv2 windows; when the GUI is unavailable this
        raises GuiUnavailableError instead of crashing with an obscure error.
        """
        stats = RunStats()
        window = DisplayWindow("dofbot_rgbd") if display else None
        snap_dir = Path(snapshot_dir) if snapshot_dir else None
        if snap_dir is not None:
            try:
                snap_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise CameraOpenError(f"snapshot dir not writable: {snap_dir} ({e})") from None
        start = time.monotonic()
        try:
            while max_frames is None or stats.frames < max_frames:
                obs = self.step()
                stats.frames += 1
                stats.bump(obs.status.value)
                if obs.status == ObservationStatus.SYNC_ERROR:
                    stats.sync_errors += 1
                if on_observation is not None:
                    on_observation(obs)
                if window is not None:
                    self._render(window, obs)
                    key = window.wait_key(1)
                    if key in (ord("q"), 27):  # q / Esc
                        logger.info("quit requested")
                        break
                    if key == ord("s") and snap_dir is not None:
                        self._snapshot(snap_dir, obs)
        finally:
            stats.duration_s = time.monotonic() - start
            stats.fps = stats.frames / stats.duration_s if stats.duration_s > 0 else 0.0
            if window is not None:
                window.close()
        return stats

    # ------------------------------------------------------- display/snapshot

    def _render(self, window: DisplayWindow, obs: TargetObservation3D) -> None:
        frame = getattr(self, "_last_frame", None)
        if frame is None:
            return
        annotated = annotate_detection(
            frame.color_bgr,
            obs.detection,
            status_text=obs.status.value,
            extra_lines=[
                obs.terminal_line(self._fps),
                f"align={frame.alignment_method}"
                + (" verified" if frame.alignment_verified else " UNVERIFIED"),
            ],
        )
        overlay = blend_depth_overlay(
            frame.color_bgr, frame.depth, self._cfg.depth.min_m, self._cfg.depth.max_m
        )
        window.show("color_annotated", annotated)
        window.show("depth_overlay", overlay)
        window.show(
            "depth_pseudo",
            depth_pseudocolor(frame.depth, self._cfg.depth.min_m, self._cfg.depth.max_m),
        )

    def _snapshot(self, snap_dir: Path, obs: TargetObservation3D) -> None:
        from dofbot_rgbd.io.recorder import meters_to_raw

        meta = {
            "observation": obs.to_dict(),
            "saved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        name = f"obs_{obs.frame_number:06d}"
        frame = getattr(self, "_last_frame", None)
        if frame is not None:
            try:
                cv2.imwrite(str(snap_dir / f"{name}.color.png"), frame.color_bgr)
                raw = meters_to_raw(
                    frame.depth, frame.depth_scale, self._cfg.camera.depth_scale_unit
                )
                cv2.imwrite(str(snap_dir / f"{name}.depth.png"), raw)
                cv2.imwrite(
                    str(snap_dir / f"{name}.depth_pseudo.png"),
                    depth_pseudocolor(frame.depth, self._cfg.depth.min_m, self._cfg.depth.max_m),
                )
                meta["depth_scale"] = frame.depth_scale
                meta["depth_scale_unit"] = self._cfg.camera.depth_scale_unit
                meta["alignment_method"] = frame.alignment_method
                meta["alignment_verified"] = frame.alignment_verified
            except cv2.error as e:
                logger.error("snapshot image write failed: %s", e)
        (snap_dir / f"{name}.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("snapshot saved: %s", snap_dir / f"{name}.json")


class DisplayWindow:
    """Thin GUI wrapper. Every imshow/waitKey goes through here so headless
    mode never touches cv2 highgui."""

    def __init__(self, base_title: str):
        self._base = base_title
        self._windows: dict[str, str] = {}

    def show(self, name: str, img_bgr: np.ndarray) -> None:
        title = self._windows.get(name, f"{self._base} | {name}")
        self._windows[name] = title
        try:
            cv2.imshow(title, img_bgr)
        except cv2.error as e:
            raise GuiUnavailableError(
                f"cannot open GUI window '{title}': {e}. You are probably running with "
                "opencv-python-headless or without a display; use --headless instead "
                "(--headless never calls imshow)."
            ) from None

    def wait_key(self, delay_ms: int = 1) -> int:
        try:
            return cv2.waitKey(delay_ms) & 0xFF
        except cv2.error as e:
            raise GuiUnavailableError(f"cv2.waitKey failed: {e}") from None

    def close(self) -> None:
        try:
            cv2.destroyAllWindows()
        except cv2.error:  # noqa: BLE001
            pass
        self._windows.clear()


__all__ = [
    "Pipeline",
    "RunStats",
    "CameraFailure",
    "GuiUnavailableError",
    "DisplayWindow",
    "blend_depth_overlay",
    "depth_pseudocolor",
    "make_panel",
]
