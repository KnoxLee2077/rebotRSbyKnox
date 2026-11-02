"""Command-line interface.

    python -m dofbot_rgbd probe
    python -m dofbot_rgbd view   --config configs/default.yaml --display
    python -m dofbot_rgbd view   --config configs/default.yaml --headless --frames 300
    python -m dofbot_rgbd detect-red --config configs/default.yaml --display
    python -m dofbot_rgbd tune-hsv --config configs/default.yaml [--input DIR]
    python -m dofbot_rgbd run    --config configs/default.yaml --display
    python -m dofbot_rgbd run --config configs/default.yaml --headless \
        --jsonl artifacts/observations.jsonl
    python -m dofbot_rgbd record --output artifacts/session_001 --frames 300
    python -m dofbot_rgbd replay --input artifacts/session_001 --display

Headless mode NEVER calls cv2.imshow. --display requires a working GUI
(full opencv-python, not headless, and a display); failure raises a clear
GuiUnavailableError hint instead of crashing obscurely.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from dofbot_rgbd import __version__
from dofbot_rgbd.camera.base import CameraBackend, CameraOpenError
from dofbot_rgbd.camera.orbbec import OrbbecCameraBackend, sdk_available
from dofbot_rgbd.camera.replay import ReplayCameraBackend
from dofbot_rgbd.config import Config, ConfigError
from dofbot_rgbd.io.jsonl_writer import JsonlWriter
from dofbot_rgbd.io.recorder import RecordingWriter, meters_to_raw
from dofbot_rgbd.models import TargetObservation3D
from dofbot_rgbd.pipeline import (
    CameraFailure,
    DisplayWindow,
    GuiUnavailableError,
    Pipeline,
    RunStats,
)
from dofbot_rgbd.vision.annotate import (
    annotate_detection,
    blend_depth_overlay,
    depth_pseudocolor,
)
from dofbot_rgbd.vision.red_detector import RedDetector

logger = logging.getLogger("dofbot_rgbd")

DEFAULT_CONFIG = "configs/default.yaml"


# --------------------------------------------------------------------- args


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=DEFAULT_CONFIG, help="path to YAML config")
    p.add_argument(
        "--input",
        default=None,
        help="recording dir to replay instead of opening the live camera",
    )
    p.add_argument(
        "--backend",
        choices=["auto", "orbbec", "replay"],
        default="auto",
        help="camera backend (default: auto = replay if --input, else orbbec)",
    )
    p.add_argument("--frames", type=int, default=None, help="max frames to process")
    p.add_argument("--display", action="store_true", help="open GUI windows")
    p.add_argument("--headless", action="store_true", help="no GUI (default; never calls imshow)")
    p.add_argument("--log-level", default=None, help="override config log level")
    p.add_argument(
        "--fps", type=float, default=0.0, help="replay pacing in fps (0 = as fast as possible)"
    )
    p.add_argument("--loop", action="store_true", help="loop replay recording endlessly")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dofbot_rgbd",
        description="DOFBOT Pro RGB-D perception module (see README.md)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("probe", help="inspect camera / recording capabilities")
    add_common_args(p)
    p.add_argument("--json", dest="json_out", default=None, help="save probe report to file")

    p = sub.add_parser("view", help="live synchronized RGB-D preview")
    add_common_args(p)
    p.add_argument("--snapshot-dir", default=None, help="dir for 's'-key snapshots")

    p = sub.add_parser("detect-red", help="red target detection only")
    add_common_args(p)
    p.add_argument("--image", default=None, help="offline: run detection on one image file")

    p = sub.add_parser("tune-hsv", help="interactive HSV threshold tuning (needs --display)")
    add_common_args(p)
    p.add_argument("--save-to", default="configs/tuned_hsv.yaml", help="where 's' saves ranges")

    p = sub.add_parser("run", help="full pipeline with structured output")
    add_common_args(p)
    p.add_argument("--jsonl", default=None, help="append observations to this JSONL file")
    p.add_argument("--snapshot-dir", default=None, help="dir for 's'-key snapshots")

    p = sub.add_parser("record", help="record a replayable RGB-D session")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--output", required=True, help="output recording dir")
    p.add_argument("--frames", type=int, default=None)
    p.add_argument("--backend", choices=["auto", "orbbec"], default="auto")
    p.add_argument("--log-level", default=None)

    p = sub.add_parser("replay", help="replay a recording (same display as view)")
    add_common_args(p)
    p.add_argument("--snapshot-dir", default=None, help="dir for 's'-key snapshots")

    return parser


def load_config(path: str) -> Config:
    cfg = Config.from_yaml(path)
    return cfg


def setup_logging(level: str) -> None:
    # force=True re-binds the stream handler to the CURRENT stderr, so
    # repeated in-process calls (tests, embedding) keep logging visible.
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def check_display_flags(args: argparse.Namespace) -> bool:
    if args.display and args.headless:
        raise ConfigError("--display and --headless are mutually exclusive")
    return bool(args.display)


# ---------------------------------------------------------------- backends


def build_backend(args: argparse.Namespace, cfg: Config) -> CameraBackend:
    use_input = args.input is not None or args.backend == "replay"
    use_orbbec = args.backend == "orbbec"
    if use_orbbec and use_input:
        raise ConfigError("--backend orbbec cannot be combined with --input")
    if args.backend == "replay" and args.input is None:
        raise ConfigError("--backend replay requires --input <recording dir>")
    if use_input:
        if not Path(args.input).is_dir():
            raise CameraOpenError(
                f"recording dir not found: {args.input}. Record one with "
                "`python -m dofbot_rgbd.cli record --output <dir>`"
            )
        return ReplayCameraBackend(args.input, fps=args.fps, loop=args.loop)
    if sdk_available() is None:
        raise CameraOpenError(
            "live camera backend selected but pyorbbecsdk is not importable. "
            "Install the vendor SDK on the Jetson (scripts/jetson_setup.sh) or use "
            "--input <recording> for replay."
        )
    return OrbbecCameraBackend(cfg.camera)


# ------------------------------------------------------------------ probe


def cmd_probe(args: argparse.Namespace, cfg: Config) -> int:
    backend = build_backend(args, cfg)
    with backend:
        info = backend.probe_info()
    text = json.dumps(info, indent=2, ensure_ascii=False, default=str)
    print(text)
    if getattr(args, "json_out", None):
        Path(args.json_out).write_text(text, encoding="utf-8")
        print(f"probe report saved to {args.json_out}")
    return 0


# ------------------------------------------------------------ view / replay


def save_view_snapshot(snap_dir: Path, frame, cfg: Config, label: str = "view") -> None:
    snap_dir.mkdir(parents=True, exist_ok=True)
    name = f"{label}_{frame.frame_number:06d}"
    cv2.imwrite(str(snap_dir / f"{name}.color.png"), frame.color_bgr)
    raw = meters_to_raw(frame.depth, frame.depth_scale, cfg.camera.depth_scale_unit)
    cv2.imwrite(str(snap_dir / f"{name}.depth.png"), raw)
    cv2.imwrite(
        str(snap_dir / f"{name}.depth_pseudo.png"),
        depth_pseudocolor(frame.depth, cfg.depth.min_m, cfg.depth.max_m),
    )
    meta = {
        "frame_number": frame.frame_number,
        "color_timestamp_ms": frame.color_timestamp_ms,
        "depth_timestamp_ms": frame.depth_timestamp_ms,
        "sync_delta_ms": frame.sync_delta_ms,
        "depth_scale": frame.depth_scale,
        "depth_scale_unit": cfg.camera.depth_scale_unit,
        "alignment_method": frame.alignment_method,
        "alignment_verified": frame.alignment_verified,
        "intrinsics": frame.intrinsics.as_dict() if frame.intrinsics else None,
    }
    (snap_dir / f"{name}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("snapshot saved: %s", snap_dir / f"{name}.*")


def cmd_view(args: argparse.Namespace, cfg: Config) -> int:
    display = check_display_flags(args)
    backend = build_backend(args, cfg)
    stats = RunStats()
    snap_dir = Path(args.snapshot_dir) if args.snapshot_dir else None
    if snap_dir is not None:
        snap_dir.mkdir(parents=True, exist_ok=True)
    window = DisplayWindow("dofbot_rgbd") if display else None
    fps = 0.0
    last = time.monotonic()
    consecutive_failures = 0
    try:
        with backend:
            n = 0
            while args.frames is None or n < args.frames:
                frame = backend.get_frame()
                if frame is None:
                    consecutive_failures += 1
                    if consecutive_failures > cfg.camera.max_consecutive_failures:
                        raise CameraFailure(
                            f"no frame for {consecutive_failures} attempts; giving up"
                        )
                    if n % 30 == 0:
                        logger.warning("camera timeout (attempt %d)", consecutive_failures)
                    continue
                consecutive_failures = 0
                n += 1
                stats.frames += 1
                stats.bump("frame")
                if frame.sync_delta_ms > cfg.camera.max_sync_delta_ms:
                    stats.sync_errors += 1
                    if n % 30 == 0:
                        logger.warning(
                            "sync_error: |color-depth| = %.1f ms > %.1f ms",
                            frame.sync_delta_ms,
                            cfg.camera.max_sync_delta_ms,
                        )
                now = time.monotonic()
                if now - last > 0:
                    inst = 1.0 / (now - last)
                    fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
                last = now
                if window is not None:
                    annotated = annotate_detection(
                        frame.color_bgr,
                        None,
                        status_text="VIEW",
                        extra_lines=[
                            f"fps={fps:.1f} align={frame.alignment_method}"
                            + (" verified" if frame.alignment_verified else " UNVERIFIED"),
                            f"sync_delta={frame.sync_delta_ms:.1f}ms",
                        ],
                    )
                    window.show(
                        "view",
                        np.hstack(
                            [
                                annotated,
                                depth_pseudocolor(frame.depth, cfg.depth.min_m, cfg.depth.max_m),
                            ]
                        ),
                    )
                    window.show(
                        "overlay",
                        blend_depth_overlay(
                            frame.color_bgr, frame.depth, cfg.depth.min_m, cfg.depth.max_m
                        ),
                    )
                    key = window.wait_key(1)
                    if key in (ord("q"), 27):
                        logger.info("quit requested")
                        break
                    if key == ord("s") and snap_dir is not None:
                        save_view_snapshot(snap_dir, frame, cfg)
                elif n % 30 == 0:
                    logger.info(
                        "view: frame=%d fps=%.1f sync_delta=%.1fms align=%s",
                        frame.frame_number,
                        fps,
                        frame.sync_delta_ms,
                        frame.alignment_method,
                    )
    finally:
        if window is not None:
            window.close()
    logger.info("view finished: %s", stats.summary())
    return 0


# ------------------------------------------------------------- detect-red


def print_detection_line(frame_number: int, det) -> None:
    if det.found:
        u, v = det.center_uv
        print(
            f"frame={frame_number} found=1 region={det.horizontal_region} "
            f"uv=({u},{v}) area={det.contour_area_px:.0f}px candidates={det.candidate_count}"
        )
    else:
        print(f"frame={frame_number} found=0 candidates={det.candidate_count}")


def cmd_detect_red(args: argparse.Namespace, cfg: Config) -> int:
    detector = RedDetector(cfg.detection)
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"error: cannot read image '{args.image}'")
            return 1
        det = detector.detect(img)
        print_detection_line(0, det)
        if check_display_flags(args):
            window = DisplayWindow("dofbot_rgbd")
            try:
                window.show("detect", annotate_detection(img, det, status_text="DETECT"))
                print("press any key in the window to close")
                window.wait_key(0)
            finally:
                window.close()
        return 0

    display = check_display_flags(args)
    backend = build_backend(args, cfg)
    window = DisplayWindow("dofbot_rgbd") if display else None
    n = 0
    try:
        with backend:
            while args.frames is None or n < args.frames:
                frame = backend.get_frame()
                if frame is None:
                    if n % 30 == 0:
                        logger.warning("camera timeout")
                    continue
                n += 1
                det = detector.detect(frame.color_bgr)
                print_detection_line(frame.frame_number, det)
                if window is not None:
                    window.show(
                        "detect",
                        annotate_detection(frame.color_bgr, det, status_text="DETECT"),
                    )
                    key = window.wait_key(1)
                    if key in (ord("q"), 27):
                        break
    finally:
        if window is not None:
            window.close()
    return 0


# --------------------------------------------------------------- tune-hsv


def _tune_detection_config(cfg: Config, values: dict) -> object:
    from dataclasses import replace

    from dofbot_rgbd.config import DetectionConfig

    det = DetectionConfig(
        hsv_red_ranges=[
            {
                "low": [values["H1L"], values["S1L"], values["V1L"]],
                "high": [values["H1U"], values["S1U"], values["V1U"]],
            },
            {
                "low": [values["H2L"], values["S2L"], values["V2L"]],
                "high": [values["H2U"], values["S2U"], values["V2U"]],
            },
        ],
        **{
            k: getattr(cfg.detection, k)
            for k in (
                "gaussian_blur_ksize",
                "morph_open_ksize",
                "morph_close_ksize",
                "morph_iterations",
                "min_area_px",
                "max_area_px",
                "min_fill_ratio",
                "aspect_ratio",
                "center_band",
            )
        },
    )
    return replace(cfg, detection=det)


def cmd_tune_hsv(args: argparse.Namespace, cfg: Config) -> int:
    if not check_display_flags(args):
        raise GuiUnavailableError(
            "tune-hsv needs interactive windows; run with --display on a machine with "
            "a display. Alternative: edit configs/default.yaml hsv_red_ranges directly "
            "and test with `detect-red --image <png>`."
        )
    backend = build_backend(args, cfg)
    win_name = "tune-hsv"
    window = DisplayWindow("dofbot_rgbd")
    trackbars = {
        "H1L": 0,
        "H1U": 10,
        "S1L": 90,
        "S1U": 255,
        "V1L": 60,
        "V1U": 255,
        "H2L": 170,
        "H2U": 180,
        "S2L": 90,
        "S2U": 255,
        "V2L": 60,
        "V2U": 255,
    }
    # initialize from config
    for i, r in enumerate(cfg.detection.hsv_red_ranges, start=1):
        trackbars[f"H{i}L"], trackbars[f"S{i}L"], trackbars[f"V{i}L"] = r["low"]
        trackbars[f"H{i}U"], trackbars[f"S{i}U"], trackbars[f"V{i}U"] = r["high"]

    def init_trackbars() -> None:
        for name, val in trackbars.items():
            maxv = 180 if name.startswith("H") else 255
            # createTrackbar once per window/name; recreate window if needed
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            try:
                cv2.createTrackbar(name, win_name, int(val), maxv, lambda v: None)
            except cv2.error:
                cv2.setTrackbarPos(name, win_name, int(val))
            # restructure: simpler to call setTrackbarPos after ensure
            cv2.setTrackbarPos(name, win_name, int(val))

    def read_trackbars() -> dict:
        return {name: cv2.getTrackbarPos(name, win_name) for name in trackbars}

    def ranges_yaml(values: dict) -> str:
        return (
            "hsv_red_ranges:\n"
            f"  - {{ low: [{values['H1L']}, {values['S1L']}, {values['V1L']}], "
            f"high: [{values['H1U']}, {values['S1U']}, {values['V1U']}] }}\n"
            f"  - {{ low: [{values['H2L']}, {values['S2L']}, {values['V2L']}], "
            f"high: [{values['H2U']}, {values['S2U']}, {values['V2U']}] }}\n"
        )

    try:
        init_trackbars()
    except cv2.error as e:
        raise GuiUnavailableError(f"cannot create trackbars: {e}") from None
    print("tune-hsv keys: [p]rint values | [r]eset | [s]ave to", args.save_to, "| [q]uit")
    try:
        with backend:
            while True:
                frame = backend.get_frame()
                if frame is None:
                    continue
                values = read_trackbars()
                tuned = _tune_detection_config(cfg, values)
                det = RedDetector(tuned.detection).detect(frame.color_bgr)
                annotated = annotate_detection(frame.color_bgr, det, status_text="TUNE")
                window.show(win_name, annotated)
                key = window.wait_key(30)
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    print(ranges_yaml(values))
                if key == ord("s"):
                    Path(args.save_to).parent.mkdir(parents=True, exist_ok=True)
                    Path(args.save_to).write_text(ranges_yaml(values), encoding="utf-8")
                    print(f"saved ranges to {args.save_to}; merge into configs/default.yaml")
    finally:
        window.close()
    return 0


# ------------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace, cfg: Config) -> int:
    display = check_display_flags(args)
    backend = build_backend(args, cfg)
    jsonl = JsonlWriter(args.jsonl) if args.jsonl else None
    pipeline = Pipeline(backend, cfg, jsonl=jsonl)  # writes the JSONL meta line itself

    def on_obs(obs: TargetObservation3D) -> None:
        if obs.frame_number % cfg.runtime.log_every_n_frames == 0:
            print(obs.terminal_line(pipeline.fps))

    try:
        with backend:
            stats = pipeline.run(
                max_frames=args.frames,
                on_observation=on_obs,
                display=display,
                snapshot_dir=args.snapshot_dir or (cfg.runtime.snapshot_dir if display else None),
            )
    finally:
        pipeline.close()
    logger.info("run finished: %s", stats.summary())
    return 0


# ----------------------------------------------------------------- record


def cmd_record(args: argparse.Namespace, cfg: Config) -> int:
    backend = build_backend(args, cfg)
    if backend.name == "replay":
        raise CameraOpenError("cannot record from the replay backend; connect the live camera")
    writer = None
    n = 0
    try:
        with backend:
            while args.frames is None or n < args.frames:
                frame = backend.get_frame()
                if frame is None:
                    logger.warning("camera timeout while recording; retrying")
                    continue
                if writer is None:
                    writer = RecordingWriter(
                        args.output,
                        meta_extra={
                            "depth_scale": float(frame.depth_scale),
                            "depth_scale_unit": cfg.camera.depth_scale_unit,
                            "color_shape": list(frame.color_bgr.shape),
                            "depth_shape": list(frame.depth.shape),
                            "intrinsics": frame.intrinsics.as_dict() if frame.intrinsics else None,
                            "is_depth_aligned_to_color": frame.is_depth_aligned_to_color,
                            "alignment_verified": frame.alignment_verified,
                            "alignment_method": frame.alignment_method,
                            "source": {
                                "backend": backend.name,
                                "sdk_version": sdk_available(),
                            },
                            "config": cfg.snapshot_dict(),
                        },
                    )
                writer.write_frame(frame)
                n += 1
                if n % 30 == 0:
                    logger.info("recorded %d frames", n)
    finally:
        if writer is not None:
            writer.close()
    logger.info("record finished: %d frames in %s", n, args.output)
    return 0


# ------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = None
    try:
        cfg = load_config(args.config)
        setup_logging(args.log_level or cfg.runtime.log_level)
        if args.command == "probe":
            return cmd_probe(args, cfg)
        if args.command == "view":
            return cmd_view(args, cfg)
        if args.command == "detect-red":
            return cmd_detect_red(args, cfg)
        if args.command == "tune-hsv":
            return cmd_tune_hsv(args, cfg)
        if args.command == "run":
            return cmd_run(args, cfg)
        if args.command == "record":
            return cmd_record(args, cfg)
        if args.command == "replay":
            return cmd_view(args, cfg)
        parser.error(f"unknown command {args.command}")
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    except CameraOpenError as e:
        print(f"camera error: {e}", file=sys.stderr)
        return 1
    except CameraFailure as e:
        print(f"pipeline stopped: {e}", file=sys.stderr)
        return 1
    except GuiUnavailableError as e:
        print(f"display error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; releasing camera and windows", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
