#!/usr/bin/env python3
"""Independent entry for the pure-vision eye-in-hand hand servo (20261202-03)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "reference" / "reBot-DevArm-Grasp"
REBOT_HAND_PYTHON = Path("/home/knox/miniforge3/envs/rebot-hand/bin/python")
if str(DEV) not in sys.path:
    sys.path.insert(0, str(DEV))

from utils.hand_servo_core import LoopbackHandDetector, parse_hand_servo_config  # noqa: E402
from utils.hand_servo_flow import (  # noqa: E402
    HandServoRuntime, LiveHandServoRunner, load_default_cfg, load_hand_eye, run_selftest,
)
from utils.hand_servo_ui import HandServoUIServer  # noqa: E402
from utils.urdf_mesh_assets import UrdfMeshAssets  # noqa: E402


def _apply_overrides(raw: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    out = dict(raw)
    for cli, key in (
        ("port", "ui_port"), ("landmark_url", "landmark_url"), ("vel_scale", "vel_scale"),
        ("tcp_vel", "max_tcp_vel_m_s"), ("cam_dist", "cam_keep_distance_m"),
        ("tip_dist", "min_tip_hand_dist_m"), ("sim_cam_pose", "sim_cam_pose"),
        ("look_pitch", "look_pitch_deg"),
    ):
        v = getattr(args, cli, None)
        if v is not None:
            out[key] = v
    if args.roll:
        out["enable_roll_follow"] = True
    return out


def _parse_cam_res(spec: Optional[str], cam_cfg: dict[str, Any], *, live: bool) -> tuple[int, int, int]:
    if spec:
        wh, _, fps_s = str(spec).partition("@")
        w_s, _, h_s = wh.lower().partition("x")
        return int(w_s), int(h_s), int(fps_s or (60 if live else 30))
    if live:
        return 848, 480, 60
    return (
        int(cam_cfg.get("color_width", 1280)),
        int(cam_cfg.get("color_height", 720)),
        int(cam_cfg.get("fps", 30)),
    )


def _open_wrist_camera(
    cfg: dict[str, Any], *, required: bool, live: bool, cam_res: Optional[str] = None, cam_align: Optional[str] = None,
) -> Any:
    try:
        cam_cfg = dict(cfg.get("camera") or {})
        w, h, fps = _parse_cam_res(cam_res, cam_cfg, live=live)
        align_mode = str(cam_align or ("hw" if live else "sw"))
        frame_sync = bool(live)
        from drivers.camera.orbbec_gemini2 import OrbbecGemini2
        cam = OrbbecGemini2(
            width=w, height=h, fps=fps, calib_dir=cam_cfg.get("calib_dir"),
            align_mode=align_mode, frame_sync=frame_sync,
            depth_filters=bool(cam_cfg.get("depth_filters", False)),
            sdk_distortion=bool(cam_cfg.get("sdk_distortion", False)),
        )
        cam.open()
        cam.warm_up(8)
        print(f"[hand-servo] wrist camera opened ({w}x{h}@{fps} align={align_mode} sync={frame_sync})", flush=True)
        return cam
    except Exception as exc:
        if required:
            raise RuntimeError(f"wrist camera open failed in --live: {exc}") from exc
        print(f"[hand-servo] wrist camera unavailable; using synthetic offline frames: {exc}", flush=True)
        return None


def _check_can_interface(iface: str = "can0") -> None:
    """Fail closed before RebotArm() if Linux SocketCAN interface is missing/down."""
    net_dir = Path("/sys/class/net") / iface
    if not net_dir.is_dir():
        raise RuntimeError(
            f"SocketCAN interface {iface!r} not found. 请先上电并运行：bash {ROOT / 'scripts' / 'can_up_linux.sh'}"
        )
    try:
        flags = int((net_dir / "flags").read_text(encoding="utf-8").strip(), 0)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot read {net_dir / 'flags'}: {exc}. 请运行：bash {ROOT / 'scripts' / 'can_up_linux.sh'}"
        ) from exc
    if (flags & 0x1) == 0:
        raise RuntimeError(
            f"SocketCAN interface {iface!r} is DOWN. 请先运行：bash {ROOT / 'scripts' / 'can_up_linux.sh'}"
        )


def _ensure_landmark_server(hcfg: Any, *, no_auto: bool = False, hand_python: Optional[Path] = None) -> Optional[subprocess.Popen[Any]]:
    """Verify loopback landmark service is up; auto-launch in rebot-hand if requested."""
    det = LoopbackHandDetector(hcfg.landmark_url, timeout_s=0.4)
    try:
        det.health()
        det.close()
        return None
    except Exception:
        det.close()

    if no_auto:
        raise RuntimeError(
            f"hand landmark server unreachable at {hcfg.landmark_url} (--no-auto-landmark set)"
        )

    py_bin = Path(hand_python) if hand_python is not None else REBOT_HAND_PYTHON
    if not py_bin.is_file():
        raise RuntimeError(
            f"hand landmark server unreachable at {hcfg.landmark_url} and isolated interpreter missing: {py_bin}"
        )
    u = urlparse(str(hcfg.landmark_url))
    host = u.hostname or "127.0.0.1"
    port = int(u.port or 8769)
    log_dir = DEV / "Log"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / "hand_landmark_server.log", "ab")
    cmd = [
        str(py_bin), str(ROOT / "tools" / "hand_landmark_server.py"),
        "--host", host, "--port", str(port), "--model", str(hcfg.model_path),
    ]
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    log_file.close()
    print(f"[hand-servo] starting MediaPipe microservice ({py_bin.parent.parent.name}) on {host}:{port}...", flush=True)
    deadline = time.monotonic() + 12.0
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"hand_landmark_server exited early (rc={proc.returncode}); check {log_dir / 'hand_landmark_server.log'}"
            )
        probe = LoopbackHandDetector(hcfg.landmark_url, timeout_s=0.4)
        try:
            probe.health()
            probe.close()
            print(f"[hand-servo] hand landmark microservice ready: {hcfg.landmark_url}", flush=True)
            return proc
        except Exception as exc:
            last_err = exc
            probe.close()
            time.sleep(0.15)
    _stop_landmark_proc(proc)
    raise RuntimeError(f"hand landmark server start timed out ({hcfg.landmark_url}): {last_err}")


def _stop_landmark_proc(proc: Optional[subprocess.Popen[Any]]) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
    except Exception:
        pass


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sim-only", action="store_true", help="unpowered digital-twin preview (default)")
    mode.add_argument("--live", action="store_true", help="powered robot mode")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--port", type=int)
    ap.add_argument("--landmark-url")
    ap.add_argument("--no-auto-landmark", action="store_true", help="do not auto-start rebot-hand landmark server")
    ap.add_argument("--vel-scale", type=float)
    ap.add_argument("--tcp-vel", type=float)
    ap.add_argument("--cam-dist", type=float)
    ap.add_argument("--tip-dist", type=float)
    ap.add_argument("--look-pitch", type=float)
    ap.add_argument("--sim-cam-pose")
    ap.add_argument("--cam-res", help="WxH@FPS override (live default 848x480@60)")
    ap.add_argument("--cam-align", choices=("sw", "hw", "auto"))
    ap.add_argument("--roll", action="store_true", help="enable roll following")
    ap.add_argument("--log", action="store_true", help="record per-frame JSONL servo log & 1 Hz stats")
    ap.add_argument("--no-estop", action="store_true", help="forbidden in --live; accepted only to fail closed")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest()
        return 0
    if args.live and args.no_estop:
        print("FATAL: --live --no-estop is forbidden", file=sys.stderr)
        return 2

    cfg = load_default_cfg()
    raw = _apply_overrides(dict(cfg.get("hand_servo") or {}), args)
    try:
        hcfg = parse_hand_servo_config(raw)
    except ValueError as exc:
        print(f"FATAL: invalid hand_servo config: {exc}", file=sys.stderr)
        return 2
    # CLI explicitly enables the independent mode; default.yaml stays enabled=false.
    hcfg = type(hcfg)(**{**hcfg.__dict__, "enabled": True})
    sim_only = not args.live

    if args.live and ((cfg.get("estop") or {}).get("enabled") is False):
        print("FATAL: --live requires estop.enabled != false", file=sys.stderr)
        return 2

    T_he = load_hand_eye()
    runtime: Any = None
    camera: Any = None
    landmark_proc: Optional[subprocess.Popen[Any]] = None
    ui: Any = None
    stop_evt = threading.Event()
    prev_handlers: dict[int, Any] = {}

    def _on_sig(signum: int, _frame: Any) -> None:
        stop_evt.set()
        if runtime is not None and hasattr(runtime, "_exit_requested"):
            try:
                runtime._exit_requested.set()
            except Exception:
                pass

    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_sig)
            except Exception:
                pass

    try:
        try:
            if args.live:
                _check_can_interface("can0")
                from utils import cpp_backend as _cppb
                _cppb.resolve_backend(cfg, "cpp", "rt")
                _cppb.resolve_backend(cfg, "cpp", "planner")
            landmark_proc = _ensure_landmark_server(hcfg, no_auto=bool(args.no_auto_landmark))
            camera = _open_wrist_camera(
                cfg, required=bool(args.live), live=bool(args.live), cam_res=args.cam_res, cam_align=args.cam_align,
            )
            if args.live:
                runtime = LiveHandServoRunner(
                    cfg, hcfg, T_he, camera=camera, no_estop=bool(args.no_estop), log_enabled=bool(args.log),
                )
                runtime.connect_and_ready()
            else:
                runtime = HandServoRuntime(
                    cfg, hcfg, T_he, sim_only=True, camera=camera, log_enabled=bool(args.log),
                )
        except Exception as exc:
            if runtime is not None:
                try:
                    runtime.stop()
                except Exception:
                    pass
                runtime = None
            elif camera is not None and hasattr(camera, "close"):
                try:
                    camera.close()
                except Exception:
                    pass
            _stop_landmark_proc(landmark_proc)
            landmark_proc = None
            print(f"FATAL: hand servo startup gate failed: {exc}", file=sys.stderr)
            return 2

        assets = UrdfMeshAssets()
        ui = HandServoUIServer(
            host=hcfg.ui_host, port=hcfg.ui_port,
            state_provider=runtime.state, control_handler=runtime.control,
            camera_jpeg_provider=runtime.camera_jpeg, urdf_assets=assets,
        )
        runtime.start()
        ui.start()
        mode_tag = "sim-only（无动力数字孪生预览）" if sim_only else "LIVE（真机 C++ 500 Hz 柔顺闭环 + 防空中断电保护）"
        print(f"[hand-servo] {mode_tag}", flush=True)
        print(f"[hand-servo] 打开浏览器: {ui.url}", flush=True)
        if getattr(runtime, "log_path", None) is not None:
            print(f"[hand-servo] 诊断日志: {runtime.log_path}", flush=True)
        print("[hand-servo] 操作提示: 启动默认为 PAUSED -> 点击网页「开始追踪」激活; Ctrl+Space/网页急停回溯; Ctrl+C/关终端自动柔刹折叠回休眠位后才断电。", flush=True)
        try:
            while not stop_evt.is_set() and not getattr(runtime, "exit_requested", False):
                stop_evt.wait(0.20)
        except KeyboardInterrupt:
            pass
    finally:
        # Safety ordering is mandatory: ALWAYS run runtime.stop() (safe_exit fold->rest->fade->disable)
        # BEFORE tearing down the UI or stopping the landmark sidecar process.
        if runtime is not None:
            try:
                runtime.stop()
            except Exception as exc:
                print(f"[hand-servo][WARN] runtime.stop failed: {exc}", file=sys.stderr)
        if ui is not None:
            try:
                ui.close()
            except Exception as exc:
                print(f"[hand-servo][WARN] ui.close failed: {exc}", file=sys.stderr)
        _stop_landmark_proc(landmark_proc)
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
