#!/usr/bin/env python3
"""Camera GIL probe — suspect #1 for `main.py --IK` tremor, arm NOT attached.

Runs the real 500 Hz deadline_control_loop (same tune_runtime as production)
in a background thread while the main thread replays the --IK poll workload:
`cam.get_frame()` alone, then get_frame + resize overlay + imshow + waitKey —
the same chain TrajectoryRunner._poll_motion drives during streamed motion.
If the camera's C calls hold the GIL, the control thread's tick-gap buckets
fill up — readable evidence instead of guessing.

    python scripts/calib/cam_gil_probe.py --seconds 20            # all three loads
    python scripts/calib/cam_gil_probe.py --load ui --cb-ms 0.6   # UI load, 0.6 ms cb
    python scripts/calib/cam_gil_probe.py --fake-cam 8            # self-check: 8 ms
                                                          # usleep holds at 30 Hz

--cb-ms burns N ms of Python per control tick to model the real callback's
GIL-bound cost (gravity-FF pinocchio + CAN requests) — without it, an empty
callback understates how little headroom the loop actually has."""
from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.camera_utils import load_config  # noqa: E402
from utils.smooth_motion import deadline_control_loop, tune_runtime  # noqa: E402

_usleep = ctypes.PyDLL("libc.so.6").usleep


class FakeArm:
    def __init__(self):
        self._ctrl_rate = 500.0
        self._running = True


def _burn_cb(ms: float):
    def cb(_a, _dt):
        if ms > 0:
            end = time.perf_counter() + ms / 1e3
            x = 0
            while time.perf_counter() < end:
                x += 1
    return cb


def _fmt_stats(stats: dict, ticks: int) -> str:
    g = {k: int(stats.get(k, 0)) for k in ("gap_lt_2p5ms", "gap_2p5_6ms", "gap_gt_6ms")}
    tot = max(1, sum(g.values()))
    cb_mean = stats.get("cb_ms_sum", 0.0) / max(1, stats.get("cb_n", 0))
    return (f"lt2.5={g['gap_lt_2p5ms']:5d}({g['gap_lt_2p5ms']/tot:4.0%}) "
            f"2.5-6={g['gap_2p5_6ms']:5d}({g['gap_2p5_6ms']/tot:4.0%}) "
            f"gt6={g['gap_gt_6ms']:5d}({g['gap_gt_6ms']/tot:4.0%}) "
            f"max={stats.get('gap_max_ms', 0):5.1f}ms overruns={int(stats.get('overruns', 0)):4d} "
            f"cb={cb_mean:.2f}/{stats.get('cb_ms_max', 0):.1f}ms ticks={ticks}")


def _start_control(cb_ms: float) -> tuple[FakeArm, dict, threading.Thread]:
    stats: dict = {}
    arm = FakeArm()
    arm._ctrl_fn = _burn_cb(cb_ms)
    th = threading.Thread(target=deadline_control_loop, args=(arm, 0, stats), daemon=True)
    th.start()
    return arm, stats, th


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", choices=["none", "get_frame", "ui", "all"], default="all")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--cb-ms", type=float, default=0.4,
                    help="synthetic per-tick callback cost (model of real _loop_cb)")
    ap.add_argument("--fake-cam", type=float, default=None, metavar="MS",
                    help="no camera: inject MS ms GIL-holding usleep at 30 Hz (self-check)")
    ap.add_argument("--no-ui", action="store_true", help="skip the imshow load (headless)")
    a = ap.parse_args()

    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    scfg = (cfg.get("robot") or {}).get("motion_smoothing") or {}
    tune_runtime({**{"switch_interval_s": 0.001, "gc_freeze": True}, **scfg})

    cam = None
    if a.fake_cam is None:
        from drivers.camera import make_camera
        cam = make_camera(cfg)
        cam.open()
        cam.warm_up(15)
        print(f"[cam] opened {cfg.get('camera', {}).get('type')}")

    win = None
    if not a.no_ui and a.fake_cam is None:
        try:
            import cv2
            win = "cam_gil_probe"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        except Exception as e:
            print(f"[warn] no display for the ui load: {e}")
            win = None

    loads = ["none", "get_frame"] + (["ui"] if win is not None and not a.no_ui else [])
    if a.load != "all":
        loads = [a.load] if a.load != "ui" or win is not None else []
    if a.fake_cam is not None:
        loads = ["get_frame"]

    for load in loads:
        arm, stats, th = _start_control(a.cb_ms)
        frame_ms: list[float] = []
        time.sleep(0.2)
        # reset after warm-up so only the load window counts
        for k in ("gap_lt_2p5ms", "gap_2p5_6ms", "gap_gt_6ms", "overruns",
                  "gap_max_ms", "cb_ms_sum", "cb_ms_max", "cb_n"):
            stats.pop(k, None)
        end = time.perf_counter() + a.seconds
        if load == "none":
            while time.perf_counter() < end:
                time.sleep(0.05)
        elif a.fake_cam is not None:
            while time.perf_counter() < end:
                time.sleep(1.0 / 30.0)
                t0 = time.perf_counter()
                _usleep(int(a.fake_cam * 1000))
                frame_ms.append((time.perf_counter() - t0) * 1e3)
        else:
            import cv2
            while time.perf_counter() < end:
                t0 = time.perf_counter()
                f, _ = cam.get_frame()
                frame_ms.append((time.perf_counter() - t0) * 1e3)
                if load == "ui" and f is not None:
                    disp = cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                    cv2.putText(disp, "probe", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
                    cv2.imshow(win, disp)
                    cv2.waitKey(1)
        arm._running = False
        th.join(timeout=2.0)
        fm = np.asarray(frame_ms) if frame_ms else np.zeros(1)
        prt = (f" get_frame n={len(fm):4d} p50={np.percentile(fm,50):5.1f} "
               f"p99={np.percentile(fm,99):5.1f} max={fm.max():5.1f}ms") if frame_ms else ""
        tag = f"fake {a.fake_cam}ms" if a.fake_cam is not None else load
        print(f"[{tag:>12s} cb={a.cb_ms}ms] {_fmt_stats(stats, int(stats.get('cb_n', 0)))}{prt}")

    if cam is not None:
        cam.close()
    print("note: gap buckets count >2.5 ms stalls; production overruns only count >6 ms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
