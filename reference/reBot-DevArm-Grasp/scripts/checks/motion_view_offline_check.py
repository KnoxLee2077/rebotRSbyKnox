#!/usr/bin/env python3
"""Offline check for `ik_candidates.motion_view` (live|throttled|static).

FakeCam counts get_frame calls and can inject a GIL-holding usleep inside
get_frame — the camera-work stand-in — so this file verifies, with the REAL
_poll_motion/_show/_key_poll code and a REAL streamed TrajectoryRunner:

  1. static:   0 get_frame calls during streamed motion (only waitKey polls);
  2. live:     get_frame every poll; throttled: bounded by motion_view_period;
  3. Esc (waitKey->27) still reaches runner -> status "aborted" through the
     smooth decel tail (no command step);
  4. the injected hold produces >2.5 ms tick gaps under live and ~none under
     static — the offline shadow of "static returns to B_join levels".

cv2 GUI calls are monkeypatched (headless); _estop_check untouched (its
latch stays clear, so the abort can only come through the Esc path).
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
from utils import smooth_motion as sm  # noqa: E402
import utils.ik_session as iks  # noqa: E402

_usleep = ctypes.PyDLL("libc.so.6").usleep


class FakeCam:
    def __init__(self, hold_ms: float = 0.0):
        self.calls = 0
        self.hold_ms = hold_ms
        self.img = np.zeros((120, 160, 3), np.uint8)

    def get_frame(self):
        self.calls += 1
        if self.hold_ms:
            _usleep(int(self.hold_ms * 1000))
        return self.img.copy(), None


def _patch_cv2(key_seq):
    """waitKey returns successive keys from key_seq (then -1 forever)."""
    seq = list(key_seq)
    orig = (cv2.imshow, cv2.waitKey, cv2.getWindowProperty)
    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = lambda ms=1: seq.pop(0) if seq else -1
    cv2.getWindowProperty = lambda *a, **k: 1
    return orig


def _unpatch(orig):
    cv2.imshow, cv2.waitKey, cv2.getWindowProperty = orig


def _session(mode: str, cam: FakeCam, period_s: float = 0.05) -> iks.IKSession:
    s = iks.IKSession.__new__(iks.IKSession)
    s.cam = cam
    s._motion_view = mode
    s._mv_period = period_s
    s._live_t = 0.0
    s._seg = "seg"
    s._seg_dirty = True
    s.last_frame = None
    s.snap_display = np.zeros((120, 160, 3), np.uint8)
    s.snap_color = s.snap_display
    s.status = "moving"
    s.win = "mv_offline"
    s.quit = False
    s._cam_stats = {}
    s.cands = []
    s.T_c2b = None
    s.K = None
    s.scale = 0.5
    s.hint = ""
    s.hint_until = 0.0
    s.gd = SimpleNamespace(_trace=None, _smooth_stats={})
    return s


def _mjerk(n: int, amp: float = 0.2) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    b = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    q = np.zeros((n, 6))
    q[:, 1] = amp * b
    return q


def _run_stream(sess, pts, keys):
    """Real stream path: deadline loop + TrajectoryRunner + _poll_motion."""
    stream = sm.SetpointStream(6)
    ctrl = SimpleNamespace(_q_target=np.zeros(6), _qd_target=np.zeros(6),
                           _stop_send=threading.Event(), _send_thread=None,
                           _moving=False, _smooth_stream=stream,
                           sent=[])
    stats: dict = {}
    arm = SimpleNamespace(_ctrl_rate=500.0, _running=True)

    def cb(_a, _dt):
        stream.tick(ctrl, time.perf_counter(), 1.0, 1.5)
        ctrl.sent.append(ctrl._q_target.copy())

    arm._ctrl_fn = cb
    th = threading.Thread(target=sm.deadline_control_loop, args=(arm, 0, stats), daemon=True)
    th.start()
    orig = _patch_cv2(keys)
    try:
        runner = iks.TrajectoryRunner(ctrl, 0.01, smooth_cfg=sm.DEFAULTS, fk=None)
        r = runner.run(pts, poll=sess._poll_motion)
    finally:
        _unpatch(orig)
        arm._running = False
        th.join(timeout=2.0)
    return r, stats, ctrl


def main() -> int:
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    print("motion_view get_frame counting (100 polls each):")
    pts = _mjerk(100)
    for mode, expect in (("static", 0), ("live", None), ("throttled", None)):
        cam = FakeCam()
        sess = _session(mode, cam, period_s=0.02)
        orig = _patch_cv2([])
        t_end = time.monotonic() + 0.35
        try:
            while time.monotonic() < t_end:
                sess._poll_motion()
                time.sleep(0.002)
        finally:
            _unpatch(orig)
        n = cam.calls
        if mode == "static":
            chk("static get_frame == 0", n == 0, f"(n={n})")
        elif mode == "live":
            chk("live get_frame >= 100", n >= 100, f"(n={n})")
        else:
            chk("0 < throttled < live", 0 < n < 100, f"(n={n})")

    print("Esc abort through real streamed run:")
    cam = FakeCam()
    sess = _session("static", cam)
    r, stats, ctrl = _run_stream(sess, pts, [-1] * 30 + [27])
    dq = np.diff(np.asarray(ctrl.sent), axis=0)
    chk("status aborted", r.status == "aborted", f"(status={r.status})")
    chk("smooth decel, no cmd step", dq.size == 0 or np.max(np.abs(dq)) < 0.02,
        f"(max|dq|={np.max(np.abs(dq)) if dq.size else 0:.4f} rad)")
    chk("static+Esc get_frame == 0", cam.calls == 0, f"(n={cam.calls})")

    print("camera hold -> tick gaps, live vs static:")
    cam_l = FakeCam(hold_ms=6.0)
    _r_live, st_live, _ = _run_stream(_session("live", cam_l), pts, [])
    time.sleep(0.05)
    cam_s = FakeCam(hold_ms=6.0)
    r_stat, st_stat, _ = _run_stream(_session("static", cam_s), pts, [])
    gl = st_live.get("gap_2p5_6ms", 0) + st_live.get("gap_gt_6ms", 0)
    gs = st_stat.get("gap_2p5_6ms", 0) + st_stat.get("gap_gt_6ms", 0)
    chk("live run shows >2.5ms stalls", gl > 5, f"(gaps={gl})")
    chk("static run back near B_join", gs <= max(2, gl * 0.2), f"(gaps={gs} vs live {gl})")
    chk("static run finished", r_stat.status == "done", f"(status={r_stat.status})")

    print("MOTION VIEW CHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
