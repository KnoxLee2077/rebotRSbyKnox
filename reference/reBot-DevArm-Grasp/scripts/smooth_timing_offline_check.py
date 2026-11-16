#!/usr/bin/env python3
"""Offline check for the deadline_control_loop tick-gap histogram.

Injects GIL-holding stalls from the main thread via ctypes.PyDLL — calls
through PyDLL do NOT release the GIL (unlike CDLL), so usleep(N) blocks the
control thread exactly like a camera driver's C call that holds the GIL.

Injection of 0 / 3 / 10 ms every ~30 ms should land in the
lt_2p5 / 2p5_6 / gt_6 buckets respectively (3 ms chosen instead of 4 so the
resulting ~5 ms start-to-start gap sits clear of the 6 ms boundary)."""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.smooth_motion import deadline_control_loop, tune_runtime, DEFAULTS  # noqa: E402

_usleep = ctypes.PyDLL("libc.so.6").usleep


class FakeArm:
    def __init__(self):
        self._ctrl_rate = 500.0
        self._running = True
        self._spin_s = 0.0

    def _ctrl_fn(self, _arm, _dt):
        if self._spin_s > 0:
            end = time.perf_counter() + self._spin_s
            while time.perf_counter() < end:
                pass


def run_case(hold_ms: float, cb_ms: float, seconds: float = 1.5) -> dict:
    stats: dict = {}
    tune_runtime({**DEFAULTS, "switch_interval_s": 0.001, "gc_freeze": False})
    arm = FakeArm()
    arm._spin_s = cb_ms / 1e3
    th = threading.Thread(target=deadline_control_loop, args=(arm, 0, stats), daemon=True)
    th.start()
    time.sleep(0.1)
    period = 0.030
    end = time.perf_counter() + seconds
    injected = 0
    while time.perf_counter() < end:
        time.sleep(period)
        _usleep(int(hold_ms * 1000))   # holds the GIL for hold_ms
        injected += 1
    arm._running = False
    th.join(timeout=2.0)
    stats["_injected"] = injected
    stats["_ticks"] = stats.get("cb_n", 0)
    return stats


def main() -> int:
    ok = True
    for hold, bucket in ((0.0, "gap_lt_2p5ms"), (3.0, "gap_2p5_6ms"), (10.0, "gap_gt_6ms")):
        s = run_case(hold, cb_ms=0.3)
        inj = s["_injected"]
        got = s.get(bucket, 0)
        other = sum(s.get(k, 0) for k in ("gap_lt_2p5ms", "gap_2p5_6ms", "gap_gt_6ms")) - got
        frac = got / max(1, inj)
        print(f"hold={hold:4.1f}ms  ticks={s['_ticks']:5d}  injected={inj}  "
              f"in-{bucket}={got} ({frac:.0%})  other={other}  "
              f"gap_max={s.get('gap_max_ms', 0):.1f}ms  cb_mean={s.get('cb_ms_sum', 0)/max(1,s.get('cb_n',1)):.2f}ms  "
              f"cb_max={s.get('cb_ms_max', 0):.2f}ms")
        # ~each injection should land one gap in the right bucket (allow misses)
        if frac < 0.5:
            print(f"  FAIL: only {frac:.0%} of injections landed in {bucket}")
            ok = False
        if s.get("cb_ms_max", 0) < 0.2:
            print("  FAIL: cb_ms did not record the ~0.3 ms callback")
            ok = False
    print("TIMING CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
