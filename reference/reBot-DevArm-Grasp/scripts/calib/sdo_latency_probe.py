"""Measure SDO 0x7019 round-trip latency + cache-vs-SDO agreement.

READ-ONLY probe: it connects the bus and reads parameters — it never
enables a motor, never sends an MIT frame, never moves the arm. Run it
with the arm already powered and stationary (e.g. while main.py holds a
pose, or after `can_up_linux.sh` with motors enabled by another process).

    python scripts/calib/sdo_latency_probe.py [--samples 200] [--timeout-ms 50]

Use the printed numbers to fill config/default.yaml:
    robot.deep_check.timeout_ms   <-  max p99 across joints, rounded up
    robot.deep_check.period_ticks <-  enough ticks that one SDO read per
        period stays well under the control budget (period_ticks * 2 ms
        should be >> timeout_ms).
"""
from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402

CFG = load_config(PROJECT_ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from reBotArm_control_py.actuator import RebotArm  # noqa: E402

PARAM = 0x7019  # mech position SDO used by the TeachLock deep check


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = min(len(s) - 1, max(0, math.ceil(p / 100.0 * len(s)) - 1))
    return s[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--timeout-ms", type=int, default=50,
                    help="SDO timeout used while probing (ms)")
    ap.add_argument("--settle-s", type=float, default=1.0,
                    help="feedback warm-up before sampling (s)")
    a = ap.parse_args()

    arm = RebotArm()
    arm.connect()          # registers motors; does NOT enable them
    try:
        group = arm.groups.get("arm")
        if group is None:
            print("no groups.arm in hardware config")
            return 1
        names = [jc.name for jc in group._jcfgs]
        motors = [group._mm[nm] for nm in names]
        has_sdo = [hasattr(m, "robstride_get_param_f32") for m in motors]
        print(f"arm joints: {names}  sdo={has_sdo}")

        # warm the cached MIT feedback once (same calls get_state makes)
        t_end = time.monotonic() + a.settle_s
        while time.monotonic() < t_end:
            arm.get_state()
            time.sleep(0.005)

        per_ms: dict[str, list[float]] = {nm: [] for nm in names}
        diffs: dict[str, list[float]] = {nm: [] for nm in names}
        errors: dict[str, int] = {nm: 0 for nm in names}
        for it in range(a.samples):
            arm.get_state()                     # request + poll → fresh cache
            cache = [m.get_state() for m in motors]
            for nm, m, st in zip(names, motors, cache):
                if not hasattr(m, "robstride_get_param_f32"):
                    continue
                t0 = time.perf_counter()
                try:
                    sdo = float(m.robstride_get_param_f32(PARAM, a.timeout_ms))
                    ms = (time.perf_counter() - t0) * 1e3
                except Exception as exc:
                    errors[nm] += 1
                    if it < 3 or errors[nm] % 50 == 0:
                        print(f"  {nm}: SDO error {type(exc).__name__}: {exc}")
                    continue
                per_ms[nm].append(ms)
                if st is not None and math.isfinite(sdo):
                    diffs[nm].append(math.degrees(sdo - float(st.pos)))
            if it % 50 == 49:
                print(f"  ... {it + 1}/{a.samples}")
            time.sleep(0.002)

        print("\n=== SDO round-trip (ms) ===")
        print(f"{'joint':<8} {'n':>5} {'p50':>8} {'p99':>8} {'max':>8} {'errs':>5}")
        all_ms: list[float] = []
        worst_p99 = 0.0
        for nm in names:
            vs = per_ms[nm]
            all_ms += vs
            p50, p99, mx = pct(vs, 50), pct(vs, 99), (max(vs) if vs else float("nan"))
            if vs:
                worst_p99 = max(worst_p99, p99)
            print(f"{nm:<8} {len(vs):>5} {p50:>8.2f} {p99:>8.2f} {mx:>8.2f} {errors[nm]:>5}")
        if all_ms:
            print(f"{'ALL':<8} {len(all_ms):>5} {pct(all_ms,50):>8.2f} "
                  f"{pct(all_ms,99):>8.2f} {max(all_ms):>8.2f}")

        print("\n=== static SDO - MIT cache offset (deg, while stationary) ===")
        print(f"{'joint':<8} {'n':>5} {'mean':>8} {'std':>8} {'min':>8} {'max':>8}")
        for nm in names:
            ds = diffs[nm]
            if not ds:
                continue
            print(f"{nm:<8} {len(ds):>5} {statistics.fmean(ds):>8.3f} "
                  f"{statistics.pstdev(ds) if len(ds) > 1 else 0.0:>8.3f} "
                  f"{min(ds):>8.3f} {max(ds):>8.3f}")

        print("\n=== suggested config ===")
        print(f"  robot.deep_check.timeout_ms: >= worst p99 + margin "
              f"(measured p99 max {worst_p99:.1f} ms; e.g. {math.ceil(worst_p99 * 1.5 / 10) * 10:g})")
        print("  robot.deep_check.period_ticks: >= timeout_ms / 2 ms, with headroom "
              "(each tick is 2 ms; a period smaller than the timeout still serializes reads)")
        return 0
    finally:
        try:
            for ctrl in arm._ctrl_map.values():
                try:
                    ctrl.close()
                except Exception:
                    pass
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
