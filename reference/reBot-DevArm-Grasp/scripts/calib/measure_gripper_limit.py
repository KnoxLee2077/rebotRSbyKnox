#!/usr/bin/env python3
"""Interactive gripper jog — find the real open end-stop by hand.

SAFETY MODEL: the motor NEVER moves unless you press a key. No sweep, no
auto motion, no timeouts. Every move is a single small position step with
soft gains; a torque trip or the hard cap refuses further OPEN steps and
tells you.

Keys:
  + / Enter   step +0.05 rad toward OPEN
  ++          step +0.20 rad toward OPEN
  -           step -0.05 rad toward CLOSE
  --          step -0.20 rad toward CLOSE
  z           set-zero: firmware marks CURRENT pos as encoder 0 (= closed)
  w           width-calibration mode (caliper readings)
  q           quit (parks at current pos, then exits)

Watch the PHYSICAL fingers — not the numbers. If the rotor turns but the
fingers don't move, the linkage is still broken: quit and fix it first.

Run:  python scripts/calib/measure_gripper_limit.py
"""

import argparse
import sys
import termios
import time
import tty
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import yaml

from drivers.robot.grasp_driver import (
    GraspDriver,
    ensure_rebot_sdk_in_syspath,
    selected_arm_config,
)

_cfg0 = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "config" / "default.yaml"))
ensure_rebot_sdk_in_syspath((_cfg0.get("robot") or {}).get("repo_root"))

from reBotArm_control_py.actuator import RebotArm  # noqa: E402
from reBotArm_control_py.controllers import RebotArmEndPose  # noqa: E402

HARD_CAP_RAD = 4.8      # legacy absolute refuse line (kept for external refs)
# 20261130-04 T5: the refuse line is now a CLI knob (--hard-cap) so the
# real 5.0+ rad physical stop can be probed safely; TORQUE_TRIP still
# guards every step. Bounds keep the knob inside a sane envelope.
# Review fix: the default stays on the legacy 4.8 refuse line — probing
# beyond it is an explicit opt-in via --hard-cap (new capability defaults
# off, per AGENTS.md §5.3).
DEFAULT_HARD_CAP_RAD = 4.8
MIN_HARD_CAP_RAD = 4.8
MAX_HARD_CAP_RAD = 6.5
TORQUE_TRIP = 0.35      # N·m — refuse further OPEN steps above this
STEP_SMALL = 0.05
STEP_BIG = 0.20
SETTLE_S = 0.4


def parse_hard_cap(raw) -> float:
    """Validate --hard-cap: a finite float in [MIN, MAX] rad. bool /
    non-numeric / NaN/Inf / out of range raise ValueError (fail-closed —
    main() refuses to power the arm on a bad value)."""
    import math
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"--hard-cap must be a finite number in "
            f"[{MIN_HARD_CAP_RAD}, {MAX_HARD_CAP_RAD}] rad, got {raw!r}")
    f = float(raw)
    if not math.isfinite(f) or not (MIN_HARD_CAP_RAD <= f <= MAX_HARD_CAP_RAD):
        raise ValueError(
            f"--hard-cap must be a finite number in "
            f"[{MIN_HARD_CAP_RAD}, {MAX_HARD_CAP_RAD}] rad, got {raw!r}")
    return f


def send(d: GraspDriver, pos: float) -> None:
    d._gripper_group.send_mit(
        np.array([pos], dtype=np.float64),
        vel=np.array([0.0]),
        kp=np.array([3.0]),
        kd=np.array([1.0]),
        tau=np.array([0.0]),
    )


def readkey() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "+":
            # look for a second '+' within 300 ms (non-blocking peek)
            import select
            if select.select([sys.stdin], [], [], 0.3)[0] and sys.stdin.read(1) == "+":
                return "++"
            return "+"
        if ch == "-":
            import select
            if select.select([sys.stdin], [], [], 0.3)[0] and sys.stdin.read(1) == "-":
                return "--"
            return "-"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def width_calibration(d: GraspDriver, target: float) -> float:
    """Hold at the current target; user types the caliper reading (mm)."""
    pos, _, torq = d.get_gripper_state()
    s = input(f"\n  angle={pos:+.3f} rad  torq={torq:+.2f}   width mm = ").strip()
    if not s:
        return target
    try:
        w = float(s) / 1000.0
    except ValueError:
        print("  not a number, skipped")
        return target
    out = Path("Log") / "gripper_width_calib.yaml"
    out.parent.mkdir(exist_ok=True)
    table = yaml.safe_load(open(out)) if out.exists() else {"angle_to_width_m": {}}
    table["angle_to_width_m"][f"{pos:+.4f}"] = w
    yaml.safe_dump(table, open(out, "w"))
    print(f"  recorded {pos:+.3f} rad -> {w * 1000:.1f} mm   (saved -> {out})")
    return target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--hard-cap", type=float, default=DEFAULT_HARD_CAP_RAD,
                    help=f"absolute OPEN refuse line in rad "
                         f"[{MIN_HARD_CAP_RAD}, {MAX_HARD_CAP_RAD}] "
                         f"(default {DEFAULT_HARD_CAP_RAD})")
    args = ap.parse_args()

    try:
        hard_cap = parse_hard_cap(args.hard_cap)
    except ValueError as exc:
        print(f"[Init] {exc}")
        return 2

    cfg = yaml.safe_load(open(args.config))
    robot_cfg = cfg.get("robot", {})
    selected = selected_arm_config(robot_cfg.get("repo_root"))
    print(f"[Init] arm mode: {selected.controller_mode}")

    arm = RebotArm()
    controller = RebotArmEndPose(arm, arm_control_mode=selected.controller_mode)
    d = GraspDriver(arm, controller, gripper_config=robot_cfg.get("gripper"),
                    repo_root=robot_cfg.get("repo_root"),
                    gripper_wrap_fix=False)  # calibration tool: raw encoder frame on purpose
    d.start()
    pos, _, torq = d.get_gripper_state()
    target = pos
    open_blocked = False
    print(f"[Init] arm holding. gripper pos={pos:+.3f} rad  torq={torq:+.2f}")
    print("[Jog]  +/Enter=+0.05  ++=+0.20  -=-0.05  --=-0.20")
    print("[Jog]  z=set encoder 0 HERE  w=width  q=quit")
    print(f"[Jog]  hard cap={hard_cap:.2f} rad   torque trip={TORQUE_TRIP:.2f} N·m")
    print("[Jog]  仅当两指完全闭合且编码器读数明显偏离 0.00 时再按 z 归零，"
          "勿在张开态误按 z")
    print("[Jog]  motor moves ONLY on keypress. Watch the fingers, not the screen.")
    if abs(pos) > 0.3:
        print(f"\n  ** encoder reads {pos:+.3f} rad — zero has drifted (broken-mount")
        print("     repair?). If fingers are currently CLOSED, press z now to")
        print("     re-zero, then jog '+' to find the real open stop. **")

    try:
        while True:
            k = readkey()
            if k == "q":
                break
            if k == "w":
                target = width_calibration(d, target)
                continue
            if k == "z":
                # Re-zero firmware at the current (closed-stop) position —
                # same call as RebotArm.set_zero but gripper-only. Disable →
                # mark zero → re-enable MIT, then re-read.
                try:
                    d._gripper_group.disable()
                    time.sleep(0.2)
                    d._gripper_motor.set_zero_position()
                    time.sleep(0.2)
                    # CRITICAL: zero_sta / mechanical zero live in RAM until
                    # stored — without this the frame silently reverts on the
                    # next power cycle (that is what drifted and re-broke the
                    # mounts). Robstride: save_parameters via the motor ABI.
                    try:
                        d._gripper_motor.store_parameters()
                        print("\n  parameters stored to flash (persistent across power cycles)")
                    except Exception as e:
                        print(f"\n  !! store_parameters failed: {e} — zero may not persist!")
                    d._gripper_group.mode_mit()
                    d._gripper_group.enable()
                    time.sleep(0.3)
                    d._gripper_group._request_feedback()
                    pos, _, torq = d.get_gripper_state()
                    target = pos
                    open_blocked = False
                    print(f"\n  ** ZERO SET — encoder now {pos:+.3f} rad. "
                          "Jog '+' until the open stop; that pos is your limit. **")
                except Exception as e:
                    print(f"\n  set-zero failed: {e}")
                continue
            if k in ("+", "\r", "\n", "++"):
                step = STEP_BIG if k == "++" else STEP_SMALL
                new_target = target + d._open_sign * step
                if open_blocked:
                    print("\n  BLOCKED: torque trip earlier — close first (-) before retrying")
                    continue
                if d._open_sign * new_target > hard_cap:
                    print(f"\n  REFUSED: {new_target:+.3f} rad > hard cap {hard_cap:.2f}")
                    continue
                target = new_target
            elif k in ("-", "--"):
                step = STEP_BIG if k == "--" else STEP_SMALL
                target = target - d._open_sign * step
                open_blocked = False
            else:
                continue
            send(d, target)
            time.sleep(SETTLE_S)
            pos, _, torq = d.get_gripper_state()
            print(f"  target={target:+.3f}  pos={pos:+.3f}  torq={torq:+.2f}  err={target - pos:+.3f}")
            if abs(torq) > TORQUE_TRIP and d._open_sign * (target - pos) > 0.02:
                open_blocked = True
                print("  ** TORQUE TRIP — this is the end-stop region. "
                      "Record pos as your measured boundary; '-' to back off. **")
    finally:
        print(f"\n[Exit] hold pos={target:+.3f} then release robot")
        try:
            send(d, target)
            time.sleep(0.3)
        except Exception:
            pass
        try:
            controller.end()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
