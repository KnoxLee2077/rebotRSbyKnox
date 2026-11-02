# Gripper-only probe: step down to find closed, step up to find full-open.
# Stops instantly if position stops following the command (mechanical limit).
# Usage: python3 scripts/rs_gripper_probe.py --allow-motion
import math
import sys
import time

sys.path.insert(0, str(__file__).rsplit("/", 1)[0])
import rs_bringup as R

KP, KD = 8.0, 0.05   # gentler than the lift value while probing into a hard stop
STEP_DEG = 10.0
UP_LIMIT_DEG = 400.0
DOWN_LIMIT_DEG = 150.0
MIN_ADVANCE_DEG = 4.0   # less than this per step = stall at a stop


def _move(motor, frm, to_rad):
    span = to_rad - frm
    n = max(1, int(abs(math.degrees(span)) / 0.5))
    for i in range(1, n + 1):
        motor.send_mit(frm + span * i / n, 0.0, KP, KD, 0.0)
        time.sleep(0.05)


def _walk(motor, direction, limit_deg, label):
    pos = motor.get_state_snapshot().state.pos
    while 0 < direction * (limit_deg - math.degrees(pos)):
        nxt = math.radians(math.degrees(pos) + direction * STEP_DEG)
        _move(motor, pos, nxt)
        new = motor.get_state_snapshot().state.pos
        adv = abs(math.degrees(new) - math.degrees(pos))
        pos = new
        print(f"{label}: {math.degrees(pos):.1f} deg", flush=True)
        if adv < MIN_ADVANCE_DEG:
            print(f"*** stall at {math.degrees(pos):.1f} deg — mechanical {label} limit", flush=True)
            return pos
        time.sleep(0.6)
    return pos


def main():
    if "--allow-motion" not in sys.argv:
        raise SystemExit("refusing to move without --allow-motion")
    target_deg = None
    if "--deg" in sys.argv:
        target_deg = float(sys.argv[sys.argv.index("--deg") + 1])
    motor_id, model, name = R._lookup("gripper")
    controller, motor = R._open("can0", motor_id, 0xFD, model)
    try:
        motor.enable()
        time.sleep(0.3)
        pos = motor.get_state_snapshot().state.pos
        print(f"start = {math.degrees(pos):.1f} deg")
        if target_deg is not None:
            _move(motor, pos, math.radians(target_deg))
            pos = motor.get_state_snapshot().state.pos
            print(f"after {target_deg:.0f} target: pos = {math.degrees(pos):.1f} deg")
        else:
            closed = _walk(motor, -1, DOWN_LIMIT_DEG, "down")
            opened = _walk(motor, +1, UP_LIMIT_DEG, "up")
            print(f"DONE closed~{math.degrees(closed):.1f}  open~{math.degrees(opened):.1f}")
    finally:
        try:
            motor.disable()
        except Exception:
            pass
        R._close(controller, motor)


if __name__ == "__main__":
    main()
