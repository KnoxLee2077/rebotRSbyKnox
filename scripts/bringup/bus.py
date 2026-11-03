"""bus — CAN bus helpers: lookup, open/close, read, shutdown, stdin lines.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

from __future__ import annotations

import math
import select
import signal
import sys
import time

from . import api

__all__ = (
    "_lookup",
    "_open",
    "_close",
    "read_joints",
    "_open_many",
    "_shutdown_many",
    "_enter_pressed",
    "_read_arm_positions",
    "_open_arm",
    "_close_many",
    "_stdin_line",
    "_read_raw_positions",
    "_install_interrupt",
    "_sequence",
    "_lift_check_feedback",
)


def _lookup(name: str) -> tuple[int, str, str]:
    for joint in api.G["JOINTS"]:
        if name == joint[2] or name == str(joint[0]):
            return joint
    known = ", ".join(joint[2] for joint in api.G["JOINTS"])
    raise SystemExit(f"unknown joint {name!r}; choose one of: {known}")


def _open(channel: str, motor_id: int, feedback_id: int, model: str):
    from motorbridge import Controller

    controller = Controller(channel)
    try:
        motor = controller.add_robstride_motor(motor_id, feedback_id, model)
    except Exception:
        controller.close()
        raise
    return controller, motor


def _close(controller, motor) -> None:
    try:
        if motor is not None:
            motor.close()
    finally:
        try:
            controller.close_bus()
        except Exception as exc:
            print(f"[warn] close_bus: {exc}", flush=True)
        controller.close()


def read_joints(channel: str, feedback_id: int, timeout_ms: int) -> int:
    ok = 0
    for motor_id, model, name in api.G["JOINTS"]:
        controller, motor = api.G["_open"](channel, motor_id, feedback_id, model)
        try:
            values = []
            for param_id, label in api.G["READ_F32"]:
                try:
                    value = motor.robstride_get_param_f32_host_id(
                        param_id, feedback_id, timeout_ms
                    )
                except Exception as exc:
                    api.G["raise_if_bus_down"](exc)
                    values.append(f"{label}=ERR({exc})")
                else:
                    values.append(f"{label}={value:.5g}")
            try:
                damper = motor.robstride_get_param_u8(api.G["DAMPER_PARAM"], timeout_ms)
                values.append(f"damper={damper}")
            except Exception as exc:
                api.G["raise_if_bus_down"](exc)
                values.append(f"damper=ERR({exc})")
            try:
                fault, warning = motor.robstride_get_fault_report()
                values.append(f"fault=0x{fault:X} warning=0x{warning:X}")
            except Exception as exc:
                api.G["raise_if_bus_down"](exc)
                values.append(f"fault=ERR({exc})")
        finally:
            api.G["_close"](controller, motor)
        answered = any("=ERR(" not in item for item in values)
        mark = "ok" if answered else "miss"
        if answered:
            ok += 1
        print(f"[{mark}] {name} id={motor_id} model={model} " + " ".join(values), flush=True)
    print(f"read done: {ok}/{len(api.G["JOINTS"])}", flush=True)
    return ok


def _open_many(channel: str, feedback_id: int, joints: list[tuple[int, str, str]]):
    api.G["_refuse_unverified_motion"]("multi-joint controller")
    from motorbridge import Controller

    controller = Controller(channel)
    opened = []
    try:
        for motor_id, model, name in joints:
            opened.append((name, controller.add_robstride_motor(motor_id, feedback_id, model)))
    except Exception:
        for _, motor in opened:
            try:
                motor.close()
            except Exception:
                pass
        controller.close()
        raise
    return controller, opened


def _shutdown_many(controller, motors, tag: str = "pose") -> None:
    print(f"[{tag}] support the arm; disabling", flush=True)
    for name, motor in motors:
        try:
            motor.disable()
            print(f"[{tag}] {name} disabled", flush=True)
        except Exception as exc:
            print(f"[warn] disable {name}: {exc}", flush=True)
    for _, motor in motors:
        try:
            motor.close()
        except Exception as exc:
            print(f"[warn] motor close: {exc}", flush=True)
    try:
        controller.close_bus()
    except Exception as exc:
        print(f"[warn] close_bus: {exc}", flush=True)
    controller.close()


def _enter_pressed() -> bool:
    if sys.platform == "win32":
        import msvcrt

        if not msvcrt.kbhit():
            return False
        while msvcrt.kbhit():
            msvcrt.getwch()
        return True
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return False
    sys.stdin.readline()
    return True


def _read_arm_positions(motors, feedback_id: int, timeout_ms: int) -> dict[str, float]:
    start = {}
    for name, motor in motors:
        try:
            start[name] = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
        except Exception as exc:
            api.G["raise_if_bus_down"](exc)
            raise
        lo, hi = api.G["JOINT_LIMITS"][name]
        # Feedback only needs to look plausible — a joint resting a degree or
        # two past a soft limit is normal; a wildly wrong read is not.
        if not lo - 0.5 <= start[name] <= hi + 0.5:
            raise SystemExit(f"{name} feedback {start[name]:+.3f} rad is outside the joint limit")
    return start


def _open_arm(channel: str, feedback_id: int, joints: list[tuple[int, str, str]]):
    from motorbridge import Controller

    controller = Controller(channel)
    opened = []
    try:
        for motor_id, model, name in joints:
            opened.append((name, controller.add_robstride_motor(motor_id, feedback_id, model)))
    except Exception:
        for _, motor in opened:
            try:
                motor.close()
            except Exception:
                pass
        controller.close()
        raise
    return controller, opened


def _close_many(controller, motors) -> None:
    for _, motor in motors:
        try:
            motor.close()
        except Exception as exc:
            print(f"[warn] motor close: {exc}", flush=True)
    try:
        controller.close_bus()
    except Exception as exc:
        print(f"[warn] close_bus: {exc}", flush=True)
    controller.close()


def _stdin_line() -> str | None:
    if not sys.stdin.isatty():
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return None
    return sys.stdin.readline()


def _read_raw_positions(motors, feedback_id: int, timeout_ms: int) -> list[float]:
    """Read 0x7019 without the URDF limits; this arm's zero points are not calibrated."""
    out = []
    for name, motor in motors:
        for _attempt in range(3):
            try:
                value = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
                break
            except Exception as exc:
                api.G["raise_if_bus_down"](exc)
                last_exc = exc
        else:
            raise SystemExit(
                f"{name} did not answer the position read 3 times in a row ({last_exc}); "
                "check the CAN wiring and USB2CAN adapter before moving"
            )
        if not math.isfinite(value) or abs(value) > api.G["_POSITION_LIMIT_RAD"]:
            raise SystemExit(f"{name} reads {value} rad, which is not a usable angle; not moving")
        out.append(float(value))
    return out


def _install_interrupt() -> tuple[dict, object]:
    interrupted = {"flag": False}

    def _interrupt(_signum, _frame) -> None:
        interrupted["flag"] = True

    return interrupted, signal.signal(signal.SIGINT, _interrupt)


def _sequence(motor) -> int:
    snap = motor.get_state_snapshot()
    return -1 if snap is None else snap.feedback_sequence


def _lift_check_feedback(motors, gains, rest, tag: str = "lift") -> list[float]:
    """Before any stiffness, fresh MIT status frames must agree with the parameter read."""
    start = [api.G["_sequence"](motor) for _name, motor in motors]
    fresh = [None] * len(motors)
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline and any(state is None for state in fresh):
        for index, ((_name, motor), target, (_kp, kd)) in enumerate(zip(motors, rest, gains)):
            motor.send_mit(target, 0.0, 0.0, kd, 0.0)
            snap = motor.get_state_snapshot()
            if snap is not None and snap.feedback_sequence > start[index]:
                fresh[index] = snap.state
        time.sleep(0.01)
    problems = []
    for (name, _motor), target, state in zip(motors, rest, fresh):
        if state is None:
            problems.append(f"{name} sent no feedback")
        elif state.status_code != 0:
            problems.append(f"{name} reports status 0x{state.status_code:X}")
        elif abs(state.pos - target) > api.G["LIFT_FEEDBACK_TOL_RAD"]:
            problems.append(
                f"{name} MIT feedback {math.degrees(state.pos):+.1f} deg but read "
                f"{math.degrees(target):+.1f} deg"
            )
    if problems:
        raise SystemExit(f"[{tag}] " + "; ".join(problems) + ". The arm is still at rest; switching off.")
    return [state.pos for state in fresh]
