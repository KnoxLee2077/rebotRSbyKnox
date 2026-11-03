"""motion_latch — Latch-type motion entries: damp/pose/ready (locked), creep, sweep,
stand-at-home, hold, and the zero write.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

from __future__ import annotations

import math
import signal
import sys
import time
from pathlib import Path

from . import api

__all__ = (
    "damp_joint",
    "pose_and_hold",
    "_run_phase",
    "ready_and_hold",
    "creep_and_hold",
    "sweep_and_hold",
    "sweep_at_home",
    "hold_pose",
    "zero_joints",
)


def damp_joint(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    joint_name: str,
    kd: float,
    seconds: float,
) -> int:
    api.G["_refuse_unverified_motion"]("damp")
    if kd <= 0.0:
        raise SystemExit("damping kd must be greater than 0")
    if seconds <= 0.0 or seconds > 20.0:
        raise SystemExit("damping duration must be within 0-20 seconds")
    motor_id, model, name = api.G["_lookup"](joint_name)
    controller, motor = api.G["_open"](channel, motor_id, feedback_id, model)
    try:
        try:
            position = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
        except Exception as exc:
            api.G["raise_if_bus_down"](exc)
            raise
        print(
            f"[damp] {name} hold position={position:.5f} rad kp=0 kd={kd} tau=0 "
            f"for {seconds:.1f}s",
            flush=True,
        )
        print("[damp] enabling this joint only; move it slowly by hand, then it will disable", flush=True)
        motor.enable()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            motor.send_mit(position, 0.0, 0.0, kd, 0.0)
            state = motor.get_state()
            if state is None:
                print(f"[damp] {name} no feedback yet", flush=True)
            else:
                print(
                    f"[damp] {name} pos={state.pos:.5f} vel={state.vel:.5f} "
                    f"torq={state.torq:.5f} t_mos={state.t_mos:.1f}",
                    flush=True,
                )
            time.sleep(0.02)
    finally:
        try:
            motor.disable()
            print(f"[damp] {name} disabled", flush=True)
        except Exception as exc:
            print(f"[warn] disable failed: {exc}", flush=True)
        api.G["_close"](controller, motor)
    return 0


def pose_and_hold(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    joints: list[tuple[int, str, str]],
    comply_seconds: float | None,
    hold_seconds: float | None,
) -> int:
    api.G["_refuse_unverified_motion"]("pose")
    if (comply_seconds is None) != (hold_seconds is None):
        raise SystemExit("set both --comply-seconds and --hold-seconds, or neither")
    timed = comply_seconds is not None and hold_seconds is not None
    if timed and (comply_seconds <= 0.0 or comply_seconds > 60.0 or hold_seconds <= 0.0 or hold_seconds > 120.0):
        raise SystemExit("comply time must be within 0-60s and hold time within 0-120s")
    if not timed and not sys.stdin.isatty():
        raise SystemExit("stdin is not a terminal; pass --comply-seconds and --hold-seconds")

    controller, motors = api.G["_open_many"](channel, feedback_id, joints)
    names = ", ".join(name for name, _motor in motors)
    print(
        f"[pose] enabling {names}. Phase 1 has kp=0: support the arm and pose it. "
        "Phase 2 locks that pose. Ctrl+C disables every selected joint.",
        flush=True,
    )
    try:
        seeded: dict[str, tuple[float, float]] = {}
        for name, motor in motors:
            try:
                position = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
            except Exception as exc:
                api.G["raise_if_bus_down"](exc)
                raise
            motor.enable()
            comply_kd = api.G["POSE_GAINS"][name][0]
            motor.send_mit(position, 0.0, 0.0, comply_kd, 0.0)
            seeded[name] = (position, time.monotonic())
            print(f"[pose] {name} compliant at {position:+.4f} rad", flush=True)

        if timed:
            print(f"[pose] compliant for {comply_seconds:.1f}s; keep supporting the arm", flush=True)
        else:
            print("[pose] pose the arm, then press Enter to lock it", flush=True)
        targets = api.G["_run_phase"](
            motors,
            comply=True,
            targets=None,
            seconds=comply_seconds,
            wait_for_enter=not timed,
            seen=seeded,
        )
        print("[pose] locked targets: " + api.G["_format_positions"](targets), flush=True)
        if timed:
            print(f"[pose] holding for {hold_seconds:.1f}s", flush=True)
        else:
            print("[pose] holding. Press Enter to disable", flush=True)
        api.G["_run_phase"](
            motors,
            comply=False,
            targets=targets,
            seconds=hold_seconds,
            wait_for_enter=not timed,
        )
    finally:
        api.G["_shutdown_many"](controller, motors)
    return 0


def _run_phase(
    motors,
    comply: bool,
    targets: dict[str, float] | None,
    seconds: float | None,
    wait_for_enter: bool,
    seen: dict[str, tuple[float, float]] | None = None,
):
    api.G["_refuse_unverified_motion"]("pose phase")
    started = time.monotonic()
    next_log = started
    positions = {} if seen is None else dict(seen)
    ignore_enter_until = started + 0.3
    while True:
        now = time.monotonic()
        if seconds is not None and now - started >= seconds:
            break
        if wait_for_enter and now >= ignore_enter_until and api.G["_enter_pressed"]():
            break
        line = []
        for name, motor in motors:
            comply_kd, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
            if comply:
                position = positions[name][0]
                motor.send_mit(position, 0.0, 0.0, comply_kd, 0.0)
            else:
                if targets is None:
                    raise SystemExit("internal error: hold phase has no targets")
                position = targets[name]
                motor.send_mit(position, 0.0, hold_kp, hold_kd, 0.0)
            state = motor.get_state()
            if state is not None:
                positions[name] = (state.pos, now)
                line.append(f"{name}={state.pos:+.3f}/{state.vel:+.3f}")
                if state.t_mos > 75.0:
                    raise SystemExit(f"{name} MOS temperature {state.t_mos:.1f}C; stopping")
        if now >= next_log and line:
            label = "comply" if comply else "hold"
            print(f"[pose] {label} " + " ".join(line), flush=True)
            next_log = now + 0.5
        time.sleep(0.01)
    if not comply:
        return targets
    fresh_after = time.monotonic() - 0.25
    stale = []
    for name, _motor in motors:
        sample = positions.get(name)
        if sample is None or sample[1] < fresh_after:
            stale.append(name)
    if stale:
        raise SystemExit("no fresh feedback for " + ", ".join(stale) + "; not locking")
    return {name: positions[name][0] for name, _motor in motors}


def ready_and_hold(channel: str, feedback_id: int, timeout_ms: int) -> int:
    api.G["_refuse_unverified_motion"]("ready")
    joints = [api.G["_lookup"](name) for name in api.G["ARM_JOINTS"]]
    controller, motors = api.G["_open_many"](channel, feedback_id, joints)
    try:
        start = {}
        for name, motor in motors:
            try:
                start[name] = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
            except Exception as exc:
                api.G["raise_if_bus_down"](exc)
                raise
            if not api.G["_inside_limits"](name, start[name]):
                raise SystemExit(f"{name} feedback {start[name]:+.3f} rad is outside the joint limit")
        stages = api.G["_ready_stages"](start)
        poses = [start] + [pose for _label, pose in stages]
        for before, after in zip(poses, poses[1:]):
            if api.G["_segment_drops_wrist"](before, after):
                raise SystemExit("the path would drop the wrist; not moving")
        durations = []
        for index, ((_label, _pose), before, after) in enumerate(zip(stages, poses, poses[1:])):
            largest = max(abs(after[name] - before[name]) for name in api.G["ARM_JOINTS"])
            rate = 0.16 if index == 0 else 0.12
            durations.append(max(4.0 if index == 0 else 3.0, largest / rate))
        wrist_now = api.G["_points"](api.G["_q_of"](start))["joint6"][2]
        print(
            f"[ready] wrist is {wrist_now:.3f} m up. Joint 3 lifts first; joints 1, 4, 5, 6 stay put.",
            flush=True,
        )
        for index, (label, pose) in enumerate(stages, start=1):
            print(
                f"[ready] stage {index}/{len(stages)} {label} "
                f"{math.degrees(start[label] if index == 1 else poses[index - 1][label]):+.1f} deg -> "
                f"{math.degrees(pose[label]):+.1f} deg",
                flush=True,
            )
        print("[ready] motion starts in 3 seconds; Ctrl+C cancels. Support the arm before Enter.", flush=True)
        time.sleep(3.0)
        for name, motor in motors:
            motor.enable()
            _kp, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
            motor.send_mit(start[name], 0.0, hold_kp, hold_kd, 0.0)
        begun = time.monotonic()
        seg = 0
        seg_t0 = begun
        announced = False
        while True:
            now = time.monotonic()
            elapsed = now - begun
            seg_elapsed = now - seg_t0
            duration = durations[seg]
            fraction = min(1.0, seg_elapsed / duration)
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            before, after = poses[seg], poses[seg + 1]
            commanded = {
                name: before[name] + (after[name] - before[name]) * smooth for name in api.G["ARM_JOINTS"]
            }
            line = []
            for name, motor in motors:
                _kp, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
                motor.send_mit(commanded[name], 0.0, hold_kp, hold_kd, 0.0)
                state = motor.get_state()
                if state is not None:
                    if abs(state.pos - commanded[name]) > 0.55 and elapsed > 0.5:
                        raise SystemExit(f"{name} lagged the command by more than 0.55 rad; stopping")
                    if state.t_mos > 75.0:
                        raise SystemExit(f"{name} MOS temperature {state.t_mos:.1f}C; stopping")
                    line.append(f"{name}={math.degrees(state.pos):+.1f}")
            if fraction >= 1.0 and seg < len(durations) - 1:
                seg += 1
                seg_t0 = time.monotonic()
                print(f"[ready] stage {seg + 1}/{len(stages)}", flush=True)
                continue
            if line and int(elapsed * 2) != int((elapsed - 0.01) * 2):
                label = "moving" if not announced else "holding"
                print(f"[ready] {label} " + " ".join(line), flush=True)
            if fraction >= 1.0 and seg == len(durations) - 1 and not announced:
                print("[ready] holding this pose. Press Enter to disable; support the arm first.", flush=True)
                announced = True
            if announced and seg_elapsed > duration + 0.6:
                if sys.stdin.isatty() and api.G["_enter_pressed"]():
                    break
                if not sys.stdin.isatty() and seg_elapsed > duration + 20.0:
                    break
            time.sleep(0.01)
    finally:
        api.G["_shutdown_many"](controller, motors)
    return 0


def creep_and_hold(channel: str, feedback_id: int, timeout_ms: int, joint: str) -> int:
    if joint not in api.G["CREEP_DELTA_RAD"]:
        raise SystemExit("creep only moves joint2 or joint3, one at a time")
    if not sys.stdin.isatty():
        raise SystemExit("creep needs a terminal so the arm can keep holding until you type release")
    joints = [api.G["_lookup"](name) for name in api.G["ARM_JOINTS"]]
    controller, motors = api.G["_open_arm"](channel, feedback_id, joints)
    enabled = False
    release = False
    interrupted = {"flag": False}

    def _interrupt(_signum, _frame) -> None:
        interrupted["flag"] = True

    previous_handler = signal.signal(signal.SIGINT, _interrupt)
    try:
        preview = api.G["_read_arm_positions"](motors, feedback_id, timeout_ms)
        goal = api.G["_creep_goal"](preview, joint)
        delta_deg = math.degrees(goal[joint] - preview[joint])
        print(
            f"[creep] {joint} {'up, ' if joint == 'joint3' else ''}{delta_deg:+.1f} deg over {api.G["CREEP_MOVE_S"]:.0f}s, then hold. "
            "Every other arm joint stays at the angle read just before enable. Gripper stays off.",
            flush=True,
        )
        for name in api.G["ARM_JOINTS"]:
            mark = "move" if name == joint else "hold"
            print(f"[creep] {mark} {name} {math.degrees(preview[name]):+.1f} deg", flush=True)
        print("[creep] enable in 2 seconds. Ctrl+C now cancels before enable.", flush=True)
        preview_deadline = time.monotonic() + api.G["CREEP_PREVIEW_S"]
        while time.monotonic() < preview_deadline:
            if interrupted["flag"]:
                print("[creep] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            api.G["_stdin_line"]()
            time.sleep(0.05)
        start = api.G["_read_arm_positions"](motors, feedback_id, timeout_ms)
        goal = api.G["_creep_goal"](start, joint)
        for name, motor in motors:
            _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
            motor.enable()
            motor.send_mit(start[name], 0.0, hold_kp, hold_kd, 0.0)
        enabled = True
        print(
            f"[creep] holding the initial position for {api.G["CREEP_SETTLE_S"]:.0f}s. "
            "Ctrl+C returns to this pose and then disables. Enter only freezes.",
            flush=True,
        )
        begun = time.monotonic()
        last_tick = begun
        frozen: dict[str, float] | None = None
        announced = False
        warned = False
        returning = False
        pose = dict(start)
        measured = dict(start)
        progress_mark = start[joint]
        progress_t = begun
        while not release:
            now = time.monotonic()
            dt = min(0.05, max(0.0, now - last_tick))
            last_tick = now
            elapsed = now - begun
            if interrupted["flag"]:
                interrupted["flag"] = False
                if not returning:
                    returning = True
                    frozen = None
                    announced = False
                    progress_mark = measured[joint]
                    progress_t = now
                    print("[creep] Ctrl+C: returning to the start pose, then disabling.", flush=True)
                else:
                    print("[creep] still returning to the start pose.", flush=True)
            typed = api.G["_stdin_line"]()
            if typed is not None:
                word = typed.strip().lower()
                if word == "release":
                    release = True
                    break
                if not returning and frozen is None:
                    frozen = dict(pose)
                    print("[creep] target frozen. Motors stay enabled.", flush=True)
            target = start if returning else goal
            if frozen is not None:
                pose = dict(frozen)
            elif elapsed <= api.G["CREEP_SETTLE_S"] and not returning:
                pose = dict(start)
            else:
                pose[joint] = api.G["_limited_step"](pose[joint], measured[joint], target[joint], dt)
                for name in api.G["ARM_JOINTS"]:
                    if name != joint:
                        pose[name] = start[name]
                moved = abs(measured[joint] - progress_mark)
                if moved >= math.radians(0.3):
                    progress_mark = measured[joint]
                    progress_t = now
                stalled = now - progress_t > api.G["CREEP_STALL_S"] and abs(target[joint] - measured[joint]) > api.G["CREEP_LEAD_RAD"]
                if stalled:
                    frozen = dict(pose)
                    print(
                        f"[creep] {joint} did not follow for {api.G["CREEP_STALL_S"]:.0f}s. Target frozen; still holding.",
                        flush=True,
                    )
            if returning and abs(measured[joint] - start[joint]) <= api.G["CREEP_LEAD_RAD"] and elapsed > 0.5:
                print("[creep] back at the start pose. Disabling.", flush=True)
                release = True
                break
            line = []
            for name, motor in motors:
                _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
                kp = api.G["CREEP_MOVE_KP"] if name == joint else hold_kp
                try:
                    motor.send_mit(pose[name], 0.0, kp, hold_kd, 0.0)
                    state = motor.get_state()
                except Exception as exc:
                    if frozen is None:
                        frozen = dict(pose)
                    if not warned:
                        warned = True
                        print(f"[creep] {name} command failed ({exc}). Target frozen; still holding.", flush=True)
                    continue
                if state is None:
                    if not warned and elapsed > 0.5:
                        frozen = dict(pose)
                        warned = True
                        print(f"[creep] {name} has no feedback. Target frozen; still holding.", flush=True)
                    continue
                measured[name] = state.pos
                if state.t_mos > 75.0 or state.status_code != 0 or abs(state.vel) > 0.4:
                    if frozen is None:
                        frozen = dict(pose)
                        print(
                            f"[creep] {name} fault, speed, or temperature. Target frozen; still holding.",
                            flush=True,
                        )
                elif name != joint and abs(state.pos - pose[name]) > api.G["CREEP_ERROR_RAD"]:
                    if frozen is None:
                        frozen = dict(pose)
                        print(
                            f"[creep] {name} left the command by more than "
                            f"{math.degrees(api.G["CREEP_ERROR_RAD"]):.1f} deg. Target frozen; still holding.",
                            flush=True,
                        )
                text = f"{name}={math.degrees(state.pos):+.1f}"
                if name == joint:
                    text += f" cmd={math.degrees(pose[name]):+.1f}"
                line.append(text)
            arrived = abs(pose[joint] - goal[joint]) <= 1e-4 and abs(measured[joint] - goal[joint]) <= api.G["CREEP_LEAD_RAD"]
            if returning:
                label = "returning"
            elif frozen is not None or (elapsed > api.G["CREEP_SETTLE_S"] and arrived):
                label = "holding"
            elif elapsed <= api.G["CREEP_SETTLE_S"]:
                label = "settling"
            else:
                label = "moving"
            if line and int(elapsed * 2) != int((elapsed - 0.01) * 2):
                print(f"[creep] {label} " + " ".join(line), flush=True)
            if label == "holding" and not announced and not returning:
                print(
                    "[creep] holding. Ctrl+C returns to the start pose and then disables.",
                    flush=True,
                )
                announced = True
            time.sleep(0.01)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if release and enabled:
            print("[creep] release accepted. Support the arm; disabling.", flush=True)
            api.G["_shutdown_many"](controller, motors)
        else:
            api.G["_close_many"](controller, motors)
            if enabled:
                print(
                    "[creep] exited while motors were still enabled. Support the arm now.",
                    flush=True,
                )
    return 0


def sweep_and_hold(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    joint: str,
    degrees: float,
) -> int:
    """Swing one wrist joint ±degrees around its start pose, then disable.

    Every other joint holds the pose read just before enable; the gripper
    stays off. The cycle is +deg, dwell, -deg, dwell, back to start —
    Ctrl+C at any point returns to the start pose and disables.
    """
    if joint not in api.G["SWEEP_JOINTS"]:
        raise SystemExit("sweep only moves joint4, joint5, or joint6 — the wrist axes")
    if not sys.stdin.isatty():
        raise SystemExit("sweep needs a terminal so Ctrl+C can return the joint before disabling")
    joints = [api.G["_lookup"](name) for name in api.G["ARM_JOINTS"]]
    controller, motors = api.G["_open_arm"](channel, feedback_id, joints)
    enabled = False
    release = False
    interrupted = {"flag": False}

    def _interrupt(_signum, _frame) -> None:
        interrupted["flag"] = True

    previous_handler = signal.signal(signal.SIGINT, _interrupt)
    try:
        preview = api.G["_read_arm_positions"](motors, feedback_id, timeout_ms)
        lo, hi = api.G["JOINT_LIMITS"][joint]
        lo_t = max(preview[joint] - math.radians(degrees), lo + api.G["SWEEP_LIMIT_MARGIN_RAD"])
        hi_t = min(preview[joint] + math.radians(degrees), hi - api.G["SWEEP_LIMIT_MARGIN_RAD"])
        if (
            hi_t - preview[joint] < api.G["SWEEP_MIN_SPAN_RAD"]
            and preview[joint] - lo_t < api.G["SWEEP_MIN_SPAN_RAD"]
        ):
            raise SystemExit(
                f"{joint} is at {math.degrees(preview[joint]):+.1f} deg, too near its limits to sweep; "
                "rotate it toward mid-range first"
            )
        print(
            f"[sweep] {joint} swings to {math.degrees(hi_t):+.0f} then {math.degrees(lo_t):+.0f} deg at "
            f"{math.degrees(api.G["SWEEP_RATE_RAD_S"]):.0f} deg/s, dwelling {api.G["SWEEP_DWELL_S"]:.1f}s at each end. "
            "Every other arm joint holds the pose read just before enable. Gripper stays off.",
            flush=True,
        )
        for name in api.G["ARM_JOINTS"]:
            mark = "sweep" if name == joint else "hold "
            print(f"[sweep] {mark} {name} {math.degrees(preview[name]):+.1f} deg", flush=True)
        print("[sweep] enable in 2 seconds. Ctrl+C now cancels before enable.", flush=True)
        preview_deadline = time.monotonic() + api.G["SWEEP_PREVIEW_S"]
        while time.monotonic() < preview_deadline:
            if interrupted["flag"]:
                print("[sweep] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            api.G["_stdin_line"]()
            time.sleep(0.05)
        start = api.G["_read_arm_positions"](motors, feedback_id, timeout_ms)
        lo_t = max(start[joint] - math.radians(degrees), lo + api.G["SWEEP_LIMIT_MARGIN_RAD"])
        hi_t = min(start[joint] + math.radians(degrees), hi - api.G["SWEEP_LIMIT_MARGIN_RAD"])
        legs = [hi_t, lo_t, start[joint]]
        leg_names = ["reaching +", "reaching -", "back to "]
        from motorbridge import Mode
        for name, motor in motors:
            motor.ensure_mode(Mode.MIT, 1000)
        for name, motor in motors:
            # Overwrite any setpoint a previous program left in the drive.
            motor.send_mit(start[name], 0.0, 0.0, 0.0, 0.0)
        for name, motor in motors:
            _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
            motor.enable()
            motor.send_mit(start[name], 0.0, hold_kp, hold_kd, 0.0)
        enabled = True
        print(
            f"[sweep] holding the start pose for {api.G["SWEEP_SETTLE_S"]:.0f}s, then sweeping. "
            "Ctrl+C returns to the start pose and disables.",
            flush=True,
        )
        begun = time.monotonic()
        last_tick = begun
        frozen: dict[str, float] | None = None
        warned = False
        returning = False
        return_t = 0.0
        leg_i = -1
        dwell_until = 0.0
        pose = dict(start)
        measured = dict(start)
        progress_mark = start[joint]
        progress_t = begun
        while not release:
            now = time.monotonic()
            dt = min(0.05, max(0.0, now - last_tick))
            last_tick = now
            elapsed = now - begun
            if interrupted["flag"]:
                interrupted["flag"] = False
                if not returning:
                    # The wrist axes carry no gravity load — freezing mid-swing
                    # is safe and immediate; no need to travel back first.
                    returning = True
                    return_t = now
                    frozen = dict(measured)
                    print(
                        "[sweep] Ctrl+C: freezing the wrist where it is; disabling in a moment. "
                        "Ctrl+C again forces an immediate stop.",
                        flush=True,
                    )
                else:
                    release = True
                    break
            typed = api.G["_stdin_line"]()
            if typed is not None:
                if typed.strip().lower() == "release":
                    release = True
                    break
                if not returning and frozen is None:
                    frozen = dict(pose)
                    print("[sweep] target frozen. Motors stay enabled. Ctrl+C returns.", flush=True)
            if frozen is not None:
                pose = dict(frozen)
            elif leg_i == 2:
                pose[joint] = api.G["_limited_step"](
                    pose[joint], measured[joint], start[joint], dt, api.G["SWEEP_RATE_RAD_S"],
                    api.G["SWEEP_MOVE_LEAD_RAD"],
                )
                for name in api.G["ARM_JOINTS"]:
                    if name != joint:
                        pose[name] = start[name]
            elif elapsed <= api.G["SWEEP_SETTLE_S"]:
                pose = dict(start)
            else:
                if leg_i < 0:
                    leg_i = 0
                    print(f"[sweep] >>> {leg_names[leg_i]}{math.degrees(legs[leg_i]):+.0f} deg", flush=True)
                pose[joint] = api.G["_limited_step"](
                    pose[joint], measured[joint], legs[leg_i], dt, api.G["SWEEP_RATE_RAD_S"],
                    api.G["SWEEP_MOVE_LEAD_RAD"],
                )
                for name in api.G["ARM_JOINTS"]:
                    if name != joint:
                        pose[name] = start[name]
                arrived = (
                    abs(measured[joint] - legs[leg_i]) <= api.G["CREEP_LEAD_RAD"]
                    and abs(pose[joint] - legs[leg_i]) <= 1e-4
                )
                if arrived:
                    if dwell_until <= 0.0:
                        dwell_until = now + api.G["SWEEP_DWELL_S"]
                    elif now >= dwell_until:
                        dwell_until = 0.0
                        leg_i += 1
                        if leg_i < 3:
                            print(
                                f"[sweep] >>> {leg_names[leg_i]}{math.degrees(legs[leg_i]):+.0f} deg",
                                flush=True,
                            )
            target_j = start[joint] if (returning or leg_i == 2) else legs[max(leg_i, 0)]
            moved = abs(measured[joint] - progress_mark)
            if moved >= math.radians(0.3):
                progress_mark = measured[joint]
                progress_t = now
            if (
                frozen is None
                and elapsed > api.G["SWEEP_SETTLE_S"]
                and now - progress_t > api.G["CREEP_STALL_S"]
                and abs(target_j - measured[joint]) > api.G["CREEP_LEAD_RAD"]
            ):
                frozen = dict(pose)
                print(
                    f"[sweep] {joint} did not follow for {api.G["CREEP_STALL_S"]:.0f}s. Target frozen; still holding.",
                    flush=True,
                )
            if returning and now - return_t >= 0.5:
                print("[sweep] frozen in place. Disabling.", flush=True)
                release = True
                break
            if leg_i == 2 and not returning:
                if (
                    abs(measured[joint] - start[joint]) <= api.G["CREEP_LEAD_RAD"]
                    and abs(pose[joint] - start[joint]) <= 1e-4
                ):
                    print("[sweep] back at the start pose. Disabling.", flush=True)
                    release = True
                    break
            line = []
            for name, motor in motors:
                _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
                if name == joint and leg_i >= 0 and frozen is None and not returning:
                    hold_kd = api.G["SWEEP_MOVE_KD"]
                try:
                    motor.send_mit(pose[name], 0.0, hold_kp, hold_kd, 0.0)
                    state = motor.get_state()
                except Exception as exc:
                    if frozen is None:
                        frozen = dict(pose)
                    if not warned:
                        warned = True
                        print(f"[sweep] {name} command failed ({exc}). Target frozen; still holding.", flush=True)
                    continue
                if state is None:
                    if not warned and elapsed > 0.5:
                        frozen = dict(pose)
                        warned = True
                        print(f"[sweep] {name} has no feedback. Target frozen; still holding.", flush=True)
                    continue
                measured[name] = state.pos
                if state.t_mos > 75.0:
                    reason = f"{name} temperature {state.t_mos:.0f}C"
                elif state.status_code != 0:
                    reason = f"{name} fault 0x{state.status_code:X}"
                elif abs(state.vel) > api.G["SWEEP_FAULT_VEL_RAD_S"]:
                    reason = f"{name} speed {state.vel:+.2f} rad/s"
                else:
                    reason = None
                if reason is not None:
                    if frozen is None:
                        frozen = dict(pose)
                        print(
                            f"[sweep] {reason}. Target frozen; still holding.",
                            flush=True,
                        )
                elif name != joint and abs(state.pos - pose[name]) > api.G["CREEP_ERROR_RAD"]:
                    if frozen is None:
                        frozen = dict(pose)
                        print(
                            f"[sweep] {name} left the command by more than "
                            f"{math.degrees(api.G["CREEP_ERROR_RAD"]):.1f} deg. Target frozen; still holding.",
                            flush=True,
                        )
                text = f"{name}={math.degrees(state.pos):+.1f}"
                if name == joint:
                    text += f" cmd={math.degrees(pose[name]):+.1f}"
                line.append(text)
            if line and int(elapsed * 2) != int((elapsed - 0.01) * 2):
                label = (
                    "frozen" if frozen is not None
                    else "returning" if returning
                    else "settling" if elapsed <= api.G["SWEEP_SETTLE_S"]
                    else "dwelling" if dwell_until > 0.0
                    else "sweeping"
                )
                print(f"[sweep] {label} " + " ".join(line), flush=True)
            time.sleep(0.01)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if release and enabled:
            print("[sweep] release accepted. Support the arm; disabling.", flush=True)
            api.G["_shutdown_many"](controller, motors)
        else:
            api.G["_close_many"](controller, motors)
            if enabled:
                print(
                    "[sweep] exited while motors were still enabled. Support the arm now.",
                    flush=True,
                )
    return 0


def sweep_at_home(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    path_file: Path,
    joint: str | None = None,
    degrees: float = 0.0,
    sets: dict | None = None,
    offsets: dict | None = None,
) -> int:
    """Ride to the taught home pose (with optional per-joint overrides),
    sweep one wrist joint there, then hold until Ctrl+C lowers to rest.

    At the fold the gripper sits against joint2, so swinging a wrist axis
    there can collide. The arm rides the same wrist-tucked route lift uses;
    the return lands on the fold and relaxes before disabling — it never
    powers down mid-air. sets/offsets take degrees and only touch this run's
    target — the saved path file is not modified. With joint=None there is
    no sweep: it just stands at the (possibly overridden) home pose.
    """
    if joint is not None and joint not in api.G["SWEEP_JOINTS"]:
        raise SystemExit("sweep only moves joint4, joint5, or joint6 — the wrist axes")
    if not sys.stdin.isatty():
        raise SystemExit("sweep needs a terminal so Ctrl+C can lower the arm before disabling")
    rest_raw, points = api.G["_load_lift_path"](path_file)
    home = dict(zip(api.G["ARM_JOINTS"], points[-1]))
    rest = dict(zip(api.G["ARM_JOINTS"], rest_raw))
    overridden = set(sets or {}) | set(offsets or {})
    for name, deg in (sets or {}).items():
        home[name] = math.radians(deg)
    for name, deg in (offsets or {}).items():
        home[name] += math.radians(deg)
    for name in overridden:
        lo, hi = api.G["JOINT_LIMITS"][name]
        if not lo < home[name] < hi:
            raise SystemExit(
                f"{name} target {math.degrees(home[name]):+.1f} deg is outside its "
                f"{math.degrees(lo):.0f}..{math.degrees(hi):.0f} deg limit"
            )
    if sets or offsets:
        print("[sweep] adjusted pose " + api.G["_deg_line"](api.G["_q_of"](home)), flush=True)
    joints = [api.G["_lookup"](name) for name in api.G["ARM_JOINTS"]]
    controller, motors = api.G["_open_arm"](channel, feedback_id, joints)
    enabled = release = done = False
    interrupted, previous_handler = api.G["_install_interrupt"]()
    try:
        preview = api.G["_read_arm_positions"](motors, feedback_id, timeout_ms)
        legs: list[float] = []
        if joint is not None:
            lo, hi = api.G["JOINT_LIMITS"][joint]
            lo_t = max(home[joint] - math.radians(degrees), lo + api.G["SWEEP_LIMIT_MARGIN_RAD"])
            hi_t = min(home[joint] + math.radians(degrees), hi - api.G["SWEEP_LIMIT_MARGIN_RAD"])
            if (
                hi_t - home[joint] < api.G["SWEEP_MIN_SPAN_RAD"]
                and home[joint] - lo_t < api.G["SWEEP_MIN_SPAN_RAD"]
            ):
                raise SystemExit(
                    f"{joint} sits at {math.degrees(home[joint]):+.1f} deg in the taught home, "
                    "too near its limits to sweep; teach a home with it nearer mid-range"
                )
            legs = [hi_t, lo_t, home[joint]]
        outbound = api.G["_travel_route"](list(api.G["_q_of"](preview)), list(api.G["_q_of"](home)))
        out_s = api.G["_path_duration"](
            api.G["_path_lengths"](outbound)[-1], api.G["LIFT_TRAVEL_SPEED_RAD_S"], api.G["LIFT_TRAVEL_MIN_PATH_S"]
        )
        if joint is not None:
            print(
                f"[sweep] rides to the pose first (~{out_s:.0f}s), then {joint} "
                f"swings to {math.degrees(legs[0]):+.0f} then {math.degrees(legs[1]):+.0f} deg at "
                f"{math.degrees(api.G["SWEEP_RATE_RAD_S"]):.0f} deg/s, dwelling {api.G["SWEEP_DWELL_S"]:.1f}s each end. "
                "It keeps holding until Ctrl+C, which rides back to rest and disables. "
                "Gripper stays off.",
                flush=True,
            )
        else:
            print(
                f"[sweep] rides to the pose (~{out_s:.0f}s) and holds it. "
                "Ctrl+C rides back to rest and disables. Gripper stays off.",
                flush=True,
            )
        print("[sweep] home " + api.G["_deg_line"](api.G["_q_of"](home)), flush=True)
        print("[sweep] enable in 2 seconds. Ctrl+C now cancels before enable.", flush=True)
        preview_deadline = time.monotonic() + api.G["SWEEP_PREVIEW_S"]
        while time.monotonic() < preview_deadline:
            if interrupted["flag"]:
                print("[sweep] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            api.G["_stdin_line"]()
            time.sleep(0.05)
        start = api.G["_read_arm_positions"](motors, feedback_id, timeout_ms)
        path = api.G["_travel_route"](list(api.G["_q_of"](start)), list(api.G["_q_of"](home)))
        cum = api.G["_path_lengths"](path)
        seconds = api.G["_path_duration"](cum[-1], api.G["LIFT_TRAVEL_SPEED_RAD_S"], api.G["LIFT_TRAVEL_MIN_PATH_S"])
        leg_names = ["reaching +", "reaching -", "back to "]
        from motorbridge import Mode
        for name, motor in motors:
            motor.ensure_mode(Mode.MIT, 1000)
        for name, motor in motors:
            # Overwrite any setpoint a previous program left in the drive.
            motor.send_mit(start[name], 0.0, 0.0, 0.0, 0.0)
        for name, motor in motors:
            _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
            motor.enable()
            # kp stays 0 for the first tick; the ramp phase raises it gradually.
            motor.send_mit(start[name], 0.0, 0.0, hold_kd, 0.0)
        enabled = True
        print(
            "[sweep] riding to home. Ctrl+C at any point lowers to rest and disables; "
            "during the descent it is ignored — type release to force off.",
            flush=True,
        )
        begun = time.monotonic()
        last_tick = begun
        phase, phase_t0 = "ramp", begun
        tau = 0.0
        stall_since: float | None = None
        frozen: dict[str, float] | None = None
        depart_from: list[float] | None = None
        depart_to: list[float] | None = None
        fade_from = 1.0
        fade_target: list[float] | None = None
        kp_scale = 1.0
        warned = False
        why = ""
        leg_i = -1
        dwell_until = 0.0
        progress_mark = start[joint] if joint is not None else 0.0
        progress_t = begun
        pose = dict(start)
        measured = dict(start)
        next_log = begun
        while not release and not done:
            now = time.monotonic()
            dt = min(0.05, max(0.0, now - last_tick))
            last_tick = now
            if interrupted["flag"]:
                interrupted["flag"] = False
                if phase in ("depart", "return", "fade"):
                    print("[sweep] already lowering; wait for it.", flush=True)
                else:
                    # Ride back from the measured pose, never from a stale target.
                    path = api.G["_travel_route"](list(api.G["_q_of"](measured)), list(api.G["_q_of"](rest)))
                    cum = api.G["_path_lengths"](path)
                    seconds = api.G["_path_duration"](
                        cum[-1], api.G["LIFT_TRAVEL_SPEED_RAD_S"], api.G["LIFT_TRAVEL_MIN_PATH_S"]
                    )
                    tau, stall_since = 0.0, None
                    depart_from = list(api.G["_q_of"](pose))
                    depart_to = list(api.G["_q_of"](measured))
                    frozen = None
                    why = ""
                    if api.G["_span"](depart_from, depart_to) > math.radians(0.5):
                        phase, phase_t0 = "depart", now
                    else:
                        depart_from = depart_to = None
                        phase = "return"
                    print(
                        f"[sweep] Ctrl+C: lowering to rest over about {seconds:.0f}s, "
                        "then switching off.",
                        flush=True,
                    )
            typed = api.G["_stdin_line"]()
            if typed is not None:
                if typed.strip().lower() == "release":
                    release = True
                    break
                if frozen is None and phase not in ("depart", "return", "fade"):
                    why = "typed"
                    frozen = dict(pose)
                    print(
                        "[sweep] target frozen. Motors stay enabled. Ctrl+C lowers to rest.",
                        flush=True,
                    )
            if frozen is not None:
                pose = dict(frozen)
            elif phase == "ramp":
                # Stiffen gradually after enable so a stale setpoint cannot
                # snap the arm — same ramp lift uses.
                kp_scale = api.G["_smooth"]((now - phase_t0) / api.G["LIFT_RAMP_S"])
                pose = dict(start)
            elif phase in ("travel", "return"):
                pose = dict(zip(api.G["ARM_JOINTS"], api.G["_path_point"](path, cum, api.G["_path_progress"](tau, seconds, cum[-1]))[0]))
            elif phase == "depart" and depart_from is not None and depart_to is not None:
                blend = api.G["_smooth"]((now - phase_t0) / api.G["LIFT_DEPART_S"])
                pose = dict(
                    zip(api.G["ARM_JOINTS"], (a + (b - a) * blend for a, b in zip(depart_from, depart_to)))
                )
            elif phase == "fade" and fade_target is not None:
                kp_scale = fade_from * (1.0 - api.G["_smooth"]((now - phase_t0) / api.G["LIFT_FADE_S"]))
                pose = dict(zip(api.G["ARM_JOINTS"], fade_target))
            elif phase == "sweep":
                pose[joint] = api.G["_limited_step"](
                    pose[joint], measured[joint], legs[leg_i], dt, api.G["SWEEP_RATE_RAD_S"],
                    api.G["SWEEP_MOVE_LEAD_RAD"],
                )
                for name in api.G["ARM_JOINTS"]:
                    if name != joint:
                        pose[name] = home[name]
            else:
                pose = dict(home)
            fault = None
            line = []
            for name, motor in motors:
                _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
                if phase == "sweep" and name == joint and frozen is None:
                    hold_kd = api.G["SWEEP_MOVE_KD"]
                try:
                    motor.send_mit(pose[name], 0.0, hold_kp * kp_scale, hold_kd * kp_scale, 0.0)
                    state = motor.get_state()
                except Exception as exc:
                    if frozen is None:
                        why = f"{name} send failed"
                        frozen = dict(pose)
                    if not warned:
                        warned = True
                        print(
                            f"[sweep] {name} command failed ({exc}). Target frozen; still holding.",
                            flush=True,
                        )
                    continue
                if state is None:
                    if not warned:
                        why = f"{name} no feedback"
                        frozen = dict(pose)
                        warned = True
                        print(
                            f"[sweep] {name} has no feedback. Target frozen; still holding.",
                            flush=True,
                        )
                    continue
                measured[name] = state.pos
                if state.t_mos > 75.0:
                    fault = f"{name} temperature {state.t_mos:.0f}C"
                elif state.status_code != 0:
                    fault = f"{name} fault 0x{state.status_code:X}"
                elif phase in ("settle", "sweep", "hold"):
                    if abs(state.vel) > api.G["SWEEP_FAULT_VEL_RAD_S"]:
                        fault = f"{name} speed {state.vel:+.2f} rad/s"
                    elif name != joint and abs(state.pos - pose[name]) > api.G["LIFT_LEAD_RAD"]:
                        if frozen is None:
                            why = f"{name} off pose"
                            frozen = dict(pose)
                            print(
                                f"[sweep] {name} left the command by more than "
                                f"{math.degrees(api.G["LIFT_LEAD_RAD"]):.1f} deg. Target frozen; still holding.",
                                flush=True,
                            )
                text = f"{name}={math.degrees(state.pos):+.1f}"
                if joint is not None and name == joint:
                    text += f" cmd={math.degrees(pose[name]):+.1f}"
                line.append(text)
            if fault is not None and frozen is None:
                why = fault
                frozen = dict(pose)
                print(
                    f"[sweep] {fault}. Target frozen; still holding.",
                    flush=True,
                )
            if phase in ("travel", "return") and frozen is None:
                worst = max(abs(measured[n] - pose[n]) for n in api.G["ARM_JOINTS"])
                if worst <= api.G["LIFT_LEAD_RAD"]:
                    stall_since = None
                    tau += dt
                elif stall_since is None:
                    stall_since = now
                elif now - stall_since > api.G["LIFT_STALL_S"]:
                    landed = phase == "return" and api.G["_span"](api.G["_q_of"](pose), path[-1]) <= api.G["LIFT_LAND_RAD"]
                    if landed and api.G["_landed_supported"](api.G["_q_of"](measured)):
                        phase, phase_t0, fade_from = "fade", now, 1.0
                        fade_target = list(api.G["_q_of"](measured))
                        print("[sweep] resting on the fold near the rest pose; relaxing.", flush=True)
                    else:
                        why = "off path"
                        frozen = dict(measured)
                        print(
                            f"[sweep] a joint is {math.degrees(worst):.1f} deg off the path; "
                            "something may be in the way. Stopped; holding here. "
                            "Ctrl+C lowers to rest, or type release to switch off.",
                            flush=True,
                        )
            if phase == "sweep" and frozen is None:
                if abs(measured[joint] - progress_mark) >= math.radians(0.3):
                    progress_mark, progress_t = measured[joint], now
                if (
                    now - progress_t > api.G["CREEP_STALL_S"]
                    and abs(legs[leg_i] - measured[joint]) > api.G["CREEP_LEAD_RAD"]
                ):
                    why = f"{joint} stalled"
                    frozen = dict(pose)
                    print(
                        f"[sweep] {joint} did not follow for {api.G["CREEP_STALL_S"]:.0f}s. "
                        "Target frozen; still holding. Ctrl+C lowers to rest.",
                        flush=True,
                    )
                arrived = (
                    abs(measured[joint] - legs[leg_i]) <= api.G["CREEP_LEAD_RAD"]
                    and abs(pose[joint] - legs[leg_i]) <= 1e-4
                )
                if arrived:
                    if dwell_until <= 0.0:
                        dwell_until = now + api.G["SWEEP_DWELL_S"]
                    elif now >= dwell_until:
                        dwell_until = 0.0
                        leg_i += 1
                        if leg_i < 3:
                            print(
                                f"[sweep] >>> {leg_names[leg_i]}{math.degrees(legs[leg_i]):+.0f} deg",
                                flush=True,
                            )
                        else:
                            phase = "hold"
                            print(
                                "[sweep] sweep done. Holding at home; Ctrl+C lowers to rest.",
                                flush=True,
                            )
            if phase == "ramp" and now - phase_t0 >= api.G["LIFT_RAMP_S"]:
                phase, phase_t0, kp_scale = "travel", now, 1.0
            elif phase == "travel" and frozen is None and tau >= seconds:
                phase, phase_t0, leg_i = "settle", now, -1
                print(f"[sweep] at home; settling {api.G["SWEEP_SETTLE_S"]:.0f}s.", flush=True)
            elif phase == "settle" and now - phase_t0 >= api.G["SWEEP_SETTLE_S"]:
                if joint is None:
                    phase = "hold"
                    print("[sweep] holding the pose; Ctrl+C lowers to rest.", flush=True)
                else:
                    phase, leg_i = "sweep", 0
                    progress_mark, progress_t = measured[joint], now
                    print(f"[sweep] >>> {leg_names[0]}{math.degrees(legs[0]):+.0f} deg", flush=True)
            elif phase == "depart" and now - phase_t0 >= api.G["LIFT_DEPART_S"]:
                depart_from = depart_to = None
                phase = "return"
            elif phase == "return" and frozen is None and tau >= seconds:
                if api.G["_landed_supported"](api.G["_q_of"](measured)):
                    phase, phase_t0, fade_from = "fade", now, 1.0
                    fade_target = list(api.G["_q_of"](pose))
                    print("[sweep] back at rest; relaxing, then switching off.", flush=True)
                else:
                    why = "not landed"
                    frozen = dict(measured)
                    print(
                        "[sweep] the path ended off the fold (joints 2/3 ~0 deg); refusing to "
                        "relax mid-air. Hold the arm, then type release to switch off, "
                        "or Ctrl+C to try the return again.",
                        flush=True,
                    )
            elif phase == "fade" and now - phase_t0 >= api.G["LIFT_FADE_S"]:
                done = True
                break
            if now >= next_log:
                next_log = now + 0.5
                label = (
                    f"stopped({why})" if frozen is not None
                    else "dwelling" if phase == "sweep" and dwell_until > 0.0
                    else {
                        "ramp": "stiffening", "travel": "to home", "settle": "settling",
                        "sweep": "sweeping", "hold": "at home", "depart": "leaving",
                        "return": "lowering", "fade": "relaxing",
                    }[phase]
                )
                if phase in ("travel", "return") and frozen is None and seconds > 0.0:
                    label += f" {100.0 * min(1.0, tau / seconds):3.0f}%"
                print(f"[sweep] {label} " + " ".join(line), flush=True)
            time.sleep(api.G["LIFT_TICK_S"])
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if enabled and (release or done):
            print("[sweep] disabling. Support the arm if it is not on the fold.", flush=True)
            api.G["_shutdown_many"](controller, motors, "sweep")
            if done:
                print("[sweep] motors off; the arm is back at rest.", flush=True)
        else:
            api.G["_close_many"](controller, motors)
            if enabled:
                print(
                    "[sweep] exited while motors were still enabled. Support the arm now.",
                    flush=True,
                )
    return 0


def hold_pose(channel: str, feedback_id: int, timeout_ms: int) -> int:
    """Lock whatever pose the arm is in. No joint is commanded to a new angle."""
    if not sys.stdin.isatty():
        raise SystemExit("hold needs a terminal so you can type release after supporting the arm")
    joints = [api.G["_lookup"](name) for name in api.G["ARM_JOINTS"]]
    controller, motors = api.G["_open_arm"](channel, feedback_id, joints)
    enabled = False
    release = False
    interrupted = {"flag": False}

    def _interrupt(_signum, _frame) -> None:
        interrupted["flag"] = True

    previous_handler = signal.signal(signal.SIGINT, _interrupt)
    try:
        print(
            "[hold] support the arm in the raised pose. Enable in 2 seconds. Ctrl+C now cancels.",
            flush=True,
        )
        deadline = time.monotonic() + api.G["CREEP_PREVIEW_S"]
        while time.monotonic() < deadline:
            if interrupted["flag"]:
                print("[hold] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            time.sleep(0.05)
        start = api.G["_read_arm_positions"](motors, feedback_id, timeout_ms)
        for name, motor in motors:
            _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
            kp = api.G["CREEP_MOVE_KP"] if name in ("joint2", "joint3") else hold_kp
            motor.enable()
            motor.send_mit(start[name], 0.0, kp, hold_kd, 0.0)
            print(f"[hold] {name} {math.degrees(start[name]):+.1f} deg", flush=True)
        enabled = True
        print(
            "[hold] holding this pose. Ease your hand off. Ctrl+C keeps holding. "
            "Support the arm, then type release to disable.",
            flush=True,
        )
        begun = time.monotonic()
        while not release:
            if interrupted["flag"]:
                interrupted["flag"] = False
                print(
                    "[hold] Ctrl+C does not disable. Motors stay on. Support the arm, then type release.",
                    flush=True,
                )
            typed = api.G["_stdin_line"]()
            if typed is not None and typed.strip().lower() == "release":
                print("[hold] release accepted. Support the arm; disabling.", flush=True)
                release = True
                break
            elapsed = time.monotonic() - begun
            line = []
            for name, motor in motors:
                _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
                kp = api.G["CREEP_MOVE_KP"] if name in ("joint2", "joint3") else hold_kp
                try:
                    motor.send_mit(start[name], 0.0, kp, hold_kd, 0.0)
                    state = motor.get_state()
                except Exception as exc:
                    print(f"[hold] {name} command failed ({exc}). Still trying to hold.", flush=True)
                    continue
                if state is not None:
                    line.append(f"{name}={math.degrees(state.pos):+.1f}")
            if line and int(elapsed * 2) != int((elapsed - 0.01) * 2):
                print("[hold] " + " ".join(line), flush=True)
            time.sleep(0.01)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if release and enabled:
            api.G["_shutdown_many"](controller, motors)
        else:
            api.G["_close_many"](controller, motors)
            if enabled:
                print("[hold] exited while motors were still enabled. Support the arm now.", flush=True)
    return 0


def zero_joints(channel: str, feedback_id: int, timeout_ms: int, joint: str | None = None) -> int:
    """Write encoder zeros at the current pose — all motors, or just `joint`.

    Permanent write with the motors disabled; nothing moves and nothing is
    enabled. Unlike upstream example/2_zero_and_read.py this never enters
    free-drive: it reads mechPos back after each write, then closes the bus.
    """
    if joint is None:
        controller, motors = api.G["_open_arm"](channel, feedback_id, list(api.G["JOINTS"]))
    else:
        controller, motors = api.G["_open_arm"](channel, feedback_id, [api.G["_lookup"](joint)])
    try:
        before = {}
        for name, motor in motors:
            try:
                before[name] = motor.robstride_get_param_f32_host_id(
                    0x7019, feedback_id, timeout_ms
                )
            except Exception as exc:
                api.G["raise_if_bus_down"](exc)
                raise SystemExit(f"[zero] {name} position read failed: {exc}") from exc
        blocked = []
        for name, motor in motors:
            try:
                fault, _warning = motor.robstride_get_fault_report()
            except Exception as exc:
                api.G["raise_if_bus_down"](exc)
                raise SystemExit(f"[zero] {name} fault read failed: {exc}") from exc
            if fault:
                blocked.append(f"{name} fault=0x{fault:X}")
        if blocked:
            raise SystemExit("[zero] refusing to write: " + "; ".join(blocked))
        print(
            "[zero] current position (deg): "
            + "  ".join(f"{name}={math.degrees(before[name]):+.1f}" for name, _ in motors),
            flush=True,
        )
        if joint is None:
            print(
                "[zero] This writes the encoder zero of all 7 motors to flash at the CURRENT pose.\n"
                "       Required: arm at the folded rest pose, gripper fully closed (official zero photo).\n"
                "       A wrong pose means a wrong angle map for everything that follows.\n"
                "       Type 'zero' and press Enter to write; anything else aborts.",
                flush=True,
            )
        else:
            print(
                f"[zero] This writes the encoder zero of {joint} ONLY to flash at its CURRENT\n"
                "       position — that angle becomes the new 0 deg for this joint.\n"
                "       Everything stored under the old map (taught path, IK targets) shifts by\n"
                "       the same offset. Type 'zero' and press Enter to write; anything else aborts.",
                flush=True,
            )
        try:
            answer = input("[zero] confirm: ")
        except EOFError:
            answer = ""
        if answer.strip() != "zero":
            print("[zero] aborted; nothing was written.", flush=True)
            return 1
        failed = 0
        for name, motor in motors:
            try:
                motor.set_zero_position()
            except Exception as exc:
                failed += 1
                print(f"[zero] {name}: set_zero_position failed: {exc}", flush=True)
                continue
            time.sleep(0.2)
            try:
                pos = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
            except Exception as exc:
                failed += 1
                print(f"[zero] {name}: written; read-back failed: {exc}", flush=True)
                continue
            deg = math.degrees(pos)
            flag = "" if abs(deg) <= math.degrees(api.G["ZERO_READBACK_RAD"]) else "  <-- not ~0, check this joint"
            print(f"[zero] {name}: {deg:+.2f} deg{flag}", flush=True)
        if failed:
            print(
                f"[zero] {failed} motor(s) not confirmed; re-run before trusting the zeros.",
                flush=True,
            )
            return 2
        print(
            "[zero] all zeros written. Next:\n"
            "  1. power the arm off and on, run `read` at the folded rest pose: every joint\n"
            "     should stay near 0 deg (not ~360 deg). Report any wrap or drift.\n"
            "  2. the saved lift path no longer matches: run `teach` again before `lift`.\n"
            "  3. upstream gravity-comp example stays off-limits until zeros and signs are\n"
            "     verified, e.g. tools/gravity_calibration/phase_a_sign_probe.py by hand.",
            flush=True,
        )
        return 0
    finally:
        api.G["_close_many"](controller, motors)
