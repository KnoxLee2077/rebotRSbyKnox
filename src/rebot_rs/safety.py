"""rebot_rs.safety — shared safety primitives for the RS arm.

Pure checks distilled from the retired rs_prepare / bringup layer:
pose validation, feedback freshness, the pre-enable MIT handshake, and
the stiffness fade.  Nothing in here opens CAN or owns a motor — every
function takes the objects it inspects, so the same code is testable on
fake motors offline.
"""

from __future__ import annotations

import math
import select
import sys
import time
from dataclasses import dataclass

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

POSITION_LIMIT_RAD = 3.0 * math.pi
START_TOL = math.radians(2)
TRACK_TOL = math.radians(2)
FEEDBACK_TOL_RAD = math.radians(3)
STALE_S = 0.25
RAMP_S = 2.0
TICK_S = 0.01
TEMP_C = 70.0
SETTLE_S = 1.0
SETTLE_TOL_RAD = math.radians(1)
SETTLE_TIMEOUT_S = 10.0
RELOCK_S = 1.0
FADE_S = 0.6
PREARM_FRESH_S = 0.5
SEGMENT_MIN_S = 0.5
ENTER_TOL_RAD = math.radians(4)
ENTRY_SPEED_RAD_S = math.radians(1)
SPEED_LIMIT_RAD_S = math.radians(3)
BASE_LIMIT_RAD = math.radians(15)
SPEED_LIMIT_DEG_S = 3.
BASE_LIMIT_DEG = 15.
SPEED_GUARD_RAD_S = math.radians(45)
SPEED_GUARD_DT_S = 0.01


def span(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def smooth(x):
    """Smoothstep: zero slope at both ends, no gain-derivative step."""
    x = max(0., min(1., x))
    return x * x * (3 - 2 * x)


def valid_pose(q):
    return (isinstance(q, (list, tuple)) and len(q) == 6
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) and abs(x) <= POSITION_LIMIT_RAD for x in q))


def deg_line(pose):
    return " ".join(f"{name}={math.degrees(value):+.1f}"
                    for name, value in zip(ARM_JOINTS, pose))


def console_line():
    """One terminal line, or None. '' means EOF: the console is gone for good."""
    if not sys.stdin.isatty():
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return None
    return sys.stdin.readline()


def enter_pressed() -> bool:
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


def sequence(motor) -> int:
    snap = motor.get_state_snapshot()
    return -1 if snap is None else snap.feedback_sequence


def read_feedback(motors, seen, received, positions, now):
    """Per-tick feedback validation on motorbridge (name, motor) pairs.

    Returns a fault string ('' when clean). Updates `positions` in place —
    a problem NEVER overwrites the last honest reading with a synthesized one.
    """
    problems = []
    for i, (name, motor) in enumerate(motors):
        try:
            snap = motor.get_state_snapshot()
            if snap is None:
                if now - received[i] > STALE_S:
                    problems.append(f'{name} 没有新反馈')
                continue
            q, age = snap.state.pos, snap.feedback_age_s
            usable = math.isfinite(q) and abs(q) <= POSITION_LIMIT_RAD
            if not usable:
                problems.append(f'{name} 反馈角度无效')
            if not math.isfinite(age) or age < 0:
                problems.append(f'{name} 反馈计时无效')
            elif age > STALE_S:
                problems.append(f'{name} 反馈超时')
            if snap.state.status_code != 0:
                problems.append(f'{name} 故障 0x{snap.state.status_code:X}')
            if not math.isfinite(snap.state.t_mos) or snap.state.t_mos >= TEMP_C:
                problems.append(f'{name} 温度异常')
            if snap.feedback_sequence > seen[i]:
                previous_q, previous_t = positions[i], received[i]
                if usable:
                    seen[i], received[i], positions[i] = snap.feedback_sequence, now, q
                    dt = now - previous_t
                    if dt >= SPEED_GUARD_DT_S and abs(q - previous_q) / dt > SPEED_GUARD_RAD_S:
                        problems.append(f'{name} 实测移动过快')
            if now - received[i] > STALE_S:
                problems.append(f'{name} 没有新反馈')
        except Exception as exc:
            problems.append(f'{name} 反馈异常: {exc}')
    return '; '.join(problems)


def precheck_feedback(motors, measured):
    """Before any stiffness: fresh MIT frames must agree with the parameter
    reads, and report no fault and a sane temperature.

    Sends a zero-gain MIT frame at the measured pose — the replies ARE the
    fresh stream being validated. Returns the fresh positions on success.
    """
    start = [sequence(m) for _, m in motors]
    fresh = [None] * len(motors)
    deadline = time.monotonic() + PREARM_FRESH_S
    while time.monotonic() < deadline and any(s is None for s in fresh):
        for i, ((_, m), q) in enumerate(zip(motors, measured)):
            try:
                m.send_mit(q, 0., 0., 0., 0.)
            except Exception:
                pass
            snap = m.get_state_snapshot()
            if snap is not None and snap.feedback_sequence > start[i]:
                fresh[i] = snap
        time.sleep(.01)
    problems = []
    for (name, _), target, snap in zip(motors, measured, fresh):
        if snap is None:
            problems.append(f'{name} 没有新反馈')
            continue
        st, age = snap.state, snap.feedback_age_s
        if not math.isfinite(st.pos) or abs(st.pos) > POSITION_LIMIT_RAD:
            problems.append(f'{name} 反馈角度无效')
        elif abs(st.pos - target) > FEEDBACK_TOL_RAD:
            problems.append(
                f'{name} MIT 反馈 {math.degrees(st.pos):+.1f}° 与读取 {math.degrees(target):+.1f}° 不一致')
        if st.status_code != 0:
            problems.append(f'{name} 状态 0x{st.status_code:X}')
        if not math.isfinite(st.t_mos) or st.t_mos >= TEMP_C:
            problems.append(f'{name} 温度异常')
        if not math.isfinite(age) or age > STALE_S:
            problems.append(f'{name} 反馈超时')
    if problems:
        raise SystemExit('; '.join(problems) + '. 未加刚度。')
    return [s.state.pos for s in fresh]


def fade(target, motors, gains, scale=1.0, duration=FADE_S, gripper=None,
         gtarget=None, gripper_gains=(12.0, 0.05)):
    """Bleed the command scale to zero at the frozen target before disabling.

    `motors` is a (name, motor) list; `gains` the matching (kp, kd) list.
    The caller decides disable() — this function only removes stiffness.
    """
    steps = max(1, round(duration / TICK_S))
    for k in range(steps + 1):
        f = 1 - smooth(k / steps)
        for i, ((_, m), (kp, kd)) in enumerate(zip(motors, gains)):
            try:
                m.send_mit(target[i], 0., kp * scale * f, kd * scale * f, 0.)
            except Exception:
                pass
        if gripper is not None and gtarget is not None:
            try:
                gripper.send_mit(gtarget, 0., gripper_gains[0] * scale * f,
                                 gripper_gains[1] * scale * f, 0.)
            except Exception:
                pass
        time.sleep(TICK_S)


@dataclass
class SnapProblem:
    """One failed per-tick snapshot check, for the gravity-comp latch."""
    name: str
    problem: str


def snapshot_problem(name, snap, *, max_age_s, temp_c=TEMP_C):
    """Validate ONE motorbridge state snapshot for the 500 Hz loop.

    Returns '' when usable else a problem string. A frozen sequence number
    alone is not a fault — the age check decides; both live here so a reply
    stream that stops dead is caught by age while a replayed/frozen stream
    shows up immediately.
    """
    if snap is None:
        return f'{name} 无反馈'
    st = snap.state
    if not math.isfinite(st.pos) or abs(st.pos) > POSITION_LIMIT_RAD:
        return f'{name} 反馈角度无效'
    if st.status_code != 0:
        return f'{name} 故障 0x{st.status_code:X}'
    if not math.isfinite(st.t_mos) or st.t_mos >= temp_c:
        return f'{name} 温度异常'
    age = snap.feedback_age_s
    if not math.isfinite(age) or age < 0 or age > max_age_s:
        return f'{name} 反馈超时'
    return ''
