"""rebot_rs.route_latch — controlled travel, latch-pause, fold-rest return.

RouteController is the retired Preparation state machine with the ENTIRE
hand-push layer removed (no push-follow, no wall bands, no bias
feed-forward learning, no hand_path corridor replay). What survives is
the part rs_grasp actually used: ramp -> travel -> settle -> hold, plus
the latch-pause semantics — a fault/stop/instability freezes the target
AT THE MEASURED POSE so nothing ever drags the arm back toward a stale
command. The hold phase is plain stiff hold, kp/kd scaled by
Command.scale; gravity feed-forward is the caller's option.

Route helpers are the same functions the lift path used: wrist-tuck
travel_route, folded-rest validation, lift-path load/save.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from .safety import (ARM_JOINTS, BASE_LIMIT_RAD, ENTER_TOL_RAD,
                     ENTRY_SPEED_RAD_S, POSITION_LIMIT_RAD, RAMP_S,
                     RELOCK_S, SEGMENT_MIN_S, SETTLE_S, SETTLE_TIMEOUT_S,
                     SETTLE_TOL_RAD, SPEED_LIMIT_RAD_S, TICK_S,
                     TRACK_TOL, deg_line, smooth, span, valid_pose)

# name -> (comply_kd, hold_kp, hold_kd) — the gains the hold already
# proved on this arm. joints 2/3 carry the gravity load.
POSE_GAINS = {
    "joint1": (2.0, 50.0, 3.0),
    "joint2": (3.0, 150.0, 10.0),
    "joint3": (3.0, 150.0, 10.0),
    "joint4": (0.8, 50.0, 5.0),
    "joint5": (0.6, 50.0, 4.0),
    "joint6": (0.6, 50.0, 4.0),
    "gripper": (0.4, 50.0, 4.0),
}
CREEP_MOVE_KP = 400.0          # travel kp on the gravity joints 2/3
TEACH_JUMP_RAD = math.radians(60.0)
TEACH_REST_ZERO_RAD = math.radians(10.0)
LIFT_REST_TOL_JOINT1_RAD = math.radians(30.0)   # wrist fold tolerance (4/5)
LIFT_MAX_POINTS = 200
LIFT_MIN_TARGET_RAD = math.radians(3.0)
LIFT_SLOW_DEG_S = 45.


def lift_gains(name):
    """Travel gains: kp 400 on joints 2/3 (they lift the arm), the hold
    gains everywhere else."""
    _, hold_kp, hold_kd = POSE_GAINS[name]
    return (CREEP_MOVE_KP if name in ("joint2", "joint3") else hold_kp), hold_kd


def rest_is_folded(pose) -> bool:
    """Folded = pitch joints flat. joints 2/3 support the arm, 4/5 the
    wrist; yaw joints 1/6 may sit anywhere."""
    limits = (math.pi, TEACH_REST_ZERO_RAD, TEACH_REST_ZERO_RAD,
              LIFT_REST_TOL_JOINT1_RAD, LIFT_REST_TOL_JOINT1_RAD, math.pi)
    return all(abs(q) <= lim for q, lim in zip(pose, limits))


def landed_supported(measured) -> bool:
    """The folded links carry the arm at rest iff joints 2/3 lie near 0."""
    return (abs(measured[1]) <= TEACH_REST_ZERO_RAD
            and abs(measured[2]) <= TEACH_REST_ZERO_RAD)


def segment_duration(a, b, speed):
    # Each segment has zero endpoint velocity; smoothstep peak is 1.5x average.
    return max(SEGMENT_MIN_S, 1.5 * span(a, b) / speed)


def dedupe_poses(poses):
    out = [list(poses[0])]
    for pose in poses[1:]:
        if span(pose, out[-1]) > 1e-4:
            out.append(list(pose))
    return out


def travel_route(start, goal):
    """The efficient joint-space leg between two poses. The wrist (joints
    4/5/6) tucks to neutral before the body swings and articulates only
    after the body is at the goal. The tuck is a shortcut, not a
    verified-clear route — the caller is responsible for scene safety
    (rs_kinematics.check_route)."""
    tuck = [0.0, 0.0, 0.0]
    return dedupe_poses([
        list(start),
        list(start[:3]) + tuck,
        list(goal[:3]) + tuck,
        list(goal),
    ])


def load_lift_path(path_file):
    """Read + validate the taught fold/observe path -> (rest, points).

    'home' (the grasp entry pose) is points[-1]; a stored one must agree
    within a degree or the file is from another session."""
    try:
        data = json.loads(Path(path_file).read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise SystemExit(
            f'no taught path at {path_file}. Record one with float --record')
    except (OSError, ValueError) as exc:
        raise SystemExit(f'cannot read the taught path {path_file}: {exc}')
    if not isinstance(data, dict) or data.get('joints') != list(ARM_JOINTS):
        raise SystemExit(f'{path_file} is not a joint1-joint6 lift path; record again')

    def pose(value, label):
        usable = (isinstance(value, list) and len(value) == len(ARM_JOINTS)
                  and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                          and math.isfinite(v) and abs(v) <= POSITION_LIMIT_RAD
                          for v in value))
        if not usable:
            raise SystemExit(
                f'{path_file}: {label} is not six usable angles; record again')
        return [float(v) for v in value]

    rest = pose(data.get('rest'), 'rest')
    if not rest_is_folded(rest):
        raise SystemExit(
            f'{path_file}: the taught rest {deg_line(rest)} is not the folded '
            'rest pose (joints 2/3 ~0 deg, 4/5 ~30 deg after zeroing). The arm '
            'would relax mid-air at the end; record again from the zeroed rest')
    raw = data.get('points')
    if not isinstance(raw, list) or not raw or len(raw) > LIFT_MAX_POINTS:
        raise SystemExit(f'{path_file} has no usable points; record again')
    points = [pose(item, f'point {i}') for i, item in enumerate(raw, start=1)]
    for i, (before, after) in enumerate(zip([rest] + points, points), start=1):
        if span(before, after) > TEACH_JUMP_RAD:
            raise SystemExit(
                f'{path_file}: point {i} is more than '
                f'{math.degrees(TEACH_JUMP_RAD):.0f} deg from the one before '
                'it; record again')
    if span(points[-1], rest) < LIFT_MIN_TARGET_RAD:
        raise SystemExit(f'{path_file}: the taught pose is the rest pose; record again')
    if 'home' in data and span(pose(data['home'], 'home'), points[-1]) > math.radians(1.0):
        raise SystemExit(f'{path_file}: home does not match the last point; record again')
    return rest, points


def save_lift_path(path_file, rest, points, note=''):
    """Persist a taught path in rebotrs-lift-path-1 format + re-validate."""
    data = {
        'format': 'rebotrs-lift-path-1',
        'saved': time.strftime('%Y-%m-%d %H:%M:%S') + (f' — {note}' if note else ''),
        'joints': list(ARM_JOINTS),
        'rest': list(rest),
        'points': [list(p) for p in points],
        'home': list(points[-1]),
    }
    path_file = Path(path_file)
    path_file.parent.mkdir(parents=True, exist_ok=True)
    path_file.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    load_lift_path(path_file)


@dataclass
class Command:
    target: list[float]
    scale: float
    phase: str
    reason: str
    gripper: float | None = None
    gripper_fault: str = ''

    @property
    def gtarget(self):
        return self.gripper


class RouteController:
    """Preparation minus the hand-push layer. Same phase machine and
    latch semantics, same step() signature — a drop-in for the
    non-push callers (rs_grasp stand/home/return legs).

    adjust/gripper kwargs are accepted for interface parity and IGNORED:
    there is no push-follow to configure and no gripper channel.
    """

    def __init__(self, route, speed, base_range, now, slow_legs=0,
                 kps=(50.0, 150.0, 150.0, 50.0, 50.0, 50.0),
                 adjust=(), gripper=False):
        if not route or not all(valid_pose(p) for p in route):
            raise ValueError('invalid route')
        if not 0 < speed <= SPEED_LIMIT_RAD_S or not 0 < base_range <= BASE_LIMIT_RAD:
            raise ValueError('speed/range outside conservative bounds')
        if not (isinstance(kps, (list, tuple)) and len(kps) == 6
                and all(isinstance(k, (int, float)) and math.isfinite(k) and k > 0
                        for k in kps)):
            raise ValueError('invalid hold kp list')
        self.route, self.speed, self.base_range = route, speed, base_range
        self.slow_legs = max(0, min(slow_legs, len(route) - 1))
        self.target = list(route[0])
        self.phase, self.reason = 'ramp', ''
        self.last = self.phase_start = now
        self.elapsed = self.leg_time = 0.
        self.index = 0
        self.scale = 0.
        self.settle_start = None
        self.pause_start = None
        self.pause_scale = 0.
        self.kps = list(kps)
        self.gtarget = None
        self.gripper_fault = ''

    def pause(self, reason, positions, now, gpos=None):
        """Freeze where the arm IS measured, not at the scripted target —
        nothing drags a hand-moved or fallen joint back to the old angle.
        With invalid feedback the true pose is unknown, so the last
        target stays."""
        if self.phase == 'paused':
            return
        if valid_pose(positions):
            self.target = list(positions)
        if isinstance(gpos, (int, float)) and math.isfinite(gpos):
            self.gtarget = float(gpos)
        self.pause_start, self.pause_scale = now, self.scale
        self.phase, self.reason = 'paused', reason

    def step(self, now, positions, *, fault='', cameras_ok=True, stop=False,
             gripper_pos=None):
        dt = max(0., min(.02, now - self.last))
        self.last = now
        gpos = gripper_pos if isinstance(gripper_pos, (int, float)) \
            and math.isfinite(gripper_pos) else None
        if gpos is not None and self.gtarget is None:
            self.gtarget = gpos
        if not valid_pose(positions):
            fault = fault or '无效关节反馈'
        if not cameras_ok:
            fault = fault or '相机画面中断'
        if stop:
            fault = fault or '操作者停止'
        if valid_pose(positions) and self.phase not in ('ramp', 'paused', 'hold'):
            if max(abs(positions[i] - self.target[i]) for i in range(6)) > TRACK_TOL:
                fault = fault or '关节跟踪误差超过 2 度'
        if fault:
            self.pause(fault, positions, now, gpos)
        if self.phase == 'ramp':
            self.elapsed += dt
            self.scale = smooth(self.elapsed / RAMP_S)
            if self.elapsed >= RAMP_S:
                if span(positions, self.target) > TRACK_TOL:
                    self.pause('起点保持未稳定，拒绝移动', positions, now, gpos)
                else:
                    self.phase = 'travel' if len(self.route) > 1 else 'settle'
                    self.phase_start = now
        elif self.phase == 'travel':
            a, b = self.route[self.index:self.index + 2]
            speed = ENTRY_SPEED_RAD_S if self.index < self.slow_legs else self.speed
            duration = segment_duration(a, b, speed)
            self.leg_time = min(duration, self.leg_time + dt)
            t = smooth(self.leg_time / duration)
            self.target = [x + (y - x) * t for x, y in zip(a, b)]
            if self.leg_time >= duration:
                self.index += 1
                self.leg_time = 0.
                if self.index == len(self.route) - 1:
                    self.phase, self.phase_start = 'settle', now
        elif self.phase == 'settle':
            # Require a settled position, not just the end of the reference.
            if span(positions, self.target) < SETTLE_TOL_RAD:
                if self.settle_start is None:
                    self.settle_start = now
                if now - self.settle_start >= SETTLE_S:
                    self.phase, self.phase_start = 'hold', now
            else:
                self.settle_start = None
                if now - self.phase_start > SETTLE_TIMEOUT_S:
                    self.pause('目标未稳定，拒绝保持', positions, now, gpos)
        # While paused, stiffness climbs back to full over RELOCK_S at the
        # frozen pose (a pause mid-ramp used to stay at partial stiffness).
        if self.phase == 'paused' and self.scale < 1.:
            self.scale = min(1., self.pause_scale
                             + (1. - self.pause_scale) * smooth((now - self.pause_start) / RELOCK_S))
        return Command(list(self.target), self.scale, self.phase, self.reason,
                       self.gtarget, self.gripper_fault)


def run_route(controller, motors, gains, now_fn=time.monotonic,
              feedback_fn=None, send_fn=None, sleep_fn=time.sleep,
              on_line=None):
    """Drive a RouteController step loop to 'hold' or a latched 'paused'.

    feedback_fn() -> positions list; send_fn(cmd) -> writes MIT frames
    (cmd carries .scale). Both injectable so the whole machine runs
    offline on fakes. Returns the final Command.
    """
    while True:
        now = now_fn()
        positions = feedback_fn() if feedback_fn else list(controller.target)
        cmd = controller.step(now, positions)
        if send_fn and cmd.target is not None:
            send_fn(cmd)
        if on_line:
            on_line(now, positions, cmd)
        if cmd.phase in ('hold', 'paused'):
            return cmd
        sleep_fn(TICK_S)
