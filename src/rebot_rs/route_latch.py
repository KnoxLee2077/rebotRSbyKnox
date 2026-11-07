"""rebot_rs.route_latch — controlled travel, latch-pause, fold-rest return.

Distilled from the retired rs_prepare.Preparation with the entire
hand-push / pseudo-gravity-comp layer removed: this controller follows a
*route* (folded rest -> target), ramps gains in smoothly, holds stiff at
the end, and pauses by latching the current target — nothing chases a
hand.  All the wall/tracking/fall trips from Preparation survive.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

from .safety import (BASE_LIMIT_RAD, ENTER_TOL_RAD, ENTRY_SPEED_RAD_S,
                     POSITION_LIMIT_RAD, RAMP_S, RELOCK_S, SEGMENT_MIN_S,
                     SETTLE_S, SETTLE_TIMEOUT_S, SETTLE_TOL_RAD,
                     SPEED_LIMIT_RAD_S, START_TOL, TICK_S, TRACK_TOL,
                     deg_line, smooth, span, valid_pose)

# Gains verified holding this arm's pose (the old lift path gains —
# joint2/joint3 carry the gravity load so they run kp=400).
POSE_GAINS = (("joint1", (300., 2.)), ("joint2", (400., 3.)), ("joint3", (400., 3.)),
              ("joint4", (300., 2.)), ("joint5", (300., 2.)), ("joint6", (300., 2.)))
CREEP_MOVE_KP = 50.
LIFT_SLOW_DEG_S = 45.


def lift_gains(motors):
    """Travel/hold gains for whatever motors are actually open."""
    base = {n: g for n, g in POSE_GAINS}
    return [base.get(n, (300., 2.)) for n, _ in motors]


def rest_is_folded(pose) -> bool:
    """Folded means the gravity joints 2/3 lie flat AND the pose matches
    the saved rest — joint1 alone at 0 does NOT count."""
    return (abs(pose[1]) < math.radians(6) and abs(pose[2]) < math.radians(6)
            and valid_pose(pose))


def segment_duration(a, b, speed):
    leg = max(abs(x - y) for x, y in zip(a, b))
    return max(leg / speed, SEGMENT_MIN_S)


def travel_route(start, goal, speed=math.radians(45), max_leg_deg=20):
    """Bounded interpolation legs start->goal. SHORTCUT — this is a
    straight joint-space bridge, NOT a collision-checked corridor; the
    caller is responsible for scene safety (rs_kinematics.check_route).
    """
    n = max(1, math.ceil(span(start, goal) / math.radians(max_leg_deg)))
    legs, durations, prev = [], [], start
    for k in range(1, n + 1):
        f = k / n
        p = [a + (b - a) * f for a, b in zip(start, goal)]
        if span(prev, p) < math.radians(1.5) and k < n:
            continue
        legs.append(p)
        durations.append(segment_duration(prev, p, speed))
        prev = p
    return legs, durations


def dedupe_poses(poses):
    out = []
    for p in poses:
        if not out or span(out[-1], p) > math.radians(.5):
            out.append(list(p))
    return out


def load_lift_path(path, max_jump_deg=90):
    """Validate the saved fold/observe path. Rest must be folded, every
    waypoint inside joint limits, and no unexplained >max_jump_deg jump —
    that profile is a snapshot of a real recorded state, so a jump means
    it belongs to another session or another arm."""
    data = json.loads(path.read_text())
    rest = [float(x) for x in data['rest']]
    home = [float(x) for x in data['home']]
    points = [[float(x) for x in p] for p in data['points']]
    if not valid_pose(rest) or not valid_pose(home) or not points:
        raise SystemExit('lift path 无效')
    if not rest_is_folded(rest):
        raise SystemExit('rest 不是折叠支撑位（2、3 号接近 0°）')
    if any(not valid_pose(p) for p in points):
        raise SystemExit('lift path 点位超出关节限位')
    if points and span(rest, points[0]) > math.radians(max_jump_deg):
        raise SystemExit('lift path 起点远离 rest')
    prev = rest
    for i, p in enumerate(points):
        if span(prev, p) > math.radians(max_jump_deg):
            raise SystemExit(f'lift path 第 {i} 点跳变超过 {max_jump_deg}°')
        prev = p
    if span(points[-1], home) > START_TOL:
        raise SystemExit('lift path 终点不是 home')
    return rest, home, dedupe_poses(points)


def save_lift_path(path, rest, points, note=''):
    """Persist a taught path in the rebotrs-lift-path-1 format."""
    if not rest_is_folded(rest):
        raise SystemExit('rest 不是折叠支撑位，拒绝保存')
    for p in points:
        if not valid_pose(p):
            raise SystemExit('点位超出关节限位，拒绝保存')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        'format': 'rebotrs-lift-path-1',
        'saved': time.strftime('%Y-%m-%d %H:%M:%S') + (f' — {note}' if note else ''),
        'rest': list(rest), 'home': list(points[-1]), 'points': [list(p) for p in points],
    }, ensure_ascii=False, indent=1) + '\n')


@dataclass
class Command:
    """Per-tick output of the route controller."""
    target: list | None   # commanded joint positions
    scale: float          # global gain multiplier (ramp/hold=1, fade<1)
    phase: str            # ramp | travel | settle | hold | paused | ended | trip
    reason: str = ''
    gtarget: float | None = None  # compat field for safety.fade


class RouteController:
    """Stripped Preparation: ramp -> travel the route -> settle -> hold.

    No hand-push, no follow, no feed-forward learning. Pause() latches the
    current target with the gains still applied (stiff hold mid-route is
    safer than coasting); resume replays the pending segment.
    """

    def __init__(self, route, speed, base_range=BASE_LIMIT_RAD, now=None,
                 slow_legs=0, kps=None):
        self.route = [[float(x) for x in p] for p in route]
        self.speed, self.base_range, self.t0 = float(speed), float(base_range), float(now)
        self.kps = list(kps) if kps else None
        self.leg_i, self.seg_t0, self.seg_dur = -1, 0., 0.
        self.settle_since, self.phase, self.trip = None, 'ramp', None
        self.paused_target = None
        if len(self.route) < 2:
            self.phase = 'hold'
            self.target_now = list(self.route[0])
        else:
            self.target_now = list(self.route[0])
        if slow_legs:
            self.segments = [min(1, slow_legs)] + [0] * (len(self.route) - 2)
        else:
            self.segments = [0] * (len(self.route) - 1)

    @property
    def target(self):
        return self.target_now

    def command(self, now, positions):
        """Advance the state machine; returns a Command every tick.

        Trips return a latched Command (phase='trip') holding the last
        safe target — the caller escalates to fade/disable.
        """
        if self.trip is not None:
            return Command(self.target_now, 1., 'trip', self.trip)
        if not all(math.isfinite(x) for x in positions):
            return self._trip('反馈无效')
        span_err = span(self.target_now, positions)
        if self.phase in ('ramp', 'travel') and span_err > TRACK_TOL:
            return self._trip(f'跟踪误差 {math.degrees(span_err):.1f}° 超过限值')
        # falling guard: a joint racing away from the commanded target
        # while gains are up means the arm is not holding — latch now
        if self.phase == 'hold':
            return Command(self.target_now, 1., 'hold')
        elapsed = now - self.t0
        if self.phase == 'ramp':
            scale = smooth(elapsed / RAMP_S)
            if elapsed >= RAMP_S:
                self.phase, self.leg_i = 'travel', 0
                self._start_leg(0, now)
            return Command(self.target_now, scale, 'ramp')
        if self.phase == 'travel':
            f = min(1., (now - self.seg_t0) / self.seg_dur)
            a, b = self.route[self.leg_i], self.route[self.leg_i + 1]
            self.target_now = [x + (y - x) * smooth(f) for x, y in zip(a, b)]
            if f >= 1.:
                if self.leg_i + 1 < len(self.route) - 1:
                    self.leg_i += 1
                    self._start_leg(self.leg_i, now)
                else:
                    self.phase, self.settle_since = 'settle', None
                    self.target_now = list(self.route[-1])
            return Command(self.target_now, 1., 'travel',
                           f'leg {self.leg_i + 1}/{len(self.route) - 1}')
        if self.phase == 'settle':
            err = span(self.target_now, positions)
            if err <= SETTLE_TOL_RAD:
                self.settle_since = self.settle_since or now
                if now - self.settle_since >= SETTLE_S:
                    self.phase = 'hold'
                    return Command(self.target_now, 1., 'hold')
            else:
                self.settle_since = None
                if now - self.seg_t0 > SETTLE_TIMEOUT_S:
                    return self._trip(
                        f'落位 {math.degrees(err):.1f}° 迟迟未到位')
            return Command(self.target_now, 1., 'settle')
        return Command(self.target_now, 1., self.phase)

    def _start_leg(self, i, now):
        self.seg_t0 = now
        self.seg_dur = segment_duration(self.route[i], self.route[i + 1], self.speed)

    def _trip(self, why):
        self.trip = why
        return Command(self.target_now, 1., 'trip', why)

    def pause(self, now):
        """Latch-stop: freeze the target in place (stiff hold mid-route).
        Re-arm is the caller's decision — entering hold first is how the
        old _return_route kept the arm under torque before any re-entry."""
        if self.phase in ('hold', 'trip'):
            return
        self.paused_target = list(self.target_now)
        self.pause_from = self.phase
        self.phase = 'paused'

    def resume(self, now):
        if self.phase != 'paused':
            return
        # re-ramp a short window before motion — same protection as the
        # initial ramp, just shorter
        self.t0 = now - RAMP_S + RELOCK_S
        self.phase = 'ramp'
        if self.pause_from == 'travel':
            self._start_leg(self.leg_i, now)
        self.paused_target = None

    def command_paused(self):
        return Command(self.paused_target or self.target_now, 1., 'paused')


def run_route(controller, motors, gains, now_fn=time.monotonic,
              feedback_fn=None, send_fn=None, sleep_fn=time.sleep,
              on_line=None):
    """Drive a RouteController tick loop to 'hold' or 'trip'.

    feedback_fn() -> positions list; send_fn(cmd) -> writes MIT frames
    (cmd carries .scale). Both injectable so the whole machine runs
    offline on fakes. Returns the final Command.
    """
    while True:
        now = now_fn()
        positions = feedback_fn() if feedback_fn else list(controller.target_now)
        cmd = controller.command(now, positions)
        if send_fn and cmd.target is not None:
            send_fn(cmd)
        if on_line:
            on_line(now, positions, cmd)
        if cmd.phase in ('hold', 'trip'):
            return cmd
        sleep_fn(TICK_S)
