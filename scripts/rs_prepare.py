#!/usr/bin/env python3
"""Recorded-path preparation + three cameras. Default is OFFLINE plan only.

Bring-up to the taught grasp pose while three camera views run. At the pose
the arm keeps full hold stiffness; selected joints (default: only the base
yaw, optionally all six and the gripper) can be pushed by hand like a heavy
damper — push past the breakaway torque and the target follows at a capped
rate, let go and it stays where it was left.

Stop model: Enter / Ctrl+C / camera-window Enter / stream loss / bad feedback
all latch the SAME software stop. Targets freeze at the last measured pose
and stay there: no resume, no home, no lower. This is a software hold, NOT a
hardware e-stop; the independent physical support must carry the arm whenever
power or control is lost. It is not a collision checker either: the taught
path is a candidate that still needs eyes on it.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
JOINTS = tuple(f'joint{i}' for i in range(1, 7))
START_TOL = math.radians(2)
TRACK_TOL = math.radians(2)
FEEDBACK_TOL_RAD = math.radians(3)
POSITION_LIMIT_RAD = 3.0 * math.pi
STALE_S = 0.25
RAMP_S = 2.0
TICK_S = 0.01
CAMERA_STALE_S = 1.0
CAMERA_READY_S = 30.0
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

# Hand-push adjustment while holding. The hold kp/kd stays on every joint; a
# joint's target follows only while the estimated push torque (hold kp * error,
# minus the learned hold load) exceeds the breakaway band — below it the arm
# stays where it was left, so a released joint cannot sag away. The follow
# rate grows with the push but is capped: the "heavy damper" feel. This is the
# same idea as rs_bringup's _adjust_target / teach-hold, made rate-limited.
HAND_PUSH_NM = {
    'joint1': 1.5, 'joint2': 6.0, 'joint3': 4.0,
    'joint4': 0.8, 'joint5': 0.8, 'joint6': 0.8, 'gripper': 0.3,
}
HAND_VMAX_RAD_S = {
    'joint1': math.radians(10), 'joint2': math.radians(5), 'joint3': math.radians(6),
    'joint4': math.radians(10), 'joint5': math.radians(10), 'joint6': math.radians(10),
    'gripper': math.radians(20),
}
# Virtual damper (N*m per rad/s): a push of 2x breakaway reaches half of vmax.
HAND_DAMP = {n: 2.0 * HAND_PUSH_NM[n] / HAND_VMAX_RAD_S[n] for n in HAND_PUSH_NM}
# Adjustable joints drop to the teach-hold kd: this firmware's velocity
# readback is misscaled, so larger damping turns velocity noise into twitching
# (same note as rs_bringup.TEACH_HOLD_KD). The damping feel comes from
# HAND_DAMP on the target, not from a big kd.
HAND_KD = {
    'joint1': 0.6, 'joint2': 1.0, 'joint3': 1.0,
    'joint4': 0.5, 'joint5': 0.4, 'joint6': 0.4,
}
# A joint's target follows only while its hold error keeps GROWING from the
# point it was last frozen: a constant gravity-sag error can never drag the
# target, and a hand that pauses disarms as the target catches up.
HAND_ARM_GROWTH_RAD = math.radians(0.5)
# Arm only while the error gains a swing inside this window — a rate
# threshold like teach-hold's band-per-window rule, so a slow sag can never
# open the follow. While armed the error must keep making new extremes or
# the follow releases after HAND_STALL_S, so residual torque cannot walk the
# target away once a push or a sag plateaus.
HAND_ARM_WINDOW_S = 0.15
# Release when the error sits literally still this long: a plateaued sag or
# residual torque, not a hand still pushing (which always moves the error).
HAND_STALL_S = 0.25
HAND_MOVE_RAD = math.radians(0.05)
# Hold-load estimate, learned from steady-state sag (rs_bringup TEACH_FF rules):
# learn only after sitting still; shoulder/elbow learn the sag sign only; caps
# and decay keep a hand-held pause from running it away. It only corrects the
# push estimate — it is not sent as a torque feedforward.
FF_SETTLE_S = 0.4
FF_DRIFT_RAD = math.radians(0.3)
FF_LEARN_RAD = math.radians(6.0)
FF_RATE = 0.5
FF_DECAY = 0.9
FF_ANY_SIGN = {'joint1', 'joint4', 'joint5', 'joint6', 'gripper'}
FF_MAX_NM = {
    'joint1': 4.0, 'joint2': 14.0, 'joint3': 12.0,
    'joint4': 2.5, 'joint5': 2.0, 'joint6': 2.0, 'gripper': 0.5,
}
# Targets stay this far from the taught pose (the base uses --base-range): the
# wall bounds how far the gravity load can drift, so a released arm does not
# creep. Measured this far past the wall is a real escape: latch the stop.
HAND_RANGE_RAD = math.radians(15.0)
HAND_OVER_RAD = math.radians(3.0)
# While pushing at full speed, |target - measured| sits near 3*band (the
# breakaway torque plus the virtual damper at vmax), so the old flat 2 deg
# trip cannot apply: beyond the steady-state error plus this margin for this
# long, something is blocked or the hold failed.
HAND_TRIP_MARGIN_RAD = math.radians(3.0)
HAND_TRIP_S = 0.2
# Measured joint speed beyond this is a fall, not a hand push. The base yaw can
# be swung faster by hand, so its limit is looser (TEACH_CATCH ~69 deg/s).
HAND_FALL_RAD_S = math.radians(30.0)
HAND_FALL_J1_RAD_S = math.radians(69.0)
HAND_SPEED_WINDOW_S = 0.05
# Gripper (mirrors rs_bringup): rs-00 opens toward positive angles from the
# closed zero; the mechanical range ends near 270 deg. The target stays clear
# of both stops; the gripper is never auto-opened.
GRIPPER_KP = 12.0
GRIPPER_KD = 0.05
GRIPPER_OPEN_RAD = math.radians(130.0)
GRIPPER_CLOSED_MARGIN_RAD = math.radians(5.0)
GRIPPER_FALL_RAD_S = math.radians(60.0)
GRIPPER_INDEX = 6  # index 0-5 are the arm joints; 6 is the gripper channel


def span(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def smooth(x):
    x = max(0., min(1., x))
    return x * x * (3 - 2 * x)


def valid_pose(q):
    return (isinstance(q, (list, tuple)) and len(q) == 6
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) and abs(x) <= POSITION_LIMIT_RAD for x in q))


def load_path(path):
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'无法读取轨迹文件 {path}: {exc}') from None
    if not isinstance(data, dict):
        raise ValueError(f'{path} 顶层必须是 JSON 对象，不是 {type(data).__name__}')
    if data.get('format') != 'rebotrs-lift-path-1' or data.get('joints') != list(JOINTS):
        raise ValueError('轨迹格式或关节顺序不匹配')
    rest, points = data.get('rest'), data.get('points')
    if not valid_pose(rest) or not isinstance(points, list) or not 1 <= len(points) <= 200:
        raise ValueError('轨迹起点或路径点无效')
    if not all(valid_pose(p) for p in points):
        raise ValueError('轨迹包含无效角度')
    if any(span(a, b) > math.radians(20) for a, b in zip([rest] + points, points)):
        raise ValueError('示教点之间跳变超过 20 度；需要重新检查轨迹')
    home = data.get('home')
    if home is not None and (not valid_pose(home) or span(points[-1], home) > 1e-6):
        raise ValueError('home 与最后一个示教点不一致')
    if span(rest, points[-1]) < math.radians(3):
        raise ValueError('目标与起点太接近，不是有效抬起轨迹')
    return list(rest), [list(p) for p in points]


def plan_route(current, rest, points, allow_any_start=False):
    """route, slow_legs, join_index. A pose within ENTER_TOL of a taught point
    merges onto the path there. Any other pose needs --allow-any-start: the
    first leg then crosses space that was never taught or checked, so it is
    forced to ENTRY_SPEED no matter what --speed says."""
    if not valid_pose(current):
        raise ValueError('当前关节读数无效')
    if span(current, points[-1]) <= START_TOL:
        return [list(current)], 0, len(points) - 1
    if span(current, rest) <= START_TOL:
        return [list(current), list(rest)] + [list(p) for p in points], 0, 0
    nearest = min(range(len(points)), key=lambda i: span(current, points[i]))
    gap = math.degrees(span(current, points[nearest]))
    route = [list(current)] + [list(p) for p in points[nearest:]]
    if gap <= math.degrees(ENTER_TOL_RAD):
        return route, 0, nearest
    if not allow_any_start:
        raise ValueError(
            f'当前位置不在示教路径上：最近示教点 {nearest + 1}/{len(points)}，偏差 {gap:.1f} 度。'
            '把臂放回静止位，或确认臂下和全程无遮挡后加 --allow-any-start'
            '（先以 1 度/秒并入该示教点，再走示教路径到抓取位）')
    return route, 1, nearest


def segment_duration(a, b, speed):
    # Each segment has zero endpoint velocity; smoothstep peak is 1.5x average.
    return max(SEGMENT_MIN_S, 1.5 * span(a, b) / speed)


@dataclass
class Command:
    target: list[float]
    scale: float
    phase: str
    reason: str
    gripper: float | None = None
    gripper_fault: str = ''


def _joint_name(i):
    return 'gripper' if i == GRIPPER_INDEX else JOINTS[i]


class Preparation:
    """Pure control policy, testable without loading any CAN or camera library."""
    def __init__(self, route, speed, base_range, now, slow_legs=0,
                 kps=(50.0, 150.0, 150.0, 50.0, 50.0, 50.0),
                 adjust=('joint1',), gripper=False):
        if not route or not all(valid_pose(p) for p in route):
            raise ValueError('invalid route')
        if not 0 < speed <= SPEED_LIMIT_RAD_S or not 0 < base_range <= BASE_LIMIT_RAD:
            raise ValueError('speed/range outside conservative bounds')
        if not (isinstance(kps, (list, tuple)) and len(kps) == 6
                and all(isinstance(k, (int, float)) and math.isfinite(k) and k > 0 for k in kps)):
            raise ValueError('invalid hold kp list')
        if not set(adjust or ()) <= set(JOINTS):
            raise ValueError('invalid hand-adjust joint set')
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
        # Hand-adjust state; only used in the hold phase. Channels are indexed
        # 0-5 for the arm joints and GRIPPER_INDEX for the gripper.
        self.kps = list(kps)
        self.adjust = set(adjust or ())
        self.gripper_on = bool(gripper)
        self.center = list(route[-1])
        self.wall = [self.base_range] + [HAND_RANGE_RAD] * 5
        self.hold_started = False
        self.bias = [0.] * 7
        self.pos_hist = deque()
        self.trip_since = [None] * 7
        self.follow_dir = [0] * 7  # 0 frozen, +1 pushed below target, -1 above
        self.err_hists = [deque() for _ in range(7)]  # per-channel arming windows
        self.move_t = [0.] * 7   # when the armed error last moved
        self.last_err = [0.] * 7
        self.ff_pose = None
        self.ff_since = 0.
        self.ff_armed = False
        self.gtarget = None
        self.gripper_fault = ''

    def pause(self, reason, positions, now, gpos=None):
        if self.phase == 'paused':
            return
        # Freeze every joint where it is measured: stop pulling toward the
        # scripted target, and never drag a hand-moved joint back to the old
        # commanded angle. With invalid feedback the true pose is unknown, so
        # the last target stays.
        if valid_pose(positions):
            self.target = list(positions)
        if isinstance(gpos, (int, float)) and math.isfinite(gpos):
            self.gtarget = float(gpos)
        self.pause_start, self.pause_scale = now, self.scale
        self.phase, self.reason = 'paused', reason

    def _meas(self, positions, gpos):
        """Arm positions plus the gripper channel (index GRIPPER_INDEX)."""
        g = gpos if isinstance(gpos, (int, float)) and math.isfinite(gpos) \
            else (self.gtarget if self.gtarget is not None else 0.)
        return list(positions) + [g]

    def _targets(self):
        return self.target + [self.gtarget if self.gtarget is not None else 0.]

    def _kp(self, i):
        return GRIPPER_KP if i == GRIPPER_INDEX else self.kps[i]

    def _adjustable(self, i):
        if i == GRIPPER_INDEX:
            return self.gripper_on and not self.gripper_fault
        return JOINTS[i] in self.adjust

    @staticmethod
    def _ff_cap(i):
        name = _joint_name(i)
        cap = FF_MAX_NM[name]
        return (-cap if name in FF_ANY_SIGN else 0.), cap

    def _hold_step(self, now, meas, dt):
        """Hand-push hold: breakaway + rate-limited follow. Returns a fault
        string when the hold must latch, else ''."""
        errs = [t - m for t, m in zip(self._targets(), meas)]
        # Target follow, with arm/disarm hysteresis per joint. The error must
        # first GROW past a small spread from its frozen extreme (a real push;
        # a constant gravity-sag error never grows, so it can never arm). Once
        # armed the target keeps following while the push torque stays past
        # breakaway and the error has not collapsed — a paused hand holds a
        # constant error and disarms the moment the following target shrinks it.
        for i in range(7):
            if not self._adjustable(i):
                self.follow_dir[i] = 0
                continue
            name = _joint_name(i)
            band = HAND_PUSH_NM[name] / self._kp(i)
            push = self._kp(i) * errs[i] - self.bias[i]
            brk = HAND_PUSH_NM[name]
            # One hysteresis band serves both ends: rearming needed exactly the
            # spread the disarm measured, so the boundary cannot ratchet the
            # error when the follow rate exceeds the hand rate.
            swing = min(HAND_ARM_GROWTH_RAD, 0.5 * band)
            self.err_hists[i].append((now, errs[i]))
            while len(self.err_hists[i]) > 1 \
                    and now - self.err_hists[i][0][0] > HAND_ARM_WINDOW_S:
                self.err_hists[i].popleft()
            if self.follow_dir[i] == 0:
                # Arming needs a swing of growth inside the window — a rate
                # threshold. A slow sag never reaches it; a constant error
                # gains nothing, so it can never drag the target either.
                win_lo = min(e for _t, e in self.err_hists[i])
                win_hi = max(e for _t, e in self.err_hists[i])
                if push > brk and errs[i] - win_lo > swing:
                    self.follow_dir[i] = 1
                    self.move_t[i], self.last_err[i] = now, errs[i]
                elif push < -brk and win_hi - errs[i] > swing:
                    self.follow_dir[i] = -1
                    self.move_t[i], self.last_err[i] = now, errs[i]
            else:
                # Release on |push| <= half breakaway, or when the error sits
                # literally still: a plateaued sag or residual torque would
                # otherwise walk the target while the arm tracks it. Any
                # change counts as alive, so steady pushes don't stutter.
                if abs(errs[i] - self.last_err[i]) > HAND_MOVE_RAD:
                    self.move_t[i], self.last_err[i] = now, errs[i]
                if abs(push) <= brk or now - self.move_t[i] > HAND_STALL_S:
                    self.follow_dir[i] = 0
            if self.follow_dir[i] == 0:
                continue
            v = min(max(abs(push) - brk, 0.) / HAND_DAMP[name], HAND_VMAX_RAD_S[name])
            delta = -v * dt if self.follow_dir[i] > 0 else v * dt
            if i == GRIPPER_INDEX:
                self.gtarget = min(max(self.gtarget + delta,
                                       GRIPPER_CLOSED_MARGIN_RAD), GRIPPER_OPEN_RAD)
            else:
                c, r = self.center[i], self.wall[i]
                self.target[i] = min(max(self.target[i] + delta, c - r), c + r)
        # Walls and tracking. Adjustable joints sit near the band while pushed,
        # so their trip is the band plus a margin; rigid joints keep TRACK_TOL.
        for i in range(7):
            name = _joint_name(i)
            if i == GRIPPER_INDEX:
                if self.gripper_fault or not self.gripper_on:
                    continue
                if meas[i] < GRIPPER_CLOSED_MARGIN_RAD - HAND_OVER_RAD \
                        or meas[i] > GRIPPER_OPEN_RAD + HAND_OVER_RAD:
                    self.gripper_fault = '夹爪实测超出保持范围'
                    continue
                thr = 3 * HAND_PUSH_NM[name] / GRIPPER_KP + HAND_TRIP_MARGIN_RAD
            else:
                if abs(meas[i] - self.center[i]) > self.wall[i] + HAND_OVER_RAD:
                    return f'{name} 实测超出保持范围'
                thr = (3 * HAND_PUSH_NM[name] / self.kps[i] + HAND_TRIP_MARGIN_RAD
                       if self._adjustable(i) else TRACK_TOL)
            if abs(errs[i]) > thr:
                if self.trip_since[i] is None:
                    self.trip_since[i] = now
                # Rigid joints trip instantly like the old flat check; pushed
                # joints get HAND_TRIP_S before it counts as a hold failure.
                persist = HAND_TRIP_S if self._adjustable(i) else 0.
                if now - self.trip_since[i] >= persist:
                    if i == GRIPPER_INDEX:
                        self.gripper_fault = '夹爪跟踪误差过大'
                    else:
                        return f'{name} 跟踪误差过大'
            else:
                self.trip_since[i] = None
        # Measured speed: faster than a hand follow is a fall, not a push.
        self.pos_hist.append((now, list(meas)))
        while len(self.pos_hist) > 1 and now - self.pos_hist[0][0] > HAND_SPEED_WINDOW_S:
            self.pos_hist.popleft()
        t0, q0 = self.pos_hist[0]
        if now - t0 >= HAND_SPEED_WINDOW_S / 2:
            for i in range(7):
                if i == GRIPPER_INDEX and (not self.gripper_on or self.gripper_fault):
                    continue
                name = _joint_name(i)
                lim = (GRIPPER_FALL_RAD_S if i == GRIPPER_INDEX else
                       HAND_FALL_J1_RAD_S if i == 0 else HAND_FALL_RAD_S)
                if abs(meas[i] - q0[i]) / (now - t0) > lim:
                    if i == GRIPPER_INDEX:
                        self.gripper_fault = '夹爪实测移动过快'
                    else:
                        return f'{name} 实测移动过快'
        # Hold-load estimate: once the arm sits untouched for a moment, absorb
        # the sag torque so the next push fights only the band. One update per
        # settle, sign-gated, decaying — a hand-held pause cannot run it away.
        if self.ff_pose is None or span(meas, self.ff_pose) > FF_DRIFT_RAD:
            self.ff_pose, self.ff_since, self.ff_armed = list(meas), now, True
        elif self.ff_armed and now - self.ff_since >= FF_SETTLE_S:
            self.ff_armed = False
            for i in range(7):
                name = _joint_name(i)
                lo_err = -FF_LEARN_RAD if name in FF_ANY_SIGN else 0.
                if lo_err < errs[i] < FF_LEARN_RAD:
                    lo_cap, cap = self._ff_cap(i)
                    # EMA toward kp*err — DECAY*bias + RATE*kp*err overshoots
                    # the sag 5x and leaves a residual that self-arms the
                    # follow on the real arm.
                    learned = self.bias[i] + FF_RATE * (self._kp(i) * errs[i] - self.bias[i])
                    self.bias[i] = min(max(learned, lo_cap), cap)
        return ''

    def step(self, now, positions, *, fault='', cameras_ok=True, stop=False, gripper_pos=None):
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
        # Hold-phase checks live in _hold_step (per-joint, push-aware); the
        # flat 2 deg tracking trip still guards every moving phase before it.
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
            # Require a settled position, not just the end of the reference trajectory.
            if span(positions, self.target) < SETTLE_TOL_RAD:
                if self.settle_start is None:
                    self.settle_start = now
                if now - self.settle_start >= SETTLE_S:
                    self.phase, self.phase_start = 'hold', now
            else:
                self.settle_start = None
                if now - self.phase_start > SETTLE_TIMEOUT_S:
                    self.pause('目标未稳定，拒绝手推保持', positions, now, gpos)
        elif self.phase == 'hold':
            if not self.hold_started:
                self.hold_started = True
                self.pos_hist.clear()
                self.trip_since = [None] * 7
                self.follow_dir = [0] * 7
                for h in self.err_hists:
                    h.clear()
                self.move_t = [0.] * 7
                self.last_err = [0.] * 7
                # Seed the hold-load estimate at entry: the settle phase
                # guarantees the arm was still, so today's sag error IS the
                # hold load (sign-gated and capped like the later updates).
                meas0 = self._meas(positions, gpos)
                errs0 = [t - m for t, m in zip(self._targets(), meas0)]
                self.bias = [min(max(self._kp(i) * errs0[i], self._ff_cap(i)[0]),
                                 self._ff_cap(i)[1]) for i in range(7)]
                self.ff_pose, self.ff_since, self.ff_armed = list(meas0), now, True
            fault = self._hold_step(now, self._meas(positions, gpos), dt)
            if fault:
                self.pause(fault, positions, now, gpos)
        # While paused, stiffness climbs back to full over RELOCK_S at the
        # frozen pose (a pause mid-ramp used to stay at partial stiffness).
        if self.phase == 'paused' and self.scale < 1.:
            self.scale = min(1., self.pause_scale
                             + (1. - self.pause_scale) * smooth((now - self.pause_start) / RELOCK_S))
        return Command(list(self.target), self.scale, self.phase, self.reason,
                       self.gtarget if self.gripper_on else None, self.gripper_fault)


@dataclass
class CameraStatus:
    healthy: bool
    stop_key: str | None = None
    detail: str = ''


def camera_status(path, process, now):
    if process.poll() is not None:
        return CameraStatus(False, detail='预览进程已退出')
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return CameraStatus(False, detail='相机心跳文件不可读')
    if not isinstance(d, dict):
        return CameraStatus(False, detail='相机心跳内容无效')
    stop_key = d.get('stop_key')
    if not isinstance(stop_key, str) or not stop_key:
        stop_key = None
    pairs = d.get('pairs')
    usable_pairs = (isinstance(pairs, (int, float)) and not isinstance(pairs, bool) and pairs >= 20)
    fresh = all(
        isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool)
        and math.isfinite(d[k]) and 0 <= now - d[k] <= CAMERA_STALE_S
        for k in ('updated', 'global_frame', 'rgb_depth_frame'))
    return CameraStatus(bool(usable_pairs and fresh and not d.get('global_error')),
                        stop_key=stop_key)


@contextmanager
def cameras(python, script='rs_three_view.py'):
    # The preview must speak the health-file protocol. rs_three_view and
    # rs_object_view both do; anything else is rejected before motors start.
    script_path = (ROOT / 'scripts' / script).resolve()
    if script_path.parent != (ROOT / 'scripts').resolve() \
            or not script_path.is_file():
        raise RuntimeError(f'预览脚本不可用: {script}')
    with tempfile.TemporaryDirectory(prefix='rs-prepare-') as tmp:
        status = Path(tmp) / 'camera-health.json'
        proc = subprocess.Popen([python, '-u', str(script_path),
                                 '--health-file', str(status)],
                                start_new_session=True)
        try:
            print('等待三路相机就绪…', flush=True)
            until = time.monotonic() + CAMERA_READY_S
            while not camera_status(status, proc, time.monotonic()).healthy:
                if proc.poll() is not None or time.monotonic() > until:
                    raise RuntimeError('三路相机没有全部就绪；未接入电机。先关闭重复预览并检查 USB。')
                time.sleep(.1)
            yield lambda: camera_status(status, proc, time.monotonic())
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3)


def conflicting_controllers():
    # The lock covers this tool; also refuse obvious competing legacy controllers.
    result = subprocess.run(['ps', '-eo', 'pid=,args='], capture_output=True, text=True, check=True)
    return [line[:200] for line in result.stdout.splitlines()
            if any(x in line for x in ('rs_bringup.py', 'driver.launch.py', 'reBotArmController',
                                       'rebotarm_controller.py'))
            and not any(x in line for x in ('rg ', 'grep '))]


def _console_line():
    """One terminal line, or None. '' means EOF: the console is gone for good."""
    if not sys.stdin.isatty():
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return None
    return sys.stdin.readline()


def _sequence(motor) -> int:
    snap = motor.get_state_snapshot()
    return -1 if snap is None else snap.feedback_sequence


def read_feedback(motors, seen, received, positions, now):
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
            problems.append(f'{name} 反馈读取失败: {exc}')
    return '; '.join(problems)


def precheck_feedback(motors, measured):
    """Before any stiffness: fresh MIT frames must agree with the parameter reads,
    and report no fault and a sane temperature."""
    start = [_sequence(m) for _, m in motors]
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
        if not math.isfinite(age) or age < 0 or age > STALE_S:
            problems.append(f'{name} 反馈不新鲜')
    if problems:
        raise RuntimeError('[prepare] ' + '; '.join(problems) + '；臂仍在支撑位，刚度未建立')
    return [s.state.pos for s in fresh]


def fade(control, motors, gains, gripper=None):
    """Bleed the command scale to zero at the frozen target before disabling."""
    if control is None:
        return
    scale, target, gtarget = control.scale, list(control.target), control.gtarget
    steps = max(1, round(FADE_S / TICK_S))
    for k in range(steps + 1):
        f = 1 - smooth(k / steps)
        for i, ((_, m), (kp, kd)) in enumerate(zip(motors, gains)):
            try:
                m.send_mit(target[i], 0., kp * scale * f, kd * scale * f, 0.)
            except Exception:
                pass
        if gripper is not None and gtarget is not None:
            try:
                gripper.send_mit(gtarget, 0., GRIPPER_KP * scale * f,
                                 GRIPPER_KD * scale * f, 0.)
            except Exception:
                pass
        time.sleep(TICK_S)


def parse_hand_adjust(text):
    """--hand-adjust: 'base' (only joint1, the default), 'all', or a comma list
    like 'j1,j4,j5' / 'joint1,joint4'. Returns a set of joint names."""
    text = (text or 'base').strip().lower()
    if text == 'base':
        return {'joint1'}
    if text == 'all':
        return set(JOINTS)
    names = set()
    for part in text.split(','):
        part = part.strip()
        if not part:
            continue
        name = part if part in JOINTS else f'joint{part.removeprefix("j")}'
        if name not in JOINTS:
            raise ValueError(f'--hand-adjust 关节名无效: {part!r}（可用 base|all|j1..j6）')
        names.add(name)
    if not names:
        raise ValueError('--hand-adjust 列表为空（可用 base|all|j1..j6）')
    return names


def gripper_problem(snap, now, received):
    """Same checks read_feedback applies to arm joints, for the gripper."""
    st, age = snap.state, snap.feedback_age_s
    if not math.isfinite(st.pos) or abs(st.pos) > POSITION_LIMIT_RAD:
        return '夹爪反馈角度无效'
    if not math.isfinite(age) or age < 0 or age > STALE_S:
        return '夹爪反馈超时'
    if st.status_code != 0:
        return f'夹爪故障 0x{st.status_code:X}'
    if not math.isfinite(st.t_mos) or st.t_mos >= TEMP_C:
        return '夹爪温度异常'
    if now - received > STALE_S:
        return '夹爪没有新反馈'
    return None


def run_motors(args, rest, points, camera_state):
    import rs_bringup as legacy
    from motorbridge import Mode

    controller, motors = legacy._open_arm(args.channel, 0xFD, [legacy._lookup(n) for n in JOINTS])
    adjust = parse_hand_adjust(getattr(args, 'hand_adjust', 'base'))
    gripper = None
    if getattr(args, 'hand_gripper', False):
        try:
            _gid, _gmodel, _gname = legacy._lookup('gripper')
            gripper = controller.add_robstride_motor(_gid, 0xFD, _gmodel)
        except Exception as exc:
            print(f'夹爪接入失败（{exc}）；不带夹爪继续。', flush=True)
            gripper = None
    attempted = []
    gains = []
    released = False
    control = None
    stop = {'requested': False}
    handlers = {}
    try:
        current = legacy._read_raw_positions(motors, 0xFD, 500)
        print('当前角度：', legacy._deg_line(current), flush=True)
        route, slow_legs, join = plan_route(current, rest, points, args.allow_any_start)
        if len(route) == 1:
            print('已在抓取初始位：就地保持，不走路径。', flush=True)
        elif join == 0:
            print('从静止位出发：沿全部示教点到抓取位。', flush=True)
        elif slow_legs:
            print(f'注意：当前不在示教路径上，先以 1 度/秒并入示教点 {join + 1}——'
                  '这一段没示教过也没验证过。盯紧画面，手扶支撑，随时 Enter。'
                  '之后沿示教路径到抓取位。', flush=True)
        else:
            print(f'在示教点 {join + 1} 附近：并入后沿示教路径到抓取位。', flush=True)
        adjust_names = '、'.join(sorted(adjust))
        print(f'确认：独立支撑已承重；全程路径无遮挡；三路画面正常；'
              f'到位后可手推关节 {adjust_names}；'
              + ('夹爪保持实测位置可手推。' if gripper is not None else '夹爪不使能。'),
              flush=True)
        print('键盘焦点说明：Enter/Ctrl+C 只在当前有焦点的窗口生效（终端或相机画面），触发同一个软件停止。', flush=True)
        if getattr(args, 'yes', False):
            print('--yes: 已用命令行参数确认，直接使能（Enter 随时停止）',
                  flush=True)
        else:
            try:
                answer = input('输入 START 使能，其他任何输入取消 > ')
            except (EOFError, KeyboardInterrupt):
                print('已取消；未使能', flush=True)
                return
            if answer.strip() != 'START':
                print('已取消；未使能', flush=True)
                return
        if not camera_state().healthy:
            raise RuntimeError('相机不再就绪；未使能')
        current = legacy._read_raw_positions(motors, 0xFD, 500)
        plan_route(current, rest, points, args.allow_any_start)
        for _, m in motors:
            m.ensure_mode(Mode.MIT, 1000)
        current = legacy._read_raw_positions(motors, 0xFD, 500)
        plan_route(current, rest, points, args.allow_any_start)
        if not camera_state().healthy:
            raise RuntimeError('相机不再就绪；未使能')
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, lambda *_: stop.update(requested=True))
        # Clear any old setpoint at the measured pose BEFORE enabling.
        for (_, m), q in zip(motors, current):
            m.send_mit(q, 0., 0., 0., 0.)
        for name, m in motors:
            attempted.append((name, m))
            m.enable()
        if gripper is not None:
            try:
                gq = legacy._read_raw_positions([('gripper', gripper)], 0xFD, 500)[0]
                gripper.ensure_mode(Mode.MIT, 1000)
                gripper.send_mit(gq, 0., 0., 0., 0.)
                gripper.enable()
                attempted.append(('gripper', gripper))
            except Exception as exc:
                print(f'夹爪使能失败（{exc}）；夹爪失能，臂继续。', flush=True)
                try:
                    gripper.disable()
                except Exception:
                    pass
                gripper = None
        if stop['requested']:
            return
        # Hold gains from config/rebotarm_rs.yaml, not the 400 kp travel gain:
        # at the 2 deg tracking trip the bounded push is ~5 Nm, not ~14 Nm.
        gains = [legacy.POSE_GAINS[n][1:] for n in JOINTS]
        current = precheck_feedback(motors, current)
        route, slow_legs, _ = plan_route(current, rest, points, args.allow_any_start)
        now = time.monotonic()
        control = Preparation(route, math.radians(args.speed), math.radians(args.base_range), now,
                              slow_legs, kps=[kp for kp, _ in gains], adjust=adjust,
                              gripper=gripper is not None)
        positions = list(current)
        seen = [_sequence(m) for _, m in motors]
        received = [now] * 6
        greceived = now
        gseen = -1
        gripper_ok = gripper is not None
        console_eof = False
        command_failure = ''
        previous_phase = ''
        print('已使能。Enter/Ctrl+C（任一焦点窗口）→ 锁存停止并保持：不恢复、不回落、不回零。', flush=True)
        print('这是软件停止，不是硬件急停；失能或失控后由独立支撑承重。', flush=True)
        print(f'到位并稳定后可手推：{adjust_names}（起推阈值 + 限速跟随，松手即停）；'
              '其余关节刚性保持；超出保持范围就地锁定停止。', flush=True)
        print('支撑接管负载后输入 RELEASE_SUPPORTED → 松开刚度并失能。', flush=True)
        while True:
            now = time.monotonic()
            line = _console_line()
            if line == '':
                if not console_eof:
                    console_eof = True
                    print('[prepare] 终端输入结束：停止已锁存（输入不再可用）', flush=True)
            elif line is not None:
                if line.strip() == 'RELEASE_SUPPORTED':
                    released = True
                    break
                stop['requested'] = True  # Enter and any other input latch the same stop.
            cam = camera_state()
            gpos = None
            if gripper is not None and gripper_ok:
                gprob = None
                try:
                    gsnap = gripper.get_state_snapshot()
                except Exception as exc:
                    gsnap, gprob = None, f'夹爪反馈读取失败: {exc}'
                if gsnap is None:
                    if now - greceived > STALE_S:
                        gprob = '夹爪没有新反馈'
                else:
                    gprob = gripper_problem(gsnap, now, greceived)
                    if gprob is None and gsnap.feedback_sequence > gseen:
                        gseen, greceived = gsnap.feedback_sequence, now
                        gpos = gsnap.state.pos
                if gprob:
                    gripper_ok = False
                    print(f'[prepare] {gprob}；夹爪失能，臂继续保持。', flush=True)
                    try:
                        gripper.disable()
                    except Exception:
                        pass
            fault = read_feedback(motors, seen, received, positions, now) or command_failure
            stop_now = stop['requested'] or console_eof or bool(cam.stop_key)
            stop['requested'] = False
            cmd = control.step(now, positions, fault=fault, cameras_ok=cam.healthy,
                               stop=stop_now, gripper_pos=gpos)
            for i, ((name, m), (kp, kd)) in enumerate(zip(motors, gains)):
                kd_send = HAND_KD[name] if cmd.phase == 'hold' and name in adjust else kd
                try:
                    m.send_mit(cmd.target[i], 0., kp * cmd.scale, kd_send * cmd.scale, 0.)
                except Exception as exc:
                    if not command_failure:
                        command_failure = f'{name} 指令发送失败: {exc}'
            if gripper is not None and gripper_ok:
                if cmd.gripper_fault:
                    gripper_ok = False
                    print(f'[prepare] {cmd.gripper_fault}；夹爪失能，臂继续保持。', flush=True)
                    try:
                        gripper.disable()
                    except Exception:
                        pass
                elif cmd.gripper is not None:
                    try:
                        gripper.send_mit(cmd.gripper, 0., GRIPPER_KP * cmd.scale,
                                         GRIPPER_KD * cmd.scale, 0.)
                    except Exception:
                        gripper_ok = False
                        print('[prepare] 夹爪指令发送失败；夹爪失能，臂继续保持。', flush=True)
                        try:
                            gripper.disable()
                        except Exception:
                            pass
            if cmd.phase != previous_phase:
                previous_phase = cmd.phase
                if cmd.phase == 'paused':
                    print(f'[prepare] 已锁存停止：{cmd.reason}'
                          + (f'（相机窗口 {cam.stop_key}）' if cam.stop_key else ''), flush=True)
                    print('[prepare] 保持当前实测位置，不恢复也不回落；故障时保持无法保证。'
                          '支撑承重后输入 RELEASE_SUPPORTED 失能。', flush=True)
                elif cmd.phase == 'hold':
                    print(f'[prepare] 到位并保持：可手推 {adjust_names}'
                          + ('及夹爪' if gripper is not None else '')
                          + '，松手即停。', flush=True)
                else:
                    print(f'[prepare] {cmd.phase}', flush=True)
            time.sleep(TICK_S)
    finally:
        # An explicit supported release fades then disables. A startup abort
        # also disables: the arm never left the supported rest pose. Any other
        # exit leaves the last commands alone — hardware watchdogs may STILL
        # cut torque, so the independent support must carry the arm.
        if released:
            print('支撑已接管：正在松开刚度…', flush=True)
            fade(control, motors, gains, gripper if gripper_ok else None)
        if released or control is None:
            for name, m in attempted:
                try:
                    m.disable()
                except Exception as exc:
                    print(f'{name} 失能未确认: {exc}', flush=True)
            if released:
                print('已失能：没有自动回落；支撑继续承重。', flush=True)
        elif attempted:
            print('控制进程异常退出：无法保证继续保持，独立支撑必须承重。没有自动回落。', flush=True)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        legacy._close_many(controller, motors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--path', type=Path, default=ROOT / 'config/rs_lift_path.json')
    ap.add_argument('--allow-motion', action='store_true')
    ap.add_argument('--supported', action='store_true', help='independent support is in place')
    ap.add_argument('--yes', action='store_true',
                    help='跳过 START 交互确认（--allow-motion --supported '
                         '--yes 即确认；Enter 停止语义不变）')
    ap.add_argument('--channel', default='can0')
    ap.add_argument('--speed', type=float, default=3.,
                    help='peak reference speed, 0 < deg/s <= %.0f' % SPEED_LIMIT_DEG_S)
    ap.add_argument('--base-range', type=float, default=15.,
                    help='manual yaw range either side, <= %.0f degrees' % BASE_LIMIT_DEG)
    ap.add_argument('--camera-python', default='/home/knox/miniforge3/envs/rebot/bin/python')
    ap.add_argument('--camera-script', default='rs_three_view.py',
                    help='scripts/ 下讲 health-file 协议的预览脚本：'
                         'rs_three_view.py（原始三路）或 '
                         'rs_object_view.py（对象分割视图）')
    ap.add_argument('--allow-any-start', action='store_true',
                    help='start from any pose: merge onto the nearest taught point at '
                         '1 deg/s through unverified space, then follow the path')
    ap.add_argument('--hand-adjust', default='base', metavar='SPEC',
                    help='保持阶段可手推关节：base（仅 j1，默认）、all（1~6）、'
                         '或逗号列表如 j1,j4,j5')
    ap.add_argument('--hand-gripper', action='store_true',
                    help='保持阶段使能夹爪并允许手推；默认不使能夹爪')
    args = ap.parse_args()
    if not math.isfinite(args.speed) or not 0 < args.speed <= SPEED_LIMIT_DEG_S:
        ap.error('speed must be within (0, %.0f] deg/s' % SPEED_LIMIT_DEG_S)
    if not math.isfinite(args.base_range) or not 0 < args.base_range <= BASE_LIMIT_DEG:
        ap.error('base-range must be within (0, %.0f] degrees' % BASE_LIMIT_DEG)
    try:
        parse_hand_adjust(args.hand_adjust)
    except ValueError as exc:
        ap.error(str(exc))
    rest, points = load_path(args.path)
    seconds = sum(segment_duration(a, b, math.radians(args.speed))
                  for a, b in zip([rest] + points, points))
    print('轨迹文件：', args.path)
    print('抓取初始角度（度）：', dict(zip(JOINTS, [round(math.degrees(x), 2) for x in points[-1]])))
    print(f'{len(points)} 个示教点；参考轨迹约 {seconds:.0f} 秒；峰值 {args.speed} 度/秒。')
    print('注意：该路径是候选路径，终点是否适合当前抓取位、相机安装后间隙是否足够，尚未在实机验证。')
    if not args.allow_motion:
        print('离线预览完成：没有打开 CAN，没有使能电机，也没有打开相机。')
        return 0
    if not args.supported or not sys.stdin.isatty():
        ap.error('运动需要 --supported 和交互终端；没有使能电机')
    conflicts = conflicting_controllers()
    if conflicts:
        raise RuntimeError('检测到其他机械臂控制程序，请先检查其状态：\n' + '\n'.join(conflicts))
    # Linux-only owner lock. It cannot stop other tools that ignore the lock.
    with open('/tmp/rebotrs-prepare.lock', 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有准备程序运行') from None
        with cameras(args.camera_python, args.camera_script) as camera_state:
            run_motors(args, rest, points, camera_state)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        raise SystemExit('已取消') from None
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from None
