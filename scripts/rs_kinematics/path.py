"""Offline path feasibility sampling between two configurations.

Adaptive bisection: a segment is split until either it is clean at
resolution or the violating span is localised below `min_seg`. This is a
DISCRETE sampling check — a clean report is not a continuous-collision
guarantee, and the gap between samples is reported in the result. Joint-space
linear interpolation is NOT assumed safe; that is exactly what this checks.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .collision import CollisionModel, Scene
from .model import RobotModel

DEFAULT_MAX_STEP_RAD = math.radians(2.0)
DEFAULT_MIN_SEG_RAD = math.radians(0.1)
MAX_DEPTH = 16


@dataclass
class PathViolation:
    t0: float
    t1: float
    q_mid: list
    kind: str          # 'limits' | 'self_collision' | 'scene_collision'
    detail: str


@dataclass
class PathCheckResult:
    status: str                     # 'fail' | 'partial' | 'not_checked'
    method: str = 'adaptive discrete sampling — NOT a continuous-collision guarantee'
    checked_points: int = 0
    max_sample_gap_rad: float = 0.0
    violations: list = field(default_factory=list)
    coverage: str = 'partial'
    missing_geometry: tuple = ()
    note: str = ''


def check_path(robot: RobotModel, q_start, q_goal,
               scene: Scene | None = None,
               collision_model: CollisionModel | None = None,
               max_step_rad=DEFAULT_MAX_STEP_RAD,
               min_seg_rad=DEFAULT_MIN_SEG_RAD,
               max_violations=32,
               max_time_s=None) -> PathCheckResult:
    q0 = np.asarray(q_start, float)
    q1 = np.asarray(q_goal, float)
    if q0.shape != (6,) or q1.shape != (6,) or \
            not np.all(np.isfinite(q0)) or not np.all(np.isfinite(q1)):
        return PathCheckResult(status='fail',
                               note='endpoints must be 6 finite numbers')
    res = PathCheckResult(status='partial',
                          missing_geometry=(
                              collision_model.missing_geometry
                              if collision_model else ('no collision model',)))
    if collision_model is None:
        res.status = 'not_checked'
        res.note = 'no collision model — nothing checked'
        return res
    if scene is None:
        res.note = 'no scene provided — path check covers self-collision only'
    deadline = None if max_time_s is None \
        else time.monotonic() + float(max_time_s)
    timed_out = False

    def probe(q):
        res.checked_points += 1
        for i in range(6):
            if q[i] < robot.lower[i] or q[i] > robot.upper[i]:
                return 'limits', f'joint{i + 1} outside limits'
        rep = collision_model.check(q, scene)
        if rep.self_check == 'fail':
            return 'self_collision', rep.detail
        if rep.scene_check == 'fail':
            return 'scene_collision', rep.detail
        return None

    res.coverage = 'partial'  # ceiling while camera bracket is unmodelled
    max_gap = 0.0

    def recurse(t0, t1, qa, qb, depth):
        nonlocal max_gap, timed_out
        if len(res.violations) >= max_violations:
            return
        if deadline is not None and time.monotonic() > deadline:
            timed_out = True
            return
        span = float(np.max(np.abs(qb - qa)))
        tm = 0.5 * (t0 + t1)
        qm = 0.5 * (qa + qb)
        bad = probe(qm)
        if bad is None:
            if span <= max_step_rad or depth >= MAX_DEPTH:
                max_gap = max(max_gap, span / 2.0)
                return
        elif span <= min_seg_rad or depth >= MAX_DEPTH:
            res.violations.append(PathViolation(
                t0, t1, [float(v) for v in qm], bad[0], bad[1]))
            return
        recurse(t0, tm, qa, qm, depth + 1)
        recurse(tm, t1, qm, qb, depth + 1)

    # endpoints always probed
    for q in (q0, q1):
        bad = probe(q)
        if bad is not None:
            res.violations.append(PathViolation(
                0.0 if q is q0 else 1.0, 0.0 if q is q0 else 1.0,
                [float(v) for v in q], bad[0], f'endpoint: {bad[1]}'))
    recurse(0.0, 1.0, q0, q1, 0)
    res.max_sample_gap_rad = max_gap
    # merge contiguous violating t-ranges of the same kind into single entries
    merged = []
    for v in sorted(res.violations, key=lambda v: v.t0):
        if merged and merged[-1].kind == v.kind and \
                v.t0 - merged[-1].t1 < 1e-6:
            merged[-1].t1 = v.t1
            merged[-1].detail += f' | {v.detail}'
        else:
            merged.append(PathViolation(v.t0, v.t1, v.q_mid, v.kind, v.detail))
    res.violations = merged
    if timed_out:
        # Sampling stopped early — an INCOMPLETE check can never pass.
        res.coverage = 'timeout'
        res.note = (f'sampling budget exhausted at {res.checked_points} '
                    'points — incomplete check, NOT a pass; ' + res.note)
    if res.violations:
        res.status = 'fail'
        res.note = (f'{len(res.violations)} violating segment(s) found '
                    f'(sampling is discrete, nearby unmodelled contacts may '
                    f'remain; {res.note})')
    else:
        res.note = (f'no violation in {res.checked_points} samples '
                    f'(max gap {math.degrees(max_gap):.2f}deg/joint; discrete '
                    f'check, not a continuous guarantee; {res.note})')
    return res
