"""Reproducible IK benchmark. Offline only — no hardware anywhere.

Run:
    /home/knox/miniforge3/envs/rebot-ros/bin/python scripts/bench_ik.py

Categories, per spec: zero-move queries (target == seed pose), near targets,
far targets with multi-seed, and deliberately failing targets. Timing is
reported for IK-only and IK+collision-check, as n / median / p95 / max.
Failures stay in the stats — they are not dropped.
"""
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
# staging layout: package at repo root; project layout: scripts/rs_kinematics.
for _p in (_HERE, _HERE.parent):
    if (_p / 'rs_kinematics').is_dir():
        sys.path.insert(0, str(_p))
        break

from rs_kinematics import (CollisionModel, PoseTarget, RobotModel, Scene,
                           fk, solve_ik)
from rs_kinematics.solve import _residuals

D = math.radians
ROBOT = RobotModel()
CM = CollisionModel(ROBOT)
SCENE = Scene.tabletop(-0.075)
SEED_POSES = {
    'folded': [0.0] * 6,
    'home': [D(v) for v in (85.7, 27, 42.9, -65.3, 1.4, -0.4)],
    'mid': [D(v) for v in (20, 45, 60, -20, 10, 30)],
}


def percentile(vals, p):
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100
    f = int(k)
    return vals[f] + (vals[min(f + 1, len(vals) - 1)] - vals[f]) * (k - f)


def bench(name, jobs):
    """jobs: iterable of (target, seed, extra_seeds, expect_success)."""
    ik_ms, tot_ms, res_p, res_r = [], [], [], []
    ok = fail = 0
    fail_reasons = {}
    for target, seed, es, expect_ok in jobs:
        t0 = time.monotonic()
        r = solve_ik(ROBOT, target, seed, extra_seeds=es)
        t1 = time.monotonic()
        rep = CM.check(r.q_solution, SCENE) if r.q_solution else None
        t2 = time.monotonic()
        ik_ms.append((t1 - t0) * 1000)
        tot_ms.append((t2 - t0) * 1000)
        if r.success:
            ok += 1
            ep, er = _residuals(ROBOT, r.q_solution, target)
            res_p.append(ep * 1000)
            res_r.append(math.degrees(er or 0))
            assert expect_ok, f'{name}: unexpected success on failure-case'
        else:
            fail += 1
            key = r.failure.split('（')[0][:24]
            fail_reasons[key] = fail_reasons.get(key, 0) + 1
    n = len(ik_ms)
    print(f'\n== {name}  n={n}  solved={ok} failed={fail}')
    print(f'   IK only      : med={statistics.median(ik_ms):6.1f}ms '
          f'p95={percentile(ik_ms, 95):6.1f}ms max={max(ik_ms):7.1f}ms')
    print(f'   IK+collision : med={statistics.median(tot_ms):6.1f}ms '
          f'p95={percentile(tot_ms, 95):6.1f}ms max={max(tot_ms):7.1f}ms')
    if res_p:
        print(f'   residuals    : med={statistics.median(res_p):.3f}mm '
              f'p95={percentile(res_p, 95):.3f}mm max={max(res_p):.3f}mm / '
              f'{max(res_r):.3f}deg')
    if fail_reasons:
        print(f'   fail reasons : {fail_reasons}')


def main():
    rng = np.random.default_rng(20261101)

    # 1) zero-move: target = FK(seed)
    jobs = [(PoseTarget(fk(ROBOT, q)), q, 0, True)
            for q in SEED_POSES.values() for _ in range(8)]
    bench('zero-move (target == seed pose)', jobs)

    # 2) near targets: FK(q+eps), seed = q
    jobs = []
    for q in SEED_POSES.values():
        for _ in range(10):
            tq = ROBOT.clamp(np.asarray(q) + rng.uniform(-0.08, 0.08, 6))
            jobs.append((PoseTarget(fk(ROBOT, tq)), q, 0, True))
    bench('near targets (±5deg model)', jobs)

    # 3) far targets + multi-seed: random legal pose, seed = folded
    jobs = []
    for _ in range(24):
        tq = np.array([rng.uniform(l, u) for l, u in
                       zip(ROBOT.lower, ROBOT.upper)])
        jobs.append((PoseTarget(fk(ROBOT, tq)), SEED_POSES['folded'], 3, True))
    bench('far targets + multi-seed', jobs)

    # 4) failure cases: unreachable position; bad-geometry handled upstream
    jobs = []
    for i in range(8):
        T = np.eye(4)
        T[:3, 3] = [1.5 + 0.1 * i, 0, 0.4]
        jobs.append((PoseTarget(T), SEED_POSES['folded'], 2, False))
    bench('failing targets (out of reach)', jobs)

    # 5) multi-candidate IK: every seed shares ONE budget, all attempts kept
    from rs_kinematics.grasp import (ApproachSpec, GraspPolicy,
                                    evaluate_grasp)
    from rs_kinematics.solve import solve_ik_candidates
    cand_ms, conv_n, cand_n = [], [], []
    for _ in range(24):
        tq = np.array([rng.uniform(l, u) for l, u in
                       zip(ROBOT.lower, ROBOT.upper)])
        target = PoseTarget(fk(ROBOT, tq))
        t0 = time.monotonic()
        s = solve_ik_candidates(ROBOT, target, SEED_POSES['folded'],
                                extra_seeds=3)
        cand_ms.append((time.monotonic() - t0) * 1000)
        conv_n.append(sum(c.converged for c in s.candidates))
        cand_n.append(len(s.candidates))
    n = len(cand_ms)
    print(f'\n== solve_ik_candidates  n={n}')
    print(f'   wall/call : med={statistics.median(cand_ms):6.1f}ms '
          f'p95={percentile(cand_ms, 95):6.1f}ms '
          f'max={max(cand_ms):7.1f}ms')
    print(f'   per call  : med converged={statistics.median(conv_n):.0f} '
          f'of {max(cand_n)} attempts '
          f'(converge ratio={sum(conv_n) / sum(cand_n):.2f})')

    # 6) full grasp pipeline: approach -> IK candidates -> route -> ranking.
    # Approach axis = the random pose's own tool-x (this gripper's real
    # approach direction), so targets are nearby-reachable by construction.
    grasp_ms, ok_n, all_n, chosen_n = [], [], [], 0
    for _ in range(16):
        tq = np.array([rng.uniform(l, u) for l, u in
                       zip(ROBOT.lower, ROBOT.upper)])
        T = fk(ROBOT, tq)
        spec = ApproachSpec('along-toolx', tuple(T[:3, 0]), 0.04, 0.03,
                            (0.0,), tool_axis='x')
        t0 = time.monotonic()
        plan = evaluate_grasp(ROBOT, T[:3, 3], [spec], SEED_POSES['folded'],
                              scene=SCENE, collision_model=CM,
                              policy=GraspPolicy(), lock_j1=False,
                              mode='pos_axis')
        grasp_ms.append((time.monotonic() - t0) * 1000)
        ok_n.append(sum(c.policy_pass for c in plan.candidates))
        all_n.append(len(plan.candidates))
        chosen_n += plan.chosen >= 0
    n = len(grasp_ms)
    print(f'\n== evaluate_grasp (tool-x approach on FK targets)  n={n}')
    print(f'   wall/call : med={statistics.median(grasp_ms):6.1f}ms '
          f'p95={percentile(grasp_ms, 95):6.1f}ms '
          f'max={max(grasp_ms):7.1f}ms')
    print(f'   selected  : {sum(ok_n)}/{sum(all_n)} candidates '
          f'({sum(ok_n) / max(1, sum(all_n)):.0%} policy pass; '
          f'chosen in {chosen_n}/{n} plans — NONE executable under '
          f'partial coverage, by design)')

    print('\nnotes: fixed numpy seed 20261101; includes failed solves in timing;'
          ' collision status is partial while camera bracket is unmodelled.')


if __name__ == '__main__':
    main()
