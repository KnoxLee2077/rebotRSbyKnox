"""Offline grasp-candidate planning: approach poses -> IK candidates ->
route check -> ranked plans.

Layers of truth, never merged:
  converged   — the IK math reached the target within tolerance;
  policy_pass — converged AND passes the auditable offline policy
                (limits, lock, detected collision-free route, not
                near-singular);
  executable  — policy_pass AND complete verification coverage. With the
                camera bracket unmodelled this is unreachable on purpose —
                'partial' coverage is never upgraded to 'safe'.

IK success is never permission to move hardware. Results carry a
state_key bound to the seed (+ optional timestamp): a manually moved
joint1, a changed seed, or a different route makes them stale.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .collision import CollisionModel, Scene
from .handeye import t_base_camera
from .model import BASE_FRAME, TCP_FRAME, RobotModel
from .path import PathCheckResult, check_path
from .solve import (PoseTarget, SINGULAR_EPS, TASK_DIMS,
                    TASK_POS_SCALE_M, solve_ik_candidates, task_jacobian)

D2R = math.radians


# -------------------------------------------------------------- approaches --

@dataclass(frozen=True)
class ApproachSpec:
    """One explicit approach recipe. `direction` (base_link) is where the
    approach axis points. `tool_axis` says WHICH TCP frame column carries
    the approach: 'z' is the usual convention; this arm's gripper
    approaches along TCP x (at the real grasp pose tool-x points
    down-forward), so presets use 'x'. Poses sit ON the axis: pregrasp
    `pregrasp_offset_m` behind the point, grasp-view at `view_offset_m`.
    `rolls_deg` spins about the approach axis — each roll is a DIFFERENT
    full-pose target (never a pos_axis rerun over a freed dof)."""
    label: str
    direction: tuple
    pregrasp_offset_m: float = 0.10
    view_offset_m: float = 0.04
    rolls_deg: tuple = (0.0,)
    tool_axis: str = 'x'           # 'x' | 'y' | 'z' — TCP column aligned
                                   # with `direction`


APPROACH_PRESETS = {
    # Tool-axis convention of this gripper: approach along TCP x.
    'top':    ApproachSpec('top', (0.0, 0.0, -1.0), tool_axis='x'),
    'side-x': ApproachSpec('side-x', (1.0, 0.0, 0.0), tool_axis='x'),
    'side-y': ApproachSpec('side-y', (0.0, 1.0, 0.0), tool_axis='x'),
    'tilt-x30': ApproachSpec('tilt-x30',
                             (math.sin(D2R(30)), 0.0, -math.cos(D2R(30))),
                             tool_axis='x'),
    # tool-z variants exist for completeness/other end effectors
    'top-z':   ApproachSpec('top-z', (0.0, 0.0, -1.0), tool_axis='z'),
    'fwd-z':   ApproachSpec('fwd-z', (1.0, 0.0, 0.0), tool_axis='z'),
}


def _unit(v, name='direction'):
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or \
            np.linalg.norm(a) < 1e-9:
        raise ValueError(f'{name} must be a finite non-zero 3-vector')
    return a / np.linalg.norm(a)


def _frame_from_axis(d_hat, roll_rad, tool_axis='x'):
    """R with the `tool_axis` column = d_hat, spun by roll about it.
    Orthonormal basis {u, v, d}: u prefers the horizontal plane (jaw opens
    sideways when roll=0), v completes the frame. Roll rotates u/v about d.
    Column order per tool_axis: 'x' -> [d, u, v] (approach along TCP x,
    u~jaw axis), 'y' -> [v, d, u], 'z' -> [u, v, d]."""
    d = np.asarray(d_hat, float)
    refs = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    for r in refs:
        if abs(float(np.dot(d, r))) < 0.94:
            u = np.cross(r, d)
            u /= np.linalg.norm(u)
            break
    else:
        raise ValueError('degenerate axis')
    v = np.cross(d, u)
    c, s = math.cos(roll_rad), math.sin(roll_rad)
    u2 = c * u + s * v
    v2 = np.cross(d, u2)                     # keeps right-handedness
    if tool_axis == 'z':
        return np.column_stack([u2, v2, d])
    if tool_axis == 'y':
        return np.column_stack([v2, d, u2])
    if tool_axis == 'x':
        return np.column_stack([d, u2, v2])
    raise ValueError(f"tool_axis must be 'x'|'y'|'z', got {tool_axis!r}")


def _point(v, name='target point'):
    a = np.asarray(v, float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be a finite 3-vector')
    return a


def approach_poses(point_m, spec: ApproachSpec):
    """[(roll_deg, T_pre, T_view)] — full SE(3) targets, distinct per roll."""
    p = _point(point_m)
    d = _unit(spec.direction)
    out = []
    for roll in spec.rolls_deg:
        R = _frame_from_axis(d, D2R(float(roll)), spec.tool_axis)
        T_view = np.eye(4)
        T_view[:3, :3] = R
        T_view[:3, 3] = p - float(spec.view_offset_m) * d
        T_pre = T_view.copy()
        T_pre[:3, 3] = p - float(spec.pregrasp_offset_m) * d
        out.append((float(roll), T_pre, T_view))
    return out


# ----------------------------------------------------------------- policy --

@dataclass
class GraspPolicy:
    """Auditable offline selection policy. Thresholds reject; weights rank.
    A near-singular threshold is a reviewable policy choice — it is NOT a
    claim that any measured hardware behaviour is explained."""
    # hard gates
    sv_eps_pos: float = SINGULAR_EPS    # position-block min sigma (m/rad)
    sv_eps_rot: float = SINGULAR_EPS    # orientation-block min sigma
    task_sv_eps: float = SINGULAR_EPS   # scaled combined-task sigma -> rank
    path_sv_eps: float = SINGULAR_EPS   # min scaled-task sigma along route
    pos_scale_m: float = TASK_POS_SCALE_M  # unit convention for combined J
    reject_near_singular: bool = True
    reject_rank_deficient: bool = True  # task_rank < task_dim -> reject:
                                        # the task is not fully controllable
    # normalised score weights — all components bounded ~[0,1], lower better
    w_dmax: float = 1.0       # max|dq| vs seed / pi
    w_dsum: float = 0.3       # sum|dq| / (6*pi)
    w_path: float = 0.5       # joint route length / (6*pi)
    w_margin: float = 0.5     # 1 - min joint-limit margin along route
    w_singular: float = 1.0   # 1 - worst_sigma/sv_ref, clipped [0,1]
    sv_ref: float = 0.15      # sigma at/above which conditioning is 'easy'
    # budgets
    ik_budget_s: float = 0.8
    path_budget_s: float = 1.5
    path_samples: int = 9           # conditioning samples per route segment
    max_combos: int = 16            # pre x view combinations evaluated per
                                  # pose, nearest-first ordering


# ----------------------------------------------------------------- route --

@dataclass
class RouteCheck:
    """What the evaluated route seed->pre->view found. Valid ONLY for these
    waypoints with joint-space linear interpolation — a different executor
    path (e.g. the legacy lift's segmented route) is UNCHECKED."""
    status: str                       # 'fail'|'partial'|'timeout'|'not_checked'
    coverage: str                     # 'complete'|'partial'|'timeout'|'none'
    segments: tuple = ()              # per-segment PathCheckResult
    waypoints_rad: tuple = ()
    path_len_rad: float = 0.0
    min_sv_along: float | None = None # min scaled-task sigma along route
    min_rank_along: int | None = None # worst scaled-task rank along route
    task_dim: int = 0                 # rows of the task used for sampling
    free_joints: tuple = ()           # joint indices used for the task J
    pos_scale_m: float = TASK_POS_SCALE_M
    min_margin_norm: float | None = None
    checked_points: int = 0
    params: dict = field(default_factory=dict)   # budget, n_samples, eps
    check_time_s: float = 0.0
    method: str = ('joint-space linear interp, adaptive discrete sampling; '
                   'not a continuous-collision guarantee')
    note: str = ''


def _task_sv_rank(robot: RobotModel, q, target: PoseTarget,
                  free_idx, pos_scale_m,
                  sv_eps=SINGULAR_EPS) -> tuple[float, int]:
    """(min scaled-task sigma, scaled-task rank) at q for THE task the
    candidate actually solves — its own mode, its own free joints, and
    the shared pos_scale_m unit convention. The full 6x6 Jacobian would
    answer a different question."""
    Js = task_jacobian(robot, q, target, free_idx, pos_scale_m)
    sv = np.linalg.svd(Js, compute_uv=False)
    mn = float(sv[-1]) if sv.size else 0.0
    return mn, int((sv > sv_eps).sum())


def _margin_norm(robot: RobotModel, q) -> float:
    """Worst joint-limit clearance, normalised 1.0 at range centre."""
    q = np.asarray(q, float)
    span = (robot.upper - robot.lower) / 2.0
    m = np.minimum(q - robot.lower, robot.upper - q) / span
    return float(np.min(m))


def check_route(robot: RobotModel, waypoints, *, scene=None,
                collision_model=None, budget_s=None,
                n_samples=9, sv_eps=SINGULAR_EPS,
                segment_targets=None, free_idx=None,
                pos_scale_m=TASK_POS_SCALE_M) -> RouteCheck:
    """Joint-linear route through `waypoints` (list of q6). Collision via
    check_path per segment under ONE shared wall-clock budget; conditioning
    sampled uniformly along each segment.

    segment_targets[i] is the PoseTarget segment i serves — conditioning is
    sampled on ITS scaled task Jacobian (right mode, right free joints).
    Without targets the conditioning metrics stay None and are reported as
    not measured, never as passed."""
    t0 = time.monotonic()
    deadline = None if budget_s is None else t0 + float(budget_s)

    def spent():
        return deadline is not None and time.monotonic() >= deadline

    qs = [np.asarray(q, float) for q in waypoints]
    res = RouteCheck(status='partial', coverage='partial',
                     waypoints_rad=tuple(tuple(float(v) for v in q)
                                         for q in qs),
                     free_joints=tuple(int(i) for i in (
                         free_idx if free_idx is not None else range(6))),
                     pos_scale_m=float(pos_scale_m))
    if collision_model is None:
        res.status = 'not_checked'
        res.coverage = 'none'
        res.note = 'no collision model — route unchecked, not a pass'
        return res
    segs = []
    sv_worst, margin_worst = math.inf, math.inf
    rank_worst, dim_worst = None, 0
    plen = 0.0
    timeout = False
    for i in range(len(qs) - 1):
        if spent():
            timeout = True
            break
        plen += float(np.linalg.norm(qs[i + 1] - qs[i]))
        tgt = (segment_targets[i] if segment_targets is not None
               and i < len(segment_targets) else None)
        for t in np.linspace(0.0, 1.0, max(2, int(n_samples))):
            # the SAME deadline gates every sample and every new segment —
            # an over-budget segment never lets the next one start work
            if spent():
                timeout = True
                break
            qm = qs[i] + (qs[i + 1] - qs[i]) * t
            margin_worst = min(margin_worst, _margin_norm(robot, qm))
            if tgt is not None:
                sv, rk = _task_sv_rank(robot, qm, tgt, free_idx,
                                       pos_scale_m, sv_eps)
                sv_worst = min(sv_worst, sv)
                if rank_worst is None or rk < rank_worst:
                    rank_worst = rk
                dim_worst = max(dim_worst, TASK_DIMS[tgt.mode])
        if timeout:
            break
        remaining = None if deadline is None \
            else max(0.0, deadline - time.monotonic())
        seg = check_path(robot, qs[i], qs[i + 1], scene=scene,
                         collision_model=collision_model,
                         max_time_s=remaining)
        segs.append(seg)
        res.checked_points += seg.checked_points
        if seg.coverage == 'timeout':
            timeout = True
        if seg.status == 'fail':
            res.status = 'fail'
    res.segments = tuple(segs)
    res.path_len_rad = plen
    res.min_sv_along = sv_worst if math.isfinite(sv_worst) else None
    res.min_rank_along = rank_worst
    res.task_dim = dim_worst
    res.min_margin_norm = margin_worst if math.isfinite(margin_worst) else None
    res.params = {'budget_s': budget_s, 'n_samples': int(n_samples),
                  'sv_eps': sv_eps}
    res.check_time_s = time.monotonic() - t0
    gaps = set()
    for s in segs:
        gaps.update(s.missing_geometry)
        if s.coverage == 'timeout':
            timeout = True
    if timeout:
        res.coverage = 'timeout'
        res.note = ('route sampling budget exhausted — incomplete check, '
                    'NOT a pass')
    elif res.status == 'fail':
        res.coverage = 'partial'
        res.note = 'violating segment(s) found; see segment notes'
    else:
        res.status = 'partial'
        res.coverage = 'partial'
        res.note = ('modelled subset clean; discrete sampling, coverage '
                    'partial' + (f' (missing: {"; ".join(sorted(gaps))})'
                                 if gaps else ''))
    return res


# ------------------------------------------------------------- candidates --

@dataclass
class GraspCandidate:
    """One evaluated combination: (pregrasp IK solution) x (view IK
    solution). Each side keeps its own provenance — seed name, residual,
    and dedup status — so a rejected combo can be traced to which
    half failed."""
    approach: str
    roll_deg: float
    q_view: np.ndarray
    seed_name: str                    # view solution's seed provenance
    converged: bool
    policy_pass: bool = False
    executable: bool = False
    pos_residual_m: float | None = None
    rot_residual_rad: float | None = None
    limits_ok: bool | None = None
    min_sv_pos: float | None = None
    min_sv_rot: float | None = None
    min_singular: float | None = None
    task_sv_min: float | None = None  # scaled combined-task sigma
    task_scale_m: float = TASK_POS_SCALE_M
    near_singular: bool = False
    task_rank: int = 0
    task_dim: int = 0
    free_dofs: int = 0
    underactuated: bool = False
    rank_deficient: bool = False
    route: RouteCheck | None = None
    pre_q: np.ndarray | None = None
    pre_seed_name: str | None = None  # pregrasp solution's seed provenance
    pre_pos_residual_m: float | None = None
    pre_rot_residual_rad: float | None = None
    pre_underactuated: bool = False
    pre_rank_deficient: bool = False
    branch: str = 'unknown'      # no model-grounded elbow/wrist labels yet —
                                 # continuity is captured by the score terms
    score: float | None = None
    score_parts: dict = field(default_factory=dict)
    rejects: tuple = ()
    visibility: dict = field(default_factory=dict)
    ik_time_s: float = 0.0
    check_time_s: float = 0.0


@dataclass
class GraspPlan:
    point_m: tuple
    state_key: str
    state_stamp: float | None
    generated_at: float
    candidates: list = field(default_factory=list)
    chosen: int = -1                     # index into candidates, -1 = none
    notes: tuple = ()
    incomplete: bool = False             # budget ended mid-evaluation —
                                         # 'not found' here is never
                                         # 'unreachable'
    combos_total: int = 0                # pre x view combinations queued
    combos_evaluated: int = 0            # combinations fully route-checked
    solve_time_s: float = 0.0


def state_key(q_seed, state_stamp=None) -> str:
    """Version tag bound to the joint state the plan was computed against.
    A manually turned joint1 (or any seed change) changes the key — the
    caller must re-run instead of reusing a stale plan."""
    h = hashlib.sha256()
    h.update(np.asarray(q_seed, float).round(decimals=9).tobytes())
    h.update(repr(state_stamp).encode())
    return h.hexdigest()[:12]


def _score_candidate(policy: GraspPolicy, q, q_seed, route: RouteCheck):
    """Normalised bounded components, lower = better. Every part is reported
    so the ranking reason is auditable."""
    dq = np.asarray(q, float) - np.asarray(q_seed, float)
    parts = {
        'dmax_norm': float(np.max(np.abs(dq))) / math.pi,
        'dsum_norm': float(np.sum(np.abs(dq))) / (6.0 * math.pi),
        'path_norm': route.path_len_rad / (6.0 * math.pi)
        if route is not None else 0.0,
        'margin_pen': 1.0 - (route.min_margin_norm
                             if route is not None
                             and route.min_margin_norm is not None
                             else 1.0),
        'sing_pen': 0.0,
    }
    sv_worst = None
    if route is not None and route.min_sv_along is not None:
        sv_worst = route.min_sv_along
    if sv_worst is not None:
        # bounded conditioning penalty — never 1/sigma
        parts['sing_pen'] = float(np.clip(1.0 - sv_worst / policy.sv_ref,
                                          0.0, 1.0))
    total = (policy.w_dmax * parts['dmax_norm']
             + policy.w_dsum * parts['dsum_norm']
             + policy.w_path * parts['path_norm']
             + policy.w_margin * parts['margin_pen']
             + policy.w_singular * parts['sing_pen'])
    return float(total), parts


def wrist_visibility(robot: RobotModel, q, point_m, hand_eye, intrinsics):
    """Is the target inside the wrist camera view at q? Needs the hand-eye
    transform AND intrinsics; either missing -> 'unknown'. Arm self-
    occlusion is NOT ray-tested — reported as unknown either way."""
    if hand_eye is None:
        return {'status': 'unknown',
                'reason': 'no hand-eye calibration loaded'}
    T_cam = t_base_camera(robot, q, hand_eye)
    p = np.asarray(point_m, float)
    p_cam = np.linalg.solve(T_cam[:3, :3],
                            p - T_cam[:3, 3])
    out = {'p_cam_m': [float(v) for v in p_cam],
           'occlusion': 'unknown — arm self-occlusion not ray-tested'}
    if intrinsics is None:
        out['status'] = 'unknown'
        out['reason'] = 'no camera intrinsics — direction only, no framing check'
        return out
    fx, fy, cx, cy = (float(v) for v in intrinsics[:4])
    w = float(intrinsics[4]) if len(intrinsics) > 4 else None
    h = float(intrinsics[5]) if len(intrinsics) > 5 else None
    if p_cam[2] <= 1e-6:
        out['status'] = 'behind_camera'
        return out
    u, v = fx * p_cam[0] / p_cam[2] + cx, fy * p_cam[1] / p_cam[2] + cy
    out.update(u=float(u), v=float(v))
    if w is None or h is None:
        out['status'] = 'unknown'
        out['reason'] = 'image size not given — no framing check'
        return out
    out['status'] = 'in_frame' if (0 <= u < w and 0 <= v < h) \
        else 'out_of_frame'
    return out


def evaluate_grasp(robot: RobotModel, point_m, approaches, q_seed, *,
                   scene=None, collision_model=None, hand_eye=None,
                   intrinsics=None, policy=None, lock_j1=True,
                   mode=None, tol_pos=1e-3, tol_rot=math.radians(1.0),
                   extra_seeds=3, max_candidates=12,
                   state_stamp=None, max_time_s=None) -> GraspPlan:
    """For every (approach, roll): solve pregrasp + view candidates, route
    check seed->pre->view, classify and rank. Pure computation.

    mode: 'full' constrains all 6 pose dims — needed to make roll
        candidates REAL constraints. With lock_j1 the task is
        underactuated (5 free dofs vs 6 dims): it cannot track arbitrary
        6-dof error, but specific targets on the reachable submanifold
        DO converge — underactuated is structural, not 'never solvable'.
        'pos_axis' constrains position + tool axis only — tool spin is a
        free dof, so every roll is the SAME problem and is solved once
        (never re-solved as if it differed). Default auto: 'pos_axis'
        when lock_j1 else 'full'."""
    t0 = time.monotonic()
    policy = policy or GraspPolicy()
    p = _point(point_m)
    mode = mode or ('pos_axis' if lock_j1 else 'full')
    if mode not in ('full', 'pos_axis'):
        raise ValueError("mode must be 'full' or 'pos_axis'")
    qs = np.asarray(q_seed, float)
    notes = [
        'IK success != permission to execute — this plan is an offline '
        'ranking for review only',
        'route check covers seed->pre->view joint-linear interp ONLY; any '
        'other executor path is unverified',
        'manual joint1 turn or any seed change invalidates this plan '
        '(state_key changes)',
    ]
    plan = GraspPlan(point_m=tuple(float(v) for v in p),
                     state_key=state_key(qs, state_stamp),
                     state_stamp=state_stamp,
                     generated_at=time.time())
    if collision_model is not None and collision_model.missing_geometry:
        notes.append('collision coverage partial: '
                     + '; '.join(collision_model.missing_geometry)
                     + ' — nothing can be marked executable')
    if lock_j1 and mode == 'full':
        notes.append('lock_j1 + full pose: 5 free dofs vs 6 task dims — '
                     'underactuated: cannot track arbitrary 6-dof error, '
                     'only targets on the reachable submanifold converge')
    if mode == 'pos_axis':
        notes.append('pos_axis: tool spin is a FREE dof — every listed '
                     'roll is one shared constraint, solved once; real '
                     'roll comparison needs mode=full (and freed j1)')
    deadline = None if max_time_s is None \
        else t0 + float(max_time_s)
    free_idx = np.arange(1, 6) if lock_j1 else np.arange(6)

    def remaining(cap):
        """Budget for the next solve: its own per-call cap AND the single
        shared deadline both apply. Once the deadline passes this is 0 —
        nothing extends it (no 0.02s floor)."""
        if deadline is None:
            return float(cap)
        return max(0.0, min(cap, deadline - time.monotonic()))

    exhausted = lambda: (deadline is not None
                         and time.monotonic() >= deadline)

    for spec in approaches:
        if exhausted():
            plan.incomplete = True
            break
        poses = approach_poses(p, spec)
        if mode == 'pos_axis':
            poses = poses[:1]          # shared constraint — solve once
        axis_col = 'xyz'.index(spec.tool_axis)
        for roll, T_pre, T_view in poses:
            if exhausted():
                plan.incomplete = True
                break
            d = _unit(spec.direction)
            tgt_pre = PoseTarget(T_pre, BASE_FRAME, mode,
                                 axis_z=d if mode == 'pos_axis' else None,
                                 axis_col=axis_col)
            tgt_view = PoseTarget(T_view, BASE_FRAME, mode,
                                  axis_z=d if mode == 'pos_axis' else None,
                                  axis_col=axis_col)
            # sv_eps drives the solver's recorded task_rank/near_singular —
            # the combined-task threshold is the right one; block gates are
            # re-derived below from the policy's own sv_eps_pos/rot anyway
            pre_set = solve_ik_candidates(
                robot, tgt_pre, qs, lock_j1=lock_j1, tol_pos=tol_pos,
                tol_rot=tol_rot, max_time_s=remaining(policy.ik_budget_s),
                extra_seeds=extra_seeds, max_candidates=max_candidates,
                sv_eps=policy.task_sv_eps)
            view_set = solve_ik_candidates(
                robot, tgt_view, qs, lock_j1=lock_j1, tol_pos=tol_pos,
                tol_rot=tol_rot, max_time_s=remaining(policy.ik_budget_s),
                extra_seeds=extra_seeds, max_candidates=max_candidates,
                sv_eps=policy.task_sv_eps)
            if pre_set.exhausted or view_set.exhausted:
                plan.incomplete = True
            pres = pre_set.selectable()
            views = view_set.selectable()
            # pre x view combinations, nearest-to-seed first — a
            # colliding nearest pregrasp can no longer hide a viable
            # alternative behind it. No pregrasp => direct seed->view.
            combos = ([(pc, vc) for pc in pres for vc in views]
                      or [(None, vc) for vc in views])
            combos.sort(key=lambda cv: (
                (0.0 if cv[0] is None
                 else float(np.max(np.abs(cv[0].q - qs)))) +
                float(np.max(np.abs(cv[1].q - qs)))))
            combos = combos[:policy.max_combos]
            plan.combos_total += len(combos)
            for pc, cand in combos:
                if exhausted():
                    plan.incomplete = True
                    break
                rejects = []
                gc = GraspCandidate(
                    approach=spec.label, roll_deg=roll, q_view=cand.q,
                    seed_name=cand.seed_name, converged=True,
                    pos_residual_m=cand.pos_residual_m,
                    rot_residual_rad=cand.rot_residual_rad,
                    limits_ok=cand.limits_ok,
                    min_sv_pos=cand.min_sv_pos,
                    min_sv_rot=cand.min_sv_rot,
                    min_singular=cand.min_singular,
                    task_sv_min=cand.task_sv_min,
                    task_scale_m=cand.task_scale_m,
                    near_singular=cand.near_singular,
                    task_rank=cand.task_rank, task_dim=cand.task_dim,
                    free_dofs=cand.free_dofs,
                    underactuated=cand.underactuated,
                    rank_deficient=cand.rank_deficient,
                    pre_q=None if pc is None else pc.q,
                    pre_seed_name=None if pc is None else pc.seed_name,
                    pre_pos_residual_m=None if pc is None
                    else pc.pos_residual_m,
                    pre_rot_residual_rad=None if pc is None
                    else pc.rot_residual_rad,
                    pre_underactuated=False if pc is None
                    else pc.underactuated,
                    pre_rank_deficient=False if pc is None
                    else pc.rank_deficient,
                    ik_time_s=cand.solve_time_s)
                if pc is None:
                    rejects.append('no converged pregrasp — direct '
                                   'seed->view route evaluated instead')
                # rank gates on the COMMANDED task — block metrics alone
                # miss combined rank deficiency (pos ok AND rot ok while
                # the stacked task loses rank)
                if policy.reject_rank_deficient and cand.rank_deficient:
                    kind = ('underactuated' if cand.underactuated
                            else 'rank deficient')
                    rejects.append(
                        f'goal task {kind} (rank {cand.task_rank} < '
                        f'{cand.task_dim})')
                if pc is not None and policy.reject_rank_deficient \
                        and pc.rank_deficient:
                    rejects.append(
                        f'pregrasp task rank deficient (rank '
                        f'{pc.task_rank} < {pc.task_dim})')
                route_checked = False
                rank_failed = any('rank' in r or 'underactuated' in r
                                  for r in rejects)
                if not rank_failed:
                    way = ([qs] + ([] if pc is None else [pc.q])
                           + [cand.q])
                    segt = ([tgt_view] if pc is None
                            else [tgt_pre, tgt_view])
                    route = check_route(
                        robot, way, scene=scene,
                        collision_model=collision_model,
                        budget_s=remaining(policy.path_budget_s),
                        n_samples=policy.path_samples,
                        sv_eps=policy.task_sv_eps,
                        segment_targets=segt, free_idx=free_idx,
                        pos_scale_m=policy.pos_scale_m)
                    gc.route = route
                    gc.check_time_s = route.check_time_s
                    route_checked = True
                    plan.combos_evaluated += 1
                    if route.status == 'fail':
                        kinds = {v.kind for s in route.segments
                                 for v in s.violations}
                        rejects.append('route collision: '
                                       + ','.join(sorted(kinds)))
                    elif route.status == 'not_checked' or \
                            route.coverage == 'timeout':
                        # an incomplete check can never certify
                        # selection — partial coverage may pass
                        # selection but never executes
                        rejects.append('route not fully checked '
                                       f'({route.status}/'
                                       f'{route.coverage})')
                    if route.min_rank_along is not None and \
                            route.task_dim and \
                            route.min_rank_along < route.task_dim:
                        rejects.append(
                            f'route task rank {route.min_rank_along} '
                            f'< {route.task_dim}')
                    if route.min_sv_along is not None and \
                            route.min_sv_along < policy.path_sv_eps and \
                            policy.reject_near_singular:
                        rejects.append(
                            'near-singular route '
                            f'(min sv={route.min_sv_along:.4f})')
                # policy-level block gate kept as a second signal (the
                # solver-side near_singular flag stays on the record)
                ns = ((cand.min_sv_pos is not None and
                       cand.min_sv_pos < policy.sv_eps_pos) or
                      (cand.min_sv_rot is not None and
                       cand.min_sv_rot < policy.sv_eps_rot))
                gc.near_singular = ns or cand.near_singular
                if ns and policy.reject_near_singular:
                    rejects.append(
                        f'near-singular endpoint (pos={cand.min_sv_pos:.4f}'
                        + ('' if cand.min_sv_rot is None else
                           f' rot={cand.min_sv_rot:.4f}') + ')')
                gc.rejects = tuple(rejects)
                gc.policy_pass = not rejects
                if gc.policy_pass:
                    gc.score, gc.score_parts = _score_candidate(
                        policy, cand.q, qs, gc.route)
                    gc.executable = (gc.route is not None
                                     and gc.route.coverage == 'complete')
                    gc.visibility = wrist_visibility(
                        robot, cand.q, p, hand_eye, intrinsics)
                elif route_checked and gc.route.status != 'fail' \
                        and gc.route.coverage != 'timeout':
                    # score non-pass candidates for diagnosis anyway
                    gc.score, gc.score_parts = _score_candidate(
                        policy, cand.q, qs, gc.route)
                plan.candidates.append(gc)
            if exhausted():
                plan.incomplete = True
                break
    # rank: policy_pass first by score, then converged-but-rejected,
    # stable by approach/roll
    plan.candidates.sort(key=lambda c: (
        not c.policy_pass, c.score if c.score is not None else 9e9))
    plan.chosen = next((i for i, c in enumerate(plan.candidates)
                        if c.policy_pass), -1)
    if plan.chosen < 0:
        notes.append('no candidate passed the policy — not found is NOT '
                     'unreachable; try more seeds/approaches/budget')
    if plan.incomplete:
        notes.append('evaluation incomplete — deadline exhausted; '
                     'absence of a passing candidate is not proof none '
                     'exists')
    plan.notes = tuple(notes)
    plan.solve_time_s = time.monotonic() - t0
    return plan


# --------------------------------------------------------------- serialize --

def _q_deg(q):
    return [round(math.degrees(v), 3) for v in q] if q is not None else None


def _route_dict(r: RouteCheck | None):
    if r is None:
        return None
    return {
        'status': r.status, 'coverage': r.coverage,
        'path_len_deg': round(math.degrees(r.path_len_rad), 1),
        'min_sv_along': r.min_sv_along,
        'min_rank_along': r.min_rank_along,
        'task_dim': r.task_dim,
        'free_joints': list(r.free_joints),
        'pos_scale_m': r.pos_scale_m,
        'min_margin_norm': r.min_margin_norm,
        'checked_points': r.checked_points,
        'params': r.params,
        'check_time_s': round(r.check_time_s, 3),
        'method': r.method,
        'waypoints_deg': [[round(math.degrees(v), 2) for v in q]
                          for q in r.waypoints_rad],
        'violations': [
            {'segment': si, 't': [round(v.t0, 3), round(v.t1, 3)],
             'kind': v.kind, 'detail': v.detail}
            for si, s in enumerate(r.segments) for v in s.violations],
        'note': r.note,
    }


def plan_to_dict(plan: GraspPlan) -> dict:
    out = {
        'point_m': list(plan.point_m),
        'state_key': plan.state_key,
        'state_stamp': plan.state_stamp,
        'chosen': plan.chosen,
        'incomplete': plan.incomplete,
        'combos_total': plan.combos_total,
        'combos_evaluated': plan.combos_evaluated,
        'solve_time_s': round(plan.solve_time_s, 3),
        'disclaimer': ('IK/policy pass is an OFFLINE ranking only — never '
                       'permission to move hardware'),
        'notes': list(plan.notes),
        'candidates': [],
    }
    for i, c in enumerate(plan.candidates):
        out['candidates'].append({
            'rank': i,
            'approach': c.approach,
            'roll_deg': c.roll_deg,
            'chosen': i == plan.chosen,
            'converged': c.converged,
            'policy_pass': c.policy_pass,
            'executable': c.executable,
            'q_view_deg': _q_deg(c.q_view),
            'q_pre_deg': _q_deg(c.pre_q),
            'seed_name': c.seed_name,
            'pre_seed_name': c.pre_seed_name,
            'pre_residual': None if c.pre_pos_residual_m is None else {
                'pos_mm': round(c.pre_pos_residual_m * 1000, 3),
                'rot_deg': None if c.pre_rot_residual_rad is None
                else round(math.degrees(c.pre_rot_residual_rad), 3)},
            'pos_residual_mm': None if c.pos_residual_m is None
            else round(c.pos_residual_m * 1000, 3),
            'rot_residual_deg': None if c.rot_residual_rad is None
            else round(math.degrees(c.rot_residual_rad), 3),
            'limits_ok': c.limits_ok,
            'min_sv_pos': c.min_sv_pos,
            'min_sv_rot': c.min_sv_rot,
            'task': f'{c.task_rank}/{c.task_dim} rank, '
                    f'underactuated={c.underactuated}, '
                    f'rank_deficient={c.rank_deficient}, '
                    f'task_sv_min={c.task_sv_min}, '
                    f'scale_m={c.task_scale_m}',
            'near_singular': c.near_singular,
            'branch': c.branch,
            'score': None if c.score is None else round(c.score, 4),
            'score_parts': {k: round(v, 4) for k, v in c.score_parts.items()},
            'rejects': list(c.rejects),
            'route': _route_dict(c.route),
            'visibility': c.visibility or None,
            'ik_time_s': round(c.ik_time_s, 3),
            'check_time_s': round(c.check_time_s, 3),
        })
    return out
