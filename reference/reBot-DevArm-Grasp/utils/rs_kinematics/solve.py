# Restored from backup/pre-purge-20261107:scripts/rs_kinematics/solve.py (verbatim).
"""FK/IK solving. Pure computation: no CAN, no motors, no ROS.

IK is damped least-squares (CLIK) on the 6-dof frame error, computed with
rotation-log error in world coordinates — never Euler subtraction. Joint
limits are enforced by clamping each iterate inside [lower, upper]; there is
no ±2pi wraparound past mechanical limits.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .mapping import MAPPING_STATUS
from .model import ARM_JOINTS, BASE_FRAME, TCP_FRAME, RobotModel

# ---- acceptance and solver defaults (configurable per call) ----
TOL_POS_M = 1e-3            # model-space residual, NOT a hardware accuracy claim
TOL_ROT_RAD = math.radians(1)
MAX_ITER = 300
MAX_TIME_S = 0.6
DAMPING = 3e-4              # Levenberg-Marquardt damping
STEP_LIMIT_RAD = 0.35       # max joint change per iteration
STALL_ITERS = 30
STALL_EPS = 1e-9
SINGULAR_EPS = 0.02         # min singular value of J below this -> near singular
BIAS_GAIN = 0.1             # null-space pull toward the seed
POSITION_LIMIT_RAD = 3.0 * math.pi

MODES = ('full', 'position', 'pos_axis')
COLLISION_STATES = ('pass', 'fail', 'not_checked')


@dataclass
class PoseTarget:
    """A target in BASE_FRAME. pose is (4,4); mode 'pos_axis' also uses
    axis_z + axis_col: the desired direction of ONE TCP column
    (0=x, 1=y, 2=z — z keeps the original convention)."""
    pose: np.ndarray
    frame_id: str = BASE_FRAME
    mode: str = 'full'
    axis_z: np.ndarray | None = None  # desired approach direction (base frame)
    axis_col: int = 2                 # which TCP column it constrains


@dataclass
class IkResult:
    success: bool
    q_solution: list | None = None
    joint_names: tuple = ARM_JOINTS
    pos_residual_m: float | None = None
    rot_residual_rad: float | None = None
    max_joint_change: float | None = None     # vs seed, rad
    limits_ok: bool | None = None
    limit_violations: tuple = ()
    min_singular: float | None = None
    near_singular: bool = False
    collision: str = 'not_checked'
    collision_detail: str = ''
    calibration: dict = field(default_factory=dict)
    solve_time_s: float = 0.0
    iterations: int = 0
    mode: str = 'full'
    locked: tuple = ()
    unconstrained: tuple = ()
    failure: str = ''

    def line(self) -> str:
        q = 'none' if self.q_solution is None else \
            '[' + ' '.join(f'{math.degrees(v):+.1f}' for v in self.q_solution) + ']°'
        return (f'{"OK" if self.success else "FAIL"} q={q} '
                f'pos_err={self.pos_residual_m} rot_err={self.rot_residual_rad} '
                f'collision={self.collision} reason={self.failure or "-"}')


def validate_se3(T, name='pose', tol=1e-3) -> str | None:
    """Shared SE(3) gate — dimensions, finiteness, last row, orthogonality,
    right-handedness. Returns an error string, or None when valid. Never
    'fixes' an invalid matrix."""
    T = np.asarray(T, float)
    if T.shape != (4, 4):
        return f'{name}: expected a 4x4 matrix, got {T.shape}'
    if not np.all(np.isfinite(T)):
        return f'{name}: contains non-finite values'
    if not np.allclose(T[3], [0, 0, 0, 1], atol=tol):
        return f'{name}: bottom row must be [0 0 0 1], got {T[3].tolist()}'
    R = T[:3, :3]
    dev = float(np.max(np.abs(R.T @ R - np.eye(3))))
    if dev > tol:
        return f'{name}: rotation not orthonormal (max |RᵀR-I|={dev:.4f})'
    det = float(np.linalg.det(R))
    if abs(det - 1.0) > tol:
        return f'{name}: rotation det={det:.4f}, expected +1'
    return None


def validate_target(target: PoseTarget) -> PoseTarget:
    if target.frame_id != BASE_FRAME:
        raise ValueError(f'unknown frame_id {target.frame_id!r}; only {BASE_FRAME!r}')
    if target.mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}')
    err = validate_se3(target.pose, name='target pose')
    if err is not None:
        raise ValueError(err)
    T = np.asarray(target.pose, float)
    if target.mode == 'pos_axis':
        if target.axis_z is None:
            raise ValueError('pos_axis mode needs axis_z')
        if target.axis_col not in (0, 1, 2):
            raise ValueError('axis_col must be 0|1|2 (TCP x|y|z column)')
        a = np.asarray(target.axis_z, float)
        if a.shape != (3,) or not np.all(np.isfinite(a)) or np.linalg.norm(a) < 1e-9:
            raise ValueError('axis_z must be a finite non-zero 3-vector')
        target.axis_z = a / np.linalg.norm(a)
    target.pose = T
    return target


def target_from_xyz_quat(xyz, quat_xyzw, frame_id=BASE_FRAME, mode='full',
                         axis_z=None) -> PoseTarget:
    xyz = np.asarray(xyz, float)
    q = np.asarray(quat_xyzw, float)
    if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
        raise ValueError('xyz must be 3 finite numbers')
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError('quaternion must be 4 finite numbers (xyzw)')
    n = np.linalg.norm(q)
    if n < 1e-9:
        raise ValueError('zero quaternion')
    q = q / n
    x, y, z, w = q
    T = np.eye(4)
    T[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T[:3, 3] = xyz
    return validate_target(PoseTarget(T, frame_id, mode, axis_z))


def target_from_xyz_rpy(xyz, rpy, frame_id=BASE_FRAME, mode='full',
                        axis_z=None) -> PoseTarget:
    r, p, y = (float(v) for v in rpy)
    import pinocchio as pin
    T = np.eye(4)
    T[:3, :3] = pin.rpy.rpyToMatrix(r, p, y)
    T[:3, 3] = np.asarray(xyz, float)
    return validate_target(PoseTarget(T, frame_id, mode, axis_z))


def _check_q(q6, name='q'):
    q = np.asarray(q6, float)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise ValueError(f'{name} must be 6 finite numbers')
    if np.max(np.abs(q)) > POSITION_LIMIT_RAD:
        raise ValueError(f'{name} outside sanity bound ±{POSITION_LIMIT_RAD:.1f} rad')
    return q


def fk(robot: RobotModel, q6, tcp_frame: str = TCP_FRAME) -> np.ndarray:
    """SE3 (4x4) of tcp_frame in base_link. The gripper is a held state, not a
    seventh positioning dof — pad() pins it at a known value."""
    q = _check_q(q6)
    T = robot.placement(q, tcp_frame)
    return T.homogeneous


def axis_error(z_cur, z_tgt):
    """Swing rotation vector carrying unit vector z_cur onto z_tgt.

    Magnitude equals the true axis angle atan2(|cross|, dot) in [0, pi], so
    antiparallel axes report pi — a plain cross product would report zero for
    both parallel and antiparallel, which is the bug being fixed. At exact
    antiparallel any perpendicular axis is valid; we pick a deterministic one.
    """
    z_cur = np.asarray(z_cur, float)
    z_tgt = np.asarray(z_tgt, float)
    c = np.cross(z_cur, z_tgt)
    s = float(np.linalg.norm(c))
    d = float(np.dot(z_cur, z_tgt))
    if s > 1e-9:
        return c / s * math.atan2(s, d)
    if d > 0.0:
        return np.zeros(3)
    for ref in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
        u = np.cross(z_cur, np.asarray(ref))
        n = np.linalg.norm(u)
        if n > 1e-6:
            return u / n * math.pi
    raise ValueError('degenerate axis vectors')


def axis_angle(z_cur, z_tgt) -> float:
    """Independent angle between two unit vectors, atan2-based, in [0, pi].
    Used for FINAL verification so the acceptance residual does not reuse the
    optimisation error term."""
    z_cur = np.asarray(z_cur, float)
    z_tgt = np.asarray(z_tgt, float)
    s = float(np.linalg.norm(np.cross(z_cur, z_tgt)))
    d = float(np.clip(np.dot(z_cur, z_tgt), -1.0, 1.0))
    if s <= 0.0 and d > 0.0:
        return 0.0
    return math.atan2(s, d)


# Angular band where the direction task is degenerate: at ~180° the swing
# axis is undefined, so neither the error nor its derivative is meaningful.
# We kick the iterate off this disk ONCE instead of pretending the Jacobian
# exists there — the kick is deterministic and documented, not a fake result.
ANTILOCK_RAD = math.radians(170.0)
FD_STEP = 1e-6


def dir_error_tool(a_cur, R_cur, a_tgt, col=2):
    """Direction error expressed in the tool frame, tilt components only.

    The swing rotation vector is perpendicular to the constrained TCP
    column by construction, so its tool-frame component ALONG that column
    is ~0 — the two remaining components capture exactly the constrained
    dofs. Rotation about the constrained axis (the free dof of pos_axis)
    cannot affect them, which is mathematically what 'unconstrained'
    means. magnitude ~ true tilt angle for moderate errors."""
    return np.delete(R_cur.T @ axis_error(a_cur, a_tgt), col)


def _dir_jac_numeric(robot, q, z_tgt, col=2, h=FD_STEP):
    """Step Jacobian of the direction task: -d(dir_error)/dq.

    Solver convention is e(q+dq) ≈ e - J·dq (J = forward-model derivative),
    so we return the NEGATIVE true derivative — the same role J_pos plays
    for the position error. Central differences: O(h^2) truncation plus the
    error function's own nonlinearity. The previous code passed the full
    angular-velocity Jacobian as if it were this derivative — it is not.
    Costs 12 extra FK calls per evaluation (pos_axis only)."""
    J = np.zeros((2, 6))
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = h
        Tp = robot.placement(q + dq, TCP_FRAME)
        Tm = robot.placement(q - dq, TCP_FRAME)
        ep = dir_error_tool(Tp.rotation[:, col], Tp.rotation, z_tgt, col)
        em = dir_error_tool(Tm.rotation[:, col], Tm.rotation, z_tgt, col)
        J[:, i] = -(ep - em) / (2.0 * h)
    return J


def _error_and_jac(robot, q, T_cur, target: PoseTarget):
    """Task error + matching Jacobian rows.

    full:      e = [dp ; log3(R_tgt R_cur^T)]   J = 6x6 geometric (LWA)
    position:  e = dp                            J = 3x6 linear (LWA)
    pos_axis:  e = [dp ; (R^T swing)[0:2]]      J = [J_pos ; J_dir_numerical]
               — the tool-frame tilt components are the constrained part;
               J_dir is the central-difference derivative of THE SAME error
               term (never the angular-velocity rows mislabeled as one).
    """
    pin = robot.pin
    J = pin.computeFrameJacobian(robot.model, robot.data, robot.pad(q),
                                 robot.fid[TCP_FRAME], pin.LOCAL_WORLD_ALIGNED)
    J = J[:, :6]  # arm columns only; gripper columns are padding
    dp = target.pose[:3, 3] - T_cur.translation
    if target.mode == 'position':
        return dp, J[:3]
    if target.mode == 'pos_axis':
        e_dir = dir_error_tool(T_cur.rotation[:, target.axis_col],
                               T_cur.rotation, target.axis_z, target.axis_col)
        J_dir = _dir_jac_numeric(robot, q, target.axis_z, target.axis_col)
        return np.concatenate([dp, e_dir]), np.vstack([J[:3], J_dir])
    d_rot = pin.log3(target.pose[:3, :3] @ T_cur.rotation.T)
    return np.concatenate([dp, d_rot]), J


def _residuals(robot, q, target: PoseTarget):
    """Independent residual check on the FINAL q — not the last iterate's
    error terms. pos_axis reports the true atan2 axis angle, so an
    antiparallel end state cannot pass."""
    T_cur = robot.placement(q, TCP_FRAME)
    ep = float(np.linalg.norm(target.pose[:3, 3] - T_cur.translation))
    if target.mode == 'position':
        return ep, None
    if target.mode == 'pos_axis':
        return ep, axis_angle(T_cur.rotation[:, target.axis_col],
                              target.axis_z)
    import pinocchio as pin
    d_rot = pin.log3(target.pose[:3, :3] @ T_cur.rotation.T)
    return ep, float(np.linalg.norm(d_rot))


def _limits_report(robot, q, eps=1e-9):
    bad = tuple(ARM_JOINTS[i] for i in range(6)
                if q[i] < robot.lower[i] - eps or q[i] > robot.upper[i] + eps)
    return not bad, bad


def _deterministic_extra_seeds(robot, q_seed, n, locked=None):
    """Bounded, reproducible fallbacks: mid-range pose, then mirrored base.
    Locked joints are pinned to the ORIGINAL seed — a fallback must never
    resurrect a locked joint (e.g. a manually positioned joint1)."""
    seeds = []
    mid = 0.5 * (robot.lower + robot.upper)
    if n >= 1:
        seeds.append(mid.copy())
    if n >= 2:
        m = mid.copy()
        m[0] = -q_seed[0] if robot.lower[0] <= -q_seed[0] <= robot.upper[0] else mid[0]
        seeds.append(m)
    if n >= 3:
        m = mid.copy()
        m[1], m[2] = 0.7 * robot.upper[1], 0.35 * robot.upper[2]
        seeds.append(m)
    for s in seeds:
        for i in locked or ():
            s[i] = q_seed[i]
    return seeds[:n]


def _solve_once(robot, target: PoseTarget, q_seed, free_idx, tol_pos, tol_rot,
                max_iter, max_time_s, damping, step_limit):
    """One CLIK run. Returns (q, err_pos, err_rot, min_sv, iters, stalled)."""
    pin = robot.pin
    q = robot.clamp(np.asarray(q_seed, float).copy())
    err_p = err_r = math.inf
    it = 0
    last_err = math.inf
    stall = 0
    # Degenerate-direction kick: at ~180 deg the swing axis is undefined, so
    # neither error nor its FD Jacobian is meaningful. ONE deterministic nudge
    # moves the iterate into a smooth region — documented, not a fake result.
    if target.mode == 'pos_axis':
        T0 = robot.placement(q, TCP_FRAME)
        if axis_angle(T0.rotation[:, target.axis_col],
                      target.axis_z) > ANTILOCK_RAD:
            q = q.copy()
            q[free_idx[0]] += 0.15
            q = robot.clamp(q)
    deadline = time.monotonic() + max_time_s
    while it < max_iter and time.monotonic() < deadline:
        it += 1
        T_cur = robot.placement(q, TCP_FRAME)
        e, J = _error_and_jac(robot, q, T_cur, target)
        err_p = float(np.linalg.norm(e[:3]))
        err_r = 0.0 if target.mode == 'position' else float(np.linalg.norm(e[3:]))
        if err_p < tol_pos and err_r < tol_rot:
            break
        Jf = J[:, free_idx]
        JJt = Jf @ Jf.T + damping * np.eye(Jf.shape[0])
        dq_f = Jf.T @ np.linalg.solve(JJt, e)
        # Null-space bias toward the seed keeps continuity. It fades with the
        # task error so clamped joints cannot trade the last millimetres away.
        Jf_pinv = Jf.T @ np.linalg.solve(JJt, np.eye(Jf.shape[0]))
        bias_w = BIAS_GAIN * min(1.0, float(np.linalg.norm(e)) / 0.02)
        dq_f += bias_w * (np.eye(len(free_idx)) - Jf_pinv @ Jf) @ (q_seed[free_idx] - q[free_idx])
        step = np.max(np.abs(dq_f))
        if step > step_limit:
            dq_f *= step_limit / step
        norm_e = float(np.linalg.norm(e))
        # Guarded step: halve only when the error clearly gets worse; a small
        # uphill budget lets the iterate cross between solution basins.
        q_next = q.copy()
        q_next[free_idx] += dq_f
        q_next = robot.clamp(q_next)
        for _ in range(4):
            e_next, _ = _error_and_jac(robot, q_next,
                                     robot.placement(q_next, TCP_FRAME), target)
            if np.linalg.norm(e_next) <= norm_e * 1.02:
                break
            dq_f *= 0.5
            q_next = q.copy()
            q_next[free_idx] += dq_f
            q_next = robot.clamp(q_next)
        q = q_next
        e_now, _ = _error_and_jac(robot, q, robot.placement(q, TCP_FRAME), target)
        stall = stall + 1 if abs(last_err - np.linalg.norm(e_now)) < STALL_EPS else 0
        if stall >= STALL_ITERS:
            break
        last_err = np.linalg.norm(e_now)
    # Final error/Jacobian recomputed AT the returned q — the loop-exit
    # err_p/err_r above can hold the second-to-last iterate's values.
    e_fin, J = _error_and_jac(robot, q, robot.placement(q, TCP_FRAME), target)
    err_p = float(np.linalg.norm(e_fin[:3]))
    err_r = 0.0 if target.mode == 'position' else \
        float(np.linalg.norm(e_fin[3:]))
    sv = np.linalg.svd(J[:, free_idx], compute_uv=False)
    return q, err_p, err_r, sv, it, stall >= STALL_ITERS


def solve_ik(robot: RobotModel, target: PoseTarget, q_seed6, *,
             lock_j1: bool = False, tol_pos=TOL_POS_M, tol_rot=TOL_ROT_RAD,
             max_iter=MAX_ITER, max_time_s=MAX_TIME_S, damping=DAMPING,
             step_limit=STEP_LIMIT_RAD, extra_seeds=0,
             collision_check=None) -> IkResult:
    """Damped least-squares IK. `q_seed` must be the live pose so the nearest
    solution wins. IK success means the model math converged inside tolerance;
    it is NOT permission to execute on hardware."""
    t0 = time.monotonic()
    res = IkResult(success=False, mode=target.mode,
                   locked=('joint1',) if lock_j1 else (),
                   calibration={'tcp': robot.info.tcp_status,
                                'motor_map': MAPPING_STATUS})
    try:
        target = validate_target(target)
        q_seed = _check_q(q_seed6, 'q_seed')
        if not robot.within_limits(q_seed, eps=1e-9):
            res.failure = 'q_seed 超出关节限位：种子必须是当前真实位姿，拒绝求解'
            res.solve_time_s = time.monotonic() - t0
            return res
        for name, val, ok in (
                ('tol_pos', tol_pos, tol_pos > 0),
                ('tol_rot', tol_rot, tol_rot > 0),
                ('damping', damping, damping > 0),
                ('step_limit', step_limit, step_limit > 0),
                ('max_time_s', max_time_s, max_time_s > 0),
                ('max_iter', max_iter, isinstance(max_iter, int) and max_iter >= 1)):
            if not ok or not np.isfinite(val):
                raise ValueError(f'invalid solver parameter {name}={val}')
    except ValueError as exc:
        res.failure = str(exc)
        res.solve_time_s = time.monotonic() - t0
        return res
    if lock_j1:
        free_idx = np.arange(1, 6)
        res.unconstrained = ()
    else:
        free_idx = np.arange(6)
    if target.mode == 'position':
        res.unconstrained = res.unconstrained + ('tool orientation (3 dof)',)
    elif target.mode == 'pos_axis':
        name = 'xyz'[target.axis_col]
        res.unconstrained = res.unconstrained + (
            f'rotation about tool {name}-axis',)
    locked_idx = tuple(i for i in range(6) if i not in set(free_idx.tolist()))
    attempts = [q_seed] + _deterministic_extra_seeds(
        robot, q_seed, extra_seeds, locked=locked_idx)
    best = None
    total_iters = 0
    stalled = False
    remaining = max_time_s
    for q0 in attempts:
        q, ep, er, sv, it, st = _solve_once(
            robot, target, q0, free_idx, tol_pos, tol_rot,
            max_iter, remaining, damping, step_limit)
        total_iters += it
        stalled = stalled or st
        conv = ep < tol_pos and er < tol_rot
        score = np.max(np.abs(q - q_seed))
        if best is None or (conv and not best[4]) or \
                (conv == best[4] and score < best[5]):
            best = (q, ep, er, sv, conv, score)
        if conv and q0 is q_seed:
            break  # converged from the preferred seed — stop early
        remaining = max_time_s - (time.monotonic() - t0)
        if remaining <= 0.05:
            break
    q, _, _, sv_fin, conv, _ = best
    res.min_singular = float(sv_fin[-1]) if sv_fin.size else 0.0
    # Reported residuals belong to the FINAL q, recomputed independently —
    # never the last iterate's stale error terms.
    ep2, er2 = _residuals(robot, q, target)
    res.pos_residual_m = ep2
    res.rot_residual_rad = er2
    res.iterations = total_iters
    res.max_joint_change = float(np.max(np.abs(q - q_seed)))
    res.limits_ok, res.limit_violations = _limits_report(robot, q)
    lock_ok = all(abs(q[i] - q_seed[i]) < 1e-9 for i in locked_idx)
    # Singularity is judged on the ACTUAL task Jacobian: pos_axis stacks
    # 3 position + 2 tilt rows (tool spin is the legitimately free dof), so
    # its min sigma is a real conditioning measure, not structural noise.
    res.near_singular = res.min_singular < SINGULAR_EPS
    if conv and lock_ok:
        if ep2 < tol_pos and (er2 is None or er2 < tol_rot):
            res.success = True
            res.q_solution = [float(v) for v in q]
        else:
            res.failure = 'FK 校验未过：迭代解与正向复核不一致'
    elif conv and not lock_ok:
        res.failure = ('求解破坏了锁定关节约束（'
                       + ', '.join(f'joint{i+1}' for i in locked_idx)
                       + '），拒绝返回')
    elif time.monotonic() - t0 >= max_time_s:
        res.failure = ('求解超时未收敛（可能只是局部失败，不代表目标不可达）'
                       f'；残差 pos={res.pos_residual_m:.4f}m')
    elif stalled:
        res.failure = ('迭代停滞（局部极小值或奇异邻域，不代表目标不可达）'
                       f'；残差 pos={res.pos_residual_m:.4f}m rot={res.rot_residual_rad}rad')
    else:
        res.failure = ('未在迭代上限内收敛（可能只是局部失败，不代表目标不可达）'
                       f'；残差 pos={res.pos_residual_m:.4f}m rot={res.rot_residual_rad}rad')
    if res.near_singular:
        res.failure = (res.failure + '; ' if res.failure else '') + \
            f'接近奇异（min σ={res.min_singular:.4f}），解仅供参考'
    if collision_check is not None and res.q_solution is not None:
        res.collision, res.collision_detail = collision_check(res.q_solution)
    res.solve_time_s = time.monotonic() - t0
    return res


# ---------------------------------------------------------- multi-candidates

_EXTRA_SEED_NAMES = ('mid-range', 'mirror-j1', 'bias-j23')
TASK_DIMS = {'full': 6, 'position': 3, 'pos_axis': 5}
# Characteristic length used to express position Jacobian rows (m/rad) in
# rotation-equivalent units (1/rad) so a stacked task Jacobian has one
# consistent scale for rank/conditioning checks. 0.30 m is this arm's
# working reach — a REVIEWABLE convention, not a measured hardware
# property; it must not be read as an explanation of observed behaviour.
TASK_POS_SCALE_M = 0.30


def task_jacobian(robot, q, target: PoseTarget, free_idx=None,
                  pos_scale_m=TASK_POS_SCALE_M):
    """The ACTUAL task Jacobian at q: rows per target.mode, columns for the
    free joints only, position rows scaled by 1/pos_scale_m so position
    and orientation rows share angle-equivalent units. Rank and singular
    values of THIS matrix are the honest conditioning measures — the raw
    stacked 6x6 Jacobian mixes m/rad with rad/rad and says nothing about a
    restricted task."""
    _, J = _error_and_jac(robot, q, robot.placement(q, TCP_FRAME), target)
    Jf = J[:, free_idx] if free_idx is not None else J
    Js = np.array(Jf, dtype=float, copy=True)
    Js[:3] /= float(pos_scale_m)
    return Js


@dataclass
class IkCandidate:
    """One seed attempt's outcome — converged or not. Convergence is judged
    ONLY on the independently recomputed residual of the FINAL q, never on
    the solver's last-iterate error term."""
    q: np.ndarray
    seed_name: str                    # 'seed' | 'extra:<kind>'
    converged: bool
    pos_residual_m: float | None = None
    rot_residual_rad: float | None = None
    limits_ok: bool | None = None
    limit_violations: tuple = ()
    lock_ok: bool = True
    task_dim: int = 0                 # task Jacobian rows commanded
    task_rank: int = 0                # scaled-task singular values > eps
    task_sv_min: float | None = None  # min sigma of the scaled task J
    task_scale_m: float = TASK_POS_SCALE_M  # unit convention used for rank
    free_dofs: int = 0
    underactuated: bool = False       # task_dim > free_dofs: rank cannot
                                    # span the task — structural, not noise
    rank_deficient: bool = False      # task_rank < task_dim at final q —
                                    # numerical, even if not underactuated
    min_sv_pos: float | None = None   # svd of the position rows (m/rad)
    min_sv_rot: float | None = None   # svd of the orientation rows (rad/rad-ish)
    min_singular: float | None = None # stacked-J min sigma (legacy metric)
    near_singular: bool = False
    iters: int = 0
    stalled: bool = False
    reject: str = ''                  # why it cannot be selected
    dedup_of: int = -1                # index of the candidate it duplicates
    solve_time_s: float = 0.0


@dataclass
class IkCandidateSet:
    mode: str
    target_pose: np.ndarray
    candidates: list = field(default_factory=list)
    n_attempts: int = 0
    budget_s: float = 0.0
    exhausted: bool = False           # budget ran out before all seeds ran
    capped: bool = False              # hit the candidate-count cap
    any_converged: bool = False
    note: str = ''
    failure: str = ''                 # validation-level failure (no attempts)
    solve_time_s: float = 0.0

    def selectable(self):
        """Converged candidates that are not hard-rejected and not dedup'd."""
        return [c for c in self.candidates
                if c.converged and not c.reject and c.dedup_of < 0]


def _task_metrics(robot, q, target, free_idx, sv_eps):
    """Singularity metrics of the ACTUAL task Jacobian at final q.
    `task_rank`/`task_sv_min` come from the unit-normalised stacked task
    Jacobian (see task_jacobian) — separate position/orientation block
    checks can each look fine while the COMBINED Jacobian is rank
    deficient, so the rank is always measured on the whole scaled task.
    A 6-row task with a locked joint is structurally underactuated —
    rank ≤ free_dofs < task_dim, no threshold can fix that."""
    _, J = _error_and_jac(robot, q, robot.placement(q, TCP_FRAME), target)
    Jf = J[:, free_idx]
    Js = np.array(Jf, dtype=float, copy=True)
    Js[:3] /= TASK_POS_SCALE_M
    sv_raw = np.linalg.svd(Jf, compute_uv=False)
    sv = np.linalg.svd(Js, compute_uv=False)
    sv_pos = np.linalg.svd(Jf[:3], compute_uv=False)
    out = {
        'min_singular': float(sv_raw[-1]) if sv_raw.size else 0.0,
        'task_sv_min': float(sv[-1]) if sv.size else 0.0,
        'min_sv_pos': float(sv_pos[-1]) if sv_pos.size else 0.0,
        'task_rank': int((sv > sv_eps).sum()) if sv.size else 0,
        'task_scale_m': TASK_POS_SCALE_M,
    }
    if target.mode == 'position':
        out['min_sv_rot'] = None
    elif target.mode == 'pos_axis':
        sv_rot = np.linalg.svd(Jf[3:], compute_uv=False)
        out['min_sv_rot'] = float(sv_rot[-1]) if sv_rot.size else 0.0
    else:
        sv_rot = np.linalg.svd(Jf[3:6], compute_uv=False)
        out['min_sv_rot'] = float(sv_rot[-1]) if sv_rot.size else 0.0
    return out


def solve_ik_candidates(robot: RobotModel, target: PoseTarget, q_seed6, *,
                        lock_j1: bool = False, tol_pos=TOL_POS_M,
                        tol_rot=TOL_ROT_RAD, max_iter=MAX_ITER,
                        max_time_s=MAX_TIME_S, damping=DAMPING,
                        step_limit=STEP_LIMIT_RAD, extra_seeds=3,
                        max_candidates=16,
                        dedup_tol_rad=math.radians(2.0),
                        sv_eps=SINGULAR_EPS) -> IkCandidateSet:
    """Multi-candidate IK: every deterministic seed gets a share of ONE time
    budget — unlike solve_ik it does NOT stop at the first convergence.
    Each candidate is screened on the independently recomputed residual of
    its own final q. Timeout means 'not found within budget', never
    'unreachable'."""
    t0 = time.monotonic()
    out = IkCandidateSet(mode=target.mode,
                         target_pose=np.asarray(target.pose, float),
                         budget_s=float(max_time_s))
    try:
        target = validate_target(target)
        q_seed = _check_q(q_seed6, 'q_seed')
        if not robot.within_limits(q_seed, eps=1e-9):
            raise ValueError('q_seed 超出关节限位：种子必须是当前真实位姿')
    except ValueError as exc:
        out.failure = str(exc)
        out.solve_time_s = time.monotonic() - t0
        return out
    free_idx = np.arange(1, 6) if lock_j1 else np.arange(6)
    locked_idx = tuple(i for i in range(6) if i not in set(free_idx.tolist()))
    n_extra = max(0, int(extra_seeds))
    extras = _deterministic_extra_seeds(robot, q_seed, n_extra,
                                        locked=locked_idx)
    attempts = [('seed', q_seed)] + [
        (f'extra:{_EXTRA_SEED_NAMES[i] if i < len(_EXTRA_SEED_NAMES) else i}',
         s) for i, s in enumerate(extras)]
    task_dim = TASK_DIMS[target.mode]
    for name, q0 in attempts:
        remaining = max_time_s - (time.monotonic() - t0)
        if remaining <= 0.02:
            out.exhausted = True
            break
        if len(out.candidates) >= max_candidates:
            out.capped = True
            break
        out.n_attempts += 1
        q, _, _, sv_fin, it, st = _solve_once(
            robot, target, q0, free_idx, tol_pos, tol_rot,
            max_iter, remaining, damping, step_limit)
        cand = IkCandidate(q=np.asarray(q, float), seed_name=name,
                           converged=False, iters=int(it), stalled=bool(st))
        cand.solve_time_s = time.monotonic() - t0
        ep, er = _residuals(robot, q, target)          # FINAL-q check
        cand.pos_residual_m, cand.rot_residual_rad = ep, er
        cand.limits_ok, cand.limit_violations = _limits_report(robot, q)
        cand.lock_ok = all(abs(q[i] - q_seed[i]) < 1e-9
                           for i in locked_idx)
        if not np.all(np.isfinite(q)):
            cand.reject = 'non-finite solution'
        elif not cand.limits_ok:
            cand.reject = 'outside joint limits'
        elif not cand.lock_ok:
            cand.reject = ('broke locked joints: ' + ', '.join(
                f'joint{i + 1}' for i in locked_idx))
        elif not (ep < tol_pos and (er is None or er < tol_rot)):
            cand.reject = (f'not converged (pos={ep * 1000:.2f}mm'
                           + ('' if er is None else
                              f' rot={math.degrees(er):.2f}deg') + ')')
        else:
            cand.converged = True
        m = _task_metrics(robot, q, target, free_idx, sv_eps)
        cand.min_singular = m['min_singular']
        cand.min_sv_pos = m['min_sv_pos']
        cand.min_sv_rot = m['min_sv_rot']
        cand.task_dim = task_dim
        cand.task_rank = m['task_rank']
        cand.task_sv_min = m['task_sv_min']
        cand.task_scale_m = m['task_scale_m']
        cand.free_dofs = int(len(free_idx))
        cand.underactuated = task_dim > len(free_idx)
        cand.rank_deficient = cand.task_rank < task_dim
        cand.near_singular = (
            cand.min_sv_pos < sv_eps
            or (cand.min_sv_rot is not None and cand.min_sv_rot < sv_eps))
        out.candidates.append(cand)
    # dedup: identical-final-q clusters (different seeds can converge to the
    # same basin). First (best residual) entry keeps the cluster id; the
    # rest are flagged, not deleted — diagnostics stay visible.
    order = sorted(range(len(out.candidates)),
                   key=lambda i: (not out.candidates[i].converged,
                                  out.candidates[i].pos_residual_m or 9e9))
    kept = []
    for i in order:
        c = out.candidates[i]
        if not c.converged:
            continue
        dup = next((k for k in kept
                    if np.max(np.abs(c.q - out.candidates[k].q))
                    < dedup_tol_rad), -1)
        if dup >= 0:
            c.dedup_of = dup
        else:
            kept.append(i)
    out.any_converged = any(c.converged for c in out.candidates)
    if out.exhausted:
        out.note = (f'budget exhausted after {out.n_attempts}/'
                    f'{len(attempts)} seeds — not found is NOT unreachable')
    elif out.capped:
        out.note = f'candidate cap {max_candidates} reached'
    else:
        out.note = f'{out.n_attempts} seeds attempted within budget'
    out.solve_time_s = time.monotonic() - t0
    return out
