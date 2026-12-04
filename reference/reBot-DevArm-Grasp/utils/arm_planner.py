"""Arm planner for --IK multi-candidate planning: private pinocchio model,
IK/FK, trajectory generation and verification.

Split from utils/ik_candidates.py (2026-11-16). Lazy pinocchio /
reBotArm_control_py / rs_kinematics imports stay inside functions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

try:
    from .ik_geometry import FingerGeom
except ImportError:  # pragma: no cover - flat import when run from utils/
    from ik_geometry import FingerGeom


# Camera-bracket geometry provenance is deliberately split: the first box is
# the STEP-file bracket-only AABB; the second is a provisional bracket+camera+
# USB-plug union estimate and must be re-measured before production use.
STEP_BRACKET_ONLY_LINK6: dict[str, tuple[float, ...]] = {
    "size_m": (0.1144, 0.0480, 0.0629),
    "xyz_m": (0.0816, 0.0, 0.0364),
    "rpy": (0.0, 0.0, 0.0),
}
PROVISIONAL_CAM_BRACKET_BOX_LINK6: dict[str, tuple[float, ...]] = {
    "size_m": (0.118, 0.100, 0.096),
    "xyz_m": (0.082, 0.0, 0.052),
    "rpy": (0.0, 0.0, 0.0),
}


def _eef_position(robot: Any, q: np.ndarray) -> Optional[np.ndarray]:
    """Best-effort TCP position for either ArmPlanner or rs_kinematics RobotModel."""
    try:
        if hasattr(robot, "fk"):
            return np.asarray(robot.fk(q), dtype=np.float64)[:3, 3]
        if hasattr(robot, "placement"):
            return np.asarray(robot.placement(q, "gripper_end").translation, dtype=np.float64)
    except Exception:
        return None
    return None


def densify_joint_traj(q_traj: np.ndarray, *, step_deg: float = 2.0,
                       max_eef_step_m: Optional[float] = None,
                       robot: Any = None, max_subdiv: int = 64) -> np.ndarray:
    """Linearly subdivide a joint path so adjacent samples satisfy step budgets.

    ``step_deg`` bounds the maximum per-segment joint increment. When ``robot``
    and ``max_eef_step_m`` are supplied, the endpoint TCP displacement is also
    bounded. ``max_subdiv`` is the per-input-segment subdivision cap; endpoints
    are preserved exactly.
    """
    pts = np.asarray(q_traj, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2 or pts.shape[0] == 0 or not np.all(np.isfinite(pts)):
        raise ValueError("q_traj must be a finite (N, nq) array")
    if len(pts) < 2:
        return pts.copy()
    step_rad = math.radians(float(step_deg))
    if not math.isfinite(step_rad) or step_rad <= 0.0:
        raise ValueError(f"step_deg must be positive, got {step_deg}")
    if max_eef_step_m is not None:
        max_eef_step_m = float(max_eef_step_m)
        if not math.isfinite(max_eef_step_m) or max_eef_step_m <= 0.0:
            raise ValueError(f"max_eef_step_m must be positive, got {max_eef_step_m}")
        if robot is None:
            raise ValueError("max_eef_step_m requires robot")
    max_subdiv = max(1, int(max_subdiv))
    out = [pts[0].copy()]
    for i in range(len(pts) - 1):
        qa, qb = pts[i], pts[i + 1]
        dq = float(np.max(np.abs(qb - qa)))
        n = int(math.ceil(dq / step_rad)) if dq > 0.0 else 1
        if max_eef_step_m is not None:
            pa = _eef_position(robot, qa)
            pb = _eef_position(robot, qb)
            if pa is not None and pb is not None:
                dist = float(np.linalg.norm(pb - pa))
                n = max(n, int(math.ceil(dist / max_eef_step_m)) if dist > 0.0 else 1)
        n = min(max_subdiv, max(1, n))
        seg = [qa + (qb - qa) * (float(k) / float(n)) for k in range(n + 1)]
        if max_eef_step_m is not None and len(seg) > 1:
            for _ in range(8):
                pos = [_eef_position(robot, q) for q in seg]
                bad = [k for k in range(len(seg) - 1)
                       if pos[k] is not None and pos[k + 1] is not None
                       and float(np.linalg.norm(pos[k + 1] - pos[k])) > max_eef_step_m + 1e-12]
                if not bad or len(seg) - 1 >= max_subdiv or len(seg) - 1 + len(bad) > max_subdiv:
                    break
                refined = [seg[0]]
                for k in range(len(seg) - 1):
                    if k in bad:
                        refined.append(seg[k] + (seg[k + 1] - seg[k]) * 0.5)
                    refined.append(seg[k + 1])
                seg = refined
        out.extend(row.copy() for row in seg[1:])
    return np.asarray(out, dtype=np.float64)


def attach_held_object_box(cm: Any, robot: Any, size_m: Sequence[float],
                           T_obj_in_gripper: Optional[np.ndarray] = None, *,
                           tcp_offset_m: Sequence[float] = (0.0, 0.0, 0.0),
                           rpy: Sequence[float] = (0.0, 0.0, 0.0),
                           exempt_geom_names: Sequence[str] = ("gripper_left_0", "gripper_right_0")) -> int:
    """Attach a held-object box at gripper_end with narrow contact exemptions.

    ``T_obj_in_gripper`` is the measured object-box pose in the gripper_end
    frame (alternatively ``tcp_offset_m`` + ``rpy``). Only the explicit finger
    contact geometries in ``exempt_geom_names`` are allowed to touch it;
    gripper_end, the camera bracket and every arm link remain active so a high
    or shifted object cannot silently pass through the hand/wrist.
    """
    import pinocchio as pin
    from pinocchio import hppfcl

    size = np.asarray(size_m, dtype=np.float64)
    if size.shape != (3,) or np.any(size <= 0) or not np.all(np.isfinite(size)):
        raise ValueError(f"held object needs positive finite size_m[3], got {size_m}")
    if T_obj_in_gripper is not None:
        T_local = np.asarray(T_obj_in_gripper, dtype=np.float64)
        if T_local.shape != (4, 4) or not np.all(np.isfinite(T_local)):
            raise ValueError("T_obj_in_gripper must be a finite 4x4 matrix")
        R_obj = np.asarray(T_local[:3, :3], dtype=np.float64)
        p_obj = np.asarray(T_local[:3, 3], dtype=np.float64)
    else:
        p_obj = np.asarray(tcp_offset_m, dtype=np.float64)
        rpy_arr = np.asarray(rpy, dtype=np.float64)
        if p_obj.shape != (3,) or rpy_arr.shape != (3,) or \
                not np.all(np.isfinite(p_obj)) or not np.all(np.isfinite(rpy_arr)):
            raise ValueError("tcp_offset_m and rpy must be finite length-3 vectors")
        R_obj = pin.rpy.rpyToMatrix(*rpy_arr)
    frame = robot.model.frames[robot.fid["gripper_end"]]
    jid = int(frame.parentJoint)
    if robot.model.names[jid] != "joint6":
        raise ValueError(f"gripper_end parent joint must be joint6, got {robot.model.names[jid]}")
    # GeometryObject.placement is expressed in the parent-joint frame. The URDF
    # fixed joint joint6->gripper_end must therefore pre-compose the measured
    # gripper-frame object transform.
    placement = frame.placement * pin.SE3(R_obj, p_obj)
    existing = {go.name for go in cm.geom.geometryObjects}
    name = "held_object"
    if name in existing:
        suffix = 2
        while f"held_object_{suffix}" in existing:
            suffix += 1
        name = f"held_object_{suffix}"
    go = pin.GeometryObject(name, jid, robot.fid["gripper_end"], placement,
                            hppfcl.Box(*size))
    oid = int(cm.geom.addGeometryObject(go))
    exempt = tuple(str(v) for v in exempt_geom_names)
    disabled = list(cm.disabled_pairs)
    keep = []
    for k in range(int(cm.geom.ngeoms) - 1):
        idx = len(cm.geom.collisionPairs)
        cm.geom.addCollisionPair(pin.CollisionPair(int(k), oid))
        other = str(cm.geom.geometryObjects[k].name)
        if other in exempt:
            disabled.append(((other, name), "explicit held-object finger contact surface"))
        else:
            keep.append(idx)
    cm.disabled_pairs = tuple(disabled)
    cm.active = np.concatenate([cm.active, np.asarray(keep, dtype=np.int64)])
    cm.gdata = pin.GeometryData(cm.geom)
    return oid


# ---------------------------------------------------------------------------
# Planner (private pinocchio model)
# ---------------------------------------------------------------------------

@dataclass
class MotionLimits:
    dt: float = 0.01
    # generation targets
    demo_joint_vel: float = 0.45      # rad/s peak (min-jerk) for demo J moves
    demo_joint_acc: float = 1.0       # rad/s^2 peak
    exec_joint_vel: float = 0.60
    exec_joint_acc: float = 1.5
    approach_lin_vel: float = 0.03    # m/s peak, raised->pregrasp->grasp
    lift_lin_vel: float = 0.04        # m/s peak, lift after close
    ang_vel: float = 0.30             # rad/s peak for Cartesian segments
    retreat_scale: float = 0.6        # retreat / abort speeds = scale * exec
    min_segment_s: float = 1.5
    # hard verification limits (every trajectory is refused above these)
    max_joint_step_deg: float = 1.0   # per dt sample
    max_joint_vel: float = 1.0        # rad/s
    max_joint_acc: float = 4.0        # rad/s^2
    end_margin_deg: float = 10.0      # IK endpoints
    path_margin_deg: float = 5.0      # every sample
    finger_clearance_m: float = 0.005
    body_clearance_m: float = 0.02    # camera, wrist links, gripper housing
    line_tol_m: float = 0.003         # joint-interp fallback for C segments
    line_tol_deg: float = 3.0
    branch_tol_deg: float = 45.0      # |q_grasp - q_taught| per joint
    # none | j1_first — split home<->pose joint moves at a mid waypoint so J1
    # turns alone (arm stays folded) instead of swinging while J2..J6 unfold.
    joint_staging: str = "none"
    # cartesian: CLIK straight line (default; trajectories unchanged).
    # joint_if_straight: approach tries a joint-space min-jerk first and
    # keeps it only when the TCP stays inside line_tol_m / line_tol_deg.
    approach_method: str = "cartesian"


class ArmPlanner:
    """IK / FK / trajectory generation + verification on a private model."""

    def __init__(self, T_hand_eye: Optional[np.ndarray], limits: MotionLimits, finger: FingerGeom,
                 table_z_fn: Callable[[float, float], float], model: Any = None, n: int = 6,
                 collision_cfg: Optional[dict[str, Any]] = None) -> None:
        import pinocchio as pin
        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams
        from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame, load_robot_model
        from reBotArm_control_py.trajectory import IKParams as ClikIKParams

        self.pin = pin
        self.model = model if model is not None else load_robot_model()
        self.data = self.model.createData()
        self.fid = self.model.getFrameId(get_end_effector_frame())
        self.n = n
        self.lo = np.asarray(self.model.lowerPositionLimit[:n], dtype=np.float64)
        self.hi = np.asarray(self.model.upperPositionLimit[:n], dtype=np.float64)
        # identical to RebotArmEndPose's solvers
        self.ik_params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
        self.clik_params = ClikIKParams(max_iter=200, tolerance=1e-4, damping=1e-6, step_size=0.8)
        self.T_he = None if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64)
        self.lim = limits
        self.finger = finger
        self.finger_local = finger.points_local()
        self.table_z_fn = table_z_fn
        self.body_fids = [self.model.getFrameId(nm) for nm in ("link5", "link6") if self.model.existFrame(nm)]
        # gripper housing between the finger bases and link6 (local tool frame:
        # x along the jaw axis, z along the open/close axis). Conservative
        # joint-axis proxy points for the body-clearance metric.
        self.housing_local = np.array([[-0.08, 0.0, 0.0],
                                      [-0.12, 0.0, 0.0]])
        # mesh collision checking (utils/rs_kinematics, restored from
        # backup/pre-purge-20261107). Built lazily — planning must never
        # fail just because collision geometry cannot load.
        cc = dict(collision_cfg or {})
        self._col_enabled = bool(cc.get("enabled", False))
        self._col_bracket = cc.get("camera_bracket")          # None = UNMEASURED
        self._col_step_deg = float(cc.get("sample_step_deg", 1.0))
        self._col_use_cpp = bool(cc.get("cpp_collision", False))
        self._col_cpp_core: Any = None
        self._cm = None           # CollisionModel once built
        self._col_robot = None    # RobotModel behind it
        self._col_error: Optional[str] = None

    # -- kinematics --------------------------------------------------------
    def _pad(self, q: np.ndarray) -> np.ndarray:
        qq = np.zeros(self.model.nq)
        qq[: self.n] = np.asarray(q, dtype=np.float64)[: self.n]
        return qq

    def fk(self, q: np.ndarray) -> np.ndarray:
        self.pin.framesForwardKinematics(self.model, self.data, self._pad(q))
        return self.data.oMf[self.fid].homogeneous.copy()

    def margin_deg(self, q: np.ndarray) -> float:
        q = np.asarray(q)[: self.n]
        return float(np.degrees(np.min(np.minimum(q - self.lo, self.hi - q))))

    def wrap_j6(self, q: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """J6 representation (+-2pi) closest to ref that stays in limits."""
        q = np.asarray(q, dtype=np.float64).copy()
        best = q[5]
        for k in (-1, 1):
            c = q[5] + k * 2.0 * math.pi
            if self.lo[5] <= c <= self.hi[5] and abs(c - ref[5]) < abs(best - ref[5]):
                best = c
        q[5] = best
        return q

    def ik(self, T: np.ndarray, seeds: Sequence[np.ndarray], prefer: np.ndarray,
           margin_deg: Optional[float] = None) -> tuple[Optional[np.ndarray], dict[str, Any]]:
        """Single-seeded solves (like move_to_traj) from each seed; keep the
        valid solution closest (max-abs) to `prefer`."""
        from reBotArm_control_py.kinematics.inverse_kinematics import pos_rot_to_se3, solve_ik

        m = self.lim.end_margin_deg if margin_deg is None else margin_deg
        tgt = pos_rot_to_se3(np.asarray(T[:3, 3], dtype=np.float64).copy(), np.asarray(T[:3, :3], dtype=np.float64).copy())
        best, best_d, tried = None, float("inf"), []
        for s in seeds:
            if s is None:
                continue
            r = solve_ik(self.model, self.data, self.fid, tgt, np.asarray(s, dtype=np.float64)[: self.n],
                         self.ik_params, controlled_joints=self.n)
            if not r.success:
                tried.append("no_converge")
                continue
            q = self.wrap_j6(np.asarray(r.q[: self.n], dtype=np.float64), prefer)
            Tq = self.fk(q)
            if np.linalg.norm(Tq[:3, 3] - T[:3, 3]) > 1e-3 or _rot_err_deg(Tq[:3, :3], T[:3, :3]) > 0.5:
                tried.append("fk_mismatch")
                continue
            if self.margin_deg(q) < m:
                tried.append(f"margin {self.margin_deg(q):.1f}<{m:.0f}deg")
                continue
            d = float(np.max(np.abs(q - prefer)))
            tried.append("ok")
            if d < best_d:
                best, best_d = q, d
        return best, {"tried": tried}

    # -- multi-solution IK ----------------------------------------------------
    def _extra_ik_seeds(self, q_seed: np.ndarray) -> list[np.ndarray]:
        """Deterministic extra seeds, ported from
        backup/pre-purge-20261107:scripts/rs_kinematics/solve.py
        _deterministic_extra_seeds: mid-range pose, mirror-j1, bias-j23.
        No locked joints here (ArmPlanner never locks)."""
        mid = 0.5 * (self.lo + self.hi)
        out = [mid.copy()]
        m = mid.copy()
        m[0] = -q_seed[0] if self.lo[0] <= -q_seed[0] <= self.hi[0] else mid[0]
        out.append(m)
        m = mid.copy()
        m[1], m[2] = 0.7 * self.hi[1], 0.35 * self.hi[2]
        out.append(m)
        return out

    def task_sv_min(self, q: np.ndarray) -> float:
        """Min sigma of the scaled 6-dof task Jacobian at q — same unit
        convention as the tag's task_jacobian: position rows /0.30 m so all
        rows are angle-equivalent (rs_kinematics.TASK_POS_SCALE_M)."""
        pin = self.pin
        J = pin.computeFrameJacobian(self.model, self.data, self._pad(q),
                                     self.fid, pin.LOCAL_WORLD_ALIGNED)
        J = np.asarray(J[:, : self.n], dtype=np.float64)
        J[:3] /= 0.30
        sv = np.linalg.svd(J, compute_uv=False)
        return float(sv[-1]) if sv.size else 0.0

    def ik_all(self, T: np.ndarray, seeds: Sequence[np.ndarray],
               prefer: np.ndarray, margin_deg: Optional[float] = None,
               dedup_tol_deg: float = 2.0, extra_seeds: int = 3,
               max_solutions: int = 8) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Every valid, deduplicated IK solution for one T (ik() stays
        single-solution). Seeds = caller seeds + _extra_ik_seeds (the tag's
        deterministic set). Out-of-limit seeds are clamped, not refused —
        unlike tag solve_ik — and recorded in info['clamped']. Same validity
        gate as ik(): converge, FK within 1 mm / 0.5 deg, joint margin.
        Solutions carry sv_min / near_singular (0.02 eps, tag SINGULAR_EPS)
        for scoring, sorted by distance to prefer."""
        from reBotArm_control_py.kinematics.inverse_kinematics import pos_rot_to_se3, solve_ik

        prefer = np.asarray(prefer, dtype=np.float64)[: self.n]
        m = self.lim.end_margin_deg if margin_deg is None else margin_deg
        tgt = pos_rot_to_se3(np.asarray(T[:3, 3], dtype=np.float64).copy(), np.asarray(T[:3, :3], dtype=np.float64).copy())
        named_seeds = [(f"seed{i}", s) for i, s in enumerate(seeds)]
        named_seeds += [(f"extra:{nm}", s) for nm, s in
                        zip(("mid-range", "mirror-j1", "bias-j23"),
                            self._extra_ik_seeds(prefer))][: max(0, int(extra_seeds))]
        tried, clamped, sols = [], [], []
        for name, s in named_seeds:
            if s is None:
                continue
            s = np.asarray(s, dtype=np.float64)[: self.n]
            if not np.all(np.isfinite(s)):
                tried.append(f"{name}:non_finite")
                continue
            sc = np.minimum(np.maximum(s, self.lo), self.hi)
            if not np.array_equal(sc, s):
                clamped.append(name)
            r = solve_ik(self.model, self.data, self.fid, tgt, sc,
                         self.ik_params, controlled_joints=self.n)
            if not r.success:
                tried.append(f"{name}:no_converge")
                continue
            q = self.wrap_j6(np.asarray(r.q[: self.n], dtype=np.float64), prefer)
            Tq = self.fk(q)
            if np.linalg.norm(Tq[:3, 3] - T[:3, 3]) > 1e-3 or _rot_err_deg(Tq[:3, :3], T[:3, :3]) > 0.5:
                tried.append(f"{name}:fk_mismatch")
                continue
            mg = self.margin_deg(q)
            if mg < m:
                tried.append(f"{name}:margin {mg:.1f}<{m:.0f}deg")
                continue
            sv = self.task_sv_min(q)
            sols.append({"q": q, "seed": name, "margin_deg": mg,
                         "sv_min": sv, "near_singular": sv < 0.02,
                         "dq_prefer": float(np.max(np.abs(q - prefer)))})
            tried.append(f"{name}:ok")
        # dedup at dedup_tol_deg, nearest-to-prefer first (tag
        # solve_ik_candidates uses the same 2 deg radius)
        sols.sort(key=lambda s: s["dq_prefer"])
        kept = []
        for s in sols:
            if all(float(np.max(np.abs(s["q"] - k["q"]))) >= math.radians(dedup_tol_deg) for k in kept):
                kept.append(s)
            else:
                s["dedup"] = True
        info = {"tried": tried, "clamped": clamped,
                "n_attempts": len(tried), "n_solutions": len(kept)}
        return kept[: max_solutions], info

    def check_points(self, q: np.ndarray) -> dict[str, float]:
        """Clearance of every checked body point above the table (m)."""
        self.pin.framesForwardKinematics(self.model, self.data, self._pad(q))
        T = self.data.oMf[self.fid].homogeneous
        R, p = T[:3, :3], T[:3, 3]
        tz = self.table_z_fn
        fp = p + self.finger_local @ R.T
        finger = min(float(v[2] - tz(float(v[0]), float(v[1]))) for v in fp)
        body = []
        for v in (p + self.housing_local @ R.T):
            body.append(float(v[2] - tz(float(v[0]), float(v[1]))))
        for f in self.body_fids:
            v = self.data.oMf[f].translation
            body.append(float(v[2] - tz(float(v[0]), float(v[1]))))
        out = {"finger": finger, "body": min(body)}
        if self.T_he is not None:
            c = (T @ self.T_he)[:3, 3]
            out["camera"] = float(c[2] - tz(float(c[0]), float(c[1])))
        return out

    # -- mesh collision -----------------------------------------------------
    # Geometry-object name filters for scene checks. base_link is bolted to
    # the table stand: the tabletop box always intersects it, so table vs
    # base_link is structural, not a collision. Finger links are exempt only
    # where the caller says the jaw may surround the block (approach).
    _SCENE_SKIP_NAMES = ("base_link",)
    _FINGER_NAMES = ("gripper_left", "gripper_right")

    def _ensure_collision_model(self) -> bool:
        """Lazy CollisionModel on the same RS URDF. gripper_q models the
        fingers ~8 cm apart — the state the driver actually approaches
        with. Returns False (and records _col_error) when the geometry
        cannot load; planning then proceeds UNCHECKED, loudly."""
        if self._cm is not None or self._col_error is not None:
            return self._cm is not None
        try:
            from .rs_kinematics import CollisionModel, RobotModel
        except ImportError:  # pragma: no cover - flat import inside utils/
            from rs_kinematics import CollisionModel, RobotModel
        try:
            self._col_robot = RobotModel(gripper_q=(0.04, 0.04))
            # Unmeasured bracket stays an explicit gap (MISSING_GEOMETRY),
            # never an implied pass. Once measured it is attached on link6.
            missing = () if self._col_bracket else None
            self._cm = (CollisionModel(self._col_robot) if missing is None
                        else CollisionModel(self._col_robot, missing_geometry=missing))
            if self._col_bracket:
                self._attach_bracket(dict(self._col_bracket))
            if self._cm.geom is None:
                self._col_error = f"collision geom load failed: {self._cm.load_error}"
                self._cm = None
        except Exception as exc:
            self._cm = None
            self._col_error = f"collision model unavailable: {exc}"
        return self._cm is not None

    def _attach_bracket(self, spec: dict[str, Any]) -> None:
        """Camera-bracket box on link6 (upstream URDF is provenance-locked,
        so the geometry is added programmatically). spec: {size_m:[x,y,z],
        xyz_m:[..], rpy:[..]} in the link6 frame. hppfcl.Box takes FULL edge
        lengths. The rigidly mounted bracket excludes same-joint and adjacent-
        joint structural-contact pairs; every other pair stays monitored."""
        pin, cm, robot = self.pin, self._cm, self._col_robot
        from pinocchio import hppfcl
        size = np.asarray(spec.get("size_m"), dtype=np.float64)
        xyz = np.asarray(spec.get("xyz_m"), dtype=np.float64)
        rpy = np.asarray(spec.get("rpy", [0.0, 0.0, 0.0]), dtype=np.float64)
        if size.shape != (3,) or xyz.shape != (3,) or rpy.shape != (3,) or np.any(size <= 0):
            raise ValueError(f"camera_bracket needs positive size_m[3]+xyz_m[3], got {spec}")
        if not (np.all(np.isfinite(size)) and np.all(np.isfinite(xyz)) and np.all(np.isfinite(rpy))):
            raise ValueError(f"camera_bracket spec must be finite, got {spec}")
        frame = robot.model.frames[robot.fid["link6"]]
        jid = int(frame.parentJoint)
        if robot.model.names[jid] != "joint6":
            raise ValueError(f"link6 parent joint must be joint6, got {robot.model.names[jid]}")
        go = pin.GeometryObject("camera_bracket", jid, robot.fid["link6"],
                                pin.SE3(pin.rpy.rpyToMatrix(*rpy), xyz),
                                hppfcl.Box(*size))
        oid = int(cm.geom.addGeometryObject(go))
        parents = list(robot.model.parents)
        nq_per = [robot.model.joints[j].nq for j in range(len(robot.model.joints))]
        disabled = list(cm.disabled_pairs)
        keep = []
        for k in range(int(cm.geom.ngeoms) - 1):
            pair = pin.CollisionPair(int(k), oid)
            idx = len(cm.geom.collisionPairs)
            cm.geom.addCollisionPair(pair)
            ja = int(cm.geom.geometryObjects[k].parentJoint)
            jb = jid
            if ja == jb:
                reason = "same joint as rigidly mounted camera_bracket (structural)"
                disabled.append(((cm.geom.geometryObjects[k].name, "camera_bracket"), reason))
            elif abs(ja - jb) <= 1 or parents[jb] == ja or parents[ja] == jb:
                if parents[jb] == ja or parents[ja] == jb:
                    child = jb if parents[jb] == ja else ja
                else:
                    child = max(ja, jb)
                reason = (f"fixed joint '{robot.model.names[child]}' (rigid)"
                          if nq_per[child] == 0
                          else f"adjacent links sharing '{robot.model.names[child]}'")
                disabled.append(((cm.geom.geometryObjects[k].name, "camera_bracket"), reason))
            else:
                keep.append(idx)
        cm.disabled_pairs = tuple(disabled)
        cm.active = np.concatenate([cm.active, np.asarray(keep, dtype=np.int64)])
        cm.gdata = pin.GeometryData(cm.geom)

    def attach_held_object_box(self, cm: Any, robot: Any, size_m: Sequence[float],
                               T_obj_in_gripper: Optional[np.ndarray] = None, *,
                               tcp_offset_m: Sequence[float] = (0.0, 0.0, 0.0),
                               rpy: Sequence[float] = (0.0, 0.0, 0.0),
                               exempt_geom_names: Sequence[str] = ("gripper_left_0", "gripper_right_0")) -> int:
        """Attach a held-object box at gripper_end with narrow contact exemptions.

        ``T_obj_in_gripper`` is the measured object-box pose in the gripper_end
        frame (alternatively ``tcp_offset_m`` + ``rpy``). Only the explicit
        finger contact geometries in ``exempt_geom_names`` are allowed to touch
        it; gripper_end, the camera bracket and every arm link remain active so
        a high or shifted object cannot silently pass through the hand/wrist.
        Returns the new geometry object id.
        """
        return attach_held_object_box(
            cm, robot, size_m, T_obj_in_gripper,
            tcp_offset_m=tcp_offset_m, rpy=rpy, exempt_geom_names=exempt_geom_names,
        )

    def _collision_check_q(self, q: np.ndarray, scene: Any,
                           block_mode: str = "none") -> list[str]:
        """Hit list at one configuration: self pairs + scene objects with
        per-name filters. block_mode: 'all' | 'no_fingers' | 'none'."""
        from pinocchio import hppfcl
        cm = self._cm
        cm._update(np.asarray(q, dtype=np.float64))
        geom, gdata = cm.geom, cm.gdata
        hits = []
        for k in cm.active:
            pair = geom.collisionPairs[int(k)]
            result = hppfcl.CollisionResult()
            if hppfcl.collide(geom.geometryObjects[pair.first].geometry,
                              gdata.oMg[pair.first],
                              geom.geometryObjects[pair.second].geometry,
                              gdata.oMg[pair.second],
                              hppfcl.CollisionRequest(), result):
                hits.append(f"{geom.geometryObjects[pair.first].name}"
                            f"<->{geom.geometryObjects[pair.second].name}")
        if scene is not None:
            pin = self.pin
            for name, obj, T in scene.objects:
                is_block = name == "block"
                if is_block and block_mode == "none":
                    continue
                se3 = pin.SE3(np.asarray(T[:3, :3]), np.asarray(T[:3, 3]))
                for go in geom.geometryObjects:
                    gn = go.name
                    if gn.startswith(self._SCENE_SKIP_NAMES):
                        continue
                    if is_block and block_mode == "no_fingers" and \
                            gn.startswith(self._FINGER_NAMES):
                        continue
                    result = hppfcl.CollisionResult()
                    if hppfcl.collide(obj, se3, go.geometry,
                                      gdata.oMg[geom.getGeometryId(go.name)],
                                      hppfcl.CollisionRequest(), result):
                        hits.append(f"{name}<->{gn}")
        return hits

    @staticmethod
    def _scene_to_cpp_specs(scene: Any) -> list[dict[str, Any]]:
        """Convert rs_kinematics.Scene objects to C++ Coal collision specs (fail-closed)."""
        if scene is None:
            return []
        specs: list[dict[str, Any]] = []
        for name, obj, T in getattr(scene, "objects", ()):
            T_mat = np.asarray(T, dtype=np.float64)
            if T_mat.shape != (4, 4) or not np.all(np.isfinite(T_mat)):
                raise ValueError(f"scene object {name!r} transform must be finite 4x4")
            if hasattr(obj, "halfSide"):
                half = np.asarray(obj.halfSide, dtype=np.float64)
                if half.shape != (3,) or np.any(half <= 0) or not np.all(np.isfinite(half)):
                    raise ValueError(f"scene box {name!r} has invalid halfSide")
                specs.append({"name": str(name), "kind": "box", "size_m": 2.0 * half, "T": T_mat})
            elif hasattr(obj, "radius"):
                rad = float(obj.radius)
                if not math.isfinite(rad) or rad <= 0.0:
                    raise ValueError(f"scene sphere {name!r} has invalid radius {rad!r}")
                specs.append({"name": str(name), "kind": "sphere", "radius": rad, "T": T_mat})
            else:
                raise ValueError(f"unsupported FCL scene object type for {name!r}: {type(obj).__name__}")
        return specs

    def _ensure_cpp_collision_model(self) -> Any:
        """Lazily build and cache C++ IkPlannerCore with Pinocchio+Coal collision geometry."""
        if self._col_cpp_core is not None:
            return self._col_cpp_core
        from utils import cpp_backend as _cppb
        if not _cppb.is_available() or not _cppb.planner_has("check_collision_traj_batch"):
            raise RuntimeError(
                "cpp_collision=True requested, but cpp_core._rebot_cpp_core lacks "
                "check_collision_traj_batch (rebuild cpp_core; fail-closed)"
            )
        from cpp_core import _rebot_cpp_core as C
        from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame
        try:
            from .rs_kinematics.model import resolve_urdf
        except ImportError:  # pragma: no cover - flat import inside utils/
            from rs_kinematics.model import resolve_urdf

        urdf_path, pkg_dirs, _ = resolve_urdf(getattr(self, "_model_path", None) or None)
        core = C.IkPlannerCore(str(urdf_path), str(get_end_effector_frame()), self.n, {}, 0.0)
        bracket_spec = dict(self._col_bracket) if self._col_bracket else None
        core.init_collision_model(
            list(pkg_dirs),
            np.array([0.04, 0.04], dtype=np.float64),
            bracket_spec,
        )
        self._col_cpp_core = core
        return core

    def check_collision_traj(self, pts: np.ndarray, scene: Any,
                             block_mode: str = "none",
                             step_deg: Optional[float] = None,
                             *, fail_on_unchecked: bool = False,
                             interpolate: bool = False,
                             use_cpp: Optional[bool] = None) -> tuple[bool, dict[str, Any]]:
        """Mesh-collision gate over a generated trajectory.

        Backward-compatible default: sample every config within ~step_deg of
        the previous checked one (endpoints always included) and record, but do
        not reject, an unavailable model. ``interpolate=True`` first densifies
        the path and then checks every densified sample, closing the sparse-
        endpoint gap; ``fail_on_unchecked=True`` makes disabled/missing/
        incomplete collision geometry an explicit failure instead of an
        unchecked pass. ``use_cpp=True`` (or ``collision_cfg['cpp_collision']=True``)
        dispatches the trajectory sweep to C++ ``IkPlannerCore.check_collision_traj_batch``.
        """
        want_cpp = self._col_use_cpp if use_cpp is None else bool(use_cpp)
        info: dict[str, Any] = {"checked": 0, "hits": []}
        if not self._col_enabled:
            info["skipped"] = "collision check disabled"
            info["unchecked"] = True
            return (False, info) if fail_on_unchecked else (True, info)
        if want_cpp:
            pts_arr = np.asarray(pts, dtype=np.float64)
            if pts_arr.ndim != 2 or len(pts_arr) == 0 or not np.all(np.isfinite(pts_arr)):
                raise ValueError("collision trajectory must be a finite (N, nq) array")
            core = self._ensure_cpp_collision_model()
            if fail_on_unchecked and core.collision_missing_geometry:
                info["skipped"] = "incomplete collision geometry: wrist camera + bracket geometry not in URDF"
                info["unchecked"] = True
                return False, info
            step_deg_val = self._col_step_deg if step_deg is None else float(step_deg)
            scene_specs = self._scene_to_cpp_specs(scene)
            return core.check_collision_traj_batch(
                pts_arr, scene_specs, block_mode, step_deg_val, bool(interpolate),
            )
        if not self._ensure_collision_model():
            info["skipped"] = self._col_error
            info["unchecked"] = True
            return (False, info) if fail_on_unchecked else (True, info)
        if fail_on_unchecked and getattr(self._cm, "missing_geometry", ()):
            info["skipped"] = "incomplete collision geometry: " + "; ".join(self._cm.missing_geometry)
            info["unchecked"] = True
            return False, info
        pts = np.asarray(pts, dtype=np.float64)
        if pts.ndim != 2 or len(pts) == 0 or not np.all(np.isfinite(pts)):
            raise ValueError("collision trajectory must be a finite (N, nq) array")
        step_deg_val = self._col_step_deg if step_deg is None else float(step_deg)
        if interpolate:
            pts = densify_joint_traj(pts, step_deg=step_deg_val)
            info["densified"] = int(len(pts))
            idxs = list(range(len(pts)))
        else:
            idxs = [0]
            step = math.radians(step_deg_val)
            for i in range(1, len(pts)):
                if float(np.max(np.abs(pts[i] - pts[idxs[-1]]))) >= step or i == len(pts) - 1:
                    idxs.append(i)
        info["checked"] = len(idxs)
        for i in idxs:
            hits = self._collision_check_q(pts[i], scene, block_mode)
            if hits:
                info["hits"] += [f"{h} @sample{i}" for h in hits[:4]]
                info["first_sample"] = i
                return False, info
        return True, info

    # -- trajectory generation --------------------------------------------
    def _joint_T(self, q0: np.ndarray, q1: np.ndarray, vel: float, acc: float) -> float:
        """Segment duration from the peak-velocity (1.875 dq/T) and
        peak-acceleration (5.774 dq/T^2) of min-jerk, driven by the largest
        joint displacement."""
        dq = float(np.max(np.abs(np.asarray(q1, dtype=np.float64)[: self.n]
                                   - np.asarray(q0, dtype=np.float64)[: self.n])))
        return max(self.lim.min_segment_s, 1.875 * dq / vel,
                   math.sqrt(5.774 * dq / acc) if dq > 0 else 0.0)

    def joint_segment(self, q0: np.ndarray, q1: np.ndarray, vel: float, acc: float,
                      T_s: Optional[float] = None) -> np.ndarray:
        """Minimum-jerk joint interpolation; duration from _joint_T unless an
        explicit T_s is given (staged_joint_segment's j1 stage)."""
        q0 = np.asarray(q0, dtype=np.float64)[: self.n]
        q1 = np.asarray(q1, dtype=np.float64)[: self.n]
        T = self._joint_T(q0, q1, vel, acc) if T_s is None else float(T_s)
        return _min_jerk(q0, q1, T, self.lim.dt)

    def staged_joint_segment(self, q0: np.ndarray, q1: np.ndarray, vel: float, acc: float,
                             outbound: bool) -> tuple[np.ndarray, list[tuple[str, int]]]:
        """Joint move split at a mid waypoint (the j1_first staging policy):
          outbound (leave home) — stage 'j1' turns J1 alone while J2..J6 hold
            the start pose, then stage 'arm' moves J2..J6 while J1 holds;
          inbound (return home) — 'arm' folds first, 'j1' swings last.
        Each stage is a plain joint_segment at the same vel/acc, sharing its
        end row with the next stage's start (zero speed at the junction) —
        except the J1 stage, which is timed by the WHOLE-segment duration so
        J1's velocity/acceleration profile is identical to the unstaged
        motion (the staging A/B then isolates 'moves together with the arm'
        as the only difference). A stage whose travel is under 1e-6 rad is
        skipped. Returns (concatenated pts, [(stage_name, start_row)])."""
        q0 = np.asarray(q0, dtype=np.float64)[: self.n]
        q1 = np.asarray(q1, dtype=np.float64)[: self.n]
        T_full = self._joint_T(q0, q1, vel, acc)
        order = (("j1", (0,)), ("arm", tuple(range(1, self.n)))) if outbound \
            else (("arm", tuple(range(1, self.n))), ("j1", (0,)))
        parts: list[np.ndarray] = []
        stages: list[tuple[str, int]] = []
        qa = q0
        for name, idxs in order:
            qb = qa.copy()
            qb[list(idxs)] = q1[list(idxs)]
            if float(np.max(np.abs(qb - qa))) < 1e-6:
                continue
            stages.append((name, sum(len(p) - 1 for p in parts)))
            parts.append(self.joint_segment(qa, qb, vel, acc,
                                            T_s=T_full if name == "j1" else None))
            qa = qb
        if not parts:
            return self.joint_segment(q0, q1, vel, acc), [("all", 0)]
        pts = parts[0] if len(parts) == 1 \
            else np.vstack([parts[0]] + [p[1:] for p in parts[1:]])
        return pts, stages

    def _line_deviation(self, pts: np.ndarray, T0: np.ndarray, T1: np.ndarray,
                        ang: float) -> tuple[float, float]:
        """Max TCP distance (m) to the straight segment, and max attitude
        change (deg) from the start pose.

        Attitude is measured only when the commanded motion itself has no
        rotation (ang < 1e-3 rad). Approach holds orientation, so a
        joint-space shortcut must not twist the gripper. A segment that is
        supposed to rotate skips that test, the same way the old fallback did."""
        dev_m, dev_deg = 0.0, 0.0
        a, b = T0[:3, 3], T1[:3, 3]
        ab = b - a
        L2 = float(ab @ ab)
        for q in pts[:: max(1, len(pts) // 60)]:
            Tq = self.fk(q)
            t = float(np.clip(((Tq[:3, 3] - a) @ ab) / L2, 0.0, 1.0)) if L2 > 1e-12 else 0.0
            dev_m = max(dev_m, float(np.linalg.norm(Tq[:3, 3] - (a + t * ab))))
            dev_deg = max(dev_deg, _rot_err_deg(Tq[:3, :3], T0[:3, :3]) if ang < 1e-3 else 0.0)
        return dev_m, dev_deg

    def cart_segment(self, q0: np.ndarray, T1: np.ndarray, lin_vel: float,
                     ang_vel: Optional[float] = None,
                     col_scene: Any = None, col_block: str = "none",
                     prefer_joint: bool = False) -> tuple[Optional[np.ndarray], dict[str, Any]]:
        """Straight SE(3) line from FK(q0) to T1 (CLIK, same as the SDK);
        retried longer when velocity limits are exceeded; falls back to
        joint interpolation between IK endpoints when that stays on the
        line within line_tol. col_* are forwarded to verify().

        prefer_joint (approach only, approach_method joint_if_straight):
        try that joint interpolation first. Accept it when it stays inside
        line_tol and passes verify (method joint_straight); otherwise run
        the CLIK path below unchanged."""
        from reBotArm_control_py.trajectory import TrajPlanParams, TrajProfile, plan_cartesian_geodesic_trajectory, track_trajectory

        ang_vel = self.lim.ang_vel if ang_vel is None else ang_vel
        q0 = np.asarray(q0, dtype=np.float64)[: self.n]
        T0 = self.fk(q0)
        dist = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        ang = math.radians(_rot_err_deg(T0[:3, :3], T1[:3, :3]))
        T = max(self.lim.min_segment_s, 1.875 * dist / lin_vel, 1.875 * ang / ang_vel)
        info: dict[str, Any] = {"dist_m": dist, "rot_deg": math.degrees(ang)}
        if prefer_joint:
            qj, _ = self.ik(T1, [q0], prefer=q0, margin_deg=self.lim.path_margin_deg)
            if qj is None:
                info["joint_straight_rejected"] = "no IK for joint interpolation"
            else:
                dq = float(np.max(np.abs(qj - q0)))
                # Same duration as the CLIK-failure fallback: the straight-line
                # time, or the joint min-jerk time at exec_joint_vel, whichever
                # is longer. No new speed number.
                pts_j = _min_jerk(q0, qj, max(T, 1.875 * dq / self.lim.exec_joint_vel), self.lim.dt)
                dev_m, dev_deg = self._line_deviation(pts_j, T0, T1, ang)
                info["joint_fallback_dev_mm"] = dev_m * 1000.0
                info["joint_fallback_dev_deg"] = dev_deg
                if dev_m <= self.lim.line_tol_m and dev_deg <= self.lim.line_tol_deg:
                    ok_j, st_j = self.verify(pts_j, col_scene=col_scene, col_block=col_block)
                    if ok_j:
                        info.update(method="joint_straight", duration_s=len(pts_j) * self.lim.dt)
                        return pts_j, info
                    info["joint_straight_rejected"] = st_j.get("reason", "verify_failed")
                else:
                    info["joint_straight_rejected"] = (
                        f"leaves the line by {dev_m * 1000.0:.1f} mm / {dev_deg:.2f} deg")
        reason = "?"
        for attempt in range(3):
            params = TrajPlanParams(dt=self.lim.dt, profile=TrajProfile.MIN_JERK)
            cart = plan_cartesian_geodesic_trajectory(self.pin.SE3(T0), self.pin.SE3(T1), T, params)
            jt = track_trajectory(self.model, self.fid, cart.trajectory, self._pad(q0), self.clik_params, null_gain=0.0)
            pts = np.array([pt.q[: self.n] for pt in jt])
            if not all(pt.ik_success for pt in jt):
                reason = "clik_not_converged"
                break
            Tend = self.fk(pts[-1])
            if np.linalg.norm(Tend[:3, 3] - T1[:3, 3]) > 1e-3 or _rot_err_deg(Tend[:3, :3], T1[:3, :3]) > 0.5:
                reason = "clik_end_pose_error"
                break
            ok, st = self.verify(pts, col_scene=col_scene, col_block=col_block)
            if ok:
                info.update(method="cartesian_clik", duration_s=T, attempts=attempt + 1)
                return pts, info
            reason = st.get("reason", "verify_failed")
            if not reason.startswith(("velocity", "accel", "step")):
                break
            T *= 1.5
        info["clik_reason"] = reason
        # fallback: joint interpolation, only when it hugs the straight line
        q1, _ = self.ik(T1, [q0], prefer=q0, margin_deg=self.lim.path_margin_deg)
        if q1 is None or float(np.max(np.abs(q1 - q0))) > math.radians(30.0):
            info["rejected"] = f"cartesian segment infeasible ({reason}); no nearby IK for joint fallback"
            return None, info
        pts = _min_jerk(q0, q1, max(T, 1.875 * float(np.max(np.abs(q1 - q0))) / self.lim.exec_joint_vel), self.lim.dt)
        dev_m, dev_deg = self._line_deviation(pts, T0, T1, ang)
        info.update(joint_fallback_dev_mm=dev_m * 1000.0, joint_fallback_dev_deg=dev_deg)
        if dev_m > self.lim.line_tol_m or dev_deg > self.lim.line_tol_deg:
            info["rejected"] = f"cartesian segment infeasible ({reason}); joint fallback leaves line by {dev_m*1000:.1f} mm"
            return None, info
        ok, st = self.verify(pts, col_scene=col_scene, col_block=col_block)
        if not ok:
            info["rejected"] = f"joint fallback failed verify: {st.get('reason')}"
            return None, info
        info.update(method="joint_fallback", duration_s=len(pts) * self.lim.dt)
        return pts, info

    # -- verification -----------------------------------------------------
    def verify(self, pts: np.ndarray, *, finger_clear: Optional[float] = None,
               check_every: int = 1, col_scene: Any = None,
               col_block: str = "none") -> tuple[bool, dict[str, Any]]:
        lim = self.lim
        pts = np.asarray(pts, dtype=np.float64)
        dt = lim.dt
        st: dict[str, Any] = {"n": int(len(pts)), "duration_s": float(len(pts) * dt)}
        if len(pts) >= 2:
            d = np.diff(pts, axis=0)
            st["max_step_deg"] = float(np.degrees(np.max(np.abs(d))))
            v = d / dt
            st["max_vel"] = float(np.max(np.abs(v)))
            st["max_vel_per_joint"] = np.max(np.abs(v), axis=0).tolist()
            # acceleration over a 50 ms stride: 10 ms double differences
            # of a CLIK path are dominated by solver noise (1e-4 rad ->
            # 1 rad/s^2); real jumps are caught by the per-sample step check.
            k = max(1, int(round(0.05 / dt)))
            if len(pts) > 2 * k:
                a = (pts[2 * k:] - 2.0 * pts[k:-k] + pts[: -2 * k]) / (k * dt) ** 2
                st["max_acc"] = float(np.max(np.abs(a)))
            else:
                st["max_acc"] = 0.0
        else:
            st.update(max_step_deg=0.0, max_vel=0.0, max_acc=0.0)
        m = np.degrees(np.min(np.minimum(pts - self.lo, self.hi - pts)))
        st["min_margin_deg"] = float(m)
        fc = lim.finger_clearance_m if finger_clear is None else finger_clear
        mins = {"finger": float("inf"), "body": float("inf"), "camera": float("inf")}
        for q in pts[::check_every]:
            c = self.check_points(q)
            for k, v in c.items():
                mins[k] = min(mins[k], v)
        c = self.check_points(pts[-1])
        for k, v in c.items():
            mins[k] = min(mins[k], v)
        st["min_clearance_m"] = mins
        reason = None
        if st["max_step_deg"] > lim.max_joint_step_deg:
            reason = f"step {st['max_step_deg']:.2f}deg/sample > {lim.max_joint_step_deg}"
        elif st["max_vel"] > lim.max_joint_vel:
            reason = f"velocity {st['max_vel']:.2f} rad/s > {lim.max_joint_vel}"
        elif st["max_acc"] > lim.max_joint_acc:
            reason = f"accel {st['max_acc']:.2f} rad/s^2 > {lim.max_joint_acc}"
        elif st["min_margin_deg"] < lim.path_margin_deg:
            reason = f"joint-limit margin {st['min_margin_deg']:.1f}deg < {lim.path_margin_deg}"
        elif mins["finger"] < fc - 1e-4:
            reason = f"finger {mins['finger']*1000:.1f} mm above table < {fc*1000:.0f} mm"
        elif mins["body"] < lim.body_clearance_m:
            reason = f"wrist/housing {mins['body']*1000:.0f} mm above table < {lim.body_clearance_m*1000:.0f} mm"
        elif mins["camera"] < lim.body_clearance_m:
            reason = f"camera {mins['camera']*1000:.0f} mm above table < {lim.body_clearance_m*1000:.0f} mm"
        if reason is None and col_scene is not None:
            ok_c, ci = self.check_collision_traj(pts, col_scene, col_block)
            st["collision"] = ci
            if not ok_c:
                reason = "collision: " + "; ".join(ci.get("hits") or ["?"])
        if reason:
            st["reason"] = reason
        return reason is None, st


def _min_jerk(q0: np.ndarray, q1: np.ndarray, T: float, dt: float) -> np.ndarray:
    n = max(2, int(math.ceil(T / dt)) + 1)
    tau = np.linspace(0.0, 1.0, n)[:, None]
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    return q0[None, :] + (q1 - q0)[None, :] * s


def _reverse_stage_marks(stages: list[tuple[str, int]], length: int) -> list[tuple[str, int]]:
    """Stage marks for pts[::-1]: a stage spanning rows [s, e] (inclusive
    shared-junction convention: e = next stage's start, last = L-1) maps to
    rows [L-1-e, L-1-s] reversed, so its new start is L-1-e, and the stage
    order flips. Returning the J1-alone leg last keeps the inbound order."""
    ends = [s for _, s in stages] + [length - 1]
    out = [(name, length - 1 - ends[i + 1]) for i, (name, _) in enumerate(stages)]
    out.reverse()
    return out


def _horiz_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle (deg) between two vectors, using only their xy parts.
    Used for approach direction vs base-to-block radial."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)[:2]
    b = np.asarray(b, dtype=np.float64).reshape(-1)[:2]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    c = float(np.clip((a @ b) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(c))


def _rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (float(np.trace(np.asarray(Ra).T @ np.asarray(Rb))) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def pose_error(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    """(position mm, rotation deg)."""
    return float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]) * 1000.0), _rot_err_deg(T_a[:3, :3], T_b[:3, :3])


def shifted(T: np.ndarray, d: np.ndarray) -> np.ndarray:
    out = np.asarray(T, dtype=np.float64).copy()
    out[:3, 3] = out[:3, 3] + np.asarray(d, dtype=np.float64)
    return out
