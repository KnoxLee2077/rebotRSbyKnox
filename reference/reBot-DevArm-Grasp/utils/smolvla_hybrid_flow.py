"""L4 continuous SmolVLA handoff execution and safety shield.

The important contract is temporal: dataset actions are the next 30 Hz grid
q_cmd values.  Execution therefore validates an H-step continuous horizon as
one indivisible chunk and swaps it atomically into the 500 Hz stream.  Unsafe
chunks are rejected and counted; model outputs are never silently clamped.
"""
from __future__ import annotations

import dataclasses
import math
import time
from typing import Any, Optional, Sequence

import numpy as np

try:
    from .base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m
    from .camera_utils import compose_cam_to_base_transform
    from .corridor_audit import audit_trajectory_corridor
    from .smolvla_client import SmolVlaHybridConfig, compute_max_step_joint_rad
except ImportError:  # pragma: no cover
    from base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m
    from camera_utils import compose_cam_to_base_transform
    from corridor_audit import audit_trajectory_corridor
    from smolvla_client import SmolVlaHybridConfig, compute_max_step_joint_rad


def _as6(v: Sequence[float], name: str) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.shape != (6,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite length-6")
    return a


def _quintic_segment(q0: np.ndarray, qd0: np.ndarray, qdd0: np.ndarray,
                     q1: np.ndarray, qd1: np.ndarray, qdd1: np.ndarray,
                     T: float, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized quintic with exact endpoint position/velocity/acceleration."""
    n = max(2, int(round(float(T) / float(dt))) + 1)
    ts = np.linspace(0.0, float(T), n)
    A = np.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        [1.0, T, T ** 2, T ** 3, T ** 4, T ** 5],
        [0.0, 1.0, 2 * T, 3 * T ** 2, 4 * T ** 3, 5 * T ** 4],
        [0.0, 0.0, 2.0, 6 * T, 12 * T ** 2, 20 * T ** 3],
    ], dtype=np.float64)
    rhs = np.stack([q0, qd0, qdd0, q1, qd1, qdd1], axis=0)  # (6 constraints, joints)
    coeff = np.linalg.solve(A, rhs)  # (6 coefficients, joints)
    Q = np.empty((n, len(q0)), dtype=np.float64)
    V = np.empty_like(Q)
    Acc = np.empty_like(Q)
    for i, t in enumerate(ts):
        Q[i] = coeff[0] + coeff[1] * t + coeff[2] * t ** 2 + coeff[3] * t ** 3 + coeff[4] * t ** 4 + coeff[5] * t ** 5
        V[i] = coeff[1] + 2 * coeff[2] * t + 3 * coeff[3] * t ** 2 + 4 * coeff[4] * t ** 3 + 5 * coeff[5] * t ** 4
        Acc[i] = 2 * coeff[2] + 6 * coeff[3] * t + 12 * coeff[4] * t ** 2 + 20 * coeff[5] * t ** 3
    return Q, V, Acc


def build_vla_horizon_trajectory(
    actions7: Sequence[Sequence[float]],
    q_start: Sequence[float],
    qd_start: Optional[Sequence[float]] = None,
    qdd_start: Optional[Sequence[float]] = None,
    *,
    control_hz: float = 30.0,
    dt_stream: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the continuous H-control-step stream segment.

    Inputs are dataset-grid absolute targets [q(k+1)..q(k+H)].  Interior
    velocities/accelerations are finite-difference nonzero values; only the
    final horizon knot is given zero velocity/acceleration.  The result starts
    exactly at the eval_state_at handoff state and is C1/C2 continuous.
    """
    arr = np.asarray(actions7, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 6 or arr.shape[0] < 1 or not np.all(np.isfinite(arr)):
        raise ValueError("actions7 must be finite (H,>=6)")
    if not math.isfinite(float(control_hz)) or float(control_hz) <= 0.0:
        raise ValueError("control_hz must be positive finite")
    if not math.isfinite(float(dt_stream)) or float(dt_stream) <= 0.0:
        raise ValueError("dt_stream must be positive finite")
    qtargets = arr[:, :6]
    H = len(qtargets)
    q0 = _as6(q_start, "q_start")
    qd0 = np.zeros(6) if qd_start is None else _as6(qd_start, "qd_start")
    qdd0 = np.zeros(6) if qdd_start is None else _as6(qdd_start, "qdd_start")
    dtg = 1.0 / float(control_hz)

    knots = np.vstack([q0[None, :], qtargets])
    vel = np.zeros_like(knots)
    acc = np.zeros_like(knots)
    vel[0] = qd0
    acc[0] = qdd0
    # Central finite differences at interior grid knots.  These are normally
    # nonzero; the policy's motion is continuous rather than stop-and-go.
    for k in range(1, H):
        vel[k] = (knots[k + 1] - knots[k - 1]) / (2.0 * dtg)
        acc[k] = (knots[k + 1] - 2.0 * knots[k] + knots[k - 1]) / (dtg * dtg)
    # k=H remains exactly zero velocity/acceleration.  The next replan is
    # expected to swap in before this terminal rest state is reached.
    Qs: list[np.ndarray] = []
    Vs: list[np.ndarray] = []
    As: list[np.ndarray] = []
    for k in range(H):
        qseg, vseg, aseg = _quintic_segment(
            knots[k], vel[k], acc[k], knots[k + 1], vel[k + 1], acc[k + 1], dtg, float(dt_stream),
        )
        if k:
            qseg, vseg, aseg = qseg[1:], vseg[1:], aseg[1:]
        Qs.append(qseg)
        Vs.append(vseg)
        As.append(aseg)
    Q = np.vstack(Qs)
    V = np.vstack(Vs)
    A = np.vstack(As)
    if not (np.all(np.isfinite(Q)) and np.all(np.isfinite(V)) and np.all(np.isfinite(A))):
        raise ValueError("trajectory generation produced non-finite values")
    return Q, V, A


@dataclasses.dataclass
class ShieldVerdict:
    accepted: bool
    reason: str = "ok"
    details: dict[str, Any] = dataclasses.field(default_factory=dict)


class SmolVlaSafetyShield:
    """Whole-chunk hard guard for VLA-generated continuous trajectories."""

    def __init__(
        self,
        cfg: SmolVlaHybridConfig,
        *,
        max_joint_vel: Sequence[float],
        joint_lo: Sequence[float],
        joint_hi: Sequence[float],
        fk_tcp_fn: Any = None,
        T_hand_eye: Optional[np.ndarray] = None,
        camera_cfg: Optional[dict[str, Any]] = None,
        cpp_planner: Any = None,
        arm_planner: Any = None,
        corridor_grid: Any = None,
        table_z_m: Optional[float] = None,
        fingertip_beyond_tcp_m: float = 0.005,
        finger_half_thickness_m: float = 0.008,
        finger_pts: Any = None,
        housing_pts: Any = None,
        dt_stream: float = 0.01,
    ) -> None:
        self.cfg = cfg
        self.max_joint_vel = _as6(max_joint_vel, "max_joint_vel")
        self.joint_lo = _as6(joint_lo, "joint_lo")
        self.joint_hi = _as6(joint_hi, "joint_hi")
        if np.any(self.joint_hi <= self.joint_lo):
            raise ValueError("joint_hi must exceed joint_lo")
        self.step_cap = compute_max_step_joint_rad(
            self.max_joint_vel, cfg.vel_scale, cfg.control_hz, cfg.step_vel_tol_factor,
        )
        self.fk_tcp_fn = fk_tcp_fn
        self.T_hand_eye = np.eye(4) if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64)
        self.camera_cfg = dict(camera_cfg or {})
        self.cpp_planner = cpp_planner
        self.arm_planner = arm_planner
        self.corridor_grid = corridor_grid
        self.table_z_m = cfg.table_z_m if table_z_m is None else float(table_z_m)
        self.fingertip_beyond_tcp_m = float(fingertip_beyond_tcp_m)
        self.finger_half_thickness_m = float(finger_half_thickness_m)
        self.finger_pts = finger_pts
        self.housing_pts = housing_pts
        if not math.isfinite(float(dt_stream)) or float(dt_stream) <= 0.0:
            raise ValueError("dt_stream must be positive finite")
        self.dt_stream = float(dt_stream)
        self.consecutive_rejects = 0
        self.total_rejects = 0
        self.last_verdict = ShieldVerdict(True)

    def reset_rejects(self) -> None:
        self.consecutive_rejects = 0

    def _reject(self, reason: str, **details: Any) -> ShieldVerdict:
        self.consecutive_rejects += 1
        self.total_rejects += 1
        v = ShieldVerdict(False, reason, dict(details))
        self.last_verdict = v
        return v

    def validate_chunk(
        self,
        Q: np.ndarray,
        V: np.ndarray,
        A: np.ndarray,
        *,
        actions7: Optional[np.ndarray] = None,
        q_start: Optional[Sequence[float]] = None,
        gripper_seq: Optional[np.ndarray] = None,
        check_corridor: bool = True,
        check_self_collision: bool = True,
    ) -> ShieldVerdict:
        Qa = np.asarray(Q, dtype=np.float64)
        Va = np.asarray(V, dtype=np.float64)
        Aa = np.asarray(A, dtype=np.float64)
        if Qa.ndim != 2 or Qa.shape[1] != 6 or Va.shape != Qa.shape or Aa.shape != Qa.shape:
            return self._reject("bad_traj_shape", shape=Qa.shape)
        if not (np.all(np.isfinite(Qa)) and np.all(np.isfinite(Va)) and np.all(np.isfinite(Aa))):
            return self._reject("nonfinite_trajectory")
        margin = math.radians(float(self.cfg.joint_margin_deg))
        if np.any(Qa < self.joint_lo[None, :] + margin) or np.any(Qa > self.joint_hi[None, :] - margin):
            return self._reject("joint_limit_margin")
        vmax = self.max_joint_vel * float(self.cfg.vel_scale) * float(self.cfg.step_vel_tol_factor)
        if np.any(np.abs(Va) > vmax[None, :] + 1e-9):
            return self._reject("velocity_limit_exceeded", max_abs_v=np.max(np.abs(Va), axis=0).tolist(), cap=vmax.tolist())

        # Direct dataset-grid displacement is the authoritative per-step gate.
        # Include the handoff-to-first-target displacement so a poisoned first
        # action cannot hide inside the interpolation samples.
        if actions7 is not None:
            acts = np.asarray(actions7, dtype=np.float64)
            if acts.ndim == 2 and acts.shape[1] >= 6 and len(acts):
                pts = acts[:, :6]
                if q_start is not None:
                    pts = np.vstack([_as6(q_start, "q_start")[None, :], pts])
                diffs = np.abs(np.diff(pts, axis=0))
                if np.any(diffs > self.step_cap[None, :] + 1e-9):
                    return self._reject("step_vel_exceeded", max_step=np.max(diffs, axis=0).tolist(), cap=self.step_cap.tolist())
        # Dense-stream adjacent deltas are also bounded by the same physical cap.
        dense_diff = np.abs(np.diff(Qa, axis=0)) if len(Qa) > 1 else np.zeros((0, 6))
        dt_frac = min(1.0, float(self.dt_stream) * float(self.cfg.control_hz))
        if len(dense_diff) and np.any(dense_diff > (self.step_cap * dt_frac)[None, :] * 1.25 + 2e-5):
            return self._reject("step_vel_exceeded", dense_max_step=np.max(dense_diff, axis=0).tolist())
        if gripper_seq is not None:
            g = np.asarray(gripper_seq, dtype=np.float64).reshape(-1)
            if len(g) > 1 and np.any(np.abs(np.diff(g)) > float(self.cfg.max_step_grip_rad)):
                return self._reject("gripper_step_exceeded")
            if not np.all(np.isfinite(g)):
                return self._reject("nonfinite_gripper")

        # Floor/camera geometry checks use the production FK owner; absence is
        # fail-closed for live, but tests may intentionally omit FK and then
        # this shield is still useful for the physical step/count contract.
        if self.fk_tcp_fn is not None:
            zmin = math.inf
            cam_zmin = math.inf
            tilt_max = 0.0
            for q in Qa:
                try:
                    T = np.asarray(self.fk_tcp_fn(q), dtype=np.float64)
                except Exception as exc:
                    return self._reject("fk_failed", error=str(exc))
                if T.shape != (4, 4):
                    return self._reject("fk_bad_shape", shape=T.shape)
                R = T[:3, :3]
                tcp_z = float(T[2, 3])
                drop = max(
                    float(fingertip_floor_drop_m(
                        R, fingertip_beyond_tcp_m=self.fingertip_beyond_tcp_m,
                        finger_half_thickness_m=self.finger_half_thickness_m,
                    )),
                    float(palm_housing_floor_drop_m(R)),
                )
                zmin = min(zmin, tcp_z - drop)
                Tcam = compose_cam_to_base_transform(T, self.T_hand_eye, self.camera_cfg)
                cam_zmin = min(cam_zmin, float(Tcam[2, 3]))
                # Match teleop_bridge.py: tool approach axis on ReBot-Arm RS is R[:, 0].
                tool_x = R[:, 0]
                down_cos = float(np.clip(-float(tool_x[2]) / max(1e-12, float(np.linalg.norm(tool_x))), -1.0, 1.0))
                tilt_max = max(tilt_max, math.degrees(math.acos(down_cos)))
            floor_min = self.table_z_m + float(self.cfg.floor_extra_margin_m)
            if zmin < floor_min:
                return self._reject("floor_clearance", zmin=zmin, floor_min=floor_min)
            if cam_zmin < self.table_z_m + float(self.cfg.camera_min_z_m):
                return self._reject("camera_height", cam_zmin=cam_zmin)
            if tilt_max > float(self.cfg.max_tilt_deg):
                return self._reject("camera_tilt", tilt_deg=tilt_max)

        if check_corridor and self.corridor_grid is not None and self.arm_planner is not None:
            try:
                rep = audit_trajectory_corridor(Qa, self.arm_planner, self.corridor_grid, table_z_m=self.table_z_m)
                verdict = str(getattr(rep, "overall_verdict", "UNKNOWN"))
                if verdict != "PASS":
                    return self._reject("corridor_blocked", corridor_verdict=verdict)
            except Exception as exc:
                return self._reject("corridor_error", error=str(exc))
        if self.cpp_planner is not None and hasattr(self.cpp_planner, "check_points_batch"):
            try:
                if self.finger_pts is not None and self.housing_pts is not None:
                    clr = np.asarray(self.cpp_planner.check_points_batch(
                        Qa, self.finger_pts, self.housing_pts, ("link5", "link6"), self.T_hand_eye,
                        ("plane", np.array([0.0, 0.0, -1.0], dtype=np.float64), float(self.table_z_m)),
                    ), dtype=np.float64)
                    if clr.ndim != 2 or clr.shape[0] != len(Qa) or clr.shape[1] < 2:
                        return self._reject("cpp_clearance_shape", shape=clr.shape)
                    lim = float(self.cfg.floor_extra_margin_m) * 0.5
                    if float(np.min(clr[:, 0])) < lim:
                        return self._reject("cpp_finger_clearance", min_clearance=float(np.min(clr[:, 0])))
                    if float(np.min(clr[:, 1])) < lim:
                        return self._reject("cpp_body_clearance", min_clearance=float(np.min(clr[:, 1])))
                    if clr.shape[1] >= 3 and math.isfinite(float(np.min(clr[:, 2]))) and float(np.min(clr[:, 2])) < float(self.cfg.camera_min_z_m) * 0.5:
                        return self._reject("cpp_camera_clearance", min_clearance=float(np.min(clr[:, 2])))
                else:
                    bad = self.cpp_planner.check_points_batch(Qa)
                    if isinstance(bad, tuple):
                        ok = bool(bad[0])
                        detail = bad[1] if len(bad) > 1 else None
                    elif isinstance(bad, (list, np.ndarray)):
                        ok = not bool(np.any(np.asarray(bad) == 0))
                        detail = bad
                    else:
                        ok = bool(bad)
                        detail = None
                    if not ok:
                        return self._reject("cpp_clearance", detail=detail)
            except Exception as exc:
                return self._reject("cpp_clearance_error", error=str(exc))
        if check_self_collision and self.arm_planner is not None and hasattr(self.arm_planner, "_collision_check_q"):
            ens = getattr(self.arm_planner, "_ensure_collision_model", None)
            if callable(ens) and getattr(self.arm_planner, "_cm", None) is None:
                ens()
            stride = max(1, int(round((1.0 / max(1.0, float(self.cfg.self_collision_check_hz))) / max(float(self.dt_stream), 1e-3))))
            rows = sorted(set(list(range(0, len(Qa), stride)) + [len(Qa) - 1]))
            for ri in rows:
                try:
                    hits = self.arm_planner._collision_check_q(Qa[ri], scene=None, block_mode="none")
                except Exception as exc:
                    return self._reject("self_collision_error", error=str(exc))
                if hits:
                    return self._reject("self_collision", hits=list(hits)[:5])
        v = ShieldVerdict(True)
        self.consecutive_rejects = 0
        self.last_verdict = v
        return v


def eval_stream_state_or_current(stream: Any, t_swap: float, q_current: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """eval_state_at handoff helper; an idle stream falls back to rest at q_current."""
    if stream is not None and hasattr(stream, "eval_state_at"):
        try:
            got = stream.eval_state_at(float(t_swap))
        except TypeError:
            got = None
        if got is not None:
            if isinstance(got, tuple) and len(got) >= 3:
                return _as6(got[0], "eval_q"), _as6(got[1], "eval_qd"), _as6(got[2], "eval_qdd")
    return _as6(q_current, "q_current"), np.zeros(6), np.zeros(6)


@dataclasses.dataclass
class RecoveryPlan:
    fault: str
    retry_index: int
    observation_q: Optional[np.ndarray] = None
    handoff_q: Optional[np.ndarray] = None
    redetect_ok: bool = False
    detail: str = ""


def plan_cpp_recovery_rehandoff(
    fault: str,
    retry_index: int,
    *,
    current_q: Sequence[float],
    retreat_q_fn: Any,
    redetect_fn: Any,
    handoff_q_fn: Any,
    corridor_check_fn: Any = None,
) -> RecoveryPlan:
    """C++-planner-owned recovery outline: observe -> redetect -> handoff.

    The functions are injected by the live runner so this pure-Python state
    machine remains offline-testable.  No direct VLA retry from an OOD pose is
    permitted: a failed observation or handoff plan is a hard abort.
    """
    qcur = _as6(current_q, "current_q")
    try:
        qobs = _as6(retreat_q_fn(qcur), "observation_q")
    except Exception as exc:
        return RecoveryPlan(str(fault), int(retry_index), detail=f"observation_plan_failed:{exc}")
    if corridor_check_fn is not None:
        try:
            if not bool(corridor_check_fn(qcur, qobs)):
                return RecoveryPlan(str(fault), int(retry_index), detail="observation_path_blocked")
        except Exception as exc:
            return RecoveryPlan(str(fault), int(retry_index), detail=f"observation_audit_failed:{exc}")
    try:
        detection = redetect_fn()
        redetect_ok = bool(detection)
    except Exception as exc:
        return RecoveryPlan(str(fault), int(retry_index), observation_q=qobs, detail=f"redetect_failed:{exc}")
    if not redetect_ok:
        return RecoveryPlan(str(fault), int(retry_index), observation_q=qobs, redetect_ok=False, detail="target_not_redetected")
    try:
        qh = _as6(handoff_q_fn(detection), "handoff_q")
    except Exception as exc:
        return RecoveryPlan(str(fault), int(retry_index), observation_q=qobs, redetect_ok=True, detail=f"handoff_plan_failed:{exc}")
    if corridor_check_fn is not None:
        try:
            if not bool(corridor_check_fn(qobs, qh)):
                return RecoveryPlan(str(fault), int(retry_index), observation_q=qobs, redetect_ok=True, detail="handoff_path_blocked")
        except Exception as exc:
            return RecoveryPlan(str(fault), int(retry_index), observation_q=qobs, redetect_ok=True, detail=f"handoff_audit_failed:{exc}")
    return RecoveryPlan(str(fault), int(retry_index), observation_q=qobs, handoff_q=qh, redetect_ok=True, detail="ok")
