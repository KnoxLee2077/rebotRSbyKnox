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
    from .base_frame_grasp import (
        fingertip_floor_drop_m, locate_tabletop_protrusion_base,
        palm_housing_floor_drop_m, plan_standard_handoff_pose,
    )
    from .camera_utils import compose_cam_to_base_transform
    from .corridor_audit import audit_trajectory_corridor
    from .cpp_backend import planner_has
    from .dataset_recorder import read_global_cam_bgr, read_gripper_telemetry
    from .estop import EStopAbort
    from .hand_servo_core import plan_hand_servo_quintic_chunk
    from .safe_exit import _move_ready
    from .smolvla_client import (
        CameraFreezeMonitor, SmolVlaHybridConfig, TemporalActionEnsembler,
        compute_border_fingerprint, compute_max_step_joint_rad, is_border_stale,
    )
except ImportError:  # pragma: no cover
    from base_frame_grasp import (
        fingertip_floor_drop_m, locate_tabletop_protrusion_base,
        palm_housing_floor_drop_m, plan_standard_handoff_pose,
    )
    from camera_utils import compose_cam_to_base_transform
    from corridor_audit import audit_trajectory_corridor
    from cpp_backend import planner_has
    from dataset_recorder import read_global_cam_bgr, read_gripper_telemetry
    from estop import EStopAbort
    from hand_servo_core import plan_hand_servo_quintic_chunk
    from safe_exit import _move_ready
    from smolvla_client import (
        CameraFreezeMonitor, SmolVlaHybridConfig, TemporalActionEnsembler,
        compute_border_fingerprint, compute_max_step_joint_rad, is_border_stale,
    )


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
        if check_self_collision and self.arm_planner is not None:
            use_cpp_col = (
                hasattr(self.arm_planner, "check_collision_traj")
                and bool(getattr(self.arm_planner, "_col_enabled", False))
                and (bool(getattr(self.arm_planner, "_col_use_cpp", False)) or bool(planner_has("check_collision_traj_batch")))
            )
            if use_cpp_col:
                try:
                    ok_col, col_info = self.arm_planner.check_collision_traj(
                        Qa, None, block_mode="none", interpolate=False, use_cpp=True,
                    )
                except Exception as exc:
                    return self._reject("self_collision_error", error=str(exc))
                if not ok_col:
                    hits = list((col_info or {}).get("hits") or [])[:5]
                    return self._reject("self_collision", hits=hits, skipped=(col_info or {}).get("skipped"))
            elif hasattr(self.arm_planner, "_collision_check_q"):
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


def _read_wrist_frame(camera: Any) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any], Optional[int]]:
    if camera is None:
        return None, None, {}, None
    if callable(getattr(camera, "peek_latest", None)):
        color, depth, meta, seq = camera.peek_latest()
        if color is not None:
            m = dict(meta or {})
            return color, depth, m, int(seq)
    if callable(getattr(camera, "get_latest_frame", None)):
        out = camera.get_latest_frame()
        if isinstance(out, tuple) and len(out) >= 2:
            m = dict(getattr(camera, "last_frame_meta", {}) or {})
            return out[0], out[1], m, m.get("tap_seq") or m.get("seq")
    out = camera.get_frame()
    if isinstance(out, tuple) and len(out) >= 2:
        m = dict(getattr(camera, "last_frame_meta", {}) or {})
        return out[0], out[1], m, m.get("tap_seq") or m.get("seq")
    return None, None, {}, None


def _cpp_ptp_cfg_from_runtime(
    runtime: Any,
    *,
    vel_scale: float,
    table_z_m: float,
    max_line_dev_m: float = -1.0,
) -> dict[str, Any]:
    base_vel = np.asarray(getattr(runtime, "_max_jvel", [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]), dtype=np.float64)[:6]
    caps = base_vel * max(0.05, float(vel_scale))
    eff_step = max(math.radians(1.0), float(np.max(caps)) * 0.01 * 1.05)
    finger_pts = getattr(getattr(runtime, "ik", None), "finger_pts", None)
    housing_pts = getattr(getattr(runtime, "ik", None), "housing_pts", None)
    T_he = getattr(runtime, "T_he", np.eye(4))
    cfg: dict[str, Any] = {
        "dt": 0.01,
        "max_vel": caps,
        "max_acc": 4.0,
        "max_step_rad": eff_step,
        "has_jerk_cap": False,
        "jerk_cap": np.zeros(6, dtype=np.float64),
        "phase_sync": True,
        "v_escape": np.array([1.10, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "min_phase_deg": 5.0,
        "min_phase_dur_s": 0.55,
        "phase_acc_cap": 2.2,
        "short_min_dur_s": 0.45,
        "max_line_dev_m": float(max_line_dev_m),
        "check_clearance": bool(finger_pts is not None and housing_pts is not None),
        "tz": np.array([0.0, 0.0, float(table_z_m)], dtype=np.float64),
        "body_frames": ["link5", "link6"],
        "T_he": np.asarray(T_he, dtype=np.float64),
    }
    if finger_pts is not None:
        cfg["finger_pts"] = np.asarray(finger_pts, dtype=np.float64)
    if housing_pts is not None:
        cfg["housing_pts"] = np.asarray(housing_pts, dtype=np.float64)
    return cfg


def _stream_wait_done(
    runtime: Any,
    *,
    duration_s: float,
    perf_fn: Any = time.perf_counter,
    sleep_fn: Any = time.sleep,
    slip_watch_fn: Any = None,
) -> str:
    ctrl = getattr(runtime, "controller", None)
    stream = getattr(ctrl, "_smooth_stream", None) if ctrl is not None else None
    if stream is None:
        return "no_stream"
    deadline = float(perf_fn()) + max(0.15, float(duration_s) + 0.6)
    while getattr(stream, "active", False) and float(perf_fn()) < deadline:
        estop = getattr(runtime, "estop", None)
        if estop is not None and getattr(estop, "latched", False):
            raise EStopAbort("estop latched during trajectory")
        if slip_watch_fn is not None and bool(slip_watch_fn()):
            wait_cut = getattr(runtime, "_wait_stream_cut", None)
            if callable(wait_cut):
                wait_cut("slip_during_lift", stop_s=0.12, wait_s=0.25)
            return "slip_during_lift"
        sleep_fn(0.02)
    return "ok"


def _cut_runtime_stream(runtime: Any, tag: str, stop_s: float = 0.12) -> None:
    wait_cut = getattr(runtime, "_wait_stream_cut", None)
    if callable(wait_cut):
        try:
            wait_cut(tag, stop_s=stop_s, wait_s=0.20)
            return
        except Exception:
            pass
    ctrl = getattr(runtime, "controller", None)
    stream = getattr(ctrl, "_smooth_stream", None) if ctrl is not None else None
    if stream is not None and callable(getattr(stream, "cut", None)):
        try:
            stream.cut(time.perf_counter(), float(stop_s))
        except Exception:
            pass


def move_to_standard_handoff(
    runtime: Any,
    *,
    handoff_height_m: float = 0.12,
    table_z_m: float = 0.0,
    vel_scale: float = 0.45,
    target_locator_fn: Any = None,
    arm_planner: Any = None,
    corridor_grid: Any = None,
    joint_margin_deg: float = 8.0,
    floor_extra_margin_m: float = 0.04,
    camera_min_z_m: float = 0.08,
    perf_fn: Any = time.perf_counter,
    sleep_fn: Any = time.sleep,
) -> dict[str, Any]:
    """Shared standard 12 cm handoff entry for both teleop H-key and SmolVLA Stage 0."""
    q_cur = runtime._read_cached_q() if callable(getattr(runtime, "_read_cached_q", None)) else None
    if q_cur is None:
        return {"ok": False, "reason": "follower_feedback_unavailable"}
    q_cur = np.asarray(q_cur, dtype=np.float64).reshape(6)

    if target_locator_fn is not None:
        det = target_locator_fn(runtime)
    else:
        _c, depth, _m, _s = _read_wrist_frame(getattr(runtime, "camera", None))
        K = getattr(getattr(runtime, "camera", None), "K", None)
        if depth is None or K is None:
            det = None
        else:
            T_tcp = runtime.ik.fk_tcp(q_cur)
            T_cam2base = compose_cam_to_base_transform(T_tcp, getattr(runtime, "T_he", np.eye(4)), {})
            det = locate_tabletop_protrusion_base(depth, K, T_cam2base, table_z_m=float(table_z_m))
    if det is None:
        return {"ok": False, "reason": "no_target_localized"}
    if isinstance(det, (list, tuple, np.ndarray)):
        darr = np.asarray(det, dtype=np.float64).reshape(3)
        det = {"x": float(darr[0]), "y": float(darr[1]), "z_top": float(darr[2]), "table_z_m": float(table_z_m)}

    eff_table_z = float(det.get("table_z_m", table_z_m))
    ik = runtime.ik
    planner = getattr(ik, "_planner", None)
    T_handoff, q_handoff, info = plan_standard_handoff_pose(
        [float(det["x"]), float(det["y"]), float(det["z_top"])],
        seed_q=q_cur,
        cpp_planner=planner,
        T_hand_eye=getattr(runtime, "T_he", np.eye(4)),
        finger_pts=getattr(ik, "finger_pts", None),
        housing_pts=getattr(ik, "housing_pts", None),
        handoff_height_m=float(handoff_height_m),
        table_z_m=eff_table_z,
        joint_margin_deg=float(joint_margin_deg),
        floor_extra_margin_m=float(floor_extra_margin_m),
        camera_min_z_m=float(camera_min_z_m),
        open_xy=det.get("open_xy"),
    )
    if T_handoff is None or q_handoff is None:
        return {"ok": False, "reason": str(info.get("reason", "handoff_ik_failed")), "detail": info, "target": det}

    Q = V = A = None
    dur_s = 1.0
    if planner is not None and callable(getattr(planner, "plan_phase_sync_ptp", None)):
        try:
            pcfg = _cpp_ptp_cfg_from_runtime(runtime, vel_scale=vel_scale, table_z_m=eff_table_z)
            res = planner.plan_phase_sync_ptp(np.asarray(T_handoff, dtype=np.float64), q_cur, q_cur, pcfg)
            if res.get("ok"):
                Q = np.asarray(res["Q"], dtype=np.float64)
                V = np.asarray(res["V"], dtype=np.float64)
                A = np.asarray(res["A"], dtype=np.float64)
                dur_s = float(res.get("duration_s", max(0.02, len(Q) * 0.01)))
        except Exception:
            Q = None
    if Q is None:
        ch = plan_hand_servo_quintic_chunk(
            q_cur, np.zeros(6), np.zeros(6), q_handoff,
            dt=0.01,
            max_joint_vel=getattr(runtime, "_max_jvel", [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]),
            max_joint_acc_vec=[4.0] * 6,
            max_tcp_vel_m_s=0.30,
            fk_fn=getattr(ik, "fk_tcp", None),
            min_duration_s=0.45,
            horizon_s=2.5,
            vel_scale=float(vel_scale),
            joint_lo=getattr(ik, "lo", [-2.9] * 6),
            joint_hi=getattr(ik, "hi", [2.9] * 6),
        )
        if not ch.get("ok", True):
            return {"ok": False, "reason": "handoff_quintic_limits"}
        Q = np.asarray(ch["Q"], dtype=np.float64)
        V = np.asarray(ch["V"], dtype=np.float64)
        A = np.asarray(ch["A"], dtype=np.float64)
        dur_s = float(ch.get("duration_s", max(0.02, len(Q) * 0.01)))

    if arm_planner is not None:
        if hasattr(arm_planner, "check_collision_traj") and bool(getattr(arm_planner, "_col_enabled", False)):
            ok_c, col_i = arm_planner.check_collision_traj(Q, None, block_mode="none", interpolate=False, use_cpp=bool(getattr(arm_planner, "_col_use_cpp", False)))
            if not ok_c:
                return {"ok": False, "reason": "handoff_self_collision", "hits": (col_i or {}).get("hits", [])}
        elif hasattr(arm_planner, "_collision_check_q"):
            for row in Q[::5]:
                if arm_planner._collision_check_q(row, scene=None, block_mode="none"):
                    return {"ok": False, "reason": "handoff_self_collision"}
    if corridor_grid is not None and arm_planner is not None:
        rep = audit_trajectory_corridor(Q, arm_planner, corridor_grid, table_z_m=eff_table_z)
        if str(getattr(rep, "overall_verdict", "UNKNOWN")) != "PASS":
            return {"ok": False, "reason": f"handoff_corridor_{getattr(rep, 'overall_verdict', 'BLOCKED')}"}

    ctrl = getattr(runtime, "controller", None)
    stream = getattr(ctrl, "_smooth_stream", None) if ctrl is not None else None
    if stream is None:
        return {"ok": False, "reason": "no_smooth_stream"}
    _cut_runtime_stream(runtime, "handoff_preempt", stop_s=0.12)
    stream.load(Q, 0.01, t0=float(perf_fn()) + 0.002, V=V, A=A)
    wait_res = _stream_wait_done(runtime, duration_s=dur_s, perf_fn=perf_fn, sleep_fn=sleep_fn)
    return {
        "ok": wait_res == "ok",
        "reason": wait_res,
        "T_handoff": T_handoff,
        "q_handoff": q_handoff,
        "target": det,
        "info": info,
        "duration_s": dur_s,
    }


class SmolVlaLiveOrchestrator:
    """4-stage closed-loop live orchestrator for isolated SmolVLA handoff grasp."""

    def __init__(
        self,
        *,
        runtime: Any,
        client: Any,
        scfg: SmolVlaHybridConfig,
        shield: SmolVlaSafetyShield,
        camera: Any = None,
        global_cam: Any = None,
        recorder: Any = None,
        arm_planner: Any = None,
        corridor_grid: Any = None,
        target_locator_fn: Any = None,
        vision_monitor_fn: Any = None,
        task_text: str = "grasp the wooden block",
        max_vla_steps: int = 90,
        swap_lead_s: float = 0.018,
        clock_fn: Any = time.monotonic,
        perf_fn: Any = time.perf_counter,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.runtime = runtime
        self.client = client
        self.scfg = scfg
        self.shield = shield
        self.camera = camera if camera is not None else getattr(runtime, "camera", None)
        self.global_cam = global_cam
        self.recorder = recorder
        self.arm_planner = arm_planner if arm_planner is not None else shield.arm_planner
        self.corridor_grid = corridor_grid if corridor_grid is not None else shield.corridor_grid
        self.target_locator_fn = target_locator_fn
        self.vision_monitor_fn = vision_monitor_fn
        self.task_text = str(task_text)
        self.max_vla_steps = max(1, int(max_vla_steps))
        self.swap_lead_s = float(swap_lead_s)
        self.clock_fn = clock_fn
        self.perf_fn = perf_fn
        self.sleep_fn = sleep_fn
        rcfg = dict(getattr(runtime, "_ready_cfg", None) or {})
        self._ready_cfg = rcfg
        q_ready_raw = rcfg.get("q_rad") or rcfg.get("joints_rad")
        if q_ready_raw is not None and len(q_ready_raw) >= 6:
            self.ready_q = np.asarray(q_ready_raw, dtype=np.float64)[:6]
        else:
            q0 = runtime._read_cached_q() if callable(getattr(runtime, "_read_cached_q", None)) else None
            self.ready_q = np.zeros(6, dtype=np.float64) if q0 is None else np.asarray(q0, dtype=np.float64).reshape(6)

    def _angle_open(self) -> float:
        gd = getattr(self.runtime, "grasp_driver", None)
        return float(getattr(gd, "_angle_open", 5.30))

    def _lookup_q_meas(self, t_exp: Optional[float]) -> Optional[np.ndarray]:
        gd = getattr(self.runtime, "grasp_driver", None)
        rt_core = getattr(gd, "_rt_core", None) if gd is not None else None
        lk = getattr(rt_core, "lookup_q_meas", None) if rt_core is not None else None
        if callable(lk) and t_exp is not None:
            try:
                res = lk(float(t_exp))
                if res is not None:
                    arr = np.asarray(res, dtype=np.float64).reshape(-1)[:6]
                    if arr.size == 6 and np.all(np.isfinite(arr)):
                        return arr
            except Exception:
                pass
        q_cached = self.runtime._read_cached_q() if callable(getattr(self.runtime, "_read_cached_q", None)) else None
        if q_cached is not None:
            arr = np.asarray(q_cached, dtype=np.float64).reshape(-1)[:6]
            if arr.size == 6 and np.all(np.isfinite(arr)):
                return arr
        return None

    def _read_grip_pos(self, fallback: float = 0.0) -> float:
        gp, _gt, _gs = read_gripper_telemetry(getattr(self.runtime, "grasp_driver", None))
        return float(gp) if gp is not None and math.isfinite(float(gp)) else float(fallback)

    def _move_to_ready_safe(self) -> Optional[str]:
        ctrl = getattr(self.runtime, "controller", None)
        _cut_runtime_stream(self.runtime, "smolvla_to_ready", stop_s=0.12)
        hw_dict = getattr(self.runtime, "_hw", None)
        move_fn = hw_dict.get("move_ready", _move_ready) if isinstance(hw_dict, dict) else _move_ready
        return move_fn(ctrl, self._ready_cfg)

    def _run_stage2_lift_return(self, *, slip_retries_left: int) -> dict[str, Any]:
        gd = getattr(self.runtime, "grasp_driver", None)
        if gd is not None and callable(getattr(gd, "freeze_teleop_gripper_target", None)):
            gd.freeze_teleop_gripper_target(True)
        _cut_runtime_stream(self.runtime, "vla_to_lift", stop_s=0.12)

        def _slipped_now() -> bool:
            if slip_retries_left <= 0 or gd is None or not callable(getattr(gd, "check_holding_slip", None)):
                return False
            st = gd.check_holding_slip()
            return bool(st.get("supported") and st.get("slipped"))

        ik = getattr(self.runtime, "ik", None)
        planner = getattr(ik, "_planner", None) if ik is not None else None
        ctrl = getattr(self.runtime, "controller", None)
        stream = getattr(ctrl, "_smooth_stream", None) if ctrl is not None else None
        q_cur = self._lookup_q_meas(None)
        used_cpp_lift = False
        if (
            planner is not None
            and callable(getattr(planner, "plan_blended_lift_return", None))
            and callable(getattr(ik, "fk_tcp", None))
            and stream is not None
            and q_cur is not None
        ):
            try:
                T_ready = np.asarray(ik.fk_tcp(self.ready_q), dtype=np.float64)
                lcfg = _cpp_ptp_cfg_from_runtime(self.runtime, vel_scale=self.scfg.vel_scale, table_z_m=self.scfg.table_z_m)
                lcfg.update({"pregrasp_offset_m": 0.062, "min_lift_m": 0.06, "fold_start_frac": 0.35})
                res = planner.plan_blended_lift_return(T_ready, q_cur, q_cur, lcfg)
                if res.get("ok"):
                    Q = np.asarray(res["Q"], dtype=np.float64)
                    V = np.asarray(res["V"], dtype=np.float64)
                    A = np.asarray(res["A"], dtype=np.float64)
                    dur_s = float(res.get("duration_s", max(0.05, len(Q) * 0.01)))
                    stream.load(Q, 0.01, t0=float(self.perf_fn()) + 0.002, V=V, A=A)
                    used_cpp_lift = True
                    wres = _stream_wait_done(
                        self.runtime, duration_s=dur_s, perf_fn=self.perf_fn,
                        sleep_fn=self.sleep_fn, slip_watch_fn=_slipped_now,
                    )
                    if wres == "slip_during_lift":
                        return {"ok": False, "slipped": True, "reason": "slip_during_lift", "used_cpp_lift": True}
            except EStopAbort:
                raise
            except Exception:
                used_cpp_lift = False
        if not used_cpp_lift:
            err = self._move_to_ready_safe()
            if err:
                return {"ok": False, "slipped": _slipped_now(), "reason": f"move_ready_failed:{err}", "used_cpp_lift": False}
            if _slipped_now():
                return {"ok": False, "slipped": True, "reason": "slip_during_lift", "used_cpp_lift": False}

        slip_final = gd.check_holding_slip() if (gd is not None and callable(getattr(gd, "check_holding_slip", None))) else {"supported": False}
        if slip_final.get("supported") and slip_final.get("slipped"):
            return {"ok": False, "slipped": True, "reason": "slip_at_ready", "used_cpp_lift": used_cpp_lift, "slip_report": slip_final}
        return {"ok": True, "slipped": False, "reason": "completed_at_ready", "used_cpp_lift": used_cpp_lift, "slip_report": slip_final}

    def run_episode(self, *, placement_slot: str = "", split_tag: str = "eval") -> dict[str, Any]:
        gd = getattr(self.runtime, "grasp_driver", None)
        ctrl = getattr(self.runtime, "controller", None)
        stream = getattr(ctrl, "_smooth_stream", None) if ctrl is not None else None
        if stream is None:
            return {"ok": False, "stage": "boot", "reason": "no_smooth_stream"}

        ep_t0 = float(self.clock_fn())
        ep_id: Optional[str] = None
        if self.recorder is not None and getattr(self.recorder, "enabled", True):
            ep_id = self.recorder.begin_episode(
                task_mode="smolvla_hybrid",
                target_class="object",
                extra_meta={
                    "episode_scope": self.scfg.episode_scope,
                    "gripper_mode": self.scfg.gripper_mode,
                    "action_mode": self.scfg.action_mode,
                    "placement_slot": placement_slot,
                    "split_tag": split_tag,
                    "task_text": self.task_text,
                },
            )

        def _finalize(ok_flag: bool, failure_code: Optional[str], abort_reason: str) -> None:
            if self.recorder is None or ep_id is None:
                return
            tr = getattr(gd, "_trace", None)
            trace_dump_fn = (lambda dst, _tr=tr, _s=ep_t0: _tr.dump(dst, since_t_mono=_s)) if (tr is not None and callable(getattr(tr, "dump", None))) else None
            if hasattr(self.recorder, "end_episode"):
                self.recorder.end_episode(
                    ep_id, ok=bool(ok_flag), failure_code=(None if ok_flag else failure_code),
                    abort_reason=("" if ok_flag else abort_reason), trace_dump_fn=trace_dump_fn,
                )

        retries_used = 0
        t4_faults: list[str] = []
        vla_steps_run = 0
        chunks_accepted = 0
        chunks_rejected = 0
        thermal_warned = False

        try:
            # Stage 0: Unfreeze, open jaw (never if already holding), and fly to shared 12 cm handoff.
            if gd is not None and callable(getattr(gd, "freeze_teleop_gripper_target", None)):
                gd.freeze_teleop_gripper_target(False)
            if gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding():
                lres = self._run_stage2_lift_return(slip_retries_left=0)
                _finalize(bool(lres["ok"]), None if lres["ok"] else str(lres["reason"]), str(lres["reason"]))
                return {"ok": bool(lres["ok"]), "stage": "stage2_existing_hold", "retries_used": 0, **lres}
            if gd is not None and callable(getattr(gd, "open_gripper", None)):
                gd.open_gripper(wait=False)

            hres = move_to_standard_handoff(
                self.runtime,
                handoff_height_m=self.scfg.handoff_height_m,
                table_z_m=self.scfg.table_z_m,
                vel_scale=self.scfg.vel_scale,
                target_locator_fn=self.target_locator_fn,
                arm_planner=self.arm_planner,
                corridor_grid=self.corridor_grid,
                joint_margin_deg=self.scfg.joint_margin_deg,
                floor_extra_margin_m=self.scfg.floor_extra_margin_m,
                camera_min_z_m=self.scfg.camera_min_z_m,
                perf_fn=self.perf_fn,
                sleep_fn=self.sleep_fn,
            )
            if not hres.get("ok"):
                reason = str(hres.get("reason", "stage0_handoff_failed"))
                _finalize(False, reason, reason)
                return {"ok": False, "stage": "stage0_handoff", "reason": reason, "handoff": hres}

            fatal_faults = {"camera_frozen", "border_stale", "thermal_critical", "server_predict_failed", "estop"}

            while True:
                # Stage 1: Closed-loop SmolVLA execution from the standard 12 cm handoff pose.
                ensembler = TemporalActionEnsembler(decay_m=self.scfg.ensemble_decay_m)
                freeze_mon = CameraFreezeMonitor(
                    max_repeat_frames=self.scfg.freeze_max_repeat_frames,
                    max_ts_stall_s=self.scfg.freeze_max_ts_stall_s,
                )
                self.shield.reset_rejects()
                fp0: Optional[np.ndarray] = None
                hold_streak = 0
                last_vis_t = -math.inf
                stage1_fault: Optional[str] = None
                stage1_outcome = "max_steps"
                step_idx = 0

                for cycle in range(self.max_vla_steps):
                    estop = getattr(self.runtime, "estop", None)
                    if estop is not None and getattr(estop, "latched", False):
                        raise EStopAbort("estop latched in VLA loop")

                    wrist_bgr, _depth, meta, _seq = _read_wrist_frame(self.camera)
                    now_m = float(self.clock_fn())
                    if wrist_bgr is None:
                        _cut_runtime_stream(self.runtime, "wrist_frame_missing", stop_s=0.12)
                        stage1_fault = "camera_frozen"
                        stage1_outcome = "fault"
                        break
                    t_exp = meta.get("t_mono_exposure") or meta.get("t_mono_arrival") or now_m
                    fz = freeze_mon.update(wrist_bgr, float(t_exp), now_mono=now_m)
                    if fz.get("frozen"):
                        _cut_runtime_stream(self.runtime, f"camera_{fz.get('reason', 'frozen')}", stop_s=0.12)
                        stage1_fault = "camera_frozen"
                        stage1_outcome = "fault"
                        break
                    if fp0 is None:
                        fp0 = compute_border_fingerprint(wrist_bgr)
                    elif self.scfg.border_stale_mode != "off":
                        fp_cur = compute_border_fingerprint(wrist_bgr)
                        stale, bdist = is_border_stale(fp0, fp_cur, self.scfg.border_stale_threshold)
                        if stale and self.scfg.border_stale_mode == "enforce":
                            _cut_runtime_stream(self.runtime, "border_stale", stop_s=0.12)
                            stage1_fault = "border_stale"
                            stage1_outcome = "fault"
                            break

                    if (
                        self.vision_monitor_fn is not None
                        and self.scfg.vision_monitor_hz > 0.0
                        and (now_m - last_vis_t) >= (1.0 / float(self.scfg.vision_monitor_hz)) - 1e-6
                    ):
                        last_vis_t = now_m
                        tv0 = float(self.perf_fn())
                        try:
                            vrep = self.vision_monitor_fn(wrist_bgr, meta)
                            vis_dt = float(self.perf_fn()) - tv0
                            if vis_dt > float(self.scfg.vision_timeout_s):
                                stage1_fault = "vision_monitor_timeout"
                                stage1_outcome = "fault"
                                break
                            if isinstance(vrep, dict) and vrep.get("lost"):
                                stage1_fault = str(vrep.get("reason") or "vision_target_lost")
                                stage1_outcome = "fault"
                                break
                        except Exception:
                            stage1_fault = "vision_monitor_error"
                            stage1_outcome = "fault"
                            break

                    q_meas = self._lookup_q_meas(float(t_exp))
                    if q_meas is None:
                        _cut_runtime_stream(self.runtime, "q_meas_missing", stop_s=0.12)
                        stage1_fault = "follower_feedback_missing"
                        stage1_outcome = "fault"
                        break
                    grip_pos = self._read_grip_pos(self._angle_open())
                    state7 = np.concatenate([q_meas, [grip_pos]]).astype(np.float64)
                    g_bgr = read_global_cam_bgr(self.global_cam) if self.global_cam is not None else None

                    try:
                        pred = self.client.predict_chunk(
                            wrist_bgr, state7, global_bgr=g_bgr,
                            task=self.task_text, reset_queue=(cycle == 0),
                        )
                        actions = np.asarray(pred["actions_array"], dtype=np.float64)
                    except Exception:
                        _cut_runtime_stream(self.runtime, "predict_failed", stop_s=0.12)
                        stage1_fault = "server_predict_failed"
                        stage1_outcome = "fault"
                        break

                    vla_steps_run += 1
                    ensembler.add_chunk(step_idx, actions)
                    horizon = ensembler.query_horizon(step_idx, self.scfg.horizon_steps)

                    t_swap = float(self.perf_fn()) + self.swap_lead_s
                    ev = stream.eval_state_at(t_swap) if callable(getattr(stream, "eval_state_at", None)) else None
                    q0, qd0, qdd0 = eval_stream_state_or_current(stream, t_swap, q_meas)
                    Q, V, A = build_vla_horizon_trajectory(horizon, q0, qd0, qdd0, control_hz=self.scfg.control_hz)
                    verdict = self.shield.validate_chunk(
                        Q, V, A, actions7=horizon, q_start=q0, gripper_seq=horizon[:, 6],
                    )
                    if not verdict.accepted:
                        chunks_rejected += 1
                        _cut_runtime_stream(self.runtime, f"shield_{verdict.reason}", stop_s=0.12)
                        if self.shield.consecutive_rejects >= int(self.scfg.max_consecutive_rejects):
                            stage1_fault = f"shield_consecutive_rejects:{verdict.reason}"
                            stage1_outcome = "fault"
                            break
                    else:
                        chunks_accepted += 1
                        if callable(getattr(stream, "cancel_pending", None)):
                            stream.cancel_pending()
                        if ev is not None and callable(getattr(stream, "schedule_swap", None)):
                            exp_gen = int(ev[3]) if len(ev) >= 4 else 0
                            gen = int(stream.schedule_swap(Q, V, A, 0.01, t_swap, exp_gen, 0.020))
                            if gen < 0:
                                stream.load(Q, 0.01, t0=float(self.perf_fn()) + 0.002, V=V, A=A)
                        else:
                            stream.load(Q, 0.01, t0=float(self.perf_fn()) + 0.002, V=V, A=A)

                        g_idx = min(len(horizon) - 1, max(0, int(self.scfg.replan_steps) - 1))
                        g_tgt = float(horizon[g_idx, 6])
                        if gd is not None and callable(getattr(gd, "set_gripper_teleop_angle_async", None)):
                            gd.set_gripper_teleop_angle_async(g_tgt)
                        if self.recorder is not None and ep_id is not None:
                            self.recorder.push_demo_frame(
                                ep_id, q_meas=q_meas, q_cmd=horizon[0, :6],
                                grip_pos=grip_pos, grip_target=g_tgt,
                                gripper_open=bool(g_tgt > 2.65),
                                phase="handoff_grasp",
                                color_bgr=wrist_bgr, global_bgr=g_bgr,
                                t_cam_mono=float(t_exp), t_q_mono=float(t_exp),
                            )

                    if gd is not None and callable(getattr(gd, "get_holding_thermal_status", None)):
                        th = gd.get_holding_thermal_status(
                            warn_c=self.scfg.thermal_mos_warn_c,
                            critical_c=self.scfg.thermal_mos_critical_c,
                            fallback_warn_s=self.scfg.thermal_fallback_warn_s,
                            fallback_critical_s=self.scfg.thermal_fallback_critical_s,
                        )
                        if th.get("level") == "warn":
                            thermal_warned = True
                        elif th.get("level") == "critical":
                            _cut_runtime_stream(self.runtime, "thermal_critical", stop_s=0.12)
                            stage1_fault = "thermal_critical"
                            stage1_outcome = "holding" if (callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding()) else "fault"
                            break

                    if gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding():
                        hold_streak += 1
                        if hold_streak >= 2:
                            stage1_outcome = "holding"
                            break
                    else:
                        hold_streak = 0
                        if gd is not None and callable(getattr(gd, "check_teleop_empty_grasp", None)):
                            emp = gd.check_teleop_empty_grasp(empty_margin_rad=self.scfg.empty_grasp_margin_rad)
                            if emp.get("empty_grasp"):
                                stage1_fault = "empty_grasp"
                                stage1_outcome = "fault"
                                break

                    step_idx += int(self.scfg.replan_steps)
                    self.sleep_fn(float(self.scfg.replan_steps) / float(self.scfg.control_hz))

                # Stage 2: Object held -> freeze gripper target & C++ lift/return to ready.
                if stage1_outcome == "holding" or (gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding()):
                    lres = self._run_stage2_lift_return(slip_retries_left=int(self.scfg.max_retries) - retries_used)
                    if lres.get("ok"):
                        _finalize(True, None, "")
                        return {
                            "ok": True, "stage": "completed_at_ready", "retries_used": retries_used,
                            "vla_steps_run": vla_steps_run, "chunks_accepted": chunks_accepted,
                            "chunks_rejected": chunks_rejected, "t4_faults": t4_faults,
                            "thermal_warned": thermal_warned, **lres,
                        }
                    if not lres.get("slipped") or retries_used >= int(self.scfg.max_retries):
                        reason = str(lres.get("reason", "stage2_failed"))
                        _finalize(False, reason, reason)
                        return {
                            "ok": False, "stage": "stage2_lift", "retries_used": retries_used,
                            "vla_steps_run": vla_steps_run, "chunks_accepted": chunks_accepted,
                            "chunks_rejected": chunks_rejected, "t4_faults": t4_faults, **lres,
                        }
                    stage1_fault = str(lres.get("reason") or "slip_during_lift")

                # Stage 3: Non-holding fault -> recovery or fail-safe return to ready.
                fault = str(stage1_fault or "max_steps_without_grasp")
                t4_faults.append(fault)
                base_fault = fault.split(":", 1)[0]
                if base_fault in fatal_faults or retries_used >= int(self.scfg.max_retries):
                    self._move_to_ready_safe()
                    _finalize(False, fault, fault)
                    return {
                        "ok": False, "stage": "stage3_abort", "reason": fault,
                        "retries_used": retries_used, "vla_steps_run": vla_steps_run,
                        "chunks_accepted": chunks_accepted, "chunks_rejected": chunks_rejected,
                        "t4_faults": t4_faults,
                    }

                retries_used += 1
                if gd is not None and callable(getattr(gd, "freeze_teleop_gripper_target", None)):
                    gd.freeze_teleop_gripper_target(False)
                if gd is not None and callable(getattr(gd, "open_gripper", None)):
                    gd.open_gripper(wait=False)

                r_state: dict[str, Any] = {}

                def _retreat(_qc: np.ndarray) -> np.ndarray:
                    err = self._move_to_ready_safe()
                    if err:
                        raise RuntimeError(err)
                    return self.ready_q.copy()

                def _redetect() -> Any:
                    if self.target_locator_fn is not None:
                        return self.target_locator_fn(self.runtime)
                    _c2, dep2, _m2, _s2 = _read_wrist_frame(self.camera)
                    K2 = getattr(self.camera, "K", None)
                    q_now = self._lookup_q_meas(None)
                    if dep2 is None or K2 is None or q_now is None:
                        return None
                    T2 = compose_cam_to_base_transform(self.runtime.ik.fk_tcp(q_now), getattr(self.runtime, "T_he", np.eye(4)), {})
                    return locate_tabletop_protrusion_base(dep2, K2, T2, table_z_m=self.scfg.table_z_m)

                def _handoff_q(det_obj: Any) -> np.ndarray:
                    h2 = move_to_standard_handoff(
                        self.runtime,
                        handoff_height_m=self.scfg.handoff_height_m,
                        table_z_m=self.scfg.table_z_m,
                        vel_scale=self.scfg.vel_scale,
                        target_locator_fn=(lambda _rt, _d=det_obj: _d),
                        arm_planner=self.arm_planner,
                        corridor_grid=self.corridor_grid,
                        joint_margin_deg=self.scfg.joint_margin_deg,
                        floor_extra_margin_m=self.scfg.floor_extra_margin_m,
                        camera_min_z_m=self.scfg.camera_min_z_m,
                        perf_fn=self.perf_fn,
                        sleep_fn=self.sleep_fn,
                    )
                    if not h2.get("ok") or h2.get("q_handoff") is None:
                        raise RuntimeError(str(h2.get("reason", "rehandoff_failed")))
                    r_state["handoff"] = h2
                    return np.asarray(h2["q_handoff"], dtype=np.float64)

                q_now_r = self._lookup_q_meas(None)
                rplan = plan_cpp_recovery_rehandoff(
                    fault, retries_used,
                    current_q=(self.ready_q if q_now_r is None else q_now_r),
                    retreat_q_fn=_retreat, redetect_fn=_redetect, handoff_q_fn=_handoff_q,
                )
                if rplan.detail != "ok":
                    self._move_to_ready_safe()
                    _finalize(False, rplan.detail, rplan.detail)
                    return {
                        "ok": False, "stage": "stage3_recovery_failed", "reason": rplan.detail,
                        "retries_used": retries_used, "vla_steps_run": vla_steps_run,
                        "chunks_accepted": chunks_accepted, "chunks_rejected": chunks_rejected,
                        "t4_faults": t4_faults,
                    }
        except EStopAbort as exc:
            # Physical safety invariant: hold current position and NEVER open gripper on estop!
            _cut_runtime_stream(self.runtime, "smolvla_estop", stop_s=0.12)
            t4_faults.append("estop")
            _finalize(False, "estop", str(exc))
            return {
                "ok": False, "stage": "estop_hold", "reason": str(exc) or "estop",
                "retries_used": retries_used, "vla_steps_run": vla_steps_run,
                "chunks_accepted": chunks_accepted, "chunks_rejected": chunks_rejected,
                "t4_faults": t4_faults,
            }
