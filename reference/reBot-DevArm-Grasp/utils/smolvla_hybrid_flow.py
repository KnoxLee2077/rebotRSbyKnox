"""L4 continuous SmolVLA handoff execution and safety shield.

The important contract is temporal: dataset actions are the next 30 Hz grid
q_cmd values.  Execution therefore validates an H-step continuous horizon as
one indivisible chunk and swaps it atomically into the 500 Hz stream.  Unsafe
chunks are rejected and counted; model outputs are never silently clamped.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Optional, Sequence

import numpy as np

try:
    from .base_frame_grasp import (
        fingertip_floor_drop_m, locate_tabletop_protrusion_base,
        palm_housing_floor_drop_m, plan_standard_handoff_pose,
    )
    from .camera_utils import compose_cam_to_base_transform
    from .corridor_audit import audit_trajectory_corridor, build_planning_tristate_grid
    from .cpp_backend import planner_has
    from .dataset_recorder import read_global_cam_bgr, read_gripper_telemetry
    from .estop import EStopAbort
    from .hand_servo_core import plan_hand_servo_quintic_chunk
    from .safe_exit import _move_ready
    from .smolvla_client import (
        CameraFreezeMonitor, SmolVlaClient, SmolVlaHybridConfig, TemporalActionEnsembler,
        compute_border_fingerprint, compute_grid_aligned_shift, compute_max_step_joint_rad,
        is_border_stale,
    )
except ImportError:  # pragma: no cover
    from base_frame_grasp import (
        fingertip_floor_drop_m, locate_tabletop_protrusion_base,
        palm_housing_floor_drop_m, plan_standard_handoff_pose,
    )
    from camera_utils import compose_cam_to_base_transform
    from corridor_audit import audit_trajectory_corridor, build_planning_tristate_grid
    from cpp_backend import planner_has
    from dataset_recorder import read_global_cam_bgr, read_gripper_telemetry
    from estop import EStopAbort
    from hand_servo_core import plan_hand_servo_quintic_chunk
    from safe_exit import _move_ready
    from smolvla_client import (
        CameraFreezeMonitor, SmolVlaClient, SmolVlaHybridConfig, TemporalActionEnsembler,
        compute_border_fingerprint, compute_grid_aligned_shift, compute_max_step_joint_rad,
        is_border_stale,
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
        # 20261208-03b T2: runtime-updatable target-exempt OBB + camera_box_tcp
        # 8-corner floor guard (same spec source as teleop_bridge._eval_safety;
        # only consulted when cfg.enable_3d_shield is True).
        self.target_exempt_obb: Optional[dict[str, Any]] = None
        cbox = (self.camera_cfg.get("scene_3d") or {}).get("camera_box_tcp") or {}
        raw_size = cbox.get("size_m", (0.045, 0.098, 0.042))
        raw_off = cbox.get("center_offset_from_cam_m", (-0.008, 0.0, 0.004))
        size_arr = np.asarray(raw_size, dtype=np.float64).reshape(-1)
        off_arr = np.asarray(raw_off, dtype=np.float64).reshape(-1)
        if size_arr.size != 3 or not np.all(np.isfinite(size_arr)) or np.any(size_arr <= 0.0):
            raise ValueError(f"scene_3d.camera_box_tcp.size_m must be 3 positive finite numbers, got {raw_size!r}")
        if off_arr.size != 3 or not np.all(np.isfinite(off_arr)):
            raise ValueError(f"scene_3d.camera_box_tcp.center_offset_from_cam_m must be 3 finite numbers, got {raw_off!r}")
        self._cam_box_offset = off_arr.copy()
        hx, hy, hz = 0.5 * size_arr
        self._cam_box_local_corners = np.array([
            [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
            [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
        ], dtype=np.float64)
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

    def update_corridor_grid(self, grid: Any, *,
                             target_exempt_obb: Optional[dict[str, Any]] = None) -> None:
        """Attach/refresh the runtime tri-state corridor grid and exempt OBB
        (20261208-03b T2). ``target_exempt_obb`` is a dict with keys
        ``center``/``size_m`` plus optional ``R``/``pad_m`` (see
        ``corridor_audit._normalize_target_exempt``)."""
        self.corridor_grid = grid
        self.target_exempt_obb = None if target_exempt_obb is None else dict(target_exempt_obb)

    def _camera_box_corners_z(self, T_tcp: np.ndarray) -> np.ndarray:
        R = T_tcp[:3, :3]
        center_tcp = self.T_hand_eye[:3, 3] + self._cam_box_offset
        c_w_z = float(R[2, :] @ center_tcp + T_tcp[2, 3])
        return self._cam_box_local_corners @ R[2, :] + c_w_z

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
            cam_box_zmin = math.inf
            tilt_max = 0.0
            shield_3d = bool(getattr(self.cfg, "enable_3d_shield", False))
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
                if shield_3d:
                    cam_box_zmin = min(cam_box_zmin, float(np.min(self._camera_box_corners_z(T))))
                # Match teleop_bridge.py: tool approach axis on ReBot-Arm RS is R[:, 0].
                tool_x = R[:, 0]
                down_cos = float(np.clip(-float(tool_x[2]) / max(1e-12, float(np.linalg.norm(tool_x))), -1.0, 1.0))
                tilt_max = max(tilt_max, math.degrees(math.acos(down_cos)))
            floor_min = self.table_z_m + float(self.cfg.floor_extra_margin_m)
            if zmin < floor_min:
                return self._reject("floor_clearance", zmin=zmin, floor_min=floor_min)
            if cam_zmin < self.table_z_m + float(self.cfg.camera_min_z_m):
                return self._reject("camera_height", cam_zmin=cam_zmin)
            if shield_3d and cam_box_zmin < floor_min:
                return self._reject("camera_box_floor", min_z=cam_box_zmin, floor_min=floor_min)
            if tilt_max > float(self.cfg.max_tilt_deg):
                return self._reject("camera_tilt", tilt_deg=tilt_max)

        if check_corridor and self.corridor_grid is not None and self.arm_planner is not None:
            try:
                if bool(getattr(self.cfg, "enable_3d_shield", False)):
                    rep = audit_trajectory_corridor(
                        Qa, self.arm_planner, self.corridor_grid,
                        table_z_m=self.table_z_m,
                        corridor_native_backend=True,
                        cpp_backend=bool(getattr(self.corridor_grid, "cpp_backend", False)),
                        target_exempt_obb=self.target_exempt_obb,
                        unknown_policy=str(getattr(self.cfg, "corridor_unknown_policy", "allow_target_halo_shadow")),
                        max_occ_voxels=int(getattr(self.cfg, "corridor_max_occ_voxels", 0)),
                        max_unknown_voxels=int(getattr(self.cfg, "corridor_max_unknown_voxels", 0)),
                        target_halo_radius_m=float(getattr(self.cfg, "corridor_target_halo_radius_m", 0.06)),
                    )
                else:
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


class _AsyncChunkLogger:
    """Bounded non-blocking per-chunk JSONL + exact-wire JPEG disk logger."""

    def __init__(self, jsonl_path: str | Path, *, max_queue: int = 256) -> None:
        self.jsonl_path = Path(jsonl_path).expanduser().resolve()
        self.frames_dir = self.jsonl_path.parent / f"{self.jsonl_path.stem}_frames"
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._q: queue.Queue[Optional[dict[str, Any]]] = queue.Queue(maxsize=max(16, int(max_queue)))
        self._lock = threading.Lock()
        self._closed = False
        self.errors = 0
        self.dropped = 0
        self.written = 0
        self._thread = threading.Thread(
            target=self._worker,
            name="vla-async-chunk-logger",
            daemon=True,
        )
        self._thread.start()

    def enqueue(
        self,
        record: dict[str, Any],
        *,
        wrist_jpeg_bytes: Optional[bytes] = None,
        global_jpeg_bytes: Optional[bytes] = None,
    ) -> bool:
        if self._closed:
            return False
        try:
            self._q.put_nowait({
                "type": "item",
                "record": record,
                "wrist_bytes": wrist_jpeg_bytes,
                "global_bytes": global_jpeg_bytes,
            })
            return True
        except queue.Full:
            with self._lock:
                self.dropped += 1
            return False
        except Exception:
            with self._lock:
                self.errors += 1
            return False

    def flush(self, timeout_s: float = 3.0) -> bool:
        if self._closed or not self._thread.is_alive():
            return True
        ev = threading.Event()
        try:
            self._q.put({"type": "flush", "ev": ev}, timeout=max(0.1, float(timeout_s)))
        except Exception:
            return False
        return bool(ev.wait(timeout=max(0.1, float(timeout_s))))

    def close(self, timeout_s: float = 3.0) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._q.put(None, timeout=max(0.1, float(timeout_s)))
        except Exception:
            pass
        self._thread.join(timeout=max(0.1, float(timeout_s)))

    def _worker(self) -> None:
        try:
            f = open(self.jsonl_path, "a", encoding="utf-8")
        except Exception:
            with self._lock:
                self.errors += 1
            return
        try:
            while True:
                item = self._q.get()
                try:
                    if item is None:
                        break
                    if item.get("type") == "flush":
                        f.flush()
                        ev = item.get("ev")
                        if ev is not None:
                            ev.set()
                        continue
                    rec = dict(item["record"])
                    w_bytes = item.get("wrist_bytes")
                    if w_bytes:
                        w_name = str(
                            rec.get("wrist_jpeg_filename")
                            or f"ep{int(rec.get('episode', 0))}_cyc{int(rec.get('cycle', 0)):04d}.jpg"
                        )
                        (self.frames_dir / w_name).write_bytes(w_bytes)
                        rec["wrist_jpeg_filename"] = w_name
                        rec["wrist_jpeg_relpath"] = f"{self.frames_dir.name}/{w_name}"
                        if not rec.get("wrist_jpeg_sha256"):
                            rec["wrist_jpeg_sha256"] = hashlib.sha256(w_bytes).hexdigest()
                    g_bytes = item.get("global_bytes")
                    if g_bytes:
                        g_name = str(
                            rec.get("global_jpeg_filename")
                            or f"ep{int(rec.get('episode', 0))}_cyc{int(rec.get('cycle', 0)):04d}_global.jpg"
                        )
                        (self.frames_dir / g_name).write_bytes(g_bytes)
                        rec["global_jpeg_filename"] = g_name
                        rec["global_jpeg_relpath"] = f"{self.frames_dir.name}/{g_name}"
                        if not rec.get("global_jpeg_sha256"):
                            rec["global_jpeg_sha256"] = hashlib.sha256(g_bytes).hexdigest()
                    f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
                    with self._lock:
                        self.written += 1
                except Exception:
                    with self._lock:
                        self.errors += 1
                finally:
                    try:
                        self._q.task_done()
                    except Exception:
                        pass
            try:
                f.flush()
            except Exception:
                pass
        finally:
            try:
                f.close()
            except Exception:
                pass


def derive_target_exempt_obb(
    grid: Any,
    det_center: Sequence[float],
    *,
    pad_m: float = 0.015,
    fallback_box_m: Sequence[float] = (0.09, 0.09, 0.12),
    match_radius_m: float = 0.10,
    min_voxels: int = 6,
    table_z_m: float = 0.0,
    table_mask_m: Optional[float] = None,
    max_extent_scale: float = 2.0,
) -> dict[str, Any]:
    """Derive the target-exempt island OBB for the corridor shield
    (task book 20261208-03b T2 — single source shared by the live Stage 0
    build and the paired offline replay).

    The tabletop layer (voxel centres at/below ``table_z_m + table_mask_m``)
    is masked out before connected-component clustering, so the target does
    NOT fuse with the table surface and nearby non-target obstacles into one
    giant exempt box (audit 20261209 — without the mask, a component
    containing the whole table passes the centre-distance test).  A
    component whose tight-AABB extent on any axis exceeds
    ``max_extent_scale * fallback_box_m`` is likewise rejected as fused and
    falls back to the axis-aligned ``fallback_box_m`` on ``det_center``.
    The returned dict carries ``R``/``center``/``size_m``/``pad_m`` (queried
    widening) — the ``corridor_audit._normalize_target_exempt`` contract.
    """
    det_c = np.asarray(det_center, dtype=np.float64).reshape(3)
    box = np.asarray(fallback_box_m, dtype=np.float64).reshape(3)
    occ_raw = np.asarray(getattr(grid, "occ_raw", None))
    exempt_obb: Optional[dict[str, Any]] = None
    if occ_raw.shape == tuple(grid.grid.shape) and np.any(occ_raw):
        vs = float(grid.voxel_size_m)
        origin = np.asarray(grid.origin_m, dtype=np.float64)
        mask_m = max(vs, 0.013) if table_mask_m is None else float(table_mask_m)
        # Mask the tabletop layer (and anything below it) BEFORE clustering.
        kz_top = int(math.floor((float(table_z_m) + mask_m - origin[2]) / vs))
        occ_above = np.array(occ_raw, dtype=bool, copy=True)
        if kz_top > 0:
            occ_above[:, :, :min(kz_top, occ_above.shape[2])] = False
        if np.any(occ_above):
            from cpp_core import require_cpp_spatial_3d  # noqa: PLC0415

            cc = require_cpp_spatial_3d().occ_connected_components_stats_core(
                np.ascontiguousarray(occ_above), int(min_voxels))
            bounds = np.asarray(cc.get("bounds_ixyz", np.zeros((0, 6))), dtype=np.int64)
            if bounds.ndim == 2 and len(bounds):
                best: Optional[tuple[np.ndarray, np.ndarray]] = None
                best_d = math.inf
                for b in bounds:
                    lo_w = origin + b[:3].astype(np.float64) * vs
                    hi_w = origin + (b[3:6].astype(np.float64) + 1.0) * vs
                    center_b = 0.5 * (lo_w + hi_w)
                    extent = np.maximum(hi_w - lo_w, vs)
                    # Reject fused blobs far larger than a plausible tabletop
                    # target — they swallowed the scene; fall back instead.
                    if np.any(extent > float(max_extent_scale) * box):
                        continue
                    d = float(np.linalg.norm(center_b - det_c))
                    if d <= float(match_radius_m) and d < best_d:
                        best = (center_b, extent)
                        best_d = d
                if best is not None:
                    exempt_obb = {"R": np.eye(3), "center": best[0],
                                  "size_m": best[1], "pad_m": float(pad_m),
                                  "source": "occ_component"}
    if exempt_obb is None:
        exempt_obb = {"R": np.eye(3), "center": det_c, "size_m": box,
                      "pad_m": float(pad_m), "source": "target_exempt_box_fallback"}
    return exempt_obb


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
        enable_latency_shift: bool = True,
        chunk_log_path: Optional[str | Path] = None,
        max_shift_steps: int = 4,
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
        self.enable_latency_shift = bool(enable_latency_shift)
        self.max_shift_steps = max(0, int(max_shift_steps))
        self.chunk_log_path = Path(chunk_log_path).expanduser().resolve() if chunk_log_path else None
        self._chunk_logger: Optional[_AsyncChunkLogger] = (
            _AsyncChunkLogger(self.chunk_log_path) if self.chunk_log_path is not None else None
        )
        self._episode_counter = 0
        self._client_supports_wire_meta = False
        try:
            sig = inspect.signature(getattr(self.client, "predict_chunk"))
            self._client_supports_wire_meta = (
                "return_wire_meta" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except Exception:
            self._client_supports_wire_meta = False
        rcfg = dict(getattr(runtime, "_ready_cfg", None) or {})
        self._ready_cfg = rcfg
        q_ready_raw = rcfg.get("q_rad") or rcfg.get("joints_rad")
        if q_ready_raw is not None and len(q_ready_raw) >= 6:
            self.ready_q = np.asarray(q_ready_raw, dtype=np.float64)[:6]
        else:
            q0 = runtime._read_cached_q() if callable(getattr(runtime, "_read_cached_q", None)) else None
            self.ready_q = np.zeros(6, dtype=np.float64) if q0 is None else np.asarray(q0, dtype=np.float64).reshape(6)

    def close(self, timeout_s: float = 3.0) -> None:
        if self._chunk_logger is not None:
            self._chunk_logger.close(timeout_s=timeout_s)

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

    def _stage0_build_corridor_shield(self, hres: dict[str, Any]) -> dict[str, Any]:
        """Stage 0 3D shield build (task book 20261208-03b T2).

        Builds the local tri-state voxel field from the live wrist depth frame
        at the standard handoff pose, then derives the target-exempt island OBB
        from the OCC connected component nearest ``hres["target"]`` (axis-
        aligned tight bounds, ``pad_m`` widening at query time). Any failure
        returns ok=False — the caller must fail the episode instead of
        degrading to a blind grasp.
        """
        cam = self.camera if self.camera is not None else getattr(self.runtime, "camera", None)
        _color, depth, meta, _seq = _read_wrist_frame(cam)
        if depth is None:
            return {"ok": False, "reason": "stage0_3d_shield_depth_missing"}
        depth_a = np.asarray(depth)
        if depth_a.ndim != 2 or depth_a.size == 0 or not np.any(depth_a > 0):
            return {"ok": False, "reason": "stage0_3d_shield_depth_all_zero"}
        K = getattr(cam, "K", None)
        if K is None and isinstance(meta, dict):
            K = meta.get("K")
        if K is None:
            return {"ok": False, "reason": "stage0_3d_shield_intrinsics_missing"}
        q_cur = self.runtime._read_cached_q() if callable(getattr(self.runtime, "_read_cached_q", None)) else None
        if q_cur is None:
            return {"ok": False, "reason": "stage0_3d_shield_q_missing"}
        q_cur = np.asarray(q_cur, dtype=np.float64).reshape(6)
        ik = getattr(self.runtime, "ik", None)
        if ik is None or not callable(getattr(ik, "fk_tcp", None)):
            return {"ok": False, "reason": "stage0_3d_shield_fk_missing"}
        T_tcp = np.asarray(ik.fk_tcp(q_cur), dtype=np.float64)
        T_he = getattr(self.runtime, "T_he", None)
        if T_he is None or np.asarray(T_he).shape != (4, 4) or not np.all(np.isfinite(np.asarray(T_he))):
            return {"ok": False, "reason": "stage0_3d_shield_hand_eye_missing"}
        T_cam2base = compose_cam_to_base_transform(
            T_tcp, np.asarray(T_he, dtype=np.float64),
            getattr(self.shield, "camera_cfg", None) or {})
        s3d = (getattr(self.shield, "camera_cfg", None) or {}).get("scene_3d") or {}

        def _ws(key: str, default: tuple[float, float]) -> tuple[float, float]:
            v = s3d.get(key)
            if isinstance(v, (list, tuple)) and len(v) == 2:
                return (float(v[0]), float(v[1]))
            return default

        grid = build_planning_tristate_grid(
            depth_a, np.asarray(K, dtype=np.float64), T_cam2base,
            workspace_x_m=_ws("workspace_x_m", (0.10, 0.78)),
            workspace_y_m=_ws("workspace_y_m", (-0.50, 0.40)),
            workspace_z_m=_ws("workspace_z_m", (-0.02, 0.38)),
            voxel_size_m=float(getattr(self.scfg, "corridor_voxel_size_m", 0.015)),
            min_depth_m=float(s3d.get("min_depth_m", 0.14)),
            max_depth_m=float(s3d.get("max_depth_m", 0.95)),
            cpp_backend=True,
        )
        if bool(grid.stats.get("depth_all_zero")):
            return {"ok": False, "reason": "stage0_3d_shield_depth_all_zero"}

        det = hres.get("target") or {}
        try:
            det_c = np.array([float(det["x"]), float(det["y"]), float(det["z_top"])],
                             dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            det_c = None
        if det_c is None or not np.all(np.isfinite(det_c)):
            return {"ok": False, "reason": "stage0_3d_shield_target_missing"}
        exempt_obb = derive_target_exempt_obb(
            grid, det_c,
            pad_m=float(getattr(self.scfg, "target_exempt_pad_m", 0.015)),
            fallback_box_m=np.asarray(getattr(self.scfg, "target_exempt_box_m", (0.09, 0.09, 0.12)),
                                      dtype=np.float64),
            table_z_m=float(getattr(self.scfg, "table_z_m", 0.0)),
        )
        self.shield.update_corridor_grid(grid, target_exempt_obb=exempt_obb)
        self.corridor_grid = grid
        return {
            "ok": True,
            "grid_stats": dict(grid.stats),
            "exempt_source": str(exempt_obb.get("source")),
            "exempt_center": [float(v) for v in exempt_obb["center"]],
            "exempt_size_m": [float(v) for v in exempt_obb["size_m"]],
        }

    def run_episode(self, *, placement_slot: str = "", split_tag: str = "eval") -> dict[str, Any]:
        gd = getattr(self.runtime, "grasp_driver", None)
        ctrl = getattr(self.runtime, "controller", None)
        stream = getattr(ctrl, "_smooth_stream", None) if ctrl is not None else None
        if stream is None:
            return {"ok": False, "stage": "boot", "reason": "no_smooth_stream"}

        ep_num = self._episode_counter
        self._episode_counter += 1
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
        # 20261208-03b audit fix: drop the previous episode's tri-state field
        # up front — a multi-episode run must never audit this episode's
        # handoff/exempt decisions against the LAST episode's stale voxels.
        if bool(getattr(self.scfg, "enable_3d_shield", False)):
            self.corridor_grid = None
            self.shield.update_corridor_grid(None)
        t4_faults: list[str] = []
        vla_steps_run = 0
        chunks_accepted = 0
        chunks_rejected = 0
        latency_shift_rejects = 0
        thermal_warned = False
        cycle_dts_ms: list[float] = []
        k_shifts: list[int] = []
        divergences: list[float] = []
        timing_keys = (
            "frame_ms", "infer_client_ms", "infer_server_ms", "traj_ms",
            "shield_ms", "swap_ms", "log_enqueue_ms", "cycle_work_ms",
            "sleep_ms", "cycle_total_ms",
        )
        timing_hist: dict[str, list[float]] = {k: [] for k in timing_keys}

        def _read_swap_stats() -> Optional[tuple[int, int]]:
            ss_fn = getattr(stream, "swap_stats", None)
            if callable(ss_fn):
                try:
                    sa, sm = ss_fn()
                    return (int(sa), int(sm))
                except Exception:
                    return None
            return None

        swap_stats_base = _read_swap_stats()

        def _telemetry_summary() -> dict[str, Any]:
            swap_applied = swap_missed = None
            cur_ss = _read_swap_stats()
            if cur_ss is not None:
                if swap_stats_base is not None:
                    swap_applied = max(0, cur_ss[0] - swap_stats_base[0])
                    swap_missed = max(0, cur_ss[1] - swap_stats_base[1])
                else:
                    swap_applied, swap_missed = cur_ss
            return {
                "cycle_dt_ms_p50": (float(np.percentile(cycle_dts_ms, 50)) if cycle_dts_ms else None),
                "k_shift_p50": (float(np.percentile(k_shifts, 50)) if k_shifts else None),
                "latency_shift_rejects": int(latency_shift_rejects),
                "timing_p50_ms": {
                    k: (float(np.percentile(vs, 50)) if vs else None) for k, vs in timing_hist.items()
                },
                "divergence_rad_p95": (float(np.percentile(divergences, 95)) if divergences else None),
                "chunk_log_path": (str(self.chunk_log_path) if self.chunk_log_path is not None else None),
                "chunk_log_errors": (int(self._chunk_logger.errors) if self._chunk_logger is not None else 0),
                "chunk_log_dropped": (int(self._chunk_logger.dropped) if self._chunk_logger is not None else 0),
                "swap_applied": swap_applied,
                "swap_missed": swap_missed,
            }

        try:
            # Stage 0: Unfreeze, open jaw (never if already holding), and fly to shared 12 cm handoff.
            if gd is not None and callable(getattr(gd, "freeze_teleop_gripper_target", None)):
                gd.freeze_teleop_gripper_target(False)
            if gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding():
                lres = self._run_stage2_lift_return(slip_retries_left=0)
                _finalize(bool(lres["ok"]), None if lres["ok"] else str(lres["reason"]), str(lres["reason"]))
                return {"ok": bool(lres["ok"]), "stage": "stage2_existing_hold", "retries_used": 0, **lres, **_telemetry_summary()}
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
                return {"ok": False, "stage": "stage0_handoff", "reason": reason, "handoff": hres, **_telemetry_summary()}

            # 20261208-03b T2: optional Stage 0 tri-state field + exempt island.
            # Any build failure stops the episode — never degrade to a blind
            # grasp while the shield is explicitly enabled.
            if bool(getattr(self.scfg, "enable_3d_shield", False)):
                try:
                    s0 = self._stage0_build_corridor_shield(hres)
                except Exception as exc:
                    s0 = {"ok": False, "reason": f"stage0_3d_shield_build_failed:{exc}"}
                if not s0.get("ok"):
                    reason = "stage0_3d_shield_build_failed"
                    _finalize(False, reason, reason)
                    return {"ok": False, "stage": "stage0_3d_shield",
                            "reason": reason, "detail": s0, **_telemetry_summary()}

            fatal_faults = {"camera_frozen", "border_stale", "thermal_critical", "server_predict_failed", "estop"}
            replan_period = float(self.scfg.replan_steps) / float(self.scfg.control_hz)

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
                t_grid0: Optional[float] = None
                prev_grid_idx: Optional[int] = None

                for cycle in range(self.max_vla_steps):
                    t_cycle_start = float(self.perf_fn())
                    t_pc0 = time.perf_counter()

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
                    t_exp = float(meta.get("t_mono_exposure") or meta.get("t_mono_arrival") or now_m)
                    if t_grid0 is None:
                        t_grid0 = t_exp
                    fz = freeze_mon.update(wrist_bgr, t_exp, now_mono=now_m)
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
                        tv0 = time.perf_counter()
                        try:
                            vrep = self.vision_monitor_fn(wrist_bgr, meta)
                            vis_dt = time.perf_counter() - tv0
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

                    q_meas = self._lookup_q_meas(t_exp)
                    if q_meas is None:
                        _cut_runtime_stream(self.runtime, "q_meas_missing", stop_s=0.12)
                        stage1_fault = "follower_feedback_missing"
                        stage1_outcome = "fault"
                        break
                    grip_pos = self._read_grip_pos(self._angle_open())
                    state7 = np.concatenate([q_meas, [grip_pos]]).astype(np.float64)
                    g_bgr = read_global_cam_bgr(self.global_cam) if self.global_cam is not None else None
                    frame_ms = max(0.0, (time.perf_counter() - t_pc0) * 1000.0)

                    t_pc_inf0 = time.perf_counter()
                    try:
                        if self._client_supports_wire_meta:
                            pred = self.client.predict_chunk(
                                wrist_bgr, state7, global_bgr=g_bgr,
                                task=self.task_text, reset_queue=(cycle == 0),
                                return_wire_meta=True,
                            )
                        else:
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
                    infer_client_ms = max(0.0, (time.perf_counter() - t_pc_inf0) * 1000.0)
                    srv_lat = pred.get("latency_ms")
                    infer_server_ms = (
                        float(srv_lat)
                        if (srv_lat is not None and not isinstance(srv_lat, bool) and math.isfinite(float(srv_lat)))
                        else None
                    )

                    vla_steps_run += 1
                    t_swap = float(self.perf_fn()) + self.swap_lead_s
                    t_pc_traj0 = time.perf_counter()

                    if self.enable_latency_shift:
                        shift_info = compute_grid_aligned_shift(
                            t_exp,
                            t_swap,
                            float(t_grid0),
                            control_hz=float(self.scfg.control_hz),
                            chunk_len=int(len(actions)),
                            horizon_steps=int(self.scfg.horizon_steps),
                            prev_grid_idx=prev_grid_idx,
                            max_shift_steps=self.max_shift_steps,
                        )
                    else:
                        shift_info = {"ok": True, "grid_idx": step_idx, "s_obs": step_idx, "k_shift": 0}
                        step_idx += int(self.scfg.replan_steps)

                    grid_idx = int(shift_info["grid_idx"])
                    s_obs = int(shift_info["s_obs"])
                    k_shift = int(shift_info["k_shift"])
                    prev_grid_idx = grid_idx
                    k_shifts.append(k_shift)

                    exec_horizon: Optional[np.ndarray] = None
                    div_max: Optional[float] = None
                    swap_gen: Optional[int] = None
                    shield_ms = 0.0
                    swap_ms = 0.0
                    break_after_log = False

                    if not bool(shift_info["ok"]):
                        traj_ms = max(0.0, (time.perf_counter() - t_pc_traj0) * 1000.0)
                        verdict = self.shield._reject(
                            "latency_shift_exceeded",
                            k_shift=k_shift,
                            shift_cap=shift_info.get("shift_cap"),
                            grid_idx=grid_idx,
                            s_obs=s_obs,
                        )
                        chunks_rejected += 1
                        latency_shift_rejects += 1
                        _cut_runtime_stream(self.runtime, "latency_shift_exceeded", stop_s=0.12)
                        if self.shield.consecutive_rejects >= int(self.scfg.max_consecutive_rejects):
                            stage1_fault = "latency_shift_exceeded"
                            stage1_outcome = "fault"
                            break_after_log = True
                    else:
                        actions_for_ens = actions[k_shift:] if k_shift > 0 else actions
                        ensembler.add_chunk(grid_idx, actions_for_ens)
                        horizon = ensembler.query_horizon(grid_idx, self.scfg.horizon_steps)
                        exec_horizon = horizon
                        div_max = ensembler.horizon_divergence_rad(grid_idx, self.scfg.horizon_steps)
                        if div_max is not None:
                            divergences.append(float(div_max))

                        ev = stream.eval_state_at(t_swap) if callable(getattr(stream, "eval_state_at", None)) else None
                        q0, qd0, qdd0 = eval_stream_state_or_current(stream, t_swap, q_meas)
                        Q, V, A = build_vla_horizon_trajectory(horizon, q0, qd0, qdd0, control_hz=self.scfg.control_hz)
                        traj_ms = max(0.0, (time.perf_counter() - t_pc_traj0) * 1000.0)

                        t_pc_sh0 = time.perf_counter()
                        verdict = self.shield.validate_chunk(
                            Q, V, A, actions7=horizon, q_start=q0, gripper_seq=horizon[:, 6],
                        )
                        shield_ms = max(0.0, (time.perf_counter() - t_pc_sh0) * 1000.0)

                        t_pc_sw0 = time.perf_counter()
                        if not verdict.accepted:
                            ensembler.pop_chunk(grid_idx)
                            chunks_rejected += 1
                            _cut_runtime_stream(self.runtime, f"shield_{verdict.reason}", stop_s=0.12)
                            if self.shield.consecutive_rejects >= int(self.scfg.max_consecutive_rejects):
                                stage1_fault = f"shield_consecutive_rejects:{verdict.reason}"
                                stage1_outcome = "fault"
                                break_after_log = True
                        else:
                            chunks_accepted += 1
                            if callable(getattr(stream, "cancel_pending", None)):
                                stream.cancel_pending()
                            t_load0 = t_swap - self.swap_lead_s + (traj_ms + shield_ms) / 1000.0 + 0.002
                            if ev is not None and callable(getattr(stream, "schedule_swap", None)):
                                exp_gen = int(ev[3]) if len(ev) >= 4 else 0
                                gen = int(stream.schedule_swap(Q, V, A, 0.01, t_swap, exp_gen, 0.020))
                                if gen < 0:
                                    gen = int(stream.load(Q, 0.01, t0=t_load0, V=V, A=A))
                            else:
                                gen = int(stream.load(Q, 0.01, t0=t_load0, V=V, A=A))
                            swap_gen = int(gen)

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
                                    t_cam_mono=t_exp, t_q_mono=t_exp,
                                )
                        swap_ms = max(0.0, (time.perf_counter() - t_pc_sw0) * 1000.0)

                    if not break_after_log and gd is not None and callable(getattr(gd, "get_holding_thermal_status", None)):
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
                            break_after_log = True

                    if not break_after_log:
                        if gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding():
                            hold_streak += 1
                            if hold_streak >= 2:
                                stage1_outcome = "holding"
                                break_after_log = True
                        else:
                            hold_streak = 0
                            if gd is not None and callable(getattr(gd, "check_teleop_empty_grasp", None)):
                                emp = gd.check_teleop_empty_grasp(empty_margin_rad=self.scfg.empty_grasp_margin_rad)
                                if emp.get("empty_grasp"):
                                    stage1_fault = "empty_grasp"
                                    stage1_outcome = "fault"
                                    break_after_log = True

                    if break_after_log:
                        work_s = 0.0
                        sleep_s = 0.0
                    else:
                        t_cycle_end = float(self.perf_fn())
                        work_s = max(0.0, t_cycle_end - t_cycle_start)
                        sleep_s = max(0.0, replan_period - work_s)

                    sleep_ms = float(sleep_s) * 1000.0
                    t_pc_enq0 = time.perf_counter()
                    log_enqueue_ms = 0.0
                    if self._chunk_logger is not None:
                        w_bytes = pred.get("wire_wrist_jpeg_bytes")
                        w_sha = pred.get("wire_wrist_jpeg_sha256")
                        if w_bytes is None:
                            w_bytes = SmolVlaClient._encode_preprocessed_bytes(
                                wrist_bgr,
                                size=self.scfg.wrist_size,
                                crop_mode=self.scfg.wrist_crop_mode,
                                roi_norm=self.scfg.wrist_roi,
                            )
                            w_sha = hashlib.sha256(w_bytes).hexdigest()
                        g_bytes = pred.get("wire_global_jpeg_bytes")
                        g_sha = pred.get("wire_global_jpeg_sha256")
                        if g_bytes is None and g_bgr is not None:
                            g_bytes = SmolVlaClient._encode_preprocessed_bytes(
                                g_bgr,
                                size=self.scfg.global_size,
                                crop_mode=self.scfg.global_crop_mode,
                                roi_norm=self.scfg.global_roi,
                            )
                            g_sha = hashlib.sha256(g_bytes).hexdigest()
                        w_fname = (
                            f"ep{ep_num}_cyc{cycle:04d}.jpg"
                            if retries_used == 0
                            else f"ep{ep_num}_r{retries_used}_cyc{cycle:04d}.jpg"
                        )
                        g_fname = (
                            f"ep{ep_num}_cyc{cycle:04d}_global.jpg"
                            if retries_used == 0
                            else f"ep{ep_num}_r{retries_used}_cyc{cycle:04d}_global.jpg"
                        )
                        rec = {
                            "episode": int(ep_num),
                            "attempt": int(retries_used),
                            "cycle": int(cycle),
                            "task_text": self.task_text,
                            "wrist_jpeg_filename": w_fname,
                            "wrist_jpeg_sha256": str(w_sha),
                            "global_jpeg_filename": (g_fname if g_bytes is not None else None),
                            "global_jpeg_sha256": (str(g_sha) if g_sha is not None else None),
                            "t_exp_mono": float(t_exp),
                            "t_swap_mono": float(t_swap),
                            "grid_idx": int(grid_idx),
                            "s_obs": int(s_obs),
                            "k_shift": int(k_shift),
                            "q_meas": [float(v) for v in q_meas],
                            "grip_pos": float(grip_pos),
                            "raw_actions": [[float(v) for v in row] for row in actions],
                            "exec_horizon": ([[float(v) for v in row] for row in exec_horizon] if exec_horizon is not None else None),
                            "ensemble_divergence_max_rad": (float(div_max) if div_max is not None else None),
                            "shield_accepted": bool(verdict.accepted),
                            "shield_reason": str(verdict.reason),
                            "shield_details": dict(verdict.details or {}),
                            "swap_gen": swap_gen,
                        }
                        t_enq_call0 = time.perf_counter()
                        prep_enq_ms = max(0.0, (t_enq_call0 - t_pc_enq0) * 1000.0)
                        cycle_work_ms = max(0.0, (t_enq_call0 - t_pc0) * 1000.0)
                        timing_rec = {
                            "frame_ms": frame_ms,
                            "infer_client_ms": infer_client_ms,
                            "infer_server_ms": infer_server_ms,
                            "traj_ms": traj_ms,
                            "shield_ms": shield_ms,
                            "swap_ms": swap_ms,
                            "log_enqueue_ms": prep_enq_ms,
                            "cycle_work_ms": cycle_work_ms,
                            "sleep_ms": sleep_ms,
                            "cycle_total_ms": cycle_work_ms + sleep_ms,
                        }
                        rec["timing_ms"] = timing_rec
                        self._chunk_logger.enqueue(
                            rec,
                            wrist_jpeg_bytes=w_bytes,
                            global_jpeg_bytes=g_bytes,
                        )
                        log_enqueue_ms = max(0.0, (time.perf_counter() - t_pc_enq0) * 1000.0)
                        timing_hist_enq_ms = log_enqueue_ms
                    else:
                        cycle_work_ms = max(0.0, (time.perf_counter() - t_pc0) * 1000.0)
                        timing_rec = {
                            "frame_ms": frame_ms,
                            "infer_client_ms": infer_client_ms,
                            "infer_server_ms": infer_server_ms,
                            "traj_ms": traj_ms,
                            "shield_ms": shield_ms,
                            "swap_ms": swap_ms,
                            "log_enqueue_ms": log_enqueue_ms,
                            "cycle_work_ms": cycle_work_ms,
                            "sleep_ms": sleep_ms,
                            "cycle_total_ms": cycle_work_ms + sleep_ms,
                        }
                        timing_hist_enq_ms = log_enqueue_ms

                    if not break_after_log:
                        t_pc_sl0 = time.perf_counter()
                        self.sleep_fn(sleep_s)
                        t_pc_sl1 = time.perf_counter()
                        actual_sleep_ms = (
                            max(0.0, (t_pc_sl1 - t_pc_sl0) * 1000.0)
                            if (self.sleep_fn is time.sleep)
                            else sleep_ms
                        )
                        cycle_dts_ms.append((work_s + sleep_s) * 1000.0)
                    else:
                        actual_sleep_ms = 0.0

                    for tk in timing_keys:
                        if tk == "log_enqueue_ms":
                            tv = timing_hist_enq_ms
                        elif tk == "sleep_ms":
                            tv = actual_sleep_ms
                        elif tk == "cycle_total_ms":
                            tv = cycle_work_ms + actual_sleep_ms
                        else:
                            tv = timing_rec.get(tk)
                        if tv is not None and math.isfinite(float(tv)):
                            timing_hist[tk].append(float(tv))

                    if break_after_log:
                        break

                # Stage 2: Object held -> freeze gripper target & C++ lift/return to ready.
                if stage1_outcome == "holding" or (gd is not None and callable(getattr(gd, "is_teleop_holding", None)) and gd.is_teleop_holding()):
                    lres = self._run_stage2_lift_return(slip_retries_left=int(self.scfg.max_retries) - retries_used)
                    if lres.get("ok"):
                        _finalize(True, None, "")
                        return {
                            "ok": True, "stage": "completed_at_ready", "retries_used": retries_used,
                            "vla_steps_run": vla_steps_run, "chunks_accepted": chunks_accepted,
                            "chunks_rejected": chunks_rejected, "t4_faults": t4_faults,
                            "thermal_warned": thermal_warned, **lres, **_telemetry_summary(),
                        }
                    if not lres.get("slipped") or retries_used >= int(self.scfg.max_retries):
                        reason = str(lres.get("reason", "stage2_failed"))
                        _finalize(False, reason, reason)
                        return {
                            "ok": False, "stage": "stage2_lift", "retries_used": retries_used,
                            "vla_steps_run": vla_steps_run, "chunks_accepted": chunks_accepted,
                            "chunks_rejected": chunks_rejected, "t4_faults": t4_faults, **lres, **_telemetry_summary(),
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
                        "t4_faults": t4_faults, **_telemetry_summary(),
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
                        "t4_faults": t4_faults, **_telemetry_summary(),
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
                "t4_faults": t4_faults, **_telemetry_summary(),
            }
        finally:
            if self._chunk_logger is not None:
                self._chunk_logger.flush(timeout_s=3.0)
