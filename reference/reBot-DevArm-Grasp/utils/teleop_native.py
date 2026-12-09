"""L2 thin owner of the native 500 Hz teleoperation target stream.

The entry layer owns YAML/calibration parsing and passes a flat validated dict;
this module only marshals samples/control bits into ``RtLoopCore``. It does not
perform serial I/O, motor I/O, or high-level episode orchestration.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np


@dataclass
class NativeTeleopOutput:
    state: str
    q_cmd: np.ndarray
    grip_rad: float
    reason: str = ""
    align_err_deg: float = 0.0
    recording_allowed: bool = False
    violations: tuple[str, ...] = ()


_STATE_NAMES = {
    0: "DISARMED",
    1: "ALIGNING",
    2: "ACTIVE",
    3: "FAULT_HOLD",
    4: "ESTOP_HOLD",
}


def build_flat_teleop_config(
    *,
    tc: Any,
    joint_map_entries: Sequence[dict],
    joint_lo: Sequence[float],
    joint_hi: Sequence[float],
    max_joint_vel: Sequence[float],
    max_joint_acc: Sequence[float],
    max_joint_jerk: Sequence[float],
    T_hand_eye: np.ndarray,
    T_he_comp: np.ndarray,
    cam_box_size_m: Sequence[float],
    cam_box_offset_m: Sequence[float],
    fingertip_beyond_tcp_m: float,
    finger_half_thickness_m: float,
    palm_half_z_m: float,
    palm_back_x_m: float,
    collision_gripper_q: Sequence[float] = (0.04, 0.04),
    camera_bracket: Optional[dict] = None,
) -> dict:
    """Flatten already-parsed business configuration for the C++ core.

    No business defaulting lives here: every required scalar/vector is copied
    from ``tc``/the calibration/map and the C++ constructor rejects NaN or an
    omitted key before motors can be powered.
    """
    return {
        "joint_lo": np.asarray(joint_lo, dtype=np.float64),
        "joint_hi": np.asarray(joint_hi, dtype=np.float64),
        "joint_margin_deg": float(tc.joint_margin_deg),
        "table_z_m": float(tc.table_z_m),
        "floor_extra_margin_m": float(tc.floor_extra_margin_m),
        "camera_min_z_m": float(tc.camera_min_z_m),
        "max_tilt_deg": float(tc.max_tilt_deg),
        "fingertip_beyond_tcp_m": float(fingertip_beyond_tcp_m),
        "finger_half_thickness_m": float(finger_half_thickness_m),
        "palm_half_z_m": float(palm_half_z_m),
        "palm_back_x_m": float(palm_back_x_m),
        "T_hand_eye": np.asarray(T_hand_eye, dtype=np.float64),
        "T_he_comp": np.asarray(T_he_comp, dtype=np.float64),
        "cam_box_size_m": np.asarray(cam_box_size_m, dtype=np.float64),
        "cam_box_offset_m": np.asarray(cam_box_offset_m, dtype=np.float64),
        "wall_slide_mode": bool(tc.wall_slide_mode),
        "joint_map": [dict(e) for e in joint_map_entries],
        "poll_hz": float(tc.poll_hz),
        "vel_scale": float(tc.vel_scale),
        "engage_tol_deg": float(tc.engage_tol_deg),
        "align_vel_rad_s": float(tc.align_vel_rad_s),
        "disconnect_timeout_s": float(tc.disconnect_timeout_s),
        "self_collision_check_hz": float(tc.self_collision_check_hz),
        "gripper_leader_open_ratio": float(tc.gripper_leader_open_ratio),
        "gripper_open_max_rad": float(tc.gripper_open_max_rad),
        "leader_filter_alpha": float(tc.leader_filter_alpha),
        "leader_deadzone_deg": float(tc.leader_deadzone_deg),
        "soft_deadzone_enabled": bool(tc.soft_deadzone_enabled),
        "leader_one_euro_min_cutoff": float(tc.leader_one_euro_min_cutoff),
        "leader_one_euro_beta": float(tc.leader_one_euro_beta),
        "hover_lock_arm_deg": float(tc.hover_lock_arm_deg),
        "hover_lock_wrist_deg": float(tc.hover_lock_wrist_deg),
        "hover_lock_hold_s": float(tc.hover_lock_hold_s),
        "pinch_hold_s": float(tc.pinch_hold_s),
        "pinch_trigger_deg_s": float(tc.pinch_trigger_deg_s),
        "pinch_release_ramp_s": float(tc.pinch_release_ramp_s),
        "precision_scale": float(tc.precision_scale),
        "max_lead_deg": float(tc.max_lead_deg),
        "max_tcp_vel_m_s": float(tc.max_tcp_vel_m_s),
        # 20261209-01 T2: per-axis joint-space clutch offset caps (rad).
        "clutch_max_offset_rad": np.radians(
            np.asarray(tc.clutch_max_offset_deg, dtype=np.float64).reshape(6)
        ),
        "max_joint_vel": np.asarray(max_joint_vel, dtype=np.float64),
        "max_joint_acc": np.asarray(max_joint_acc, dtype=np.float64),
        "max_joint_jerk": np.asarray(max_joint_jerk, dtype=np.float64),
        "collision_gripper_q": list(collision_gripper_q),
        "camera_bracket": camera_bracket,
    }


def validate_native_teleop_config(
    flat_cfg: dict,
    package_dirs: Sequence[str],
    *,
    urdf_path: Optional[str] = None,
    ee_frame: Optional[str] = None,
) -> None:
    """Validate flattened config + Pinocchio/Coal collision setup before power-on."""
    from cpp_core import _rebot_cpp_core as _C

    if not hasattr(_C.RtLoopCore, "teleop_validate_config"):
        raise RuntimeError(
            "RtLoopCore lacks teleop_validate_config (rebuild cpp_core)"
        )
    if urdf_path is None:
        from utils.rs_kinematics.model import resolve_urdf

        urdf_resolved, _, _ = resolve_urdf(None)
        urdf_path = str(urdf_resolved)
    if ee_frame is None:
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame,
        )

        ee_frame = str(get_end_effector_frame())
    _C.RtLoopCore.teleop_validate_config(
        dict(flat_cfg),
        str(urdf_path),
        str(ee_frame),
        [str(p) for p in package_dirs],
    )


class NativeTeleopController:
    """Python-visible facade with the same small control contract as the bridge."""

    def __init__(self, rt_core: Any, flat_cfg: dict, package_dirs: Sequence[str],
                 *, joint_map: Any = None, full_cfg: Optional[dict] = None,
                 T_he: Optional[np.ndarray] = None) -> None:
        self._rt = rt_core
        self.joint_map = joint_map
        self.full_cfg = full_cfg or {}
        self.T_he = T_he
        # 20261209-01 T2: the native backend must expose the clutch endpoints —
        # never silently degrade to a backend missing the V-key contract.
        for name in ("teleop_set_clutch", "teleop_engage_relative"):
            if not hasattr(rt_core, name):
                raise RuntimeError(
                    f"RtLoopCore lacks {name} (rebuild cpp_core for the clutch key)"
                )
        self.grip_safe = 0.0
        self.q_safe: Optional[np.ndarray] = None
        self.last_qd_target = np.zeros(6, dtype=np.float64)
        self.last_reason = ""
        self.native_backend = True
        self._joint_lo = np.asarray(flat_cfg.get("joint_lo", np.zeros(6)), dtype=np.float64).reshape(6)
        self._joint_hi = np.asarray(flat_cfg.get("joint_hi", np.zeros(6)), dtype=np.float64).reshape(6)
        self._clutch_cap_rad = np.asarray(
            flat_cfg.get("clutch_max_offset_rad", np.zeros(6)), dtype=np.float64
        ).reshape(6)
        self._last_leader_deg: Optional[np.ndarray] = None
        self._prev_leader_deg: Optional[np.ndarray] = None
        rt_core.teleop_configure(dict(flat_cfg), [str(p) for p in package_dirs])
        rt_core.teleop_set_enabled(True)
        self._enabled = True

    def close(self) -> None:
        if self._enabled:
            try:
                try:
                    self.disarm()
                except Exception:
                    pass
                self._rt.teleop_set_enabled(False)
            finally:
                self._enabled = False

    def snapshot(self) -> dict:
        return self._snap()

    def _snap(self) -> dict:
        s = self._rt.teleop_snapshot()
        if s is None:
            return {"state": 0, "q_cmd": np.zeros(6), "qd_cmd": np.zeros(6),
                    "grip_target": self.grip_safe, "violations": 0,
                    "align_err_deg": 0.0, "recording_allowed": False,
                    "reason_code": 0, "precision": False}
        return s

    @property
    def state(self) -> str:
        return _STATE_NAMES.get(int(self._snap().get("state", 0)), "UNKNOWN")

    @property
    def precision_mode(self) -> bool:
        return bool(self._snap().get("precision", False))

    def arm(self, q0: Sequence[float]) -> None:
        q = np.asarray(q0, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q)):
            raise ValueError("cannot arm teleop controller without finite follower pose")
        self.q_safe = q.copy()
        try:
            self._rt.teleop_arm(q)
        except TypeError:
            self._rt.teleop_arm()

    def freeze(self) -> None:
        self._rt.teleop_freeze()

    def disarm(self) -> None:
        self._rt.teleop_disarm()
        # Native disarm is a jerk-limited braking handoff, not an instantaneous
        # velocity zero. Wait until the core reaches DISARMED and releases
        # ownership (do not return early if CMD_ARM is still queued on an active
        # 500 Hz loop) so H/R/Y/Q trajectories never race with shutdown.
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            try:
                st = int(self._snap().get("state", 0))
                owning = bool(getattr(self._rt, "teleop_owning", False))
                running = bool(getattr(self._rt, "is_running", False))
                if st == 0 and (not owning or not running):
                    return
            except Exception:
                return
            time.sleep(0.005)

    def estop(self) -> None:
        self._rt.teleop_estop()

    def clear_estop(self) -> None:
        self._rt.teleop_clear_estop()

    def start_auto_align(self) -> None:
        self._rt.teleop_start_align()

    def cancel_auto_align(self) -> None:
        self._rt.teleop_cancel_align()

    def toggle_precision_mode(self) -> bool:
        nxt = not self.precision_mode
        self._rt.teleop_set_precision(nxt)
        return nxt

    def set_precision_mode(self, enabled: bool) -> None:
        self._rt.teleop_set_precision(bool(enabled))

    @property
    def clutch_braking(self) -> bool:
        return bool(self._snap().get("clutch_braking", False))

    @property
    def clutch_engaged(self) -> bool:
        return bool(self._snap().get("clutch_engaged", False))

    @property
    def clutch_offset_active(self) -> bool:
        return bool(self._snap().get("clutch_offset_active", False))

    @property
    def clutch_offset_rad(self) -> np.ndarray:
        return np.asarray(
            self._snap().get("clutch_offset_rad", np.zeros(6)), dtype=np.float64
        ).reshape(6)

    @property
    def clutch_pause_start_t(self) -> Optional[float]:
        v = float(self._snap().get("clutch_pause_start_t", -1.0))
        return v if v >= 0.0 else None

    def _preview_offset_rad(self) -> Optional[np.ndarray]:
        """Best-effort per-axis clutch offset estimate for reject diagnostics."""
        if self.joint_map is None or self._last_leader_deg is None:
            return None
        try:
            q_map, _grip = self.joint_map.map_leader(
                self._last_leader_deg,
                prev_leader_deg=self._prev_leader_deg,
                joint_lo=self._joint_lo,
                joint_hi=self._joint_hi,
            )
        except Exception:
            return None
        s = self._snap()
        return np.asarray(s.get("q_cmd", np.zeros(6)), dtype=np.float64).reshape(6) - np.asarray(q_map, dtype=np.float64).reshape(6)

    def _offset_over_cap_msg(self, cand: np.ndarray) -> str:
        over = ", ".join(
            f"J{j + 1}={math.degrees(float(cand[j])):+.1f}deg"
            for j in range(6)
            if abs(float(cand[j])) > float(self._clutch_cap_rad[j])
        )
        return f"offset_over_cap:{over}"

    def set_clutch(self, engaged: bool, *, now: Optional[float] = None) -> tuple[bool, str]:
        self._rt.teleop_set_clutch(bool(engaged))
        want_hold = bool(engaged)
        # 20261209-01 audit fix: the C++ side resolves the command within 1–2
        # rt ticks (2–4 ms). A 0.8 s poll would starve the leader feed long
        # enough to trip the 0.2 s disconnect watchdog — and then misreport
        # the resulting FAULT_HOLD as a successful resume. Poll briefly and
        # verify state==TELEOP_ACTIVE for the release path.
        deadline = time.monotonic() + 0.05
        while time.monotonic() < deadline:
            s = self._snap()
            st = int(s.get("state", 0))
            if want_hold:
                if st == 2 and (bool(s.get("clutch_braking", False)) or bool(s.get("clutch_engaged", False))):
                    return True, "clutch_brake"
            elif st != 2:
                # Fault/disarm during release — never report it as a resume.
                return False, f"state_{st}"
            elif not bool(s.get("clutch_engaged", False)) and not bool(s.get("clutch_braking", False)):
                return True, "clutch_resume"
            time.sleep(0.002)
        cand = self._preview_offset_rad()
        if cand is not None and np.any(np.abs(cand) > self._clutch_cap_rad):
            return False, self._offset_over_cap_msg(cand)
        return False, "clutch_timeout"

    def toggle_clutch(self, *, now: Optional[float] = None) -> tuple[bool, str]:
        return self.set_clutch(not (self.clutch_engaged or self.clutch_braking), now=now)

    def engage_relative(self) -> tuple[bool, str]:
        """Relative takeover from ALIGNING (V while not engaged)."""
        s0 = self._snap()
        if int(s0.get("state", 0)) != 1:
            return False, "not_aligning"
        self._rt.teleop_engage_relative()
        deadline = time.monotonic() + 0.05
        while time.monotonic() < deadline:
            s = self._snap()
            st = int(s.get("state", 0))
            if st == 2:
                return True, "engaged_relative"
            if st != 1:
                return False, f"state_{st}"
            time.sleep(0.002)
        cand = self._preview_offset_rad()
        if cand is not None and np.any(np.abs(cand) > self._clutch_cap_rad):
            return False, self._offset_over_cap_msg(cand)
        return False, "relative_engage_rejected"

    def push_leader_sample(self, positions_deg: Sequence[float], *, ok: bool = True,
                           err_code: int = 0, t_mono: Optional[float] = None) -> None:
        arr = np.asarray(positions_deg, dtype=np.float64).reshape(7)
        self._prev_leader_deg = self._last_leader_deg
        self._last_leader_deg = arr.copy()
        self._rt.teleop_push_leader_sample(
            arr.tolist(), time.monotonic() if t_mono is None else float(t_mono), bool(ok), int(err_code))

    def update(self, leader_positions_deg: Optional[Sequence[float]], q_follower: Sequence[float],
               *, now: Optional[float] = None) -> NativeTeleopOutput:
        if leader_positions_deg is not None:
            self.push_leader_sample(leader_positions_deg, t_mono=now)
        s = self._snap()
        qcmd = np.asarray(s["q_cmd"], dtype=np.float64).reshape(6).copy()
        self.q_safe = qcmd.copy()
        self.grip_safe = float(s.get("grip_target", self.grip_safe))
        self.last_qd_target = np.asarray(s.get("qd_cmd", np.zeros(6)), dtype=np.float64).reshape(6).copy()
        bits = int(s.get("violations", 0))
        try:
            viol = tuple(self._rt.teleop_violation_names(bits))
        except Exception:
            viol = (f"bits_{bits}",) if bits else ()
        return NativeTeleopOutput(
            _STATE_NAMES.get(int(s.get("state", 0)), "UNKNOWN"), qcmd,
            self.grip_safe, str(s.get("reason_code", "")), float(s.get("align_err_deg", 0.0)),
            bool(s.get("recording_allowed", False)), viol)

    def execute_sample(self, leader_positions_deg: Sequence[float], q_follower: Sequence[float],
                       *, now: Optional[float] = None, grasp_driver: Any = None,
                       teleop_cfg: Any = None) -> NativeTeleopOutput:
        out = self.update(leader_positions_deg, q_follower, now=now)
        if grasp_driver is not None and teleop_cfg is not None and out.state == "ACTIVE":
            if getattr(teleop_cfg, "gripper_mode", "") == "impedance":
                grasp_driver.set_gripper_teleop_angle_async(
                    float(out.grip_rad),
                    move_tau_limit_nm=teleop_cfg.gripper_move_tau_limit_nm,
                    hold_tau_limit_nm=teleop_cfg.gripper_hold_tau_limit_nm,
                    kp=teleop_cfg.gripper_kp,
                    kd=teleop_cfg.gripper_kd,
                    hold_err_rad=teleop_cfg.gripper_hold_err_rad,
                    open_stall_ticks=teleop_cfg.gripper_open_stall_ticks,
                )
        return out
