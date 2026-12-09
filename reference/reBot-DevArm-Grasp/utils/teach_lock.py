"""TeachLock — hand-guidable gravity-compensation teach mode for --stop.

Local addition for reBot-DevArm-Grasp (phase-3 teach branch). Not in
provenance lock; registered in scripts/verify_sources.py comments.

Design (task book §1/§2):

* Mounted inside ``GraspDriver._loop_cb``: while a session is active the
  driver sends the MIT frame produced here INSTEAD of
  ``controller._loop_cb``; the gripper keeps running through
  ``gripper_tick``. All motor I/O stays in the driver — this file is pure
  per-tick math so the whole state machine is unit-testable offline.
* Control law ported verbatim from the official
  ``example/10_gravity_compensation_lock.py`` class
  ``VelocityLockGravityCompensation``: ``_estimate_joint_velocity``,
  ``_end_effector_speed`` (as ``TeachKinematics.ee_speed``),
  ``_update_lock_target`` and the gain-blend/integral part of ``_loop_cb``.
  Parity with the original is asserted tick-for-tick (<1e-9) in
  tests/test_teach_lock.py.
* Parameters all come from ``rebotarm_rs.yaml`` →
  ``gravity_compensation.profiles.velocity_lock`` via
  ``load_gravity_compensation_config`` (AGENTS.md §1: reuse, no new
  numbers). Hold gains come from ``arm._mit_kp/_mit_kd`` (J2/J3 = 150/10).
* Feedback validation follows the retired
  ``backup/pre-purge-20261107:src/rebot_rs/gravity_comp.py``
  ``_validated_positions`` rules. The current motorbridge API has no
  feedback_sequence/age, so staleness is covered by an all-joint
  bit-frozen check plus a round-robin honest SDO (0x7019) cross-check.
* States: OFF → SOFTEN (gain blend hold→compliant) → ACTIVE
  (FOLLOW/LOCKED velocity lock) → STIFFEN (blend back to hold at a frozen
  target) → OFF with a controller handover. Any guardrail, Esc, or
  exception enters STIFFEN; never enable/disable/mode_mit, never kp=0 on
  gravity joints, never command a synthesized 0.0 pose.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

# Guardrail constants (backup/pre-purge-20261107:src/rebot_rs/safety.py,
# docs/运动保护-20261025.md — same physical thresholds, no new numbers).
POSITION_LIMIT_RAD = 3.0 * math.pi          # safety.py
TEMP_C = 70.0                               # safety.py TEMP_C
MAX_STEP_RAD = math.radians(10.0)           # gravity_comp.py max_step_rad
FROZEN_S = 0.15                             # ~feedback_max_age_s 0.1 + margin
DEEP_CHECK_TOL_RAD = math.radians(3.0)      # safety.py FEEDBACK_TOL_RAD
J23_OVERSPEED_RAD_S = math.radians(30.0)    # 运动保护: 2、3 号下落判据 (被动保持)
WRIST_OVERSPEED_RAD_S = math.radians(120.0) # 运动保护: 腕关节下落判据
# Teach-mode overspeed: hand-guiding legitimately moves J2/J3 at 30–60°/s, so
# the passive 30°/s drop criterion cannot apply — it made every push abort
# (field report 2026-11-08). Trip only on a SUSTAINED fast motion that a
# gravity-compensated compliant arm cannot produce by itself; reuses the
# documented wrist bound (120°/s) for all joints.
TEACH_OVERSPEED_RAD_S = WRIST_OVERSPEED_RAD_S
OVERSPEED_SUSTAIN_S = 0.05                  # ~25 ticks @500 Hz — filters spikes
NEAR_LIMIT_RAD = math.radians(5.0)          # 任务书 §2
FINGERTIP_LOW_MARGIN_M = 0.005              # 任务书 §2: 桌面 -5mm 触发
FINGERTIP_WARN_MARGIN_M = 0.010             # 任务书 §2: 先警告再触发
INTEGRAL_CLAMP_DT_S = 0.02                  # ex10: min(max(sample_dt,0),0.02)

OFF, SOFTEN, ACTIVE, STIFFEN = "OFF", "SOFTEN", "ACTIVE", "STIFFEN"

# 20261209-03 T3: C++ native teach_state enum -> python state strings
# (TEACH_* ints must match rt_loop_core.hpp).
_NATIVE_TEACH_STATES = {0: OFF, 1: SOFTEN, 2: ACTIVE, 3: STIFFEN}
# EV_TEACH_EVENT code-4 abort_code -> reason text (fault_code mapping in
# RtLoopCore::tick_native_teach; code 1 is the external request_abort).
_NATIVE_ABORT_REASONS = {
    1: "external abort",
    2: "feedback missing",
    3: "position out of range",
    4: "motor fault status",
    5: "bit-frozen feedback",
    6: "measurement jump",
    7: "measured overspeed",
    8: "SDO deep-check mismatch",
    9: "teach overspeed",
}


def missing_feedback_reason(
    snaps: list[Any], names: Optional[tuple[str, ...]] = None,
) -> Optional[str]:
    """First gate of TeachLock._validate: a None motor state is 无反馈.

    Same check GraspDriver._loop_cb_impl uses (``st is None``) and
    collect_handeye_eih ``m.get_state() is not None``. Extracted so
    ``safe_exit`` can reuse it instead of inventing a second test.
    """
    for i, st in enumerate(snaps):
        name = names[i] if names is not None and i < len(names) else f"j{i+1}"
        if st is None:
            return f"{name} 无反馈"
    return None


def _resolve_vec(value: Any, n: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(n, float(arr[0]))
    if arr.size != n:
        raise ValueError(f"per-joint param must be scalar or {n} values")
    return arr


class TeachKinematics:
    """Pinocchio-backed math for TeachLock.

    Construct with the arm model shared with GraspDriver/``_ik_chain_for_plan``.
    ``pin`` and the gravity function are imported lazily so this module stays
    importable without pinocchio installed (fakes are injected in tests).
    """

    def __init__(
        self,
        model: Any,
        data: Any,
        ee_frame_id: int,
        pad_q_for_model: Callable[[Any, np.ndarray, int], np.ndarray],
        joint_direction: Optional[np.ndarray] = None,
    ) -> None:
        import pinocchio as pin  # lazy: keeps utils importable offline

        self._pin = pin
        self._model = model
        self._data = data
        self._ee_frame_id = int(ee_frame_id)
        self._pad = pad_q_for_model
        self._joint_direction = joint_direction

        from reBotArm_control_py.dynamics import compute_generalized_gravity

        self._gravity_fn = compute_generalized_gravity

    @classmethod
    def for_arm(cls, model: Any, n_controlled: int) -> "TeachKinematics":
        """Build from the shared pinocchio model (data is created fresh so the
        500 Hz control thread never races other FK users)."""
        from reBotArm_control_py.kinematics import (
            get_end_effector_frame_id,
            pad_q_for_model,
        )

        return cls(
            model=model,
            data=model.createData(),
            ee_frame_id=get_end_effector_frame_id(model),
            pad_q_for_model=pad_q_for_model,
            joint_direction=np.ones(n_controlled),
        )

    def ee_speed(self, q: np.ndarray, qd: np.ndarray) -> tuple[float, float]:
        """Port of ex10 ``VelocityLockGravityCompensation._end_effector_speed``:
        WORLD-frame jacobian on padded model q/qd → (linear m/s, angular rad/s)."""
        pin = self._pin
        model, data = self._model, self._data
        direction = self._joint_direction
        q_for_model = q if direction is None else q * direction
        qd_for_model = qd if direction is None else qd * direction
        q_model = self._pad(model, q_for_model, len(q))
        qd_model = self._pad(model, qd_for_model, len(qd))
        pin.computeJointJacobians(model, data, q_model)
        pin.updateFramePlacements(model, data)
        jac = pin.getFrameJacobian(
            model, data, self._ee_frame_id, pin.ReferenceFrame.WORLD
        )
        v = jac @ qd_model
        return float(np.linalg.norm(v[:3])), float(np.linalg.norm(v[3:]))

    def gravity_unscaled(self, q: np.ndarray) -> np.ndarray:
        """g(q) in motor units WITHOUT tau_scale (the raw feed-forward the
        normal controller path uses); tau_scale is blended in the tick."""
        direction = self._joint_direction
        n = len(q)
        q_model = self._pad(self._model, q if direction is None else q * direction, n)
        tau_model = self._gravity_fn(self._model, q_model, self._data)[:n]
        return tau_model if direction is None else tau_model * direction

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """EE frame (pos, R) in base frame at q."""
        pin = self._pin
        q_model = self._pad(self._model, q, len(q))
        pin.forwardKinematics(self._model, self._data, q_model)
        pin.updateFramePlacement(self._model, self._data, self._ee_frame_id)
        oMf = self._data.oMf[self._ee_frame_id]
        return oMf.translation.copy(), oMf.rotation.copy()


class TeachLock:
    """Per-tick teach-mode controller: SOFTEN → ACTIVE(FOLLOW/LOCKED) → STIFFEN.

    Everything here is pure math — the driver feeds ``snapshots`` (one
    MotorState-like object per arm joint, or None) and sends the returned
    command. UI-facing requests (begin/finish/abort) are consumed inside
    ``tick`` on the control thread, so no motor I/O ever happens off-thread.
    """

    def __init__(
        self,
        *,
        n_joints: int,
        kin: Any,
        hold_kp: np.ndarray,
        hold_kd: np.ndarray,
        params: dict[str, Any],
        teach_mask: np.ndarray,
        joint_names: tuple[str, ...],
        joint_lo: Optional[np.ndarray] = None,
        joint_hi: Optional[np.ndarray] = None,
        joint_limits_rad: Optional[tuple[np.ndarray, np.ndarray]] = None,
        fingertip_beyond_tcp_m: float = 0.0,
        jaw_half_span_m: float = 0.0,
        table_z_fn: Optional[Callable[[float, float], float]] = None,
        timeout_s: float = 120.0,
        always_follow: bool = False,
        deep_check_fn: Optional[Callable[[int], float]] = None,
        deep_check_period_ticks: int = 5,
        log: Callable[[str], None] = print,
    ) -> None:
        n = int(n_joints)
        self._n = n
        self._kin = kin
        self._hold_kp = _resolve_vec(hold_kp, n)
        self._hold_kd = _resolve_vec(hold_kd, n)
        self._names = tuple(joint_names)
        if len(self._names) != n:
            raise ValueError("joint_names length must equal n_joints")
        self._mask = np.asarray(teach_mask, dtype=bool).reshape(-1)
        if self._mask.size != n:
            raise ValueError("teach_mask length must equal n_joints")
        if joint_limits_rad is not None:
            joint_lo = joint_limits_rad[0]
            joint_hi = joint_limits_rad[1]
        self._joint_lo = np.asarray(joint_lo, dtype=np.float64)[:n] if joint_lo is not None else None
        self._joint_hi = np.asarray(joint_hi, dtype=np.float64)[:n] if joint_hi is not None else None
        self._fingertip_beyond = float(fingertip_beyond_tcp_m)
        self._jaw_half_span = float(jaw_half_span_m)
        self._table_z_fn = table_z_fn
        self._timeout_s = float(timeout_s)
        self._always_follow = bool(always_follow)
        self._deep_check_fn = deep_check_fn
        self._deep_check_period = max(1, int(deep_check_period_ticks))
        self._log = log

        p = params
        self._comp_kp = np.full(n, float(p.get("kp", 8.0)))
        self._comp_kd = np.full(n, float(p.get("kd", 1.0)))
        self._ki = float(p.get("ki", 1.0))
        self._integral_limit = float(p.get("integral_limit", 0.3))
        self._tau_scale = _resolve_vec(p.get("tau_scale", 1.0), n)
        self._transition_duration = float(p.get("transition_duration", 0.5))
        self._lin_release = float(p.get("linear_release_threshold", 0.04))
        self._ang_release = float(p.get("angular_release_threshold", 0.08))
        self._lin_lock = float(p.get("linear_lock_threshold", 0.02))
        self._ang_lock = float(p.get("angular_lock_threshold", 0.04))
        self._lock_settle_s = float(p.get("lock_settle_duration", 0.15))
        self._vel_filter_tau = float(p.get("velocity_filter_time_constant", 0.03))
        self._max_sample_dt = float(p.get("max_valid_sample_dt", 0.1))
        self._integral_clamp_dt = float(p.get("integral_clamp_dt_s", INTEGRAL_CLAMP_DT_S))
        self._overspeed_rad_s = float(p.get("overspeed_rad_s", TEACH_OVERSPEED_RAD_S))
        self._overspeed_sustain_s = float(p.get("overspeed_sustain_s", OVERSPEED_SUSTAIN_S))

        # ---- session state (control thread only) ----
        self._state = OFF
        self._lock_status = "STARTUP"
        self._t_begin = 0.0
        self._t_stiffen = 0.0
        self._transition_q_hold: Optional[np.ndarray] = None
        self._masked_hold_q: Optional[np.ndarray] = None
        self._q_freeze: Optional[np.ndarray] = None
        self._kp_at_trigger: Optional[np.ndarray] = None
        self._kd_at_trigger: Optional[np.ndarray] = None
        self._integral_freeze: Optional[np.ndarray] = None
        self._q_target: Optional[np.ndarray] = None
        self._integral = np.zeros(n)
        self._following = False
        self._quiet_since: Optional[float] = None

        # example-10 velocity estimation state
        self._q_previous: Optional[np.ndarray] = None
        self._sample_time_previous: Optional[float] = None
        self._qd_filtered: Optional[np.ndarray] = None

        # ---- feedback validation state ----
        self._last_valid_q: Optional[np.ndarray] = None
        self._last_tick_t: Optional[float] = None
        self._prev_snap_q: Optional[np.ndarray] = None
        self._bit_frozen_since: Optional[float] = None
        self._tick_index = 0
        self._overspeed_since: Optional[float] = None
        self._temp_warned: set[int] = set()
        self._limit_warned: set[int] = set()
        self._below_table_warned = False
        self._timeout_warned = False

        # ---- recording / UI ----
        self._events: list[tuple[str, dict[str, Any]]] = []
        self._aborts: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._q_taught: Optional[np.ndarray] = None
        self._T_taught: Optional[np.ndarray] = None
        self._q_stiff: Optional[np.ndarray] = None
        self._q_stiff_2s: Optional[np.ndarray] = None
        self._n_attempts = 0
        self._abort_reason: Optional[str] = None
        self._warn_low = False
        self._handover: Optional[np.ndarray] = None
        self._kp_now = self._hold_kp.copy()
        self._kd_now = self._hold_kd.copy()
        self._pending: dict[str, Any] = {"begin": False, "finish": False, "abort": None, "stiffen": False}
        self._pending_lock = threading.Lock()
        self.fingertip_z: Optional[float] = None
        self.delta_vs_ref: Optional[np.ndarray] = None
        self.ref_pos: Optional[np.ndarray] = None
        self.temp_warn: Optional[str] = None  # screen-visible motor-temp warning
        self.limit_warn: Optional[str] = None  # screen-visible joint-limit warning
        self.timeout_warn = False              # screen-visible overtime flag

        # 20261209-03 T3: native zero-GIL mode — the C++ engine owns the
        # state machine; these fields only mirror it (bridge-driven).
        self._rt_core: Any = None          # set by GraspDriver.attach_teach_lock
        self._native_pend_begin = False
        self._native_following = False
        self._native_abort_reason: Optional[str] = None

    # ------------------------------------------------------------------
    # UI-facing requests (any thread)
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def active(self) -> bool:
        return self._state != OFF

    @property
    def native_owned(self) -> bool:
        """20261209-03 T3: True while the C++ zero-GIL engine owns this
        teach session (rt.native_owned_branch on the attached RtLoopCore)."""
        rt = self._rt_core
        return bool(rt is not None and getattr(rt, "native_owned_branch", False))

    @property
    def wants_arm(self) -> bool:
        """Driver routing predicate: tick the session while it is active OR
        while a begin is queued — otherwise the pending T-press could never
        be consumed and the session would never start."""
        if self.native_owned:
            return self._state != OFF or self._native_pend_begin
        if self._state != OFF:
            return True
        with self._pending_lock:
            return bool(self._pending["begin"])

    @property
    def lock_status(self) -> str:
        return self._lock_status

    @property
    def always_follow(self) -> bool:
        return self._always_follow

    @property
    def _joint_limits_lo(self) -> Optional[np.ndarray]:
        return self._joint_lo

    @property
    def _joint_limits_hi(self) -> Optional[np.ndarray]:
        return self._joint_hi

    @property
    def last_q(self) -> Optional[np.ndarray]:
        return self._last_valid_q

    @property
    def last_qd(self) -> Optional[np.ndarray]:
        return self._qd_filtered

    @property
    def warn_low(self) -> bool:
        return self._warn_low

    @property
    def warn_text(self) -> str:
        parts = []
        if self._warn_low:
            parts.append("FINGERTIP NEAR/BELOW TABLE")
        if self.limit_warn:
            parts.append(self.limit_warn)
        if self.temp_warn:
            parts.append(f"TEMP {self.temp_warn}")
        if self.timeout_warn:
            parts.append("OVERTIME")
        return "  ".join(parts)

    @property
    def aborts(self) -> list[dict[str, Any]]:
        return list(self._aborts)

    @property
    def history(self) -> list[dict[str, Any]]:
        """Results overwritten by re-teach (task book §1/§3 teach_history)."""
        return list(self._history)

    @property
    def n_attempts(self) -> int:
        return self._n_attempts

    def request_begin(self) -> bool:
        """T key. Returns False if a session is already active."""
        if self.native_owned:
            rt = self._rt_core
            try:
                ok = bool(rt.native_teach_begin())
            except Exception:
                ok = False
            self._native_pend_begin = bool(ok)
            return ok
        with self._pending_lock:
            if self._state != OFF:
                return False
            self._pending["begin"] = True
        return True

    def request_finish(self) -> str:
        """Enter key. Accepted only while ACTIVE+LOCKED (task book §1)."""
        if self.native_owned:
            try:
                rc = int(self._rt_core.native_teach_finish())
            except Exception:
                return "inactive"
            return {0: "accepted", 1: "inactive", 2: "not_locked"}.get(rc, "inactive")
        with self._pending_lock:
            if self._state != ACTIVE:
                return "inactive"
            if self._lock_status != "LOCKED":
                return "not_locked"
            self._pending["finish"] = True
        return "accepted"

    def request_abort(self, reason: str) -> None:
        """Esc key / external abort → STIFFEN without recording."""
        if self.native_owned:
            self._native_abort_reason = str(reason)
            try:
                self._rt_core.native_teach_abort(1)
            except Exception:
                pass
            return
        with self._pending_lock:
            if self._state in (SOFTEN, ACTIVE):
                self._pending["abort"] = str(reason)

    def request_stiffen(self) -> None:
        """Request transition to STIFFEN unconditionally (without recording abort)."""
        if self.native_owned:
            try:
                self._rt_core.native_teach_stiffen()
            except Exception:
                pass
            return
        with self._pending_lock:
            if self._state in (SOFTEN, ACTIVE):
                self._pending["stiffen"] = True

    def set_deep_check_fn(self, fn: Optional[Callable[[int], float]]) -> None:
        """Injected by the driver: honest SDO position read for joint i."""
        self._deep_check_fn = fn

    def set_deep_check_period(self, ticks: int) -> None:
        """Ticks between round-robin SDO checks — set from measured config,
        never guessed (the read happens inside the control tick)."""
        self._deep_check_period = max(1, int(ticks))

    def pop_events(self) -> list[tuple[str, dict[str, Any]]]:
        with self._pending_lock:
            ev, self._events = self._events, []
        return ev

    def take_handover(self) -> Optional[np.ndarray]:
        """After state returns to OFF: the frozen q to write into
        ``controller._q_target`` so the normal loop holds the same pose."""
        q = self._handover
        self._handover = None
        return q

    def mark_q_stiff_2s(self, q: np.ndarray) -> None:
        self._q_stiff_2s = np.asarray(q, dtype=np.float64).copy()

    @property
    def result(self) -> Optional[dict[str, Any]]:
        """Recording payload for a successfully finished session."""
        if self._q_taught is None:
            return None
        out = {
            "q_taught_rad": self._q_taught.tolist(),
            "n_attempts": self._n_attempts,
            "teach_joints": [self._names[i] for i in range(self._n) if self._mask[i]],
        }
        if self._T_taught is not None:
            out["T_taught"] = self._T_taught.tolist()
        if self._q_stiff is not None:
            out["q_stiff_rad"] = self._q_stiff.tolist()
            out["jump_deg"] = np.degrees(self._q_stiff - self._q_taught).tolist()
        if self._q_stiff_2s is not None:
            out["q_stiff_2s_rad"] = self._q_stiff_2s.tolist()
            if self._q_stiff is not None:
                out["drift_2s_deg"] = np.degrees(self._q_stiff_2s - self._q_stiff).tolist()
        return out

    # ------------------------------------------------------------------
    # native (zero-GIL C++) mirror callbacks (20261209-03 T3)
    # The C++ engine owns the state machine + guardrails; these handlers
    # keep state/records/warnings in sync for UI, safe_exit and flows.
    # ------------------------------------------------------------------

    def _begin_native_session(self) -> None:
        """Mirror of _consume_pending's begin block for a native SOFTEN
        entry — the C++ side has no EV event for SOFTEN, so the status
        poll detects OFF→SOFTEN and resets the session book-keeping."""
        prev = self.result
        if prev is not None:
            self._history.append(prev)
        self._t_begin = time.monotonic()
        self._q_freeze = None
        self._abort_reason = None
        self._q_taught = None
        self._T_taught = None
        self._q_stiff = None
        self._q_stiff_2s = None
        self._q_target = None
        self._integral = np.zeros(self._n)
        self._warn_low = False
        self._overspeed_since = None
        self._temp_warned.clear()
        self.temp_warn = None
        self._limit_warned.clear()
        self.limit_warn = None
        self._below_table_warned = False
        self._timeout_warned = False
        self.timeout_warn = False
        self._n_attempts += 1
        self._emit("begin", {"attempt": self._n_attempts})
        self._log(f"[Teach] begin#{self._n_attempts} (native)")

    def on_native_event(self, code: int, t: float, v: Any) -> None:
        """EV_TEACH_EVENT mirror: 1=ACTIVE entered, 2=STIFFEN done→OFF,
        3=FINISH recorded, 4=ABORT (v[1]=fault_code)."""
        if code == 1:
            self._state = ACTIVE
            self._emit("active", {})
        elif code == 3:
            q_t = np.asarray(v[1:7], dtype=np.float64)[: self._n]
            self._q_taught = q_t.copy()
            try:
                p, R = self._kin.fk(q_t)
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = p
                self._T_taught = T
            except Exception:
                pass
            self._emit("finish", {"q_taught": self._q_taught.tolist()})
            self._state = STIFFEN
        elif code == 4:
            ac = int(v[1]) if len(v) > 1 else 0
            reason = (self._native_abort_reason if ac == 1 and self._native_abort_reason
                      else self._NATIVE_ABORT_REASONS.get(ac, f"native abort {ac}"))
            self._native_abort_reason = None
            self._abort_reason = reason
            entry = {"t": time.strftime("%H:%M:%S"), "reason": reason}
            self._aborts.append(entry)
            self._emit("abort", entry)
            self._state = STIFFEN
            self._log(f"[Teach] 触发 STIFFEN：{reason}")
        elif code == 2:
            q_freeze = np.asarray(v[1:7], dtype=np.float64)[: self._n]
            self._q_freeze = q_freeze
            self._handover = q_freeze.copy()
            qs = None
            rt = self._rt_core
            if rt is not None:
                try:
                    qs = rt.native_teach_status().get("q_stiff")
                except Exception:
                    qs = None
            self._q_stiff = (None if qs is None
                             else np.asarray(qs, dtype=np.float64)[: self._n])
            self._state = OFF
            self._emit("stiffen_done",
                       {"q_stiff": None if self._q_stiff is None
                        else self._q_stiff.tolist()})

    def on_native_status(self, st: dict) -> None:
        """Per-poll mirror of rt.native_teach_status(): SOFTEN entry has no
        EV event, so the OFF→SOFTEN transition is detected here."""
        ns = int(st.get("state", 0))
        prev = self._state
        self._state = _NATIVE_TEACH_STATES.get(ns, self._state)
        if ns != 0:
            self._native_pend_begin = False
        if prev == OFF and self._state == SOFTEN:
            self._begin_native_session()
        self._native_following = bool(st.get("following", self._native_following))
        if self._state == ACTIVE:
            self._lock_status = "FOLLOW" if self._native_following else "LOCKED"
        elif self._state == SOFTEN:
            self._lock_status = "FOLLOW" if self._always_follow else "STARTUP"
        if bool(st.get("temp_warn")):
            self.temp_warn = self.temp_warn or "≥70°C"
        elif self._state in (OFF, SOFTEN, ACTIVE):
            self.temp_warn = None
        self.limit_warn = ("near joint limit" if bool(st.get("limit_warn"))
                           else None)
        lc = st.get("last_cmd")
        if lc is not None:
            self._last_valid_q = np.asarray(lc, dtype=np.float64)[: self._n]

    # ------------------------------------------------------------------
    # example-10 ports (keep bit-for-bit; parity test asserts <1e-9)
    # ------------------------------------------------------------------

    def _estimate_joint_velocity(
        self, q: np.ndarray, now: float, nominal_dt: float
    ) -> tuple[np.ndarray, float]:
        if self._q_previous is None or self._sample_time_previous is None:
            self._q_previous = q.copy()
            self._sample_time_previous = now
            self._qd_filtered = np.zeros_like(q)
            return self._qd_filtered.copy(), nominal_dt
        sample_dt = now - self._sample_time_previous
        q_previous = self._q_previous
        self._q_previous = q.copy()
        self._sample_time_previous = now
        if sample_dt <= 0.0 or sample_dt > self._max_sample_dt:
            self._qd_filtered = np.zeros_like(q)
            return self._qd_filtered.copy(), nominal_dt
        qd_raw = (q - q_previous) / sample_dt
        if self._qd_filtered is None:
            self._qd_filtered = qd_raw
        else:
            alpha = 1.0 - math.exp(-sample_dt / max(self._vel_filter_tau, 1e-6))
            self._qd_filtered += alpha * (qd_raw - self._qd_filtered)
        return self._qd_filtered.copy(), sample_dt

    def _update_lock_target(
        self, q: np.ndarray, linear_speed: float, angular_speed: float, now: float
    ) -> str:
        if self._always_follow:
            self._following = True
            self._quiet_since = None
            self._q_target = q.copy()
            # J1 硬限位 clamp：超过限位后不再跟随，停在限位处 (±160.4° = ±2.7993 rad)
            j1_lo = self._joint_limits_lo[0] if self._joint_limits_lo is not None else -2.7993
            j1_hi = self._joint_limits_hi[0] if self._joint_limits_hi is not None else 2.7993
            if self._q_target is not None:
                self._q_target[0] = float(np.clip(self._q_target[0], j1_lo, j1_hi))
            self._integral.fill(0.0)
            return "FOLLOW"

        if self._q_target is None:
            self._q_target = q.copy()
        release = (
            linear_speed > self._lin_release or angular_speed > self._ang_release
        )
        quiet = (
            linear_speed < self._lin_lock and angular_speed < self._ang_lock
        )
        if not self._following and release:
            self._following = True
            self._quiet_since = None
            self._q_target = q.copy()
            self._integral.fill(0.0)
        if self._following:
            self._q_target = q.copy()
            self._integral.fill(0.0)
            if quiet:
                if self._quiet_since is None:
                    self._quiet_since = now
                elif now - self._quiet_since >= self._lock_settle_s:
                    self._following = False
                    self._quiet_since = None
                    self._q_target = q.copy()
            else:
                self._quiet_since = None
        return "FOLLOW" if self._following else "LOCKED"

    @staticmethod
    def _transition_blend_static(elapsed: float, duration: float) -> float:
        """GravityCompensation._transition_blend — smoothstep 0→1."""
        ratio = float(np.clip(elapsed / max(duration, 1e-6), 0.0, 1.0))
        return ratio * ratio * (3.0 - 2.0 * ratio)

    # ------------------------------------------------------------------
    # feedback validation (backup gravity_comp.py _validated_positions,
    # adapted: no feedback_sequence API → bit-frozen + SDO cross-check)
    # ------------------------------------------------------------------

    def _validate(self, snaps: list[Any], now: float) -> tuple[Optional[str], Optional[np.ndarray]]:
        names = self._names
        missing = missing_feedback_reason(snaps, names)
        if missing is not None:
            return missing, None
        qs: list[float] = []
        for i, st in enumerate(snaps):
            name = names[i]
            pos = float(st.pos)
            if not math.isfinite(pos) or abs(pos) > POSITION_LIMIT_RAD:
                return f"{name} 反馈角度无效", None
            if int(getattr(st, "status_code", 0)) != 0:
                return f"{name} 故障 0x{int(st.status_code):X}", None
            # t_mos: warn-only. The field reads ≥TEMP_C persistently on this
            # hardware (field report 2026-11-08) — a warning is honest, an
            # abort is not. status_code != 0 above already gates real faults.
            t_mos = float(getattr(st, "t_mos", 0.0))
            if i not in self._temp_warned and (not math.isfinite(t_mos) or t_mos >= TEMP_C):
                self._temp_warned.add(i)
                self.temp_warn = f"{name} MOS {t_mos:.0f}°C"
                self._log(f"[Teach] 警告：{name} MOS 温度读数 {t_mos} —— 只警告不中止")
            qs.append(pos)
        q = np.array(qs, dtype=np.float64)

        # All-joint bit-frozen positions for >FROZEN_S ⇒ feedback stream dead.
        if self._prev_snap_q is not None and np.array_equal(q, self._prev_snap_q):
            if self._bit_frozen_since is None:
                self._bit_frozen_since = now
            elif now - self._bit_frozen_since > FROZEN_S:
                return "反馈冻结", None
        else:
            self._bit_frozen_since = None
        self._prev_snap_q = q

        if self._last_valid_q is not None:
            step = float(np.max(np.abs(q - self._last_valid_q)))
            if step > MAX_STEP_RAD:
                return f"单拍跳变 {math.degrees(step):.1f}° 超过上限", None
        prev_t = self._last_tick_t
        if prev_t is not None and self._last_valid_q is not None:
            dt_meas = now - prev_t
            if dt_meas >= 0.01:
                speed = float(np.max(np.abs(q - self._last_valid_q))) / dt_meas
                if speed > math.radians(45.0):
                    return f"实测速度 {math.degrees(speed):.0f}°/s 超过上限", None

        # Round-robin honest SDO cross-check (one joint per period).
        if self._deep_check_fn is not None and self._tick_index % self._deep_check_period == 0:
            i = (self._tick_index // self._deep_check_period) % self._n
            try:
                sdo = float(self._deep_check_fn(i))
            except Exception:
                return f"{names[i]} 深度校验失败（SDO 无响应）", None
            if not math.isfinite(sdo) or abs(sdo - q[i]) > DEEP_CHECK_TOL_RAD:
                return f"{names[i]} 缓存与实测不一致", None
        return None, q

    # ------------------------------------------------------------------
    # guardrails (§2) — every trigger enters STIFFEN
    # ------------------------------------------------------------------

    def _enter_stiffen(self, reason: Optional[str], now: float, q: Optional[np.ndarray]) -> None:
        if self._state == STIFFEN or self._state == OFF:
            return
        with self._pending_lock:
            self._pending["finish"] = False  # a pending Enter must not leak past stiffen
        if q is not None:
            self._q_freeze = q.copy()
        elif self._q_freeze is None:
            self._q_freeze = (
                self._last_valid_q.copy()
                if self._last_valid_q is not None
                else self._transition_q_hold.copy()
                if self._transition_q_hold is not None
                else np.zeros(self._n)
            )
        if self._always_follow and self._q_freeze is not None:
            j1_lo = self._joint_limits_lo[0] if self._joint_limits_lo is not None else -2.7993
            j1_hi = self._joint_limits_hi[0] if self._joint_limits_hi is not None else 2.7993
            self._q_freeze[0] = float(np.clip(self._q_freeze[0], j1_lo, j1_hi))
        self._kp_at_trigger = self._kp_now.copy()
        self._kd_at_trigger = self._kd_now.copy()
        self._integral_freeze = self._integral.copy()
        self._t_stiffen = now
        self._state = STIFFEN
        if reason is not None:
            self._abort_reason = reason
            entry = {"t": time.strftime("%H:%M:%S"), "reason": reason}
            self._aborts.append(entry)
            self._emit("abort", entry)
            self._log(f"[Teach] 触发 STIFFEN：{reason}")

    def _check_guardrails(self, q: np.ndarray, qd: np.ndarray, now: float) -> Optional[str]:
        # Overspeed by filtered qd (position-difference estimate, §2).
        # Teach-mode bound: sustained ≥120°/s on the worst joint — hand pushes
        # at 30–60°/s are legal (see TEACH_OVERSPEED_RAD_S comment).
        v_max_i = int(np.argmax(np.abs(qd)))
        v_max = abs(float(qd[v_max_i]))
        if v_max > self._overspeed_rad_s:
            if self._overspeed_since is None:
                self._overspeed_since = now
            elif now - self._overspeed_since >= self._overspeed_sustain_s:
                return (f"{self._names[v_max_i]} 超速 {math.degrees(v_max):.0f}°/s "
                        f"(>{math.degrees(self._overspeed_rad_s):.0f}°/s 持续{self._overspeed_sustain_s:.2f}s)")
        else:
            self._overspeed_since = None
        # Joint-limit proximity → WARN ONLY (operator may intentionally
        # explore extreme configs for IK testing; the mechanical/firmware
        # hard stop is the real boundary, and it is reachable by hand).
        self.limit_warn = None
        for i in range(self._n):
            if q[i] - self._joint_lo[i] < NEAR_LIMIT_RAD or self._joint_hi[i] - q[i] < NEAR_LIMIT_RAD:
                self.limit_warn = f"{self._names[i]} 近限位"
                if i not in self._limit_warned:
                    self._limit_warned.add(i)
                    self._log(f"[Teach] 警告：{self._names[i]} 接近限位 (<5°) —— 不中止")
        # Fingertip below table → WARN ONLY (operator feels the table while
        # hand-guiding; near/below-table teaching is a legitimate test).
        if self._table_z_fn is not None:
            p, R = self._kin.fk(q)
            tx, ty = R[:, 0], R[:, 1]
            tip_z = (
                float(p[2])
                + self._fingertip_beyond * float(tx[2])
                - self._jaw_half_span * abs(float(ty[2]))
            )
            table_z = float(self._table_z_fn(float(p[0]), float(p[1])))
            self.fingertip_z = tip_z
            if tip_z < table_z + FINGERTIP_WARN_MARGIN_M and not self._warn_low:
                self._warn_low = True
                self._log(f"[Teach] 警告：指尖 z={tip_z:.3f} m 接近桌面 z={table_z:.3f} m")
            if tip_z < table_z - FINGERTIP_LOW_MARGIN_M and not self._below_table_warned:
                self._below_table_warned = True
                self._warn_low = True
                self._log(f"[Teach] 警告：指尖 z={tip_z:.3f} m 低于桌面 z={table_z:.3f} m —— 不中止")
        # Session timeout → WARN ONLY (a LOCKED session holds rigidly at the
        # frozen target anyway; an overtime session stays under guardrails).
        if now - self._t_begin > self._timeout_s and not self._timeout_warned:
            self._timeout_warned = True
            self.timeout_warn = True
            self._log(f"[Teach] 警告：示教已超过 {self._timeout_s:.0f}s —— 不中止")
        return None

    # ------------------------------------------------------------------
    # per-tick command generation
    # ------------------------------------------------------------------

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        self._events.append((kind, payload))

    def _masked_kp_kd(self, blend: float) -> tuple[np.ndarray, np.ndarray]:
        kp = self._hold_kp + blend * (self._comp_kp - self._hold_kp)
        kd = self._hold_kd + blend * (self._comp_kd - self._hold_kd)
        kp = np.where(self._mask, kp, self._hold_kp)
        kd = np.where(self._mask, kd, self._hold_kd)
        return kp, kd

    def _cmd(self, q_target: np.ndarray, kp, kd, tau, status: str) -> dict[str, Any]:
        self._kp_now = kp.copy()
        self._kd_now = kd.copy()
        return {
            "pos": np.asarray(q_target, dtype=np.float64),
            "vel": np.zeros(self._n),
            "kp": np.asarray(kp, dtype=np.float64),
            "kd": np.asarray(kd, dtype=np.float64),
            "tau": np.asarray(tau, dtype=np.float64),
            "status": status,
        }

    def _consume_pending(self, q: np.ndarray, now: float, snaps: Optional[list] = None) -> None:
        with self._pending_lock:
            pend_begin = self._pending["begin"]
            self._pending["begin"] = False
            pend_abort = self._pending["abort"]
            self._pending["abort"] = None
            pend_finish = self._pending["finish"]
            pend_stiffen = self._pending.get("stiffen", False)
            self._pending["stiffen"] = False
        if pend_begin and self._state == OFF:
            prev = self.result  # re-teach: previous result moves to history
            if prev is not None:
                self._history.append(prev)
            self._state = SOFTEN
            self._t_begin = now
            self._transition_q_hold = q.copy()
            self._masked_hold_q = q.copy()
            self._q_freeze = None
            self._abort_reason = None
            self._q_taught = None
            self._T_taught = None
            self._q_stiff = None
            self._q_stiff_2s = None
            self._q_target = q.copy()
            if self._always_follow:
                j1_lo = self._joint_limits_lo[0] if self._joint_limits_lo is not None else -2.7993
                j1_hi = self._joint_limits_hi[0] if self._joint_limits_hi is not None else 2.7993
                self._q_target[0] = float(np.clip(self._q_target[0], j1_lo, j1_hi))
            self._integral = np.zeros(self._n)
            self._following = self._always_follow
            self._quiet_since = None
            self._q_previous = None
            self._sample_time_previous = None
            self._qd_filtered = None
            self._warn_low = False
            self._overspeed_since = None
            self._temp_warned.clear()
            self.temp_warn = None
            self._limit_warned.clear()
            self.limit_warn = None
            self._below_table_warned = False
            self._timeout_warned = False
            self.timeout_warn = False
            self._n_attempts += 1
            self._lock_status = "STARTUP"
            self._emit("begin", {"attempt": self._n_attempts})
            # field diagnostics: actual motor temps/fault bits at session start
            if snaps is not None:
                tmos = [round(float(getattr(st, "t_mos", float("nan"))), 1) for st in snaps]
                stc = [int(getattr(st, "status_code", 0)) for st in snaps]
                self._log(f"[Teach] begin#{self._n_attempts} q_deg={np.round(np.degrees(q), 1).tolist()}"
                          f" t_mos={tmos} status={stc}")
        if (pend_abort is not None or pend_stiffen) and self._state in (SOFTEN, ACTIVE):
            self._enter_stiffen(str(pend_abort) if pend_abort is not None else None, now, q)
        if pend_finish:
            if self._state == ACTIVE and self._lock_status == "LOCKED":
                with self._pending_lock:
                    self._pending["finish"] = False
                self._q_taught = q.copy()
                p, R = self._kin.fk(q)
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = p
                self._T_taught = T
                self._emit("finish", {"q_taught": self._q_taught.tolist()})
                self._enter_stiffen(None, now, q)
            elif self._state == OFF:
                with self._pending_lock:
                    self._pending["finish"] = False

    def _tick_inner(self, snaps: list[Any], now: float, dt: float) -> dict[str, Any]:
        self._tick_index += 1
        problem, q = self._validate(snaps, now)
        if problem is not None:
            if self._state in (SOFTEN, ACTIVE):
                self._enter_stiffen(problem, now, None)
            q = None
        else:
            self._last_valid_q = q
            self._last_tick_t = now
            self._consume_pending(q, now, snaps)

        if self._state == OFF:
            # Should not happen (driver routes elsewhere) — hold safely at
            # the frozen pose, not the drifting measurement.
            q_hold = self._q_freeze if self._q_freeze is not None else self._last_valid_q
            return self._cmd(q_hold if q_hold is not None else np.zeros(self._n),
                             self._hold_kp, self._hold_kd, np.zeros(self._n), "OFF")

        if self._state == STIFFEN:
            return self._stiffen_cmd(q, now)

        if q is None:
            # Invalid feedback with no valid measurement: keep last command.
            return self._frozen_cmd()

        if self._state == SOFTEN:
            elapsed = max(0.0, now - self._t_begin)
            blend = self._transition_blend_static(elapsed, self._transition_duration)
            kp, kd = self._masked_kp_kd(blend)
            q_hold = self._transition_q_hold
            q_target = q_hold + blend * (q - q_hold)
            q_target = np.where(self._mask, q_target, q_hold)
            # Gravity term: raw g(q) → tau_scale*g(q) over the blend (§1).
            g_raw = self._kin.gravity_unscaled(q)
            tau = g_raw * (1.0 + blend * (self._tau_scale - 1.0))
            self._q_target = q.copy()
            if self._always_follow:
                j1_lo = self._joint_limits_lo[0] if self._joint_limits_lo is not None else -2.7993
                j1_hi = self._joint_limits_hi[0] if self._joint_limits_hi is not None else 2.7993
                if self._q_target is not None:
                    self._q_target[0] = float(np.clip(self._q_target[0], j1_lo, j1_hi))
                q_target[0] = float(np.clip(q_target[0], j1_lo, j1_hi))
            self._integral.fill(0.0)
            self._following = self._always_follow
            self._quiet_since = None
            self._lock_status = "FOLLOW" if self._always_follow else "STARTUP"
            # velocity estimation runs during SOFTEN too so ACTIVE starts warm
            qd, _ = self._estimate_joint_velocity(q, now, dt)
            if blend >= 1.0:
                self._state = ACTIVE
                self._transition_q_hold = None
                self._emit("active", {})
            reason = self._check_guardrails(q, qd, now)
            if reason is not None:
                self._enter_stiffen(reason, now, q)
            return self._cmd(q_target, kp, kd, tau, "SOFTEN")

        # ACTIVE — ex10 control law verbatim (FOLLOW/LOCKED + integral).
        qd, sample_dt = self._estimate_joint_velocity(q, now, dt)
        linear_speed, angular_speed = self._kin.ee_speed(q, qd)
        status = self._update_lock_target(q, linear_speed, angular_speed, now)
        self._lock_status = status
        q_target = np.where(self._mask, self._q_target, self._masked_hold_q)
        g_raw = self._kin.gravity_unscaled(q)
        tau = g_raw * self._tau_scale
        if status == "LOCKED":
            integral_dt = min(max(sample_dt, 0.0), self._integral_clamp_dt)
            self._integral += self._ki * (self._q_target - q) * integral_dt
            np.clip(self._integral, -self._integral_limit, self._integral_limit, out=self._integral)
        tau = tau + self._integral
        # §2 guardrails while compliant.
        reason = self._check_guardrails(q, qd, now)
        if reason is not None:
            self._enter_stiffen(reason, now, q)
        # Display delta vs the stopped reference pose (screen line).
        if self.ref_pos is not None:
            p_now, _R = self._kin.fk(q)
            self.delta_vs_ref = (p_now - self.ref_pos) * 1000.0
        return self._cmd(q_target, kp=self._comp_kp_masked(), kd=self._comp_kd_masked(), tau=tau, status=status)

    def _comp_kp_masked(self) -> np.ndarray:
        return np.where(self._mask, self._comp_kp, self._hold_kp)

    def _comp_kd_masked(self) -> np.ndarray:
        return np.where(self._mask, self._comp_kd, self._hold_kd)

    def _stiffen_cmd(self, q: Optional[np.ndarray], now: float) -> dict[str, Any]:
        blend = self._transition_blend_static(max(0.0, now - self._t_stiffen), self._transition_duration)
        kp0 = self._kp_at_trigger if self._kp_at_trigger is not None else self._hold_kp
        kd0 = self._kd_at_trigger if self._kd_at_trigger is not None else self._hold_kd
        kp = kp0 + blend * (self._hold_kp - kp0)
        kd = kd0 + blend * (self._hold_kd - kd0)
        q_for_tau = q if q is not None else self._q_freeze
        g_raw = self._kin.gravity_unscaled(q_for_tau)
        # scaled → raw g(q) over the blend; integral decays to 0 (§1).
        tau = g_raw * (1.0 + (1.0 - blend) * (self._tau_scale - 1.0))
        if self._integral_freeze is not None:
            tau = tau + self._integral_freeze * (1.0 - blend)
        if blend >= 1.0:
            self._state = OFF
            q_meas = q if q is not None else self._last_valid_q
            self._q_stiff = None if q_meas is None else q_meas.copy()
            self._handover = self._q_freeze.copy()
            self._emit("stiffen_done", {"q_stiff": None if q_meas is None else q_meas.tolist()})
        return self._cmd(self._q_freeze, kp, kd, tau, "STIFFEN")

    def _frozen_cmd(self) -> dict[str, Any]:
        """No valid feedback: hold the last valid/frozen target — never 0.0."""
        q_hold = self._q_freeze if self._q_freeze is not None else self._last_valid_q
        if q_hold is None:
            q_hold = np.zeros(self._n)
        return self._cmd(q_hold, self._hold_kp, self._hold_kd, np.zeros(self._n), "FROZEN")

    def tick(self, snaps: list[Any], now: float, dt: float) -> dict[str, Any]:
        """One control tick. All exceptions degrade to STIFFEN — the caller's
        control loop must never die silently on a teach frame."""
        if self.native_owned:
            # 20261209-03 T3: the C++ engine owns the MIT frame; a stray
            # python tick must not run a second state machine.
            return self._frozen_cmd()
        try:
            return self._tick_inner(snaps, now, dt)
        except Exception as exc:  # §2: exceptions → log + STIFFEN, never pass
            self._log(f"[Teach] 控制循环异常: {exc}")
            try:
                self._enter_stiffen(f"控制循环异常: {exc}", now, None)
            except Exception:
                pass
            return self._frozen_cmd()
