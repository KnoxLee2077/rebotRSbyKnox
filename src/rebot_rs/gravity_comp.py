"""rebot_rs.gravity_comp — SafeGravityCompensation.

Official 500 Hz Pinocchio g(q) feed-forward (reBotArm_control_py
GravityCompensation) plus the example-10 velocity-lock state machine,
wrapped in the guardrails the stock version is missing:

A)  zero-power-cut start — mode_mit -> zero-gain first frame at the
    measured 0x7019 pose -> enable -> verify MIT feedback agrees -> 0.5 s
    smoothstep blend. Stock start() calls disable_all()+sleep(0.1), which
    cuts torque on a mid-air arm; this one never does.
B)  honest feedback — reads state SNAPSHOTS per tick; a stale/frozen/
    jumping/faulting stream latches FAULT with rigid hold at the last
    valid pose + g(q_last). Stock JointGroup.get_positions() returns 0.0
    on missing feedback, which would command the zero pose mid-air.
C)  --joints partial enable for bench-validating one joint's g(q).
D)  no mid-air power-down — end() switches to rigid hold + g(q) without
    disabling; safe_exit() fades and disables ONLY at the folded rest or
    with an explicit RELEASE_SUPPORTED.

Mode 'lock' (default): EE velocity above the release threshold -> FOLLOW
(q_target tracks q, pure compliant drag); below the lock threshold for a
settle window -> LOCKED (q_target frozen, bounded integral eats the
wrist-camera bias). Mode 'float': always q_target = q (example-9).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from reBotArm_control_py.actuator import RebotArm, load_gravity_compensation_config
from reBotArm_control_py.controllers import GravityCompensation
from reBotArm_control_py.kinematics import get_end_effector_frame_id

from .safety import (FADE_S, POSITION_LIMIT_RAD, SPEED_GUARD_DT_S,
                     SPEED_GUARD_RAD_S, TEMP_C, smooth)

REST_TOL_RAD = math.radians(5)
# Hold gains proven on this arm (the old lift path numbers): joint2/3
# carry the gravity load so they run kp=400. Used for FAULT_LATCH,
# end(), home_to_rest and fade — stiff, not the compliant 8.0.
HOLD_KP = (300., 400., 400., 300., 300., 300.)
HOLD_KD = (2., 3., 3., 2., 2., 2.)


@dataclass
class ArmCmd:
    """One control frame — what _loop_cb sends. Also the offline test seam."""
    pos: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray
    state: str            # STARTUP | FOLLOW | LOCKED | FAULT_LATCH


def _cfg_num(cfg, *names, default):
    """Profile keys exist under two spellings (velocity_lock uses
    linear_release_threshold etc.); accept both."""
    for name in names:
        if name in cfg:
            return float(cfg[name])
    return float(default)


class SafeGravityCompensation(GravityCompensation):
    """GravityCompensation + velocity lock + real-hardware guardrails."""

    def __init__(self, robot: RebotArm, *, mode: str = 'lock',
                 enabled_joints=None, profile: str | None = None,
                 hw_yaml: str | None = None,
                 feedback_max_age_s: float = 0.1,
                 max_step_rad: float = math.radians(10),
                 speed_guard_rad_s: float = SPEED_GUARD_RAD_S,
                 temp_c: float = TEMP_C,
                 rest_pose=None,
                 **overrides):
        if mode not in ('lock', 'float'):
            raise ValueError(f'mode must be lock|float, got {mode!r}')
        profile = profile or ('velocity_lock' if mode == 'lock' else 'basic')
        cfg = load_gravity_compensation_config(profile, hw_yaml)
        cfg.update(overrides)
        super().__init__(
            robot,
            kp=float(cfg.get('kp', 8.0)),
            kd=float(cfg.get('kd', 1.0)),
            enabled_joints=enabled_joints,
            log_every=int(cfg.get('log_every', 0)),
            tau_scale=cfg.get('tau_scale', 1.0),
            transition_duration=float(cfg.get('transition_duration', 0.5)),
            joint_direction=cfg.get('joint_direction', 1.0),
            hold_kp=cfg.get('hold_kp', list(HOLD_KP)),
            hold_kd=cfg.get('hold_kd', list(HOLD_KD)))
        self.mode = mode
        self._ki = _cfg_num(cfg, 'ki', default=1.0)
        self._integral_limit = _cfg_num(cfg, 'integral_limit', default=0.3)
        self._velocity_release_m_s = _cfg_num(
            cfg, 'linear_release_threshold', 'velocity_release_m_s', default=0.04)
        self._velocity_lock_m_s = _cfg_num(
            cfg, 'linear_lock_threshold', 'velocity_lock_m_s', default=0.02)
        self._omega_release_rad_s = _cfg_num(
            cfg, 'angular_release_threshold', 'omega_release_rad_s', default=0.08)
        self._omega_lock_rad_s = _cfg_num(
            cfg, 'angular_lock_threshold', 'omega_lock_rad_s', default=0.04)
        self._velocity_filter_tau_s = _cfg_num(
            cfg, 'velocity_filter_time_constant', 'velocity_filter_tau_s', default=0.03)
        self._lock_settle_s = _cfg_num(
            cfg, 'lock_settle_duration', 'lock_settle_s', default=0.15)
        self._max_sample_dt_s = _cfg_num(cfg, 'max_valid_sample_dt', 'max_sample_dt_s',
                                         default=0.1)
        self._integral_clamp_dt_s = _cfg_num(cfg, 'integral_clamp_dt_s', default=0.02)
        # guardrail state
        self._feedback_max_age_s = feedback_max_age_s
        self._max_step_rad = max_step_rad
        self._speed_guard_rad_s = speed_guard_rad_s
        self._temp_c = temp_c
        self._rest_pose = (None if rest_pose is None
                           else np.asarray(rest_pose, dtype=float))
        self._last_valid_q = None
        self._last_tick_t = None
        self._last_seq = None
        self._frozen_since = {}
        self._fault = None
        self._snapshot_fns = None   # test seam: list of callables -> snap|None
        # velocity-lock state (example-10 port)
        self._q_target = None
        self._q_previous = None
        self._sample_time_previous = None
        self._qd_filtered = None
        self._integral = None
        self._following = False
        self._quiet_since = None
        self._ee_frame_id = None
        self._lock_status = 'STARTUP'

    # ---------------- feedback honesty (guardrail B) ----------------

    def _arm_names(self):
        return list(self.rebotarm.arm.joint_names)

    def _snapshots(self):
        if self._snapshot_fns is not None:
            return [fn() for fn in self._snapshot_fns]
        return [self.rebotarm._motor_map[n].get_state_snapshot()
                for n in self._arm_names()]

    def _read_measured_positions(self):
        """0x7019 SDO reads — the only always-honest position source.
        get_positions() silently returns 0.0 on missing feedback; the
        compliant controller must never see a synthesized pose."""
        qs = []
        for name in self._arm_names():
            m = self.rebotarm._motor_map[name]
            qs.append(float(m.robstride_get_param_f32(0x7019)))
        return np.array(qs, dtype=float)

    def _validated_positions(self, now):
        """Per-tick honest read -> (problem|None, q|None).

        NEVER synthesizes a pose: stale, frozen, jumping, hot or faulting
        feedback is a fault string, not a number.
        """
        snaps = self._snapshots()
        names = self._arm_names()
        prev_q, prev_t = self._last_valid_q, self._last_tick_t
        qs = []
        for i, snap in enumerate(snaps):
            name = names[i]
            if snap is None:
                return f'{name} 无反馈', None
            st = snap.state
            if not math.isfinite(st.pos) or abs(st.pos) > POSITION_LIMIT_RAD:
                return f'{name} 反馈角度无效', None
            if st.status_code != 0:
                return f'{name} 故障 0x{st.status_code:X}', None
            if not math.isfinite(st.t_mos) or st.t_mos >= self._temp_c:
                return f'{name} 温度异常', None
            age = snap.feedback_age_s
            if not math.isfinite(age) or age < 0 or age > self._feedback_max_age_s:
                return f'{name} 反馈超时', None
            if self._last_seq is not None and snap.feedback_sequence <= self._last_seq[i]:
                since = self._frozen_since.setdefault(i, now)
                if now - since > self._feedback_max_age_s:
                    return f'{name} 反馈序号冻结', None
            else:
                self._frozen_since.pop(i, None)
            qs.append(st.pos)
        self._last_seq = [s.feedback_sequence for s in snaps]
        q = np.array(qs, dtype=float)
        if prev_q is not None:
            step = float(np.max(np.abs(q - prev_q)))
            if step > self._max_step_rad:
                return f'单拍跳变 {math.degrees(step):.1f}° 超过上限', None
            dt = now - prev_t
            if dt >= SPEED_GUARD_DT_S and step / dt > self._speed_guard_rad_s:
                return f'实测速度 {math.degrees(step / dt):.0f}°/s 超过上限', None
        return None, q

    # ---------------- example-10 velocity lock ----------------

    def _estimate_joint_velocity(self, q, now, fallback_dt):
        if self._q_previous is None or self._sample_time_previous is None:
            sample_dt = float(fallback_dt)
        else:
            sample_dt = now - self._sample_time_previous
        sample_dt = min(max(sample_dt, 1e-4), self._max_sample_dt_s)
        if self._q_previous is None:
            self._qd_filtered = np.zeros_like(q)
        else:
            raw = (q - self._q_previous) / sample_dt
            alpha = sample_dt / (self._velocity_filter_tau_s + sample_dt)
            self._qd_filtered = self._qd_filtered + alpha * (raw - self._qd_filtered)
        self._q_previous = q.copy()
        self._sample_time_previous = now
        return self._qd_filtered, sample_dt

    def _end_effector_speed(self, q, qd):
        """EE linear/angular speed from finite-differenced joint velocity
        through the Pinocchio frame jacobian (example-10 method — the
        firmware mechVel register is NOT rad/s on RS, never use it)."""
        try:
            n = len(q)
            q_for_model = q * self._joint_direction
            q_model = self._pad_q_for_model(self._gc_model, q_for_model, n)
            pin.forwardKinematics(self._gc_model, self._gc_data, q_model)
            pin.updateFramePlacement(self._gc_model, self._gc_data,
                                     self._ee_frame_id)
            jac = pin.computeFrameJacobian(
                self._gc_model, self._gc_data, q_model,
                self._ee_frame_id, pin.LOCAL)
            v = jac[:, :n] @ (qd * self._joint_direction)
            return float(np.linalg.norm(v[:3])), float(np.linalg.norm(v[3:]))
        except Exception:
            return float(np.linalg.norm(qd)), float(np.linalg.norm(qd))

    def _update_lock_target(self, q, linear_speed, angular_speed, now):
        releasing = (linear_speed > self._velocity_release_m_s
                     or angular_speed > self._omega_release_rad_s)
        if releasing:
            self._following = True
            self._quiet_since = None
        else:
            quiet = (linear_speed < self._velocity_lock_m_s
                     and angular_speed < self._omega_lock_rad_s)
            if quiet:
                if self._quiet_since is None:
                    self._quiet_since = now
                elif now - self._quiet_since >= self._lock_settle_s:
                    self._following = False
            else:
                self._quiet_since = None
        if self._following:
            self._q_target = q.copy()
            self._integral.fill(0.)
        return 'FOLLOW' if self._following else 'LOCKED'

    # ---------------- tick ----------------

    def _ensure_runtime(self, n):
        """Resolve the model + zero the integral once — also lets tests
        drive _compliant_command directly without the full start()."""
        if self._gc_model is None:
            self._resolve_params(n)
            self._ee_frame_id = get_end_effector_frame_id(self._gc_model)
        if self._integral is None or len(self._integral) != n:
            self._integral = np.zeros(n)

    def _compliant_command(self, q, now, dt):
        """Pure per-tick math -> ArmCmd. No motor I/O — directly testable."""
        self._ensure_runtime(len(q))
        qd, sample_dt = self._estimate_joint_velocity(q, now, dt)
        tau_g = self._gravity_comp_torque(q)
        self._last_tau_g = np.asarray(tau_g, dtype=float)
        elapsed = (self._transition_duration if self._transition_started_at is None
                   else max(0., now - self._transition_started_at))
        blend = self._transition_blend(elapsed)
        kp = self._hold_kp + blend * (self._compliant_kp - self._hold_kp)
        kd = self._hold_kd + blend * (self._compliant_kd - self._hold_kd)
        if blend < 1.0:
            q_hold = self._transition_q_hold
            q_target = q if q_hold is None else q_hold + blend * (q - q_hold)
            self._q_target = q.copy()
            self._integral.fill(0.)
            self._following = False
            status = 'STARTUP'
        elif self.mode == 'float':
            q_target = q.copy()
            self._q_target = q_target
            status = 'FOLLOW'
        else:
            if self._q_target is None and not self._following:
                self._q_target = q.copy()
            lin, ang = self._end_effector_speed(q, qd)
            status = self._update_lock_target(q, lin, ang, now)
            q_target = self._q_target
            if status == 'LOCKED':
                dt_i = min(max(sample_dt, 0.), self._integral_clamp_dt_s)
                self._integral += self._ki * (q_target - q) * dt_i
                np.clip(self._integral, -self._integral_limit,
                        self._integral_limit, out=self._integral)
        self._lock_status = status
        return ArmCmd(np.asarray(q_target, dtype=float), kp, kd,
                      tau_g + self._integral, status)

    def _fault_command(self):
        q = self._last_valid_q
        return ArmCmd(q, self._hold_kp, self._hold_kd,
                      self._gravity_comp_torque(q), 'FAULT_LATCH')

    def _loop_cb(self, robot, dt):
        now = time.perf_counter()
        problem, q = self._validated_positions(now)
        if problem is not None and self._fault is None:
            self._fault = problem
            print(f'\n安全锁存: {problem} — 保持最后有效构型')
        if self._fault is not None:
            cmd = self._fault_command()
        else:
            self._last_valid_q = q
            self._last_tick_t = now
            cmd = self._compliant_command(q, now, dt)
        self._send(robot, cmd)

    def _send(self, robot, cmd):
        robot.arm.send_mit(pos=cmd.pos, vel=np.zeros(len(cmd.pos)),
                           kp=cmd.kp, kd=cmd.kd, tau=cmd.tau)
        if robot.has_gripper:
            robot.gripper.send_mit(robot.gripper.get_positions())

    # ---------------- lifecycle (guardrails A + D) ----------------

    def start(self):
        """Guardrail A: zero-power-cut bring-up. mode_mit -> zero-gain
        first frame at the measured pose -> enable -> feedback agreement
        check -> smoothstep gain blend. No disable_all() anywhere."""
        if self._running:
            raise RuntimeError('controller already running')
        robot = self.rebotarm
        robot.connect()
        n = robot.arm.num_joints
        self._ensure_runtime(n)
        q0 = self._read_measured_positions()
        robot.arm.mode_mit()
        if robot.has_gripper:
            robot.gripper.mode_mit()
        robot.arm.send_mit(pos=q0, vel=np.zeros(n), kp=np.zeros(n),
                           kd=np.zeros(n), tau=np.zeros(n))
        for name in (self._enabled_joints or self._arm_names()):
            robot._motor_map[name].enable()
        q_now = self._await_feedback_agreement(q0)
        self._last_valid_q = q_now
        self._last_tick_t = time.perf_counter()
        self._transition_q_hold = q_now
        self._transition_started_at = None
        self._lock_status = 'STARTUP'
        robot.start_control_loop(self._loop_cb, rate=robot.rate)
        self._transition_started_at = time.perf_counter()
        self._running = True

    def _await_feedback_agreement(self, q0, timeout=0.5):
        """MIT status frames must come back agreeing with the SDO pose —
        a silent mismatch means the motor mapping is wrong; do not put
        stiffness on top of it."""
        motors = [self.rebotarm._motor_map[n] for n in self._arm_names()]
        seen = [(m.get_state_snapshot().feedback_sequence
                 if m.get_state_snapshot() is not None else -1)
                for m in motors]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            ok, qs = True, []
            for i, m in enumerate(motors):
                snap = m.get_state_snapshot()
                if snap is None or snap.feedback_sequence <= seen[i]:
                    ok = False
                    break
                st = snap.state
                if (not math.isfinite(st.pos) or abs(st.pos) > POSITION_LIMIT_RAD
                        or abs(st.pos - q0[i]) > math.radians(3)):
                    raise SystemExit(
                        f'{self._arm_names()[i]} MIT 反馈与读取不一致，未加刚度')
                qs.append(st.pos)
            if ok:
                return np.array(qs, dtype=float)
            time.sleep(0.005)
        raise SystemExit('使能后 MIT 反馈未就绪，未加刚度')

    def end(self):
        """Rigid hold + g(q) at the last valid pose — never powers down,
        never commands the 0.0-fallback pose."""
        if not self._running:
            return None
        robot = self.rebotarm
        robot.stop_control_loop()
        q_hold = (self._last_valid_q if self._last_valid_q is not None
                  else self._read_measured_positions())
        n = len(q_hold)
        robot.arm.send_mit(pos=q_hold, vel=np.zeros(n),
                           kp=self._hold_kp, kd=self._hold_kd,
                           tau=self._gravity_comp_torque(q_hold))
        if robot.has_gripper:
            robot.gripper.send_mit(robot.gripper.get_positions())
        self._running = False
        return q_hold

    def safe_exit(self, release_supported=False, fade_s=1.5, auto_home=False):
        """Guardrail D: rigid-hold first (end()), then decide.

        release_supported=True (operator declared the arm is physically
        held): fade -> disable at the current pose.
        Folded rest reached (auto_home or already there): minimum-jerk to
        rest, verify folded, fade -> disable.
        Otherwise: keep holding, return 'held' — the arm stays under
        torque, nothing is disabled mid-air.
        """
        q_hold = self.end()
        robot = self.rebotarm
        if q_hold is None:
            q_hold = self._read_measured_positions()
        if auto_home and not self._at_rest(q_hold):
            self.home_to_rest(q_hold)
            q_hold = self._read_measured_positions()
        if release_supported or self._at_rest(q_hold):
            self.fade_and_disable(q_hold, duration=fade_s)
            return 'disabled'
        print('臂不在折叠支撑位 — 保持刚性，先回 rest 再卸力')
        return 'held'

    def _at_rest(self, q):
        if self._rest_pose is None:
            return False
        q = np.asarray(q, dtype=float)
        return (abs(q[1]) < math.radians(6) and abs(q[2]) < math.radians(6)
                and float(np.max(np.abs(q - self._rest_pose))) < REST_TOL_RAD)

    def home_to_rest(self, q_start=None, max_vel=0.5, send_freq=50.0,
                     settle=0.5):
        """safe_home() generalized to the FOLD REST pose (not zero) —
        same minimum-jerk profile 10s^3-15s^4+6s^5 + g(q) feed-forward."""
        if self._rest_pose is None:
            raise SystemExit('未提供 rest_pose，无法安全归位')
        robot = self.rebotarm
        q0 = np.asarray(q_start if q_start is not None
                        else self._read_measured_positions(), dtype=float)
        n = len(q0)
        rest = self._rest_pose
        robot.arm.send_mit(pos=q0, vel=np.zeros(n), kp=self._hold_kp,
                           kd=self._hold_kd,
                           tau=self._gravity_comp_torque(q0))
        if robot.has_gripper:
            robot.gripper.send_mit(robot.gripper.get_positions())
        time.sleep(0.3)
        max_err = float(np.max(np.abs(rest - q0)))
        if max_err < 0.01:
            return
        t_total = max(2.0 * max_err / max_vel, 1e-3)
        dt_send = 1.0 / send_freq
        steps = max(2, int(t_total / dt_send))
        for i in range(steps):
            s = (i + 1) / steps
            q_traj = q0 + (rest - q0) * (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)
            robot.arm.send_mit(pos=q_traj, vel=np.zeros(n), kp=self._hold_kp,
                               kd=self._hold_kd,
                               tau=self._gravity_comp_torque(q_traj))
            if robot.has_gripper:
                robot.gripper.send_mit(robot.gripper.get_positions())
            time.sleep(dt_send)
        robot.arm.send_mit(pos=rest, vel=np.zeros(n), kp=self._hold_kp,
                           kd=self._hold_kd, tau=np.zeros(n))
        time.sleep(settle)

    def fade_and_disable(self, q_hold, duration=FADE_S, tick=0.01):
        """Bleed kp/kd to zero over `duration`, then disable. Calling this
        mid-air is the CALLER's responsibility — this only removes
        stiffness."""
        robot = self.rebotarm
        n = len(q_hold)
        tau = self._gravity_comp_torque(q_hold)
        steps = max(1, round(duration / tick))
        for k in range(steps + 1):
            f = 1 - smooth(k / steps)
            robot.arm.send_mit(pos=q_hold, vel=np.zeros(n),
                               kp=self._hold_kp * f, kd=self._hold_kd * f,
                               tau=tau)
            if robot.has_gripper:
                robot.gripper.send_mit(robot.gripper.get_positions())
            time.sleep(tick)
        for name in (self._enabled_joints or self._arm_names()):
            robot._motor_map[name].disable()

    # ---------------- introspection for cli/tests ----------------

    @property
    def fault(self):
        return self._fault

    @property
    def lock_status(self):
        return self._lock_status

    @property
    def integral(self):
        return self._integral

    @property
    def last_valid_q(self):
        return None if self._last_valid_q is None else self._last_valid_q.copy()

    @property
    def q_target(self):
        return None if self._q_target is None else self._q_target.copy()
