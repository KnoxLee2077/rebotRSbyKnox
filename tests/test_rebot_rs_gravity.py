"""Offline tests for rebot_rs.SafeGravityCompensation + RouteController.

Fake motors, REAL Pinocchio model (ReBot_Arm_RS.urdf via the upstream
hardware yaml) — the gravity torques under test are the actual numbers
the controller would compute on the arm, not a mock of itself. No CAN,
no motorbridge, no motion.
"""

from __future__ import annotations

import math
import sys
import time
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'reference' / 'reBotArm_control_py'))

import rebot_rs  # noqa: E402  (bridges reference/ onto sys.path)
from rebot_rs.gravity_comp import (HOLD_KP, SafeGravityCompensation)  # noqa: E402
from rebot_rs.route_latch import (RouteController, dedupe_poses,  # noqa: E402
                                  load_lift_path, rest_is_folded,
                                  travel_route)
from rebot_rs.safety import (BASE_LIMIT_RAD, smooth,  # noqa: E402
                             valid_pose)
from reBotArm_control_py.dynamics import compute_generalized_gravity  # noqa: E402
from reBotArm_control_py.kinematics import pad_q_for_model  # noqa: E402

JOINTS = ('joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6')
REST = [0., 0.01, 0.02, 0., 0., 0.]            # folded, pitch joints ~0
RAISED = [0., 0.6, 0.8, -0.86, 0., 0.]          # off-fold, gravity loaded


# --------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------

class FakeState:
    def __init__(self, pos):
        self.pos = pos
        self.vel = 0.
        self.torque_f = 0.
        self.t_mos = 40.
        self.status_code = 0
        self.mode = 3


class FakeSnap:
    def __init__(self, seq, pos, age=0.01):
        self.state = FakeState(pos)
        self.feedback_sequence = seq
        self.feedback_age_s = age


class FakeMotor:
    """One motorbridge-shaped motor. `pose` is what 0x7019 + snapshots
    report; `events` records every call for order assertions."""

    def __init__(self, name, pos=0.):
        self.name = name
        self.pose = pos
        self.seq = 0
        self.age = 0.01
        self.fault = 0
        self.events = []
        self.frames = []

    def get_state_snapshot(self):
        if self.pose is None:
            return None
        self.seq += 1
        s = FakeSnap(self.seq, self.pose, self.age)
        s.state.status_code = self.fault
        return s

    def robstride_get_param_f32(self, reg, *a, **k):
        assert reg == 0x7019
        return self.pose

    def send_mit(self, pos, vel, kp, kd, tau):
        self.frames.append((pos, vel, kp, kd, tau))

    def enable(self):
        self.events.append('enable')

    def disable(self):
        self.events.append('disable')

    def mode_mit(self):
        self.events.append('mode_mit')


class FakeArmGroup:
    def __init__(self, motors):
        self._motors = motors
        self.joint_names = [m.name for m in motors]
        self.num_joints = len(motors)
        self.calls = []          # ('mode_mit',) / ('send_mit', pos,kp,kd,tau)

    def mode_mit(self, kp=None, kd=None):
        self.calls.append(('mode_mit',))

    def send_mit(self, pos, vel=None, kp=None, kd=None, tau=None):
        self.calls.append(('send_mit', np.asarray(pos, dtype=float),
                           None if kp is None else np.asarray(kp, dtype=float),
                           None if kd is None else np.asarray(kd, dtype=float),
                           None if tau is None else np.asarray(tau, dtype=float)))


class FakeRobot:
    """RebotArm-shaped container, no bus."""

    def __init__(self, q0):
        self.motors = [FakeMotor(n, q) for n, q in zip(JOINTS, q0)]
        self._motor_map = {m.name: m for m in self.motors}
        self.arm = FakeArmGroup(self.motors)
        self.has_gripper = False
        self.rate = 500
        self.connected = False
        self.loop_cb = None

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def start_control_loop(self, cb, rate=None):
        self.loop_cb = cb

    def stop_control_loop(self):
        self.loop_cb = None


def make_comp(mode='lock', q0=None, **kw):
    q0 = REST if q0 is None else q0
    robot = FakeRobot(q0)
    kw.setdefault('rest_pose', REST)
    return robot, SafeGravityCompensation(robot, mode=mode, **kw)


def past_transition(comp, t0=0.):
    """Pretend the 0.5 s smoothstep finished — dt-independent test state."""
    comp._transition_started_at = t0


def tick(comp, robot, q, now, dt=0.002):
    """Drive one honest tick: all snapshots report q, run _loop_cb."""
    for m in robot.motors:
        m.pose = q[list(robot.arm.joint_names).index(m.name)]
    comp._loop_cb(robot, dt)
    return robot.arm.calls[-1]


# --------------------------------------------------------------------------
# 1. model feedforward
# --------------------------------------------------------------------------

class TestModelFeedforward(unittest.TestCase):
    def test_tau_matches_model_and_direction(self):
        robot, comp = make_comp()
        comp._ensure_runtime(6)
        for q in (np.zeros(6), np.array(RAISED)):
            tau = comp._gravity_comp_torque(q)
            self.assertTrue(np.all(np.isfinite(tau)))
            q_model = pad_q_for_model(comp._gc_model,
                                      q * comp._joint_direction, 6)
            expected = compute_generalized_gravity(
                comp._gc_model, q_model, comp._gc_data)[:6]
            expected = expected * comp._joint_direction * comp._tau_scale
            np.testing.assert_allclose(tau, expected, atol=1e-9)
        # raised pose must actually carry a nonzero gravity load on the
        # pitch joints — otherwise the fixture is meaningless
        self.assertGreater(np.max(np.abs(comp._gravity_comp_torque(
            np.array(RAISED))[1:3])), 0.1)

    def test_joint1_gravity_torque_is_zero_at_any_angle(self):
        robot, comp = make_comp()
        comp._ensure_runtime(6)
        for a1 in (-1.0, 0.0, 0.7, 2.2):
            q = np.array([a1, 0.6, 0.8, -0.86, 0., 0.])
            self.assertAlmostEqual(comp._gravity_comp_torque(q)[0], 0.0,
                                   places=9)


# --------------------------------------------------------------------------
# 2. zero-power-cut start + smoothstep transition
# --------------------------------------------------------------------------

class TestStartGuardrail(unittest.TestCase):
    def test_start_never_disables_and_first_frame_is_zero_gain(self):
        robot, comp = make_comp(q0=RAISED)
        comp.start()
        order = [c[0] for c in robot.arm.calls]
        # mode_mit precedes the first MIT frame; first frame is zero gain
        # at the measured pose
        self.assertEqual(order[0], 'mode_mit')
        kind, pos, kp, kd, tau = robot.arm.calls[1]
        np.testing.assert_allclose(pos, np.array(RAISED), atol=1e-9)
        np.testing.assert_allclose(kp, np.zeros(6))
        np.testing.assert_allclose(kd, np.zeros(6))
        np.testing.assert_allclose(tau, np.zeros(6))
        for m in robot.motors:
            self.assertNotIn('disable', m.events)
            self.assertIn('enable', m.events)
        self.assertIsNotNone(comp._transition_started_at)
        self.assertTrue(comp._running)

    def test_transition_gains_blend_smoothly_no_step(self):
        robot, comp = make_comp(q0=RAISED)
        comp._ensure_runtime(6)
        comp._transition_q_hold = np.array(RAISED)
        t0 = 1000.
        comp._transition_started_at = t0
        prev_kp = None
        q = np.array(RAISED)
        for i in range(12):                      # 0 -> 0.55 s in 50 ms steps
            cmd = comp._compliant_command(q, t0 + i * 0.05, 0.002)
            blend = comp._transition_blend(i * 0.05)
            if prev_kp is not None:
                # kp moves hold -> compliant monotonically, bounded step
                self.assertTrue(np.all(cmd.kp <= prev_kp + 1e-9))
                self.assertLess(np.max(np.abs(cmd.kp - prev_kp)), 60.)
            prev_kp = cmd.kp
        np.testing.assert_allclose(prev_kp, comp._compliant_kp, atol=1e-6)


# --------------------------------------------------------------------------
# 3. FOLLOW / float drag
# --------------------------------------------------------------------------

class TestFollowDrag(unittest.TestCase):
    def _settled(self, mode='lock'):
        robot, comp = make_comp(mode=mode, q0=REST)
        comp._ensure_runtime(6)
        comp._transition_started_at = -10.    # blend long past 1
        return robot, comp

    def test_float_mode_target_tracks_position(self):
        robot, comp = self._settled('float')
        q = np.array(REST)
        for k in range(30):
            q = q + np.array([0., 0.004, 0.002, 0., 0., 0.])
            cmd = comp._compliant_command(q, k * 0.05, 0.05)
        self.assertEqual(cmd.state, 'FOLLOW')
        np.testing.assert_allclose(cmd.pos, q, atol=1e-12)
        np.testing.assert_allclose(comp._integral, np.zeros(6))

    def test_lock_mode_releases_to_follow_when_moving(self):
        robot, comp = self._settled('lock')
        q = np.array(REST)
        cmd = None
        for k in range(60):                    # sustained push, ~0.2 rad/s on j3
            q = q + np.array([0., 0., 0.004, 0., 0., 0.])
            cmd = comp._compliant_command(q, k * 0.02, 0.02)
        self.assertEqual(cmd.state, 'FOLLOW')
        np.testing.assert_allclose(cmd.pos, q, atol=1e-12)
        np.testing.assert_allclose(comp._integral, np.zeros(6))


# --------------------------------------------------------------------------
# 4. LOCKED anti-droop integral
# --------------------------------------------------------------------------

class TestLockedIntegral(unittest.TestCase):
    def test_quiet_arm_locks_and_integral_stays_bounded(self):
        robot, comp = make_comp(mode='lock', q0=REST)
        comp._ensure_runtime(6)
        comp._transition_started_at = -10.
        # lock at REST first (quiet), THEN a constant bias appears — the
        # wrist-camera droop scenario the integral exists for
        q = np.array(REST)
        statuses = []
        for k in range(120):                   # 0.6 s quiet -> LOCKED
            cmd = comp._compliant_command(q, k * 0.005, 0.005)
            statuses.append(cmd.state)
        self.assertEqual(statuses[-1], 'LOCKED')
        # slow droop away from the lock point — fast enough to matter,
        # slow enough to stay under the FOLLOW release threshold (the
        # wrist-camera sag the integral exists to cancel)
        drift = np.array([0., 0.01, -0.008, 0., 0., 0.])
        for k in range(120, 320):              # drift in over 1 s
            q_slow = q + drift * min(1., (k - 120) / 150.)
            cmd = comp._compliant_command(q_slow, k * 0.005, 0.005)
        self.assertEqual(cmd.state, 'LOCKED')
        # bounded integral compensating the bias
        self.assertTrue(np.all(np.abs(comp._integral) <= 0.3 + 1e-9))
        self.assertTrue(np.any(np.abs(comp._integral) > 1e-4))

    def test_locked_target_does_not_drift_with_bias(self):
        robot, comp = make_comp(mode='lock', q0=REST)
        comp._ensure_runtime(6)
        comp._transition_started_at = -10.
        q_bias = np.array(REST) + np.array([0., 0.005, 0., 0., 0., 0.])
        targets = []
        for k in range(200):
            cmd = comp._compliant_command(q_bias, k * 0.005, 0.005)
            targets.append(cmd.pos.copy())
        # after lock, the target never moves even though q stays biased
        np.testing.assert_allclose(targets[-1], targets[-2], atol=1e-12)


# --------------------------------------------------------------------------
# 5. FAULT_LATCH — never commands 0.0
# --------------------------------------------------------------------------

class TestFaultLatch(unittest.TestCase):
    def _primed(self):
        """One good tick first so _last_valid_q exists mid-air."""
        robot, comp = make_comp(mode='lock', q0=RAISED)
        comp._ensure_runtime(6)
        comp._transition_started_at = -10.
        tick(comp, robot, np.array(RAISED), time.perf_counter())
        self.assertIsNotNone(comp.last_valid_q)
        return robot, comp

    def _arm_frames(self, robot):
        return [c for c in robot.arm.calls if c[0] == 'send_mit']

    def test_missing_snapshot_latches_at_last_valid(self):
        robot, comp = self._primed()
        for m in robot.motors:
            m.pose = None                    # feedback stream dies
        comp._loop_cb(robot, 0.002)
        kind, pos, kp, kd, tau = self._arm_frames(robot)[-1]
        np.testing.assert_allclose(pos, np.array(RAISED), atol=1e-9)
        np.testing.assert_allclose(kp, comp._hold_kp)
        self.assertIsNotNone(comp.fault)

    def test_position_jump_latches(self):
        robot, comp = self._primed()
        bad = np.array(RAISED); bad[2] += math.radians(30)   # >10 deg/tick
        tick(comp, robot, bad, time.perf_counter())
        kind, pos, kp, kd, tau = self._arm_frames(robot)[-1]
        np.testing.assert_allclose(pos, np.array(RAISED), atol=1e-9)
        self.assertIn('跳变', comp.fault)

    def test_fault_code_latches(self):
        robot, comp = self._primed()
        robot.motors[3].fault = 0x10
        tick(comp, robot, np.array(RAISED), time.perf_counter())
        self.assertIsNotNone(comp.fault)
        kind, pos, kp, kd, tau = self._arm_frames(robot)[-1]
        np.testing.assert_allclose(pos, np.array(RAISED), atol=1e-9)

    def test_frozen_sequence_latches(self):
        robot, comp = self._primed()
        # replay identical snapshots: seq stops advancing, age stays fresh
        snaps = [m.get_state_snapshot() for m in robot.motors]
        comp._snapshot_fns = [lambda s=s: s for s in snaps]
        for k in range(60):                  # >0.1 s of frozen seq
            comp._loop_cb(robot, 0.002)
            time.sleep(0.002)
        self.assertIn('冻结', comp.fault or '')

    def test_no_zero_pose_is_ever_commanded(self):
        robot, comp = self._primed()
        for m in robot.motors:
            m.pose = None
        comp._loop_cb(robot, 0.002)
        comp._loop_cb(robot, 0.002)
        for kind, pos, *_ in self._arm_frames(robot):
            np.testing.assert_array_less(np.zeros(6) - 1e-6, np.abs(pos) + 1e-3)


# --------------------------------------------------------------------------
# 6. safe exit — guardrail D
# --------------------------------------------------------------------------

class TestSafeExit(unittest.TestCase):
    def test_midair_exit_holds_and_never_disables(self):
        robot, comp = make_comp(q0=RAISED)
        comp._ensure_runtime(6)
        comp._last_valid_q = np.array(RAISED)
        comp._running = True
        state = comp.safe_exit(release_supported=False, auto_home=False)
        self.assertEqual(state, 'held')
        for m in robot.motors:
            self.assertNotIn('disable', m.events)
        # still sending stiff hold at the last valid pose
        kind, pos, kp, kd, tau = robot.arm.calls[-1]
        np.testing.assert_allclose(pos, np.array(RAISED), atol=1e-9)
        np.testing.assert_allclose(kp, comp._hold_kp)

    def test_folded_rest_exit_fades_then_disables(self):
        robot, comp = make_comp(q0=REST)
        comp._ensure_runtime(6)
        comp._last_valid_q = np.array(REST)
        comp._running = True
        state = comp.safe_exit(release_supported=False, fade_s=0.05)
        self.assertEqual(state, 'disabled')
        for m in robot.motors:
            self.assertIn('disable', m.events)
        # the frame right before disable carried ~zero stiffness
        mit = [c for c in robot.arm.calls if c[0] == 'send_mit']
        self.assertLess(float(np.max(mit[-1][2])), 1e-6)


# --------------------------------------------------------------------------
# 7. partial-joint enable
# --------------------------------------------------------------------------

class TestPartialJoints(unittest.TestCase):
    def test_only_listed_joints_enable(self):
        robot, comp = make_comp(q0=REST, enabled_joints=['joint4'])
        comp.start()
        for m in robot.motors:
            if m.name == 'joint4':
                self.assertIn('enable', m.events)
            else:
                self.assertNotIn('enable', m.events)


# --------------------------------------------------------------------------
# RouteController (no hand-push)
# --------------------------------------------------------------------------

class TestRouteLatch(unittest.TestCase):
    ROUTE = [[0., 0., 0., 0., 0., 0.],
             [0., 0.2, 0.3, 0., 0., 0.],
             [0., 0.6, 0.8, -0.86, 0., 0.]]

    def _walk(self, rc, follow=True, ticks=2000):
        """Feed cmd.target back as measured pose -> a healthy arm."""
        pos, phases = list(rc.route[0]), []
        t = 0.
        for _ in range(ticks):
            t += 0.02
            cmd = rc.step(t, pos)
            phases.append(cmd.phase)
            if follow:
                pos = list(cmd.target)
            if cmd.phase in ('hold', 'paused'):
                break
        return phases, pos

    def test_ramp_travel_settle_hold(self):
        rc = RouteController(self.ROUTE, math.radians(3), BASE_LIMIT_RAD, 0.)
        phases, pos = self._walk(rc)
        self.assertEqual(phases[0], 'ramp')
        self.assertIn('travel', phases)
        self.assertIn('settle', phases)
        self.assertEqual(phases[-1], 'hold')
        np.testing.assert_allclose(pos, self.ROUTE[-1], atol=1e-9)

    def test_fault_latches_paused_at_measured_pose(self):
        """A fault must freeze at the MEASURED pose — never drag the arm
        back toward a stale commanded target."""
        rc = RouteController(self.ROUTE, math.radians(3), BASE_LIMIT_RAD, 0.)
        drifted = [0., 0.15, 0.25, 0., 0., 0.]
        cmd = rc.step(3.0, drifted, fault='反馈超时')
        self.assertEqual(cmd.phase, 'paused')
        self.assertIn('反馈超时', cmd.reason)
        np.testing.assert_allclose(cmd.target, drifted, atol=1e-9)
        # stays latched; scale relocks toward 1
        cmd2 = rc.step(3.5, drifted)
        self.assertEqual(cmd2.phase, 'paused')
        self.assertGreaterEqual(cmd2.scale, cmd.scale - 1e-9)

    def test_stop_and_bad_camera_latch(self):
        rc = RouteController(self.ROUTE, math.radians(3), BASE_LIMIT_RAD, 0.)
        cmd = rc.step(0.5, list(self.ROUTE[0]), stop=True)
        self.assertEqual(cmd.phase, 'paused')
        self.assertIn('操作者停止', cmd.reason)

    def test_invalid_feedback_latches(self):
        rc = RouteController(self.ROUTE, math.radians(3), BASE_LIMIT_RAD, 0.)
        cmd = rc.step(0.5, [float('nan')] * 6)
        self.assertEqual(cmd.phase, 'paused')
        self.assertIn('无效', cmd.reason)

    def test_lift_path_validation(self):
        p = ROOT / 'config' / 'rs_lift_path.json'
        rest, points = load_lift_path(p)
        self.assertTrue(rest_is_folded(rest))
        self.assertTrue(valid_pose(points[-1]))
        self.assertEqual(points, dedupe_poses(points))

    def test_travel_route_wrist_tuck(self):
        legs = travel_route([0., 0.6, 0.8, -0.86, 0.5, 0.3],
                            [0., 0.2, 0.4, 0., 0., 0.])
        # wrist tucks to neutral BEFORE the body moves; body arrives on
        # the tucked middle leg, then the wrist extends to goal
        np.testing.assert_allclose(legs[1][3:], [0., 0., 0.], atol=1e-9)
        np.testing.assert_allclose(legs[2][:3], [0., 0.2, 0.4], atol=1e-9)
        np.testing.assert_allclose(legs[2][3:], [0., 0., 0.], atol=1e-9)
        np.testing.assert_allclose(legs[-1], [0., 0.2, 0.4, 0., 0., 0.],
                                   atol=1e-9)


if __name__ == '__main__':
    unittest.main()
