"""Gripper command tests — official state machine semantics.

The driver keeps the official open/close state machine; retained safety
additions are angle_open = the MEASURED jaw travel so commands stay
inside the physical end-stop, the 20261110 frame safety (_grip_locked /
_grip_offset wrap fix, exercised via _send_gripper_mit here), and the
position-target slew limit (_grip_rate rad/s). These tests cover:
POSITION ramps the command toward the clipped target, the MIT egress
clips pos to [_open_lo, _open_hi], and the CLOSING state transitions
hold/empty as specified.
"""

import contextlib
import io
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference" / "reBot-DevArm-Grasp"))

from drivers.robot.grasp_driver import (  # noqa: E402
    DEFAULT_GRIPPER_KD_CLOSE,
    GraspDriver,
    _parse_gripper_kd_close,
)
from utils.gripper_contact import GripperContactEstimator  # noqa: E402


def _driver():
    """Bare driver carrying only the fields gripper_tick touches."""
    d = GraspDriver.__new__(GraspDriver)
    d._state_lock = threading.Lock()
    d._state = d._STATE_POSITION
    d._target_pos = 0.0
    d._start_pos = 0.0
    d._contact_pos = 0.0
    d._position_reached = False
    d._grasp_result = None
    d._open_lo = 0.0
    d._open_hi = 2.21        # 0.98 * 2.255 measured
    d._kp_move = 5.0
    d._kd_move = 1.0
    d._arrive_tol = 0.12
    d._kd_close = 0.5
    d._close_torque = -1.5
    d._hold_torque = -0.3
    d._startup_dist = 0.3
    d._stall_vel = 0.05
    d._hard_stop_angle = 0.05
    d._open_sign = 1.0
    d._close_sign = -1.0
    d._last_gripper_state = None
    d._grip_cmd_pos = None
    d._grip_rate = 3.0
    d._grip_locked = None
    d._grip_offset = 0.0
    # contact detection defaults: mode off => byte-identical old behaviour
    d._contact_mode = "off"
    d._contact_est = None
    d._gripper_state_fresh = True      # the fake read always counts as fresh
    d.sent = []
    d._send_gripper_mit = lambda pos, vel=0.0, kp=0.0, kd=0.0, tau=0.0: d.sent.append(
        (pos, vel, kp, kd, tau))
    d._meas = [0.0, 0.0, 0.0]          # pos, vel, torq
    d._read_gripper_state_cached = lambda: (d._meas[0], d._meas[1], d._meas[2])
    return d


def _closing_driver(contact_mode="off", **est_kw):
    """Bare driver in CLOSING at _start_pos=2.0 with a real estimator."""
    d = _driver()
    d._contact_mode = contact_mode
    d._state = d._STATE_CLOSING
    d._start_pos = 2.0
    d._contact_est = GripperContactEstimator(close_torque=1.5, **est_kw)
    d._contact_est.reset(2.0, d._open_sign, d._hard_stop_angle)
    return d


def _close_feed(d, stop_pos=0.8, t_stop=1.2, dur=2.6, speed=1.0, noise=0.002,
                stale_after=None, seed=1):
    """Drive gripper_tick over a close-then-stop trace. Returns stop tick idx."""
    rng = np.random.default_rng(seed)
    stop_tick = int(t_stop / 0.002)
    for i in range(int(dur / 0.002)):
        t = i * 0.002
        d._meas[0] = stop_pos if t >= t_stop else max(stop_pos, 2.0 - speed * t)
        d._meas[0] += float(rng.normal(0.0, noise))
        d._meas[1] = 0.0 if t >= t_stop else -speed
        if stale_after is not None and t >= stale_after:
            d._gripper_state_fresh = False
        d.gripper_tick(0.002)
        if d._state == d._STATE_HOLDING:
            return i
    return None


class _MonMotor:
    def __init__(self, pos):
        self.st = SimpleNamespace(pos=pos, vel=0.0, torq=0.0)

    def get_state(self):
        return self.st


class _MonGroup:
    """Arm-group stub exposing the cached-snapshot interface (_mm/_jcfgs/
    _poll_feedback) plus instrumented request paths."""

    def __init__(self, qs):
        self._jcfgs = [SimpleNamespace(name=f"j{i + 1}") for i in range(len(qs))]
        self._mm = {jc.name: _MonMotor(q) for jc, q in zip(self._jcfgs, qs)}
        self.num_joints = len(qs)
        self.calls = {"get_positions": 0, "request_feedback": 0, "poll": 0}

    def _poll_feedback(self):
        self.calls["poll"] += 1

    def _request_feedback(self):
        self.calls["request_feedback"] += 1

    def get_positions(self, request_feedback=True):
        self.calls["get_positions"] += 1
        return np.array([m.st.pos for m in self._mm.values()])


def _monitor_driver(qs, n=6):
    """Bare driver carrying only the fields _monitor_tick touches."""
    d = GraspDriver.__new__(GraspDriver)
    d._n = n
    d._estop = SimpleNamespace(
        latched=False, triggered=[],
        trigger=lambda msg, _d=None: d._estop.triggered.append(msg))
    d._mon_cfg = {"enabled": True, "track_err_deg": 12.0, "track_hold_s": 0.25,
                  "limit_overshoot_deg": 4.0, "active_tail_s": 0.6}
    d._stream = SimpleNamespace(active=True, gen=1)
    d._arm_group = _MonGroup(qs)
    d._controller = SimpleNamespace(_q_target=np.zeros(n))
    d._mon_lo = np.full(n, -3.0)
    d._mon_hi = np.full(n, 3.0)
    d._mon_bad_since = None
    d._mon_active_until = 0.0
    d._mon_fired = False
    d._mon_gen = -1
    d._mon_done_gen = None
    d._mon_viol0 = np.zeros(n)
    d.monitor_log = []
    return d


class TestMonitorTick(unittest.TestCase):
    """_monitor_tick must read the cached _mm snapshot — the 500 Hz loop
    already pumped feedback this cycle. Re-requesting it doubles motion-
    time CAN load; the upstream fallback would fabricate 0.0 or block on
    an SDO read, and a fake 0.0 looks like a run-away joint (AGENTS §4)."""

    def test_cached_snapshot_no_can_requests(self):
        d = _monitor_driver(np.zeros(6))
        d._monitor_tick(time.perf_counter())
        self.assertEqual(d._arm_group.calls["get_positions"], 0)
        self.assertEqual(d._arm_group.calls["request_feedback"], 0)
        self.assertEqual(d._arm_group.calls["poll"], 1)

    def test_snapshot_values_drive_trip(self):
        """Trip logic still works on cached values: a joint driven further
        out than the motion-start pose fires exactly one auto e-stop."""
        d = _monitor_driver(np.zeros(6))
        now = time.perf_counter()
        d._monitor_tick(now)                       # gen-1 arm: viol0 = 0
        d._arm_group._mm["j2"].st.pos = -3.5       # 0.5 rad past lo=-3.0
        d._monitor_tick(now + 0.002)
        self.assertEqual(len(d.monitor_log), 1)
        self.assertIn("J2", d.monitor_log[0][1])
        for _ in range(20):                        # estop thread is async
            if d._estop.triggered:
                break
            time.sleep(0.01)
        self.assertEqual(len(d._estop.triggered), 1)
        self.assertEqual(d._arm_group.calls["get_positions"], 0)
        self.assertEqual(d._arm_group.calls["request_feedback"], 0)

    def test_missing_state_never_synthesizes_zero(self):
        """st=None skips the tick entirely — never a 0.0 run-away phantom."""
        d = _monitor_driver(np.zeros(6))
        d._arm_group._mm["j3"].st = None
        d._monitor_tick(time.perf_counter())
        self.assertEqual(d.monitor_log, [])
        self.assertEqual(d._estop.triggered, [])
        self.assertEqual(d._arm_group.calls["get_positions"], 0)

    def test_minimal_stub_falls_back_to_get_positions(self):
        """Pure unit-test stubs without _mm/_jcfgs keep the old path."""
        d = _monitor_driver(np.zeros(6))
        calls = []
        grp = SimpleNamespace(num_joints=6)
        grp.get_positions = lambda request_feedback=True: (
            calls.append(1), np.zeros(6))[1]
        d._arm_group = grp
        d._monitor_tick(time.perf_counter())
        self.assertEqual(calls, [1])
        self.assertEqual(d.monitor_log, [])


class TestGripperSafety(unittest.TestCase):
    def test_position_command_slews_to_target(self):
        """POSITION ramps at _grip_rate, then sits on the clipped target."""
        d = _driver()
        d._set_position_target(2.0)
        d.gripper_tick(0.002)
        self.assertLess(d.sent[-1][0], 2.0)   # slew: first step is small
        for _ in range(2000):
            d.gripper_tick(0.002)
            if d.sent[-1][0] == 2.0:
                break
        self.assertAlmostEqual(d.sent[-1][0], 2.0)

    def test_egress_clip(self):
        """The real _send_gripper_mit clips pos to [_open_lo, _open_hi]."""
        d = _driver()
        del d._send_gripper_mit  # restore the real method
        d._tau_max = 1.5
        wire = []
        d._gripper_group = SimpleNamespace(
            send_mit=lambda pos, vel, kp, kd, tau: wire.append(float(pos[0])))
        d._send_gripper_mit(9.9)
        d._send_gripper_mit(-9.9)
        self.assertEqual(wire[0], 2.21)
        self.assertEqual(wire[1], 0.0)

    def test_close_contact_enters_holding(self):
        """CLOSING: moved + stall vel -> HOLDING at contact pos."""
        d = _driver()
        d._meas[0] = 2.0
        d._state = d._STATE_CLOSING
        d._start_pos = 2.0
        d._meas[0] = 1.0   # moved 1.0 rad
        d._meas[1] = 0.01  # stalled
        d.gripper_tick(0.002)
        self.assertEqual(d._state, d._STATE_HOLDING)
        self.assertTrue(d._grasp_result)
        self.assertEqual(d._target_pos, 1.0)

    def test_close_hard_stop_is_empty(self):
        """CLOSING: moved + pos below closed stop -> POSITION + empty."""
        d = _driver()
        d._state = d._STATE_CLOSING
        d._start_pos = 2.0
        d._meas[0] = 0.01  # below hard_stop 0.05
        d._meas[1] = 0.01
        d.gripper_tick(0.002)
        self.assertEqual(d._state, d._STATE_POSITION)
        self.assertFalse(d._grasp_result)
        self.assertEqual(d._target_pos, 0.0)

    # -- contact.mode coverage (utils/gripper_contact.py) -----------------

    def test_contact_on_enters_holding(self):
        """mode=on: fresh-sample baseline drop -> HOLDING at the stop pos."""
        d = _closing_driver("on")
        hit = _close_feed(d)
        self.assertIsNotNone(hit, "estimator never fired")
        self.assertEqual(d._state, d._STATE_HOLDING)
        self.assertTrue(d._grasp_result)
        self.assertAlmostEqual(d._target_pos, 0.8, delta=0.02)
        self.assertLess(hit * 0.002 - 1.2, 0.30, "fire latency beyond bound")

    def test_contact_on_hard_stop_priority(self):
        """mode=on: hard-stop branch keeps FIRST priority (est not consulted)."""
        d = _closing_driver("on")
        d._meas[0] = 0.01   # below hard stop, already moved
        d._meas[1] = 0.0
        d.gripper_tick(0.002)
        self.assertEqual(d._state, d._STATE_POSITION)
        self.assertFalse(d._grasp_result)
        self.assertEqual(d._target_pos, 0.0)

    def test_contact_frozen_feedback_no_hold(self):
        """mode=on with stale feedback: jaw 'moves' but samples aren't fresh
        -> stays CLOSING. Same feed under mode=off fires the phantom
        stall — the exact bug this change fixes."""
        d = _closing_driver("on")
        d._gripper_state_fresh = False
        for i in range(500):
            d._meas[0] = 1.4 - 0.5 * i * 0.002   # jaw still travelling
            d._meas[1] = 0.0                      # vel lies: stalled
            d.gripper_tick(0.002)
        self.assertEqual(d._state, d._STATE_CLOSING,
                         "stale samples must never produce a contact")
        # contrast: the old rule fires on the same lie
        d2 = _driver()
        d2._state = d2._STATE_CLOSING
        d2._start_pos = 2.0
        d2._meas[0] = 1.4
        d2._meas[1] = 0.0
        d2.gripper_tick(0.002)
        self.assertEqual(d2._state, d2._STATE_HOLDING)

    def test_contact_shadow_old_rule_decides_and_prints(self):
        """mode=shadow: old rule governs state; divergence is logged."""
        d = _closing_driver("shadow")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            for i in range(400):
                d._meas[0] = 2.0 - i * 0.002     # jaw moving the whole time
                d._meas[1] = 0.0                # firmware vel lies: stall
                d.gripper_tick(0.002)
        # old rule fires once moved>=0.30 (i>=150) despite jaw moving —
        # shadow mode is supposed to preserve that behaviour.
        self.assertEqual(d._state, d._STATE_HOLDING)
        self.assertIn("contact shadow", buf.getvalue())

    def test_contact_estimator_exception_falls_back(self):
        """A crashing estimator is disabled and the old rule takes over —
        it can never raise into the control loop."""
        class _Boom:
            def update(self, *a, **k):
                raise RuntimeError("boom")

        d = _closing_driver("on")
        d._contact_est = _Boom()
        d._meas[0] = 1.0   # moved
        d._meas[1] = 0.0   # old-rule stall
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            d.gripper_tick(0.002)
        self.assertEqual(d._state, d._STATE_HOLDING)
        self.assertIsNone(d._contact_est)
        self.assertIn("disabled", buf.getvalue())

    def test_grasp_resets_estimator(self):
        """grasp() re-arms the estimator in the same critical section that
        sets _start_pos — per-close fresh state."""
        d = _closing_driver("on")
        calls = []
        orig_reset = d._contact_est.reset
        d._contact_est.reset = lambda *a, **k: (calls.append(a), orig_reset(*a, **k))
        d._ensure_running = lambda: None
        d._estop = None
        d._tau_max = 1.5
        d._wait_gripper_state = lambda timeout=1.0: (2.0, 0.0, 0.0)
        d._wait_until = lambda pred, timeout: True
        d.grasp(force=0.5)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], 2.0)

    def test_kd_close_parse_and_closing_emit(self):
        """Optional gripper.kd_close defaults to 0.5, validates [0.05, 5.0],
        and drives CLOSING MIT kd without relaxing tau_max."""
        import yaml

        self.assertEqual(_parse_gripper_kd_close(None), DEFAULT_GRIPPER_KD_CLOSE)
        self.assertAlmostEqual(_parse_gripper_kd_close(0.22), 0.22)
        for bad in (0.0, 0.04, 5.1, -0.2, "0.2", float("nan"), True):
            with self.assertRaises(ValueError, msg=f"kd_close={bad!r}"):
                _parse_gripper_kd_close(bad)

        d = _driver()
        d._kd_close = _parse_gripper_kd_close(0.22)
        d._state = d._STATE_CLOSING
        d._start_pos = 2.0
        d._meas[0] = 1.8
        d._meas[1] = -2.5
        d.gripper_tick(0.002)
        _pos, _vel, kp, kd, tau = d.sent[-1]
        self.assertEqual(kp, 0.0)
        self.assertAlmostEqual(kd, 0.22)
        self.assertLessEqual(abs(tau), 1.5)

        cfg_path = (
            Path(__file__).resolve().parent.parent
            / "reference" / "reBot-DevArm-Grasp" / "config" / "default.yaml"
        )
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        rs = cfg["robot"]["gripper"]["rs"]
        self.assertAlmostEqual(float(rs["kd_close"]), 0.22)
        self.assertAlmostEqual(float(rs["tau_max"]), 1.5)


if __name__ == "__main__":
    unittest.main()
