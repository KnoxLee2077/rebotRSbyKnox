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
    DEFAULT_GRIPPER_ARRIVE_TOL_RAD,
    DEFAULT_GRIPPER_KD_CLOSE,
    DEFAULT_GRIPPER_KD_MOVE,
    DEFAULT_GRIPPER_KP_MOVE,
    DEFAULT_GRIPPER_MAX_RATE_RAD_S,
    DEFAULT_GRIPPER_OPEN_VEL_FF,
    GraspDriver,
    _parse_gripper_bool,
    _parse_gripper_float,
    _parse_gripper_kd_close,
)
from utils.estop import EStopAbort  # noqa: E402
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


class TestGripperOpenSpeed(unittest.TestCase):
    """20261130-04 T1/T2/T5: real 4.90 rad full-open, faster ramp with
    optional velocity feed-forward, tighter arrive tolerance, the async
    wait_gripper_open gate, and the --hard-cap jog bound."""

    def _rs50_driver(self):
        """Bare driver mirroring the new rs block (angle_open 5.0 ->
        _open_hi = 0.98*5.0 = 4.90; rate 7.5; kp 8.0/kd 0.35; tol 0.05;
        vel-ff on; hold gains locked at the legacy 5.0/1.0)."""
        d = _driver()
        d._open_lo = 0.0
        d._open_hi = 0.98 * 5.0
        d._kp_move = 8.0
        d._kd_move = 0.35
        d._arrive_tol = 0.05
        d._grip_rate = 7.5
        d._open_vel_ff = True
        d._kp_hold = 5.0
        d._kd_hold = 1.0
        return d

    def test_parse_optional_motion_params(self):
        """All five new gripper.<arm> params: None -> legacy constants,
        legal values honored, bool/NaN/Inf/out-of-range refuse."""
        self.assertEqual(_parse_gripper_float(
            None, "max_rate_rad_s", DEFAULT_GRIPPER_MAX_RATE_RAD_S, 0.5, 12.0), 3.0)
        self.assertEqual(_parse_gripper_float(
            None, "kp_move", DEFAULT_GRIPPER_KP_MOVE, 1.0, 15.0), 5.0)
        self.assertEqual(_parse_gripper_float(
            None, "kd_move", DEFAULT_GRIPPER_KD_MOVE, 0.05, 5.0), 1.0)
        self.assertEqual(_parse_gripper_float(
            None, "arrive_tol_rad", DEFAULT_GRIPPER_ARRIVE_TOL_RAD, 0.01, 0.30), 0.12)
        self.assertIs(_parse_gripper_bool(
            None, "open_vel_ff", DEFAULT_GRIPPER_OPEN_VEL_FF), False)

        self.assertEqual(_parse_gripper_float(7.5, "max_rate_rad_s", 3.0, 0.5, 12.0), 7.5)
        self.assertIs(_parse_gripper_bool(True, "open_vel_ff", False), True)

        for bad in (True, "7.5", float("nan"), float("inf"), 0.49, 12.01):
            with self.assertRaises(ValueError, msg=f"max_rate_rad_s={bad!r}"):
                _parse_gripper_float(bad, "max_rate_rad_s", 3.0, 0.5, 12.0)
        for bad in (True, "8", float("nan"), 0.99, 15.01):
            with self.assertRaises(ValueError, msg=f"kp_move={bad!r}"):
                _parse_gripper_float(bad, "kp_move", 5.0, 1.0, 15.0)
        for bad in (True, "0.3", float("inf"), 0.049, 5.01):
            with self.assertRaises(ValueError, msg=f"kd_move={bad!r}"):
                _parse_gripper_float(bad, "kd_move", 1.0, 0.05, 5.0)
        for bad in (True, "0.05", float("nan"), 0.009, 0.31):
            with self.assertRaises(ValueError, msg=f"arrive_tol_rad={bad!r}"):
                _parse_gripper_float(bad, "arrive_tol_rad", 0.12, 0.01, 0.30)
        for bad in (0, 1, "true", 0.5, float("nan")):
            with self.assertRaises(ValueError, msg=f"open_vel_ff={bad!r}"):
                _parse_gripper_bool(bad, "open_vel_ff", False)

    def test_vel_ff_ramp_and_zero_overshoot_stop(self):
        """open_vel_ff=True: ramp ticks emit vel_cmd=+_grip_rate, the tick
        the command lands on tgt emits 0.0 (kd brake), dt=0 never divides."""
        d = self._rs50_driver()
        d._set_position_target(4.9)
        d.gripper_tick(0.002)
        _pos, vel, kp, kd, _tau = d.sent[-1]
        self.assertAlmostEqual(vel, 7.5)
        self.assertAlmostEqual(kp, 8.0)
        self.assertAlmostEqual(kd, 0.35)
        # drive measured pos = commanded pos: the ramp climbs to the top
        for _ in range(4000):
            d._meas[0] = d.sent[-1][0]
            d.gripper_tick(0.002)
            if d.sent[-1][0] == 4.9:
                break
        self.assertAlmostEqual(d.sent[-1][0], 4.9)
        self.assertAlmostEqual(d.sent[-1][1], 0.0)     # arrival tick brakes
        self.assertTrue(d._position_reached)
        # dt=0: command jumps to target, vel stays 0 (no div-by-zero)
        d2 = self._rs50_driver()
        d2._set_position_target(4.9)
        d2.gripper_tick(0.0)
        self.assertAlmostEqual(d2.sent[-1][0], 4.9)
        self.assertAlmostEqual(d2.sent[-1][1], 0.0)

    def test_vel_ff_off_stays_bit_identical(self):
        """A bare __new__ driver (no _open_vel_ff) emits vel_cmd=0.0 as before."""
        d = _driver()
        d._set_position_target(2.0)
        for _ in range(5):
            d.gripper_tick(0.002)
            self.assertAlmostEqual(d.sent[-1][1], 0.0)

    def test_holding_gains_isolated_from_move_gains(self):
        """_STATE_HOLDING keeps the legacy kp=5.0/kd=1.0 regardless of the
        tuned move gains — the clamped-hold feel is unchanged."""
        d = self._rs50_driver()
        d._state = d._STATE_HOLDING
        d._target_pos = 1.2
        d.gripper_tick(0.002)
        _pos, _vel, kp, kd, tau = d.sent[-1]
        self.assertAlmostEqual(kp, 5.0)
        self.assertAlmostEqual(kd, 1.0)
        self.assertAlmostEqual(tau, -0.3)

    def test_arrive_tol_checked_against_clipped_target(self):
        """tol 0.05 vs clipped tgt 4.90: pos 4.84 does NOT release,
        4.86 does — kills the 4.78 rad early-release of the old 0.12 tol."""
        d = self._rs50_driver()
        d._set_position_target(4.9)
        d._meas[0] = 4.84
        d.gripper_tick(0.002)
        self.assertFalse(d._position_reached)
        d._meas[0] = 4.86
        d.gripper_tick(0.002)
        self.assertTrue(d._position_reached)

    def test_repeat_same_target_keeps_reached(self):
        """A second open_gripper(wait=False) for the SAME arrived target
        must not blink _position_reached (no 2 ms stall window)."""
        d = self._rs50_driver()
        d._set_position_target(4.9)
        d._meas[0] = 4.90
        d.gripper_tick(0.002)
        self.assertTrue(d._position_reached)
        d._set_position_target(4.9)
        self.assertTrue(d._position_reached)
        d._set_position_target(4.0)     # a different target still resets
        self.assertFalse(d._position_reached)

    def test_wait_gripper_open_gate(self):
        """wait_gripper_open: arrived/non-position -> 0 ms True; in-flight
        waits until the tick marks arrival; latched e-stop -> EStopAbort."""
        d = self._rs50_driver()
        d._ensure_running = lambda: None
        d._estop = None
        d._position_reached = True
        t0 = time.monotonic()
        self.assertTrue(d.wait_gripper_open())
        self.assertLess(time.monotonic() - t0, 0.05)
        d._state = d._STATE_HOLDING
        self.assertTrue(d.wait_gripper_open())

        # in-flight POSITION target: a background tick loop finishes it
        d._state = d._STATE_POSITION
        d._position_reached = False
        stop = threading.Event()

        def _drive():
            while not stop.is_set():
                d.gripper_tick(0.002)
                d._meas[0] = d.sent[-1][0]
                time.sleep(0.001)

        th = threading.Thread(target=_drive, daemon=True)
        th.start()
        try:
            self.assertTrue(d.wait_gripper_open(timeout=2.0))
        finally:
            stop.set()
            th.join(timeout=1.0)

        d2 = self._rs50_driver()
        d2._ensure_running = lambda: None
        d2._estop = SimpleNamespace(latched=True)
        with self.assertRaises(EStopAbort):
            d2.wait_gripper_open()

    def test_rs_yaml_contract_20261130(self):
        """default.yaml robot.gripper.rs: real 4.90 rad full-open plus the
        five tuning fields — close torque/tau_max stay locked."""
        import yaml
        cfg_path = (
            Path(__file__).resolve().parent.parent
            / "reference" / "reBot-DevArm-Grasp" / "config" / "default.yaml"
        )
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        rs = cfg["robot"]["gripper"]["rs"]
        self.assertAlmostEqual(float(rs["angle_open"]), 5.408)
        self.assertAlmostEqual(0.98 * float(rs["angle_open"]), 5.30, places=3)
        self.assertAlmostEqual(float(rs["max_rate_rad_s"]), 7.5)
        self.assertAlmostEqual(float(rs["kp_move"]), 8.0)
        self.assertAlmostEqual(float(rs["kd_move"]), 0.35)
        self.assertAlmostEqual(float(rs["arrive_tol_rad"]), 0.05)
        self.assertIs(rs["open_vel_ff"], True)
        self.assertAlmostEqual(float(rs["kd_close"]), 0.22)
        self.assertAlmostEqual(float(rs["tau_max"]), 1.5)

    def test_measure_gripper_limit_parse_hard_cap(self):
        """--hard-cap accepts [4.8, 6.5]; everything else refuses BEFORE
        the arm is connected (pure-function test — no hardware)."""
        from scripts.calib.measure_gripper_limit import (
            DEFAULT_HARD_CAP_RAD,
            HARD_CAP_RAD,
            MAX_HARD_CAP_RAD,
            MIN_HARD_CAP_RAD,
            parse_hard_cap,
        )
        self.assertAlmostEqual(HARD_CAP_RAD, 4.8)          # legacy ref kept
        # review fix: the default refuse line stays at the legacy 4.8 —
        # probing past it needs an explicit --hard-cap (opt-in, not default)
        self.assertAlmostEqual(DEFAULT_HARD_CAP_RAD, 4.8)
        self.assertAlmostEqual(MIN_HARD_CAP_RAD, 4.8)
        self.assertAlmostEqual(MAX_HARD_CAP_RAD, 6.5)
        self.assertAlmostEqual(parse_hard_cap(4.8), 4.8)
        self.assertAlmostEqual(parse_hard_cap(6.5), 6.5)
        for bad in (4.79, 6.51, True, "5.2", float("nan"), float("inf"), None):
            with self.assertRaises(ValueError, msg=f"hard_cap={bad!r}"):
                parse_hard_cap(bad)


if __name__ == "__main__":
    unittest.main()
