"""Offline tests for the 2026-11-21 smooth-descend package:

  * ``j1_lead.j1_vel_rad_s`` 0.85 -> 0.65 (config value regression),
  * ``descend_min_duration_s`` floor under the speed-planned descend
    nominal (only ever extends),
  * ``descend_ease_out_alpha`` -> ``warp_ease_out`` front-loaded time-warp
    of the descend leg (pure re-timing: same spatial path, peak moved
    forward, gentle tail) with the joint-velocity budget shrunk by
    ``ease_out_peak_ratio`` so the WARPED peak still fits max_joint_vel,
    and one-shot arming through ``GraspDriver.arm_next_ease_out`` that can
    never leak into the retreat leg,
  * ``pregrasp_settle_s`` / ``descend_settle_s`` e-stop-aware dwell
    windows after the pregrasp / descend legs.

Every new parameter defaults off (None / 0.0) which preserves the legacy
behaviour byte-for-byte.

Run: python -m unittest tests/test_smooth_descend.py
"""

import inspect
import math
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(GRASP_ROOT.parent / "reBotArm_control_py"))

import utils.grasp_flow as gf  # noqa: E402
import utils.smooth_motion as sm  # noqa: E402
from utils.estop import EStopAbort  # noqa: E402
from utils.grasp_flow import (  # noqa: E402
    DESCEND_NOMINAL_S,
    _attempt_close,
    _execute_grasp,
    _retry_grasp,
    _wait_settle,
    descend_nominal_s,
    parse_descend_ease_out_alpha,
    parse_descend_min_duration_s,
    parse_settle_s,
)
from utils.smooth_motion import (  # noqa: E402
    DEFAULTS,
    EASE_OUT_MAX_ALPHA,
    SetpointStream,
    ease_out_peak_ratio,
    warp_ease_out,
)
from utils.transforms import pose6d_to_mat4  # noqa: E402
from drivers.robot.grasp_driver import GraspDriver  # noqa: E402
from reBotArm_control_py.kinematics import (  # noqa: E402
    compute_fk,
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
    pos_rot_to_se3,
)
from reBotArm_control_py.kinematics.inverse_kinematics import (  # noqa: E402
    IKParams as TrajIKParams,
    solve_ik,
)
from reBotArm_control_py.trajectory import (  # noqa: E402
    IKParams as ClikIKParams,
    TrajPlanParams,
    plan_cartesian_geodesic_trajectory,
    track_trajectory,
)

PRE6D = (0.25, -0.10, 0.10, 0.0, 0.7, -0.78)
GRASP6D = (0.25, -0.10, 0.055, 0.0, 0.7, -0.78)   # 45 mm descend, same rpy
DEFAULT_YAML = GRASP_ROOT / "config" / "default.yaml"


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

class _Ctrl:
    """No _model/_running -> the plan_safe_duration branch is skipped, the
    commanded duration IS the computed nominal. move_to_traj can be told to
    fail and can drive the attached driver's _smooth_send_loop so the
    one-shot ease-out arming is really consumed."""
    def __init__(self, move_ok: bool = True, drive_stream: bool = True):
        self.calls = []
        self.move_ok = move_ok
        self.drive_stream = drive_stream
        self._traj = [np.zeros(6), np.full(6, 0.01)]
        self._dt = 0.01
        self._moving = False
        self._stop_send = threading.Event()
        self._q_target = np.zeros(6)
        self._drv = None

    def move_to_traj(self, *pose, **kw):
        dur = float(kw.get("duration", 2.0))
        self.calls.append((pose, dur))
        if not self.move_ok:
            return False
        if self.drive_stream and self._drv is not None:
            self._drv._smooth_send_loop(dur)
        return True


class _DrvBare:
    """Driver without arm_next_ease_out -> the grasp flow must not crash."""
    def open_gripper(self):
        pass

    def grasp(self):
        return True

    def rest_gripper(self):
        pass


def _make_ease_out_drv(ctrl):
    """A real GraspDriver instance (ctor bypassed) wired to `ctrl`: real
    arm_next_ease_out / _smooth_send_loop / SetpointStream, FK on the real
    RS URDF. stream.load is spied so the FIRST loaded (warped) path is
    captured — a stop_send cut() reloads a constant profile afterwards."""
    drv = object.__new__(GraspDriver)
    drv._ease_out_lock = threading.Lock()
    drv._next_ease_out_alpha = 0.0
    drv._controller = ctrl
    drv._stream = SetpointStream(6)
    drv._smooth_cfg = dict(DEFAULTS)
    drv._smooth_stats = {}
    drv._trace = None
    drv._compute_fk = compute_fk
    drv._pad_q_for_model = pad_q_for_model
    drv._n = 6
    drv._model = getattr(ctrl, "_model", None) or load_robot_model()
    drv.open_gripper = lambda: None
    drv.grasp = lambda: True
    drv.rest_gripper = lambda: None
    drv.get_tcp_pose = lambda: pose6d_to_mat4(*PRE6D)
    captured = {}
    orig_load = drv._stream.load

    def spy_load(Q, dt, t0=None, V=None, rest_ends=True):
        if "Q" not in captured:
            captured["Q"] = np.asarray(Q, dtype=np.float64).copy()
            captured["dt"] = float(dt)
        return orig_load(Q, dt, t0, V, rest_ends)

    drv._stream.load = spy_load
    drv._captured_load = captured
    drv.armed_log = []
    orig_arm = drv.arm_next_ease_out

    def spy_arm(alpha=0.0):
        drv.armed_log.append(float(alpha))
        return orig_arm(alpha)

    drv.arm_next_ease_out = spy_arm
    ctrl._drv = drv
    return drv


class FakeController:
    """Offline RebotArmEndPose stand-in with the real RS URDF: real IK +
    CLIK planning inside move_to_traj (same chain as test_j1_lead), and it
    runs the attached driver's real _smooth_send_loop so the streamed,
    ease-out-warped path can be inspected. No threads / CAN."""
    def __init__(self, q6):
        self._model = load_robot_model()
        self._data = self._model.createData()
        self._end_frame_id = get_end_effector_frame_id(self._model)
        self._n = 6
        self._ik_solver_params = TrajIKParams(
            max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
        self._traj_params = TrajPlanParams(dt=0.01)
        self._clik_params = ClikIKParams(
            max_iter=200, tolerance=1e-4, damping=1e-6, step_size=0.8)
        self._running = True
        self._smooth_stream = None
        self._q_target = np.zeros(self._n)
        self._qd_target = np.zeros(self._n)
        self._q_full = np.zeros(self._model.nq)
        self.calls = []
        self._traj = []
        self._dt = 0.01
        self._moving = False
        self._stop_send = threading.Event()
        self._drv = None
        self.rebotarm = mock.Mock()
        nv = self._model.nv
        self.rebotarm.get_state.side_effect = lambda request_feedback=False: (
            self._q_full.copy(), np.zeros(nv), np.zeros(nv))
        self._set_joints(q6)

    def _set_joints(self, q6):
        q6 = np.asarray(q6, dtype=np.float64).reshape(-1)[: self._n]
        self._q_full[: self._n] = q6
        self._q_target[: self._n] = q6

    def move_to_traj(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
        self.calls.append(float(duration))
        q_start = pad_q_for_model(self._model, self._q_full, self._n)
        T_target = pos_rot_to_se3(
            np.array([x, y, z]), roll=roll, pitch=pitch, yaw=yaw)
        ik = solve_ik(self._model, self._data, self._end_frame_id, T_target,
                      q_start, self._ik_solver_params, controlled_joints=self._n)
        if not ik.success:
            return False
        q_end = pad_q_for_model(self._model, ik.q, self._n)
        T_start = compute_fk(self._model, q_start)[2]
        T_end = compute_fk(self._model, q_end)[2]
        cart = plan_cartesian_geodesic_trajectory(
            T_start, T_end, duration, self._traj_params)
        jt = track_trajectory(self._model, self._end_frame_id, cart.trajectory,
                              q_start, self._clik_params, null_gain=0.1)
        if not jt:
            return False
        self._traj = [pt.q[: self._n].copy() for pt in jt]
        if self._drv is not None:
            self._drv._smooth_send_loop(float(duration))
        end = self._traj[-1]
        self._q_full[: self._n] = end
        self._q_target[: self._n] = end
        return True


def _q_at_pre6d(pre6d=PRE6D):
    """IK solution for the pregrasp pose — the measured/seed state."""
    model = load_robot_model()
    data = model.createData()
    fid = get_end_effector_frame_id(model)
    r = solve_ik(model, data, fid,
                 pos_rot_to_se3(np.array(pre6d[:3], dtype=np.float64),
                                roll=pre6d[3], pitch=pre6d[4], yaw=pre6d[5]),
                 np.zeros(6),
                 TrajIKParams(max_iter=200, tolerance=1e-4, step_size=0.5,
                              damping=1e-6), controlled_joints=6)
    if not r.success:
        raise RuntimeError("IK has no solution for the test pregrasp pose")
    return np.asarray(r.q[:6], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. warp_ease_out math + geometry invariants
# ---------------------------------------------------------------------------

class WarpEaseOutTests(unittest.TestCase):
    def test_alpha_zero_is_bitwise_identical(self):
        rng = np.random.default_rng(7)
        Q = rng.normal(size=(50, 6))
        W = warp_ease_out(Q, 0.0)
        self.assertIsNot(W, Q)
        np.testing.assert_array_equal(W, Q)

    def test_short_path_returns_copy(self):
        Q = np.array([[0.0] * 6, [0.1] * 6])
        np.testing.assert_array_equal(warp_ease_out(Q, 1.2), Q)

    def test_illegal_alpha_raises(self):
        Q = np.zeros((10, 6))
        for bad in (True, np.bool_(False), float("nan"), float("inf"),
                    -0.1, EASE_OUT_MAX_ALPHA + 0.01, "1.2"):
            with self.assertRaises(ValueError, msg=f"alpha={bad!r}"):
                warp_ease_out(Q, bad)

    def test_ease_out_peak_ratio_values(self):
        self.assertEqual(ease_out_peak_ratio(0.0), 1.0)
        self.assertEqual(ease_out_peak_ratio(-1.0), 1.0)
        self.assertAlmostEqual(ease_out_peak_ratio(1.2), 1.1727, places=3)
        self.assertLess(ease_out_peak_ratio(0.5), ease_out_peak_ratio(1.2))
        self.assertLess(ease_out_peak_ratio(1.2), ease_out_peak_ratio(2.0))

    def test_profile_invariants_on_45mm_descend(self):
        # 45 mm in 1.20 s quintic min-jerk — the side-push descend profile.
        N = 121
        dt = 1.20 / (N - 1)
        u = np.linspace(0.0, 1.0, N)
        Q = (sm._mj(u) * 0.045)[:, None]          # metres, 1 "joint" = distance
        W = warp_ease_out(Q, 1.2)
        # endpoints exact, motion still rest->rest
        np.testing.assert_array_equal(W[0], Q[0])
        np.testing.assert_array_equal(W[-1], Q[-1])
        v = np.diff(W[:, 0]) / dt                # m/s
        self.assertLess(v[0], 0.001, "start must be at rest")
        self.assertLess(v[-1], 0.001, "end must be at rest")
        # strictly monotone — the time map can never run the path backwards
        self.assertGreaterEqual(np.min(np.diff(W[:, 0])), -1e-12)
        # velocity peak moved from s=22.5 mm forward into the open stroke
        pk = int(np.argmax(v))
        self.assertLess(float(W[pk, 0]), 0.015,
                        f"peak at s={W[pk, 0] * 1000:.1f} mm, want < 15 mm")
        # 5 mm from the target the approach is gentle: < 26 mm/s
        # (unwarped 1.20 s ~41 mm/s, 0.82 s ~61 mm/s)
        i40 = int(np.searchsorted(W[:, 0], 0.040))
        self.assertLess(float(v[i40]), 0.026,
                        f"v at s=40 mm is {v[i40] * 1000:.1f} mm/s")

    def test_fk_path_stays_on_the_straight_line(self):
        # A real CLIK straight-line descend on the RS URDF: warping only
        # re-times the path, so warped FK positions must stay within
        # 0.05 mm of the original Cartesian line.
        ctrl = FakeController(_q_at_pre6d())
        ok = ctrl.move_to_traj(*GRASP6D, duration=1.20)
        self.assertTrue(ok, "CLIK descend planning failed")
        Q = np.asarray(ctrl._traj, dtype=np.float64)
        self.assertGreater(len(Q), 3)

        def fk_pos(q6):
            return compute_fk(
                ctrl._model,
                pad_q_for_model(ctrl._model, np.asarray(q6), 6))[2][:3, 3]

        P = np.array([fk_pos(q) for q in Q])
        W = warp_ease_out(Q, 1.2)
        Pw = np.array([fk_pos(q) for q in W])
        p0, p1 = P[0], P[-1]
        dn = (p1 - p0) / np.linalg.norm(p1 - p0)
        dev = np.array([
            np.linalg.norm((p - p0) - float(np.dot(p - p0, dn)) * dn)
            for p in Pw])
        self.assertLess(float(dev.max()), 0.05e-3,
                        f"warped path deviates {dev.max() * 1e3:.3f} mm "
                        "from the original straight line")


# ---------------------------------------------------------------------------
# 2. closed-loop joint-velocity protection through _attempt_close
# ---------------------------------------------------------------------------

class VelocityCapClosedLoopTests(unittest.TestCase):
    def _run(self, alpha, mjv):
        ctrl = FakeController(_q_at_pre6d())
        ctrl._stop_send.set()          # fast-exit right after stream.load
        drv = _make_ease_out_drv(ctrl)
        with mock.patch.object(gf, "_wait_motion"):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.055, descend_min_duration_s=1.20,
                descend_ease_out_alpha=alpha, max_joint_vel=mjv)
        return res, ctrl, drv

    def test_warped_peak_stays_under_max_joint_vel(self):
        mjv = 0.30
        res_plain, ctrl_plain, drv_plain = self._run(0.0, mjv)
        res_warp, ctrl_warp, drv_warp = self._run(1.2, mjv)
        self.assertEqual(res_plain["status"], "holding")
        self.assertEqual(res_warp["status"], "holding")
        dur_plain = ctrl_plain.calls[0]
        dur_warp = ctrl_warp.calls[0]
        # the shrunk budget must really lengthen the planned leg by ~ratio
        self.assertGreater(dur_warp, dur_plain * 1.10,
                           f"{dur_warp:.3f} vs {dur_plain:.3f}")
        # and the WARPED stream still peaks strictly below max_joint_vel
        Q = drv_warp._captured_load["Q"]
        n = len(ctrl_warp._traj)
        dt = dur_warp / n
        peak = np.abs(np.diff(Q, axis=0) / dt).max(axis=0)
        for j, v in enumerate(peak):
            self.assertLessEqual(
                float(v), mjv + 1e-9,
                f"J{j + 1} warped peak {v:.3f} rad/s > {mjv}")
        self.assertEqual(drv_warp._next_ease_out_alpha, 0.0)
        self.assertEqual(drv_warp._smooth_stats.get("ease_out_alpha"), 1.2)


# ---------------------------------------------------------------------------
# 3. one-shot arming scope — never leaks into the retreat leg
# ---------------------------------------------------------------------------

class EaseOutScopeTests(unittest.TestCase):
    def test_success_consumes_armed_value(self):
        ctrl = _Ctrl()
        ctrl._stop_send.set()
        drv = _make_ease_out_drv(ctrl)
        with mock.patch.object(gf, "_wait_motion"):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.055, descend_ease_out_alpha=1.2)
        self.assertEqual(res["status"], "holding")
        self.assertEqual(drv.armed_log, [1.2])
        self.assertEqual(drv._next_ease_out_alpha, 0.0)
        self.assertEqual(drv._smooth_stats.get("ease_out_alpha"), 1.2)

    def test_move_to_traj_failure_clears_armed_value(self):
        ctrl = _Ctrl(move_ok=False)
        drv = _make_ease_out_drv(ctrl)
        with mock.patch.object(gf, "_wait_motion"):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.055, descend_ease_out_alpha=1.2)
        self.assertEqual(res["status"], "ik_failed")
        self.assertEqual(drv.armed_log, [1.2, 0.0],
                         "armed then retracted when the send thread never ran")
        self.assertEqual(drv._next_ease_out_alpha, 0.0)

    def test_alpha_zero_never_arms(self):
        ctrl = _Ctrl()
        drv = _make_ease_out_drv(ctrl)
        with mock.patch.object(gf, "_wait_motion"):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_ease_out_alpha=0.0)
        self.assertEqual(res["status"], "holding")
        self.assertEqual(drv.armed_log, [])

    def test_driver_without_arm_method_still_works(self):
        ctrl = _Ctrl()
        drv = _DrvBare()
        with mock.patch.object(gf, "_wait_motion"):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_ease_out_alpha=1.2)
        self.assertEqual(res["status"], "holding")

    def test_arm_next_ease_out_validation(self):
        ctrl = _Ctrl()
        drv = _make_ease_out_drv(ctrl)
        for bad in (True, float("nan"), float("inf"), -0.5,
                    EASE_OUT_MAX_ALPHA + 0.01, "1.0"):
            with self.assertRaises(ValueError, msg=f"alpha={bad!r}"):
                drv.arm_next_ease_out(bad)
        drv.arm_next_ease_out(1.2)
        self.assertEqual(drv._next_ease_out_alpha, 1.2)
        drv.arm_next_ease_out()        # default 0.0 = retract
        self.assertEqual(drv._next_ease_out_alpha, 0.0)


# ---------------------------------------------------------------------------
# 4. descend_min_duration_s family
# ---------------------------------------------------------------------------

class MinDurationTests(unittest.TestCase):
    def test_floor_raises_short_descend_only(self):
        self.assertAlmostEqual(
            descend_nominal_s(PRE6D, GRASP6D, 0.055, 1.20), 1.20)
        g80 = (0.25, -0.10, 0.02, 0.0, 0.7, -0.78)
        self.assertAlmostEqual(
            descend_nominal_s(PRE6D, g80, 0.055, 1.20),
            0.080 / 0.055, places=9)

    def test_none_keeps_legacy_values(self):
        self.assertAlmostEqual(
            descend_nominal_s(PRE6D, GRASP6D, 0.055), 0.045 / 0.055, places=9)
        self.assertAlmostEqual(
            descend_nominal_s(PRE6D, GRASP6D, 0.055, None),
            0.045 / 0.055, places=9)
        self.assertEqual(descend_nominal_s(PRE6D, GRASP6D), DESCEND_NOMINAL_S)
        self.assertEqual(descend_nominal_s(PRE6D, GRASP6D, None), 1.5)

    def test_floor_under_legacy_nominal(self):
        # floor below the legacy 1.5 s keeps it; above raises it.
        self.assertEqual(descend_nominal_s(PRE6D, GRASP6D, None, 1.2), 1.5)
        self.assertEqual(descend_nominal_s(PRE6D, GRASP6D, None, 2.0), 2.0)

    def test_parse(self):
        self.assertIsNone(parse_descend_min_duration_s({}))
        self.assertIsNone(parse_descend_min_duration_s(None))
        self.assertIsNone(
            parse_descend_min_duration_s({"descend_min_duration_s": None}))
        self.assertEqual(
            parse_descend_min_duration_s({"descend_min_duration_s": 1.20}), 1.20)
        for bad in (0.0, -1.0, "x", float("nan"), float("inf"), True):
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                parse_descend_min_duration_s({"descend_min_duration_s": bad})

    def test_wiring_signature(self):
        params = inspect.signature(descend_nominal_s).parameters
        self.assertIn("descend_min_duration_s", params)
        self.assertIsNone(params["descend_min_duration_s"].default)
        for fn in (_attempt_close, _execute_grasp, _retry_grasp):
            p = inspect.signature(fn).parameters
            for name in ("descend_min_duration_s", "descend_ease_out_alpha",
                         "descend_settle_s"):
                self.assertIn(name, p, f"{fn.__name__}.{name}")
        self.assertIn("pregrasp_settle_s",
                      inspect.signature(_execute_grasp).parameters)

    def test_duration_floor_reaches_move_to_traj(self):
        ctrl, drv = _Ctrl(), _DrvBare()
        with mock.patch.object(gf, "_wait_motion"):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.055, descend_min_duration_s=1.20)
        self.assertEqual(res["status"], "holding")
        (pose, dur), = ctrl.calls
        self.assertAlmostEqual(dur, 1.20, places=9)


# ---------------------------------------------------------------------------
# 5. settle windows + e-stop responsiveness
# ---------------------------------------------------------------------------

class SettleTests(unittest.TestCase):
    def test_wait_settle_noop_and_duration(self):
        t0 = time.monotonic()
        _wait_settle(0.0)
        _wait_settle(-1.0)
        self.assertLess(time.monotonic() - t0, 0.1)
        t0 = time.monotonic()
        _wait_settle(0.15)
        self.assertGreaterEqual(time.monotonic() - t0, 0.14)

    def test_wait_settle_estop_raises_immediately(self):
        es = mock.Mock()
        es.latched = True
        with mock.patch.object(gf, "_estop_get", return_value=es):
            t0 = time.monotonic()
            with self.assertRaises(EStopAbort):
                _wait_settle(0.15)
            self.assertLess(time.monotonic() - t0, 0.1,
                            "latched e-stop must not sleep the settle away")

    def test_wait_settle_estop_latched_mid_wait(self):
        es = mock.Mock()
        type(es).latched = mock.PropertyMock(
            side_effect=[False, False, True, True])
        with mock.patch.object(gf, "_estop_get", return_value=es):
            t0 = time.monotonic()
            with self.assertRaises(EStopAbort):
                _wait_settle(0.30)
            self.assertLess(time.monotonic() - t0, 0.25,
                            "a mid-wait latch aborts promptly, not after 0.3 s")

    def _exec(self, hook, pregrasp_settle_s, descend_settle_s):
        ctrl = _Ctrl()
        drv = _DrvBare()
        drv.get_tcp_pose = lambda: pose6d_to_mat4(*PRE6D)
        calls = []
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g", return_value=None), \
                mock.patch.object(
                    gf, "_wait_settle",
                    side_effect=lambda d: calls.append(float(d))):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, ready_cfg={}, dry_run=False,
                pregrasp_adjust_hook=hook,
                pregrasp_settle_s=pregrasp_settle_s,
                descend_settle_s=descend_settle_s)
        return ok, calls

    def test_pregrasp_settle_applies_without_hook(self):
        ok, calls = self._exec(None, 0.15, 0.0)
        self.assertTrue(ok)
        self.assertIn(0.15, calls, "pregrasp settle window skipped")

    def test_pregrasp_settle_skipped_with_servo_hook(self):
        hook = mock.Mock(return_value=None)
        ok, calls = self._exec(hook, 0.15, 0.0)
        self.assertTrue(ok)
        self.assertNotIn(0.15, calls,
                         "visual_servo has its own settle_time_s — no double wait")

    def test_descend_settle_before_close(self):
        events = []
        ctrl = _Ctrl()
        drv = _DrvBare()
        drv.grasp = lambda: events.append("grasp") or True
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(
                    gf, "_wait_settle",
                    side_effect=lambda d: events.append(f"settle:{d}")):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_settle_s=0.15)
        self.assertEqual(res["status"], "holding")
        self.assertEqual(events, ["settle:0.15", "grasp"],
                         "settle must run between descend end and grasp()")


# ---------------------------------------------------------------------------
# 6. parse validation + default.yaml real values
# ---------------------------------------------------------------------------

class ParseAndYamlTests(unittest.TestCase):
    def test_parse_descend_ease_out_alpha(self):
        self.assertEqual(parse_descend_ease_out_alpha({}), 0.0)
        self.assertEqual(parse_descend_ease_out_alpha(None), 0.0)
        self.assertEqual(
            parse_descend_ease_out_alpha({"descend_ease_out_alpha": None}), 0.0)
        self.assertEqual(
            parse_descend_ease_out_alpha({"descend_ease_out_alpha": 1.2}), 1.2)
        self.assertEqual(
            parse_descend_ease_out_alpha({"descend_ease_out_alpha": 0.0}), 0.0)
        self.assertEqual(
            parse_descend_ease_out_alpha({"descend_ease_out_alpha": 2.0}), 2.0)
        for bad in (-0.1, 2.5, "x", float("nan"), float("inf"), True):
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                parse_descend_ease_out_alpha({"descend_ease_out_alpha": bad})

    def test_parse_settle_s(self):
        self.assertEqual(parse_settle_s({}, "pregrasp_settle_s"), 0.0)
        self.assertEqual(parse_settle_s(None, "descend_settle_s"), 0.0)
        self.assertEqual(
            parse_settle_s({"pregrasp_settle_s": None}, "pregrasp_settle_s"), 0.0)
        self.assertEqual(
            parse_settle_s({"descend_settle_s": 0.15}, "descend_settle_s"), 0.15)
        self.assertEqual(
            parse_settle_s({"descend_settle_s": 2.0}, "descend_settle_s"), 2.0)
        for bad in (-0.1, 2.5, "x", float("nan"), float("inf"), True):
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                parse_settle_s({"descend_settle_s": bad}, "descend_settle_s")

    def test_default_yaml_values(self):
        cfg = yaml.safe_load(DEFAULT_YAML.read_text(encoding="utf-8"))
        grasp = cfg["grasp_pipeline"]["grasp"]
        jl = grasp["j1_lead"]
        self.assertEqual(float(jl["j1_vel_rad_s"]), 1.80)
        self.assertEqual(float(jl["j1_jerk_scale"]), 7.5)
        self.assertEqual(float(jl["j1_acc_cap"]), 3.9)
        self.assertEqual(float(jl["fold_vel_scale"]), 1.50)
        # 2026-11-21 --side task book: alpha 0.0 restores the symmetric
        # quintic (ease-out pushed the tail into the stick-slip band);
        # 0.75 s is the safe floor under the symmetric profile
        # (2026-11-22 task book: 0.95 -> 0.75 with the 50 mm param_sweep
        # pregrasp + 12 mm forward push shortening the push-in leg).
        self.assertEqual(float(grasp["descend_min_duration_s"]), 0.55)
        self.assertEqual(float(grasp["descend_ease_out_alpha"]), 0.0)
        self.assertEqual(float(grasp["pregrasp_settle_s"]), 0.15)
        self.assertEqual(float(grasp["descend_settle_s"]), 0.08)
        # and every configured value parses cleanly through the startup gates
        self.assertEqual(parse_descend_min_duration_s(grasp), 0.55)
        self.assertEqual(parse_descend_ease_out_alpha(grasp), 0.0)
        self.assertEqual(parse_settle_s(grasp, "pregrasp_settle_s"), 0.15)
        self.assertEqual(parse_settle_s(grasp, "descend_settle_s"), 0.08)


# ---------------------------------------------------------------------------
# 6. descend_joint_ptp — pregrasp->grasp push-in via the joint PTP leg (T3)
# ---------------------------------------------------------------------------

class DescendJointPtpTests(unittest.TestCase):
    """2026-11-22 task book T3: descend_joint_ptp routes the descend through
    _pregrasp_ptp(label="pregrasp→grasp", max_line_dev_m=0.003). A
    successful PTP never calls move_to_traj; any skip/failure (IK miss,
    >3 mm line deviation) falls back to the incumbent Cartesian leg."""

    def test_ptp_success_skips_move_to_traj(self):
        ctrl = _Ctrl()
        drv = _DrvBare()
        calls = []
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(
                    gf, "_pregrasp_ptp",
                    side_effect=lambda *a, **k: calls.append(k) or True) as ptp:
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.068, descend_joint_ptp=True)
        self.assertEqual(res["status"], "holding")
        ptp.assert_called_once()
        self.assertEqual(calls[0].get("label"), "pregrasp→grasp")
        self.assertAlmostEqual(calls[0].get("max_line_dev_m"), 0.003)
        self.assertEqual(ctrl.calls, [],
                         "PTP descend must not call move_to_traj")

    def test_ptp_failure_falls_back_to_move_to_traj(self):
        for reason in ("ik_failed", "line_dev_exceeded"):
            ctrl = _Ctrl()
            drv = _DrvBare()
            with mock.patch.object(gf, "_wait_motion"), \
                    mock.patch.object(gf, "_pregrasp_ptp",
                                      return_value=False):
                res = _attempt_close(
                    ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                    descend_lin_vel_m_s=0.068, descend_joint_ptp=True)
            self.assertEqual(res["status"], "holding", reason)
            self.assertEqual(len(ctrl.calls), 1,
                             f"{reason}: fallback must run move_to_traj")

    def test_ptp_disabled_keeps_cartesian(self):
        ctrl = _Ctrl()
        drv = _DrvBare()
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_pregrasp_ptp") as ptp:
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_joint_ptp=False)
        self.assertEqual(res["status"], "holding")
        ptp.assert_not_called()
        self.assertEqual(len(ctrl.calls), 1)

    def test_ease_out_alpha_suppresses_ptp(self):
        ctrl = _Ctrl()
        ctrl._stop_send.set()
        drv = _make_ease_out_drv(ctrl)
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_pregrasp_ptp") as ptp:
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_ease_out_alpha=1.2, descend_joint_ptp=True)
        self.assertEqual(res["status"], "holding")
        ptp.assert_not_called()
        self.assertEqual(drv.armed_log, [1.2])

    def test_wiring_signature(self):
        import inspect as _ins
        for fn in (_attempt_close, _execute_grasp):
            self.assertIn("descend_joint_ptp",
                          _ins.signature(fn).parameters, fn.__name__)
        self.assertIn("max_line_dev_m",
                      _ins.signature(gf._pregrasp_ptp).parameters)


# ---------------------------------------------------------------------------
# 7. --side S7 soft-brake + T3 table_z/jaw propagation (2026-11-22)
# ---------------------------------------------------------------------------

class SideDescendAndJawTests(unittest.TestCase):
    """--side task book T3/S7: the joint-PTP push-in leg gets its own
    side_descend_* soft-brake values (never the Cartesian fallback, never
    the top path), the live measured table Z reaches the clearance sweep,
    and jaw_open_m gives the real measured travel."""

    def test_side_vel_min_duration_drive_ptp_nominal(self):
        """side_descend_lin_vel 0.050 + min 1.05 s -> the 45 mm push-in
        plans nominal = max(0.045/0.050, 1.05) = 1.05 s, not the global
        68 mm/s value (0.66 s)."""
        ctrl = _Ctrl()
        drv = _DrvBare()
        calls = []
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(
                    gf, "_pregrasp_ptp",
                    side_effect=lambda *a, **k: calls.append(k) or True):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.068, descend_joint_ptp=True,
                table_z_m=0.012,
                side_descend_lin_vel_m_s=0.050,
                side_descend_min_duration_s=1.05)
        self.assertEqual(res["status"], "holding")
        self.assertAlmostEqual(calls[0].get("nominal_s"), 1.05, places=9)
        self.assertAlmostEqual(calls[0].get("table_z_m"), 0.012, places=9)
        self.assertEqual(ctrl.calls, [])

    def test_side_settle_only_when_ptp_done(self):
        """side_descend_settle_s drives the post-descend dwell only after a
        successful PTP; the Cartesian fallback keeps descend_settle_s."""
        events = []
        ctrl = _Ctrl()
        drv = _DrvBare()
        drv.grasp = lambda: events.append("grasp") or True
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_pregrasp_ptp", return_value=True), \
                mock.patch.object(
                    gf, "_wait_settle",
                    side_effect=lambda d: events.append(float(d))):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_settle_s=0.15, descend_joint_ptp=True,
                side_descend_settle_s=0.40)
        self.assertEqual(res["status"], "holding")
        self.assertEqual(events, [0.40, "grasp"])

        events = []
        ctrl = _Ctrl()
        drv = _DrvBare()
        drv.grasp = lambda: events.append("grasp") or True
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_pregrasp_ptp", return_value=False), \
                mock.patch.object(
                    gf, "_wait_settle",
                    side_effect=lambda d: events.append(float(d))):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_settle_s=0.15, descend_joint_ptp=True,
                side_descend_settle_s=0.40)
        self.assertEqual(res["status"], "holding")
        self.assertEqual(events, [0.15, "grasp"],
                         "Cartesian fallback must keep descend_settle_s")

    def test_no_side_values_keeps_global(self):
        """All side_descend_* None -> PTP nominal comes from the global
        descend_lin_vel 68 mm/s (unchanged top/legacy semantics)."""
        ctrl = _Ctrl()
        drv = _DrvBare()
        calls = []
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(
                    gf, "_pregrasp_ptp",
                    side_effect=lambda *a, **k: calls.append(k) or True):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.068, descend_joint_ptp=True)
        self.assertEqual(res["status"], "holding")
        self.assertAlmostEqual(
            calls[0].get("nominal_s"),
            descend_nominal_s(PRE6D, GRASP6D, 0.068, None), places=9)
        self.assertIsNone(calls[0].get("table_z_m"))

    def test_parse_side_descend(self):
        from utils.grasp_flow import parse_side_descend
        self.assertEqual(
            parse_side_descend(None),
            {"lin_vel_m_s": None, "min_duration_s": None, "settle_s": None})
        self.assertEqual(
            parse_side_descend({}), parse_side_descend(None))
        out = parse_side_descend({
            "side_descend_lin_vel_m_s": 0.05,
            "side_descend_min_duration_s": 1.05,
            "side_descend_settle_s": 0.40})
        self.assertEqual(
            out, {"lin_vel_m_s": 0.05, "min_duration_s": 1.05,
                  "settle_s": 0.40})
        for key in ("side_descend_lin_vel_m_s", "side_descend_min_duration_s"):
            for bad in (0.0, -0.1, "x", float("nan"), True):
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    parse_side_descend({key: bad})
        for bad in (-0.1, "x", float("nan"), True):
            with self.assertRaises(ValueError, msg=f"settle={bad!r}"):
                parse_side_descend({"side_descend_settle_s": bad})
        # 0.0 settle is legal (no dwell override)
        self.assertEqual(
            parse_side_descend({"side_descend_settle_s": 0.0})["settle_s"], 0.0)

    def test_default_yaml_side_descend_values(self):
        from utils.grasp_flow import parse_side_descend_scales
        cfg = yaml.safe_load(DEFAULT_YAML.read_text(encoding="utf-8"))
        grasp = cfg["grasp_pipeline"]["grasp"]
        self.assertAlmostEqual(float(grasp["side_descend_lin_vel_m_s"]), 0.14)
        self.assertAlmostEqual(float(grasp["side_descend_min_duration_s"]), 0.45)
        self.assertAlmostEqual(float(grasp["side_descend_settle_s"]), 0.08)
        self.assertAlmostEqual(float(grasp["side_descend_vel_scale"]), 1.40)
        self.assertAlmostEqual(float(grasp["side_descend_jerk_scale"]), 4.5)
        self.assertEqual(
            parse_side_descend_scales(grasp),
            {"vel_scale": 1.40, "jerk_scale": 4.5},
        )
        self.assertAlmostEqual(float(grasp["descend_lin_vel_m_s"]), 0.11)
        self.assertAlmostEqual(float(grasp["descend_min_duration_s"]), 0.55)
        self.assertAlmostEqual(float(grasp["descend_settle_s"]), 0.08)
        self.assertAlmostEqual(float(grasp["descend_ease_out_alpha"]), 0.0)

    def test_execute_grasp_jaw_open_m(self):
        """jaw_open_m -> open_gripper(distance_m=...); a driver without the
        kwarg degrades to the legacy full-open call."""
        opened = []

        class _DrvKm(_DrvBare):
            def open_gripper(self, distance_m=None):
                opened.append(distance_m)

        ctrl = _Ctrl()
        drv = _DrvKm()
        drv.get_tcp_pose = lambda: pose6d_to_mat4(*PRE6D)
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g", return_value=None), \
                mock.patch.object(gf, "_wait_settle"):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, ready_cfg={}, dry_run=False,
                jaw_open_m=0.052)
        self.assertTrue(ok)
        self.assertEqual(opened, [0.052])

        opened2 = []
        ctrl = _Ctrl()
        drv = _DrvBare()   # open_gripper() takes no kwarg -> TypeError path
        drv.open_gripper = lambda: opened2.append("full")
        drv.get_tcp_pose = lambda: pose6d_to_mat4(*PRE6D)
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g", return_value=None), \
                mock.patch.object(gf, "_wait_settle"):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, ready_cfg={}, dry_run=False,
                jaw_open_m=0.052)
        self.assertTrue(ok)
        self.assertEqual(opened2, ["full"])

    def test_live_table_z_fn_reaches_ptp(self):
        """live_table_z_m_fn overrides the configured table_z_m for the
        descend PTP clearance sweep — the sweep guards the REAL table."""
        ctrl = _Ctrl()
        drv = _DrvBare()
        drv.get_tcp_pose = lambda: pose6d_to_mat4(*PRE6D)
        ptp_calls = []
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g", return_value=None), \
                mock.patch.object(gf, "_wait_settle"), \
                mock.patch.object(
                    gf, "_pregrasp_ptp",
                    side_effect=lambda *a, **k: ptp_calls.append(k) or True):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, ready_cfg={}, dry_run=False,
                table_z_m=0.0, descend_joint_ptp=True,
                live_table_z_m_fn=lambda: 0.043)
        self.assertTrue(ok)
        self.assertTrue(ptp_calls, "PTP descend never invoked")
        self.assertTrue(all(c.get("table_z_m") == 0.043 for c in ptp_calls))

    def test_parse_side_descend_scales_and_attempt_close_forwarding(self):
        """parse_side_descend_scales defaults to 1.0/1.0, validates bounds,
        and _attempt_close scales only the joint-PTP descend caps."""
        from utils.grasp_flow import parse_side_descend_scales

        self.assertEqual(
            parse_side_descend_scales(None),
            {"vel_scale": 1.0, "jerk_scale": 1.0},
        )
        self.assertEqual(
            parse_side_descend_scales({}),
            {"vel_scale": 1.0, "jerk_scale": 1.0},
        )
        self.assertEqual(
            parse_side_descend_scales(
                {"side_descend_vel_scale": 1.25, "side_descend_jerk_scale": 3.5}
            ),
            {"vel_scale": 1.25, "jerk_scale": 3.5},
        )
        for key, bads in (
            ("side_descend_vel_scale", (0.0, -0.5, 2.5, "x", float("nan"), True)),
            ("side_descend_jerk_scale", (0.0, -1.0, 5.5, "x", float("inf"), False)),
        ):
            for bad in bads:
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    parse_side_descend_scales({key: bad})

        ctrl = _Ctrl()
        drv = _DrvBare()
        calls = []
        base_vel = np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5])
        base_jerk = np.array([5.6, 12.1, 7.4, 7.5, 12.2, 9.2])
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(
                    gf, "_pregrasp_ptp",
                    side_effect=lambda *a, **k: calls.append(k) or True):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                max_joint_vel=base_vel, max_joint_jerk=base_jerk,
                descend_joint_ptp=True,
                side_descend_vel_scale=1.25,
                side_descend_jerk_scale=3.5,
            )
        self.assertEqual(res["status"], "holding")
        np.testing.assert_allclose(calls[0]["max_joint_vel"], base_vel * 1.25)
        np.testing.assert_allclose(calls[0]["max_joint_jerk"], base_jerk * 3.5)

        calls_default = []
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(
                    gf, "_pregrasp_ptp",
                    side_effect=lambda *a, **k: calls_default.append(k) or True):
            res_def = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                max_joint_vel=base_vel, max_joint_jerk=base_jerk,
                descend_joint_ptp=True,
            )
        self.assertEqual(res_def["status"], "holding")
        np.testing.assert_allclose(calls_default[0]["max_joint_vel"], base_vel)
        np.testing.assert_allclose(calls_default[0]["max_joint_jerk"], base_jerk)


# ---------------------------------------------------------------------------
# 8. 20261130-04 T2/T4: async gripper open gates + unclamped PTP nominal
# ---------------------------------------------------------------------------

class _DrvAsync:
    """Driver with the real wait=False / wait_gripper_open signature —
    records the event order so the async-open gates can be verified."""

    def __init__(self, events):
        self.events = events
        self.open_calls = []

    def open_gripper(self, distance_m=None, wait=True):
        self.open_calls.append({"distance_m": distance_m, "wait": wait})
        self.events.append("open_async" if wait is False else "open_sync")

    def wait_gripper_open(self, timeout=3.0):
        self.events.append("wait_open")
        return True

    def grasp(self):
        self.events.append("close")
        return True

    def rest_gripper(self):
        pass

    def get_tcp_pose(self):
        return pose6d_to_mat4(*PRE6D)


class AsyncOpenGateTests(unittest.TestCase):
    """The outbound open is dispatched with wait=False so the arm starts
    flying immediately; two gates still guarantee full-open before the
    servo's finger_gap_px measurement and before descend+close."""

    def test_async_open_dispatched_then_gated_before_servo(self):
        events = []
        ctrl = _Ctrl()
        drv = _DrvAsync(events)
        orig_move = ctrl.move_to_traj
        ctrl.move_to_traj = lambda *a, **k: events.append("move") or orig_move(*a, **k)
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g", return_value=None), \
                mock.patch.object(gf, "_wait_settle"):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, ready_cfg={}, dry_run=False,
                jaw_open_m=0.052,
                pregrasp_adjust_hook=lambda *a, **kw: events.append("servo") or None)
        self.assertTrue(ok)
        self.assertEqual(drv.open_calls,
                         [{"distance_m": 0.052, "wait": False}])
        self.assertEqual(
            events,
            ["open_async", "move", "wait_open", "servo", "move", "close"],
            "open must dispatch before the pregrasp leg and gate before "
            "the servo; nothing blocks the arm while the jaw opens")

    def test_async_open_gate_before_close_without_servo(self):
        """No servo hook -> gate 2 (right before _attempt_close) still
        guarantees the fingers are fully open before descend+close."""
        events = []
        ctrl = _Ctrl()
        drv = _DrvAsync(events)
        orig_move = ctrl.move_to_traj
        ctrl.move_to_traj = lambda *a, **k: events.append("move") or orig_move(*a, **k)
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g", return_value=None), \
                mock.patch.object(gf, "_wait_settle"):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, ready_cfg={}, dry_run=False)
        self.assertTrue(ok)
        self.assertEqual(events[-1], "close")
        self.assertIn("wait_open", events)
        self.assertLess(events.index("wait_open"), events.index("close"))

    def test_legacy_driver_without_async_signature_degrades(self):
        """A bare driver whose open_gripper takes no kwargs gets the sync
        fallback calls and never errors on the missing wait_gripper_open."""
        ctrl = _Ctrl()
        drv = _DrvBare()
        opened = []
        drv.open_gripper = lambda: opened.append("full")
        drv.get_tcp_pose = lambda: pose6d_to_mat4(*PRE6D)
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g", return_value=None), \
                mock.patch.object(gf, "_wait_settle"):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, ready_cfg={}, dry_run=False,
                jaw_open_m=0.052)
        self.assertTrue(ok)
        self.assertEqual(opened, ["full"])

    def test_side_descend_ptp_nominal_not_dragged_by_dur_grasp(self):
        """Explicit side_descend_* sizes the joint-PTP nominal by itself:
        a Cartesian dur_grasp stretched by plan_safe_duration must not
        inflate the PTP leg (T4)."""
        ctrl = _Ctrl()
        drv = _DrvBare()
        calls = []
        # A slow global dur_grasp (e.g. plan_safe_duration extension)
        # would poison the old max(dur_grasp, nominal) chain.
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(
                    gf, "_pregrasp_ptp",
                    side_effect=lambda *a, **k: calls.append(k) or True), \
                mock.patch.object(
                    gf, "_read_arm_joint_positions",
                    return_value=np.zeros(6)), \
                mock.patch.object(
                    gf, "make_controller_ik_check", return_value=mock.Mock()), \
                mock.patch.object(
                    gf, "plan_safe_duration", return_value=(3.20, {})):
            ctrl._model = object()
            ctrl._running = True
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.068, descend_joint_ptp=True,
                side_descend_lin_vel_m_s=0.14,
                side_descend_min_duration_s=0.45)
        self.assertEqual(res["status"], "holding")
        expected = descend_nominal_s(PRE6D, GRASP6D, 0.14, 0.45)
        self.assertAlmostEqual(calls[0].get("nominal_s"), expected, places=9)
        self.assertLess(calls[0].get("nominal_s"), 3.20,
                        "stretched Cartesian dur_grasp must not inflate the PTP leg")


# ---------------------------------------------------------------------------
# 9. 20261130-04 review fix: unconfirmed-open jaw aborts the attempt
# ---------------------------------------------------------------------------

class _DrvAsyncAbort(_DrvAsync):
    """_DrvAsync + open-gate verdict knobs: a wait_gripper_open result
    override, a gripper_locked property, a measured jaw angle for the
    opening-deficit check, and a rest_gripper that mirrors the real
    driver (raises while locked)."""

    MAX_DISTANCE_M = 0.09

    def __init__(self, events):
        super().__init__(events)
        self.wait_result = True
        self.locked = None
        self.meas_pos = None        # None -> get_gripper_state raises
        self.open_angle = 4.90      # commanded full-open angle (rad)
        self._open_sign = 1.0
        self._arrive_tol = 0.05
        self.rested = 0

    @property
    def gripper_locked(self):
        return self.locked

    def wait_gripper_open(self, timeout=3.0):
        self.events.append("wait_open")
        return self.wait_result

    def get_gripper_state(self):
        if self.meas_pos is None:
            raise RuntimeError("Gripper feedback is not ready")
        return (self.meas_pos, 0.0, 0.0)

    def opening_to_angle(self, distance_m):
        d = min(max(float(distance_m), 0.0), self.MAX_DISTANCE_M)
        return d / self.MAX_DISTANCE_M * self.open_angle

    def rest_gripper(self):
        if self.locked:
            raise RuntimeError(f"gripper locked: {self.locked}")
        self.rested += 1
        self.events.append("rest")


class AsyncOpenAbortTests(unittest.TestCase):
    """A jaw that cannot prove it opened must abort the attempt to ready —
    never descend or close on an unknown opening (locked driver, wait
    timeout below tolerance, or a measured angle under the requirement)."""

    def _run(self, drv, events, **kw):
        ctrl = _Ctrl()
        orig_move = ctrl.move_to_traj
        ctrl.move_to_traj = lambda *a, **k: events.append("move") or orig_move(*a, **k)
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g",
                                  side_effect=lambda *a, **k: events.append("ready_home")), \
                mock.patch.object(gf, "_wait_settle"):
            rep = {}
            ok = _execute_grasp(ctrl, drv, GRASP6D, PRE6D, ready_cfg={},
                                dry_run=False, exec_report=rep, **kw)
        return ok, rep

    def test_wait_timeout_aborts_at_gate1_before_servo(self):
        """wait_gripper_open -> False (jaw never reached tol): abort at
        gate 1 — no servo finger-gap read, no descend, no close."""
        events = []
        drv = _DrvAsyncAbort(events)
        drv.wait_result = False
        ok, rep = self._run(
            drv, events,
            pregrasp_adjust_hook=lambda *a, **k: events.append("servo") or None)
        self.assertFalse(ok)
        self.assertEqual(rep.get("status"), "gripper_open_failed")
        self.assertFalse(rep.get("ok"))
        self.assertEqual(events,
                         ["open_async", "move", "wait_open", "ready_home", "rest"])
        self.assertNotIn("servo", events)
        self.assertNotIn("close", events)

    def test_locked_aborts_even_when_wait_would_pass(self):
        """A locked jaw reports state IDLE which wait_gripper_open treats
        as arrived — the explicit gripper_locked check must short-circuit
        BEFORE waiting, and rest_gripper's lock raise must not crash."""
        events = []
        drv = _DrvAsyncAbort(events)
        drv.locked = "encoder jump outside calibrated range"
        ok, rep = self._run(drv, events)
        self.assertFalse(ok)
        self.assertEqual(rep.get("status"), "gripper_open_failed")
        self.assertEqual(events, ["open_async", "move", "ready_home"])
        self.assertNotIn("wait_open", events)
        self.assertNotIn("close", events)

    def test_measured_opening_deficit_aborts(self):
        """wait returned True but the measured jaw angle sits below the
        required opening minus tol (e.g. locked mid-travel with the
        reached flag forced): the gate still refuses the descend — the
        measured-angle floor is the last word, not the driver's flag."""
        events = []
        drv = _DrvAsyncAbort(events)
        drv.meas_pos = 4.60            # < 4.90 - 0.05 required for full open
        ok, rep = self._run(drv, events)
        self.assertFalse(ok)
        self.assertEqual(rep.get("status"), "gripper_open_failed")
        self.assertEqual(events,
                         ["open_async", "move", "wait_open", "ready_home", "rest"])
        self.assertNotIn("close", events)

    def test_partial_jaw_open_uses_scaled_requirement(self):
        """jaw_open_m scales the required angle through opening_to_angle:
        a 4.60 rad jaw clears the 0.052 m partial-open bar (~2.83 rad)."""
        events = []
        drv = _DrvAsyncAbort(events)
        drv.meas_pos = 4.60
        ok, rep = self._run(drv, events, jaw_open_m=0.052)
        self.assertTrue(ok)
        self.assertIn("close", events)
        self.assertLess(events.index("wait_open"), events.index("close"))
        self.assertEqual(events[-1], "ready_home")

    def test_confirmed_full_open_proceeds(self):
        """Nominal path unchanged: measured 4.89 rad clears 4.90-0.05 and
        the attempt runs through descend+close to holding."""
        events = []
        drv = _DrvAsyncAbort(events)
        drv.meas_pos = 4.89
        ok, rep = self._run(drv, events)
        self.assertTrue(ok)
        self.assertIn("close", events)
        self.assertLess(events.index("wait_open"), events.index("close"))
        self.assertEqual(events[-1], "ready_home")

    def test_feedback_runtime_error_aborts_fail_closed(self):
        """Real get_gripper_state RuntimeError must abort fail-closed instead
        of being silently ignored before closing."""
        events = []
        drv = _DrvAsyncAbort(events)
        drv.meas_pos = None     # raises RuntimeError("Gripper feedback is not ready")
        ok, rep = self._run(drv, events)
        self.assertFalse(ok)
        self.assertEqual(rep.get("status"), "gripper_open_failed")
        self.assertEqual(events,
                         ["open_async", "move", "wait_open", "ready_home", "rest"])
        self.assertNotIn("close", events)

    def test_c2_retarget_low_pose_abort_retreats_and_marks_held_low_on_failure(self):
        """When C² retarget already landed at the low grasp pose
        (_retarget_applied=True), an open-gate abort must invoke the guarded
        low-pose retreat (not bare _move_ready_g); if retreat fails, mark
        held_low=True and do not rest_gripper."""
        import types

        def _fake_make_hook(*_a, diag=None, **_k):
            diag.update({
                "enabled": True, "triggered": True, "gen2": 2,
                "grasp6d_new": list(GRASP6D), "pre6d_new": list(PRE6D),
            })
            return lambda _stream, _g1: 2

        for retreat_ok in (True, False):
            events = []
            drv = _DrvAsyncAbort(events)
            drv.wait_result = False
            ctrl = _Ctrl()
            ctrl._smooth_stream = types.SimpleNamespace(done_gen=2)
            held_out = []
            rep = {}
            with mock.patch.object(gf, "_wait_motion"), \
                    mock.patch.object(gf, "_make_c2_retarget_hook",
                                      side_effect=_fake_make_hook), \
                    mock.patch.object(
                        gf, "_pregrasp_ptp",
                        side_effect=lambda c, *_a, gen_update_hook=None, **_k: (
                            gen_update_hook(c._smooth_stream, 1), True)[1]), \
                    mock.patch.object(
                        gf, "_retreat_to_ready",
                        side_effect=lambda *_a, **_k: (
                            events.append("retreat_low"), retreat_ok)[1]), \
                    mock.patch.object(
                        gf, "_move_ready_g",
                        side_effect=lambda *_a, **_k: events.append("ready_home")), \
                    mock.patch.object(gf, "_wait_settle"):
                ok = _execute_grasp(
                    ctrl, drv, GRASP6D, PRE6D, ready_cfg={}, dry_run=False,
                    pregrasp_joint_ptp=True, held_out=held_out, exec_report=rep,
                    retarget_ctx={"config": {}, "diag": {}})
            self.assertFalse(ok)
            self.assertEqual(rep.get("status"), "gripper_open_failed")
            self.assertNotIn("ready_home", events)
            self.assertIn("retreat_low", events)
            self.assertNotIn("close", events)
            if retreat_ok:
                self.assertEqual(held_out, [])
                self.assertFalse(rep.get("held_low"))
                self.assertIn("rest", events)
            else:
                self.assertEqual(held_out, [True])
                self.assertTrue(rep.get("held_low"))
                self.assertNotIn("rest", events)


if __name__ == "__main__":
    unittest.main()
