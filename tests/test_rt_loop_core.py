"""T6 offline tests for RtLoopCore + MockMotorAbi (task book 20261124-01).

Covers the real no-GIL C-ABI call path: MIT/POS_VEL frame contents, the
stream eval, E6 external-write drop, hold-fade scaling, the safety
monitor, missing-feedback (has_value=0) semantics, and that sends keep
flowing while the GIL is held. No hardware — MockMotorAbi fills the same
AbiFnTable the real lib does.
"""
import math
import os
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_DEVARM = _REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(_DEVARM))
sys.path.insert(0, str(_REPO / "reference" / "reBotArm_control_py"))

from cpp_core import _rebot_cpp_core as C  # noqa: E402
from reBotArm_control_py.kinematics import robot_model  # noqa: E402
from reBotArm_control_py.dynamics import compute_generalized_gravity  # noqa: E402

_URDF, _ = robot_model._resolve_urdf(None)
_MODEL = robot_model.load_robot_model()
_LO = np.asarray(_MODEL.lowerPositionLimit[:6])
_HI = np.asarray(_MODEL.upperPositionLimit[:6])
_Q0 = np.array([0.1, -0.4, 0.8, 0.0, 0.6, 0.2])


def _cfg(**kw):
    d = dict(dt=0.002, mode="mit", use_gravity_ff=True,
             lo=_LO, hi=_HI,
             monitor=dict(enabled=True, track_err_rad=math.radians(12),
                          track_hold_s=0.25,
                          limit_overshoot_rad=math.radians(4),
                          active_tail_s=0.6))
    d.update(kw)
    return d


def _make(cfg=None, states=None):
    rt = C.RtLoopCore(str(_URDF), "gripper_end", 6, cfg or _cfg())
    mock = C.MockMotorAbi(6)
    rt.set_sink(mock.make_sink())
    if states is None:
        states = _Q0
    for i in range(6):
        mock.set_state(i, float(states[i]), 0.0, 0.0)
    sh = rt.shared
    for name, vals in [("q_target", states), ("qd_target", np.zeros(6)),
                       ("mit_kp", np.full(6, 20.)),
                       ("mit_kd", np.full(6, 1.5)),
                       ("pv_vlim", np.full(6, 1.0))]:
        sh.commit(name, np.asarray(vals, dtype=np.float64))
    sh.sync_baseline()
    return rt, mock


def _run(rt, seconds):
    t = threading.Thread(target=rt.run_loop, daemon=True)
    t.start()
    time.sleep(seconds)
    rt.request_stop()
    rt.stop_and_join()
    t.join(timeout=1.0)


class RtLoopCoreTests(unittest.TestCase):
    def test_mit_frame_contents(self):
        rt, mock = _make()
        _run(rt, 0.06)
        self.assertGreater(rt.ticks(), 20)
        f = mock.sent_frame(1, mock.sent_count(1) - 1)
        g = compute_generalized_gravity(
            _MODEL, robot_model.pad_q_for_model(_MODEL, _Q0, 6))[:6]
        # q drifts a little under the mock plant — gravity tracks it, so
        # compare with slack.
        self.assertAlmostEqual(f["kp"], 20.0, places=5)
        self.assertAlmostEqual(f["kd"], 1.5, places=5)
        self.assertAlmostEqual(f["tau"], g[1], delta=1.0)
        # polls drain the rx queue once per tick (switch-off path uses
        # explicit requests: upstream get_positions parity)
        self.assertGreater(mock.request_count(), 20)

    def test_switches_on_drain_only(self):
        cfg = _cfg(friction=dict(enabled=True, fc_pos=1.2, fc_neg=-1.0,
                                 fs_max=3.0, v_s=0.5, scale=1.0))
        rt, mock = _make(cfg)
        _run(rt, 0.04)
        self.assertGreater(mock.poll_count(), 10)
        self.assertEqual(mock.request_count(), 0)

    def test_tau_fade_scales_tau_only(self):
        """safe_exit fade: kp/kd flow through the committed channels,
        tau_scale through set_tau_fade — the C++ send must match."""
        rt, mock = _make()
        sh = rt.shared
        sh.commit("mit_kp", np.full(6, 10.0))   # kp0 * 0.5
        sh.commit("mit_kd", np.full(6, 0.75))   # kd0 * 0.5
        rt.set_tau_fade(0.5)
        _run(rt, 0.04)
        f = mock.sent_frame(1, mock.sent_count(1) - 1)
        self.assertAlmostEqual(f["kp"], 10.0, places=5)
        self.assertAlmostEqual(f["kd"], 0.75, places=5)
        g = compute_generalized_gravity(
            _MODEL, robot_model.pad_q_for_model(_MODEL, _Q0, 6))[:6]
        self.assertAlmostEqual(f["tau"], 0.5 * g[1], delta=0.4)

    def test_stream_eval_and_done(self):
        rt, mock = _make()
        Q = np.vstack([_Q0, _Q0 + 0.05, _Q0 + 0.10])
        V = np.gradient(Q, 0.01, axis=0)
        V[0] = 0.0
        V[-1] = 0.0
        A = np.gradient(V, 0.01, axis=0)
        A[0] = 0.0
        A[-1] = 0.0
        g0 = rt.stream_gen()
        g = rt.stream_load(Q, V, A, 0.01, time.perf_counter())
        self.assertEqual(g, g0 + 1)
        self.assertTrue(rt.stream_active())
        r = rt.stream_eval(time.perf_counter() + 0.005)
        self.assertIsNotNone(r)
        q, qd, done, u = r
        self.assertFalse(done)
        self.assertTrue(np.all(np.isfinite(q)))
        # run the loop until the stream ends
        t = threading.Thread(target=rt.run_loop, daemon=True)
        t.start()
        time.sleep(0.05)
        rt.request_stop()
        rt.stop_and_join()
        t.join(timeout=1.0)
        self.assertFalse(rt.stream_active())
        self.assertEqual(rt.stream_done_gen(), g)

    def test_e6_external_write_drops_stream(self):
        rt, mock = _make()
        Q = np.vstack([_Q0, _Q0 + 0.05] * 4)
        V = np.gradient(Q, 0.01, axis=0)
        A = np.gradient(V, 0.01, axis=0)
        rt.stream_load(Q, V, A, 0.01, time.perf_counter())
        t = threading.Thread(target=rt.run_loop, daemon=True)
        t.start()
        time.sleep(0.02)  # let last_q get set by a tick
        g = rt.stream_gen()
        rt.shared.commit("q_target", _Q0 + 0.5)  # external write
        time.sleep(0.01)
        self.assertFalse(rt.stream_active())
        self.assertNotEqual(rt.stream_gen(), g)
        rt.request_stop()
        rt.stop_and_join()
        t.join(timeout=1.0)

    def test_missing_feedback_no_zero_synth(self):
        """has_value=0 must never produce a 0.0 command or 0.0-based
        gravity: the arm holds the last valid command + gravity on it."""
        rt, mock = _make()
        for i in range(6):
            mock.set_state(i, 0.0, 0.0, 0.0, has_value=False)
        _run(rt, 0.04)
        f = mock.sent_frame(0, mock.sent_count(0) - 1)
        self.assertAlmostEqual(f["pos"], 0.1, places=5)  # cmd held, not 0.0

    def test_monitor_fires_on_runaway(self):
        rt, mock = _make()
        rt.set_estop_attached(True)
        Q = np.vstack([_Q0, _Q0 + 0.4] * 10)
        V = np.gradient(Q, 0.01, axis=0)
        A = np.gradient(V, 0.01, axis=0)
        rt.stream_load(Q, V, A, 0.01, time.perf_counter())
        events = []
        stop = threading.Event()

        def drain():
            while not stop.is_set():
                e = rt.pop_event()
                if e is None:
                    break
                events.append(e)

        t = threading.Thread(target=rt.run_loop, daemon=True)
        t.start()
        time.sleep(0.02)
        # J1 measured shoots way past the upper limit
        st = _Q0.copy()
        st[0] = _HI[0] + math.radians(20)
        for i in range(6):
            mock.set_state(i, float(st[i]), 0.0, 0.0)
        time.sleep(0.02)
        drain()
        rt.request_stop()
        rt.stop_and_join()
        t.join(timeout=1.0)
        stop.set()
        fires = [e for e in events if int(e["type"]) == 0]
        self.assertTrue(fires, "monitor should have fired")
        self.assertEqual(int(fires[0]["v"][0]), 0)  # J1

    def test_no_monitor_when_stream_idle(self):
        rt, mock = _make()
        rt.set_estop_attached(True)
        st = _Q0.copy()
        st[0] = _HI[0] + math.radians(20)
        for i in range(6):
            mock.set_state(i, float(st[i]), 0.0, 0.0)
        _run(rt, 0.05)
        fires = []
        while True:
            e = rt.pop_event()
            if e is None:
                break
            if int(e["type"]) == 0:
                fires.append(e)
        self.assertEqual(fires, [])  # idle stream -> monitor never arms

    def test_sends_continue_without_gil(self):
        """While a python thread hogs the GIL 20 ms the C++ loop must keep
        sending (task book T7 test 1, run here on the mock ABI)."""
        rt, mock = _make()
        t = threading.Thread(target=rt.run_loop, daemon=True)
        t.start()
        time.sleep(0.02)
        n0 = mock.sent_count(0)
        t0 = time.perf_counter()
        import ctypes
        lib = ctypes.PyDLL(None)
        lib.usleep(20000)  # holds the GIL for 20 ms
        n1 = mock.sent_count(0)
        # frames sent inside the 20 ms window
        sent = []
        for k in range(n0, n1):
            tt = mock.sent_time(0, k)
            if t0 <= tt <= t0 + 0.020:
                sent.append(tt)
        rt.request_stop()
        rt.stop_and_join()
        t.join(timeout=1.0)
        self.assertGreaterEqual(len(sent), 9,
                                f"only {len(sent)} frames during 20 ms GIL hog")
        gaps = np.diff(sent) if len(sent) > 1 else np.array([0.0])
        self.assertLess(gaps.max(initial=0.0), 0.003)

    def test_owned_branch_callback(self):
        rt, mock = _make()
        calls = []
        rt.set_owned_branch_cb(lambda now, dt: calls.append(now))
        rt.set_teach_active(True)
        _run(rt, 0.05)
        self.assertGreater(len(calls), 15)
        # no C++ sends during owned ticks (python branch owns the frame;
        # our stub doesn't send — count must not grow)
        self.assertEqual(mock.sent_count(0), 0)

    def test_gravity_rnea_model_services(self):
        rt, _ = _make()
        rng = np.random.default_rng(7)
        worst = 0.0
        from reBotArm_control_py.dynamics import compute_inverse_dynamics
        for _ in range(50):
            q = rng.uniform(-0.5, 0.5, 6)
            qd = rng.uniform(-0.5, 0.5, 6)
            qdd = rng.uniform(-1, 1, 6)
            qp = robot_model.pad_q_for_model(_MODEL, q, 6)
            vp = np.zeros(_MODEL.nv)
            vp[:6] = qd
            ap = np.zeros(_MODEL.nv)
            ap[:6] = qdd
            g_py = compute_generalized_gravity(_MODEL, qp)[:6]
            r_py = compute_inverse_dynamics(_MODEL, qp, vp, ap)[:6]
            worst = max(worst, float(np.max(np.abs(rt.gravity(q) - g_py))),
                        float(np.max(np.abs(rt.rnea(q, qd, qdd) - r_py))))
        self.assertLess(worst, 1e-9)

    def test_stream_facade_parity(self):
        """RtStreamFacade.load/eval reproduce SetpointStream bitwise."""
        sys.path.insert(0, str(_DEVARM / "utils"))
        from utils.smooth_motion import SetpointStream
        from utils.rt_backend import RtStreamFacade
        rt, mock = _make()
        py_st = SetpointStream(6)
        cpp_st = RtStreamFacade(rt, 6)
        rng = np.random.default_rng(3)
        Q = _Q0[None, :] + rng.uniform(-0.2, 0.2, (12, 6))
        t0 = time.perf_counter()
        g_py = py_st.load(Q, 0.01, t0=t0)
        g_cpp = cpp_st.load(Q, 0.01, t0=t0)
        self.assertEqual(g_cpp, g_py)
        for u in (0.001, 0.005, 0.043, 0.11):
            a = py_st.eval(t0 + u)
            b = cpp_st.eval(t0 + u)
            self.assertEqual(a is None, b is None)
            qa, qda, da, ua = a
            qb, qdb, db, ub = b
            np.testing.assert_array_equal(qa, qb)
            np.testing.assert_array_equal(qda, qdb)
            self.assertEqual(da, db)
            np.testing.assert_array_equal(
                py_st.eval_acc(t0 + u), cpp_st.eval_acc(t0 + u))


if __name__ == "__main__":
    unittest.main()
