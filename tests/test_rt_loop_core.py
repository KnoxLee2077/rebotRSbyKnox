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

    def test_hold_fade_scales_kp_kd_tau_and_estop_resets(self):
        """20261124-02 T4: set_hold_fade scales kp, kd, tau simultaneously
        while rated kp0/kd0 stay intact in shared channels; notify_estop
        snaps fade back to 1.0 immediately."""
        rt, mock = _make()
        rt.set_hold_fade(0.5)
        _run(rt, 0.04)
        f = mock.sent_frame(1, mock.sent_count(1) - 1)
        self.assertAlmostEqual(f["kp"], 10.0, places=5)
        self.assertAlmostEqual(f["kd"], 0.75, places=5)
        g = compute_generalized_gravity(
            _MODEL, robot_model.pad_q_for_model(_MODEL, _Q0, 6))[:6]
        self.assertAlmostEqual(f["tau"], 0.5 * g[1], delta=0.4)
        rt.notify_estop()
        self.assertAlmostEqual(rt.hold_fade(), 1.0, places=9)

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
        """has_value=0 must never block on SDO or synthesize 0.0 for pos or
        gravity (both switches_on=False and switches_on=True): hold last
        valid command + gravity computed on that command."""
        g_q0 = compute_generalized_gravity(
            _MODEL, robot_model.pad_q_for_model(_MODEL, _Q0, 6))[:6]
        g_zero = compute_generalized_gravity(
            _MODEL, robot_model.pad_q_for_model(_MODEL, np.zeros(6), 6))[:6]
        self.assertGreater(abs(g_q0[1] - g_zero[1]), 0.5)

        for cfg in (
            _cfg(),
            _cfg(friction=dict(enabled=True, fc_pos=0.0, fc_neg=0.0,
                               fs_max=1.0, v_s=0.5, scale=1.0)),
        ):
            rt, mock = _make(cfg)
            for i in range(6):
                mock.set_state(i, 0.0, 0.0, 0.0, has_value=False)
            _run(rt, 0.04)
            f0 = mock.sent_frame(0, mock.sent_count(0) - 1)
            f1 = mock.sent_frame(1, mock.sent_count(1) - 1)
            self.assertAlmostEqual(f0["pos"], _Q0[0], places=5)
            self.assertAlmostEqual(f1["tau"], g_q0[1], delta=1e-4)

    def test_real_motor_abi_probe_offline(self):
        """20261124-02 T1: real libmotor_abi.so resolves from motorbridge
        without LD_LIBRARY_PATH and passes version == '0.5.6'."""
        so_path, ver = C.probe_motor_abi("0.5.6")
        self.assertTrue(so_path.endswith("libmotor_abi.so"))
        self.assertEqual(ver, "0.5.6")
        sink = C.AbiMotorSink([1], [1], "0.5.6")
        self.assertIsNotNone(sink)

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


class RtAxisFrictionTests(unittest.TestCase):
    """20261124-04 T2: six-axis friction interface + tail-window fade.

    * axes[1:] default enabled:false / 0.0 -> their tau_extra is identically 0;
    * the legacy flat J1 dict maps to axes[0] — same output as the old
      single-axis law;
    * all-6-axis enabled: C++ frame tau (gravity FF off) matches the Python
      GraspDriver._j1_friction_extra mirror to < 1e-12;
    * latch_min_prog/latch_fade_s: linear fade-out window, gen-locked.
    """

    @staticmethod
    def _axes(fric_j1=None, **extra):
        """Six per-axis dicts for rt_cfg["friction"]["axes"]."""
        ax = [dict(enabled=False, fc_pos=0.0, fc_neg=0.0, fs_max=0.0,
                   v_s=0.05, scale=0.0, overshoot_rad=None,
                   latch_min_prog=0.5, latch_fade_s=0.0) for _ in range(6)]
        base = dict(enabled=True, fc_pos=0.35, fc_neg=0.27, fs_max=0.75,
                    v_s=0.03, scale=1.0, overshoot_rad=None,
                    latch_min_prog=0.5, latch_fade_s=0.0)
        base.update(fric_j1 or {})
        ax[0].update(base)
        for j, kw in extra.items():
            ax[j].update(kw)
        return ax

    def _gd_stub(self, friction_cfg, qd_cmd, q_cmd, q_meas, stream):
        """Bare GraspDriver mirroring _j1_friction_extra's dependencies."""
        import types
        from drivers.robot.grasp_driver import GraspDriver
        gd = object.__new__(GraspDriver)
        gd._n = 6
        gd._parse_friction(friction_cfg)
        gd._stream = stream
        gd._controller = types.SimpleNamespace(
            _qd_target=np.asarray(qd_cmd, dtype=np.float64),
            _q_target=np.asarray(q_cmd, dtype=np.float64))
        gd._cached_arm_q = lambda poll=False: np.asarray(
            q_meas, dtype=np.float64)
        return gd

    def test_j2_j6_disabled_zero_output(self):
        """Default merge contract: friction.enabled with j1 only — a J2
        sweep sees gravity-free tau == 0 (axis disabled), J1 sees the
        Coulomb law."""
        cfg = _cfg(use_gravity_ff=False,
                   friction=dict(enabled=True, fc_pos=0.35, fc_neg=-0.27,
                                 fs_max=0.75, v_s=0.03, scale=1.0))
        rt, mock = _make(cfg)
        # constant-velocity ramp on J2 only -> qd_cmd[1] nonzero, qd[0]==0
        T = 2.0
        ts = np.arange(0, T + 0.01, 0.01)
        Q = np.tile(_Q0, (len(ts), 1))
        Q[:, 1] += 0.3 * ts / T
        V = np.zeros_like(Q); V[:, 1] = 0.3 / T
        A = np.zeros_like(Q)
        rt.stream_load(Q, V, A, 0.01, time.perf_counter())
        _run(rt, 0.05)
        n1 = mock.sent_count(1)
        f1 = mock.sent_frame(1, n1 - 1)
        want = 1.0 * 0.35 * math.tanh((0.3 / T) / 0.03)
        # gravity off -> frame tau IS tau_extra: J2 axis disabled -> 0
        self.assertAlmostEqual(f1["tau"], 0.0, places=7)
        # same ramp on J1 -> positive Coulomb
        Q2 = np.tile(_Q0, (len(ts), 1))
        Q2[:, 0] += 0.3 * ts / T
        V2 = np.zeros_like(Q2); V2[:, 0] = 0.3 / T
        rt2, mock2 = _make(cfg)
        rt2.stream_load(Q2, V2, A, 0.01, time.perf_counter())
        _run(rt2, 0.05)
        f0 = mock2.sent_frame(0, mock2.sent_count(0) - 1)
        # ABI frames carry f32 tau — allow the 32-bit cast rounding.
        self.assertAlmostEqual(f0["tau"], want, delta=1e-6)

    def test_axes_list_cpp_python_parity(self):
        """All six axes enabled with distinct constants: C++ frame tau
        equals the analytic law, and the Python mirror agrees < 1e-12."""
        ax = self._axes(dict(
            enabled=True, fc_pos=0.35, fc_neg=-0.27, fs_max=0.75,
            v_s=0.03, scale=1.0, overshoot_rad=None,
            latch_min_prog=0.5, latch_fade_s=0.0))
        for j in range(1, 6):
            ax[j].update(enabled=True, fc_pos=0.10 + 0.02 * j,
                         fc_neg=-(0.08 + 0.02 * j), fs_max=0.5,
                         v_s=0.05, scale=0.9)
        cfg = _cfg(use_gravity_ff=False,
                   friction=dict(enabled=True, axes=ax))
        rt, mock = _make(cfg)
        T = 2.0
        ts = np.arange(0, T + 0.01, 0.01)
        qd_const = np.array([0.10, 0.12, -0.08, 0.15, -0.05, 0.07])
        Q = _Q0[None, :] + ts[:, None] * qd_const[None, :]
        V = np.tile(qd_const, (len(ts), 1))
        A = np.zeros_like(Q)
        t0 = time.perf_counter()
        rt.stream_load(Q, V, A, 0.01, t0)
        _run(rt, 0.05)
        # Python mirror via a bare GraspDriver on the same stream
        from utils.smooth_motion import SetpointStream
        st = SetpointStream(6)
        st.load(Q, 0.01, t0=t0, V=V, A=A)
        gd = self._gd_stub(
            dict(enabled=True,
             j1=dict(fc_pos_nm=0.35, fc_neg_nm=-0.27, fs_max_nm=0.75,
                     v_s_rad_s=0.03, scale=1.0),
             **{f"j{j + 1}": dict(
                 enabled=True, fc_pos_nm=0.10 + 0.02 * j,
                 fc_neg_nm=-(0.08 + 0.02 * j), fs_max_nm=0.5,
                 v_s_rad_s=0.05, scale=0.9) for j in range(1, 6)}),
            qd_const, Q[-1], _Q0, st)
        gd._j1_friction_extra()
        for j in range(6):
            f = mock.sent_frame(j, mock.sent_count(j) - 1)
            fc = ax[j]["fc_pos"] if qd_const[j] > 0 else ax[j]["fc_neg"]
            want = ax[j]["scale"] * fc * math.tanh(qd_const[j] / ax[j]["v_s"])
            self.assertAlmostEqual(f["tau"], want, delta=1e-6,
                                   msg=f"axis {j} law mismatch")
            self.assertAlmostEqual(gd._tau_ff_extra[j], want, delta=1e-12,
                                   msg=f"python mirror axis {j} mismatch")
            self.assertAlmostEqual(f["tau"], gd._tau_ff_extra[j],
                                   delta=1e-6, msg=f"cpp/py axis {j}")

    def test_tail_window_fade_python_exact(self):
        """latch_min_prog=0.78 / latch_fade_s=0.060: no latch at prog 0.55,
        fires at 0.82 with w=1.0, linearly reaches w≈0.5 at +30 ms and 0 at
        +60 ms; a new gen re-arms. Deterministic via stubbed time."""
        st = __import__("utils.smooth_motion", fromlist=["SetpointStream"]) \
            .SetpointStream(6)
        fric = dict(enabled=True, j1=dict(
            fc_pos_nm=0.35, fc_neg_nm=-0.27, fs_max_nm=0.75,
            v_s_rad_s=0.03, scale=1.0, overshoot_latch_deg=0.10,
            latch_min_prog=0.78, latch_fade_s=0.060))
        T = 1.0
        ts = np.arange(0, T + 0.01, 0.01)
        Q = np.tile(_Q0, (len(ts), 1))
        Q[:, 0] += 0.1 * ts / T
        t0 = time.perf_counter()
        st.load(Q, 0.01, t0=t0)
        q_meas = _Q0.copy(); q_meas[0] += 0.10  # ahead of command
        q_cmd = _Q0.copy(); q_cmd[0] += 0.082   # prog-0.82 command point
        gd = self._gd_stub(
            fric, np.array([0.1, 0, 0, 0, 0, 0]), q_cmd, q_meas, st)
        base = 1.0 * 0.35 * math.tanh(0.1 / 0.03)
        # prog 0.55 < 0.78 -> no latch
        gd._j1_friction_extra(now=t0 + 0.55)
        self.assertAlmostEqual(gd._tau_ff_extra[0], base, delta=1e-12)
        self.assertNotEqual(gd._fric_latched_gen, int(st.gen))
        # prog 0.82 -> latch fires, fade starts at full weight this tick
        gd._j1_friction_extra(now=t0 + 0.82)
        self.assertEqual(gd._fric_latched_gen, int(st.gen))
        self.assertAlmostEqual(gd._tau_ff_extra[0], base, delta=1e-12)
        # +30 ms -> w = 0.5
        gd._j1_friction_extra(now=t0 + 0.82 + 0.030)
        self.assertAlmostEqual(gd._tau_ff_extra[0], 0.5 * base, delta=1e-3)
        # +60 ms -> w = 0
        gd._j1_friction_extra(now=t0 + 0.82 + 0.061)
        self.assertAlmostEqual(gd._tau_ff_extra[0], 0.0, places=12)
        # new gen re-arms
        st.load(Q, 0.01, t0=time.perf_counter())
        gd._j1_friction_extra(now=time.perf_counter())
        self.assertAlmostEqual(gd._tau_ff_extra[0], base, delta=1e-9)

    def test_enabled_axis_null_raises(self):
        """An enabled axis containing a null value refuses to start —
        null is never treated as 0 (Neon guard #1)."""
        import types
        from drivers.robot.grasp_driver import GraspDriver
        gd = object.__new__(GraspDriver)
        gd._n = 6
        with self.assertRaises(ValueError):
            gd._parse_friction(dict(
                enabled=True,
                j3=dict(enabled=True, fc_pos_nm=None, fc_neg_nm=0.2,
                        fs_max_nm=0.5, v_s_rad_s=0.05, scale=1.0)))
        with self.assertRaises(ValueError):
            gd._parse_friction(dict(
                enabled=True,
                j1=dict(fc_pos_nm=0.3, fc_neg_nm=-0.2, fs_max_nm=0.5,
                        v_s_rad_s=0.05, scale=1.0, latch_min_prog=1.5)))
        with self.assertRaises(ValueError):
            gd._parse_friction(dict(
                enabled=True,
                j1=dict(fc_pos_nm=0.3, fc_neg_nm=-0.2, fs_max_nm=0.5,
                        v_s_rad_s=0.05, scale=1.0, latch_fade_s=-0.01)))
        with self.assertRaises(ValueError):
            gd._parse_friction(dict(
                enabled=True,
                j1=dict(fc_pos_nm=0.3, fc_neg_nm=-0.2, fs_max_nm=0.5,
                        v_s_rad_s=0.05, scale=1.0, latch_fade_s=True)))
        # j2..j6 default: parsed, disabled, zero — no raise
        gd._parse_friction(dict(
            enabled=True,
            j1=dict(fc_pos_nm=0.35, fc_neg_nm=-0.27, fs_max_nm=0.75,
                    v_s_rad_s=0.03, scale=1.0)))
        for j in range(1, 6):
            self.assertFalse(gd._fric_axes[j]["enabled"])
            self.assertEqual(gd._fric_axes[j]["fc_pos"], 0.0)


if __name__ == "__main__":
    unittest.main()
