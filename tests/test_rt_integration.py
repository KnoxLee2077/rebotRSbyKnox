"""T7 integration tests (task book 20261124-01).

End-to-end offline path: RtStreamFacade + RtLoopCore + MockMotorAbi +
RtEventBridge — the same objects GraspDriver.start() wires under
rt_backend='cpp'. No hardware.
"""
import math
import sys
import threading
import time
import types
import unittest
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_DEVARM = _REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(_DEVARM))
sys.path.insert(0, str(_REPO / "reference" / "reBotArm_control_py"))

from cpp_core import _rebot_cpp_core as C  # noqa: E402
from reBotArm_control_py.kinematics import robot_model  # noqa: E402
from utils.rt_backend import RtStreamFacade, RtEventBridge  # noqa: E402
from utils.smooth_motion import DEFAULTS, smooth_send_loop  # noqa: E402

_URDF, _ = robot_model._resolve_urdf(None)
_MODEL = robot_model.load_robot_model()
_LO = np.asarray(_MODEL.lowerPositionLimit[:6])
_HI = np.asarray(_MODEL.upperPositionLimit[:6])
_Q0 = np.array([0.1, -0.4, 0.8, 0.0, 0.6, 0.2])


def _cfg():
    return dict(dt=0.002, mode="mit", use_gravity_ff=True,
                vel_ff_gain=1.0, vel_ff_max=1.5,
                lo=_LO, hi=_HI,
                monitor=dict(enabled=True,
                             track_err_rad=math.radians(12),
                             track_hold_s=0.25,
                             limit_overshoot_rad=math.radians(4),
                             active_tail_s=0.6))


def _make_rt():
    rt = C.RtLoopCore(str(_URDF), "gripper_end", 6, _cfg())
    mock = C.MockMotorAbi(6)
    rt.set_sink(mock.make_sink())
    for i in range(6):
        mock.set_state(i, float(_Q0[i]), 0.0, 0.0)
    sh = rt.shared
    for name, vals in [("q_target", _Q0), ("qd_target", np.zeros(6)),
                       ("mit_kp", np.full(6, 20.)),
                       ("mit_kd", np.full(6, 1.5))]:
        sh.commit(name, np.asarray(vals, dtype=np.float64))
    sh.sync_baseline()
    return rt, mock


def _fake_controller(traj):
    c = types.SimpleNamespace()
    c._n = 6
    c._dt = 0.01
    c._q_target = _Q0.copy()
    c._qd_target = np.zeros(6)
    c._moving = True
    c._stop_send = threading.Event()
    c._traj = np.asarray(traj, dtype=np.float64)
    return c


class _FakeEStop:
    def __init__(self):
        self.latched = False
        self.owns_arm = False
        self.triggers = []
        self.records = []

    def trigger(self, src):
        self.triggers.append(src)

    def record(self, q, t, measured=False):
        self.records.append((np.asarray(q).copy(), t))


class _FakeDriver:
    def __init__(self):
        self._mon_cfg = {"track_err_deg": 12.0}
        self._estop = None
        self._teach_lock = None
        self._last_gripper_state = (1.0, 0.0, 0.0)
        self._target_pos = 1.0
        self._state = "position"
        self._grip_locked = None
        self.monitor_log = []
        self.grip_ticks = []

    def gripper_tick(self, dt):
        self.grip_ticks.append(dt)


class RtIntegrationTests(unittest.TestCase):
    def _run_loop(self, rt, seconds, body=None):
        t = threading.Thread(target=rt.run_loop, daemon=True)
        t.start()
        try:
            if body is not None:
                body()
            else:
                time.sleep(seconds)
        finally:
            rt.request_stop()
            rt.stop_and_join()
            t.join(timeout=1.0)

    def test_smooth_send_loop_through_facade(self):
        """The real smooth_send_loop streams Q through the facade; the C++
        tick interpolates and the mock sees interpolated MIT frames."""
        rt, mock = _make_rt()
        st = RtStreamFacade(rt, 6)
        traj = _Q0[None, :] + np.linspace(0.0, 0.15, 20)[:, None]
        c = _fake_controller(traj)
        cfg = {**DEFAULTS, "clik_smooth_sigma_s": 0.0,
               "start_blend_s": 0.0}
        done = threading.Event()

        def send():
            smooth_send_loop(c, st, 0.20, cfg, fk=None, stats={})
            done.set()

        def body():
            threading.Thread(target=send, daemon=True).start()
            done.wait(2.0)

        self._run_loop(rt, 0, body)
        self.assertTrue(done.is_set(), "smooth_send_loop did not finish")
        # ~100 ms of frames at 500 Hz, plus baseline ticks
        self.assertGreater(mock.sent_count(0), 80)
        # mid-stream frames interpolate between q0 and q0+0.15
        mid = mock.sent_frame(0, mock.sent_count(0) * 3 // 4)
        self.assertGreater(mid["pos"], _Q0[0] + 0.02)
        self.assertLess(mid["pos"], _Q0[0] + 0.2)

    def test_stop_send_cut(self):
        """_stop_send during the send -> stream.cut -> loop ends promptly
        and the stream is gone (E-stop cut semantics)."""
        rt, mock = _make_rt()
        st = RtStreamFacade(rt, 6)
        traj = _Q0[None, :] + np.linspace(0.0, 0.4, 80)[:, None]
        c = _fake_controller(traj)
        cfg = {**DEFAULTS, "clik_smooth_sigma_s": 0.0,
               "start_blend_s": 0.0, "stop_decel_s": 0.05}
        done = threading.Event()

        def send():
            smooth_send_loop(c, st, 0.80, cfg, fk=None, stats={})
            done.set()

        def body():
            threading.Thread(target=send, daemon=True).start()
            time.sleep(0.05)
            c._stop_send.set()
            done.wait(2.0)
            # cut() swaps in a stop-profile (gen bumps, stays active until
            # the decel finishes — same as the python SetpointStream).
            t0 = time.time()
            while st.active and time.time() - t0 < 1.0:
                time.sleep(0.005)

        self._run_loop(rt, 0, body)
        self.assertTrue(done.is_set())
        self.assertFalse(st.active)  # stop-profile finished; nothing stale

    def test_bridge_drains_events_and_grip(self):
        rt, mock = _make_rt()
        drv = _FakeDriver()
        es = _FakeEStop()
        drv._estop = es
        rt.set_estop_attached(True)
        running = {"v": True}
        br = RtEventBridge(rt, drv, es, None,
                           running_getter=lambda: running["v"],
                           poll_s=0.0005)

        def body():
            br.start()
            time.sleep(0.05)
            running["v"] = False
            br.join(timeout=2.0)

        self._run_loop(rt, 0, body)
        self.assertFalse(br.is_alive())
        self.assertGreater(len(es.records), 20,
                           "es.record batches did not arrive")
        self.assertGreater(len(drv.grip_ticks), 20,
                           "gripper ticks did not arrive")

    def test_bridge_monitor_trigger(self):
        rt, mock = _make_rt()
        drv = _FakeDriver()
        es = _FakeEStop()
        drv._estop = es
        rt.set_estop_attached(True)
        running = {"v": True}
        br = RtEventBridge(rt, drv, es, None,
                           running_getter=lambda: running["v"],
                           poll_s=0.0005)
        Q = np.vstack([_Q0, _Q0 + 0.3] * 10)
        V = np.gradient(Q, 0.01, axis=0)
        A = np.gradient(V, 0.01, axis=0)
        rt.stream_load(Q, V, A, 0.01, time.perf_counter())

        def body():
            br.start()
            time.sleep(0.02)
            st = _Q0.copy()
            st[0] = _HI[0] + math.radians(20)
            for i in range(6):
                mock.set_state(i, float(st[i]), 0.0, 0.0)
            time.sleep(0.04)
            running["v"] = False
            br.join(timeout=2.0)

        self._run_loop(rt, 0, body)
        self.assertTrue(es.triggers, "monitor fire did not reach es.trigger")
        self.assertIn("J1", es.triggers[0])
        self.assertTrue(drv.monitor_log)

    def test_post_start_attach_estop_and_teach_lock(self):
        """20261124-02 T2: main.py calls start() BEFORE attach_estop() and
        attach_teach_lock(). Bridge must dynamically read drv._estop and
        drv._teach_lock, and EStop.trigger() must snap hold_fade to 1.0."""
        from utils.estop import EStop
        rt, mock = _make_rt()
        drv = _FakeDriver()  # _estop=None, _teach_lock=None at start!
        running = {"v": True}
        owned_calls = []
        rt.set_owned_branch_cb(lambda now, dt: owned_calls.append(now))
        br = RtEventBridge(rt, drv, None, None,
                           running_getter=lambda: running["v"],
                           poll_s=0.0005)

        es = EStop(cfg={"backends": []}, log=lambda _m: None)
        es._rt_core = rt
        tl = types.SimpleNamespace(wants_arm=True, active=True)

        def body():
            br.start()
            time.sleep(0.015)
            # Post-start attach (same order as main.py)
            drv._estop = es
            time.sleep(0.03)
            self.assertGreater(len(es._ring), 5)
            self.assertGreaterEqual(es.path_len(), 1)

            # Simulate mid-fade e-stop trigger -> instant 1.0 fade snap
            rt.set_hold_fade(0.3)
            es.trigger("test_post_start")
            self.assertAlmostEqual(rt.hold_fade(), 1.0, places=9)
            time.sleep(0.025)
            self.assertGreater(len(owned_calls), 3)

            # Force finish + release estop, then post-start teach lock
            es.force_finish("test")
            c_rel = types.SimpleNamespace(
                _q_target=_Q0.copy(), _qd_target=np.zeros(6))
            es.release(c_rel)
            owned_before = len(owned_calls)
            drv._teach_lock = tl
            time.sleep(0.025)
            self.assertGreater(len(owned_calls), owned_before + 3)
            running["v"] = False
            br.join(timeout=2.0)

        self._run_loop(rt, 0, body)

    def test_stop_rt_strict_and_fade_no_kp_mutation(self):
        """20261124-02 T4/T5: fade uses set_hold_fade without mutating
        _mit_kp/_mit_kd or patching send_mit; stop_rt_strict refuses
        disconnect if RT thread stays alive."""
        from drivers.robot.grasp_driver import GraspDriver
        from utils import safe_exit

        rt, mock = _make_rt()
        arm = types.SimpleNamespace(_running=True)
        drv = GraspDriver.__new__(GraspDriver)
        drv._rt_core = rt
        drv._arm = arm
        drv._n = 6

        kp0 = np.full(6, 50.0)
        kd0 = np.full(6, 3.0)
        orig_send = lambda *a, **kw: None
        group = types.SimpleNamespace(
            _mit_kp=kp0.copy(), _mit_kd=kd0.copy(), send_mit=orig_send,
            _mm={f"j{i}": types.SimpleNamespace(
                get_state=lambda i=i: types.SimpleNamespace(pos=0.0))
                 for i in range(6)},
            _jcfgs=[types.SimpleNamespace(name=f"j{i}") for i in range(6)],
        )
        drv._arm_group = group

        disconnected = []
        arm.disconnect = lambda: disconnected.append(True)
        ctrl = types.SimpleNamespace(rebotarm=arm, _running=True)

        running = {"v": True}
        br = RtEventBridge(rt, drv, None, None,
                           running_getter=lambda: running["v"],
                           poll_s=0.001)
        host = threading.Thread(target=rt.run_loop, daemon=True)
        drv._rt_host = host
        drv._rt_bridge = br
        br.start()
        host.start()
        time.sleep(0.02)

        safe_exit._fade_and_disable(ctrl, drv, check_folded=False, es=None)
        np.testing.assert_array_equal(group._mit_kp, kp0)
        np.testing.assert_array_equal(group._mit_kd, kd0)
        self.assertIs(group.send_mit, orig_send)
        self.assertEqual(disconnected, [True])
        self.assertFalse(host.is_alive())
        self.assertFalse(br.is_alive())
        self.assertAlmostEqual(rt.hold_fade(), 1.0, places=9)

        # Alive-refusal UAF guard
        fake_rt = types.SimpleNamespace(
            stop_and_join=lambda: False,
            is_running=True,
            set_hold_fade=lambda f: fades.append(f),
        )
        fades = []
        drv2 = GraspDriver.__new__(GraspDriver)
        drv2._rt_core = fake_rt
        drv2._arm = types.SimpleNamespace(_running=True)
        drv2._rt_host = None
        drv2._rt_bridge = None
        with self.assertRaises(RuntimeError):
            drv2.stop_rt_strict()
        self.assertEqual(fades, [1.0])


if __name__ == "__main__":
    unittest.main()
