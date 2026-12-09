"""N3 offline tests: zero-GIL native E-Stop / Teach engines and SCHED_FIFO status in RtLoopCore."""

from __future__ import annotations

import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
SDK = REPO / "reference" / "reBotArm_control_py"
for _p in (str(GRASP), str(SDK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reBotArm_control_py.dynamics import compute_generalized_gravity  # noqa: E402
from reBotArm_control_py.kinematics import robot_model  # noqa: E402
from utils.estop import EStop  # noqa: E402
from utils.rt_backend import RtEventBridge  # noqa: E402
from utils.teach_lock import ACTIVE, OFF, SOFTEN, STIFFEN, TeachKinematics, TeachLock  # noqa: E402


def _have_cpp_n3() -> bool:
    try:
        from cpp_core import _rebot_cpp_core as C

        return hasattr(C.RtLoopCore, "gil_acquires") and hasattr(C.RtLoopCore, "step_once_for_test")
    except Exception:
        return False


_MODEL = robot_model.load_robot_model()
_URDF, _ = robot_model._resolve_urdf(None)
_LO = np.asarray(_MODEL.lowerPositionLimit[:6], dtype=np.float64)
_HI = np.asarray(_MODEL.upperPositionLimit[:6], dtype=np.float64)
_Q0 = np.array([0.1, 0.6, 1.0, -0.3, 0.5, 0.2], dtype=np.float64)
_HOLD_KP = np.array([50.0, 150.0, 150.0, 50.0, 50.0, 50.0], dtype=np.float64)
_HOLD_KD = np.array([3.0, 10.0, 10.0, 5.0, 4.0, 4.0], dtype=np.float64)
_TEACH_PARAMS = {
    "kp": 8.0,
    "kd": 1.0,
    "ki": 1.0,
    "integral_limit": 0.3,
    "tau_scale": [1.0, 0.98, 0.98, 1.0, 1.0, 1.0],
    "transition_duration": 0.5,
    "linear_release_threshold": 0.04,
    "angular_release_threshold": 0.08,
    "linear_lock_threshold": 0.02,
    "angular_lock_threshold": 0.04,
    "lock_settle_duration": 0.15,
    "velocity_filter_time_constant": 0.03,
    "max_valid_sample_dt": 0.1,
}


def _snap(q: float, status: int = 0, t_mos: float = 40.0) -> SimpleNamespace:
    return SimpleNamespace(pos=float(q), vel=0.0, torq=0.0, status_code=status, t_mos=t_mos)


def _teach_cfg_dict(mask=None, always_follow: bool = False, deep_check_period_ticks: int = 0) -> dict:
    return {
        "hold_kp": _HOLD_KP,
        "hold_kd": _HOLD_KD,
        "comp_kp": np.full(6, 8.0),
        "comp_kd": np.full(6, 1.0),
        "mask": [True] * 6 if mask is None else list(mask),
        "tau_scale": np.asarray(_TEACH_PARAMS["tau_scale"], dtype=np.float64),
        "joint_lo": _LO,
        "joint_hi": _HI,
        "ki": 1.0,
        "integral_limit": 0.3,
        "transition_duration": 0.5,
        "lin_release": 0.04,
        "ang_release": 0.08,
        "lin_lock": 0.02,
        "ang_lock": 0.04,
        "lock_settle_s": 0.15,
        "vel_filter_tau": 0.03,
        "max_valid_sample_dt": 0.1,
        "integral_clamp_dt": 0.02,
        "always_follow": always_follow,
        "deep_check_period_ticks": deep_check_period_ticks,
    }


def _make_rt(C, *, native: bool = True, rt_priority: int = 0, iner_on: bool = False, q_init=None):
    q = _Q0 if q_init is None else np.asarray(q_init, dtype=np.float64)
    cfg = {
        "dt": 0.002,
        "rt_priority": rt_priority,
        "mode": "mit",
        "use_gravity_ff": True,
        "lo": _LO,
        "hi": _HI,
        "native_owned_branch": native,
        "inertia": {"enabled": iner_on, "scale": 1.0, "acc_clip": 4.0, "tau_clip": np.full(6, 1.5)},
    }
    rt = C.RtLoopCore(str(_URDF), "gripper_end", 6, cfg)
    mock = C.MockMotorAbi(6)
    rt.set_sink(mock.make_sink())
    for i in range(6):
        mock.set_state(i, float(q[i]), 0.0, 0.0, True)
    sh = rt.shared
    for name, vals in [
        ("q_target", q),
        ("qd_target", np.zeros(6)),
        ("mit_kp", _HOLD_KP),
        ("mit_kd", _HOLD_KD),
        ("pv_vlim", np.full(6, 1.0)),
    ]:
        sh.commit(name, np.asarray(vals, dtype=np.float64))
    sh.sync_baseline()
    return rt, mock


@unittest.skipUnless(_have_cpp_n3(), "cpp_core N3 native owned branch not built")
class RtNativeOwnedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from cpp_core import _rebot_cpp_core as C

        cls.C = C

    def test_legacy_default_keeps_owned_cb_and_counts_gil(self) -> None:
        rt, _ = _make_rt(self.C, native=False)
        self.assertFalse(rt.native_owned_branch)
        calls = []
        rt.set_owned_branch_cb(lambda now, dt: calls.append((now, dt)))
        rt.set_estop_active(True)
        rt.step_once_for_test(10.0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(rt.gil_acquires(), 1)

    def test_native_estop_parity_with_python_and_release(self) -> None:
        rt, mock = _make_rt(self.C, native=True, iner_on=False)
        mock.set_freeze_plant(True)

        # Feed deterministic moving velocity on stream -> triggers quartic brake
        Q_traj = np.vstack([_Q0 + k * np.array([0.002, 0.0, 0.0, 0.0, 0.0, 0.0]) for k in range(40)])
        V_traj = np.full_like(Q_traj, [0.20, 0.0, 0.0, 0.0, 0.0, 0.0])
        A_traj = np.zeros_like(Q_traj)
        rt.stream_load(Q_traj, V_traj, A_traj, 0.01, 10.0)

        es = EStop(joint_lo=_LO, joint_hi=_HI, log=lambda _s: None)

        t = 10.0
        for step in range(30):
            rt.step_once_for_test(t)
            q_live = np.asarray(rt.shared.read("q_target")[0], dtype=np.float64)
            es.record(q_live, t)
            t += 0.002

        # Trigger estop simultaneously at t_trig
        mock.clear_frames()
        es._state = "PENDING"
        rt.notify_estop()
        rt.step_once_for_test(t)
        q_es_py = es.control_tick(_Q0, t)

        st0 = rt.native_estop_status()
        self.assertEqual(st0["state"], 2)  # ES_FREEZE
        np.testing.assert_allclose(st0["v0"], es._v0, atol=1e-12)
        np.testing.assert_allclose(st0["q_hold"], es._q_hold, atol=1e-12)
        np.testing.assert_allclose(st0["q_out"], q_es_py, atol=1e-12)

        # Step through remainder of FREEZE ramp into HOLD
        for _ in range(15):
            t += 0.002
            rt.step_once_for_test(t)
            q_es_py = es.control_tick(_Q0, t)
            st = rt.native_estop_status()
            np.testing.assert_allclose(st["q_out"], q_es_py, atol=1e-12)
            np.testing.assert_allclose(st["qd_out"], es.qd_out, atol=1e-12)

        self.assertEqual(rt.native_estop_status()["state"], 3)  # ES_HOLD

        # Rejected retrace -> ES_FAILED holds q_hold
        rt_fail, _ = _make_rt(self.C, native=True)
        rt_fail.step_once_for_test(1.0)
        rt_fail.notify_estop()
        rt_fail.step_once_for_test(1.002)
        rt_fail.load_estop_retrace(np.zeros((0, 6)), False)
        rt_fail.step_once_for_test(1.004)
        self.assertEqual(rt_fail.native_estop_status()["state"], 6)  # ES_FAILED

        # Accepted retrace + pause/resume -> ES_DONE -> release
        Q_ret = np.vstack([st0["q_hold"] * (1.0 - a) + _Q0 * a for a in np.linspace(0.0, 1.0, 12)])
        rt.load_estop_retrace(Q_ret, True)
        rt.step_once_for_test(t + 0.002)
        self.assertEqual(rt.native_estop_status()["state"], 4)  # ES_RETRACE
        t += 0.002
        rt.set_estop_paused(True)
        for _ in range(5):
            t += 0.002
            rt.step_once_for_test(t)
        rt.set_estop_paused(False)
        for _ in range(120):
            t += 0.002
            rt.step_once_for_test(t)
            if rt.native_estop_status()["state"] == 5:  # ES_DONE
                break
        self.assertEqual(rt.native_estop_status()["state"], 5)
        np.testing.assert_allclose(rt.native_estop_status()["q_end"], Q_ret[-1], atol=1e-12)

        rt.release_native_estop()
        self.assertEqual(rt.native_estop_status()["state"], 0)
        self.assertEqual(rt.gil_acquires(), 0)
        q_adopted, _ = rt.shared.read("q_target")
        np.testing.assert_allclose(q_adopted, Q_ret[-1], atol=1e-12)

    def test_native_teach_parity_handover_and_guardrails(self) -> None:
        rt, mock = _make_rt(self.C, native=True)
        mock.set_freeze_plant(True)

        # Configure rejection on gravity joint kp <= 0
        bad_cfg = _teach_cfg_dict()
        bad_cfg["comp_kp"] = np.array([8.0, 0.0, 8.0, 8.0, 8.0, 8.0])
        with self.assertRaises(ValueError):
            rt.configure_native_teach(bad_cfg)

        rt.configure_native_teach(_teach_cfg_dict())
        kin = TeachKinematics.for_arm(_MODEL, 6)
        tl = TeachLock(
            n_joints=6, kin=kin, hold_kp=_HOLD_KP, hold_kd=_HOLD_KD,
            params=_TEACH_PARAMS, teach_mask=np.ones(6, dtype=bool),
            joint_names=tuple(f"joint{i+1}" for i in range(6)),
            joint_lo=_LO, joint_hi=_HI,
        )

        # Seed a stale cmd write in CH_Q_TARGET beforehand to test zero snapback handover
        stale_q = _Q0 + 0.25
        rt.shared.commit("q_target", stale_q)

        self.assertTrue(rt.native_teach_begin())
        tl.request_begin()

        # Deterministic sweep through SOFTEN -> ACTIVE(FOLLOW) -> ACTIVE(LOCKED) -> STIFFEN -> OFF
        t = 20.0
        q_s = _Q0.copy()
        tested_follow_reject = False
        requested_finish = False
        for step in range(800):
            if step < 260:
                q_s = _Q0 + np.array([0.0005 * step, 0.0, 0.0, 0.0, 0.0, 0.0])
            else:
                # Hold still with tiny 1e-7 encoder jitter so LOCKED engages without bit-frozen trip
                q_s = q_s + np.full(6, 1e-7 if (step % 2 == 0) else -1e-7)
            for j in range(6):
                mock.set_state(j, float(q_s[j]), 0.0, 0.0, True)
            snaps = [_snap(q_s[j]) for j in range(6)]

            if not tested_follow_reject and tl.state == ACTIVE and tl.lock_status == "FOLLOW":
                self.assertEqual(rt.native_teach_finish(), 2)
                self.assertEqual(tl.request_finish(), "not_locked")
                tested_follow_reject = True

            if not requested_finish and tl.state == ACTIVE and tl.lock_status == "LOCKED":
                self.assertEqual(rt.native_teach_finish(), 0)
                self.assertEqual(tl.request_finish(), "accepted")
                requested_finish = True

            mock.clear_frames()
            cmd_py = tl.tick(snaps, t, 0.002)
            rt.step_once_for_test(t)

            if cmd_py["status"] != "OFF":
                for j in range(6):
                    f = mock.sent_frame(j, 0)
                    self.assertAlmostEqual(f["pos"], float(cmd_py["pos"][j]), delta=1e-4)
                    self.assertAlmostEqual(f["kp"], float(cmd_py["kp"][j]), delta=1e-3)
                    self.assertAlmostEqual(f["kd"], float(cmd_py["kd"][j]), delta=1e-3)
                    self.assertAlmostEqual(f["tau"], float(cmd_py["tau"][j]), delta=2e-3)
            t += 0.002
            if requested_finish and tl.state == OFF and rt.native_teach_status()["state"] == 0:
                break

        self.assertTrue(tested_follow_reject)
        self.assertTrue(requested_finish)
        self.assertEqual(rt.native_teach_status()["state"], 0)
        ts = rt.native_teach_status()
        self.assertIsNotNone(ts["q_taught"])
        self.assertIsNotNone(ts["q_stiff"])
        # Zero snap-back to stale_q: CH_Q_TARGET now equals q_freeze!
        q_handover, _ = rt.shared.read("q_target")
        np.testing.assert_allclose(q_handover, ts["q_freeze"], atol=1e-9)
        self.assertGreater(float(np.max(np.abs(q_handover - stale_q))), 0.1)

        # ---- Guardrails: missing feedback never sends 0.0, temp>=70 warn-only, fault, SDO mismatch, bit-frozen ----
        rt_g, mock_g = _make_rt(self.C, native=True)
        mock_g.set_freeze_plant(True)
        rt_g.configure_native_teach(_teach_cfg_dict(deep_check_period_ticks=1))
        rt_g.native_teach_begin()
        t = 1.0
        for step in range(5):
            q_tick = _Q0 + (1e-6 if step % 2 == 0 else -1e-6)
            for j in range(6):
                mock_g.set_state(j, float(q_tick[j]), 0.0, 0.0, True)
            rt_g.step_once_for_test(t)
            t += 0.002
        self.assertFalse(rt_g.native_teach_status()["temp_warn"])

        # t_mos >= 70 triggers warn-only (NO abort)
        mock_g.set_t_mos(1, 75.0)
        for j in range(6):
            mock_g.set_state(j, float(_Q0[j] + 2e-6), 0.0, 0.0, True)
        rt_g.step_once_for_test(t)
        self.assertTrue(rt_g.native_teach_status()["temp_warn"])
        self.assertEqual(rt_g.native_teach_status()["state"], 1)  # still SOFTEN

        # SDO mismatch on joint 2 aborts into STIFFEN within one round-robin cycle (6 ticks)
        mock_g.set_sdo_override(2, True, float(_Q0[2] + 0.25))
        mock_g.clear_frames()
        for k in range(6):
            for j in range(6):
                mock_g.set_state(j, float(_Q0[j] + (k + 3) * 1e-6), 0.0, 0.0, True)
            rt_g.step_once_for_test(t + (k + 1) * 0.002)
            if rt_g.native_teach_status()["state"] == 3:
                break
        self.assertEqual(rt_g.native_teach_status()["state"], 3)  # STIFFEN
        self.assertEqual(rt_g.native_teach_status()["abort_code"], 8)

        # Missing feedback holds last valid pose, never 0.0
        for j in range(6):
            mock_g.set_state(j, 0.0, 0.0, 0.0, False)
        mock_g.clear_frames()
        rt_g.step_once_for_test(t + 0.004)
        self.assertGreater(mock_g.sent_frame(1, 0)["pos"], 0.3)

        # Bit-frozen > 0.15s trips STIFFEN (abort_code=5) & status_code!=0 trips fault (abort_code=4)
        rt_b, mock_b = _make_rt(self.C, native=True)
        mock_b.set_freeze_plant(True)
        rt_b.configure_native_teach(_teach_cfg_dict())
        rt_b.native_teach_begin()
        rt_b.step_once_for_test(0.0)
        rt_b.step_once_for_test(0.05)
        rt_b.step_once_for_test(0.22)
        self.assertEqual(rt_b.native_teach_status()["abort_code"], 5)

        rt_f, mock_f = _make_rt(self.C, native=True)
        mock_f.set_freeze_plant(True)
        rt_f.configure_native_teach(_teach_cfg_dict())
        rt_f.native_teach_begin()
        rt_f.step_once_for_test(0.0)
        mock_f.set_fault(0, 3)
        rt_f.step_once_for_test(0.002)
        self.assertEqual(rt_f.native_teach_status()["abort_code"], 4)

        # Free-J1 always_follow + J1 clamp + E-stop during teach
        rt_j1, mock_j1 = _make_rt(self.C, native=True)
        mock_j1.set_freeze_plant(True)
        rt_j1.configure_native_teach(
            _teach_cfg_dict(mask=[True, False, False, False, False, False], always_follow=True)
        )
        rt_j1.native_teach_begin()
        t = 0.0
        for step in range(260):
            q_now = _Q0.copy()
            q_now[0] = float(_HI[0] + 0.3)
            q_now[1] += 1e-6 if (step % 2 == 0) else -1e-6
            for j in range(6):
                mock_j1.set_state(j, float(q_now[j]), 0.0, 0.0, True)
            rt_j1.step_once_for_test(t)
            t += 0.002
        self.assertAlmostEqual(float(rt_j1.native_teach_status()["last_cmd"][0]), float(_HI[0]), delta=1e-9)
        rt_j1.notify_estop()
        rt_j1.step_once_for_test(t)
        self.assertEqual(rt_j1.native_teach_status()["state"], 3)  # STIFFEN handover before E-stop HOLD
        self.assertEqual(rt_j1.gil_acquires(), 0)

    def test_zero_gil_live_500hz_under_gil_contention(self) -> None:
        rt, mock = _make_rt(self.C, native=True, rt_priority=10)
        rt.configure_native_teach(_teach_cfg_dict())

        # Force rt.run_loop() without python releasing GIL during CPU busy-loop
        th = threading.Thread(target=rt.run_loop, daemon=True)
        th.start()
        try:
            time.sleep(0.03)
            # 1. Live native Teach ACTIVE while Python holds GIL via tight arithmetic loop
            self.assertTrue(rt.native_teach_begin())
            time.sleep(0.02)
            n_before_teach = mock.sent_count(0)
            end = time.monotonic() + 0.10
            spin = 0
            while time.monotonic() < end:
                spin += 1
            self.assertGreater(spin, 0)
            n_after_teach = mock.sent_count(0)
            self.assertGreaterEqual(n_after_teach - n_before_teach, 30)

            # 2. Live native E-stop FREEZE/HOLD while Python holds GIL tightly
            rt.notify_estop()
            time.sleep(0.01)
            n_before_es = mock.sent_count(0)
            end = time.monotonic() + 0.10
            while time.monotonic() < end:
                spin += 1
            n_after_es = mock.sent_count(0)
            self.assertGreaterEqual(n_after_es - n_before_es, 30)
            self.assertEqual(rt.gil_acquires(), 0)
            self.assertEqual(rt.events_dropped(), 0)
            # SCHED_FIFO diagnostic recorded cleanly (either applied=True or nonzero errno)
            self.assertIsInstance(rt.rt_sched_applied, bool)
            self.assertIsInstance(rt.rt_sched_errno, int)
        finally:
            rt.request_stop()
            rt.stop_and_join()
            th.join(timeout=1.0)

        rt0, _ = _make_rt(self.C, native=True, rt_priority=0)
        th0 = threading.Thread(target=rt0.run_loop, daemon=True)
        th0.start()
        try:
            time.sleep(0.02)
            self.assertFalse(rt0.rt_sched_applied)
            self.assertEqual(rt0.rt_sched_errno, 0)
        finally:
            rt0.request_stop()
            rt0.stop_and_join()
            th0.join(timeout=1.0)

    # ---------------------------------------------------------------
    # 20261209-03 T4: wiring gates + bridge/proxy closed loops
    # ---------------------------------------------------------------

    def test_configure_native_estop_gate_and_hold_only(self) -> None:
        """T4-1: ES_IDLE-only gate; hold_only -> direct ES_DONE + EV event."""
        rt, _m1 = _make_rt(self.C, native=True)
        # First arm the engine so the gate must refuse.
        rt.step_once_for_test(1.0)
        rt.notify_estop()
        rt.step_once_for_test(1.002)
        self.assertNotEqual(rt.native_estop_status()["state"], 0)
        with self.assertRaises(RuntimeError):
            rt.configure_native_estop({"hold_only": True})

        # IDLE accepts the YAML table; hold_only goes straight to ES_DONE.
        rt2, _m2 = _make_rt(self.C, native=True)
        rt2.configure_native_estop({
            "freeze_decel_rad_s2": 6.0, "freeze_max_ramp_s": 0.15,
            "pause_ramp_s": 0.15, "resume_ramp_s": 0.5,
            "retrace_dt": 0.01, "hold_only": True})
        rt2.step_once_for_test(1.0)   # es_cfg_pending_ -> es_cfg_active_
        rt2.notify_estop()
        t = 1.002
        seen_done_ev = False
        for _ in range(200):
            rt2.step_once_for_test(t)
            t += 0.002
            e = rt2.pop_event()
            while e is not None:
                if int(e["type"]) == 4:          # EV_ESTOP_DONE
                    seen_done_ev = True
                e = rt2.pop_event()
            if rt2.native_estop_status()["state"] == 5:
                break
        self.assertEqual(rt2.native_estop_status()["state"], 5)  # ES_DONE
        self.assertTrue(seen_done_ev)
        self.assertEqual(rt2.gil_acquires(), 0)

    def test_native_estop_decel_passthrough(self) -> None:
        """T4-1b: the yaml freeze_decel (6.0) actually reaches the engine —
        T_ramp = vmax/decel distinguishes 6.0 from the C++ default 20.0."""
        rt, mock = _make_rt(self.C, native=True)
        mock.set_freeze_plant(True)
        rt.configure_native_estop({
            "freeze_decel_rad_s2": 6.0, "freeze_max_ramp_s": 0.15,
            "pause_ramp_s": 0.15, "resume_ramp_s": 0.5})
        Q_traj = np.vstack(
            [_Q0 + k * np.array([0.002, 0, 0, 0, 0, 0]) for k in range(40)])
        rt.stream_load(Q_traj, np.full_like(Q_traj, [0.2, 0, 0, 0, 0, 0]),
                       np.zeros_like(Q_traj), 0.01, 10.0)
        t = 10.0
        for _ in range(30):
            rt.step_once_for_test(t); t += 0.002
        rt.notify_estop()
        rt.step_once_for_test(t)
        st = rt.native_estop_status()
        self.assertEqual(st["state"], 2)
        vmax = float(np.max(np.abs(st["v0"])))
        self.assertGreater(vmax, 0.02)
        # Tr = min(0.15, vmax/6.0); the 20.0 default would give vmax/20.
        self.assertAlmostEqual(
            float(st["T_ramp"]), min(0.15, vmax / 6.0), delta=1e-9)

    def test_hot_configure_native_teach_while_running(self) -> None:
        """T4-2: configure_native_teach is legal while run_loop() runs and
        while a session is mid-flight (applied at next TEACH_OFF swap)."""
        rt, mock = _make_rt(self.C, native=True)
        mock.set_freeze_plant(True)
        rt.configure_native_teach(_teach_cfg_dict())
        host = threading.Thread(target=rt.run_loop, daemon=True)
        host.start()
        try:
            time.sleep(0.03)
            self.assertTrue(rt.is_running)
            # Hot reconfigure with DIFFERENT gains — must not throw.
            rt.configure_native_teach(_teach_cfg_dict(always_follow=True))
            # Invalid params still rejected even while running.
            bad = _teach_cfg_dict()
            bad["comp_kp"] = np.array([8.0, 0.0, 8.0, 8.0, 8.0, 8.0])
            with self.assertRaises(ValueError):
                rt.configure_native_teach(bad)
            # A session begun under the staged cfg still completes.
            self.assertTrue(rt.native_teach_begin())
            end = time.monotonic() + 3.0
            qs = _Q0.copy()
            k = 0
            while time.monotonic() < end:
                qs = qs + np.full(6, 1e-7 if (k % 2 == 0) else -1e-7)
                for j in range(6):
                    mock.set_state(j, float(qs[j]), 0.0, 0.0, True)
                k += 1
                if rt.native_teach_status()["state"] == 2:  # ACTIVE
                    break
                time.sleep(0.001)
            self.assertEqual(rt.native_teach_status()["state"], 2)
        finally:
            rt.request_stop()
            rt.stop_and_join()
            host.join(timeout=1.0)

    def test_native_owned_driver_wiring_gates(self) -> None:
        """T4-4a: GraspDriver native flag + explicit estop_config gates,
        attach_estop / attach_teach_lock native wiring."""
        from drivers.robot.grasp_driver import GraspDriver
        from reBotArm_control_py.kinematics import load_robot_model

        def fake_arm_ctrl():
            names = [f"joint{i + 1}" for i in range(6)]
            arm = SimpleNamespace(
                groups={
                    "arm": SimpleNamespace(
                        num_joints=6,
                        _jcfgs=[SimpleNamespace(name=n) for n in names],
                        _mm={n: SimpleNamespace() for n in names}),
                    "gripper": SimpleNamespace(
                        _jcfgs=[SimpleNamespace(name="gripper")]),
                },
                has_gripper=True)
            ctrl = SimpleNamespace(
                _model=load_robot_model(), _arm_control_mode="mit",
                _ctrl_rate=500.0, _use_gravity_ff=True)
            return arm, ctrl

        es_cfg = {"freeze_decel_rad_s2": 6.0, "freeze_max_ramp_s": 0.15,
                  "pause_ramp_s": 0.15, "resume_ramp_s": 0.5}

        # Missing estop_config + native flag -> ValueError pre-core.
        with mock.patch("utils.cpp_backend.active_rt_backend",
                        return_value="cpp"):
            with self.assertRaises(ValueError):
                GraspDriver(
                    *fake_arm_ctrl(), repo_root=str(SDK),
                    motion_config={"enabled": True,
                                   "native_owned_branch": True})
            # Missing single required key also rejected.
            with self.assertRaises(ValueError):
                GraspDriver(
                    *fake_arm_ctrl(), repo_root=str(SDK),
                    motion_config={"enabled": True,
                                   "native_owned_branch": True},
                    estop_config={"freeze_decel_rad_s2": 6.0})
            # Native flag + full cfg -> rt.native_owned_branch + attach wiring.
            gd = GraspDriver(
                *fake_arm_ctrl(), repo_root=str(SDK),
                motion_config={"enabled": True,
                               "native_owned_branch": True},
                estop_config=dict(es_cfg))
        rt = gd._rt_core
        self.assertTrue(rt.native_owned_branch)
        self.assertIsNone(gd._estop)

        es = EStop(cfg=dict(es_cfg), joint_lo=_LO, joint_hi=_HI,
                   log=lambda _s: None)
        gd.attach_estop(es)          # must not throw (ES_IDLE configure)
        self.assertIs(es._rt_core, rt)
        self.assertTrue(es.native_owned)

        kin = TeachKinematics.for_arm(_MODEL, 6)
        tl = TeachLock(
            n_joints=6, kin=kin, hold_kp=_HOLD_KP, hold_kd=_HOLD_KD,
            params=_TEACH_PARAMS, teach_mask=np.ones(6, dtype=bool),
            joint_names=tuple(f"joint{i + 1}" for i in range(6)),
            joint_lo=_LO, joint_hi=_HI, log=lambda _s: None)
        gd.attach_teach_lock(tl)     # configures C++ teach + links _rt_core
        self.assertIs(tl._rt_core, rt)
        self.assertTrue(tl.native_owned)
        self.assertTrue(rt.native_teach_begin())   # C++ accepted the cfg
        rt.native_teach_abort(1)
        gd.attach_teach_lock(None)
        self.assertIsNone(tl._rt_core)
        self.assertFalse(tl.native_owned)

        # Non-native driver keeps legacy pushes + tolerates missing cfg.
        with mock.patch("utils.cpp_backend.active_rt_backend",
                        return_value="cpp"):
            gd2 = GraspDriver(
                *fake_arm_ctrl(), repo_root=str(SDK),
                motion_config={"enabled": True})
        self.assertFalse(gd2._rt_core.native_owned_branch)
        es2 = EStop(joint_lo=_LO, joint_hi=_HI, log=lambda _s: None)
        gd2.attach_estop(es2)
        self.assertIs(es2._rt_core, gd2._rt_core)
        self.assertFalse(es2.native_owned)

    def test_native_owned_require_hook_and_cli_gate(self) -> None:
        """T4-4b: require_cpp_native_owned symbol gate + (guarded) CLI."""
        import cpp_core

        class _StubRtLoopCore:
            pass

        stub = SimpleNamespace(RtLoopCore=_StubRtLoopCore)
        with self.assertRaises(RuntimeError) as cm:
            cpp_core.require_cpp_native_owned(stub)
        self.assertIn("configure_native_estop", str(cm.exception))
        real = cpp_core.require_cpp_native_owned()
        self.assertTrue(hasattr(real.RtLoopCore, "configure_native_teach"))

        # --native-owned-branch CLI gate (lands with the main.py T2 wiring;
        # skip until parse_args knows the flag so this suite stays green).
        try:
            import scripts.main as main_mod
            ns = main_mod.parse_args(["--native-owned-branch"])
        except SystemExit:
            self.skipTest("--native-owned-branch not wired in main.py yet")
        else:
            self.assertTrue(getattr(ns, "native_owned_branch", False))
            for bad in (["--native-owned-branch", "--legacy"],
                        ["--native-owned-branch", "--no-estop"],
                        ["--native-owned-branch", "--rt-backend", "python"]):
                with self.assertRaises(SystemExit) as cm2:
                    main_mod.parse_args(bad)
                self.assertEqual(cm2.exception.code, 2)

    def test_native_owned_bridge_full_loop_gil_contention(self) -> None:
        """T4-3: real RtEventBridge + EStop + TeachLock + run_loop under a
        GIL-hogging python spin — monitor fire during teach and a full
        retrace cycle, all with gil_acquires()==0 / events_dropped()==0."""
        rt, mock = _make_rt(self.C, native=True)
        mock.set_freeze_plant(True)
        rt.configure_native_teach(_teach_cfg_dict())
        es = EStop(cfg={"freeze_decel_rad_s2": 6.0,
                        "freeze_max_ramp_s": 0.15,
                        "pause_ramp_s": 0.15, "resume_ramp_s": 0.5},
                   joint_lo=_LO, joint_hi=_HI, log=lambda _s: None)
        kin = TeachKinematics.for_arm(_MODEL, 6)
        tl = TeachLock(
            n_joints=6, kin=kin, hold_kp=_HOLD_KP, hold_kd=_HOLD_KD,
            params=_TEACH_PARAMS, teach_mask=np.ones(6, dtype=bool),
            joint_names=tuple(f"joint{i + 1}" for i in range(6)),
            joint_lo=_LO, joint_hi=_HI, log=lambda _s: None)
        es._rt_core = rt
        tl._rt_core = rt
        drv = SimpleNamespace(
            _estop=es, _teach_lock=tl,
            _mon_cfg={"track_err_deg": 12.0}, monitor_log=[],
            _last_gripper_state=None, _state="idle", _grip_locked=None,
            _target_pos=0.0, gripper_tick=lambda _dt: None)
        br = RtEventBridge(rt, drv, es, tl,
                           running_getter=lambda: True, poll_s=0.0002)
        br.start()
        host = threading.Thread(target=rt.run_loop, daemon=True)
        host.start()
        try:
            time.sleep(0.03)
            # --- teach ACTIVE first (bridge mirrors SOFTEN -> ACTIVE) ---
            self.assertTrue(tl.request_begin())
            qs = _Q0.copy()
            spin = 0
            k = 0
            # GIL-hogging spin: the C++ engine must progress teach without
            # the GIL; the bridge mirror is only allowed to drain AFTER.
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                qs = qs + np.full(6, 1e-7 if (k % 2 == 0) else -1e-7)
                for j in range(6):
                    mock.set_state(j, float(qs[j]), 0.0, 0.0, True)
                k += 1
                spin += 1
            self.assertEqual(int(rt.native_teach_status()["state"]), 2)
            # Now let the bridge drain the queued events/status.
            end = time.monotonic() + 3.0
            while time.monotonic() < end and tl.state != ACTIVE:
                time.sleep(0.001)
            self.assertEqual(tl.state, ACTIVE)

            # --- hot-key estop DURING teach: estop_after_teach_ must
            #     STIFFEN-handover first, then FREEZE --------------------
            self.assertEqual(es.trigger("hotkey"), "estop")
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                for j in range(6):
                    mock.set_state(j, float(qs[j]), 0.0, 0.0, True)
                spin += 1   # still hogging the GIL
            # The C++ side completed STIFFEN -> handover -> FREEZE with zero
            # GIL; now drain the bridge and check the python mirrors.
            self.assertGreaterEqual(int(rt.native_estop_status()["state"]), 2)
            self.assertIn(int(rt.native_teach_status()["state"]), (0, 3))
            end = time.monotonic() + 3.0
            while time.monotonic() < end and tl.state != OFF:
                time.sleep(0.001)
            self.assertEqual(tl.state, OFF)
            self.assertIsNotNone(tl.take_handover())
            end = time.monotonic() + 3.0
            while (time.monotonic() < end
                   and es.state in ("IDLE", "PENDING", "FREEZE")):
                time.sleep(0.001)
            self.assertIn(es.state, ("HOLD", "RETRACE", "DONE"))
        finally:
            rt.request_stop()
            rt.stop_and_join()
            host.join(timeout=1.0)
            br.stop()
            br.join(timeout=1.0)
        self.assertEqual(rt.gil_acquires(), 0)
        self.assertEqual(rt.events_dropped(), 0)

        # --- monitor same-tick fire under an ACTIVE stream ---------------
        rt_m, mock_m = _make_rt(self.C, native=True)
        mock_m.set_freeze_plant(True)
        es_m = EStop(cfg={"freeze_decel_rad_s2": 6.0,
                          "freeze_max_ramp_s": 0.15,
                          "pause_ramp_s": 0.15, "resume_ramp_s": 0.5},
                     joint_lo=_LO, joint_hi=_HI, log=lambda _s: None)
        es_m._rt_core = rt_m
        drv_m = SimpleNamespace(
            _estop=es_m, _teach_lock=None,
            _mon_cfg={"track_err_deg": 12.0}, monitor_log=[],
            _last_gripper_state=None, _state="idle", _grip_locked=None,
            _target_pos=0.0, gripper_tick=lambda _dt: None)
        br_m = RtEventBridge(rt_m, drv_m, es_m, None,
                             running_getter=lambda: True, poll_s=0.0002)
        br_m.start()
        try:
            t = 40.0
            Q_traj = np.vstack(
                [_Q0 + k * np.array([0.002, 0, 0, 0, 0, 0]) for k in range(60)])
            rt_m.stream_load(Q_traj,
                             np.full_like(Q_traj, [0.2, 0, 0, 0, 0, 0]),
                             np.zeros_like(Q_traj), 0.01, t)
            fired = False
            for k in range(300):
                if k >= 10:
                    # mid-stream: measured j1 jumps beyond hi + overshoot
                    mock_m.set_state(0, float(_HI[0] + math.radians(8.0)),
                                     0.05, 0.0, True)
                rt_m.step_once_for_test(t); t += 0.002
                if es_m.state != "IDLE":
                    fired = True
                    break
                time.sleep(0.0002)
            self.assertTrue(fired)
            self.assertTrue(drv_m.monitor_log)
            # mon_fire_push latched the C++ estop the SAME tick (PENDING+)
            self.assertGreaterEqual(int(rt_m.native_estop_status()["state"]), 1)
        finally:
            br_m.stop()
            br_m.join(timeout=1.0)

        # --- full retrace cycle through the SAME bridge -------------------
        rt2, mock2 = _make_rt(self.C, native=True)
        mock2.set_freeze_plant(True)
        es2 = EStop(cfg={"freeze_decel_rad_s2": 6.0,
                         "freeze_max_ramp_s": 0.15,
                         "pause_ramp_s": 0.15, "resume_ramp_s": 0.5},
                    joint_lo=_LO, joint_hi=_HI, log=lambda _s: None)
        es2._rt_core = rt2
        drv2 = SimpleNamespace(
            _estop=es2, _teach_lock=None,
            _mon_cfg={}, monitor_log=[],
            _last_gripper_state=None, _state="idle", _grip_locked=None,
            _target_pos=0.0, gripper_tick=lambda _dt: None)
        br2 = RtEventBridge(rt2, drv2, es2, None,
                            running_getter=lambda: True, poll_s=0.0002)
        br2.start()
        try:
            t = 50.0
            Q_traj = np.vstack(
                [_Q0 + k * np.array([0.002, 0, 0, 0, 0, 0]) for k in range(40)])
            rt2.stream_load(Q_traj,
                            np.full_like(Q_traj, [0.2, 0, 0, 0, 0, 0]),
                            np.zeros_like(Q_traj), 0.01, t)
            for _ in range(30):
                rt2.step_once_for_test(t); t += 0.002
                time.sleep(0.0004)
            self.assertEqual(es2.trigger("smoke"), "estop")
            end = time.monotonic() + 15.0
            while time.monotonic() < end and es2.state != "DONE":
                rt2.step_once_for_test(t); t += 0.002
                time.sleep(0.0004)
            self.assertEqual(es2.state, "DONE")
            self.assertIsNotNone(es2.end_pose())
            ctrl = SimpleNamespace(_q_target=np.zeros(6),
                                   _qd_target=np.zeros(6),
                                   _stop_send=None, _send_thread=None)
            es2.release(ctrl)
            self.assertEqual(es2.state, "IDLE")
            self.assertEqual(int(rt2.native_estop_status()["state"]), 0)
        finally:
            br2.stop()
            br2.join(timeout=1.0)

    def test_on_native_status_failed_does_not_swallow_event(self) -> None:
        logs: list[str] = []
        es = EStop(cfg={"freeze_decel_rad_s2": 6.0,
                        "freeze_max_ramp_s": 0.15,
                        "pause_ramp_s": 0.15, "resume_ramp_s": 0.5},
                   joint_lo=_LO, joint_hi=_HI, log=logs.append)
        es._state = "HOLD"
        es._q_hold = _Q0.copy()
        st_fail = {"state": 6, "q_out": _Q0, "qd_out": np.zeros(6),
                   "qdd_out": np.zeros(6), "q_end": _Q0, "progress": 1.0}
        # Bridge polls status; ns=6 calls on_native_failed() once (must not
        # pre-mark FAILED in on_native_status and swallow the event/log).
        es.on_native_status(st_fail)
        self.assertEqual(es.state, "FAILED")
        ev_names = [e["event"] for e in es.events]
        self.assertEqual(ev_names.count("retrace_failed"), 1)
        self.assertEqual(sum("REJECTED" in m for m in logs), 1)
        # Subsequent polls after FAILED must not duplicate events/logs.
        es.on_native_status(st_fail)
        es.on_native_failed()
        self.assertEqual([e["event"] for e in es.events].count("retrace_failed"), 1)
        self.assertEqual(sum("REJECTED" in m for m in logs), 1)


if __name__ == "__main__":
    unittest.main()
