"""Offline contract tests for the native teleop target-stream core."""
from __future__ import annotations

import json
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(DEVARM))

from cpp_core import _rebot_cpp_core as C  # noqa: E402
from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame  # noqa: E402
from utils.rs_kinematics.model import resolve_urdf  # noqa: E402
from utils.teleop_bridge import (  # noqa: E402
    JointMapCalibration,
    TeleopSafetyBridge,
    parse_teleop_config,
)
from utils.teleop_native import (  # noqa: E402
    NativeTeleopController,
    build_flat_teleop_config,
    validate_native_teleop_config,
)


def make_flat_config():
    cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text())
    tc = parse_teleop_config(cfg["teleop"])
    mp = DEVARM / "config" / "calibration" / "teleop" / "leader_102_map.json"
    jm = JointMapCalibration(json.loads(mp.read_text()))
    lo = np.array([-2.9, 0.0, 0.0, -2.9, -1.9, -2.9], dtype=np.float64)
    hi = np.array([2.9, math.pi, math.pi, 2.9, 1.9, 2.9], dtype=np.float64)
    cbox = (cfg.get("scene_3d") or {}).get("camera_box_tcp") or {}
    jerk = cfg["robot"]["motion_limits"]["max_joint_jerk_rad_s3"]
    acc = [tc.max_joint_acc_arm] * 3 + [tc.max_joint_acc_wrist] * 3
    if tc.gripper_open_max_rad is None:
        tc.gripper_open_max_rad = float(jm.joints[6]["follower_limit_rad"][1])
    flat = build_flat_teleop_config(
        tc=tc, joint_map_entries=jm.joints, joint_lo=lo, joint_hi=hi,
        max_joint_vel=tc.max_joint_vel, max_joint_acc=acc, max_joint_jerk=jerk,
        T_hand_eye=np.eye(4), T_he_comp=np.eye(4),
        cam_box_size_m=cbox["size_m"],
        cam_box_offset_m=cbox["center_offset_from_cam_m"],
        fingertip_beyond_tcp_m=0.029, finger_half_thickness_m=0.008,
        palm_half_z_m=0.034, palm_back_x_m=0.083)
    return flat, lo, hi, jm, cfg, tc


def leader_for_q(jm, q, grip_deg=None):
    out = []
    for j in range(6):
        e = jm.joints[j]
        ang = e["leader_zero_deg"] + math.degrees(
            (float(q[j]) - e["follower_zero_rad"]) / (e["direction"] * e["scale"])
        )
        out.append(float(ang))
    if grip_deg is None:
        grip_deg = float(jm.joints[6]["leader_closed_deg"]) + 20.0
    out.append(float(grip_deg))
    return out


def boot_rt_with_mock(flat, lo, hi, q0, *, freeze_plant=True):
    rt = make_rt(flat, lo, hi)
    mock = C.MockMotorAbi(6)
    rt.set_sink(mock.make_sink())
    for i in range(6):
        mock.set_state(i, float(q0[i]), 0.0, 0.0, True)
    mock.set_freeze_plant(freeze_plant)
    rt.teleop_set_enabled(True)
    rt.teleop_arm(q0)
    rt.step_once_for_test(1.0)
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        time.sleep(0.005)
        rt.step_once_for_test(1.002)
        if rt.teleop_snapshot() is not None:
            break
    return rt, mock


def make_rt(flat, lo, hi):
    urdf, pkg_dirs, _ = resolve_urdf(None)
    rt = C.RtLoopCore(str(urdf), str(get_end_effector_frame()), 6,
                      {"n": 6, "lo": lo, "hi": hi, "mode": "mit"})
    rt.teleop_configure(flat, list(pkg_dirs))
    return rt


class CppTeleopCoreParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flat, cls.lo, cls.hi, cls.jm, cls.cfg, cls.tc = make_flat_config()
        cls.urdf, cls.pkg_dirs, _ = resolve_urdf(None)
        cls.planner = C.IkPlannerCore(
            str(cls.urdf), str(get_end_effector_frame()), 6, {}, 0.0
        )

    def test_missing_required_config_fails_closed(self):
        bad = dict(self.flat)
        bad.pop("max_joint_jerk")
        rt = make_rt.__wrapped__ if hasattr(make_rt, "__wrapped__") else None
        urdf, pkg_dirs, _ = resolve_urdf(None)
        core = C.RtLoopCore(str(urdf), str(get_end_effector_frame()), 6,
                            {"n": 6, "lo": self.lo, "hi": self.hi})
        with self.assertRaises(Exception):
            core.teleop_configure(bad, list(pkg_dirs))

    def test_nan_required_config_fails_closed(self):
        bad = dict(self.flat)
        bad["max_joint_jerk"] = np.asarray(bad["max_joint_jerk"], dtype=np.float64).copy()
        bad["max_joint_jerk"][0] = np.nan
        urdf, pkg_dirs, _ = resolve_urdf(None)
        core = C.RtLoopCore(str(urdf), str(get_end_effector_frame()), 6,
                            {"n": 6, "lo": self.lo, "hi": self.hi})
        with self.assertRaises(Exception):
            core.teleop_configure(bad, list(pkg_dirs))

    def test_mock_rt_ticks_emit_finite_in_limit_commands(self):
        rt = make_rt(self.flat, self.lo, self.hi)
        mock = C.MockMotorAbi(6)
        rt.set_sink(mock.make_sink())
        q0 = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        for i in range(6):
            mock.set_state(i, float(q0[i]), 0.0, 0.0, True)
        mock.set_freeze_plant(True)
        rt.teleop_set_enabled(True)
        rt.teleop_arm(q0)
        rt.step_once_for_test(1.0)
        time.sleep(0.02)
        rt.step_once_for_test(1.002)
        rt.teleop_start_align()
        leader = leader_for_q(self.jm, q0)
        base = 1.04
        for k in range(20):
            t = base + k * 0.002
            if k % 10 == 0:
                rt.teleop_push_leader_sample(leader, t, True, 0)
            rt.step_once_for_test(t)
        snap = rt.teleop_snapshot()
        self.assertIsNotNone(snap)
        qcmd = np.asarray(snap["q_cmd"], dtype=np.float64)
        self.assertTrue(np.all(np.isfinite(qcmd)))
        self.assertTrue(np.all(qcmd >= self.lo - 1e-9))
        self.assertTrue(np.all(qcmd <= self.hi + 1e-9))
        self.assertIn(snap["state"], (1, 2), f"unexpected fault/estop state {snap}")
        self.assertEqual(0, int(rt.gil_acquires()))

    def test_zero_disable_values_are_valid(self):
        flat = dict(self.flat)
        flat["pinch_hold_s"] = 0.0
        flat["pinch_release_ramp_s"] = 0.0
        flat["leader_one_euro_min_cutoff"] = 0.0
        rt = make_rt(flat, self.lo, self.hi)
        self.assertIsNotNone(rt)

    def test_target_persists_between_50hz_samples_and_freeze_is_not_hard_zero(self):
        q0 = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        rt, _mock = boot_rt_with_mock(self.flat, self.lo, self.hi, q0, freeze_plant=False)
        rt.teleop_start_align()
        leader = leader_for_q(self.jm, q0)
        leader[0] += 15.0
        base = 1.04
        qds = []
        states = []
        for k in range(300):
            t = base + k * 0.002
            if k % 10 == 0:
                rt.teleop_push_leader_sample(leader, t, True, 0)
            rt.step_once_for_test(t)
            snap = rt.teleop_snapshot()
            states.append(int(snap["state"]))
            qds.append(np.asarray(snap["qd_cmd"], dtype=np.float64).copy())
        self.assertNotIn(3, states)
        self.assertNotIn(4, states)
        moving = sum(np.max(np.abs(v)) > 1e-4 for v in qds)
        self.assertGreater(moving, 200, "500 Hz target must persist between 50 Hz pushes")
        self.assertLessEqual(max(float(np.max(np.abs(v))) for v in qds),
                             float(self.flat["align_vel_rad_s"]) + 1e-6)
        rt.teleop_freeze()
        t = base + 0.6
        rt.step_once_for_test(t)
        first = np.asarray(rt.teleop_snapshot()["qd_cmd"], dtype=np.float64)
        self.assertGreater(np.max(np.abs(first)), 1e-3,
                           "freeze must be jerk-limited braking, not one-tick velocity zeroing")

    def test_disarm_releases_rtstream_ownership_after_braking(self):
        q0 = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        rt, _mock = boot_rt_with_mock(self.flat, self.lo, self.hi, q0, freeze_plant=False)
        rt.teleop_disarm()
        base = 1.04
        final = None
        for k in range(1500):
            rt.step_once_for_test(base + k * 0.002)
            final = rt.teleop_snapshot()
            if int(final["state"]) == 0:
                break
        self.assertEqual(0, int(final["state"]), "disarm did not finish soft handoff")

    def test_single_config_source_of_truth_and_preflight_validation(self):
        py_br = TeleopSafetyBridge(
            self.tc, self.jm, joint_lo=self.lo, joint_hi=self.hi,
            fk_tcp_fn=self.planner.fk, full_cfg=self.cfg,
            T_hand_eye=np.eye(4), fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008, max_joint_vel=self.tc.max_joint_vel,
        )
        self.assertAlmostEqual(float(self.flat["table_z_m"]), float(py_br.cfg.table_z_m))
        self.assertAlmostEqual(float(self.flat["floor_extra_margin_m"]), float(py_br.cfg.floor_extra_margin_m))
        self.assertAlmostEqual(float(self.flat["camera_min_z_m"]), float(py_br.cfg.camera_min_z_m))
        self.assertAlmostEqual(float(self.flat["max_tilt_deg"]), float(py_br.cfg.max_tilt_deg))
        self.assertAlmostEqual(float(self.flat["joint_margin_deg"]), float(py_br.cfg.joint_margin_deg))
        self.assertAlmostEqual(float(self.flat["leader_one_euro_min_cutoff"]), float(py_br.cfg.leader_one_euro_min_cutoff))
        self.assertAlmostEqual(float(self.flat["leader_one_euro_beta"]), float(py_br.cfg.leader_one_euro_beta))
        self.assertAlmostEqual(float(self.flat["leader_deadzone_deg"]), float(py_br.cfg.leader_deadzone_deg))
        self.assertAlmostEqual(float(self.flat["pinch_trigger_deg_s"]), float(py_br.cfg.pinch_trigger_deg_s))
        self.assertAlmostEqual(float(self.flat["pinch_release_ramp_s"]), float(py_br.cfg.pinch_release_ramp_s))
        self.assertAlmostEqual(float(self.flat["precision_scale"]), float(py_br.cfg.precision_scale))
        self.assertAlmostEqual(float(self.flat["max_tcp_vel_m_s"]), float(py_br.cfg.max_tcp_vel_m_s))
        self.assertEqual(bool(self.flat["soft_deadzone_enabled"]), bool(py_br.cfg.soft_deadzone_enabled))
        self.assertTrue(np.allclose(self.flat["max_joint_vel"], py_br.max_joint_vel))
        validate_native_teleop_config(self.flat, self.pkg_dirs, urdf_path=str(self.urdf))
        bad = dict(self.flat)
        bad["max_tilt_deg"] = float("nan")
        with self.assertRaises(Exception):
            validate_native_teleop_config(bad, self.pkg_dirs, urdf_path=str(self.urdf))

    def test_step_bridge_pure_parity_lt_1e12_and_unwrap_edge_cases(self):
        rt = make_rt(self.flat, self.lo, self.hi)
        py_br = TeleopSafetyBridge(
            self.tc, self.jm, joint_lo=self.lo, joint_hi=self.hi,
            fk_tcp_fn=self.planner.fk, full_cfg=self.cfg,
            T_hand_eye=np.eye(4), fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008, max_joint_vel=self.tc.max_joint_vel,
        )
        q0 = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        py_br.arm(q0)
        rt.teleop_arm(q0)
        l0 = leader_for_q(self.jm, q0)
        q_cur = q0.copy()
        t = 1.0
        max_q_err = 0.0
        max_g_err = 0.0
        max_a_err = 0.0
        for k in range(180):
            if k == 60:
                py_br.toggle_precision_mode(True)
                rt.teleop_set_precision(True)
            if k == 90:
                py_br.toggle_precision_mode(False)
                rt.teleop_set_precision(False)
            ld = list(l0)
            if k > 5:
                ld[0] += 18.0 * math.sin(0.08 * k)
                ld[1] += 12.0 * math.cos(0.06 * k)
                ld[2] -= 10.0 * math.sin(0.05 * k)
                ld[4] += 14.0 * math.sin(0.11 * k)
            if 40 <= k <= 45:
                ld[6] += 40.0 * (k - 39) / 6.0
            elif k > 45:
                ld[6] += 40.0
            if 110 <= k <= 160:
                ld[1] -= 45.0
                ld[2] -= 30.0
            py_out = py_br.update(ld, q_cur, now=t)
            cpp_out = rt.teleop_step_bridge_pure(ld, q_cur, t)
            st_py = {"DISARMED": 0, "ALIGNING": 1, "ACTIVE": 2, "FAULT_HOLD": 3, "ESTOP_HOLD": 4}[py_out.state]
            self.assertEqual(st_py, int(cpp_out["state"]))
            self.assertEqual(py_out.recording_allowed, bool(cpp_out["recording_allowed"]))
            max_q_err = max(max_q_err, float(np.max(np.abs(py_out.q_cmd - np.asarray(cpp_out["q_cmd"])))))
            max_g_err = max(max_g_err, abs(py_out.grip_rad - float(cpp_out["grip_rad"])))
            max_a_err = max(max_a_err, abs(py_out.align_err_deg - float(cpp_out["align_err_deg"])))
            q_cur = py_out.q_cmd.copy()
            t += 0.02
        self.assertLess(max_q_err, 1e-12)
        self.assertLess(max_g_err, 1e-12)
        self.assertLess(max_a_err, 1e-10)

        # J3 continuous unwrap past -180 deg must stay near upper limit (~178 deg),
        # never flipping 360 deg, and wrapped trigger near 355 deg clamps to closed.
        rt_u = make_rt(self.flat, self.lo, self.hi)
        q_high = np.array([0.0, math.radians(90.0), math.radians(170.0), 0.0, 0.0, 0.0])
        py_br.arm(q_high)
        rt_u.teleop_arm(q_high)
        q_cur = q_high.copy()
        for raw_j3 in (-172.0, -179.5, -181.1, -203.0, -244.9):
            ld = leader_for_q(self.jm, q_high, grip_deg=355.0)
            ld[2] = raw_j3
            py_o = py_br.update(ld, q_cur, now=t)
            cpp_o = rt_u.teleop_step_bridge_pure(ld, q_cur, t)
            self.assertGreaterEqual(math.degrees(float(cpp_o["q_cmd"][2])), 169.9)
            self.assertLessEqual(math.degrees(float(cpp_o["q_cmd"][2])), 178.1)
            self.assertLess(float(cpp_o["grip_rad"]), 0.05)
            self.assertLess(float(np.max(np.abs(py_o.q_cmd - np.asarray(cpp_o["q_cmd"])))), 1e-12)
            q_cur = py_o.q_cmd.copy()
            t += 0.02

    def test_freeze_400_ticks_acc_jerk_invariants_latency_and_recording_allowed(self):
        q0 = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        rt, mock = boot_rt_with_mock(self.flat, self.lo, self.hi, q0, freeze_plant=False)
        l0 = leader_for_q(self.jm, q0)
        t = 1.04
        rt.teleop_push_leader_sample(l0, t, True, 0)
        rt.step_once_for_test(t)
        self.assertEqual(2, int(rt.teleop_snapshot()["state"]))

        # Verify recording_allowed persists across all 50 ticks between 50 Hz updates
        rec_true = 0
        t0_lat = time.perf_counter()
        l_mv = list(l0)
        l_mv[0] += 35.0
        for k in range(150):
            t += 0.002
            if k % 10 == 0:
                rt.teleop_push_leader_sample(l_mv, t, True, 0)
            rt.step_once_for_test(t)
            s = rt.teleop_snapshot()
            if k < 50 and bool(s["recording_allowed"]):
                rec_true += 1
        avg_us = (time.perf_counter() - t0_lat) * 1e6 / 150.0
        self.assertEqual(50, rec_true, "recording_allowed must persist across 500 Hz ticks")
        self.assertLess(avg_us, 300.0, f"500 Hz tick budget exceeded: {avg_us:.1f} us/tick")

        # Freeze from high speed + positive acc and verify ALL 400 ticks obey acc & jerk
        snap_pre = rt.teleop_snapshot()
        self.assertGreater(abs(float(snap_pre["qd_cmd"][0])), 0.10)
        prev_qdd = np.asarray(snap_pre["qdd_cmd"], dtype=np.float64)
        amax = np.asarray(self.flat["max_joint_acc"], dtype=np.float64)
        jmax = np.asarray(self.flat["max_joint_jerk"], dtype=np.float64)
        rt.teleop_freeze()
        for k in range(400):
            t += 0.002
            rt.step_once_for_test(t)
            s = rt.teleop_snapshot()
            qdd = np.asarray(s["qdd_cmd"], dtype=np.float64)
            jrk = np.abs(qdd - prev_qdd) / 0.002
            self.assertTrue(np.all(np.abs(qdd) <= amax + 1e-6), f"tick {k} acc {qdd}")
            self.assertTrue(np.all(jrk <= jmax + 1e-6), f"tick {k} jerk {jrk}")
            self.assertFalse(bool(s["recording_allowed"]))
            prev_qdd = qdd
        self.assertLess(float(np.max(np.abs(s["qd_cmd"]))), 1e-3)
        self.assertEqual(0, int(rt.gil_acquires()))

    def test_limit_envelope_lower_escape_and_low_floor_monotonic_escape(self):
        # 1. Near lower limit escaping upward must NOT be throttled by d_lo
        margin = math.radians(float(self.flat["joint_margin_deg"]))
        def _measure_escape(q_init):
            rt_e, mock_e = boot_rt_with_mock(self.flat, self.lo, self.hi, q_init, freeze_plant=True)
            t_e = 1.04
            rt_e.teleop_push_leader_sample(leader_for_q(self.jm, q_init), t_e, True, 0)
            rt_e.step_once_for_test(t_e)
            l_up = leader_for_q(self.jm, q_init + np.array([1.2, 0, 0, 0, 0, 0]))
            vmax_e = 0.0
            for k in range(250):
                t_e += 0.002
                sn = rt_e.teleop_snapshot()
                for i in range(6):
                    mock_e.set_state(i, float(sn["q_cmd"][i]), float(sn["qd_cmd"][i]), 0.0, True)
                if k % 10 == 0:
                    rt_e.teleop_push_leader_sample(l_up, t_e, True, 0)
                rt_e.step_once_for_test(t_e)
                vmax_e = max(vmax_e, float(rt_e.teleop_snapshot()["qd_cmd"][0]))
            return vmax_e

        q_near_lo = np.array([self.lo[0] + margin + 0.001, 1.4, 1.4, 0.0, 0.0, 0.0])
        q_mid = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0])
        vmax_lo = _measure_escape(q_near_lo)
        vmax_mid = _measure_escape(q_mid)
        self.assertGreaterEqual(vmax_lo, vmax_mid * 0.90, f"lower-limit upward escape throttled: {vmax_lo} vs mid {vmax_mid}")

        # 2. High-speed slam toward upper limit & sudden reversal -> zero limit breach, bounded acc/jerk
        q_start = np.array([self.hi[0] - margin - 0.6, 1.4, 1.4, 0.0, 0.0, 0.0])
        rt_hi, mock_hi = boot_rt_with_mock(self.flat, self.lo, self.hi, q_start, freeze_plant=True)
        t = 1.04
        rt_hi.teleop_push_leader_sample(leader_for_q(self.jm, q_start), t, True, 0)
        rt_hi.step_once_for_test(t)
        l_push = leader_for_q(self.jm, np.array([self.hi[0] + 0.5, 1.4, 1.4, 0, 0, 0]))
        l_rev = leader_for_q(self.jm, np.array([self.lo[0] - 0.5, 1.4, 1.4, 0, 0, 0]))
        amax = np.asarray(self.flat["max_joint_acc"], dtype=np.float64)
        jmax = np.asarray(self.flat["max_joint_jerk"], dtype=np.float64)
        prev_qdd = np.zeros(6)
        for k in range(800):
            t += 0.002
            sn = rt_hi.teleop_snapshot()
            for i in range(6):
                mock_hi.set_state(i, float(sn["q_cmd"][i]), float(sn["qd_cmd"][i]), 0.0, True)
            if k % 10 == 0:
                rt_hi.teleop_push_leader_sample(l_push if k < 400 else l_rev, t, True, 0)
            rt_hi.step_once_for_test(t)
            sn = rt_hi.teleop_snapshot()
            qcmd = np.asarray(sn["q_cmd"], dtype=np.float64)
            qdd = np.asarray(sn["qdd_cmd"], dtype=np.float64)
            jrk = np.abs(qdd - prev_qdd) / 0.002
            prev_qdd = qdd
            self.assertTrue(np.all(qcmd >= self.lo + margin - 1e-4))
            self.assertTrue(np.all(qcmd <= self.hi - margin + 1e-4))
            self.assertTrue(np.all(np.abs(qdd) <= amax + 1e-6))
            self.assertTrue(np.all(jrk <= jmax + 1e-6))

        # 3. Low-pose monotonic upward escape from slightly below z_floor (no trap!)
        q_low = np.array([0.0, 2.3, 1.6, 0.0, 0.0, 0.0])  # TCP z ~0.043 m < floor_lim
        rt_low, mock_low = boot_rt_with_mock(self.flat, self.lo, self.hi, q_low, freeze_plant=True)
        t = 1.04
        rt_low.teleop_push_leader_sample(leader_for_q(self.jm, q_low), t, True, 0)
        rt_low.step_once_for_test(t)
        q_up = np.array([0.0, 1.8, 1.6, 0.0, 0.0, 0.0])
        l_lift = leader_for_q(self.jm, q_up)
        z_start = float(self.planner.fk(q_low)[2, 3])
        for k in range(300):
            t += 0.002
            sn = rt_low.teleop_snapshot()
            for i in range(6):
                mock_low.set_state(i, float(sn["q_cmd"][i]), float(sn["qd_cmd"][i]), 0.0, True)
            if k % 10 == 0:
                rt_low.teleop_push_leader_sample(l_lift, t, True, 0)
            rt_low.step_once_for_test(t)
        z_end = float(self.planner.fk(np.asarray(rt_low.teleop_snapshot()["q_cmd"]))[2, 3])
        self.assertGreater(z_end, z_start + 0.04, f"low-pose escape trapped: {z_start:.4f} -> {z_end:.4f}")

    def test_twelve_leader_raw_replays_and_overhead_no_false_stall(self):
        rng = np.random.default_rng(20261208)
        q_base = np.array([0.0, 1.35, 1.45, 0.0, 0.1, 0.0], dtype=np.float64)
        amax = np.asarray(self.flat["max_joint_acc"], dtype=np.float64)
        jmax = np.asarray(self.flat["max_joint_jerk"], dtype=np.float64)
        tick_times_ms = []
        for ep in range(12):
            rt, mock = boot_rt_with_mock(self.flat, self.lo, self.hi, q_base, freeze_plant=True)
            l0 = leader_for_q(self.jm, q_base)
            t = 1.04
            rt.teleop_push_leader_sample(l0, t, True, 0)
            rt.step_once_for_test(t)
            amp = rng.uniform(8.0, 30.0, size=6)
            freq = rng.uniform(0.4, 1.4, size=6)
            phase = rng.uniform(0.0, 2.0 * math.pi, size=6)
            prev_qdd = np.zeros(6)
            for k in range(150):
                t += 0.002
                sn = rt.teleop_snapshot()
                for i in range(6):
                    mock.set_state(i, float(sn["q_cmd"][i]), float(sn["qd_cmd"][i]), 0.0, True)
                if k % 10 == 0:
                    ld = list(l0)
                    for j in range(6):
                        ld[j] += float(amp[j] * math.sin(freq[j] * k * 0.02 + phase[j]))
                    if ep == 0:
                        # Overhead 85-115 deg sweep must never stall in fault/estop
                        ld[1] = l0[1] - 10.0 * math.sin(k * 0.02)
                    if ep == 1 and 50 <= k <= 60:
                        ld[6] += 40.0 * (k - 49) / 11.0
                    rt.teleop_push_leader_sample(ld, t, True, 0)
                ts = time.perf_counter()
                rt.step_once_for_test(t)
                tick_times_ms.append((time.perf_counter() - ts) * 1e3)
                sn = rt.teleop_snapshot()
                qcmd = np.asarray(sn["q_cmd"], dtype=np.float64)
                qdd = np.asarray(sn["qdd_cmd"], dtype=np.float64)
                jrk = np.abs(qdd - prev_qdd) / 0.002
                prev_qdd = qdd
                self.assertTrue(np.all(np.isfinite(qcmd)))
                self.assertTrue(np.all(qcmd >= self.lo - 1e-6))
                self.assertTrue(np.all(qcmd <= self.hi + 1e-6))
                self.assertTrue(np.all(np.abs(qdd) <= amax + 1e-6))
                self.assertTrue(np.all(jrk <= jmax * 1.02 + 1e-6))
                self.assertEqual(2, int(sn["state"]), f"ep {ep} tick {k} exited ACTIVE: {sn}")
            self.assertEqual(0, int(rt.gil_acquires()))
        p99 = float(np.percentile(tick_times_ms, 99))
        self.assertLess(p99, 0.5, f"p99 tick {p99:.3f} ms >= 0.5 ms")

    def test_fault_injection_disconnect_feedback_loss_estop_and_self_collision(self):
        q0 = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        l0 = leader_for_q(self.jm, q0)
        amax = np.asarray(self.flat["max_joint_acc"], dtype=np.float64)
        jmax = np.asarray(self.flat["max_joint_jerk"], dtype=np.float64)

        # 1. Leader disconnect timeout -> FAULT_HOLD (reason=3), soft-brakes to 0
        rt, mock = boot_rt_with_mock(self.flat, self.lo, self.hi, q0, freeze_plant=False)
        t = 1.04
        rt.teleop_push_leader_sample(l0, t, True, 0)
        rt.step_once_for_test(t)
        l_mv = list(l0); l_mv[0] += 30.0
        for k in range(60):
            t += 0.002
            if k % 10 == 0:
                rt.teleop_push_leader_sample(l_mv, t, True, 0)
            rt.step_once_for_test(t)
        disc_ticks = int(math.ceil((float(self.flat["disconnect_timeout_s"]) + 0.70) / 0.002))
        for _ in range(disc_ticks):
            t += 0.002
            rt.step_once_for_test(t)
        s = rt.teleop_snapshot()
        self.assertEqual(3, int(s["state"]))
        self.assertEqual(3, int(s["reason_code"]))
        self.assertLess(float(np.max(np.abs(s["qd_cmd"]))), 1e-3)

        # 2. Motor feedback loss (meas_ok=false) while moving -> FAULT_HOLD (reason=1),
        # never synthesizes 0.0 position and smoothly brakes qd_cmd to 0.
        rt2, mock2 = boot_rt_with_mock(self.flat, self.lo, self.hi, q0, freeze_plant=False)
        t = 1.04
        rt2.teleop_push_leader_sample(l0, t, True, 0)
        rt2.step_once_for_test(t)
        for k in range(120):
            t += 0.002
            if k % 10 == 0:
                rt2.teleop_push_leader_sample(l_mv, t, True, 0)
            rt2.step_once_for_test(t)
        q_before = np.asarray(rt2.teleop_snapshot()["q_cmd"], dtype=np.float64)
        prev_qdd = np.asarray(rt2.teleop_snapshot()["qdd_cmd"], dtype=np.float64)
        mock2.set_state(0, float(q_before[0]), 0.0, 0.0, False)
        for _ in range(400):
            t += 0.002
            rt2.step_once_for_test(t)
            sn = rt2.teleop_snapshot()
            qdd = np.asarray(sn["qdd_cmd"], dtype=np.float64)
            jrk = np.abs(qdd - prev_qdd) / 0.002
            self.assertTrue(np.all(np.abs(qdd) <= amax + 1e-6))
            self.assertTrue(np.all(jrk <= jmax + 1e-6))
            prev_qdd = qdd
        sf = rt2.teleop_snapshot()
        self.assertEqual(3, int(sf["state"]))
        self.assertEqual(1, int(sf["reason_code"]))
        self.assertLess(float(np.max(np.abs(sf["qd_cmd"]))), 1e-3)
        self.assertGreater(float(sf["q_cmd"][1]), 0.5, "must hold pose, never fall back to 0.0")

        # 3. EStop notify -> ESTOP_HOLD (reason=5) and clear -> ALIGNING
        rt2.teleop_clear_estop()
        rt2.teleop_arm(q0)
        for i in range(6):
            mock2.set_state(i, float(q0[i]), 0.0, 0.0, True)
        rt2.step_once_for_test(t + 0.002)
        rt2.teleop_estop()
        for k in range(50):
            rt2.step_once_for_test(t + 0.004 + k * 0.002)
        self.assertEqual(4, int(rt2.teleop_snapshot()["state"]))
        self.assertEqual(5, int(rt2.teleop_snapshot()["reason_code"]))
        rt2.teleop_clear_estop()
        rt2.step_once_for_test(t + 0.2)
        self.assertEqual(1, int(rt2.teleop_snapshot()["state"]))

        # 4. Self-collision fault -> FAULT_HOLD (reason=4) and >0.5 deg pull-away fast unlock
        q_col = np.array([0.0, 0.55, 0.55, -1.5, 0.0, 0.0], dtype=np.float64)
        rt3, mock3 = boot_rt_with_mock(self.flat, self.lo, self.hi, q_col, freeze_plant=True)
        t = 1.04
        rt3.teleop_push_leader_sample(leader_for_q(self.jm, q_col), t, True, 0)
        rt3.step_once_for_test(t)
        time.sleep(0.015)
        rt3.step_once_for_test(t + 0.002)
        s_col = rt3.teleop_snapshot()
        self.assertEqual(3, int(s_col["state"]))
        self.assertEqual(4, int(s_col["reason_code"]))
        # Pull away > 0.5 deg to safe hover and re-arm: must unlock quickly (< 20 ms)
        for i in range(6):
            mock3.set_state(i, float(q0[i]), 0.0, 0.0, True)
        rt3.teleop_arm(q0)
        rt3.step_once_for_test(t + 0.02)
        unlocked = False
        t_wake = time.monotonic()
        while time.monotonic() - t_wake < 0.05:
            time.sleep(0.002)
            rt3.teleop_push_leader_sample(l0, t + 0.03, True, 0)
            rt3.step_once_for_test(t + 0.03)
            if int(rt3.teleop_snapshot()["state"]) == 2 and bool(rt3.teleop_snapshot()["recording_allowed"]):
                unlocked = True
                break
        self.assertTrue(unlocked, "SelfCollisionGuard did not fast-unlock after >0.5 deg pull-away")

        # 5. Arming with meas_ok=false uses arm(q0) seed, never 0.0
        rt4 = C.RtLoopCore(
            str(self.urdf), str(get_end_effector_frame()), 6,
            {"n": 6, "lo": self.lo, "hi": self.hi, "mode": "mit"},
        )
        mock4 = C.MockMotorAbi(6)
        rt4.set_sink(mock4.make_sink())
        for i in range(6):
            mock4.set_state(i, 0.0, 0.0, 0.0, False)
        ctrl = NativeTeleopController(rt4, self.flat, self.pkg_dirs, joint_map=self.jm)
        ctrl.arm(q0)
        rt4.step_once_for_test(1.0)
        self.assertTrue(np.allclose(ctrl.snapshot()["q_cmd"], q0, atol=1e-6))
        ctrl.close()

    def test_20261209_freeze_and_stall_hardening(self):
        # 1. TV_TILT + asymmetric jerk escape (exact ep_20261209_115014_004f lock pose -> ready)
        q_tilt = np.radians([61.0, 44.5, 112.56, -23.0, 2.3, -9.7])
        q_ready = np.radians([25.0, 56.1, 75.9, -60.0, 0.0, 0.0])
        rt_t, mock_t = boot_rt_with_mock(self.flat, self.lo, self.hi, q_tilt, freeze_plant=True)
        l_ready = leader_for_q(self.jm, q_ready)
        t = 1.04
        rt_t.teleop_push_leader_sample(leader_for_q(self.jm, q_tilt), t, True, 0)
        rt_t.step_once_for_test(t)
        for k in range(400):
            t += 0.002
            qc = np.asarray(rt_t.teleop_snapshot()["q_cmd"], dtype=np.float64)
            for i in range(6):
                mock_t.set_state(i, float(qc[i]), 0.0, 0.0, True)
            if k % 10 == 0:
                rt_t.teleop_push_leader_sample(l_ready, t, True, 0)
            rt_t.step_once_for_test(t)
        st_t = rt_t.teleop_snapshot()
        self.assertEqual(2, int(st_t["state"]))
        self.assertLess(float(st_t["q_cmd"][2]), float(q_tilt[2]) - math.radians(10.0),
                        f"TV_TILT + jerk deadlock persisted: {st_t}")

        # 2. Transient !ls.ok (< disconnect_timeout_s) stays ACTIVE; sustained enters FAULT_HOLD(2)
        q0 = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        l0 = leader_for_q(self.jm, q0)
        rt_g, mock_g = boot_rt_with_mock(self.flat, self.lo, self.hi, q0, freeze_plant=False)
        t = 1.04
        rt_g.teleop_push_leader_sample(l0, t, True, 0)
        rt_g.step_once_for_test(t)
        self.assertEqual(2, int(rt_g.teleop_snapshot()["state"]))
        for _ in range(2):
            t += 0.02
            rt_g.teleop_push_leader_sample(l0, t, False, 7)
            rt_g.step_once_for_test(t)
            self.assertEqual(2, int(rt_g.teleop_snapshot()["state"]), "single !ls.ok glitch caused FAULT_HOLD")
        t += 0.02
        rt_g.teleop_push_leader_sample(l0, t, True, 0)
        rt_g.step_once_for_test(t)
        self.assertEqual(2, int(rt_g.teleop_snapshot()["state"]))
        wait_s = float(self.flat["disconnect_timeout_s"]) + 0.04
        steps_bad = int(math.ceil(wait_s / 0.002))
        for _ in range(steps_bad):
            t += 0.002
            rt_g.teleop_push_leader_sample(l0, t, False, 7)
            rt_g.step_once_for_test(t)
        sf_g = rt_g.teleop_snapshot()
        self.assertEqual(3, int(sf_g["state"]))
        self.assertEqual(2, int(sf_g["reason_code"]))

        # 3. Approaching SELF_COLLISION holds cleanly in ACTIVE (non-fatal), pulls back without fault
        q_safe_near = np.array([0.0, 1.0, 1.0, -1.78, 0.0, 0.0], dtype=np.float64)
        l_near = leader_for_q(self.jm, q_safe_near)
        rt_c, mock_c = boot_rt_with_mock(self.flat, self.lo, self.hi, q_safe_near, freeze_plant=True)
        q_col = np.array([0.0, 1.0, 1.0, -2.0, 0.0, 0.0], dtype=np.float64)
        l_col = leader_for_q(self.jm, q_col)
        t = 1.04
        rt_c.teleop_push_leader_sample(l_near, t, True, 0)
        rt_c.step_once_for_test(t)
        saw_wall = False
        for k in range(30):
            t += 0.002
            if k % 10 == 0:
                rt_c.teleop_push_leader_sample(l_col, t, True, 0)
            rt_c.step_once_for_test(t)
            time.sleep(0.002)
            s_c = rt_c.teleop_snapshot()
            self.assertEqual(2, int(s_c["state"]), f"approach to self_collision faulted instead of wall-holding: {s_c}")
            if int(s_c["violations"]) & (1 << 6):
                saw_wall = True
        self.assertTrue(saw_wall, "target self_collision guard did not engage before colliding")
        for k in range(50):
            t += 0.002
            if k % 10 == 0:
                rt_c.teleop_push_leader_sample(l_near, t, True, 0)
            rt_c.step_once_for_test(t)
            time.sleep(0.002)
        self.assertTrue(bool(rt_c.teleop_snapshot()["recording_allowed"]), "pull-back from col wall did not resume ACTIVE")

        # 4. Physical stall lead bound (< 12 deg E-STOP wire) + synchronous teleop_set_enabled(False) sync
        rt_s, _mock_s = boot_rt_with_mock(self.flat, self.lo, self.hi, q0, freeze_plant=True)
        l_far = list(l0)
        l_far[0] += 40.0
        t = 1.04
        rt_s.teleop_push_leader_sample(l0, t, True, 0)
        rt_s.step_once_for_test(t)
        for k in range(400):
            t += 0.002
            if k % 10 == 0:
                rt_s.teleop_push_leader_sample(l_far, t, True, 0)
            rt_s.step_once_for_test(t)
        sn_s = rt_s.teleop_snapshot()
        q_last = np.asarray(sn_s["q_cmd"], dtype=np.float64)
        self.assertLessEqual(float(q_last[0] - q0[0]), math.radians(11.4),
                             "tracker overran 12 deg E-STOP wire during physical stall")
        rt_s.teleop_set_enabled(False)
        q_shared, _ep = rt_s.shared.read("q_target")
        self.assertTrue(np.allclose(q_shared, q_last, atol=1e-9),
                        "teleop_set_enabled(False) failed to synchronously sync CH_Q_TARGET")

    def test_clutch_brake_recording_relative_engage_and_parity_lt_1e12(self):
        """20261209-01 T6: V-key joint-space clutch — record-through brake,
        stillness-latched HOLD, per-axis capped relative (re-)engagement, and
        C++/Python <1e-12 parity of the offset math."""
        q0 = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        l0 = leader_for_q(self.jm, q0)
        amax = np.asarray(self.flat["max_joint_acc"], dtype=np.float64)
        jmax = np.asarray(self.flat["max_joint_jerk"], dtype=np.float64)

        # ---------- A. Brake while moving ~1.2 rad/s -> still-latch -> frozen
        # -> zero-jump release with offset parity vs the Python backend.
        # max_lead_deg is widened so the 50 Hz leader path can feed a genuinely
        # fast target sweep (the production 18 deg stall cap would otherwise
        # asymptote qd_cmd around ~0.4 rad/s and never exercise a fast brake).
        flat_fast = dict(self.flat)
        flat_fast["max_lead_deg"] = 60.0
        rt, mock = boot_rt_with_mock(flat_fast, self.lo, self.hi, q0, freeze_plant=True)
        py_br = TeleopSafetyBridge(
            self.tc, self.jm, joint_lo=self.lo, joint_hi=self.hi,
            fk_tcp_fn=self.planner.fk, full_cfg=self.cfg,
            T_hand_eye=np.eye(4), fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008, max_joint_vel=self.tc.max_joint_vel,
        )
        py_br.arm(q0)
        t = 1.04
        rt.teleop_push_leader_sample(l0, t, True, 0)
        rt.step_once_for_test(t)
        self.assertEqual(2, int(rt.teleop_snapshot()["state"]))
        py_br.update(l0, q0, now=t)

        # Sustained ~150 deg/s J5 leader ramp -> follower reaches >=1.2 rad/s.
        # l_ramp_end keeps the final leader pose (J5 swept >1000 deg through
        # several wrap-arounds): the hold/release leader poses must stay within
        # the per-axis offset caps of this continuously-unwrapped anchor.
        l_ramp_end = list(l0)
        vmax = 0.0
        for k in range(400):
            t += 0.002
            if k % 10 == 0:
                l_fast = list(l0)
                l_fast[4] = l0[4] + 3.0 * k
                l_ramp_end = l_fast
                rt.teleop_push_leader_sample(l_fast, t, True, 0)
                py_br.update(l_fast, np.asarray(rt.teleop_snapshot()["q_cmd"]), now=t)
            rt.step_once_for_test(t)
            s = rt.teleop_snapshot()
            for i in range(6):
                mock.set_state(i, float(s["q_cmd"][i]), float(s["qd_cmd"][i]), 0.0, True)
            vmax = max(vmax, abs(float(s["qd_cmd"][4])))
            if vmax >= 1.2:
                break
        self.assertGreaterEqual(vmax, 1.2, f"never reached clutch entry speed: {vmax}")

        rt.teleop_set_clutch(True)
        ok_py, tag_py = py_br.set_clutch(True, now=t)
        self.assertEqual((True, "clutch_brake"), (ok_py, tag_py))
        saw_brake = engaged_seen = False
        brake_recording_all = True
        prev_qdd = None
        for k in range(800):
            t += 0.002
            rt.step_once_for_test(t)
            s = rt.teleop_snapshot()
            for i in range(6):
                mock.set_state(i, float(s["q_cmd"][i]), float(s["qd_cmd"][i]), 0.0, True)
            if bool(s["clutch_braking"]):
                saw_brake = True
                brake_recording_all &= bool(s["recording_allowed"])
                qdd = np.asarray(s["qdd_cmd"], dtype=np.float64)
                self.assertTrue(np.all(np.abs(qdd) <= amax + 1e-6), f"clutch brake acc {qdd}")
                if prev_qdd is not None:
                    self.assertTrue(np.all(np.abs(qdd - prev_qdd) / 0.002 <= jmax + 1e-6))
                prev_qdd = qdd
            if bool(s["clutch_engaged"]):
                engaged_seen = True
                break
        self.assertTrue(saw_brake, "clutch_braking never reported")
        self.assertTrue(brake_recording_all, "recording dropped during clutch brake")
        self.assertTrue(engaged_seen, "clutch never latched CLUTCH_HOLD")
        s = rt.teleop_snapshot()
        self.assertFalse(bool(s["recording_allowed"]))
        self.assertGreater(float(s["clutch_pause_start_t"]), 0.0)
        self.assertLess(float(np.max(np.abs(s["qd_cmd"]))), 1e-3)
        q_hold = np.asarray(s["q_cmd"], dtype=np.float64).copy()
        g_hold = float(s["grip_target"])
        self.assertTrue(py_br.clutch_mark_settled(now=float(s["clutch_pause_start_t"])))
        # Mirror the physically settled hold pose (stream-cut settle ~= q_hold).
        py_br.q_safe = q_hold.copy()

        # Wild leader motion while held: zero follower/gripper motion. The map
        # keeps tracking internally (J1 +-55 deg sweeps + gripper travel), and
        # the J5 source axis is swept back ~1200 deg to the baseline so the
        # release re-anchors within the per-axis offset caps.
        for k in range(250):
            t += 0.002
            if k % 10 == 0:
                l_w = list(l0)
                l_w[0] += 55.0 * math.sin(0.55 * k)
                l_w[2] -= 35.0 * math.sin(0.7 * k)
                l_w[3] += 40.0 * math.sin(0.9 * k)
                l_w[4] += (l_ramp_end[4] - l0[4]) * max(0.0, 1.0 - k / 200.0)
                l_w[6] += 45.0
                rt.teleop_push_leader_sample(l_w, t, True, 0)
                py_br.update(l_w, q_hold, now=t)
            rt.step_once_for_test(t)
            s = rt.teleop_snapshot()
            self.assertTrue(np.allclose(np.asarray(s["q_cmd"]), q_hold, atol=1e-9),
                            f"follower moved in CLUTCH_HOLD: {s['q_cmd']}")
            self.assertAlmostEqual(g_hold, float(s["grip_target"]), places=9,
                                   msg="grip target changed in CLUTCH_HOLD")
            self.assertFalse(bool(s["recording_allowed"]))
            self.assertTrue(bool(s["clutch_engaged"]))

        l_rel = list(l0)
        l_rel[0] += 30.0
        l_rel[6] = float(self.jm.joints[6]["leader_closed_deg"]) + 20.0
        rt.teleop_push_leader_sample(l_rel, t + 0.002, True, 0)
        py_br.update(l_rel, q_hold, now=t + 0.002)
        t += 0.002
        rt.step_once_for_test(t)
        self.assertTrue(bool(rt.teleop_snapshot()["clutch_engaged"]))
        rt.teleop_set_clutch(False)
        ok_py2, tag_py2 = py_br.set_clutch(False, now=t)
        self.assertEqual((True, "clutch_resume"), (ok_py2, tag_py2))
        t += 0.002
        rt.step_once_for_test(t)
        s2 = rt.teleop_snapshot()
        self.assertFalse(bool(s2["clutch_engaged"]))
        self.assertFalse(bool(s2["clutch_braking"]))
        self.assertTrue(bool(s2["clutch_offset_active"]))
        # Zero-jump release + <1e-12 offset parity vs the Python backend.
        self.assertLess(float(np.max(np.abs(np.asarray(s2["q_cmd"]) - q_hold))), 2e-3)
        self.assertLess(
            float(np.max(np.abs(py_br.clutch_offset_rad - np.asarray(s2["clutch_offset_rad"])))),
            1e-12, "C++/Python clutch offset parity broken")
        # 1:1 resume: +10 deg leader J1 -> same delta on follower J1.
        d_expect = float(self.jm.joints[0]["direction"]) * float(self.jm.joints[0]["scale"]) * math.radians(10.0)
        l_post = list(l_rel)
        l_post[0] += 10.0
        for k in range(400):
            t += 0.002
            if k % 10 == 0:
                rt.teleop_push_leader_sample(l_post, t, True, 0)
            rt.step_once_for_test(t)
        s3 = rt.teleop_snapshot()
        self.assertAlmostEqual(float(s3["q_cmd"][0]) - float(q_hold[0]), d_expect, delta=0.03)
        self.assertTrue(bool(s3["recording_allowed"]))
        self.assertEqual(0, int(rt.gil_acquires()))

        # H/freeze resets clutch state + stored offset (R/Y/disarm/fault share
        # resetClutch via their command handlers).
        rt.teleop_freeze()
        t += 0.002
        rt.step_once_for_test(t)
        s4 = rt.teleop_snapshot()
        self.assertFalse(bool(s4["clutch_engaged"]))
        self.assertFalse(bool(s4["clutch_braking"]))
        self.assertFalse(bool(s4["clutch_offset_active"]))
        self.assertTrue(np.allclose(np.asarray(s4["clutch_offset_rad"]), 0.0))

        # ---------- B. Per-axis offset caps on teleop_engage_relative.
        def _try_relative(axis: int, delta_deg: float):
            rt_b, _m = boot_rt_with_mock(self.flat, self.lo, self.hi, q0, freeze_plant=True)
            tb = 1.04
            q_tgt = q0.copy()
            q_tgt[axis] += math.radians(delta_deg)
            lb = leader_for_q(self.jm, q_tgt)
            rt_b.teleop_push_leader_sample(lb, tb, True, 0)
            for _ in range(80):
                tb += 0.002
                rt_b.step_once_for_test(tb)
                time.sleep(0.001)
            rt_b.teleop_engage_relative()
            ok = False
            for _ in range(150):
                tb += 0.002
                rt_b.step_once_for_test(tb)
                if int(rt_b.teleop_snapshot()["state"]) == 2:
                    ok = True
                    break
                time.sleep(0.001)
            return rt_b, ok

        rt_b, ok = _try_relative(1, 70.0)   # J2 +70 deg > 65 deg cap -> reject
        self.assertFalse(ok, "J2 70 deg offset must exceed the 65 deg cap")
        self.assertEqual(1, int(rt_b.teleop_snapshot()["state"]))
        self.assertFalse(bool(rt_b.teleop_snapshot()["clutch_offset_active"]))

        rt_b, ok = _try_relative(3, 80.0)   # J4 +80 deg <= 95 deg cap -> accept
        self.assertTrue(ok, "J4 80 deg offset must fit the 95 deg cap")
        s_b = rt_b.teleop_snapshot()
        self.assertTrue(bool(s_b["clutch_offset_active"]))
        self.assertTrue(np.allclose(np.asarray(s_b["q_cmd"]), q0, atol=1e-3),
                        "relative engage must be zero-jump at takeover")

        rt_b, ok = _try_relative(2, 55.0)   # J3 +55 deg <= 65 deg cap -> accept
        self.assertTrue(ok, "J3 55 deg offset must fit the 65 deg cap")

        # ---------- C. C++/Python <1e-12 parity: relative engage -> offset ->
        # precision-mode orthogonality over a leader sweep.
        py2 = TeleopSafetyBridge(
            self.tc, self.jm, joint_lo=self.lo, joint_hi=self.hi,
            fk_tcp_fn=self.planner.fk, full_cfg=self.cfg,
            T_hand_eye=np.eye(4), fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008, max_joint_vel=self.tc.max_joint_vel,
        )
        rt_u = make_rt(self.flat, self.lo, self.hi)
        mock_u = C.MockMotorAbi(6)
        rt_u.set_sink(mock_u.make_sink())
        # MotorSample.pos is float32 on the real ABI: q_safe_ inherits the
        # float32-rounded measurement during bootstrap ticks, so seed both
        # backends with the rounded pose or the hover-lock anchor diverges.
        q0f = np.asarray(q0, dtype=np.float32).astype(np.float64)
        for i in range(6):
            mock_u.set_state(i, float(q0f[i]), 0.0, 0.0, True)
        mock_u.set_freeze_plant(True)
        rt_u.teleop_set_enabled(True)
        rt_u.teleop_arm(q0f)
        py2.arm(q0f)
        tu = 1.0
        # Bootstrap the async collision checker (engage_relative is fail-closed
        # until the first probe check completes) and consume the ARM command.
        for _ in range(40):
            tu += 0.002
            rt_u.step_once_for_test(tu)
            time.sleep(0.001)
        ld_off = leader_for_q(
            self.jm, q0f + np.array([0.0, 0.0, 0.0, math.radians(80.0), 0.0, 0.0]))
        py_o = py2.update(ld_off, q0f, now=tu)
        cp_o = rt_u.teleop_step_bridge_pure(ld_off, q0f, tu)
        self.assertEqual("ALIGNING", py_o.state)
        self.assertEqual(1, int(cp_o["state"]))
        self.assertTrue(py2.engage_relative()[0])
        rt_u.teleop_engage_relative()
        py_o2 = py2.update(ld_off, q0f, now=tu + 0.02)
        cp_o = rt_u.teleop_step_bridge_pure(ld_off, q0f, tu + 0.02)
        self.assertEqual(2, int(cp_o["state"]))
        # The stored offset absorbs the takeover error on the same frame.
        self.assertLess(float(cp_o["align_err_deg"]), 1e-3)
        self.assertLess(float(py_o2.align_err_deg), 1e-3)

        q_cur = q0f.copy()
        t3 = tu + 0.02
        max_err = 0.0
        for k in range(80):
            t3 += 0.02
            ld = list(ld_off)
            ld[0] += 6.0 * math.sin(0.10 * k)
            ld[4] += 9.0 * math.sin(0.13 * k)
            ld[6] = float(self.jm.joints[6]["leader_closed_deg"]) + 20.0
            if k == 30:
                py2.toggle_precision_mode(True)
                rt_u.teleop_set_precision(True)
            if k == 50:
                py2.toggle_precision_mode(False)
                rt_u.teleop_set_precision(False)
            po = py2.update(ld, q_cur, now=t3)
            co = rt_u.teleop_step_bridge_pure(ld, q_cur, t3)
            self.assertEqual(2, int(co["state"]), f"tick {k} state {co['state']}")
            self.assertEqual(po.recording_allowed, bool(co["recording_allowed"]))
            max_err = max(max_err, float(np.max(np.abs(po.q_cmd - np.asarray(co["q_cmd"])))))
            self.assertAlmostEqual(float(co["grip_rad"]), float(po.grip_rad), places=13)
            q_cur = po.q_cmd.copy()
        self.assertLess(max_err, 1e-12,
                        f"clutch-offset 1:1 tracking parity broke at {max_err:g}")


if __name__ == "__main__":
    unittest.main()
