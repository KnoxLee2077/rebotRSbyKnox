"""Offline contract tests for the native teleop target-stream core."""
from __future__ import annotations

import json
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
from utils.teleop_bridge import JointMapCalibration, parse_teleop_config  # noqa: E402
from utils.teleop_native import build_flat_teleop_config  # noqa: E402


def make_flat_config():
    cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text())
    tc = parse_teleop_config(cfg["teleop"])
    mp = DEVARM / "config" / "calibration" / "teleop" / "leader_102_map.json"
    jm = JointMapCalibration(json.loads(mp.read_text()))
    lo = np.array([-2.9, -1.9, -1.9, -2.9, -1.9, -2.9], dtype=np.float64)
    hi = -lo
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
    return flat, lo, hi, jm


def make_rt(flat, lo, hi):
    urdf, pkg_dirs, _ = resolve_urdf(None)
    rt = C.RtLoopCore(str(urdf), str(get_end_effector_frame()), 6,
                      {"n": 6, "lo": lo, "hi": hi, "mode": "mit"})
    rt.teleop_configure(flat, list(pkg_dirs))
    return rt


class CppTeleopCoreParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flat, cls.lo, cls.hi, cls.jm = make_flat_config()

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
        q0 = np.zeros(6)
        for i in range(6):
            mock.set_state(i, float(q0[i]), 0.0, 0.0, True)
        mock.set_freeze_plant(True)
        rt.teleop_set_enabled(True)
        # Publish one measured probe before arming so the async collision guard
        # can complete its fail-closed bootstrap without disturbing the RT tick.
        rt.step_once_for_test(time.monotonic())
        deadline = time.time() + 1.0
        while time.time() < deadline:
            time.sleep(0.02)
            rt.step_once_for_test(time.monotonic())
            break
        rt.teleop_arm()
        rt.teleop_start_align()
        leader = [float(j["leader_zero_deg"]) for j in self.jm.joints]
        base = time.monotonic()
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
        rt = make_rt(self.flat, self.lo, self.hi)
        mock = C.MockMotorAbi(6)
        rt.set_sink(mock.make_sink())
        for i in range(6):
            mock.set_state(i, 0.0, 0.0, 0.0, True)
        mock.set_freeze_plant(False)
        rt.teleop_set_enabled(True)
        rt.teleop_arm()
        rt.teleop_start_align()
        rt.step_once_for_test(time.monotonic())
        time.sleep(0.30)
        rt.step_once_for_test(time.monotonic())
        leader = [float(j["leader_zero_deg"]) for j in self.jm.joints]
        leader[0] += 15.0
        base = time.monotonic()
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
        rt = make_rt(self.flat, self.lo, self.hi)
        mock = C.MockMotorAbi(6)
        rt.set_sink(mock.make_sink())
        for i in range(6):
            mock.set_state(i, 0.0, 0.0, 0.0, True)
        mock.set_freeze_plant(False)
        rt.teleop_set_enabled(True)
        rt.teleop_arm()
        rt.step_once_for_test(time.monotonic())
        rt.teleop_disarm()
        base = time.monotonic()
        final = None
        for k in range(1500):
            rt.step_once_for_test(base + k * 0.002)
            final = rt.teleop_snapshot()
            if int(final["state"]) == 0:
                break
        self.assertEqual(0, int(final["state"]), "disarm did not finish soft handoff")


if __name__ == "__main__":
    unittest.main()
