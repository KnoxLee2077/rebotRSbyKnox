"""Offline verification that teleop allows light Fin-Ray tabletop touch while preserving floor safety."""
from __future__ import annotations

import json
import math
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
TOOLS = REPO / "tools"
for p in (str(DEVARM), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cpp_core import _rebot_cpp_core as C  # noqa: E402
from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame  # noqa: E402
import teleop_collect  # noqa: E402
from utils.base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m  # noqa: E402
from utils.rs_kinematics.model import resolve_urdf  # noqa: E402
from utils.teleop_bridge import (  # noqa: E402
    JointMapCalibration,
    TeleopSafetyBridge,
    parse_teleop_config,
)
from utils.teleop_native import build_flat_teleop_config  # noqa: E402


# Mid-reach URDF poses (tcp_x ~ 0.31..0.39 m) verified against IkPlannerCore FK + hand_eye.npz
Q_HOVER = np.array([0.0, 1.2397, 0.6941, -0.55, 0.0, 0.0], dtype=np.float64)   # tip_z ~ +25.0 mm
Q_TOUCH = np.array([0.0, 1.7162, 1.0706, -0.55, 0.0, 0.0], dtype=np.float64)   # tip_z ~  -0.03 mm
Q_DEEP = np.array([0.0, 1.5176, 0.7412, -0.325, 0.0, 0.0], dtype=np.float64)   # tip_z ~ -15.1 mm


def _leader_for_q(jm: JointMapCalibration, q: np.ndarray, grip_deg: float | None = None) -> list[float]:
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


def _tip_z_m(planner: C.IkPlannerCore, q: np.ndarray) -> float:
    T = np.asarray(planner.fk(q), dtype=np.float64).reshape(4, 4)
    dtip = float(fingertip_floor_drop_m(T[:3, :3], 0.029, 0.008))
    dpalm = float(palm_housing_floor_drop_m(T[:3, :3]))
    return float(T[2, 3] - max(dtip, dpalm))


class TeleopFloorTouchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        cls.tc = parse_teleop_config(cls.cfg["teleop"])
        mp = DEVARM / "config" / "calibration" / "teleop" / "leader_102_map.json"
        cls.jm = JointMapCalibration(json.loads(mp.read_text(encoding="utf-8")))
        cls.T_he = np.asarray(
            np.load(DEVARM / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz")["T_result"],
            dtype=np.float64,
        )
        cls.lo = np.array([-2.9, 0.0, 0.0, -2.9, -1.9, -2.9], dtype=np.float64)
        cls.hi = np.array([2.9, math.pi, math.pi, 2.9, 1.9, 2.9], dtype=np.float64)
        cls.urdf, cls.pkg_dirs, _ = resolve_urdf(None)
        cls.planner = C.IkPlannerCore(str(cls.urdf), str(get_end_effector_frame()), 6, {}, 0.0)

    def _make_py_bridge(self, *, cfg_override: dict | None = None) -> TeleopSafetyBridge:
        cfg = cfg_override if cfg_override is not None else self.cfg
        tc = parse_teleop_config(cfg["teleop"])
        return TeleopSafetyBridge(
            tc,
            self.jm,
            joint_lo=self.lo,
            joint_hi=self.hi,
            fk_tcp_fn=self.planner.fk,
            full_cfg=cfg,
            T_hand_eye=self.T_he,
            fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008,
            max_joint_vel=tc.max_joint_vel,
        )

    def test_default_yaml_allows_tabletop_touch_without_altering_grasp_or_vla(self):
        self.assertAlmostEqual(float(self.cfg["teleop"]["table_z_m"]), -0.006, places=6)
        self.assertAlmostEqual(float(self.cfg["teleop"]["floor_extra_margin_m"]), 0.004, places=6)
        self.assertAlmostEqual(self.tc.table_z_m, -0.006, places=6)
        self.assertAlmostEqual(self.tc.floor_extra_margin_m, 0.004, places=6)
        self.assertAlmostEqual(self.tc.table_z_m + self.tc.floor_extra_margin_m, -0.002, places=6)
        self.assertTrue(bool(self.tc.wall_slide_mode))
        # Soft-gripper CAD envelope & automatic grasp tabletop defaults remain untouched
        self.assertAlmostEqual(
            float(self.cfg["grasp_pipeline"]["grasp"]["fingertip_beyond_tcp_m"]), 0.029, places=6
        )
        self.assertAlmostEqual(
            float(self.cfg["grasp_pipeline"]["grasp"]["attitude_select"]["finger_half_thickness_m"]),
            0.008,
            places=6,
        )

    def test_python_bridge_allows_z0_touch_and_blocks_deep_plunge_with_wall_slide(self):
        # Verify old (0.0, 0.010) blocked Q_TOUCH while new (-0.002, 0.0) allows it cleanly
        old_cfg = json.loads(json.dumps(self.cfg))
        old_cfg["teleop"]["table_z_m"] = 0.0
        old_cfg["teleop"]["floor_extra_margin_m"] = 0.010
        br_old = self._make_py_bridge(cfg_override=old_cfg)
        v_old, _, _ = br_old._eval_safety(Q_TOUCH)
        self.assertIn("z_floor", v_old)

        br = self._make_py_bridge()
        self.assertLessEqual(_tip_z_m(self.planner, Q_TOUCH), 0.0005)
        v_touch, _, _ = br._eval_safety(Q_TOUCH)
        self.assertEqual([], v_touch)
        v_deep, _, _ = br._eval_safety(Q_DEEP)
        self.assertEqual(["z_floor"], v_deep)

        br.arm(Q_HOVER)
        now = 10.0
        out = br.update(_leader_for_q(self.jm, Q_HOVER), Q_HOVER, now=now)
        self.assertEqual("ACTIVE", out.state)

        l_touch = _leader_for_q(self.jm, Q_TOUCH)
        for _ in range(120):
            now += 0.02
            out = br.update(l_touch, out.q_cmd, now=now)
            self.assertEqual("ACTIVE", out.state)
        self.assertLessEqual(_tip_z_m(self.planner, out.q_cmd), 0.001)
        self.assertNotIn("z_floor", out.violations)

        # Pushing deeper + sliding J1 laterally: vertical plunge stops near z_floor while J1 still slides
        q_deep_slide = Q_DEEP.copy()
        q_deep_slide[0] += 0.30
        l_deep_slide = _leader_for_q(self.jm, q_deep_slide)
        saw_floor_clamp = False
        floor_lim = float(self.tc.table_z_m + self.tc.floor_extra_margin_m)
        for _ in range(100):
            now += 0.02
            out = br.update(l_deep_slide, out.q_cmd, now=now)
            self.assertEqual("ACTIVE", out.state)
            self.assertGreaterEqual(_tip_z_m(self.planner, out.q_cmd), floor_lim - 0.0008)
            if "z_floor" in out.violations:
                saw_floor_clamp = True
        self.assertTrue(saw_floor_clamp)
        self.assertGreater(float(out.q_cmd[0]), 0.10, "wall_slide_mode failed to slide XY near floor")

        # Lifting back up escapes monotonically above tabletop
        l_hover = _leader_for_q(self.jm, Q_HOVER)
        for _ in range(80):
            now += 0.02
            out = br.update(l_hover, out.q_cmd, now=now)
        self.assertGreater(_tip_z_m(self.planner, out.q_cmd), 0.015)

    def test_cpp_safety_gate_allows_z0_touch_and_clamps_below_floor(self):
        cbox = (self.cfg.get("scene_3d") or {}).get("camera_box_tcp") or {}
        jerk = self.cfg["robot"]["motion_limits"]["max_joint_jerk_rad_s3"]
        acc = [self.tc.max_joint_acc_arm] * 3 + [self.tc.max_joint_acc_wrist] * 3
        tc = parse_teleop_config(self.cfg["teleop"])
        if tc.gripper_open_max_rad is None:
            tc.gripper_open_max_rad = float(self.jm.joints[6]["follower_limit_rad"][1])
        flat = build_flat_teleop_config(
            tc=tc,
            joint_map_entries=self.jm.joints,
            joint_lo=self.lo,
            joint_hi=self.hi,
            max_joint_vel=tc.max_joint_vel,
            max_joint_acc=acc,
            max_joint_jerk=jerk,
            T_hand_eye=self.T_he,
            T_he_comp=np.eye(4),
            cam_box_size_m=cbox["size_m"],
            cam_box_offset_m=cbox["center_offset_from_cam_m"],
            fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008,
            palm_half_z_m=0.034,
            palm_back_x_m=0.083,
        )
        rt = C.RtLoopCore(
            str(self.urdf),
            str(get_end_effector_frame()),
            6,
            {"n": 6, "lo": self.lo, "hi": self.hi, "mode": "mit"},
        )
        rt.teleop_configure(flat, list(self.pkg_dirs))
        mock_abi = C.MockMotorAbi(6)
        rt.set_sink(mock_abi.make_sink())
        for i in range(6):
            mock_abi.set_state(i, float(Q_HOVER[i]), 0.0, 0.0, True)
        mock_abi.set_freeze_plant(True)
        rt.teleop_set_enabled(True)
        rt.teleop_arm(Q_HOVER)
        rt.step_once_for_test(1.0)
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            time.sleep(0.002)
            rt.step_once_for_test(1.002)
            if rt.teleop_snapshot() is not None:
                break

        t = 1.02
        l_hover = _leader_for_q(self.jm, Q_HOVER)
        rt.teleop_push_leader_sample(l_hover, t, True, 0)
        rt.step_once_for_test(t)
        self.assertEqual(2, int(rt.teleop_snapshot()["state"]))

        # Descend smoothly to fingertip tabletop contact at z ~ 0.0
        l_touch = _leader_for_q(self.jm, Q_TOUCH)
        for k in range(1, 900):
            t += 0.002
            sn = rt.teleop_snapshot()
            for i in range(6):
                mock_abi.set_state(i, float(sn["q_cmd"][i]), float(sn["qd_cmd"][i]), 0.0, True)
            if k % 10 == 0:
                rt.teleop_push_leader_sample(l_touch, t, True, 0)
            rt.step_once_for_test(t)
        sn_touch = rt.teleop_snapshot()
        self.assertEqual(2, int(sn_touch["state"]))
        q_reached = np.asarray(sn_touch["q_cmd"], dtype=np.float64)
        self.assertLessEqual(_tip_z_m(self.planner, q_reached), 0.001, f"failed to touch z=0: {_tip_z_m(self.planner, q_reached)}")
        self.assertEqual(0, int(sn_touch["violations"]) & (1 << 1), f"unexpected z_floor block at touch: {sn_touch}")

        # Push below floor + J1 lateral slide -> hard Z clamp near -2 mm while J1 slides freely
        q_deep_slide = Q_DEEP.copy()
        q_deep_slide[0] += 0.30
        l_deep_slide = _leader_for_q(self.jm, q_deep_slide)
        saw_floor = False
        for k in range(1, 800):
            t += 0.002
            sn = rt.teleop_snapshot()
            for i in range(6):
                mock_abi.set_state(i, float(sn["q_cmd"][i]), float(sn["qd_cmd"][i]), 0.0, True)
            if k % 10 == 0:
                rt.teleop_push_leader_sample(l_deep_slide, t, True, 0)
            rt.step_once_for_test(t)
            sn = rt.teleop_snapshot()
            self.assertEqual(2, int(sn["state"]))
            if int(sn["violations"]) & (1 << 1):
                saw_floor = True
            self.assertGreaterEqual(
                _tip_z_m(self.planner, np.asarray(sn["q_cmd"], dtype=np.float64)),
                (tc.table_z_m + tc.floor_extra_margin_m) - 0.0008,
            )
        self.assertTrue(saw_floor, "C++ TV_FLOOR guard did not engage during deep plunge")
        self.assertGreater(float(rt.teleop_snapshot()["q_cmd"][0]), 0.10)

        # Pull upward -> monotonic escape back above tabletop
        for k in range(1, 600):
            t += 0.002
            sn = rt.teleop_snapshot()
            for i in range(6):
                mock_abi.set_state(i, float(sn["q_cmd"][i]), float(sn["qd_cmd"][i]), 0.0, True)
            if k % 10 == 0:
                rt.teleop_push_leader_sample(l_hover, t, True, 0)
            rt.step_once_for_test(t)
        self.assertGreater(_tip_z_m(self.planner, np.asarray(rt.teleop_snapshot()["q_cmd"], dtype=np.float64)), 0.015)
        self.assertEqual(0, int(rt.gil_acquires()))

    def test_cli_table_z_m_and_floor_margin_mm_sim_only_and_fail_closed(self):
        self.assertEqual(
            0,
            teleop_collect.main(["--sim-only", "--handoff-mode", "ready", "--vel-scale", "0.45"]),
        )
        self.assertEqual(
            0,
            teleop_collect.main(["--sim-only", "--table-z-m", "-0.005", "--floor-margin-mm", "3.0"]),
        )
        self.assertEqual(
            0,
            teleop_collect.main(["--sim-only", "--map", "config/calibration/teleop/leader_102_map.json"]),
        )

        captured_teleop = {}
        orig_validate = teleop_collect.validate_teleop_startup

        def _spy_validate(cfg, **kwargs):
            captured_teleop.update(dict(cfg.get("teleop") or {}))
            return orig_validate(cfg, **kwargs)

        with mock.patch.object(teleop_collect, "validate_teleop_startup", side_effect=_spy_validate):
            rc = teleop_collect.main(["--sim-only", "--table-z-m", "-0.004", "--floor-margin-mm", "2.5"])
        self.assertEqual(0, rc)
        self.assertAlmostEqual(float(captured_teleop["table_z_m"]), -0.004, places=9)
        self.assertAlmostEqual(float(captured_teleop["floor_extra_margin_m"]), 0.0025, places=9)

        for bad_argv in (
            ["--sim-only", "--table-z-m", "nan"],
            ["--sim-only", "--table-z-m", "-0.25"],
            ["--sim-only", "--table-z-m", "0.25"],
            ["--sim-only", "--floor-margin-mm", "-0.5"],
            ["--sim-only", "--floor-margin-mm", "inf"],
            ["--sim-only", "--floor-margin-mm", "151.0"],
        ):
            self.assertEqual(2, teleop_collect.main(bad_argv), f"expected exit 2 for {bad_argv}")


if __name__ == "__main__":
    unittest.main()
