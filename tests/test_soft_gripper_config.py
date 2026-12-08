"""Offline regression tests for the 2026-12-07 Fin-Ray soft gripper integration."""
from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
if str(GRASP_ROOT) not in sys.path:
    sys.path.insert(0, str(GRASP_ROOT))

from utils.attitude_candidates import (  # noqa: E402
    apply_side_preset,
    compute_adaptive_pregrasp_offset_m,
    compute_direct_landing_backoff_m,
    parse_attitude_config,
)
from utils.camera_utils import load_config  # noqa: E402
from utils.container_place import (  # noqa: E402
    CylinderRimEstimate,
    InHandObjectEstimate,
    build_container_drop_poses,
    parse_container_place_config,
)
from utils.grasp_cfg import parse_side_reobserve_cfg  # noqa: E402
from utils.hand_servo_core import (  # noqa: E402
    EyeInHandTargetMapper,
    parse_hand_servo_config,
)
from utils.place_plan import parse_place_config  # noqa: E402
from utils.smolvla_client import parse_smolvla_hybrid_config  # noqa: E402
from utils.teleop_bridge import (  # noqa: E402
    JointMapCalibration,
    TeleopSafetyBridge,
    parse_teleop_config,
)
from utils.visual_servo_cfg import parse_servo_config  # noqa: E402


def _teleop_cal() -> JointMapCalibration:
    return JointMapCalibration({
        "schema_version": 1,
        "joints": [
            *[
                {
                    "leader_id": i,
                    "direction": 1.0,
                    "scale": 1.0,
                    "leader_zero_deg": 0.0,
                    "follower_zero_rad": 0.0,
                    "leader_range_deg": [-120.0, 120.0],
                    "follower_limit_rad": [-2.0, 2.0],
                }
                for i in range(6)
            ],
            {
                "leader_id": 6,
                "direction": 1.0,
                "scale": 1.0,
                "leader_zero_deg": 5.0,
                "follower_zero_rad": 0.0,
                "leader_range_deg": [-10.0, 70.0],
                "follower_limit_rad": [0.0, 5.30],
                "leader_closed_deg": 5.0,
                "leader_open_deg": 50.0,
            },
        ],
    })


class SoftGripperDefaultYamlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config(GRASP_ROOT / "config" / "default.yaml")

    def test_shipped_finray_values_and_parsers(self) -> None:
        rs = self.cfg["robot"]["gripper"]["rs"]
        self.assertAlmostEqual(float(rs["close_torque"]), 1.0)
        self.assertAlmostEqual(float(rs["angle_open"]), 5.408)
        self.assertAlmostEqual(float(rs["tau_max"]), 1.5)

        g = self.cfg["grasp_pipeline"]["grasp"]
        self.assertAlmostEqual(float(g["finger_half_span_m"]), 0.045)
        self.assertAlmostEqual(float(g["fingertip_beyond_tcp_m"]), 0.029)
        self.assertAlmostEqual(float(g["ik_candidates"]["finger_len_m"]), 0.088)
        self.assertAlmostEqual(float(g["attitude_select"]["finger_half_thickness_m"]), 0.008)

        ps = g["attitude_select"]["param_sweep"]
        self.assertAlmostEqual(float(ps["pregrasp_offset_m"]), 0.080)
        self.assertAlmostEqual(float(ps["forward_push_m"]), 0.0)
        self.assertAlmostEqual(float(ps["pregrasp_offset_min_m"]), 0.062)
        self.assertAlmostEqual(float(ps["pregrasp_high_block_min_m"]), 0.066)

        reobs = parse_side_reobserve_cfg(g.get("reobserve"))
        self.assertAlmostEqual(float(reobs["direct_land_max_m"]), 0.092)
        self.assertEqual(reobs["side_mode"], "reobserve")

        vs = parse_servo_config(g.get("visual_servo"))
        self.assertEqual(vs.finger_gap_px, ((491.0, 425.0), (847.0, 425.0)))

        g_auto = copy.deepcopy(g)
        apply_side_preset(g_auto, preset="auto")
        att = parse_attitude_config(g_auto)
        self.assertIsNotNone(att.param_sweep)
        self.assertAlmostEqual(float(att.param_sweep["pregrasp_offset_m"]), 0.080)
        self.assertAlmostEqual(float(att.param_sweep["forward_push_m"]), 0.0)

        pcfg = parse_place_config(self.cfg, project_root=GRASP_ROOT)
        self.assertEqual(pcfg.closed_loop.self_occlusion_center_px_720, (670.0, 540.0))
        self.assertEqual(pcfg.closed_loop.self_occlusion_half_xy_px_720, (125.0, 110.0))
        self.assertEqual(pcfg.container.finger_box_x_range_m, (-0.065, 0.032))
        self.assertAlmostEqual(pcfg.container.finger_pad_thickness_m, 0.028)
        self.assertAlmostEqual(pcfg.container.finger_z_half_m, 0.017)

        self.assertFalse(parse_hand_servo_config(self.cfg.get("hand_servo")).enabled)

        teleop_raw = self.cfg["teleop"]
        self.assertAlmostEqual(float(teleop_raw["gripper_move_tau_limit_nm"]), 1.0)
        self.assertAlmostEqual(float(teleop_raw["gripper_hold_tau_limit_nm"]), 0.7)
        self.assertFalse(parse_teleop_config(self.cfg.get("teleop")).enabled)
        self.assertFalse(parse_smolvla_hybrid_config(self.cfg.get("smolvla_hybrid")).enabled)


class FloorDropConfigWiringTests(unittest.TestCase):
    def test_container_drop_poses_respects_fingertip_beyond_tcp(self) -> None:
        ccfg = parse_container_place_config(None)
        rim = CylinderRimEstimate(
            ok=True, reason="ok", center_xy_m=(0.36, -0.18), radius_m=0.043,
            z_rim_m=0.100, inlier_count=200, arc_span_deg=180.0,
            residual_mad_m=0.001, cavity_high_frac=0.0, cavity_fill_warn=False,
        )
        obj = InHandObjectEstimate(
            present=True, reason="ok", n_pts=50,
            points_tcp_m=np.array([[0.005, 0.0, 0.0]], dtype=np.float64),
            center_tcp_m=np.array([0.005, 0.0, 0.0], dtype=np.float64),
            protrusion_below_tcp_m=0.005, horiz_radius_m=0.015, clearance_m=0.020,
        )
        p_old = build_container_drop_poses(
            rim, obj, 0.0, ccfg, target_tilt_deg=20.0,
            fingertip_beyond_tcp_m=0.005, finger_half_thickness_m=0.008,
        )
        p_fin = build_container_drop_poses(
            rim, obj, 0.0, ccfg, target_tilt_deg=20.0,
            fingertip_beyond_tcp_m=0.029, finger_half_thickness_m=0.008,
        )
        self.assertTrue(p_old.ok and p_fin.ok)
        self.assertGreater(p_fin.tip_floor_drop_m, p_old.tip_floor_drop_m + 0.020)
        self.assertGreater(p_fin.z_tcp_release_m, p_old.z_tcp_release_m)

        for bad in (-0.001, float("nan"), True):
            with self.assertRaises(ValueError):
                build_container_drop_poses(rim, obj, 0.0, ccfg, fingertip_beyond_tcp_m=bad)
            with self.assertRaises(ValueError):
                build_container_drop_poses(rim, obj, 0.0, ccfg, finger_half_thickness_m=bad)

    def test_hand_servo_mapper_reads_full_cfg_with_zero_default_when_none(self) -> None:
        hcfg = parse_hand_servo_config(None)
        T_he = np.eye(4, dtype=np.float64)
        mapper_none = EyeInHandTargetMapper(hcfg, T_he, full_cfg=None)
        self.assertAlmostEqual(mapper_none.fingertip_beyond_tcp_m, 0.0)
        self.assertAlmostEqual(mapper_none.finger_half_thickness_m, 0.008)

        cfg = load_config(GRASP_ROOT / "config" / "default.yaml")
        mapper_cfg = EyeInHandTargetMapper(hcfg, T_he, full_cfg=cfg)
        self.assertAlmostEqual(mapper_cfg.fingertip_beyond_tcp_m, 0.029)
        self.assertAlmostEqual(mapper_cfg.finger_half_thickness_m, 0.008)

        # Vertical tool_x = [0, 0, -1]: tip drop is 29 mm + extra_margin 40 mm = 69 mm floor.
        R_down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        T_tcp_low = np.eye(4, dtype=np.float64)
        T_tcp_low[:3, :3] = R_down
        T_tcp_low[:3, 3] = [0.30, 0.0, 0.055]
        T_cam_low = T_tcp_low @ T_he
        T_cam_low[2, 3] = 0.25  # keep camera above camera_min_z_m

        self.assertNotIn("z_floor", mapper_none._violations(T_cam_low, T_tcp_low))
        self.assertIn("z_floor", mapper_cfg._violations(T_cam_low, T_tcp_low))
        _tc, T_proj, bad = mapper_cfg._project_pose_to_workspace(
            np.array([0.30, 0.0, 0.35]), T_cam_low, T_tcp_low,
        )
        self.assertEqual(bad, [])
        self.assertGreaterEqual(float(T_proj[2, 3]), 0.029 + float(hcfg.floor_extra_margin_m) - 1e-9)

    def test_teleop_bridge_uses_fingertip_beyond_and_half_thickness(self) -> None:
        cfg = load_config(GRASP_ROOT / "config" / "default.yaml")
        tcfg = parse_teleop_config(cfg.get("teleop"))
        cal = _teleop_cal()
        T_down = np.eye(4, dtype=np.float64)
        T_down[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        # Midpoint between old 5 mm and Fin-Ray 29 mm fingertip drop above margin:
        T_down[:3, 3] = [0.35, 0.0, 0.017 + float(tcfg.floor_extra_margin_m)]
        T_he = np.eye(4, dtype=np.float64)
        T_he[2, 3] = -0.20  # keep camera high enough so only z_floor triggers

        br_old = TeleopSafetyBridge(
            tcfg, cal, joint_lo=[-3.0] * 6, joint_hi=[3.0] * 6,
            fk_tcp_fn=lambda _q: T_down, full_cfg=None, T_hand_eye=T_he,
            fingertip_beyond_tcp_m=0.005, finger_half_thickness_m=0.008,
        )
        br_fin = TeleopSafetyBridge(
            tcfg, cal, joint_lo=[-3.0] * 6, joint_hi=[3.0] * 6,
            fk_tcp_fn=lambda _q: T_down, full_cfg=cfg, T_hand_eye=T_he,
            fingertip_beyond_tcp_m=0.029,
        )
        self.assertAlmostEqual(br_fin.finger_half_thickness_m, 0.008)
        self.assertNotIn("z_floor", br_old._q_safety_violations(np.zeros(6)))
        self.assertIn("z_floor", br_fin._q_safety_violations(np.zeros(6)))

    def test_finray_pregrasp_backoff_front_clearance(self) -> None:
        tilt = math.radians(60.0)
        off = compute_adaptive_pregrasp_offset_m(
            default_offset_m=0.080,
            front_clear_m=0.010,
            tilt_rad=tilt,
            heading_offset_rad=0.0,
            open_axis="short",
            jaw_width_m=0.030,
            object_length_m=0.060,
            block_height_m=0.030,
            forward_push_m=0.0,
            fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008,
            offset_min_m=0.062,
            high_block_min_m=0.066,
        )
        # Check horizontal front clearance from Fin-Ray tip at pregrasp
        horiz_tip_back = (off - 0.029) * math.sin(tilt) - 0.008 * math.cos(tilt)
        front_clear = horiz_tip_back - 0.030  # half of 60 mm block
        self.assertGreaterEqual(front_clear, 0.010 - 1e-9)

        d_land, _extra = compute_direct_landing_backoff_m(
            d_cand_m=off,
            tilt_rad=tilt,
            heading_offset_rad=0.0,
            open_axis="short",
            jaw_width_m=0.030,
            object_length_m=0.060,
            block_height_m=0.030,
            forward_push_m=0.0,
            fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008,
            front_clear_m=0.020,
            land_max_m=0.092,
        )
        horiz_land_back = (d_land - 0.029) * math.sin(tilt) - 0.008 * math.cos(tilt)
        self.assertGreaterEqual(horiz_land_back - 0.030, 0.020 - 1e-9)

    def test_urdf_mesh_assets_global_black_soft_gripper_override(self) -> None:
        import struct
        from utils.urdf_mesh_assets import UrdfMeshAssets

        u = UrdfMeshAssets()
        m = u.manifest
        self.assertEqual((m["link_count"], m["visual_count"], m["mesh_count"]), (10, 25, 25))
        self.assertEqual(m.get("gripper_variant"), "soft_finray_black")

        by_link = {row["name"]: row["visuals"] for row in m["links"]}
        end_ids = {v["mesh_id"]: v for v in by_link["gripper_end"]}
        left_ids = {v["mesh_id"]: v for v in by_link["gripper_left"]}
        right_ids = {v["mesh_id"]: v for v in by_link["gripper_right"]}

        self.assertIn("rail_base_2_3", end_ids)
        self.assertNotIn("pla7_green", end_ids)
        self.assertIn("soft_gripper_left", left_ids)
        self.assertNotIn("pla_left", left_ids)
        self.assertIn("soft_gripper_right", right_ids)
        self.assertNotIn("pla_right", right_ids)

        for mid, vis in (
            ("rail_base_2_3", end_ids["rail_base_2_3"]),
            ("soft_gripper_left", left_ids["soft_gripper_left"]),
            ("soft_gripper_right", right_ids["soft_gripper_right"]),
        ):
            self.assertLess(max(vis["rgba"][:3]), 0.15, f"{mid} must be matte black: {vis['rgba']}")
            raw = u.mesh_bytes(mid)
            self.assertGreater(len(raw), 84)
            n_tris = struct.unpack("<I", raw[80:84])[0]
            self.assertEqual(84 + n_tris * 50, len(raw))

        # Stock opt-out cleanly restores original URDF STLs.
        u_stock = UrdfMeshAssets(use_soft_gripper=False)
        m_stock = u_stock.manifest
        self.assertEqual(m_stock.get("gripper_variant"), "stock_urdf")
        stock_end = {v["mesh_id"] for v in {r["name"]: r["visuals"] for r in m_stock["links"]}["gripper_end"]}
        self.assertIn("pla7_green", stock_end)


if __name__ == "__main__":
    unittest.main()
