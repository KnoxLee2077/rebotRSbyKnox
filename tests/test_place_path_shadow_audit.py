"""Offline regression suite for taskbook 20261130-01.

Covers the camera-bracket geometry fixes, narrow held-object exemptions,
sparse-trajectory interpolation, full-OBB voxel intersection, blind-zone
honesty, tri-state shadow semantics, low tray edges/inflation, and CLI
fail-closed contracts without touching CAN, motors or cameras.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
SDK_ROOT = REPO_ROOT / "reference" / "reBotArm_control_py"
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(SDK_ROOT))

import scripts.analysis.place_path_shadow_audit as audit_cli  # noqa: E402
from utils.arm_planner import (  # noqa: E402
    PROVISIONAL_CAM_BRACKET_BOX_LINK6,
    STEP_BRACKET_ONLY_LINK6,
    ArmPlanner,
    MotionLimits,
)
from utils.ik_geometry import FingerGeom  # noqa: E402
from utils.place_plan import (  # noqa: E402
    TRISTATE_FREE,
    TRISTATE_OCC,
    TRISTATE_UNKNOWN_UNSEEN,
    audit_trajectory_corridor,
    build_planning_tristate_grid,
    _build_audit_collision_model,
    _collision_hits_with_cm,
    _swept_part_templates,
    _world_part_boxes,
)
from utils.rs_kinematics import Scene  # noqa: E402


def _planner(enabled: bool = True) -> ArmPlanner:
    return ArmPlanner(
        np.eye(4),
        MotionLimits(),
        FingerGeom(half_span_m=0.04, beyond_tcp_m=0.0, finger_len_m=0.042, half_thickness_m=0.008),
        lambda x, y: 0.0,
        collision_cfg={
            "enabled": enabled,
            "sample_step_deg": 1.0,
            "camera_bracket": PROVISIONAL_CAM_BRACKET_BOX_LINK6,
        },
    )


def _q_low() -> np.ndarray:
    return np.deg2rad(np.array([40.9, 132.5, 109.5, -66.8, -2.4, -49.9], dtype=np.float64))


def _q_high() -> np.ndarray:
    return np.deg2rad(np.array([40.0, 80.0, 80.0, 0.0, 40.0, 0.0], dtype=np.float64))


def _q_side_short() -> np.ndarray:
    return np.deg2rad(np.array([66.2, 116.2, 38.2, 39.0, 59.2, 33.0], dtype=np.float64))


def _T_offset(xyz) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


def _free_grid():
    return audit_cli._external_grid()[0]


def _mark_occ(grid, xyz) -> tuple[int, int, int]:
    return audit_cli._mark_occ_at_world(grid, xyz)


class TestPlacePathShadowAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.planner = _planner(enabled=True)

    def test01_attach_bracket_four_bug_regressions(self) -> None:
        planner = self.planner
        self.assertTrue(planner._ensure_collision_model(), planner._col_error)
        cm = planner._cm
        gid = cm.geom.getGeometryId("camera_bracket")
        go = cm.geom.geometryObjects[gid]
        expected = np.asarray(PROVISIONAL_CAM_BRACKET_BOX_LINK6["size_m"], dtype=np.float64) / 2.0
        np.testing.assert_allclose(np.asarray(go.geometry.halfSide), expected, atol=1e-12)
        self.assertNotEqual(tuple(expected), tuple(expected / 2.0))
        self.assertEqual(planner._col_robot.model.names[int(go.parentJoint)], "joint6")
        self.assertEqual(len(cm.gdata.oMg), int(cm.geom.ngeoms))
        self.assertEqual(tuple(STEP_BRACKET_ONLY_LINK6["size_m"]), (0.1144, 0.0480, 0.0629))

        for q in (_q_low(), _q_high()):
            self.assertEqual([], planner._collision_check_q(q, None, "all"))
        zero_hits = planner._collision_check_q(np.zeros(6), None, "all")
        self.assertTrue(any("camera_bracket" in h for h in zero_hits), str(zero_hits))
        q_bad = np.deg2rad(np.array([-96.4, 169.5, 65.7, -71.0, 23.2, 153.7]))
        table_hits = planner._collision_check_q(q_bad, Scene.tabletop(0.0), "all")
        self.assertTrue(any("table" in h and "link5" in h for h in table_hits), str(table_hits))

    def test02_held_object_narrow_exemption(self) -> None:
        planner = self.planner
        q = _q_high()
        held_size = (0.03, 0.03, 0.03)
        cm, _robot, err = _build_audit_collision_model(planner, None, held_size, _T_offset((0.05, 0.0, 0.0)))
        self.assertIsNone(err)
        normal_hits = _collision_hits_with_cm(planner, cm, q, None)
        self.assertEqual([], normal_hits, str(normal_hits))

        active = set(int(v) for v in cm.active)
        pair_state = {}
        for idx, pair in enumerate(cm.geom.collisionPairs):
            a = cm.geom.geometryObjects[pair.first].name
            b = cm.geom.geometryObjects[pair.second].name
            if "held_object" in (a, b):
                other = b if a == "held_object" else a
                pair_state[other] = idx in active
        self.assertFalse(pair_state.get("gripper_left_0", True))
        self.assertFalse(pair_state.get("gripper_right_0", True))
        self.assertTrue(pair_state.get("gripper_end_0", False))
        self.assertTrue(pair_state.get("camera_bracket", False))
        self.assertTrue(pair_state.get("link5_0", False))

        cm_back, _r, err = _build_audit_collision_model(planner, None, held_size, _T_offset((-0.08, 0.0, 0.0)))
        self.assertIsNone(err)
        back_hits = _collision_hits_with_cm(planner, cm_back, q, None)
        self.assertTrue(any("gripper_end_0<->held_object" in h for h in back_hits), str(back_hits))

        cm_bracket, _r, err = _build_audit_collision_model(planner, None, held_size, _T_offset((-0.10, 0.0, 0.08)))
        self.assertIsNone(err)
        bracket_hits = _collision_hits_with_cm(planner, cm_bracket, q, None)
        self.assertTrue(any("camera_bracket<->held_object" in h for h in bracket_hits), str(bracket_hits))

    def test03_sparse_trajectory_midpoint_collision_is_blocked(self) -> None:
        planner = self.planner
        self.assertTrue(planner._ensure_collision_model(), planner._col_error)
        q0, q1 = _q_side_short(), _q_high()
        qm = 0.5 * (q0 + q1)
        center_mid = audit_cli._audit_part_centers(planner, qm)["camera_bracket"]
        scene = Scene()
        T_obs = np.eye(4, dtype=np.float64)
        T_obs[:3, 3] = center_mid
        scene.add_box("block", [0.025, 0.025, 0.025], T_obs)
        self.assertEqual([], planner._collision_check_q(q0, scene, "all"))
        self.assertEqual([], planner._collision_check_q(q1, scene, "all"))
        self.assertTrue(planner._collision_check_q(qm, scene, "all"))

        pts = np.stack([q0, q1])
        ok_legacy, info_legacy = planner.check_collision_traj(
            pts, scene, "all", step_deg=2.0, fail_on_unchecked=True, interpolate=False,
        )
        ok_dense, info_dense = planner.check_collision_traj(
            pts, scene, "all", step_deg=2.0, fail_on_unchecked=True, interpolate=True,
        )
        self.assertTrue(ok_legacy, str(info_legacy))
        self.assertFalse(ok_dense, str(info_dense))
        self.assertGreater(info_dense["first_sample"], 0)
        self.assertLess(info_dense["first_sample"], info_dense["checked"] - 1)

        grid = _free_grid()
        _mark_occ(grid, center_mid)
        report = audit_trajectory_corridor(pts, planner, grid, step_deg=2.0)
        self.assertEqual("BLOCKED", report.corridor_verdict)
        self.assertEqual("BLOCKED", report.overall_verdict)
        self.assertGreater(report.occ_hits, 0)
        self.assertGreater(report.densified_samples, 2)

    def test04_obb_full_intersection_finds_interior_voxel(self) -> None:
        planner = self.planner
        q = _q_low()
        grid = _free_grid()
        cm, _robot, err = _build_audit_collision_model(planner, None, None, None)
        self.assertIsNone(err)
        parts = _swept_part_templates(cm, False)
        _R, center, _size, corners = _world_part_boxes(cm, parts, q)["camera_bracket"]
        corner_states = []
        for corner in corners:
            idx = np.floor((corner - grid.origin_m) / grid.voxel_size_m).astype(int)
            self.assertTrue(np.all(idx >= 0) and np.all(idx < np.asarray(grid.grid.shape)))
            corner_states.append(int(grid.grid[tuple(idx)]))
        self.assertEqual([TRISTATE_FREE] * 8, corner_states)
        center_idx = _mark_occ(grid, center)
        self.assertEqual(TRISTATE_OCC, int(grid.grid[center_idx]))

        report = audit_trajectory_corridor(np.stack([q, q]), planner, grid)
        self.assertEqual("BLOCKED", report.corridor_verdict)
        self.assertGreater(report.occ_hits, 0)
        self.assertGreater(report.per_part_stats["camera_bracket"]["occ_hits"], 0)

    def test05_wrist_self_blindness_is_honest_unknown_not_pass(self) -> None:
        planner = self.planner
        q = _q_low()
        fixed = audit_trajectory_corridor(np.stack([q, q]), planner, _free_grid())
        self.assertEqual("PASS", fixed.rigid_verdict)
        self.assertEqual("PASS", fixed.corridor_verdict)
        self.assertEqual("PASS", fixed.overall_verdict)

        centers = audit_cli._audit_part_centers(planner, q)
        T_wrist = np.eye(4, dtype=np.float64)
        T_wrist[:3, 3] = centers["camera_bracket"]
        T_wrist[:3, :3] = np.diag([1.0, -1.0, -1.0])
        K = np.array([[200.0, 0.0, 320.0], [0.0, 200.0, 240.0], [0.0, 0.0, 1.0]])
        depth = np.full((480, 640), 700, dtype=np.uint16)
        self_mask = np.zeros_like(depth, dtype=bool)
        self_mask[180:300, 240:400] = True
        blind_grid = build_planning_tristate_grid(
            depth, K, T_wrist, workspace_z_m=(-0.02, 0.60), voxel_size_m=0.02,
            min_depth_m=0.05, max_depth_m=1.0, self_mask=self_mask,
        )
        wrist = audit_trajectory_corridor(np.stack([q, q]), planner, blind_grid)
        self.assertEqual("PASS", wrist.rigid_verdict)
        self.assertEqual("UNKNOWN", wrist.corridor_verdict)
        self.assertEqual("UNKNOWN", wrist.overall_verdict)
        self.assertGreater(wrist.origin_blind_hits, 0)

    def test06_zero_depth_and_back_shadow_are_unknown(self) -> None:
        planner = self.planner
        q = _q_low()
        _grid, _depth, K, T = audit_cli._external_grid()
        zero_grid = build_planning_tristate_grid(
            np.zeros((480, 640), dtype=np.uint16), K, T,
            workspace_z_m=(-0.02, 0.60), voxel_size_m=0.02,
            min_depth_m=0.14, max_depth_m=1.0,
        )
        self.assertTrue(zero_grid.stats["depth_all_zero"])
        self.assertEqual(int(zero_grid.grid.size), int(np.count_nonzero(zero_grid.grid == TRISTATE_UNKNOWN_UNSEEN)))
        zero_report = audit_trajectory_corridor(np.stack([q, q]), planner, zero_grid)
        self.assertEqual("UNKNOWN", zero_report.corridor_verdict)
        self.assertGreater(zero_report.unk_unseen_hits, 0)

        shadow_grid = audit_cli._external_grid(depth_value_mm=500)[0]
        shadow_report = audit_trajectory_corridor(np.stack([q, q]), planner, shadow_grid)
        self.assertEqual("UNKNOWN", shadow_report.corridor_verdict)
        self.assertGreater(shadow_report.unk_shadow_hits, 0)

    def test07_low_tray_edge_and_inflation(self) -> None:
        _grid0, depth, K, T = audit_cli._external_grid()
        raised = depth.copy()
        raised[140:340, 220:420] = 790  # 10 mm above the z=0 table plane from the 0.8 m camera.
        common = dict(
            workspace_z_m=(-0.02, 0.60), voxel_size_m=0.02,
            min_depth_m=0.14, max_depth_m=1.0,
        )
        grid_raw = build_planning_tristate_grid(raised, K, T, inflation_m=0.0, **common)
        occ_z = grid_raw.origin_m[2] + (np.argwhere(grid_raw.grid == TRISTATE_OCC)[:, 2] + 0.5) * grid_raw.voxel_size_m
        self.assertGreater(len(occ_z), 0)
        self.assertLess(float(np.min(np.abs(occ_z - 0.010))), grid_raw.voxel_size_m)

        grid_inflated = build_planning_tristate_grid(raised, K, T, inflation_m=0.020, **common)
        self.assertGreater(grid_inflated.stats["occ"], grid_raw.stats["occ"])

        T_held = _T_offset((0.03, 0.0, 0.0))
        q = _q_low()
        rep0 = audit_trajectory_corridor(
            np.stack([q, q]), self.planner, grid_raw,
            held_box_m=(0.03, 0.03, 0.03), T_obj_in_gripper=T_held,
        )
        rep_inflated = audit_trajectory_corridor(
            np.stack([q, q]), self.planner, grid_inflated,
            held_box_m=(0.03, 0.03, 0.03), T_obj_in_gripper=T_held,
        )
        self.assertEqual(0, rep0.occ_hits)
        self.assertEqual("UNKNOWN", rep0.corridor_verdict)
        self.assertGreater(rep_inflated.occ_hits, 0)
        self.assertEqual("BLOCKED", rep_inflated.corridor_verdict)

    def test08_cli_and_backward_compatibility_contracts(self) -> None:
        script = GRASP_ROOT / "scripts" / "analysis" / "place_path_shadow_audit.py"
        res = subprocess.run(
            [sys.executable, str(script), "--selftest"], cwd=str(GRASP_ROOT),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45,
        )
        self.assertEqual(0, res.returncode, res.stdout + res.stderr)
        self.assertIn("SELFTEST PASS", res.stdout)

        with tempfile.TemporaryDirectory() as td:
            kf = Path(td) / "kf_0001"
            kf.mkdir()
            depth = np.full((32, 32), 700, dtype=np.uint16)
            self.assertTrue(cv2.imwrite(str(kf / "depth_mm.png"), depth))
            info = {
                "K": [[100.0, 0.0, 16.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]],
                "T_cam2base": np.eye(4).tolist(),
            }
            (kf / "info.json").write_text(json.dumps(info), encoding="utf-8")
            rejected = subprocess.run(
                [sys.executable, str(script), "--snapshot", str(kf)], cwd=str(GRASP_ROOT),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
            )
            self.assertEqual(2, rejected.returncode, rejected.stdout + rejected.stderr)
            self.assertIn("T_cam2base_raw", rejected.stderr)
            diag = subprocess.run(
                [sys.executable, str(script), "--snapshot", str(kf), "--pose-mode", "leveled-diag"],
                cwd=str(GRASP_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
            )
            self.assertEqual(0, diag.returncode, diag.stdout + diag.stderr)
            diag_obj = json.loads(diag.stdout)
            self.assertTrue(diag_obj["diagnostic_only"])
            self.assertIn("NOT_A_REAL_RIGHT_TRAY_PASS", diag_obj["signature"])

            raw = np.full((40, 100), 500, dtype=np.uint16)
            raw[:, 50:] = 700
            filt = np.full((40, 100), 500, dtype=np.uint16)
            filt[:, 52:] = 700
            raw_path = Path(td) / "raw.png"
            filt_path = Path(td) / "filtered.png"
            self.assertTrue(cv2.imwrite(str(raw_path), raw))
            self.assertTrue(cv2.imwrite(str(filt_path), filt))
            edge = subprocess.run(
                [sys.executable, str(script), "--sdk-edge-diff", str(raw_path), str(filt_path), "--fx", "200"],
                cwd=str(GRASP_ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
            )
            self.assertEqual(0, edge.returncode, edge.stdout + edge.stderr)
            edge_obj = json.loads(edge.stdout)
            self.assertGreater(edge_obj["n_matched_edges"], 0)
            self.assertAlmostEqual(2.0, edge_obj["px_abs"]["p50"], delta=0.51)

        disabled = _planner(enabled=False)
        ok_default, info_default = disabled.check_collision_traj(np.zeros((1, 6)), None)
        self.assertTrue(ok_default)
        self.assertIn("skipped", info_default)
        ok_closed, info_closed = disabled.check_collision_traj(
            np.zeros((1, 6)), None, fail_on_unchecked=True,
        )
        self.assertFalse(ok_closed)
        self.assertTrue(info_closed["unchecked"])
        sig = inspect.signature(ArmPlanner.check_collision_traj)
        self.assertFalse(sig.parameters["fail_on_unchecked"].default)
        self.assertFalse(sig.parameters["interpolate"].default)

    def test09_corridor_native_plus_cpp_parity(self) -> None:
        planner = self.planner
        pts_pass = np.stack([_q_side_short(), _q_high()])
        pts_low = np.stack([_q_low(), _q_low()])

        # PASS grid
        grid_pass = _free_grid()
        rep_py = audit_trajectory_corridor(
            pts_pass, planner, grid_pass, step_deg=2.0,
            corridor_native_backend=False, cpp_backend=False,
        )
        rep_native = audit_trajectory_corridor(
            pts_pass, planner, grid_pass, step_deg=2.0,
            corridor_native_backend=True, cpp_backend=True,
        )

        # BLOCKED grid (interior OBB + swept midpoint)
        qm = 0.5 * (_q_side_short() + _q_high())
        center_mid = audit_cli._audit_part_centers(planner, qm)["camera_bracket"]
        grid_blk = _free_grid()
        _mark_occ(grid_blk, center_mid)
        rep_blk_py = audit_trajectory_corridor(
            pts_pass, planner, grid_blk, step_deg=2.0,
            corridor_native_backend=False, cpp_backend=False,
        )
        rep_blk_native = audit_trajectory_corridor(
            pts_pass, planner, grid_blk, step_deg=2.0,
            corridor_native_backend=True, cpp_backend=True,
        )

        # UNKNOWN grid (back-shadow + blind wrist)
        grid_sh = audit_cli._external_grid(depth_value_mm=500)[0]
        rep_unk_py = audit_trajectory_corridor(
            pts_low, planner, grid_sh, step_deg=2.0,
            corridor_native_backend=False, cpp_backend=False,
        )
        rep_unk_native = audit_trajectory_corridor(
            pts_low, planner, grid_sh, step_deg=2.0,
            corridor_native_backend=True, cpp_backend=True,
        )

        for a, b in (
            (rep_py, rep_native),
            (rep_blk_py, rep_blk_native),
            (rep_unk_py, rep_unk_native),
        ):
            self.assertEqual(a.rigid_verdict, b.rigid_verdict)
            self.assertEqual(a.corridor_verdict, b.corridor_verdict)
            self.assertEqual(a.overall_verdict, b.overall_verdict)
            self.assertEqual(a.occ_hits, b.occ_hits)
            self.assertEqual(a.unk_shadow_hits, b.unk_shadow_hits)
            self.assertEqual(a.unk_unseen_hits, b.unk_unseen_hits)
            self.assertEqual(a.out_of_bounds_hits, b.out_of_bounds_hits)
            self.assertEqual(a.free_hits, b.free_hits)
            self.assertEqual(a.checked_samples, b.checked_samples)
            self.assertEqual(a.refine_iterations, b.refine_iterations)
            self.assertEqual(a.diagnostics["first_occ_sample"], b.diagnostics["first_occ_sample"])
            self.assertEqual(a.diagnostics["first_unknown_sample"], b.diagnostics["first_unknown_sample"])
            self.assertLess(abs(float(a.max_vertex_step_m) - float(b.max_vertex_step_m)), 1e-12)

    def test10_target_exempt_obb_and_unknown_policy_tiers(self) -> None:
        """20261208-03b T4: exempt OBB diverts target-island OCC/SHADOW;
        the three unknown_policy tiers gate shadow/unseen/out; native vs
        numpy exempt-divert parity on the 7-col binding."""
        planner = self.planner
        pts = np.stack([_q_side_short(), _q_high()])
        qm = 0.5 * (pts[0] + pts[1])

        # Exempt island: OCC at gripper_end mid-approach, exempt box on top.
        grip_mid = audit_cli._audit_part_centers(planner, qm)["gripper_end"]
        grid_occ = _free_grid()
        _mark_occ(grid_occ, grip_mid)
        rep_noex = audit_trajectory_corridor(
            pts, planner, grid_occ, step_deg=2.0,
            corridor_native_backend=False, cpp_backend=False,
        )
        self.assertEqual("BLOCKED", rep_noex.corridor_verdict)
        self.assertGreater(rep_noex.occ_hits, 0)

        exempt = {"R": np.eye(3), "center": grip_mid,
                  "size_m": np.array([0.06, 0.06, 0.06]), "pad_m": 0.01}
        rep_ex_py = audit_trajectory_corridor(
            pts, planner, grid_occ, step_deg=2.0,
            corridor_native_backend=False, cpp_backend=False,
            target_exempt_obb=exempt, unknown_policy="occ_only",
        )
        self.assertEqual(0, rep_ex_py.occ_hits)
        self.assertGreater(rep_ex_py.occ_exempted_hits, 0)
        self.assertEqual("PASS", rep_ex_py.corridor_verdict)
        rep_ex_allow = audit_trajectory_corridor(
            pts, planner, grid_occ, step_deg=2.0,
            corridor_native_backend=False, cpp_backend=False,
            target_exempt_obb=exempt, unknown_policy="allow_target_halo_shadow",
        )
        rep_ex_ba = audit_trajectory_corridor(
            pts, planner, grid_occ, step_deg=2.0,
            corridor_native_backend=False, cpp_backend=False,
            target_exempt_obb=exempt, unknown_policy="block_all",
        )
        self.assertLessEqual(rep_ex_allow.counted_unknown_hits,
                             rep_ex_ba.counted_unknown_hits)

        # Non-exempt far obstacle still hard-blocks under all policies.
        br_mid = audit_cli._audit_part_centers(planner, qm)["camera_bracket"]
        grid_far = _free_grid()
        _mark_occ(grid_far, br_mid)
        for policy in ("block_all", "allow_target_halo_shadow", "occ_only"):
            rep_far = audit_trajectory_corridor(
                pts, planner, grid_far, step_deg=2.0,
                corridor_native_backend=False, cpp_backend=False,
                target_exempt_obb=exempt, unknown_policy=policy,
            )
            self.assertEqual("BLOCKED", rep_far.corridor_verdict, policy)

        # unknown_policy tiering on the shadow/blind-wrist grid.
        pts_low = np.stack([_q_low(), _q_low()])
        grid_sh = audit_cli._external_grid(depth_value_mm=500)[0]
        reps = {}
        for policy in ("block_all", "allow_target_halo_shadow", "occ_only"):
            reps[policy] = audit_trajectory_corridor(
                pts_low, planner, grid_sh, step_deg=2.0,
                corridor_native_backend=False, cpp_backend=False,
                target_exempt_obb=exempt, unknown_policy=policy,
            )
        self.assertEqual(0, reps["occ_only"].counted_unknown_hits)
        self.assertGreaterEqual(
            reps["block_all"].counted_unknown_hits,
            reps["allow_target_halo_shadow"].counted_unknown_hits,
        )
        self.assertEqual("UNKNOWN", reps["block_all"].corridor_verdict)
        # occ_only: unseen/shadow never count — verdict is PASS or the honest
        # free==0 origin-blind UNKNOWN, but never BLOCKED without real OCC.
        self.assertIn(reps["occ_only"].corridor_verdict, ("PASS", "UNKNOWN"))
        self.assertNotEqual("BLOCKED", reps["occ_only"].corridor_verdict)

        # Malformed inputs fail closed.
        with self.assertRaises(ValueError):
            audit_trajectory_corridor(
                pts, planner, grid_occ, step_deg=2.0,
                corridor_native_backend=False, cpp_backend=False,
                unknown_policy="bogus",
            )
        with self.assertRaises(ValueError):
            audit_trajectory_corridor(
                pts, planner, grid_occ, step_deg=2.0,
                corridor_native_backend=False, cpp_backend=False,
                target_exempt_obb={"R": np.eye(2), "center": grip_mid,
                                   "size_m": np.ones(3) * 0.05},
            )

        # Native C++ (7-col sibling binding) vs numpy exempt-divert parity.
        try:
            import cpp_core  # noqa: PLC0415
            has_exempt = cpp_core.spatial_3d_has("obb_grid_counts_batch_exempt")
        except Exception:
            has_exempt = False
        if has_exempt:
            rep_ex_native = audit_trajectory_corridor(
                pts, planner, grid_occ, step_deg=2.0,
                corridor_native_backend=True, cpp_backend=True,
                target_exempt_obb=exempt, unknown_policy="allow_target_halo_shadow",
            )
            self.assertEqual(rep_ex_allow.corridor_verdict, rep_ex_native.corridor_verdict)
            self.assertEqual(rep_ex_allow.occ_hits, rep_ex_native.occ_hits)
            self.assertEqual(rep_ex_allow.occ_exempted_hits, rep_ex_native.occ_exempted_hits)
            self.assertEqual(rep_ex_allow.counted_unknown_hits, rep_ex_native.counted_unknown_hits)


if __name__ == "__main__":
    unittest.main()
