"""Offline unit tests for scripts/calib/scan_object_360.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (REPO, GRASP, GRASP.parent / "reBotArm_control_py"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.calib import scan_object_360 as sc  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.scene_3d_nbv_core import render_synthetic_boxes  # noqa: E402


class TestScanObject360(unittest.TestCase):
    def test_validate_args_fail_closed(self) -> None:
        ap = sc.build_parser()
        self.assertIsNone(sc.validate_args(ap.parse_args([])))
        self.assertIsNotNone(sc.validate_args(ap.parse_args(["--frames", "0"])))
        self.assertIsNotNone(sc.validate_args(ap.parse_args(["--frames", "31"])))
        self.assertIsNotNone(sc.validate_args(ap.parse_args(["--speed-scale", "0"])))
        self.assertIsNotNone(sc.validate_args(ap.parse_args(["--speed-scale", "1.6"])))
        self.assertIsNotNone(sc.validate_args(ap.parse_args(["--target-xyz", "0.4,0.1"])))
        self.assertIsNotNone(sc.validate_args(ap.parse_args(["--target-xyz", "0.4,nan,0.1"])))
        self.assertIsNone(sc.validate_args(ap.parse_args(["--target-xyz", "0.45,-0.1,0.06"])))

    def test_generate_candidates_and_keepout(self) -> None:
        cfg = load_config(GRASP / "config" / "default.yaml")
        T_he = np.eye(4, dtype=np.float64)
        T_he[2, 3] = 0.05
        q_ready = np.array([0.436, 0.85, 1.15, -0.80, 0.0, 0.0], dtype=np.float64)
        T_cam_ready = np.array(
            [
                [0.0, -0.70710678, 0.70710678, 0.25],
                [-1.0, 0.0, 0.0, -0.05],
                [0.0, -0.70710678, -0.70710678, 0.30],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        aim = np.array([0.45, -0.05, 0.06], dtype=np.float64)

        def fake_ik(T_target: np.ndarray, _q_seed: np.ndarray):
            p = T_target[:3, 3]
            if math.hypot(float(p[0]), float(p[1])) > 0.72 or p[2] < 0.03:
                return None
            return np.array([-math.atan2(float(p[1]), float(p[0])), 0.8, 1.1, -0.7, 0.1, 0.0], dtype=np.float64)

        views = sc.generate_scan_candidates(
            aim_xyz=aim,
            T_cam_ready=T_cam_ready,
            q_ready=q_ready,
            T_hand_eye=T_he,
            cfg=cfg,
            ik_check=fake_ik,
            table_z=0.0,
            object_height_m=0.11,
            object_radius_m=0.06,
            apply_comp=False,
            max_views=20,
        )
        self.assertGreaterEqual(len(views), 10)
        rings = {v.ring for v in views}
        self.assertIn("top", rings)
        self.assertIn("high", rings)
        self.assertIn("side", rings)
        for v in views:
            self.assertTrue(
                sc._pose_clears_guards(
                    v.T_cam,
                    v.T_tcp,
                    aim,
                    table_z=0.0,
                    object_height_m=0.11,
                    object_radius_m=0.06,
                )
            )
            self.assertLessEqual(v.max_dq_deg, sc.MAX_STEP_JOINT_DEG)

    def test_capture_and_export_artifacts(self) -> None:
        cfg = load_config(GRASP / "config" / "default.yaml")
        K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_he = np.array(
            [
                [0.0, -0.518, 0.8554, -0.10],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, -0.8554, -0.518, 0.10],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q_ready = np.array([0.436, 0.85, 1.15, -0.80, 0.0, 0.0], dtype=np.float64)
        T_cam = sc.compute_fk_tcp(q_ready) @ T_he
        aim = T_cam[:3, 3] + 0.36 * T_cam[:3, 2]
        aim[2] = 0.055
        boxes = [((float(aim[0]), float(aim[1]), 0.055), (0.09, 0.09, 0.11), (35, 35, 35))]

        class _FakeCam:
            def __init__(self) -> None:
                self.K = K
                self.idx = 0

            def get_frame(self):
                self.idx += 1
                bgr, d_mm = render_synthetic_boxes(K, (480, 640), T_cam, boxes)
                arr = d_mm.astype(np.float32)
                if self.idx % 2 == 0:
                    arr[100:120, 200:220] = 0.0  # mesh hole dropout in half the frames
                return bgr, arr

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            fr = sc.capture_multiframe_view(
                cam=_FakeCam(),
                read_q_fn=lambda: q_ready,
                read_q_cmd_fn=lambda: q_ready,
                T_hand_eye=T_he,
                cfg=cfg,
                out_dir=out_dir,
                index=0,
                ring="ready",
                label="ready",
                az_offset_deg=0.0,
                tilt_deg=45.0,
                dist_m=0.35,
                roll_deg=0.0,
                n_frames=5,
                drain_frames=1,
                apply_comp=False,
                save_raw_stack=True,
            )
            self.assertIsNotNone(fr)
            assert fr is not None
            vdir = out_dir / fr.view_dir
            for fn in ("color.png", "depth_raw_mm.png", "depth_median_mm.png", "meta.npz", "pose.json", "raw_stack.npz"):
                self.assertTrue((vdir / fn).is_file(), fn)
            meta_npz = np.load(vdir / "meta.npz")
            self.assertIn("T_cam2base", meta_npz)
            self.assertIn("depth_valid_count", meta_npz)

            sess = sc.export_scan_outputs(
                out_dir=out_dir,
                frames=[fr],
                aim_xyz=aim,
                table_z=0.0,
                object_height_m=0.11,
                object_radius_m=0.06,
                skipped_views=[],
                args_meta={"test": True},
            )
            self.assertGreater(sess["fused_object_points"], 100)
            self.assertTrue((out_dir / "fused_object_cloud.ply").is_file())
            self.assertTrue((out_dir / "fused_scene_cloud.ply").is_file())
            self.assertTrue((out_dir / "contact_sheet.jpg").is_file())
            loaded = json.loads((out_dir / "session_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["n_views_captured"], 1)

    def test_selftest_entrypoint(self) -> None:
        self.assertEqual(sc.run_selftest(), 0)

    def test_open_gripper_before_observe(self) -> None:
        ap = sc.build_parser()
        self.assertFalse(ap.parse_args([]).no_open_gripper)
        self.assertTrue(ap.parse_args(["--no-open-gripper"]).no_open_gripper)
        calls: list[bool] = []

        class _FakeGripper:
            def open_gripper(self, wait: bool = True) -> None:
                calls.append(wait)

            def get_gripper_state(self):
                return (5.299, 0.0, 0.0)

        pos = sc.open_gripper_before_observe(_FakeGripper())
        self.assertEqual(calls, [True])
        self.assertAlmostEqual(pos, 5.299, places=3)


if __name__ == "__main__":
    unittest.main()
