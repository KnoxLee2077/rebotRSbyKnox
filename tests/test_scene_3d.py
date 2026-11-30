"""Offline tests for 20261128-05 Rev.1 real-time 3D scene modeling & RViz viewer.

Zero hardware / CAN / RealSense dependencies: exercises config fail-closed gates,
bottom-edge gripper self-masking, 5-frame temporal median + motion reset, two-pass
table leveling + MAD QC, 5-frame empty-table MAD diff & drift invalidation, 3D ray-carving
+ ESDF, watershed split + outlier trimming, cross-frame O01/O02 tracking, top-clip &
transparent bottle guardrails, RS URDF FK links & Gemini 305 box, loopback WebGL2 HTTP API,
main.py CLI conflict gates, and optional Log/stop/20261128-181936 snapshot replay.

Run: python -m pytest tests/test_scene_3d.py -q
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import time
import types
import unittest
import urllib.error
import urllib.request
from unittest import mock

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (str(DEVARM), str(DEVARM.parent / "reBotArm_control_py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.base_frame_grasp import flying_pixels  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.ordinary_grasp import GraspPose  # noqa: E402
from utils.scene_3d import (  # noqa: E402
    BIN_HEADER_STRUCT,
    BIN_MAGIC,
    MESH_HEADER_STRUCT,
    MESH_MAGIC,
    MESH_VERT_DTYPE,
    DepthTemporalDenoiser,
    DesktopFoundationCalibrator,
    EmptyTableReference,
    Object3DTracker,
    Scene3DConfig,
    Scene3DLogger,
    Scene3DWorker,
    SelfMaskTracker,
    backproject_pixels,
    build_rgbd_surface_mesh,
    build_robot_visual_state,
    build_voxel_esdf,
    empty_mesh_packet,
    extract_3d_objects,
    neighbor_support_filter,
    pack_mesh_binary,
    parse_scene_3d_config,
)
from utils.scene_3d_ui import Scene3DServer  # noqa: E402


def _pinhole_K(w: int = 424, h: int = 240, fx: float = 204.0) -> np.ndarray:
    return np.array([[fx, 0.0, w * 0.5], [0.0, fx, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def _oblique_cam_pose(tilt_deg: float = 0.0, cam_xyz=(0.24, -0.04, 0.44)) -> np.ndarray:
    cam_pos = np.asarray(cam_xyz, dtype=np.float64)
    z_c = np.array([0.52, 0.0, -0.854], dtype=np.float64)
    z_c /= np.linalg.norm(z_c)
    x_c = np.cross(z_c, np.array([0.0, 0.0, 1.0]))
    x_c /= np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_c
    T[:3, 1] = y_c
    T[:3, 2] = z_c
    T[:3, 3] = cam_pos
    if abs(tilt_deg) > 1e-9:
        th = math.radians(tilt_deg)
        ax = np.array([0.42, 0.90, 0.0], dtype=np.float64)
        ax /= np.linalg.norm(ax)
        Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
        R_err = np.eye(3) + math.sin(th) * Kx + (1.0 - math.cos(th)) * (Kx @ Kx)
        T[:3, :3] = R_err.T @ T[:3, :3]
        T[:3, 3] = R_err.T @ T[:3, 3]
    return T


def _synth_plane_depth_mm(K: np.ndarray, T_true: np.ndarray, h: int = 240, w: int = 424) -> np.ndarray:
    vs, us = np.mgrid[0:h, 0:w]
    d_cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones((h, w))], axis=-1)
    rays = d_cam @ T_true[:3, :3].T
    cam_pos = T_true[:3, 3]
    t = np.where(rays[..., 2] < -1e-4, -cam_pos[2] / rays[..., 2], 0.0)
    z_mm = np.where((t > 0.15) & (t < 1.5), t * 1000.0, 0.0)
    return z_mm.astype(np.float32)


class Scene3DConfigTests(unittest.TestCase):
    def test_config_parse_valid_and_fail_closed(self):
        c_empty = parse_scene_3d_config({})
        self.assertFalse(c_empty.enabled)
        self.assertEqual(c_empty.port, 8766)
        self.assertAlmostEqual(c_empty.voxel_size_m, 0.008)

        yaml_cfg = load_config(DEVARM / "config" / "default.yaml")
        c_yaml = parse_scene_3d_config(yaml_cfg)
        self.assertFalse(c_yaml.enabled)
        self.assertEqual(c_yaml.port, 8766)
        self.assertTrue(c_yaml.self_mask_enabled)
        self.assertTrue(c_yaml.sdk_depth_filters)
        self.assertTrue(c_yaml.mesh_enabled)
        self.assertEqual(c_yaml.mesh_stride, 3)
        self.assertEqual(c_yaml.mesh_shade_mode, "rgb_height")
        self.assertEqual(c_yaml.edge_filter_mode, "neighbor_support")
        self.assertTrue(c_yaml.hide_unconfirmed_tracks)
        self.assertFalse(c_yaml.log_enabled)

        bad_cases = [
            {"enabled": "yes"},
            {"port": 80},
            {"port": True},
            {"target_hz": 0.0},
            {"depth_stride": 0},
            {"min_depth_m": 0.8, "max_depth_m": 0.5},
            {"temporal_window": 0},
            {"temporal_reset_dq_deg": True},
            {"self_mask_max_z_m": 0.01},
            {"self_mask_dilate_px": -1},
            {"gripper_mask_bottom_frac": 0.8},
            {"plane_min_inliers": 50},
            {"ref_frames": 0},
            {"workspace_x_m": [0.6, 0.2]},
            {"voxel_size_m": 0.001},
            {"voxel_size_m": True},
            {"voxel_min_points": 0},
            {"voxel_min_points": True},
            {"esdf_slice_z_m": 1.0},
            {"camera_box_tcp": "bad"},
            {"camera_box_tcp": {"size_m": [0.04, 0.0, 0.04]}},
            {"camera_box_tcp": {"center_offset_from_cam_m": [0.0, float("nan"), 0.0]}},
            # 20261129-02 new-field fail-closed cases
            {"sdk_depth_filters": "yes"},
            {"mesh_enabled": 1},
            {"mesh_stride": 0},
            {"mesh_stride": 9},
            {"mesh_stride": True},
            {"mesh_tear_mm": 1.0},
            {"mesh_tear_mm": 300.0},
            {"mesh_tear_rel": -0.1},
            {"mesh_tear_rel": 0.5},
            {"mesh_shade_mode": "normal"},
            {"mesh_shade_mode": ""},
            {"edge_filter_mode": "median"},
            {"neighbor_tol_mm": 0.1},
            {"neighbor_rel_tol": 0.5},
            {"neighbor_min_count": 0},
            {"neighbor_min_count": 9},
            {"hide_unconfirmed_tracks": "off"},
            {"log_enabled": "on"},
            {"log_dir": ""},
            {"log_keyframe_interval_s": 0.1},
            {"log_max_keyframes": 0},
            {"log_max_keyframes": 600},
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_scene_3d_config({"scene_3d": bad})


class Scene3DAlgorithmTests(unittest.TestCase):
    def test_self_mask_bottom_connected_preserves_finger_gap(self):
        mm = np.full((240, 424), 460.0, dtype=np.float32)
        # Dual fingers touching bottom edge at ~130 mm
        mm[205:240, 150:180] = 130.0
        mm[205:240, 240:270] = 130.0
        # Near non-gripper object floating in top middle (~120 mm, not touching bottom)
        mm[60:95, 195:225] = 120.0
        # Left near-table object (~250 mm, touching left/bottom? >180 mm)
        mm[190:235, 25:65] = 250.0

        tracker = SelfMaskTracker(rows=2)
        mask = tracker.compute(mm, enabled=True, max_z_m=0.180, dilate_px=5, bottom_frac=0.0)
        self.assertTrue(mask[220, 165])
        self.assertTrue(mask[220, 255])
        # Inter-finger gap (195..225) & side tabletop preserved
        self.assertFalse(mask[225, 210])
        self.assertFalse(mask[215, 45])
        # Top near object NOT touching bottom edge is NOT self-masked
        self.assertFalse(mask[75, 210])

        # Calibration 5-frame union locks calibrated mask then clears cleanly
        tracker.request_calib(5)
        for _ in range(5):
            mask = tracker.compute(mm, enabled=True, max_z_m=0.180, dilate_px=5)
        self.assertTrue(tracker.calibrated)
        self.assertTrue(mask[220, 165])
        tracker.clear_calib()
        self.assertFalse(tracker.calibrated)

    def test_temporal_median_denoiser_and_motion_reset(self):
        rng = np.random.default_rng(42)
        base = np.full((120, 160), 500.0, dtype=np.float32)
        den = DepthTemporalDenoiser(window=5, reset_dq_deg=0.30, min_depth_m=0.14, max_depth_m=0.95)
        q0 = np.zeros(6, dtype=np.float64)

        raw_errs = []
        den_errs = []
        for i in range(5):
            noisy = base + rng.normal(0.0, 2.0, size=base.shape).astype(np.float32)
            # Inject 6% extreme salt/pepper impulse spikes & 4% 0 holes
            imp = rng.random(base.shape)
            noisy[imp < 0.06] += 260.0
            noisy[imp > 0.96] = 0.0
            raw_mm, raw_v, med_mm, clean_v, st = den.push(
                noisy, q0, enable_temporal=True, enable_flying=True
            )
            if raw_v.any():
                raw_errs.append(float(np.sqrt(np.mean((raw_mm[raw_v] - 500.0) ** 2))))
            if clean_v.any():
                den_errs.append(float(np.sqrt(np.mean((med_mm[clean_v] - 500.0) ** 2))))

        self.assertEqual(st["buffer_fill"], 5)
        self.assertFalse(st["motion_reset"])
        self.assertLess(den_errs[-1], raw_errs[-1] * 0.45)

        # Arm rotates > 0.30 deg -> temporal buffer clears automatically to avoid ghosting
        q_moved = q0.copy()
        q_moved[0] = math.radians(0.6)
        _, _, _, _, st_moved = den.push(base, q_moved, enable_temporal=True, enable_flying=False)
        self.assertTrue(st_moved["motion_reset"])
        self.assertEqual(st_moved["buffer_fill"], 1)

    def test_two_pass_table_leveling_resists_tall_objects(self):
        K = _pinhole_K(424, 240, 204.0)
        T_true = _oblique_cam_pose(0.0)
        T_cb_tilted = _oblique_cam_pose(4.5)
        mm = _synth_plane_depth_mm(K, T_true, 240, 424)
        # Cover ~28% of view with a tall tilted ramp / tall blocks that bias 1-pass fit
        mm[30:140, 120:280] = mm[30:140, 120:280] - 120.0
        valid = mm > 140.0

        cfg = Scene3DConfig(
            plane_correction_enabled=True,
            plane_refit_exclude_objects=True,
            plane_min_inliers=500,
            plane_max_tilt_deg=8.0,
            plane_max_sigma_mm=8.0,
        )
        cal = DesktopFoundationCalibrator()
        _Tc, plane_base, stats = cal.calibrate(mm, valid, K, T_cb_tilted, cfg)
        self.assertTrue(stats["plane_ok"], stats)
        self.assertTrue(stats["refit_two_pass"])
        self.assertGreater(stats["raw_tilt_deg"], 3.5)
        self.assertLess(stats["corrected_tilt_deg"], 0.5)
        self.assertLess(stats["resid_sigma_mm"], 2.0)

        # Extreme noise exceeding plane_max_sigma_mm degrades conservatively
        rng = np.random.default_rng(7)
        mm_noisy = mm + rng.normal(0.0, 25.0, size=mm.shape).astype(np.float32)
        T_bad, _pb2, st_bad = DesktopFoundationCalibrator().calibrate(mm_noisy, mm_noisy > 140.0, K, T_cb_tilted, cfg)
        self.assertFalse(st_bad["plane_ok"])
        self.assertFalse(st_bad["applied_correction"])
        np.testing.assert_allclose(T_bad, T_cb_tilted)

    def test_empty_table_5frame_mad_and_drift_invalidation(self):
        cfg = Scene3DConfig(voxel_size_m=0.010, ref_frames=5, ref_diff_min_m=0.009)
        nx, ny, _ = cfg.grid_shape()
        ref = EmptyTableReference()
        ref.start_capture(5)
        self.assertEqual(ref.state, "collecting")

        p_base = {"ok": True, "n": [0.0, 0.0, 1.0], "d": 0.0}
        seam_grid = np.full((nx, ny), 0.001, dtype=np.float32)
        seam_grid[20:25, :] = 0.014  # Persistent 14 mm desk seam

        for k in range(5):
            g = seam_grid.copy()
            if k == 2:
                g[30, 30] = 0.080  # 1-frame impulse spike should be suppressed by median
            ref.add_frame(g, p_base)
        self.assertEqual(ref.state, "active")

        # Point sitting on the calibrated 14 mm seam is ignored; new 35 mm block passes
        pts = np.array([
            [cfg.workspace_x_m[0] + 22 * 0.010, cfg.workspace_y_m[0] + 20 * 0.010, 0.015],
            [cfg.workspace_x_m[0] + 40 * 0.010, cfg.workspace_y_m[0] + 25 * 0.010, 0.035],
        ], dtype=np.float64)
        fg = ref.filter_points(pts, pts[:, 2], cfg, eff_min_h=0.009)
        self.assertEqual(fg.tolist(), [False, True])

        # Transient occlusion (plane ok=False) must NOT invalidate active reference
        self.assertFalse(ref.check_valid({"ok": False}, 6.0, 0.025))
        self.assertEqual(ref.state, "active")

        # Confirmed drift (>6 deg normal angle) voids active reference
        p_drifted = {"ok": True, "n": [math.sin(math.radians(8.0)), 0.0, math.cos(math.radians(8.0))], "d": 0.0}
        self.assertTrue(ref.check_valid(p_drifted, 6.0, 0.025))
        self.assertEqual(ref.state, "invalidated")

    def test_voxel_ray_carving_and_esdf_values(self):
        cfg = Scene3DConfig(
            workspace_x_m=(0.20, 0.68),
            workspace_y_m=(-0.24, 0.24),
            workspace_z_m=(0.0, 0.24),
            voxel_size_m=0.020,
            object_min_voxels=2,
            esdf_slice_z_m=0.070,
        )
        K = _pinhole_K(240, 160, 200.0)
        T_cb = _oblique_cam_pose(0.0, cam_xyz=(0.15, 0.0, 0.32))
        # Paint front face of an opaque obstacle around x in [0.40, 0.44], y in [-0.06, 0.06], z in [0.02, 0.14]
        xs = np.linspace(0.405, 0.435, 8)
        ys = np.linspace(-0.055, 0.055, 16)
        zs = np.linspace(0.025, 0.135, 12)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts_fg = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        rgb_fg = np.full((len(pts_fg), 3), 0.7, dtype=np.float32)

        # Analytic ray-AABB depth rasterization onto med_mm (no pinholes)
        vs_g, us_g = np.mgrid[0:160, 0:240]
        d_cam = np.stack([(us_g - K[0, 2]) / K[0, 0], (vs_g - K[1, 2]) / K[1, 1], np.ones_like(us_g, dtype=np.float64)], axis=-1)
        rays = d_cam @ T_cb[:3, :3].T
        cam_o = T_cb[:3, 3]
        inv_r = 1.0 / np.where(np.abs(rays) > 1e-8, rays, 1e-8)
        t0 = (np.array([0.40, -0.06, 0.02]) - cam_o) * inv_r
        t1 = (np.array([0.44, +0.06, 0.14]) - cam_o) * inv_r
        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)
        hit = tmax >= np.maximum(0.05, tmin)
        # Camera Z depth = ray_t (since d_cam[..., 2] == 1.0)
        med_mm = np.where(hit, tmin * 1000.0, 750.0).astype(np.float32)

        vox = build_voxel_esdf(pts_fg, rgb_fg, med_mm, K, T_cb, cfg, eff_min_h=0.01, carve_rays=True)
        grid = vox["grid"]
        esdf = vox["esdf"]
        # Obstacle voxel at x ~ 0.41, y ~ 0.0, z ~ 0.07 -> grid == 2, esdf == 0
        ix_obs = int((0.41 - cfg.workspace_x_m[0]) / cfg.voxel_size_m)
        iy_mid = int((0.0 - cfg.workspace_y_m[0]) / cfg.voxel_size_m)
        iz_mid = int((0.07 - cfg.workspace_z_m[0]) / cfg.voxel_size_m)
        self.assertEqual(int(grid[ix_obs, iy_mid, iz_mid]), 2)
        self.assertAlmostEqual(float(esdf[ix_obs, iy_mid, iz_mid]), 0.0, places=5)
        # In front of obstacle along ray (x ~ 0.30, y ~ 0, z ~ 0.14): carved FREE (1) & positive ESDF
        self.assertTrue(np.any(grid[:ix_obs, iy_mid, :] == 1))
        self.assertGreater(float(esdf[ix_obs - 2, iy_mid, iz_mid]), float(esdf[ix_obs - 1, iy_mid, iz_mid]))
        # Strictly behind obstacle along ray: occluded UNKNOWN shadow (3)
        self.assertTrue(np.any(grid[ix_obs + 2:, iy_mid, 1:iz_mid + 2] == 3))

    def test_object_3d_tracker_stable_ids_and_missed_tolerance(self):
        tracker = Object3DTracker(iou_thr=0.25, max_centroid_dist_m=0.060, max_missed=8, confirm_m=6, confirm_n=4)
        m1 = np.zeros((40, 40), dtype=bool)
        m1[5:12, 5:12] = True
        m2 = np.zeros((40, 40), dtype=bool)
        m2[24:31, 24:31] = True

        seen_hist = []
        for f in range(1, 9):
            cur_m = [np.roll(m1, (f % 2, 0), axis=(0, 1))]
            cur_c = [(0.30 + (f % 2) * 0.005, -0.10)]
            if f != 5:  # drop obj 2 transiently on frame 5
                cur_m.append(np.roll(m2, (0, f % 2), axis=(0, 1)))
                cur_c.append((0.48, 0.08 + (f % 2) * 0.005))
            res = tracker.update(cur_m, cur_c, seq=f)
            seen_hist.append(res)

        # Frame 8: both confirmed, identical stable O01 and O02 IDs
        last = seen_hist[-1]
        self.assertEqual([r[1] for r in last], ["O01", "O02"])
        self.assertTrue(all(r[3] for r in last))

        # Dropping track 2 for > 8 frames retires it
        for f in range(9, 19):
            tracker.update([m1], [(0.30, -0.10)], seq=f)
        self.assertNotIn(2, tracker.tracks)

    def test_top_clip_and_transparent_grounding_guard(self):
        cfg = Scene3DConfig(
            workspace_x_m=(0.20, 0.70),
            workspace_y_m=(-0.25, 0.25),
            workspace_z_m=(0.0, 0.25),
            voxel_size_m=0.010,
            object_min_voxels=3,
            top_clip_margin_px=16,
            transparent_depth_gap_m=0.025,
            track_enabled=False,
        )
        K = _pinhole_K(424, 240, 204.0)
        T_cb = _oblique_cam_pose(0.0, cam_xyz=(0.20, 0.0, 0.44))

        # Project a real bottle ground center at (0.45, 0.0, 0.0) into RGB pixel (u_b, v_b)
        T_bc = np.linalg.inv(T_cb)
        p_g_cam = T_bc[:3, :3] @ np.array([0.45, 0.0, 0.0]) + T_bc[:3, 3]
        u_g = int(round(K[0, 2] + K[0, 0] * p_g_cam[0] / p_g_cam[2]))
        v_g = int(round(K[1, 2] + K[1, 1] * p_g_cam[1] / p_g_cam[2]))

        # Simulate IR penetration: 3D depth lands 70 mm behind RGB ground contact (at x = 0.52)
        xs = np.linspace(0.515, 0.545, 6)
        ys = np.linspace(-0.025, 0.025, 6)
        zs = np.linspace(0.02, 0.12, 8)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        uv = np.full((len(pts), 2), [u_g, 5.0], dtype=np.float32)  # v=5 <= 16 -> top_clipped
        rgb = np.full((len(pts), 3), 0.6, dtype=np.float32)
        vox = build_voxel_esdf(pts, rgb, np.zeros((10, 10)), K, T_cb, cfg, 0.009, carve_rays=False)

        g_pos_cam = T_bc[:3, :3] @ np.array([0.52, 0.0, 0.06]) + T_bc[:3, 3]
        mock_grasp = GraspPose(
            class_name="water bottle",
            conf=0.9,
            bbox_xyxy=(max(0, u_g - 15), 4, min(423, u_g + 15), v_g),
            center_px=(u_g, max(10, v_g // 2)),
            position=g_pos_cam,
            rotation=np.eye(3),
            tcp_rotation=None,
            jaw_width_m=0.06,
            object_length_m=0.06,
            angle_deg=0.0,
            rect_points=np.zeros((4, 2)),
            short_edge_points=np.zeros((2, 2)),
            valid_depth_pixels=50,
            mask=None,
        )
        objs = extract_3d_objects(vox, pts, pts[:, 2], uv, cfg, K_full=K, T_corr=T_cb, grasps=[mock_grasp])
        self.assertEqual(len(objs), 1)
        self.assertTrue(objs[0]["top_clipped"])
        self.assertEqual(objs[0]["semantic_label"], "water bottle")
        self.assertTrue(objs[0]["transparent_suspect"])
        self.assertIsNotNone(objs[0]["ground_cylinder"])
        self.assertAlmostEqual(objs[0]["ground_cylinder"]["cx"], 0.45, delta=0.02)

    def test_robot_visual_state_and_camera_box(self):
        from utils.rs_kinematics.model import RobotModel, TCP_FRAME

        rm = RobotModel()
        q6 = np.array([0.3, 0.55, 1.05, 0.0, 0.85, 0.0], dtype=np.float64)
        T_he = np.eye(4, dtype=np.float64)
        T_he[:3, 3] = [-0.1066, 0.0046, 0.1091]
        T_tcp = np.asarray(rm.placement(q6, TCP_FRAME).homogeneous, dtype=np.float64)
        T_cb = T_tcp @ T_he

        cfg1 = Scene3DConfig(camera_box_size_m=(0.045, 0.098, 0.042), camera_box_offset_m=(-0.008, 0.0, 0.004))
        st1 = build_robot_visual_state(q6, T_he, T_cb, _pinhole_K(), (240, 424), cfg1, robot_model=rm)
        self.assertEqual(len(st1["links"]), 8)
        self.assertEqual(len(st1["fingers"]), 2)
        self.assertEqual(len(st1["camera_box"]["corners_m"]), 8)
        expected_c1 = T_tcp[:3, :3] @ (T_he[:3, 3] + np.array([-0.008, 0.0, 0.004])) + T_tcp[:3, 3]
        np.testing.assert_allclose(st1["camera_box"]["center_xyz_m"], expected_c1, atol=1e-6)
        self.assertEqual(len(st1["frustum"]["far_corners_m"]), 4)

        cfg2 = Scene3DConfig(camera_box_size_m=(0.050, 0.100, 0.050), camera_box_offset_m=(0.012, -0.010, 0.020))
        st2 = build_robot_visual_state(q6, T_he, T_cb, _pinhole_K(), (240, 424), cfg2, robot_model=rm)
        expected_c2 = T_tcp[:3, :3] @ (T_he[:3, 3] + np.array([0.012, -0.010, 0.020])) + T_tcp[:3, 3]
        np.testing.assert_allclose(st2["camera_box"]["center_xyz_m"], expected_c2, atol=1e-6)

        # Leveled frame alignment: T_level transforms FK & cam_box onto leveled T_corr frustum origin.
        th = math.radians(4.5)
        T_level = np.eye(4, dtype=np.float64)
        T_level[:3, :3] = np.array([
            [math.cos(th), 0.0, math.sin(th)],
            [0.0, 1.0, 0.0],
            [-math.sin(th), 0.0, math.cos(th)],
        ])
        T_level[2, 3] = 0.015
        T_corr = T_level @ T_cb
        st3 = build_robot_visual_state(
            q6, T_he, T_corr, _pinhole_K(), (240, 424), cfg1, robot_model=rm, T_level=T_level
        )
        np.testing.assert_allclose(
            st3["camera_box"]["cam_origin_xyz_m"], st3["frustum"]["origin_xyz_m"], atol=1e-6
        )


class Scene3DServerAndCliTests(unittest.TestCase):
    def test_scene_3d_http_server_loopback_and_cli_conflicts(self):
        cfg = Scene3DConfig(enabled=True, port=0, voxel_size_m=0.010, temporal_window=1, plane_min_inliers=400)
        K = _pinhole_K(424, 240, 204.0)
        T_cb = _oblique_cam_pose(4.0)
        mm = _synth_plane_depth_mm(K, _oblique_cam_pose(0.0), 240, 424)
        color = np.full((240, 424, 3), 140, dtype=np.uint8)

        worker = Scene3DWorker(cfg)
        server = Scene3DServer(worker, host="127.0.0.1", port=0)
        try:
            url = server.start()
            worker.submit(color, mm, K, T_cb, np.zeros(6), force=True)
            deadline = time.monotonic() + 3.0
            snap = None
            while time.monotonic() < deadline:
                snap = worker.get_latest()
                if snap is not None:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(snap)

            with urllib.request.urlopen(f"{url}/", timeout=2.0) as r:
                self.assertEqual(r.status, 200)
                self.assertIn(b"glCanvas", r.read())

            with urllib.request.urlopen(f"{url}/api/state", timeout=2.0) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st["seq"], snap.seq)
                self.assertIn("options", st)

            with urllib.request.urlopen(f"{url}/api/scene.bin", timeout=2.0) as r:
                raw_bin = r.read()
                hdr = BIN_HEADER_STRUCT.unpack_from(raw_bin, 0)
                self.assertEqual(hdr[0], BIN_MAGIC)
                self.assertGreater(hdr[2], 0)  # n_denoised > 0

            # POST options + calibration trigger
            req = urllib.request.Request(
                f"{url}/api/options",
                data=json.dumps({"action": "calib_empty_table", "show_raw": True, "esdf_slice_z_m": 0.12}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as r:
                resp = json.loads(r.read().decode("utf-8"))
                self.assertTrue(resp["ok"])
                self.assertTrue(resp["options"]["show_raw"])
                self.assertAlmostEqual(resp["options"]["esdf_slice_z_m"], 0.12)

            # Invalid action -> HTTP 400
            bad_req = urllib.request.Request(
                f"{url}/api/options",
                data=json.dumps({"action": "bad_cmd"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=2.0)
            self.assertEqual(ctx.exception.code, 400)
        finally:
            server.close()
            worker.close()
        self.assertIsNone(server._httpd)
        self.assertFalse(worker._th.is_alive())

        # CLI fail-closed gates on scripts/main.py
        import scripts.main as main_mod
        a_def = main_mod.parse_args([])
        self.assertFalse(a_def.scene_3d)
        self.assertIsNone(a_def.scene_3d_port)

        a_on = main_mod.parse_args(["--scene-3d", "--scene-3d-port", "8790"])
        self.assertTrue(a_on.scene_3d)
        self.assertEqual(a_on.scene_3d_port, 8790)

        for bad_argv in (
            ["--scene-3d-port", "8766"],
            ["--scene-3d", "--scene-3d-port", "80"],
            ["--chat-ui", "--scene-3d", "--chat-port", "8800", "--scene-3d-port", "8800"],
        ):
            with self.subTest(bad_argv=bad_argv):
                with self.assertRaises(SystemExit) as sx:
                    main_mod.parse_args(bad_argv)
                self.assertEqual(sx.exception.code, 2)

        # live_ui.prepare_live_startup rejects malformed scene_3d block before camera/motor init
        from utils import live_ui
        bad_yaml = {"scene_3d": {"enabled": "invalid"}, "robot": {}, "camera": {"type": "realsense"}}
        fake_ops = types.SimpleNamespace(
            project_root=DEVARM,
            parse_teach_joints=lambda s: [True] * 6,
            load_config=lambda _p: dict(bad_yaml),
            set_cpp_vision_enabled=lambda _v: None,
            parse_j1lead_config=lambda _g: None,
            set_j1lead_config=lambda _c: None,
            parse_side_reobserve_cfg=lambda *a, **k: {"side_mode": "reobserve"},
            ensure_rebot_sdk_in_syspath=lambda _r=None: None,
            check_workspace_startup=lambda _c: None,
            make_camera=lambda _c: None,
        )
        res = live_ui.prepare_live_startup(
            main_mod.parse_args([]), ops=fake_ops, validate_side_gates_fn=lambda *a, **k: 0
        )
        self.assertIsNone(res)

    def test_real_181936_snapshot_replay_if_present(self):
        snap_dir = DEVARM / "Log" / "stop" / "20261128-181936_light_blue_coffee_cup"
        if not (snap_dir / "depth_mm.png").is_file() or not (snap_dir / "info.json").is_file():
            self.skipTest("20261128-181936 snapshot not present on disk")
        info = json.loads((snap_dir / "info.json").read_text(encoding="utf-8"))
        depth_mm = cv2.imread(str(snap_dir / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
        color_bgr = cv2.imread(str(snap_dir / "snapshot.png"), cv2.IMREAD_COLOR)
        K = np.asarray(info["K"], dtype=np.float64)
        T_cb = np.asarray(info["T_cam2base"], dtype=np.float64)
        T_he = np.asarray(info["T_hand_eye"], dtype=np.float64)

        yaml_cfg = load_config(DEVARM / "config" / "default.yaml")
        cfg = Scene3DConfig(**{**parse_scene_3d_config(yaml_cfg).__dict__, "temporal_window": 1})
        worker = Scene3DWorker(cfg)
        try:
            # First frame warms lazy RobotModel FK + RANSAC; second measures steady-state latency.
            for _ in range(2):
                worker.submit(color_bgr, depth_mm, K, T_cb, None, T_hand_eye=T_he, force=True)
                time.sleep(0.25)
            snap = worker.get_latest()
            self.assertIsNotNone(snap)
            self.assertTrue(snap.plane_stats["plane_ok"], snap.plane_stats)
            self.assertLess(snap.plane_stats["corrected_tilt_deg"], 0.5)
            self.assertGreater(len(snap.objects), 0)
            self.assertLessEqual(len(snap.objects), 12)
            self.assertTrue(
                any(
                    o["size_wlh_m"][2] > 0.120 and max(o["size_wlh_m"][0], o["size_wlh_m"][1]) < 0.120
                    for o in snap.objects
                ),
                snap.objects,
            )
            self.assertLess(snap.latency_ms, 150.0)
        finally:
            worker.close()


class Scene3D20261129Tests(unittest.TestCase):
    """20261129-02: Orbbec SDK triple depth filter, M3D1 RGB-D surface mesh,
    neighbor-support edge filter, watershed anti-oversplit, tentative ID pool,
    Scene3DLogger + --analyze + --scene-3d-log fail-closed."""

    def test_orbbec_sdk_depth_filters_opt_in_and_fail_safe(self):
        from drivers.camera.orbbec_gemini2 import (
            DEFAULT_DEPTH_FILTER_NAMES, OrbbecGemini2,
        )

        self.assertEqual(
            DEFAULT_DEPTH_FILTER_NAMES,
            ("SpatialAdvancedFilter", "TemporalFilter", "HoleFillingFilter"),
        )
        # Default OFF: bitwise-unchanged behaviour without opt-in.
        cam_off = OrbbecGemini2()
        self.assertFalse(cam_off._depth_filters_enabled)
        self.assertEqual(cam_off.set_depth_filters(False), [])

        # Pre-open preset path: pipeline is None -> flag stored, init deferred to open().
        cam_pre = OrbbecGemini2()
        cam_pre.set_depth_filters(True)
        self.assertTrue(cam_pre._depth_filters_enabled)
        self.assertEqual(cam_pre._depth_filters, [])

        # Fake SDK pipeline/sensor/filter objects (recommended order scrambled
        # on purpose -> driver must mount in DEFAULT_DEPTH_FILTER_NAMES order).
        calls: list[str] = []

        class _Filt:
            def __init__(self, name: str, fail: bool = False) -> None:
                self._n = name
                self._fail = fail
                self.enabled = False

            def get_name(self) -> str:
                return self._n

            def enable(self, on: bool) -> None:
                self.enabled = bool(on)

            def process(self, df):
                calls.append(self._n)
                if self._fail:
                    raise RuntimeError("filter boom")
                return types.SimpleNamespace(as_depth_frame=lambda: df)

        filters = {n: _Filt(n) for n in DEFAULT_DEPTH_FILTER_NAMES}
        recommended = [
            filters["HoleFillingFilter"],
            filters["SpatialAdvancedFilter"],
            filters["TemporalFilter"],
        ]
        sensor = types.SimpleNamespace(get_recommended_filters=lambda: recommended)
        device = types.SimpleNamespace(get_sensor=lambda _t: sensor)
        fake_pipeline = types.SimpleNamespace(get_device=lambda: device)

        cam = OrbbecGemini2()
        cam._pipeline = fake_pipeline
        mounted = cam.set_depth_filters(True)
        self.assertEqual(mounted, list(DEFAULT_DEPTH_FILTER_NAMES))
        self.assertEqual(cam._depth_filters_active, list(DEFAULT_DEPTH_FILTER_NAMES))
        self.assertEqual(cam.depth_filters_active, list(DEFAULT_DEPTH_FILTER_NAMES))
        for f in filters.values():
            self.assertTrue(f.enabled)

        H, W = 8, 12
        depth_arr = np.full((H, W), 500, dtype=np.uint16)

        class _DF:
            def get_width(self): return W
            def get_height(self): return H
            def get_data(self): return depth_arr
            def get_depth_scale(self): return 1.0
            def get_timestamp_us(self): return 0
            def get_system_timestamp_us(self): return 0
            def get_global_timestamp_us(self): return 0

        class _CF:
            def get_width(self): return W
            def get_height(self): return H
            def get_data(self): return np.zeros((H, W, 3), dtype=np.uint8)
            def get_format(self): return "RGB"
            def get_timestamp_us(self): return 0
            def get_system_timestamp_us(self): return 0
            def get_global_timestamp_us(self): return 0

        frameset = types.SimpleNamespace(
            get_color_frame=lambda: _CF(), get_depth_frame=lambda: _DF()
        )
        OBFormat = types.SimpleNamespace(MJPG=object(), RGB="RGB", YUYV=object())

        calls.clear()
        _bgr, dmm = cam._decode_frameset(
            frameset, OBFormat=OBFormat,
            t_mono_before=0.0, t_mono_arrival=0.0, t_wall_arrival=0.0,
        )
        self.assertIsNotNone(dmm)
        self.assertEqual(int(dmm.max()), 500)
        self.assertEqual(calls, list(DEFAULT_DEPTH_FILTER_NAMES))
        self.assertTrue(cam.last_frame_meta["depth_filters_enabled"])
        self.assertEqual(
            cam.last_frame_meta["depth_filters_active"], list(DEFAULT_DEPTH_FILTER_NAMES)
        )

        # Default-off decode never touches the filter chain.
        calls.clear()
        _b2, d2 = cam_off._decode_frameset(
            frameset, OBFormat=OBFormat,
            t_mono_before=0.0, t_mono_arrival=0.0, t_wall_arrival=0.0,
        )
        self.assertIsNotNone(d2)
        self.assertEqual(calls, [])
        self.assertFalse(cam_off.last_frame_meta["depth_filters_enabled"])

        # Fail-safe: a raising filter keeps the last good depth frame flowing.
        filters["TemporalFilter"]._fail = True
        calls.clear()
        _b3, d3 = cam._decode_frameset(
            frameset, OBFormat=OBFormat,
            t_mono_before=0.0, t_mono_arrival=0.0, t_wall_arrival=0.0,
        )
        self.assertIsNotNone(d3)
        self.assertEqual(int(d3.max()), 500)
        self.assertEqual(cam.set_depth_filters(False), [])
        self.assertEqual(cam._depth_filters_active, [])
        self.assertEqual(cam.depth_filters_active, [])

    def test_startup_sdk_filter_sync_and_webgl_attrib_cleanup(self):
        from utils.scene_3d_ui import _HTML_PAGE

        wcfg = Scene3DConfig(
            enabled=True, port=0, depth_stride=1, mesh_stride=1,
            temporal_window=1, track_enabled=False,
            sdk_depth_filters=True, plane_min_inliers=300, voxel_size_m=0.012,
        )
        names = ["SpatialAdvancedFilter", "TemporalFilter", "HoleFillingFilter"]
        worker = Scene3DWorker(wcfg, initial_sdk_filters_active=names)
        try:
            self.assertEqual(worker.sdk_filter_status(), {"enabled": True, "active": names})
            color, mm, K, T = self._block_depth_scene()
            worker.submit(color, mm, K, T, np.zeros(6), force=True)
            deadline = time.monotonic() + 4.0
            snap = None
            while time.monotonic() < deadline:
                snap = worker.get_latest()
                if snap is not None:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(snap)
            self.assertEqual(
                snap.state_dict["sdk_depth_filters"],
                {"enabled": True, "active": names},
            )
        finally:
            worker.close()

        # drawMesh enables attrib 2 (color) and must disable it before point/line passes.
        idx_draw = _HTML_PAGE.find("function drawMesh()")
        self.assertGreater(idx_draw, 0)
        idx_next = _HTML_PAGE.find("function boxEdges", idx_draw)
        self.assertIn("gl.disableVertexAttribArray(2);", _HTML_PAGE[idx_draw:idx_next])

    def _block_depth_scene(self):
        """160x240 strided frame: z=0 table + 40 mm block + 260 mm spikes."""
        K = _pinhole_K(240, 160, 200.0)
        T = _oblique_cam_pose(0.0)
        mm = _synth_plane_depth_mm(K, T, 160, 240)
        mm[60:110, 80:160] -= 40.0  # 40 mm cliff block
        mm[10, 10] += 260.0
        mm[140, 200] += 260.0
        color = np.full((160, 240, 3), 140, dtype=np.uint8)
        color[60:110, 80:160] = (60, 120, 220)
        return color, mm.astype(np.float32), K, T

    def test_rgbd_surface_mesh_tears_at_depth_cliffs_and_packs_m3d1(self):
        color, mm, K, T = self._block_depth_scene()
        cfg = Scene3DConfig(
            depth_stride=1, mesh_stride=1, mesh_enabled=True,
            mesh_tear_mm=22.0, mesh_tear_rel=0.045,
            workspace_x_m=(0.10, 0.85), workspace_y_m=(-0.55, 0.45),
            workspace_z_m=(-0.06, 0.45),
        )
        valid = mm > 140.0
        verts, tris, info = build_rgbd_surface_mesh(
            color, mm, K, T, cfg, valid_mask=valid, eff_min_h_m=0.013
        )
        self.assertGreater(info["n_tris"], 1000)
        self.assertEqual(info["n_verts"], len(verts))
        self.assertEqual(info["n_tris"], len(tris))

        pos = verts["pos"]
        tri_pos = pos[tris]  # (M,3,3)
        z_span = tri_pos[..., 2].max(axis=1) - tri_pos[..., 2].min(axis=1)
        # Zero stretch triangles across the 40 mm cliff (tear threshold ~22 mm).
        self.assertLess(float(z_span.max()), 0.030)
        zc = tri_pos[..., 2].mean(axis=1)
        self.assertTrue(bool(np.any(zc > 0.025)), "expected block-top triangles")
        self.assertTrue(bool(np.any(zc < 0.006)), "expected tabletop triangles")

        # Normals face the camera (opposite of T_corr optical axis).
        cam_fwd = T[:3, 2] / np.linalg.norm(T[:3, 2])
        nrm = verts["nrm"][:, :3].astype(np.float32) / 127.0
        nl = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.maximum(nl, 1e-6)
        facing = (nrm @ (-cam_fwd)) > 0.0
        self.assertGreater(float(facing.mean()), 0.80)

        # M3D1 binary packet: exact byte length contract.
        pkt = pack_mesh_binary(seq=7, verts=verts, tris=tris, eff_min_h_m=0.013)
        self.assertEqual(pkt[:4], MESH_MAGIC)
        _sq, n_v, n_i = struct.unpack_from("<III", pkt, 4)
        self.assertEqual(n_v, len(verts))
        self.assertEqual(n_i, int(tris.size))
        self.assertEqual(len(pkt), 24 + n_v * 20 + n_i * 4)
        eh, ht = struct.unpack_from("<ff", pkt, 16)
        self.assertAlmostEqual(eh, 0.013)
        self.assertGreater(ht, eh)
        # Empty packet stays a valid 24-byte header.
        self.assertEqual(len(empty_mesh_packet(3)), 24)

        # End-to-end: worker snapshot + GET /api/mesh.bin returns M3D1.
        wcfg = Scene3DConfig(
            enabled=True, port=0, depth_stride=1, mesh_stride=1,
            temporal_window=1, track_enabled=False,
            plane_min_inliers=300, voxel_size_m=0.012,
        )
        worker = Scene3DWorker(wcfg)
        server = Scene3DServer(worker, host="127.0.0.1", port=0)
        try:
            url = server.start()
            worker.submit(color, mm, K, T, np.zeros(6), force=True)
            deadline = time.monotonic() + 4.0
            snap = None
            while time.monotonic() < deadline:
                snap = worker.get_latest()
                if snap is not None:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(snap)
            self.assertTrue(snap.mesh_packet[:4] == MESH_MAGIC)
            self.assertGreater(snap.state_dict["counts"]["mesh_tris"], 1000)
            with urllib.request.urlopen(f"{url}/api/mesh.bin", timeout=2.0) as r:
                self.assertEqual(r.status, 200)
                body = r.read()
            self.assertEqual(body[:4], MESH_MAGIC)
            mv, mi = struct.unpack_from("<II", body, 8)
            self.assertGreater(mv, 500)
            self.assertGreaterEqual(mi, 1500)
            self.assertEqual(len(body), 24 + mv * 20 + mi * 4)
        finally:
            server.close()
            worker.close()

    def test_neighbor_support_preserves_block_edges_over_range_filter(self):
        H, W = 200, 300
        mm = np.full((H, W), 500.0, dtype=np.float32)
        mm[60:140, 60:180] = 460.0  # 40 mm block
        valid = mm > 0
        spikes = [(10, 10), (30, 250), (100, 290), (170, 40), (185, 120)]
        for r, c in spikes:
            mm[r, c] = 700.0

        ns = neighbor_support_filter(mm, valid, tol_mm=12.0, rel_tol=0.025, min_count=3)
        fp = flying_pixels(mm, valid, ks=5, abs_mm=15.0, rel=0.04)
        self.assertIsNotNone(fp)

        for r, c in spikes:
            self.assertTrue(bool(ns[r, c]), f"neighbor filter kept spike {(r, c)}")
            self.assertTrue(bool(fp[r, c]), f"range filter kept spike {(r, c)}")

        # First interior ring of the block (the cliff edge): neighbor-support
        # keeps nearly all of it, legacy range filter gnaws it into grooves.
        ring = np.zeros((H, W), dtype=bool)
        ring[60:62, 60:180] = True
        ring[138:140, 60:180] = True
        ring[60:140, 60:62] = True
        ring[60:140, 178:180] = True
        kept_ns = int((valid & ring & ~ns).sum())
        kept_fp = int((valid & ring & ~fp).sum())
        self.assertGreater(kept_ns, 0)
        self.assertGreater(
            kept_ns, kept_fp,
            f"neighbor_support kept {kept_ns} ring px vs range {kept_fp}",
        )
        # Flat tabletop far from the block is untouched by both filters.
        far = np.zeros((H, W), dtype=bool)
        far[150:190, 200:280] = True
        self.assertFalse(bool((valid & far & ns).any()))
        self.assertFalse(bool((valid & far & fp).any()))

    def test_tracker_tentative_pool_prevents_id_explosion(self):
        tracker = Object3DTracker(
            iou_thr=0.25, max_centroid_dist_m=0.060,
            max_missed=8, confirm_m=6, confirm_n=4,
        )
        rng = np.random.default_rng(123)
        H = W = 80

        def _blob(r0: int, c0: int, sz: int) -> np.ndarray:
            m = np.zeros((H, W), dtype=bool)
            m[r0:r0 + sz, c0:c0 + sz] = True
            return m

        real1 = _blob(10, 10, 7)
        real2 = _blob(50, 50, 7)
        cents_real = [(0.30, -0.10), (0.55, 0.12)]

        # ~34 flicker events (1-2 frames each) at random spots, frames 1..36 so
        # every tentative track ages out (max_missed=8) before frame 50.
        events = []
        tries = 0
        while len(events) < 34 and tries < 400:
            tries += 1
            f0 = int(rng.integers(1, 36))
            dur = 1 if rng.random() < 0.6 else 2
            r0 = int(rng.integers(6, H - 10))
            c0 = int(rng.integers(6, W - 10))
            if (r0 < 22 and c0 < 22) or (42 < r0 < 62 and 42 < c0 < 62):
                continue
            cen = (float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.35, 0.35)))
            if math.hypot(cen[0] - cents_real[0][0], cen[1] - cents_real[0][1]) < 0.09:
                continue
            if math.hypot(cen[0] - cents_real[1][0], cen[1] - cents_real[1][1]) < 0.09:
                continue
            events.append((f0, dur, _blob(r0, c0, int(rng.integers(4, 8))), cen))
        self.assertGreaterEqual(len(events), 25)

        for f in range(1, 51):
            masks = [real1.copy(), real2.copy()]
            cents = list(cents_real)
            for f0, dur, m, cen in events:
                if f0 <= f < f0 + dur:
                    masks.append(m.copy())
                    cents.append(cen)
            tracker.update(masks, cents, seq=f)

        # Two real objects promote to O01/O02; flicker never burns next_id.
        self.assertLessEqual(tracker.next_id, 4, f"next_id exploded: {tracker.next_id}")
        self.assertGreaterEqual(
            tracker.tentative_dropped_total, 20,
            f"tentative drops too few: {tracker.tentative_dropped_total}",
        )
        res = tracker.update(
            [real1.copy(), real2.copy()], list(cents_real), seq=51
        )
        labels = sorted(r[1] for r in res)
        self.assertEqual(labels, ["O01", "O02"])
        self.assertTrue(all(r[3] for r in res))

    def test_scene_3d_logger_analyze_and_cli_fail_closed(self):
        import tempfile
        from utils.scene_3d import Scene3DLogger

        with tempfile.TemporaryDirectory() as td:
            log_dir = Path(td) / "scene3d"
            lg = Scene3DLogger(log_dir, keyframe_interval_s=0.2, max_keyframes=60)
            sess = lg.start()
            self.assertIsNotNone(sess)
            self.assertTrue((sess / "keyframes").is_dir())

            color = np.full((32, 48, 3), 120, dtype=np.uint8)
            depth = np.full((32, 48), 500, dtype=np.uint16)
            for i in range(1, 6):
                lg.record_frame({
                    "seq": i,
                    "latency_ms": 10.0 + i,
                    "plane": {"ok": True, "tilt_deg": 0.1, "resid_sigma_mm": 1.0},
                    "denoiser": {
                        "raw_valid": 1000, "denoised_valid": 900,
                        "flying_removed": 50, "edge_filter_mode": "neighbor_support",
                    },
                    "mesh": {"n_verts": 800, "n_tris": 1500, "build_ms": 5.0},
                    "counts": {"objects": 2, "mesh_verts": 800, "mesh_tris": 1500},
                    "objects": [{
                        "id": "O01", "confirmed": True,
                        "size_wlh_m": [0.05, 0.05, 0.05], "n_voxels": 10,
                    }],
                    "warnings": ["w" + str(i)] if i == 3 else [],
                })
                lg.maybe_keyframe(
                    color, depth,
                    {"seq": i, "anomaly": i == 3, "reason": "anomaly" if i == 3 else "periodic"},
                    force=(i == 5),
                )
            lg.close()

            self.assertEqual(lg.frames_count, 5)
            self.assertGreaterEqual(lg.keyframes_count, 2)
            lines = (sess / "frames.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 5)
            kfs = sorted((sess / "keyframes").iterdir())
            self.assertGreaterEqual(len(kfs), 2)
            for kf in kfs:
                self.assertTrue((kf / "snapshot.png").is_file())
                self.assertTrue((kf / "depth_mm.png").is_file())
                self.assertTrue((kf / "info.json").is_file())
            summary = json.loads((sess / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["frames"], 5)
            self.assertEqual(summary["keyframes"], lg.keyframes_count)

            # --analyze hotspot report exits 0.
            import scripts.analysis.scene_3d_offline_viewer as offv
            self.assertEqual(offv.main(["--analyze", str(sess)]), 0)

        # --scene-3d-log is fail-closed without --scene-3d (exit 2).
        import scripts.main as main_mod
        with self.assertRaises(SystemExit) as sx:
            main_mod.parse_args(["--scene-3d-log"])
        self.assertEqual(sx.exception.code, 2)
        a_ok = main_mod.parse_args(["--scene-3d", "--scene-3d-log"])
        self.assertTrue(a_ok.scene_3d)
        self.assertTrue(a_ok.scene_3d_log)

        # 181936 real replay: M3D1 mesh present, fast, zero fabricated primitives.
        snap_dir = DEVARM / "Log" / "stop" / "20261128-181936_light_blue_coffee_cup"
        if not ((snap_dir / "depth_mm.png").is_file() and (snap_dir / "info.json").is_file()):
            self.skipTest("20261128-181936 snapshot not present on disk")
        info = json.loads((snap_dir / "info.json").read_text(encoding="utf-8"))
        depth_mm = cv2.imread(str(snap_dir / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
        color_bgr = cv2.imread(str(snap_dir / "snapshot.png"), cv2.IMREAD_COLOR)
        K = np.asarray(info["K"], dtype=np.float64)
        T_cb = np.asarray(info["T_cam2base"], dtype=np.float64)
        T_he = np.asarray(info["T_hand_eye"], dtype=np.float64)

        yaml_cfg = load_config(DEVARM / "config" / "default.yaml")
        cfg = Scene3DConfig(**{**parse_scene_3d_config(yaml_cfg).__dict__, "temporal_window": 1})
        worker = Scene3DWorker(cfg)
        try:
            for _ in range(2):
                worker.submit(color_bgr, depth_mm, K, T_cb, None, T_hand_eye=T_he, force=True)
                time.sleep(0.25)
            snap = worker.get_latest()
            self.assertIsNotNone(snap)
            self.assertTrue(snap.mesh_packet[:4] == MESH_MAGIC)
            self.assertGreater(snap.state_dict["counts"]["mesh_tris"], 10000)
            self.assertLess(snap.latency_ms, 150.0)
            for o in snap.objects:
                self.assertNotIn("primitive", o)
                self.assertNotIn("shape_type", o)
                self.assertNotIn("fill_ratio", o)
        finally:
            worker.close()



class Scene3DServerModeTests(unittest.TestCase):
    """TXM1 textured-mesh, offline NBV read-only, and read_only HTTP 405 checks."""

    def _worker_frame(self):
        K = _pinhole_K(240, 160, 200.0)
        T = _oblique_cam_pose(0.0)
        mm = _synth_plane_depth_mm(K, T, 160, 240)
        mm[60:110, 80:160] -= 40.0
        color = np.full((160, 240, 3), 140, dtype=np.uint8)
        color[60:110, 80:160] = (60, 120, 220)
        return color, mm.astype(np.float32), K, T

    def _wait_snap(self, worker, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            s = worker.get_latest()
            if s is not None:
                return s
            time.sleep(0.02)
        return None

    def test_clear_rgb_pair_preserves_mesh_and_projects_to_source_pixels(self):
        color, mm, K, T = self._worker_frame()
        y, x = np.indices(mm.shape)
        color = np.stack((x % 251, y % 251, (3*x + 5*y) % 251), axis=-1).astype(np.uint8)
        cfg = Scene3DConfig(
            enabled=True, depth_stride=2, mesh_enabled=True, temporal_window=1,
            plane_min_inliers=300, voxel_size_m=0.012,
            track_enabled=False, flying_pixel_filter=False,
        )
        worker = Scene3DWorker(cfg)
        server = Scene3DServer(worker, host='127.0.0.1', port=0, read_only=False)
        try:
            url = server.start()
            worker.submit(color, mm, K, T, np.zeros(6), force=True)
            snap = self._wait_snap(worker)
            self.assertIsNotNone(snap)
            with urllib.request.urlopen(f'{url}/api/textured-mesh.bin', timeout=2.0) as r:
                packet = r.read()
            with urllib.request.urlopen(f'{url}/api/mesh.bin', timeout=2.0) as r:
                legacy = r.read()
            magic, mesh_len, *p = struct.unpack_from('<4sI12f', packet)
            self.assertEqual(magic, b'TXM1')
            self.assertEqual(packet[56:56 + mesh_len], legacy)
            self.assertEqual(legacy, snap.mesh_packet)
            image = cv2.imdecode(np.frombuffer(packet[56 + mesh_len:], np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(image, color)
            n_verts = struct.unpack_from('<I', legacy, 8)[0]
            self.assertGreater(n_verts, 100)
            verts = np.frombuffer(legacy, MESH_VERT_DTYPE, count=n_verts, offset=24)
            P = np.asarray(p).reshape(3, 4)
            h = verts['pos'] @ P[:, :3].T + P[:, 3]
            u, v = np.floor(h[:, :2] / h[:, 2:] * np.array(mm.shape[::-1])).astype(int).T
            np.testing.assert_array_equal(image[v, u, ::-1], verts['col'][:, :3])
        finally:
            server.close()
            worker.close()

    def test_offline_nbv_payload_is_loopback_read_only_and_opt_in(self):
        worker = mock.Mock()
        payload = {'source': 'synthetic', 'alignment': 'MISSING', 'targets': {}}
        with self.assertRaises(ValueError):
            Scene3DServer(worker, port=0, offline_nbv=payload)
        with self.assertRaises(ValueError):
            Scene3DServer(worker, host='0.0.0.0', port=0, read_only=True, offline_nbv=payload)
        for enabled in (False, True):
            server = Scene3DServer(worker, port=0, read_only=True,
                                   offline_nbv=payload if enabled else None)
            try:
                url = server.start()
                with urllib.request.urlopen(url + '/', timeout=2) as r:
                    self.assertEqual(b'nbvRequest' in r.read(), enabled)
                if enabled:
                    with urllib.request.urlopen(url + '/api/offline-nbv', timeout=2) as r:
                        self.assertEqual(json.load(r), payload)
                else:
                    with self.assertRaises(urllib.error.HTTPError) as exc:
                        urllib.request.urlopen(url + '/api/offline-nbv', timeout=2)
                    self.assertEqual(exc.exception.code, 404)
                req = urllib.request.Request(url + '/api/options', data=b'{}', method='POST')
                with self.assertRaises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(req, timeout=2)
                self.assertEqual(exc.exception.code, 405)
            finally:
                server.close()

    def test_read_only_server_405_and_local_page(self):
        color, mm, K, T = self._worker_frame()
        cfg = Scene3DConfig(
            enabled=True, port=0, depth_stride=2, mesh_enabled=True,
            temporal_window=1, plane_min_inliers=300, voxel_size_m=0.012,
            track_enabled=False, flying_pixel_filter=False,
        )
        worker = Scene3DWorker(cfg)
        server = Scene3DServer(worker, host="127.0.0.1", port=0, read_only=True)
        try:
            url = server.start()
            worker.submit(color, mm, K, T, np.zeros(6), force=True)
            self._wait_snap(worker)
            with urllib.request.urlopen(f"{url}/", timeout=2.0) as r:
                page = r.read().decode("utf-8")
            self.assertIn('S3D_READ_ONLY = true', page)
            self.assertIn('value="flat_diag"', page)
            with urllib.request.urlopen(f"{url}/api/state", timeout=2.0) as r:
                self.assertEqual(r.status, 200)
            with urllib.request.urlopen(f"{url}/api/mesh.bin", timeout=2.0) as r:
                self.assertEqual(r.read()[:4], MESH_MAGIC)
            req = urllib.request.Request(
                f"{url}/api/options",
                data=json.dumps({"mesh_stride": 2}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with self.assertRaises(urllib.error.HTTPError) as he:
                urllib.request.urlopen(req, timeout=2.0)
            self.assertEqual(he.exception.code, 405)
        finally:
            server.close()
            worker.close()
        worker2 = Scene3DWorker(cfg)
        server2 = Scene3DServer(worker2, host="127.0.0.1", port=0)
        try:
            url2 = server2.start()
            with urllib.request.urlopen(f"{url2}/", timeout=2.0) as r:
                page2 = r.read().decode("utf-8")
            self.assertIn('S3D_READ_ONLY = false', page2)
            self.assertNotIn('value="flat_diag"', page2)
            req = urllib.request.Request(
                f"{url2}/api/options",
                data=json.dumps({"mesh_stride": 4}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=2.0) as r:
                resp = json.loads(r.read().decode("utf-8"))
            self.assertTrue(resp["ok"])
        finally:
            server2.close()
            worker2.close()


if __name__ == "__main__":
    unittest.main()
