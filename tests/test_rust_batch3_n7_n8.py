"""Pure offline parity, fail-closed & benchmark tests for Batch 3 N7 + N8.

N7: container_rim Rust kernels (inspect_in_hand_object, fit_cylinder_rim,
    fit_rim_locked_radius) vs Python reference in utils/container_place.py.
N8: symmetric_nn_stats_core vs _symmetric_nn_stats / evaluate_two_view_overlap
    in utils/scene_3d_nbv_core.py.
"""

from __future__ import annotations

import math
import statistics
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (REPO, GRASP, GRASP.parent / "reBotArm_control_py"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils.container_place import (  # noqa: E402
    fit_cylinder_rim,
    fit_rim_locked_radius,
    inspect_in_hand_object,
    parse_container_place_config,
)
from utils.scene_3d_nbv_core import (  # noqa: E402
    CapturedView,
    _symmetric_nn_stats,
    evaluate_two_view_overlap,
)


def _tcp_cam_T() -> np.ndarray:
    R = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [-0.090, 0.0, 0.0]
    return T


def _synth_rim_cloud(rng: np.random.Generator, *, occluded_frac: float = 0.0, clutter: bool = False):
    center = np.array([0.360, -0.045], dtype=np.float64)
    radius = 0.0425
    table_z = 0.0
    z_rim = 0.104
    ang = rng.uniform(0.0, 2.0 * math.pi, 4200)
    keep = np.abs((ang - math.pi + math.pi) % (2.0 * math.pi) - math.pi) > math.pi * occluded_frac
    rad = radius + rng.normal(0.0, 0.0006, len(ang))
    zwall = z_rim - rng.uniform(0.0, 0.021, len(ang))
    wall = np.column_stack([
        center[0] + rad[keep] * np.cos(ang[keep]),
        center[1] + rad[keep] * np.sin(ang[keep]),
        zwall[keep] + rng.normal(0.0, 0.0004, int(np.count_nonzero(keep))),
    ])
    angt = rng.uniform(0.0, 2.0 * math.pi, 1600)
    keept = np.abs((angt - math.pi + math.pi) % (2.0 * math.pi) - math.pi) > math.pi * occluded_frac
    radt = radius + rng.normal(0.0, 0.0004, len(angt))
    top = np.column_stack([
        center[0] + radt[keept] * np.cos(angt[keept]),
        center[1] + radt[keept] * np.sin(angt[keept]),
        z_rim + rng.normal(0.0, 0.0005, int(np.count_nonzero(keept))),
    ])
    bg = np.column_stack([
        center[0] + rng.uniform(-0.09, 0.09, 1600),
        center[1] + rng.uniform(-0.09, 0.09, 1600),
        table_z + rng.normal(0.0, 0.0007, 1600),
    ])
    parts = [wall, top, bg]
    if clutter:
        blk = np.column_stack([
            center[0] + rng.uniform(-0.025, 0.025, 900),
            center[1] + rng.uniform(-0.015, 0.015, 900),
            z_rim + rng.uniform(-0.006, 0.022, 900),
        ])
        parts.append(blk)
    return np.vstack(parts), (float(center[0]), float(center[1])), table_z, z_rim, radius


class TestN7ContainerRimRustParity(unittest.TestCase):
    def test_fit_cylinder_rim_and_locked_parity(self) -> None:
        cfg = parse_container_place_config(None)
        self.assertFalse(cfg.rust_backend)

        rng = np.random.default_rng(20261202)
        pts, rough_xy, tz, z_rim, radius = _synth_rim_cloud(rng, occluded_frac=0.0)
        py_free = fit_cylinder_rim(pts, rough_xy, tz, cfg, prior_height_m=z_rim - tz, use_rust=False)
        rs_free = fit_cylinder_rim(pts, rough_xy, tz, cfg, prior_height_m=z_rim - tz, use_rust=True)
        self.assertEqual(py_free.ok, rs_free.ok)
        self.assertEqual(py_free.reason, rs_free.reason)
        self.assertEqual(py_free.inlier_count, rs_free.inlier_count)
        self.assertAlmostEqual(py_free.center_xy_m[0], rs_free.center_xy_m[0], places=9)
        self.assertAlmostEqual(py_free.center_xy_m[1], rs_free.center_xy_m[1], places=9)
        self.assertAlmostEqual(py_free.radius_m, rs_free.radius_m, places=9)
        self.assertAlmostEqual(py_free.z_rim_m, rs_free.z_rim_m, places=9)
        self.assertAlmostEqual(py_free.arc_span_deg, rs_free.arc_span_deg, places=7)
        self.assertAlmostEqual(py_free.residual_mad_m, rs_free.residual_mad_m, places=9)

        # Also check automatic prior_height estimation (prior_height_m=None)
        py_auto = fit_cylinder_rim(pts, rough_xy, tz, cfg, use_rust=False)
        rs_auto = fit_cylinder_rim(pts, rough_xy, tz, cfg, use_rust=True)
        self.assertEqual(py_auto.ok, rs_auto.ok)
        self.assertAlmostEqual(py_auto.center_xy_m[0], rs_auto.center_xy_m[0], places=9)
        self.assertAlmostEqual(py_auto.z_rim_m, rs_auto.z_rim_m, places=9)

        # Stage-4 locked radius under occlusion + clutter
        pts_c, rough_c, _, z_rim_c, rad_c = _synth_rim_cloud(rng, occluded_frac=0.58, clutter=True)
        py_lk = fit_rim_locked_radius(pts_c, rough_c, rad_c, z_rim_c, cfg, use_rust=False)
        rs_lk = fit_rim_locked_radius(pts_c, rough_c, rad_c, z_rim_c, cfg, use_rust=True)
        self.assertEqual(py_lk.ok, rs_lk.ok)
        self.assertEqual(py_lk.reason, rs_lk.reason)
        self.assertEqual(py_lk.inlier_count, rs_lk.inlier_count)
        self.assertAlmostEqual(py_lk.center_xy_m[0], rs_lk.center_xy_m[0], places=9)
        self.assertAlmostEqual(py_lk.center_xy_m[1], rs_lk.center_xy_m[1], places=9)
        self.assertAlmostEqual(py_lk.z_rim_m, rs_lk.z_rim_m, places=9)

    def test_inspect_in_hand_object_parity(self) -> None:
        cfg = parse_container_place_config(None)
        K = np.array([[610.0, 0.0, 424.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = _tcp_cam_T()
        rng = np.random.default_rng(77)

        depth = np.zeros((480, 848), dtype=np.float32)
        # Held block ROI around image center -> ~120..140 mm (protruding 30..50 mm past TCP)
        depth[200:280, 380:470] = rng.uniform(118.0, 138.0, (80, 90)).astype(np.float32)
        # Finger pad side strips (should be filtered out symmetrically)
        depth[220:260, 480:505] = 95.0
        depth[220:260, 345:370] = 95.0

        py_est = inspect_in_hand_object(depth, K, T, 0.036, cfg, R_inner_m=0.0425, use_rust=False)
        rs_est = inspect_in_hand_object(depth, K, T, 0.036, cfg, R_inner_m=0.0425, use_rust=True)
        self.assertTrue(py_est.present)
        self.assertEqual(py_est.present, rs_est.present)
        self.assertEqual(py_est.reason, rs_est.reason)
        self.assertEqual(py_est.n_pts, rs_est.n_pts)
        np.testing.assert_allclose(py_est.center_tcp_m, rs_est.center_tcp_m, atol=1e-9)
        np.testing.assert_allclose(py_est.center_cam_m, rs_est.center_cam_m, atol=1e-9)
        self.assertAlmostEqual(py_est.protrusion_below_tcp_m, rs_est.protrusion_below_tcp_m, places=9)
        self.assertAlmostEqual(py_est.horiz_radius_m, rs_est.horiz_radius_m, places=9)
        self.assertAlmostEqual(py_est.clearance_m, rs_est.clearance_m, places=9)
        np.testing.assert_allclose(py_est.points_tcp_m, rs_est.points_tcp_m, atol=1e-6)

        # Empty depth -> present=False fail-safe parity
        empty_d = np.zeros((120, 160), dtype=np.float32)
        py_e = inspect_in_hand_object(empty_d, K, T, 0.030, cfg, use_rust=False)
        rs_e = inspect_in_hand_object(empty_d, K, T, 0.030, cfg, use_rust=True)
        self.assertFalse(py_e.present)
        self.assertFalse(rs_e.present)
        self.assertEqual(py_e.reason, rs_e.reason)

    def test_n7_bench_and_fail_closed(self) -> None:
        cfg = parse_container_place_config({"rust_backend": True})
        self.assertTrue(cfg.rust_backend)
        with self.assertRaises(ValueError):
            parse_container_place_config({"rust_backend": "yes"})

        K = np.array([[610.0, 0.0, 424.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = _tcp_cam_T()
        rng = np.random.default_rng(99)
        depth = np.zeros((480, 848), dtype=np.float32)
        depth[160:320, 320:520] = rng.uniform(118.0, 142.0, (160, 200)).astype(np.float32)
        pts_rim, rough_xy, tz, z_rim, rad = _synth_rim_cloud(rng, occluded_frac=0.3, clutter=True)

        py_times = []
        rs_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            inspect_in_hand_object(depth, K, T, 0.036, cfg, R_inner_m=0.0425, use_rust=False)
            fit_rim_locked_radius(pts_rim, rough_xy, rad, z_rim, cfg, use_rust=False)
            py_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            inspect_in_hand_object(depth, K, T, 0.036, cfg, R_inner_m=0.0425, use_rust=True)
            fit_rim_locked_radius(pts_rim, rough_xy, rad, z_rim, cfg, use_rust=True)
            rs_times.append((time.perf_counter() - t1) * 1000.0)

        py_med = statistics.median(py_times)
        rs_med = statistics.median(rs_times)
        print(f"[N7 bench] inspect+locked_rim median: Python={py_med:.2f} ms, Rust={rs_med:.2f} ms ({py_med / max(rs_med, 1e-6):.1f}x)")
        self.assertLess(rs_med, py_med)

        # Fail-closed when container_rim symbols missing from wheel
        import rust_core  # noqa: PLC0415

        fake_mod = types.SimpleNamespace()
        with mock.patch("rust_core.require_rust_core", return_value=fake_mod):
            with self.assertRaises(RuntimeError):
                inspect_in_hand_object(depth, K, T, 0.036, cfg, use_rust=True)


class TestN8SymmetricNnRustParity(unittest.TestCase):
    def test_symmetric_nn_and_evaluate_two_view_overlap_parity(self) -> None:
        rng = np.random.default_rng(12345)
        pts1 = rng.uniform([0.2, -0.2, 0.0], [0.6, 0.2, 0.12], (4500, 3)).astype(np.float64)
        shift = np.array([0.004, -0.003, 0.002], dtype=np.float64)
        pts2 = pts1[:4200] + shift + rng.normal(0.0, 0.0005, (4200, 3))

        py = _symmetric_nn_stats(pts1, pts2, max_pts=4000, max_dist_m=0.050, use_rust=False)
        rs = _symmetric_nn_stats(pts1, pts2, max_pts=4000, max_dist_m=0.050, use_rust=True)
        self.assertEqual(py["n_overlap"], rs["n_overlap"])
        for k in ("median_3d_mm", "p90_3d_mm", "rms_3d_mm", "median_xy_mm", "p90_xy_mm", "median_z_mm", "p90_z_mm"):
            self.assertAlmostEqual(py[k], rs[k], places=6, msg=f"mismatch key={k}")

        # Full evaluate_two_view_overlap parity with rust_backend=False vs True
        t1 = np.eye(4, dtype=np.float64)
        t1[:3, 3] = [0.20, -0.15, 0.40]
        ang = math.radians(22.0)
        t2 = np.eye(4, dtype=np.float64)
        t2[:3, :3] = np.array([
            [math.cos(ang), -math.sin(ang), 0.0],
            [math.sin(ang), math.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ])
        t2[:3, 3] = [0.22, 0.15, 0.40]
        K_d = np.array([[600.0, 0.0, 424.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        c_d = np.zeros((16, 16, 3), dtype=np.uint8)
        d_d = np.full((16, 16), 400.0, dtype=np.float32)
        v1 = CapturedView(
            label="v1", color_bgr=c_d, depth_mm=d_d, K=K_d, q6=np.zeros(6),
            T_tcp=None, T_hand_eye=None, T_cam2base_raw=t1, dq_capture_deg=0.0, wall_ts=0.0,
            pts_all=pts1, rgb_all=np.zeros((len(pts1), 3), dtype=np.float32),
            h_all=pts1[:, 2], pts_fg=pts1[:1500], rgb_fg=np.zeros((1500, 3), dtype=np.float32),
            plane_raw=None, mesh_verts=np.zeros((0,)), mesh_tris=np.zeros((0, 3)), robot_vis={},
        )
        v2 = CapturedView(
            label="v2", color_bgr=c_d, depth_mm=d_d, K=K_d, q6=np.array([ang, 0.0, 0.0, 0.0, 0.0, 0.0]),
            T_tcp=None, T_hand_eye=None, T_cam2base_raw=t2, dq_capture_deg=0.0, wall_ts=1.0,
            pts_all=pts2, rgb_all=np.zeros((len(pts2), 3), dtype=np.float32),
            h_all=pts2[:, 2], pts_fg=pts2[:1500], rgb_fg=np.zeros((1500, 3), dtype=np.float32),
            plane_raw=None, mesh_verts=np.zeros((0,)), mesh_tris=np.zeros((0, 3)), robot_vis={},
        )
        rep_py = evaluate_two_view_overlap(v1, v2, rust_backend=False)
        rep_rs = evaluate_two_view_overlap(v1, v2, rust_backend=True)
        self.assertEqual(rep_py["verdict_code"], rep_rs["verdict_code"])
        self.assertEqual(rep_py["foreground_overlap"], rep_rs["foreground_overlap"])
        self.assertEqual(rep_py["scene_overlap"], rep_rs["scene_overlap"])

        # Benchmark 8000 vs 8000 points
        p_big1 = rng.uniform([0.2, -0.2, 0.0], [0.6, 0.2, 0.12], (12000, 3)).astype(np.float64)
        p_big2 = p_big1 + shift + rng.normal(0.0, 0.0005, p_big1.shape)
        py_t, rs_t = [], []
        for _ in range(5):
            t0 = time.perf_counter()
            _symmetric_nn_stats(p_big1, p_big2, max_pts=8000, use_rust=False)
            py_t.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            _symmetric_nn_stats(p_big1, p_big2, max_pts=8000, use_rust=True)
            rs_t.append((time.perf_counter() - t0) * 1000.0)
        py_m = statistics.median(py_t)
        rs_m = statistics.median(rs_t)
        print(f"[N8 bench] symmetric_nn 8k median: Python={py_m:.2f} ms, Rust={rs_m:.2f} ms ({py_m / max(rs_m, 1e-6):.1f}x)")
        self.assertLess(rs_m, py_m)

        # Fail-closed when symmetric_nn_stats_core missing
        with mock.patch("rust_core.require_rust_core", return_value=types.SimpleNamespace()):
            with self.assertRaises(RuntimeError):
                _symmetric_nn_stats(pts1, pts2, use_rust=True)


if __name__ == "__main__":
    unittest.main()
