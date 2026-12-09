"""Offline unit tests for utils/place_scan.py (20261201-01 T2A.1)."""

from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))

from utils.place_plan import DropZone  # noqa: E402
from utils.place_scan import (  # noqa: E402
    PlaceScanCache,
    PlaceScanConfig,
    fuse_depth_frames,
    parse_place_scan_config,
    resolve_scan_zones,
    scan_cache_stale_reason,
    zone_signature,
)
from utils.scene_3d_calib import DepthTemporalDenoiser  # noqa: E402


class TestPlaceScanConfig(unittest.TestCase):
    def test_defaults_and_strict_validation(self) -> None:
        cfg0 = parse_place_scan_config(None)
        self.assertEqual(cfg0.mode, "holding")
        self.assertAlmostEqual(cfg0.tilt_deg, 45.0)
        self.assertEqual(cfg0.rescan_every_n, 1)
        self.assertEqual(cfg0.frames, 10)
        self.assertEqual(cfg0.drain_frames, 2)
        self.assertEqual(cfg0.z_range_m, (0.20, 0.26))
        self.assertEqual(cfg0.distance_range_m, (0.38, 0.45))

        cfg1 = parse_place_scan_config({"mode": "empty_cached", "tilt_deg": 50.0, "rescan_every_n": 1})
        self.assertEqual(cfg1.mode, "empty_cached")
        self.assertAlmostEqual(cfg1.tilt_deg, 50.0)

        bad_inputs = [
            "not_a_mapping",
            {"mode": "invalid_mode"},
            {"unknown_field": 1},
            {"frames": True},
            {"dwell_s": True},
            {"tilt_deg": float("nan")},
            {"tilt_deg": float("inf")},
            {"tilt_deg": 0.0},
            {"tilt_deg": 39.9},
            {"tilt_deg": 80.1},
            {"rescan_every_n": 0},
            {"rescan_every_n": 2},
            {"rescan_every_n": 5},
            {"z_range_m": [0.18, 0.25]},
            {"z_range_m": [0.26, 0.20]},
            {"distance_range_m": [0.45, 0.38]},
            {"backoff_range_m": [0.18, 0.14]},
            {"backoff_range_m": [0.0, 0.18]},
        ]
        for bad in bad_inputs:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                parse_place_scan_config(bad)

    def test_module_has_no_utils_imports(self) -> None:
        src = (GRASP_ROOT / "utils" / "place_scan.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("utils"))
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                if node.module:
                    self.assertFalse(node.module.startswith("utils"))


class TestFuseDepthFrames(unittest.TestCase):
    def test_parity_with_depth_temporal_denoiser(self) -> None:
        rng = np.random.default_rng(123)
        t_len, h, w = 10, 24, 32
        frames = [rng.uniform(350.0, 450.0, size=(h, w)).astype(np.float32) for _ in range(t_len)]
        # Inject various invalid cases:
        # (a) whole column invalid
        for f in frames:
            f[:, 0] = 0.0
        # (b) < ceil(T/2) valid samples at (1, 1) -> 4 valid out of 10 -> invalid (0.0)
        for k in range(6):
            frames[k][1, 1] = np.nan if k % 2 == 0 else 100.0  # below min_depth=0.22m
        # (c) even valid sample count (6 valid out of 10 -> average of middle two, e.g. .5)
        for k in range(10):
            frames[k][2, 2] = [300.0, 301.0, 302.0, 305.0, 310.0, 320.0, 0.0, 900.0, np.inf, -5.0][k]
        # (d) exactly ceil(T/2)=5 valid samples
        for k in range(10):
            frames[k][3, 3] = [310.0, 312.0, 315.0, 320.0, 330.0, 0.0, 0.0, 0.0, 0.0, 0.0][k]

        med_mm, valid_frac, std_mm = fuse_depth_frames(frames, min_depth_m=0.22, max_depth_m=0.65)
        self.assertEqual(med_mm.dtype, np.float32)
        self.assertAlmostEqual(float(med_mm[2, 2]), 303.5, places=5)
        self.assertAlmostEqual(float(med_mm[3, 3]), 315.0, places=5)
        self.assertEqual(float(med_mm[1, 1]), 0.0)
        self.assertTrue(np.all(med_mm[:, 0] == 0.0))
        self.assertGreater(valid_frac, 0.9)
        self.assertGreater(std_mm, 0.0)

        denoiser = DepthTemporalDenoiser(window=t_len, min_depth_m=0.22, max_depth_m=0.65)
        ref_med = None
        for f in frames:
            _, _, ref_med, _, _ = denoiser.push(f, enable_temporal=True, enable_flying=False)
        assert ref_med is not None
        self.assertEqual(ref_med.dtype, np.float32)
        self.assertLess(float(np.max(np.abs(med_mm - ref_med))), 1e-6)

        # Also test T=1 edge case
        m1, vf1, s1 = fuse_depth_frames([frames[0]], min_depth_m=0.22, max_depth_m=0.65)
        self.assertEqual(m1.dtype, np.float32)
        self.assertEqual(s1, 0.0)
        self.assertGreater(vf1, 0.9)

    def test_cpp_temporal_median_parity(self) -> None:
        from cpp_core import require_cpp_spatial_3d

        try:
            require_cpp_spatial_3d()
        except RuntimeError:
            self.skipTest("_rebot_cpp_core spatial_3d not built")

        rng = np.random.default_rng(123)
        t_len, h, w = 10, 24, 32
        frames = [rng.uniform(350.0, 450.0, size=(h, w)).astype(np.float32) for _ in range(t_len)]
        for f in frames:
            f[:, 0] = 0.0
        for k in range(6):
            frames[k][1, 1] = np.nan if k % 2 == 0 else 100.0
        for k in range(10):
            frames[k][2, 2] = [300.0, 301.0, 302.0, 305.0, 310.0, 320.0, 0.0, 900.0, np.inf, -5.0][k]
        for k in range(10):
            frames[k][3, 3] = [310.0, 312.0, 315.0, 320.0, 330.0, 0.0, 0.0, 0.0, 0.0, 0.0][k]

        med_py, vf_py, std_py = fuse_depth_frames(frames, min_depth_m=0.22, max_depth_m=0.65, use_cpp=False)
        med_cpp, vf_cpp, std_cpp = fuse_depth_frames(frames, min_depth_m=0.22, max_depth_m=0.65, use_cpp=True)
        self.assertLess(float(np.max(np.abs(med_py - med_cpp))), 1e-6)
        self.assertLess(abs(vf_py - vf_cpp), 1e-12)
        self.assertLess(abs(std_py - std_cpp), 1e-6)

        m1_py, vf1_py, s1_py = fuse_depth_frames([frames[0]], min_depth_m=0.22, max_depth_m=0.65, use_cpp=False)
        m1_cpp, vf1_cpp, s1_cpp = fuse_depth_frames([frames[0]], min_depth_m=0.22, max_depth_m=0.65, use_cpp=True)
        self.assertLess(float(np.max(np.abs(m1_py - m1_cpp))), 1e-6)
        self.assertLess(abs(vf1_py - vf1_cpp), 1e-12)
        self.assertEqual(s1_py, s1_cpp)

    def test_noise_reduction_on_synthetic_tilted_plane(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 64, 64
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        true_mm = 380.0 + 0.35 * (xx - w / 2.0) - 0.25 * (yy - h / 2.0)
        sigma_mm = 8.0
        frames = [
            (true_mm + rng.normal(0.0, sigma_mm, size=(h, w)).astype(np.float32)).astype(np.float32)
            for _ in range(10)
        ]
        single_err_std = float(np.std(frames[0] - true_mm))
        med_mm, valid_frac, depth_std_mm = fuse_depth_frames(frames, min_depth_m=0.22, max_depth_m=0.65)
        self.assertAlmostEqual(valid_frac, 1.0, places=5)
        self.assertLessEqual(float(np.std(med_mm - true_mm)), 0.45 * single_err_std)
        self.assertLess(abs(float(np.mean(med_mm - true_mm))), 0.15)
        self.assertAlmostEqual(depth_std_mm, sigma_mm, delta=1.2)


class TestPlaceScanCacheAndZones(unittest.TestCase):
    @staticmethod
    def _make_cache(zone: DropZone, *, stamp_mono: float = 100.0, epoch: int = 1, shape=(480, 848), placed: int = 0):
        return PlaceScanCache(
            zone_sig=zone_signature(zone),
            depth_mm=np.full(shape, 400.0, dtype=np.float32),
            K=np.eye(3, dtype=np.float64),
            T_cam2base=np.eye(4, dtype=np.float64),
            T_tcp=np.eye(4, dtype=np.float64),
            q=np.zeros(6, dtype=np.float64),
            stamp_mono=stamp_mono,
            stamp_wall=1000.0,
            epoch=epoch,
            n_frames=10,
            valid_frac=1.0,
            depth_std_mm=2.0,
            tcp_drift_mm=0.1,
            center_distance_m=0.41,
            backoff_m=0.16,
            tcp_z_m=0.23,
            used_extended_grid=False,
            z_surface_m=0.018,
            coverage=0.95,
            occupied_frac=0.02,
            plane_tilt_deg=0.4,
            tray_full=False,
            placed_since_scan=placed,
        )

    def test_stale_reason_all_six_branches_and_valid(self) -> None:
        cfg = PlaceScanConfig(max_age_s=60.0, rescan_every_n=1)
        zone = DropZone(name="right_tray", xy_base_m=(0.30, -0.22), surface_z_m=0.018, source="taught")
        cache = self._make_cache(zone, stamp_mono=100.0, epoch=2, shape=(480, 848), placed=0)

        self.assertIsNone(
            scan_cache_stale_reason(cache, zone, cfg, now_mono=120.0, epoch=2, image_shape=(480, 848))
        )
        self.assertEqual(
            scan_cache_stale_reason(None, zone, cfg, now_mono=120.0, epoch=2, image_shape=(480, 848)),
            "missing",
        )
        moved_zone = DropZone(name="right_tray", xy_base_m=(0.31, -0.22), surface_z_m=0.018, source="taught")
        self.assertEqual(
            scan_cache_stale_reason(cache, moved_zone, cfg, now_mono=120.0, epoch=2, image_shape=(480, 848)),
            "zone_changed",
        )
        self.assertEqual(
            scan_cache_stale_reason(cache, zone, cfg, now_mono=120.0, epoch=3, image_shape=(480, 848)),
            "epoch",
        )
        self.assertEqual(
            scan_cache_stale_reason(cache, zone, cfg, now_mono=120.0, epoch=2, image_shape=(720, 1280)),
            "shape",
        )
        self.assertEqual(
            scan_cache_stale_reason(cache, zone, cfg, now_mono=161.0, epoch=2, image_shape=(480, 848)),
            "expired",
        )
        used_cache = self._make_cache(zone, stamp_mono=100.0, epoch=2, shape=(480, 848), placed=1)
        self.assertEqual(
            scan_cache_stale_reason(used_cache, zone, cfg, now_mono=120.0, epoch=2, image_shape=(480, 848)),
            "count",
        )

    def test_resolve_scan_zones_three_scenarios(self) -> None:
        left_static = DropZone(
            name="left_tray", xy_base_m=(0.30, 0.22), match_keywords=("red", "orange"), source="static"
        )
        right_static = DropZone(name="right_tray", xy_base_m=(0.30, -0.22), match_keywords=(), source="static")
        zones_untaught = {"left_tray": left_static, "right_tray": right_static}

        # 1. forced_zone set -> only forced_zone, no missing keyword zones
        s1, m1 = resolve_scan_zones(zones_untaught, "right_tray", "right_tray")
        self.assertEqual(s1, ["right_tray"])
        self.assertEqual(m1, [])

        # 2. forced_zone=None with untaught keyword-routable left_tray -> flagged missing
        s2, m2 = resolve_scan_zones(zones_untaught, None, "right_tray")
        self.assertEqual(s2, ["right_tray"])
        self.assertEqual(m2, ["left_tray"])

        # 3. forced_zone=None with taught left_tray -> both scanned, none missing
        left_taught = DropZone(
            name="left_tray", xy_base_m=(0.30, 0.22), match_keywords=("red", "orange"), source="taught"
        )
        s3, m3 = resolve_scan_zones({"left_tray": left_taught, "right_tray": right_static}, None, "right_tray")
        self.assertEqual(s3, ["left_tray", "right_tray"])
        self.assertEqual(m3, [])

        with self.assertRaises(ValueError):
            resolve_scan_zones(zones_untaught, "no_such_zone", "right_tray")


if __name__ == "__main__":
    unittest.main()
