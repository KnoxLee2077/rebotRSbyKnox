"""Pure offline tests for Batch 3 N9 & task book 20261201-02 (live_world_map,
PersistentWorldMapCore parity, occ_connected_components_stats_core, Scene3DWorker,
OnlineTargetFuser extra_latency_ms, and fail-closed CLI/startup gates).
"""

from __future__ import annotations

from dataclasses import replace
import math
import statistics
import subprocess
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

from utils.continuous_obs import OnlineTargetFuser  # noqa: E402
from utils.live_world_map import (  # noqa: E402
    MAP_FREE,
    MAP_OCC,
    MAP_STALE,
    MAP_UNSEEN,
    LiveWorldMapConfig,
    PersistentWorldMap,
    parse_live_world_map_config,
)
from utils.scene_3d import Scene3DConfig, Scene3DWorker, parse_scene_3d_config  # noqa: E402
from utils.scene_3d_calib import extract_3d_objects  # noqa: E402


def _cam_pair():
    K = np.array([[8.0, 0.0, 4.0], [0.0, 8.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T1 = np.array([
        [1.0, 0.0, 0.0, 0.40],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.50],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return K, T1


def _small_cfg(**over) -> LiveWorldMapConfig:
    d = dict(
        enabled=True,
        voxel_size_m=0.02,
        workspace_x_m=(0.36, 0.44),
        workspace_y_m=(-0.04, 0.04),
        workspace_z_m=(0.0, 0.24),
        no_carve_band_m=0.032,
        inflation_m=0.02,
    )
    d.update(over)
    return parse_live_world_map_config(d)


class TestLiveWorldMapParityAndBehavior(unittest.TestCase):
    def test_config_validation_rejects_illegal(self) -> None:
        cfg = parse_live_world_map_config(None)
        self.assertFalse(cfg.enabled)
        bad = [
            "not_a_dict",
            {"unknown_key": 1},
            {"voxel_size_m": True},
            {"voxel_size_m": float("nan")},
            {"workspace_x_m": (0.5, 0.2)},
            {"no_carve_band_m": 0.005},
            {"extra_latency_ms": -1.0},
            {"extra_latency_ms": True},
        ]
        for raw in bad:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_live_world_map_config(raw)

        # Scene3DConfig also validates persistent_map fail-closed
        with self.assertRaises(ValueError):
            parse_scene_3d_config({"scene_3d": {"persistent_map": {"voxel_size_m": True}}})

    def test_python_vs_cpp_bit_exact_multiview_parity(self) -> None:
        cfg = _small_cfg()
        py_map = PersistentWorldMap(cfg, use_cpp=False)
        cpp_map = PersistentWorldMap(cfg, use_cpp=True)
        K, T1 = _cam_pair()
        rng = np.random.default_rng(20261202)
        T2 = T1.copy()
        T2[0, 3] = 0.42
        T2[1, 3] = 0.02

        for step, T_cb in enumerate([T1, T1, T2, T1, T2]):
            dm = rng.uniform(280.0, 480.0, (8, 8)).astype(np.float64)
            bgr = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
            sm = np.zeros((8, 8), dtype=bool)
            sm[0, 0] = True
            qd = 0.01 if step % 2 == 0 else 0.30
            r_py = py_map.integrate_frame(dm, bgr, K, T_cb, self_mask=sm, max_qd_rad_s=qd)
            r_cpp = cpp_map.integrate_frame(dm, bgr, K, T_cb, self_mask=sm, max_qd_rad_s=qd)
            self.assertEqual(r_py["mode"], r_cpp["mode"])
            self.assertEqual(r_py["seq"], r_cpp["seq"])
            self.assertEqual(r_py["n_occ_cells"], r_cpp["n_occ_cells"])
            self.assertEqual(r_py["n_free_cells"], r_cpp["n_free_cells"])

        snap_py = py_map.snapshot_arrays()
        snap_cpp = cpp_map.snapshot_arrays()
        np.testing.assert_array_equal(snap_py["log_odds"], snap_cpp["log_odds"])
        np.testing.assert_array_equal(snap_py["state"], snap_cpp["state"])
        np.testing.assert_array_equal(snap_py["last_seen_seq"], snap_cpp["last_seen_seq"])

        # OBB query + display ESDF parity
        rm = np.eye(3)[None, :, :]
        ctrs = np.array([[0.40, 0.0, 0.11], [0.90, 0.90, 0.90]], dtype=np.float64)
        szs = np.array([[0.03, 0.03, 0.03], [0.02, 0.02, 0.02]], dtype=np.float64)
        q_py = py_map.query_obb_batch(np.repeat(rm, 2, axis=0), ctrs, szs, use_inflated=True)
        q_cpp = cpp_map.query_obb_batch(np.repeat(rm, 2, axis=0), ctrs, szs, use_inflated=True)
        np.testing.assert_array_equal(q_py, q_cpp)

        d_py = py_map.export_display(0.10, min_height_m=0.01)
        d_cpp = cpp_map.export_display(0.10, min_height_m=0.01)
        np.testing.assert_allclose(d_py["esdf_slice"], d_cpp["esdf_slice"], atol=1e-6)
        self.assertAlmostEqual(d_py["esdf_slice_z_m"], d_cpp["esdf_slice_z_m"], places=9)
        np.testing.assert_allclose(d_py["occ_xyzrgb"], d_cpp["occ_xyzrgb"], atol=1e-6)

    def test_ablation_thin_wall_frustum_memory_speed_and_obb(self) -> None:
        K, T1 = _cam_pair()
        for use_cpp in (False, True):
            with self.subTest(use_cpp=use_cpp):
                # 1. Object removal ablation back to FREE
                mp = PersistentWorldMap(_small_cfg(no_carve_band_m=0.032), use_cpp=use_cpp)
                occ_dm = np.full((8, 8), 350.0, dtype=np.float64)  # z = 0.15 (iz=7)
                bgr = np.full((8, 8, 3), 180, dtype=np.uint8)
                for _ in range(3):
                    mp.integrate_frame(occ_dm, bgr, K, T1, max_qd_rad_s=0.0)
                idx = (2 * mp.cfg.grid_shape()[1] + 2) * mp.cfg.grid_shape()[2] + 7
                self.assertEqual(int(mp.snapshot_arrays()["state"][idx]), MAP_OCC)

                empty_dm = np.full((8, 8), 490.0, dtype=np.float64)  # rays shoot through z=0.15 down to 0.01
                for _ in range(8):
                    mp.integrate_frame(empty_dm, bgr, K, T1, max_qd_rad_s=0.0)
                self.assertEqual(int(mp.snapshot_arrays()["state"][idx]), MAP_FREE)

                # 2. no_carve_band_m protects 5mm-style thin wall under +22mm view jitter
                mp_prot = PersistentWorldMap(_small_cfg(no_carve_band_m=0.035), use_cpp=use_cpp)
                mp_bare = PersistentWorldMap(replace(mp_prot.cfg, no_carve_band_m=0.005), use_cpp=use_cpp)
                for m in (mp_prot, mp_bare):
                    for _ in range(2):
                        m.integrate_frame(occ_dm, bgr, K, T1, max_qd_rad_s=0.0)
                jitter_dm = np.full((8, 8), 372.0, dtype=np.float64)  # z = 0.128 -> dz = -0.022
                for _ in range(6):
                    mp_prot.integrate_frame(jitter_dm, bgr, K, T1, max_qd_rad_s=0.0)
                    mp_bare.integrate_frame(jitter_dm, bgr, K, T1, max_qd_rad_s=0.0)
                self.assertEqual(int(mp_prot.snapshot_arrays()["state"][idx]), MAP_OCC)
                self.assertEqual(int(mp_bare.snapshot_arrays()["state"][idx]), MAP_FREE)

                # 3. Fast motion skip + frustum memory preservation + OBB ops
                res_fast = mp_prot.integrate_frame(empty_dm, bgr, K, T1, max_qd_rad_s=1.2)
                self.assertEqual(res_fast["mode"], "skipped")
                self.assertEqual(res_fast["n_skipped_fast"], 1)

                T2 = T1.copy()
                T2[0, 3] = 0.95  # far outside workspace frustum
                mp_prot.integrate_frame(occ_dm, bgr, K, T2, max_qd_rad_s=0.0)
                sn = mp_prot.snapshot_arrays()
                self.assertEqual(int(sn["state"][idx]), MAP_OCC)
                self.assertLess(int(sn["last_seen_seq"][idx]), 99)

                eye = np.eye(3, dtype=np.float64)
                mp_prot.stamp_obb(eye, [0.40, 0.0, 0.11], [0.02, 0.02, 0.02])
                q1 = mp_prot.query_obb_batch(eye[None], np.array([[0.40, 0.0, 0.11]]), np.array([[0.02, 0.02, 0.02]]))
                self.assertGreater(int(q1[0, 1]), 0)
                mp_prot.carve_obb(eye, [0.40, 0.0, 0.11], [0.02, 0.02, 0.02])
                q2 = mp_prot.query_obb_batch(eye[None], np.array([[0.40, 0.0, 0.11]]), np.array([[0.02, 0.02, 0.02]]), use_inflated=False)
                self.assertEqual(int(q2[0, 1]), 0)
                n_stale = mp_prot.mark_stale_box([0.38, -0.02, 0.08], [0.42, 0.02, 0.14])
                self.assertGreater(n_stale, 0)
                self.assertTrue(np.any(mp_prot.snapshot_arrays()["state"] == MAP_STALE))

    def test_n9_benchmark_424x240_vs_python(self) -> None:
        cfg = parse_live_world_map_config({"enabled": True, "voxel_size_m": 0.008})
        py_map = PersistentWorldMap(cfg, use_cpp=False)
        cpp_map = PersistentWorldMap(cfg, use_cpp=True)
        K = np.array([[305.0, 0.0, 212.0], [0.0, 305.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.array([
            [1.0, 0.0, 0.0, 0.44],
            [0.0, -1.0, 0.0, -0.06],
            [0.0, 0.0, -1.0, 0.55],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dm = np.full((240, 424), 520.0, dtype=np.float64)
        dm[100:140, 180:240] = 440.0
        bgr = np.full((240, 424, 3), 140, dtype=np.uint8)

        py_ms, cpp_ms = [], []
        for _ in range(4):
            t0 = time.perf_counter()
            py_map.integrate_frame(dm, bgr, K, T, max_qd_rad_s=0.0)
            py_map.export_display(0.06)
            py_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            cpp_map.integrate_frame(dm, bgr, K, T, max_qd_rad_s=0.0)
            cpp_map.export_display(0.06)
            cpp_ms.append((time.perf_counter() - t0) * 1000.0)

        py_med = statistics.median(py_ms)
        cpp_med = statistics.median(cpp_ms)
        print(f"[N9 bench] 375k PersistentWorldMap integrate+export median: Python={py_med:.2f} ms, C++={cpp_med:.2f} ms ({py_med / max(cpp_med, 1e-6):.1f}x)")
        self.assertLess(cpp_med, 35.0)
        self.assertLess(cpp_med, py_med)


class TestN9ConnectedComponentsWorkerAndGates(unittest.TestCase):
    def test_extract_3d_objects_cpp_cc_parity(self) -> None:
        cfg_py = Scene3DConfig(cpp_backend=False, track_enabled=False, object_min_voxels=4)
        cfg_cpp = Scene3DConfig(cpp_backend=True, track_enabled=False, object_min_voxels=4)
        nx, ny, nz = cfg_py.grid_shape()
        occ = np.zeros((nx, ny, nz), dtype=bool)
        # Two separated boxes + 1 tiny below min_voxels
        occ[10:13, 10:13, 2:5] = True
        occ[30:32, 35:38, 2:4] = True
        occ[20, 20, 2] = True
        vox = {"occ": occ, "fg_keep": np.zeros((0,), dtype=bool), "ix": np.zeros((0,), dtype=np.int32), "iy": np.zeros((0,), dtype=np.int32)}
        empty_pts = np.zeros((0, 3), dtype=np.float64)
        empty_h = np.zeros((0,), dtype=np.float64)
        empty_uv = np.zeros((0, 2), dtype=np.float32)

        o_py = extract_3d_objects(vox, empty_pts, empty_h, empty_uv, cfg_py)
        o_cpp = extract_3d_objects(vox, empty_pts, empty_h, empty_uv, cfg_cpp)
        self.assertEqual(len(o_py), 2)
        self.assertEqual(o_py, o_cpp)

    def test_scene3d_worker_default_off_vs_live_map_and_latency_fuser(self) -> None:
        # 1. Default Scene3DWorker keeps persistent_map off
        cfg_off = parse_scene_3d_config(None)
        self.assertFalse(cfg_off.persistent_map_enabled)
        w = Scene3DWorker(cfg_off)
        try:
            K, T = _cam_pair()
            dm = np.full((60, 80), 400.0, dtype=np.float32)
            bgr = np.zeros((60, 80, 3), dtype=np.uint8)
            w.submit(bgr, dm, K, T, np.zeros(6), force=True)
            snap = None
            for _ in range(50):
                snap = w.get_latest()
                if snap is not None:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(snap)
            self.assertFalse(snap.state_dict["persistent_map"]["enabled"])
            self.assertEqual(snap.binary_packet[:4], b"S3D1")

            # Live toggle ON + reset clear_persistent_map
            opts = w.update_options({"persistent_map_enabled": True})
            self.assertTrue(opts["persistent_map_enabled"])
            w.clear_persistent_map()
        finally:
            w.close()

        # 2. OnlineTargetFuser extra_latency_ms
        queried = []

        def _lk(t: float):
            queried.append(float(t))
            return np.zeros(6, dtype=np.float64)

        fuser = OnlineTargetFuser(
            lookup_q_fn=_lk,
            fk_cam2base_fn=lambda q: np.eye(4, dtype=np.float64),
            extra_latency_ms=28.0,
        )
        with self.assertRaises(ValueError):
            OnlineTargetFuser(
                lookup_q_fn=_lk,
                fk_cam2base_fn=lambda q: np.eye(4, dtype=np.float64),
                extra_latency_ms=-1.0,
            )
        fuser.add_frame(
            p_cam=[0.0, 0.0, 0.18],
            z_cam_m=0.18,
            bbox_xyxy=[100.0, 100.0, 200.0, 200.0],
            image_shape=(480, 848),
            n_pts=400,
            conf=0.9,
            t_mono_arrival=10.0,
            t_wall_arrival=1000.0,
            color_global_ts_us=999_990_000.0,
            now_mono=10.0,
        )
        # t_exp = 999.990 + (10 - 1000) = 9.990; t_query = 9.990 - 0.028 = 9.962
        self.assertEqual(len(queried), 1)
        self.assertAlmostEqual(queried[0], 9.962, places=6)

    def test_cli_and_fail_closed_startup_gates(self) -> None:
        # --scene-3d-live-map without --scene-3d fails closed with exit 2
        proc = subprocess.run(
            [sys.executable, str(GRASP / "scripts" / "main.py"), "--scene-3d-live-map"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--scene-3d-live-map", proc.stderr + proc.stdout)

        # PersistentWorldMap(use_cpp=True) fails closed when PersistentWorldMapCore missing
        with mock.patch("cpp_core.require_cpp_spatial_3d", side_effect=RuntimeError("missing PersistentWorldMapCore")):
            with self.assertRaises(RuntimeError):
                PersistentWorldMap(_small_cfg(), use_cpp=True)


if __name__ == "__main__":
    unittest.main()
