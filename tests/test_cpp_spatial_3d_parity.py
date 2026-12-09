"""Parity, regression, and fail-closed tests for cpp_core spatial 3D kernels.

Task book 20261208-03a T1/T2/T6:
- Migrates all spatial_3d parity fixtures from the retired Rust suite to
  cpp_core (9 exports via require_cpp_spatial_3d).
- REBOT_CPP_3D_REQUIRED=1 makes missing/incomplete extension a hard failure.
- Locks regressions on BoundedWorkerPool 640x480 tail coverage, empty-grid
  ESDF == 1.0f (Convention A & B), 6-neighbor voxel pruning, (M, 6) OBB output,
  and live_ui/parser fail-closed rejection of retired keys.
"""
from __future__ import annotations

import importlib
import math
import os
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (str(REPO), str(DEVARM), str(DEVARM.parent / "reBotArm_control_py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REQUIRED = os.environ.get("REBOT_CPP_3D_REQUIRED") == "1"


def _cpp():
    import cpp_core  # noqa: PLC0415 - facade must stay lazy

    try:
        return cpp_core.require_cpp_spatial_3d()
    except Exception as exc:  # noqa: BLE001
        if REQUIRED:
            raise
        raise unittest.SkipTest(f"cpp spatial_3d unavailable: {exc}")


class NeighborSupportFilterParity(unittest.TestCase):
    def test_random_edges_and_large_array_thread_pool(self) -> None:
        from utils.scene_3d import neighbor_support_filter  # noqa: PLC0415

        m = _cpp()
        rng = np.random.default_rng(7)
        for seed_shape in [(60, 80), (1, 1), (5, 5), (33, 17), (480, 640)]:
            h, w = seed_shape
            mm = rng.uniform(200.0, 4000.0, (h, w)).astype(np.float32)
            valid = rng.random((h, w)) > 0.15
            if h > 4 and w > 4:
                mm[h // 2 :, :] += 500.0
                valid[h // 2 :, :4] = False
            mm[~valid] = 0.0
            for kw in ({}, {"tol_mm": 30.0, "rel_tol": 0.05, "min_count": 5}):
                py = neighbor_support_filter(np.ascontiguousarray(mm), np.ascontiguousarray(valid), **kw)
                cpp = m.neighbor_support_filter(
                    np.ascontiguousarray(mm),
                    np.ascontiguousarray(valid),
                    kw.get("tol_mm", 12.0),
                    kw.get("rel_tol", 0.025),
                    kw.get("min_count", 3),
                )
                self.assertEqual(py.shape, (h, w))
                cpp_r = np.asarray(cpp, dtype=bool).reshape(h, w)
                self.assertTrue(
                    np.array_equal(py, cpp_r),
                    f"neighbor_support_filter mismatch {seed_shape} {kw} tail_row_diff={np.sum(py[-1] != cpp_r[-1])}",
                )


class BackprojectParity(unittest.TestCase):
    def test_vs_python(self) -> None:
        from utils.scene_3d import backproject_pixels  # noqa: PLC0415

        m = _cpp()
        rng = np.random.default_rng(11)
        n = 257
        vs = rng.integers(0, 480, n).astype(np.float64)
        us = rng.integers(0, 848, n).astype(np.float64)
        z = rng.uniform(0.3, 1.5, n)
        K = np.array([[610.0, 0.0, 424.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
        ang = 0.3
        T = np.array([
            [np.cos(ang), 0.0, np.sin(ang), 0.45],
            [0.0, 1.0, 0.0, -0.05],
            [-np.sin(ang), 0.0, np.cos(ang), 0.62],
            [0.0, 0.0, 0.0, 1.0],
        ])
        py = backproject_pixels(vs, us, z, K, T)
        cpp = np.asarray(m.backproject_pixels(vs, us, z, K, T)).reshape(-1, 3)
        np.testing.assert_allclose(cpp, py, atol=1e-12, rtol=0)


class TemporalMedianParity(unittest.TestCase):
    """C++ TemporalMedian vs DepthTemporalDenoiser's median stage (incl. 640x480 pool coverage)."""

    def _py_median_stage(self, den, mm: np.ndarray):
        mm32 = np.asarray(mm, dtype=np.float32)
        lo_mm = den.min_depth_m * 1000.0
        hi_mm = den.max_depth_m * 1000.0
        raw_valid = np.isfinite(mm32) & (mm32 > lo_mm) & (mm32 < hi_mm)
        den._buf.append(np.where(raw_valid, mm32, np.nan).astype(np.float32))
        buf_len = len(den._buf)
        if buf_len >= 2:
            arr = np.stack(list(den._buf), axis=0)
            cnt = np.sum(np.isfinite(arr), axis=0)
            need = max(1, int(math.ceil(buf_len / 2.0)))
            arr_sorted = np.sort(np.where(np.isfinite(arr), arr, np.inf), axis=0)
            safe_cnt = np.maximum(cnt, 1)
            lo_idx = np.clip((safe_cnt - 1) // 2, 0, buf_len - 1)
            hi_idx = np.clip(safe_cnt // 2, 0, buf_len - 1)
            med_vals = 0.5 * (
                np.take_along_axis(arr_sorted, lo_idx[None, ...], axis=0)[0]
                + np.take_along_axis(arr_sorted, hi_idx[None, ...], axis=0)[0]
            )
            valid_med = cnt >= need
            med_mm = np.where(valid_med, med_vals, 0.0).astype(np.float32)
        else:
            valid_med = raw_valid.copy()
            med_mm = np.where(valid_med, mm32, 0.0).astype(np.float32)
        return med_mm, valid_med

    def test_windows_1_to_15(self) -> None:
        from utils.scene_3d import DepthTemporalDenoiser  # noqa: PLC0415

        m = _cpp()
        rng = np.random.default_rng(3)
        for window in (1, 2, 3, 5, 7, 14, 15):
            den = DepthTemporalDenoiser(window=window, min_depth_m=0.3, max_depth_m=3.0)
            tm = m.TemporalMedian(window, 0.3, 3.0)
            for t in range(window + 3):
                mm = rng.uniform(100.0, 4000.0, (24, 32)).astype(np.float32)
                mm[rng.random(mm.shape) < 0.1] = np.nan
                mm[rng.random(mm.shape) < 0.05] = 0.0
                py_med, py_val = self._py_median_stage(den, mm)
                c_med, c_val = tm.push(np.ascontiguousarray(mm))
                c_med = np.asarray(c_med, dtype=np.float32).reshape(mm.shape)
                c_val = np.asarray(c_val, dtype=bool).reshape(mm.shape)
                np.testing.assert_array_equal(c_val, py_val, err_msg=f"valid mismatch w={window} t={t}")
                np.testing.assert_allclose(c_med, py_med, atol=0, rtol=0, err_msg=f"med mismatch w={window} t={t}")

    def test_large_480x640_no_tail_truncation(self) -> None:
        from utils.scene_3d import DepthTemporalDenoiser  # noqa: PLC0415

        _cpp()
        rng = np.random.default_rng(101)
        d_py = DepthTemporalDenoiser(window=4, cpp_backend=False)
        d_cpp = DepthTemporalDenoiser(window=4, cpp_backend=True)
        for _ in range(4):
            frame = rng.uniform(220.0, 880.0, (480, 640)).astype(np.float32)
            frame[-1, -1] = 512.25
            frame[-10:, -10:] = 600.0
            r_py = d_py.push(frame, edge_filter="neighbor_support")
            r_cpp = d_cpp.push(frame, edge_filter="neighbor_support")
            self.assertEqual(r_py[4]["buffer_fill"], r_cpp[4]["buffer_fill"])
            np.testing.assert_allclose(r_cpp[2], r_py[2], atol=0, rtol=0)
            np.testing.assert_array_equal(r_cpp[3], r_py[3])

    def test_reset_allows_resolution_change(self) -> None:
        m = _cpp()
        tm = m.TemporalMedian(3, 0.2, 2.0)
        rng = np.random.default_rng(19)
        f1 = rng.uniform(300.0, 1200.0, (12, 16)).astype(np.float32)
        tm.push(np.ascontiguousarray(f1))
        self.assertEqual(tm.count, 1)
        tm.reset()
        self.assertEqual(tm.count, 0)
        f2 = rng.uniform(300.0, 1200.0, (18, 22)).astype(np.float32)
        med2, val2 = tm.push(np.ascontiguousarray(f2))
        self.assertEqual(tm.count, 1)
        self.assertEqual(med2.shape, (18 * 22,))
        self.assertEqual(val2.shape, (18 * 22,))


class VoxelEsdfParity(unittest.TestCase):
    """build_voxel_esdf_core vs build_voxel_esdf on synthetic, empty & 6-neighbor scenes."""

    def _run_case(self, seed: int, n_pts: int, carve: bool = True) -> None:
        from utils.scene_3d import Scene3DConfig, build_voxel_esdf  # noqa: PLC0415

        m = _cpp()
        rng = np.random.default_rng(seed)
        cfg = Scene3DConfig()
        nx, ny, nz = cfg.grid_shape()
        x0, y0, z0 = cfg.workspace_x_m[0], cfg.workspace_y_m[0], cfg.workspace_z_m[0]
        vs = cfg.voxel_size_m

        pts = []
        cols = []
        for _ in range(n_pts):
            cx = rng.uniform(x0 + 0.05, x0 + (nx - 2) * vs)
            cy = rng.uniform(y0 + 0.05, y0 + (ny - 2) * vs)
            cz = rng.uniform(z0 + 0.02, z0 + (nz - 2) * vs)
            pts.append([cx + rng.normal(0, vs), cy + rng.normal(0, vs), cz + rng.normal(0, vs)])
            cols.append(rng.uniform(0.0, 1.0, 3))
        pts = np.asarray(pts, dtype=np.float64)
        cols = np.asarray(cols, dtype=np.float32)

        h_img, w_img = 48, 64
        _yy, xx = np.mgrid[0:h_img, 0:w_img]
        med = (900.0 + 300.0 * np.sin(xx / 8.0) + rng.normal(0, 8, (h_img, w_img))).astype(np.float32)
        med[med < 400] = 0.0
        K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        T[:3, 3] = [0.45, -0.05, 0.55]

        py = build_voxel_esdf(pts, cols, med, K, T, cfg, 0.02, carve_rays=carve)
        cs = m.build_voxel_esdf_core(
            np.ascontiguousarray(pts),
            np.ascontiguousarray(cols),
            np.ascontiguousarray(med),
            K,
            T,
            vs,
            cfg.workspace_x_m,
            cfg.workspace_y_m,
            cfg.workspace_z_m,
            cfg.voxel_min_points,
            cfg.object_min_voxels,
            cfg.esdf_slice_z_m,
            0.02,
            carve,
        )
        for key in ("grid", "occ", "unk", "esdf", "esdf_slice", "occ_xyzrgb", "unk_xyz", "fg_keep", "ix", "iy", "iz"):
            a = np.asarray(py[key])
            b = np.asarray(cs[key])
            if a.dtype == bool or a.dtype.kind in "iu":
                self.assertTrue(
                    np.array_equal(a, b.reshape(a.shape) if b.ndim == 1 and a.ndim > 1 else b),
                    f"{key} mismatch seed={seed} carve={carve}",
                )
            else:
                self.assertEqual(a.shape, b.reshape(a.shape).shape if b.ndim == 1 else b.shape, key)
                np.testing.assert_allclose(b.reshape(a.shape), a, atol=1e-6, rtol=1e-6, err_msg=f"{key} mismatch seed={seed}")
        self.assertAlmostEqual(float(py["esdf_slice_z_m"]), float(cs["esdf_slice_z_m"]), places=9)

    def test_scenes(self) -> None:
        self._run_case(1, 400)
        self._run_case(2, 40, carve=False)
        self._run_case(3, 2000)

    def test_empty_grid_esdf_is_one_and_6_neighbor_pruning(self) -> None:
        from utils.live_world_map import LiveWorldMapConfig, PersistentWorldMap  # noqa: PLC0415
        from utils.scene_3d import Scene3DConfig, build_voxel_esdf  # noqa: PLC0415

        m = _cpp()
        K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        cfg = Scene3DConfig(
            cpp_backend=True,
            voxel_size_m=0.02,
            workspace_x_m=(0.0, 0.20),
            workspace_y_m=(-0.10, 0.10),
            workspace_z_m=(0.0, 0.10),
            voxel_min_points=1,
            object_min_voxels=2,
        )
        # 1. Empty grid -> esdf == 1.0f everywhere
        ve_empty = build_voxel_esdf(
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 0), dtype=np.float32),
            K,
            T,
            cfg,
            0.005,
            carve_rays=False,
            use_cpp=True,
        )
        self.assertEqual(ve_empty["esdf"].dtype, np.float32)
        self.assertTrue(np.all(ve_empty["esdf"] == 1.0))

        # 2. PersistentWorldMap empty grid -> esdf_slice == 1.0f everywhere
        pwm_py = PersistentWorldMap(LiveWorldMapConfig(enabled=True, voxel_size_m=0.02), use_cpp=False)
        pwm_cpp = PersistentWorldMap(LiveWorldMapConfig(enabled=True, voxel_size_m=0.02), use_cpp=True)
        d_py = pwm_py.export_display(0.06)
        d_cpp = pwm_cpp.export_display(0.06)
        self.assertTrue(np.all(d_cpp["esdf_slice"] == 1.0))
        np.testing.assert_allclose(d_cpp["esdf_slice"], d_py["esdf_slice"], atol=0, rtol=0)

        # 3. Diagonal-only voxels [(0,0,0), (1,1,0)] must NOT merge under 6-neighbor -> culled when min_voxels=2
        pts_diag = np.array([[0.01, -0.09, 0.01], [0.03, -0.07, 0.01]], dtype=np.float64)
        rgb_diag = np.full((2, 3), 0.5, dtype=np.float32)
        ve_diag_py = build_voxel_esdf(
            pts_diag, rgb_diag, np.zeros((0, 0), dtype=np.float32), K, T, cfg, 0.005, carve_rays=False, use_cpp=False
        )
        ve_diag_cpp = m.build_voxel_esdf_core(
            pts_diag,
            rgb_diag,
            np.zeros((0, 0), dtype=np.float32),
            K,
            T,
            cfg.voxel_size_m,
            cfg.workspace_x_m,
            cfg.workspace_y_m,
            cfg.workspace_z_m,
            1,
            2,
            cfg.esdf_slice_z_m,
            0.005,
            False,
        )
        occ_cpp = np.asarray(ve_diag_cpp["occ"], dtype=bool).reshape(ve_diag_py["occ"].shape)
        self.assertFalse(np.any(occ_cpp), "Diagonal-only 2-voxel pair must be culled by 6-neighbor check")
        self.assertTrue(np.array_equal(ve_diag_py["occ"], occ_cpp))
        self.assertTrue(np.all(np.asarray(ve_diag_cpp["esdf"]) == 1.0))


class MeshPackedParity(unittest.TestCase):
    """build_mesh_packed packet bytes vs build_rgbd_surface_mesh+pack_mesh_binary."""

    def _case(
        self,
        seed: int,
        shape=(96, 128),
        ds: int = 2,
        ms: int = 3,
        self_mask: bool = False,
        valid_mask: bool = False,
        edge: bool = True,
    ) -> None:
        from utils.scene_3d import (  # noqa: PLC0415
            Scene3DConfig,
            build_rgbd_surface_mesh,
            neighbor_support_filter,
            pack_mesh_binary,
        )

        m = _cpp()
        rng = np.random.default_rng(seed)
        hi, wi = shape
        yy, xx = np.mgrid[0:hi, 0:wi]
        depth = 700.0 + 80.0 * np.sin(xx / 11.0) * np.cos(yy / 13.0) + rng.normal(0, 4, shape)
        depth[xx > wi * 0.6] += 350.0
        mm = depth.astype(np.float32)
        mm[rng.random(shape) < 0.03] = np.nan
        mm[rng.random(shape) < 0.02] = 0.0
        bgr = rng.integers(0, 256, (hi, wi, 3), dtype=np.uint8)
        K = np.array([[540.0, 0.0, wi / 2.0], [0.0, 540.0, hi / 2.0], [0.0, 0.0, 1.0]])
        ang = 0.25
        T = np.array([
            [np.cos(ang), 0.0, np.sin(ang), 0.45],
            [0.0, 1.0, 0.0, -0.02],
            [-np.sin(ang), 0.0, np.cos(ang), 0.60],
            [0.0, 0.0, 0.0, 1.0],
        ])
        cfg = Scene3DConfig()
        cfg.depth_stride = ds
        cfg.mesh_stride = ms

        sm = None
        if self_mask:
            sm = np.zeros((hi, wi), dtype=bool)
            sm[hi // 4 : hi // 2, wi // 4 : wi // 2] = True
        vm = None
        if valid_mask:
            vm = np.ones((hi, wi), dtype=bool)
            vm[: hi // 8, :] = False

        edge_fn = None
        if edge:
            def edge_fn(mm_a, val_a):  # noqa: E731
                drop = neighbor_support_filter(
                    mm_a, val_a, tol_mm=cfg.neighbor_tol_mm, rel_tol=cfg.neighbor_rel_tol, min_count=cfg.neighbor_min_count
                )
                return val_a & ~drop

        verts, tris, info_py = build_rgbd_surface_mesh(
            bgr, mm, K, T, cfg, self_mask=sm, valid_mask=vm, edge_filter_fn=edge_fn, eff_min_h_m=0.02
        )
        pkt_py = pack_mesh_binary(seq=42, verts=verts, tris=tris, eff_min_h_m=0.02)

        c_pkt, c_info = m.build_mesh_packed(
            np.ascontiguousarray(bgr),
            np.ascontiguousarray(mm),
            K,
            T,
            ds,
            ms,
            cfg.min_depth_m,
            cfg.max_depth_m,
            cfg.mesh_tear_mm,
            cfg.mesh_tear_rel,
            cfg.workspace_x_m,
            cfg.workspace_y_m,
            cfg.workspace_z_m,
            None if sm is None else np.ascontiguousarray(sm),
            None if vm is None else np.ascontiguousarray(vm),
            edge,
            cfg.neighbor_tol_mm,
            cfg.neighbor_rel_tol,
            cfg.neighbor_min_count,
            0.02,
            42,
        )
        self.assertEqual(pkt_py, bytes(c_pkt))
        for key in ("n_verts", "n_tris", "mesh_hw", "input_hw", "mesh_stride", "depth_stride", "eff_min_h_m", "height_top_m"):
            self.assertEqual(info_py[key], c_info[key], key)

    def test_mesh_cases_and_strided_views(self) -> None:
        from utils.scene_3d import Scene3DConfig  # noqa: PLC0415

        self._case(5)
        self._case(6, ds=1, ms=2)
        self._case(7, self_mask=True, valid_mask=True, edge=False)
        self._case(8, shape=(40, 60), ds=3, ms=3)

        m = _cpp()
        cfg = Scene3DConfig()
        rng = np.random.default_rng(42)
        mm_full = rng.uniform(450.0, 520.0, (48, 64)).astype(np.float32)
        bgr_full = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        mm_s = mm_full[::2, ::2]
        bgr_s = bgr_full[::2, ::2]
        K = np.array([[300.0, 0.0, 16.0], [0.0, 300.0, 12.0], [0.0, 0.0, 1.0]])
        T = np.array([[1.0, 0.0, 0.0, 0.45], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.55], [0.0, 0.0, 0.0, 1.0]])
        pkt_s, info_s = m.build_mesh_packed(
            bgr_s, mm_s, K, T, cfg.depth_stride, cfg.mesh_stride, cfg.min_depth_m, cfg.max_depth_m,
            cfg.mesh_tear_mm, cfg.mesh_tear_rel, cfg.workspace_x_m, cfg.workspace_y_m, cfg.workspace_z_m,
            None, None, True, cfg.neighbor_tol_mm, cfg.neighbor_rel_tol, cfg.neighbor_min_count, 0.01, 3,
        )
        pkt_c, info_c = m.build_mesh_packed(
            np.ascontiguousarray(bgr_s), np.ascontiguousarray(mm_s), K, T,
            cfg.depth_stride, cfg.mesh_stride, cfg.min_depth_m, cfg.max_depth_m,
            cfg.mesh_tear_mm, cfg.mesh_tear_rel, cfg.workspace_x_m, cfg.workspace_y_m, cfg.workspace_z_m,
            None, None, True, cfg.neighbor_tol_mm, cfg.neighbor_rel_tol, cfg.neighbor_min_count, 0.01, 3,
        )
        self.assertEqual(bytes(pkt_s), bytes(pkt_c))
        self.assertEqual(info_s["n_tris"], info_c["n_tris"])


def _tristate_fixture(seed: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = 90, 120
    mm = np.full((h, w), 700.0, dtype=np.float32)
    mm[30:60, 40:70] = 500.0 + rng.normal(0, 1.5, (30, 30)).astype(np.float32)
    mm[40:50, 55:65] = 380.0
    K = np.array([[500.0, 0.0, 60.0], [0.0, 500.0, 45.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.array([
        [1.0, 0.0, 0.0, 0.45],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.55],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return mm, K, T


class TriStateGridAndObbParity(unittest.TestCase):
    """Tristate voxel grid + batched OBB 6-col corridor audit vs numpy reference."""

    def test_tristate_grid_cpp_backend_bit_exact(self) -> None:
        from utils.corridor_audit import build_planning_tristate_grid  # noqa: PLC0415

        _cpp()
        mm, K, T = _tristate_fixture()
        g_py = build_planning_tristate_grid(mm, K, T, voxel_size_m=0.012, inflation_m=0.010, cpp_backend=False)
        g_cpp = build_planning_tristate_grid(mm, K, T, voxel_size_m=0.012, inflation_m=0.010, cpp_backend=True)
        self.assertGreater(int(np.count_nonzero(g_py.grid == 1)), 0)
        self.assertGreater(int(np.count_nonzero(g_py.grid == 2)), 0)
        np.testing.assert_array_equal(g_cpp.grid, g_py.grid)
        np.testing.assert_array_equal(g_cpp.occ_raw, g_py.occ_raw)
        np.testing.assert_allclose(g_cpp.origin_m, g_py.origin_m, atol=0, rtol=0)
        self.assertEqual(g_cpp.stats, g_py.stats)

    def test_obb_counts_batch_strict_6cols_and_parity(self) -> None:
        from utils.corridor_audit import _obb_grid_counts, build_planning_tristate_grid  # noqa: PLC0415

        m = _cpp()
        mm, K, T = _tristate_fixture()
        g_py = build_planning_tristate_grid(mm, K, T, voxel_size_m=0.012, inflation_m=0.010, cpp_backend=False)
        keys = ("free", "occ", "shadow", "unseen", "out", "intersecting")
        ang = 0.4
        rz = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ])
        items = [
            (np.eye(3), np.array([0.45, 0.0, 0.10]), np.array([0.06, 0.04, 0.05])),
            (rz, np.array([0.40, -0.05, 0.20]), np.array([0.05, 0.03, 0.08])),
            (np.eye(3), np.array([0.90, 0.0, 0.60]), np.array([0.05, 0.05, 0.05])),
        ]
        res = np.asarray(
            m.obb_grid_counts_batch(
                np.ascontiguousarray(g_py.grid),
                tuple(float(v) for v in g_py.origin_m),
                float(g_py.voxel_size_m),
                np.ascontiguousarray(np.stack([it[0] for it in items])),
                np.ascontiguousarray(np.stack([it[1] for it in items])),
                np.ascontiguousarray(np.stack([it[2] for it in items])),
            )
        )
        self.assertEqual(res.shape, (len(items), 6))
        self.assertEqual(res.dtype, np.int64)
        for i, (R, c, s) in enumerate(items):
            py = _obb_grid_counts(g_py, R, c, s)
            self.assertEqual([int(v) for v in res[i]], [py[k] for k in keys], f"obb item {i}")

    def test_obb_counts_batch_exempt_7cols_and_parity(self) -> None:
        """20261208-03b T4: sibling 7-col exempt binding vs numpy exempt-divert."""
        from utils.corridor_audit import _obb_grid_counts, build_planning_tristate_grid  # noqa: PLC0415
        import cpp_core  # noqa: PLC0415

        m = _cpp()
        self.assertTrue(cpp_core.spatial_3d_has("obb_grid_counts_batch_exempt"),
                        "extension missing obb_grid_counts_batch_exempt")
        mm, K, T = _tristate_fixture()
        g_py = build_planning_tristate_grid(mm, K, T, voxel_size_m=0.012, inflation_m=0.010, cpp_backend=False)
        keys = ("free", "occ", "shadow", "unseen", "out", "intersecting")
        ang = 0.4
        rz = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ])
        items = [
            (np.eye(3), np.array([0.45, 0.0, 0.10]), np.array([0.06, 0.04, 0.05])),
            (rz, np.array([0.40, -0.05, 0.20]), np.array([0.05, 0.03, 0.08])),
            (np.eye(3), np.array([0.90, 0.0, 0.60]), np.array([0.05, 0.05, 0.05])),
        ]
        exempt = {"R": np.eye(3), "center": np.array([0.45, 0.0, 0.10]),
                  "size_m": np.array([0.06, 0.05, 0.06]), "pad_m": 0.01}
        res = np.asarray(
            m.obb_grid_counts_batch_exempt(
                np.ascontiguousarray(g_py.grid),
                tuple(float(v) for v in g_py.origin_m),
                float(g_py.voxel_size_m),
                np.ascontiguousarray(np.stack([it[0] for it in items])),
                np.ascontiguousarray(np.stack([it[1] for it in items])),
                np.ascontiguousarray(np.stack([it[2] for it in items])),
                np.ascontiguousarray(exempt["R"]),
                tuple(float(v) for v in exempt["center"]),
                tuple(float(v) for v in exempt["size_m"]),
                float(exempt["pad_m"]),
            )
        )
        self.assertEqual(res.shape, (len(items), 7))
        self.assertEqual(res.dtype, np.int64)
        for i, (R, c, s) in enumerate(items):
            py = _obb_grid_counts(g_py, R, c, s, target_exempt_obb=exempt)
            self.assertEqual([int(v) for v in res[i][:6]], [py[k] for k in keys], f"obb item {i}")
            self.assertEqual(int(res[i][6]), int(py["occ_exempted"]), f"obb item {i} exempted")
        self.assertGreater(int(res[0][6]), 0)
        self.assertEqual(int(res[2][6]), 0)

    def _exempt_call(self, m, grid, items, exempt):
        return np.asarray(
            m.obb_grid_counts_batch_exempt(
                np.ascontiguousarray(grid.grid),
                tuple(float(v) for v in grid.origin_m),
                float(grid.voxel_size_m),
                np.ascontiguousarray(np.stack([it[0] for it in items])),
                np.ascontiguousarray(np.stack([it[1] for it in items])),
                np.ascontiguousarray(np.stack([it[2] for it in items])),
                np.ascontiguousarray(exempt["R"]),
                tuple(float(v) for v in exempt["center"]),
                tuple(float(v) for v in exempt["size_m"]),
                float(exempt["pad_m"]),
            )
        )

    def test_obb_counts_batch_exempt_rotated_r_and_invalid_args(self) -> None:
        """20261208-03b T4: rotated exempt OBB parity + fail-closed boundaries."""
        from utils.corridor_audit import _obb_grid_counts, build_planning_tristate_grid  # noqa: PLC0415

        m = _cpp()
        mm, K, T = _tristate_fixture()
        g = build_planning_tristate_grid(mm, K, T, voxel_size_m=0.012, inflation_m=0.010, cpp_backend=False)
        keys = ("free", "occ", "shadow", "unseen", "out", "intersecting")
        ang = 0.6
        rex = np.array([
            [np.cos(ang), -np.sin(ang), 0.0],
            [np.sin(ang), np.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ])
        items = [
            (np.eye(3), np.array([0.45, 0.0, 0.10]), np.array([0.08, 0.06, 0.05])),
            (rex, np.array([0.50, -0.02, 0.12]), np.array([0.05, 0.04, 0.06])),
        ]
        exempt = {"R": rex, "center": np.array([0.45, 0.0, 0.10]),
                  "size_m": np.array([0.07, 0.04, 0.06]), "pad_m": 0.01}
        res = self._exempt_call(m, g, items, exempt)
        self.assertEqual(res.shape, (len(items), 7))
        for i, (R, c, s) in enumerate(items):
            py = _obb_grid_counts(g, R, c, s, target_exempt_obb=exempt)
            self.assertEqual([int(v) for v in res[i][:6]], [py[k] for k in keys], f"obb {i}")
            self.assertEqual(int(res[i][6]), int(py["occ_exempted"]), f"obb {i} exempted")

        for bad in (
            dict(exempt, size_m=np.array([0.07, 0.0, 0.06])),
            dict(exempt, size_m=np.array([0.07, -0.04, 0.06])),
            dict(exempt, R=np.ones((3, 3))),
            dict(exempt, pad_m=-0.005),
            dict(exempt, center=np.array([0.45, 0.0, float("nan")])),
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                self._exempt_call(m, g, items, bad)

    def test_obb_counts_batch_exempt_gil_release_concurrency(self) -> None:
        """20261208-03b T4.1: the binding releases the GIL — 4 producer
        threads must beat the serial wall clock, with identical results."""
        import threading  # noqa: PLC0415

        m = _cpp()
        mm, K, T = _tristate_fixture()
        from utils.corridor_audit import build_planning_tristate_grid  # noqa: PLC0415
        g = build_planning_tristate_grid(mm, K, T, voxel_size_m=0.010, inflation_m=0.010, cpp_backend=False)
        rng = np.random.default_rng(7)
        # Large OBBs (~0.4 m side at 10 mm voxels ≈ 64k voxel queries each) so
        # a single batch call is tens of ms — big enough for the released GIL
        # to show real wall-clock concurrency.
        n_items = 48
        r_mats = np.repeat(np.eye(3)[None, :, :], n_items, axis=0)
        centers = np.column_stack([
            rng.uniform(0.20, 0.70, n_items),
            rng.uniform(-0.30, 0.30, n_items),
            rng.uniform(0.05, 0.40, n_items),
        ])
        sizes = np.full((n_items, 3), 0.40)
        items = [(r_mats[i], centers[i], sizes[i]) for i in range(n_items)]
        exempt = {"R": np.eye(3), "center": np.array([0.45, 0.0, 0.10]),
                  "size_m": np.array([0.06, 0.05, 0.06]), "pad_m": 0.01}
        grid_args = (
            np.ascontiguousarray(g.grid),
            tuple(float(v) for v in g.origin_m),
            float(g.voxel_size_m),
        )
        call_args = (
            np.ascontiguousarray(r_mats), np.ascontiguousarray(centers),
            np.ascontiguousarray(sizes), np.ascontiguousarray(exempt["R"]),
            tuple(float(v) for v in exempt["center"]),
            tuple(float(v) for v in exempt["size_m"]), float(exempt["pad_m"]),
        )

        def _call():
            return np.asarray(m.obb_grid_counts_batch_exempt(*grid_args, *call_args))

        _call()  # warm-up
        reps = 6
        t0 = time.perf_counter()
        serial_rows = []
        for _ in range(reps):
            serial_rows.append(_call())
        serial_wall = time.perf_counter() - t0

        n_threads = 4
        results: list = [None] * (n_threads * 2)
        t0 = time.perf_counter()
        threads = [
            threading.Thread(target=lambda i=i: results.__setitem__(i, _call()))
            for i in range(len(results))
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        threaded_wall = time.perf_counter() - t0
        per_call_serial = serial_wall / reps
        per_call_threaded = threaded_wall / len(results)
        for i, r in enumerate(results):
            np.testing.assert_array_equal(r, serial_rows[0], err_msg=f"thread call {i}")
        self.assertLess(
            per_call_threaded, per_call_serial * 0.9,
            f"no concurrency benefit: serial {per_call_serial*1e3:.2f} ms/call "
            f"vs threaded {per_call_threaded*1e3:.2f} ms/call",
        )


class SpatialBoundaryTests(unittest.TestCase):
    """Malformed shapes / singular matrices must raise ValueError, never SIGABRT."""

    def test_invalid_inputs_raise_value_error(self) -> None:
        m = _cpp()
        K_good = np.eye(3, dtype=np.float64)
        T_good = np.eye(4, dtype=np.float64)
        with self.assertRaises(ValueError):
            m.neighbor_support_filter(np.zeros((4, 4), np.float32), np.zeros((4, 5), bool), 12.0, 0.025, 3)
        with self.assertRaises(ValueError):
            m.neighbor_support_filter(np.zeros((4, 4), np.float32), np.zeros((4, 4), bool), -1.0, 0.025, 3)
        with self.assertRaises(ValueError):
            m.TemporalMedian(0, 0.1, 2.0)
        with self.assertRaises(ValueError):
            m.TemporalMedian(3, 2.0, 1.0)
        v1 = np.zeros(2, dtype=np.float64)
        with self.assertRaises(ValueError):
            m.backproject_pixels(v1, v1, v1, np.eye(2), T_good)
        with self.assertRaises(ValueError):
            m.backproject_pixels(v1, v1, v1, np.array([[0.0, 0.0, 1.0], [0.0, 500.0, 1.0], [0.0, 0.0, 1.0]]), T_good)
        med = np.zeros((4, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            m.build_voxel_esdf_core(
                np.zeros((3, 2), np.float64), np.zeros((3, 3), np.float32), med, K_good, T_good,
                0.02, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), 1, 1, 0.1, 0.02, False,
            )
        with self.assertRaises(ValueError):
            m.build_mesh_packed(
                np.zeros((4, 4, 3), np.uint8), med, K_good, T_good,
                0, 1, 0.1, 2.0, 20.0, 0.03,
                (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), None, None, True, 12.0, 0.025, 3, 0.02, 1,
            )


class TestLiveUiCpp3dFlagValidation(unittest.TestCase):
    """live_ui.prepare_live_startup & parsers enforce cpp_backend / reject retired Rust keys fail-closed."""

    def _run_prepare(self, cfg: dict, argv: list[str] | None = None):
        from utils import live_ui  # noqa: PLC0415

        main_mod = importlib.import_module("scripts.main")
        fake_ops = types.SimpleNamespace(
            project_root=DEVARM,
            parse_teach_joints=lambda _s: [True] * 6,
            load_config=lambda _p, _c=cfg: {k: (dict(v) if isinstance(v, dict) else v) for k, v in _c.items()},
            set_cpp_vision_enabled=lambda _v: None,
            vision_cpp=lambda: None,
            parse_j1lead_config=lambda _g: None,
            set_j1lead_config=lambda _c: None,
            parse_side_reobserve_cfg=lambda *a, **k: {"side_mode": "reobserve"},
            ensure_rebot_sdk_in_syspath=lambda _r=None: None,
            check_workspace_startup=lambda _c: None,
            make_camera=lambda _c: "FAKE_CAM",
        )
        return live_ui.prepare_live_startup(
            main_mod.parse_args(argv or []),
            ops=fake_ops,
            validate_side_gates_fn=lambda *a, **k: 0,
        )

    def test_rejects_nonbool_estop_conflict_and_retired_keys(self) -> None:
        from utils.container_place import parse_container_place_config  # noqa: PLC0415
        from utils.place_plan import parse_place_config  # noqa: PLC0415
        from utils.scene_3d_ref import parse_scene_3d_config  # noqa: PLC0415

        ret_be = "rust_" + "backend"
        ret_gd = "rust_" + "guard"
        base_yaml = {
            "robot": {},
            "camera": {"type": "realsense"},
            "scene_3d": {"enabled": False, "cpp_backend": False},
            "pick_and_place": {"closed_loop": {"cpp_backend": False}, "container": {"cpp_backend": False}},
            "estop": {"enabled": True},
        }
        for bad_patch in (
            {"scene_3d": {"enabled": False, "cpp_backend": "false"}},
            {"scene_3d": {"enabled": False, "cpp_backend": 1}},
            {"pick_and_place": {"closed_loop": {"cpp_backend": "true"}}},
            {"pick_and_place": {"container": {"cpp_backend": "yes"}}},
            # Fail-closed when cpp_backend=True + estop.enabled=False
            {"scene_3d": {"enabled": True, "cpp_backend": True}, "estop": {"enabled": False}},
            {"pick_and_place": {"closed_loop": {"cpp_backend": True}}, "estop": {"enabled": False}},
            {"pick_and_place": {"container": {"cpp_backend": True}}, "estop": {"enabled": False}},
            # Fail-closed when retired Rust keys appear anywhere in config
            {"scene_3d": {"enabled": False, ret_be: False}},
            {"pick_and_place": {"closed_loop": {ret_be: False}}},
            {"pick_and_place": {"container": {ret_be: False}}},
            {"estop": {"enabled": True, ret_gd: {"enabled": False}}},
        ):
            cfg = {**base_yaml, **bad_patch}
            self.assertIsNone(self._run_prepare(cfg), f"expected rejection for {bad_patch}")

        cfg_cpp = {**base_yaml, "scene_3d": {"enabled": True, "cpp_backend": True}}
        self.assertIsNone(self._run_prepare(cfg_cpp, ["--no-estop"]))

        # Parsers themselves reject retired key fail-closed
        with self.assertRaises(ValueError):
            parse_scene_3d_config({"scene_3d": {ret_be: True}})
        with self.assertRaises(ValueError):
            parse_place_config({"pick_and_place": {"closed_loop": {ret_be: False}}})
        with self.assertRaises(ValueError):
            parse_container_place_config({ret_be: False})

    def test_rejects_missing_cpp_3d_and_accepts_cli_flags(self) -> None:
        _cpp()
        cfg_s3d = {
            "robot": {},
            "camera": {"type": "realsense"},
            "scene_3d": {"enabled": True, "cpp_backend": False},
            "pick_and_place": {"closed_loop": {"cpp_backend": False}},
            "estop": {"enabled": True},
        }
        with mock.patch("cpp_core.require_cpp_spatial_3d", side_effect=RuntimeError("missing spatial_3d")):
            self.assertIsNone(self._run_prepare(cfg_s3d, ["--scene-3d", "--scene-3d-cpp"]))

        res = self._run_prepare(cfg_s3d, ["--scene-3d", "--scene-3d-cpp"])
        self.assertIsNotNone(res)
        self.assertTrue(res["scene_3d_cfg"].cpp_backend)

        with mock.patch("cpp_core.require_cpp_geometry_3d", side_effect=RuntimeError("missing geometry_3d")):
            self.assertIsNone(self._run_prepare(cfg_s3d, ["--place", "--place-cpp"]))

        res_p = self._run_prepare(cfg_s3d, ["--place", "--place-cpp"])
        self.assertIsNotNone(res_p)


if __name__ == "__main__":
    unittest.main()
