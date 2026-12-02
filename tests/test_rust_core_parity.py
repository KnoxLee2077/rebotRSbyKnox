"""Parity tests: rust_core L1 kernels vs Python reference implementations.

Task book 20261129-03 T5. Synthetic deterministic fixtures always run;
REBOT_RUST_REQUIRED=1 makes a missing wheel/binary a hard failure instead of
a skip. Real-snapshot replay coverage lives in the profile run
(REBOT_RUST_PROFILE=1), not here.
"""
from __future__ import annotations

import os
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

DEVARM = Path(__file__).resolve().parent.parent / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(DEVARM))

REQUIRED = os.environ.get("REBOT_RUST_REQUIRED") == "1"


def _rust():
    import rust_core  # noqa: PLC0415 - facade must stay lazy

    try:
        return rust_core.require_rust_core()
    except Exception as exc:  # noqa: BLE001
        if REQUIRED:
            raise
        raise unittest.SkipTest(f"rust_core unavailable: {exc}")


class NeighborSupportFilterParity(unittest.TestCase):
    def test_random_and_edges(self) -> None:
        from utils.scene_3d import neighbor_support_filter  # noqa: PLC0415

        m = _rust()
        rng = np.random.default_rng(7)
        for seed_shape in [(60, 80), (1, 1), (5, 5), (33, 17)]:
            h, w = seed_shape
            mm = rng.uniform(200.0, 4000.0, (h, w)).astype(np.float32)
            # sprinkle invalids and a depth cliff
            valid = rng.random((h, w)) > 0.15
            if h > 4 and w > 4:
                mm[h // 2 :, :] += 500.0
                valid[h // 2 :, :4] = False
            mm[~valid] = 0.0
            for kw in ({}, {"tol_mm": 30.0, "rel_tol": 0.05, "min_count": 5}):
                py = neighbor_support_filter(np.ascontiguousarray(mm), np.ascontiguousarray(valid), **kw)
                rs = m.neighbor_support_filter(
                    np.ascontiguousarray(mm), np.ascontiguousarray(valid),
                    kw.get("tol_mm", 12.0), kw.get("rel_tol", 0.025), kw.get("min_count", 3),
                )
                self.assertEqual(py.shape, (h, w))
                self.assertTrue(np.array_equal(py, rs.reshape(h, w)),
                                f"neighbor_support_filter mismatch {seed_shape} {kw}")


class BackprojectParity(unittest.TestCase):
    def test_vs_python(self) -> None:
        from utils.scene_3d import backproject_pixels  # noqa: PLC0415

        m = _rust()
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
        rs = m.backproject_pixels(vs, us, z, K, T).reshape(-1, 3)
        np.testing.assert_allclose(rs, py, atol=1e-12, rtol=0)


class TemporalMedianParity(unittest.TestCase):
    """Rust TemporalMedian vs DepthTemporalDenoiser's median stage."""

    def _py_median_stage(self, den, mm: np.ndarray):
        """Replicate push()'s buffer+median portion, returning (med_mm, valid_med)."""
        import math  # noqa: PLC0415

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

        m = _rust()
        rng = np.random.default_rng(3)
        for window in (1, 2, 3, 5, 7, 14, 15):
            den = DepthTemporalDenoiser(window=window, min_depth_m=0.3, max_depth_m=3.0)
            tm = m.TemporalMedian(window, 0.3, 3.0)
            for t in range(window + 3):
                mm = rng.uniform(100.0, 4000.0, (24, 32)).astype(np.float32)
                mm[rng.random(mm.shape) < 0.1] = np.nan
                mm[rng.random(mm.shape) < 0.05] = 0.0
                py_med, py_val = self._py_median_stage(den, mm)
                rs_med, rs_val = tm.push(np.ascontiguousarray(mm))
                rs_med = rs_med.reshape(mm.shape)
                rs_val = rs_val.reshape(mm.shape)
                np.testing.assert_array_equal(rs_val, py_val,
                                              err_msg=f"valid mismatch w={window} t={t}")
                np.testing.assert_allclose(rs_med, py_med, atol=0, rtol=0,
                                           err_msg=f"med mismatch w={window} t={t}")

    def test_reset_allows_resolution_change(self) -> None:
        m = _rust()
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
    """build_voxel_esdf_core vs build_voxel_esdf on synthetic scenes."""

    def _cfg(self):
        from utils.scene_3d import Scene3DConfig  # noqa: PLC0415

        return Scene3DConfig()

    def _run_case(self, seed: int, n_pts: int, carve: bool = True) -> None:
        from utils.scene_3d import build_voxel_esdf  # noqa: PLC0415

        m = _rust()
        rng = np.random.default_rng(seed)
        cfg = self._cfg()
        nx, ny, nz = cfg.grid_shape()
        x0, y0, z0 = cfg.workspace_x_m[0], cfg.workspace_y_m[0], cfg.workspace_z_m[0]
        vs = cfg.voxel_size_m

        # foreground points clustered in a few blobs -> clusters survive prune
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
        yy, xx = np.mgrid[0:h_img, 0:w_img]
        med = (900.0 + 300.0 * np.sin(xx / 8.0) + rng.normal(0, 8, (h_img, w_img))).astype(np.float32)
        med[med < 400] = 0.0
        K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        T[:3, 3] = [0.45, -0.05, 0.55]

        py = build_voxel_esdf(pts, cols, med, K, T, cfg, 0.02, carve_rays=carve)
        rs = m.build_voxel_esdf_core(
            np.ascontiguousarray(pts), np.ascontiguousarray(cols),
            np.ascontiguousarray(med), K, T,
            vs, cfg.workspace_x_m, cfg.workspace_y_m, cfg.workspace_z_m,
            cfg.voxel_min_points, cfg.object_min_voxels,
            cfg.esdf_slice_z_m, 0.02, carve,
        )
        shape = (nx, ny, nz)
        for key in ("grid", "occ", "unk", "esdf", "esdf_slice", "occ_xyzrgb", "unk_xyz", "fg_keep", "ix", "iy", "iz"):
            a = np.asarray(py[key])
            b = np.asarray(rs[key])
            if a.dtype == bool or a.dtype.kind in "iu":
                self.assertTrue(np.array_equal(a, b.reshape(a.shape) if b.ndim == 1 and a.ndim > 1 else b),
                                f"{key} mismatch seed={seed} carve={carve}")
            else:
                self.assertEqual(a.shape, b.reshape(a.shape).shape if b.ndim == 1 else b.shape, key)
                np.testing.assert_allclose(b.reshape(a.shape), a, atol=1e-6, rtol=1e-6,
                                           err_msg=f"{key} mismatch seed={seed}")
        self.assertAlmostEqual(float(py["esdf_slice_z_m"]), float(rs["esdf_slice_z_m"]), places=9)

    def test_scenes(self) -> None:
        self._run_case(1, 400)
        self._run_case(2, 40, carve=False)
        self._run_case(3, 2000)


class MeshPackedParity(unittest.TestCase):
    """build_mesh_packed packet bytes vs build_rgbd_surface_mesh+pack_mesh_binary."""

    def _case(self, seed: int, shape=(96, 128), ds: int = 2, ms: int = 3,
              self_mask: bool = False, valid_mask: bool = False,
              edge: bool = True) -> None:
        from utils.scene_3d import (  # noqa: PLC0415
            Scene3DConfig, build_rgbd_surface_mesh, neighbor_support_filter,
            pack_mesh_binary,
        )

        m = _rust()
        rng = np.random.default_rng(seed)
        hi, wi = shape
        # smooth-ish depth scene with a cliff and holes
        yy, xx = np.mgrid[0:hi, 0:wi]
        depth = 700.0 + 80.0 * np.sin(xx / 11.0) * np.cos(yy / 13.0) + rng.normal(0, 4, shape)
        depth[xx > wi * 0.6] += 350.0  # cliff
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
            sm[hi // 4: hi // 2, wi // 4: wi // 2] = True
        vm = None
        if valid_mask:
            vm = np.ones((hi, wi), dtype=bool)
            vm[: hi // 8, :] = False

        edge_fn = None
        if edge:
            def edge_fn(mm_a, val_a):  # noqa: E731
                drop = neighbor_support_filter(
                    mm_a, val_a, tol_mm=cfg.neighbor_tol_mm,
                    rel_tol=cfg.neighbor_rel_tol, min_count=cfg.neighbor_min_count,
                )
                return val_a & ~drop

        verts, tris, info_py = build_rgbd_surface_mesh(
            bgr, mm, K, T, cfg, self_mask=sm, valid_mask=vm,
            edge_filter_fn=edge_fn, eff_min_h_m=0.02,
        )
        pkt_py = pack_mesh_binary(seq=42, verts=verts, tris=tris, eff_min_h_m=0.02)

        rs_pkt, rs_info = m.build_mesh_packed(
            np.ascontiguousarray(bgr), np.ascontiguousarray(mm), K, T,
            ds, ms, cfg.min_depth_m, cfg.max_depth_m,
            cfg.mesh_tear_mm, cfg.mesh_tear_rel,
            cfg.workspace_x_m, cfg.workspace_y_m, cfg.workspace_z_m,
            None if sm is None else np.ascontiguousarray(sm),
            None if vm is None else np.ascontiguousarray(vm),
            edge, cfg.neighbor_tol_mm, cfg.neighbor_rel_tol, cfg.neighbor_min_count,
            0.02, 42,
        )
        rs_pkt = bytes(rs_pkt)
        self.assertEqual(pkt_py, rs_pkt,
                         f"packet bytes differ seed={seed} ds={ds} ms={ms} sm={self_mask} vm={valid_mask} edge={edge}")
        for key in ("n_verts", "n_tris", "mesh_hw", "input_hw", "mesh_stride", "depth_stride", "eff_min_h_m", "height_top_m"):
            self.assertEqual(info_py[key], rs_info[key], key)

    def test_mesh_cases(self) -> None:
        self._case(5)
        self._case(6, ds=1, ms=2)
        self._case(7, self_mask=True, valid_mask=True, edge=False)
        self._case(8, shape=(40, 60), ds=3, ms=3)


class PlaceGridParity(unittest.TestCase):
    """place_grid_build/finish vs _prepare_place_surface_cloud intermediates."""

    def _py_front(self, depth_mm, K, T, zone, cl, open_xy_m=None):
        """Faithful replica of _prepare_place_surface_cloud up to known_raw."""
        import math  # noqa: PLC0415
        import cv2  # noqa: PLC0415
        from utils.base_frame_grasp import _points_m, flying_pixels  # noqa: PLC0415
        from utils.place_plan import (  # noqa: PLC0415
            _resolve_ref_axes, _zone_contains_xy,
        )

        mm = np.asarray(depth_mm, dtype=np.float32)
        K_arr = np.asarray(K, dtype=np.float64)
        valid = (np.isfinite(mm)
                 & (mm >= float(cl.min_depth_m) * 1000.0)
                 & (mm <= float(cl.max_depth_m) * 1000.0))
        fly = flying_pixels(mm, valid)
        if fly is None:
            fly = np.zeros_like(valid, dtype=bool)
        sel = valid & ~np.asarray(fly, dtype=bool)
        h, w = mm.shape
        yy, xx = np.indices(mm.shape)
        sx_scale = float(w) / 1280.0
        sy_scale = float(h) / 720.0
        held_u = float(cl.self_occlusion_center_px_720[0]) * sx_scale
        held_v = float(cl.self_occlusion_center_px_720[1]) * sy_scale
        held_hu = float(cl.self_occlusion_half_xy_px_720[0]) * sx_scale
        held_hv = float(cl.self_occlusion_half_xy_px_720[1]) * sy_scale
        self_mask = (
            (mm < float(cl.self_occlusion_depth_m) * 1000.0)
            & (np.abs(xx - held_u) <= held_hu)
            & (np.abs(yy - held_v) <= held_hv)
        )
        sel &= ~self_mask
        stride = max(1, int(cl.cloud_stride_px))
        sub = np.zeros_like(sel)
        sub[::stride, ::stride] = sel[::stride, ::stride]
        vs, us = np.nonzero(sub)
        z_m = mm[vs, us].astype(np.float64) / 1000.0
        pts_cam = _points_m(us, vs, z_m, K_arr)
        pts_base = pts_cam @ T[:3, :3].T + T[:3, 3]
        center_xy = np.asarray(zone.xy_base_m, dtype=np.float64)
        dxy = pts_base[:, :2] - center_xy
        if zone.exclude_half_xy_m is not None:
            cy, sy = math.cos(float(zone.yaw_rad)), math.sin(float(zone.yaw_rad))
            lx = cy * dxy[:, 0] + sy * dxy[:, 1]
            ly = -sy * dxy[:, 0] + cy * dxy[:, 1]
            roi = (np.abs(lx) <= float(zone.exclude_half_xy_m[0])) & (np.abs(ly) <= float(zone.exclude_half_xy_m[1]))
        else:
            r_roi = min(float(zone.exclude_radius_m), float(cl.roi_radius_m))
            roi = np.hypot(dxy[:, 0], dxy[:, 1]) <= r_roi
        pts_roi = pts_base[roi]
        depth_roi = z_m[roi]
        z0 = float(np.percentile(pts_roi[:, 2], float(cl.surface_percentile) * 100.0))
        near_high_self = (depth_roi < float(cl.self_occlusion_depth_m)) & (pts_roi[:, 2] > z0 + 0.080)
        pts_base = pts_roi[~near_high_self]

        radial, j1_az, len_0, open_0 = _resolve_ref_axes(center_xy, zone, open_xy_m)
        if zone.exclude_half_xy_m is not None:
            rx = float(zone.exclude_half_xy_m[0])
            ry = float(zone.exclude_half_xy_m[1])
        else:
            rx = ry = min(float(zone.exclude_radius_m), float(cl.roi_radius_m))
        res = float(cl.grid_resolution_m)
        nu = max(5, int(math.floor((2.0 * rx) / res)) + 1)
        nv = max(5, int(math.floor((2.0 * ry) / res)) + 1)
        rel = pts_base[:, :2] - center_xy
        pu = rel @ len_0
        pv = rel @ open_0
        iu = np.floor((pu + rx) / res).astype(int)
        iv = np.floor((pv + ry) / res).astype(int)
        inside_idx = (iu >= 0) & (iu < nu) & (iv >= 0) & (iv < nv)
        iu = iu[inside_idx]
        iv = iv[inside_idx]
        zvals = pts_base[inside_idx, 2]

        H = np.full((nv, nu), -np.inf, dtype=np.float64)
        counts = np.zeros((nv, nu), dtype=np.int32)
        lin = (iv * nu + iu).astype(np.int64)
        order = np.lexsort((zvals, lin))
        lin_s = lin[order]
        z_s = zvals[order]
        uniq, start_idx, cell_counts = np.unique(lin_s, return_index=True, return_counts=True)
        ranks = np.clip(
            np.floor(float(cl.cell_height_quantile) * np.maximum(cell_counts - 1, 0)).astype(np.int64),
            0, np.maximum(cell_counts - 1, 0),
        )
        H.reshape(-1)[uniq] = z_s[start_idx + ranks]
        counts.reshape(-1)[uniq] = cell_counts.astype(np.int32)

        uu = (np.arange(nu, dtype=np.float64) + 0.5) * res - rx
        vv = (np.arange(nv, dtype=np.float64) + 0.5) * res - ry
        U, V = np.meshgrid(uu, vv)
        XY = center_xy + U[..., None] * len_0 + V[..., None] * open_0
        inside = np.array([_zone_contains_xy(zone, xy) for xy in XY.reshape(-1, 2)], dtype=bool).reshape(nv, nu)
        known_raw = np.isfinite(H) & (counts > 0)
        return {
            "H": H, "counts": counts, "inside": inside, "known_raw": known_raw,
            "XY": XY, "uu": uu, "vv": vv, "nu": nu, "nv": nv, "res": res,
            "rx": rx, "ry": ry, "len_0": len_0, "open_0": open_0,
            "center_xy": center_xy, "z0": z0, "roi_count": int(np.count_nonzero(roi)),
            "pts_base_count": len(pts_base), "inside_idx_count": int(np.count_nonzero(inside_idx)),
            "denom": int(np.count_nonzero(inside)),
            "coverage": float(np.count_nonzero(inside & known_raw)) / float(np.count_nonzero(inside)),
            "us": us, "vs": vs, "z_m": z_m,
        }

    def _py_tail(self, front, cl, zone):
        """fill loop + plane + residual/obstacle tail (uses real primitives)."""
        import cv2  # noqa: PLC0415
        from utils.place_plan import (  # noqa: PLC0415
            _fit_tilted_plane_from_cells, _median_known_3x3, _plane_eval,
        )

        H = front["H"].copy()
        counts = front["counts"].copy()
        inside = front["inside"]
        known = front["known_raw"].copy()
        nu, nv = front["nu"], front["nv"]
        for _ in range(2):
            known_f = known.astype(np.float32)
            cnt = cv2.boxFilter(known_f, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            h0 = np.where(known, H, 0.0).astype(np.float32)
            sm = cv2.boxFilter(h0, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
            fill = inside & ~known & (cnt >= 5.0)
            if not np.any(fill):
                break
            H[fill] = (sm[fill] / cnt[fill]).astype(np.float64)
            counts[fill] = 1
            known[fill] = True

        inside_known = inside & known
        known_heights = H[inside_known]
        zlo = float(np.percentile(known_heights, float(cl.surface_percentile) * 100.0))
        surface_band = known_heights[known_heights <= zlo + 0.008]
        z_flat = float(np.median(surface_band if len(surface_band) >= 3 else known_heights))
        plane_n, plane_d, _tilt = _fit_tilted_plane_from_cells(
            front["XY"][..., 0], front["XY"][..., 1], H, inside_known, cl, zlo, z_flat,
        )
        Z_plane = _plane_eval(np.asarray(plane_n, dtype=np.float64), plane_d,
                              front["XY"][..., 0], front["XY"][..., 1])
        H_res = np.where(known, H - Z_plane, 0.0)
        obs_raw = known & (H_res > float(cl.obstacle_height_m))
        obs_nb = cv2.boxFilter(obs_raw.astype(np.float32), -1, (3, 3),
                               normalize=False, borderType=cv2.BORDER_CONSTANT)
        obstacle = obs_raw & ((obs_nb >= 2.0) | (H_res > 2.0 * float(cl.obstacle_height_m)))
        occupied_frac = float(np.count_nonzero(inside & obstacle)) / float(front["denom"])
        H_res_smooth = _median_known_3x3(H_res, known)
        unknown_or_obstacle = (~known) | obstacle
        blocked_strict = np.where(inside & unknown_or_obstacle, 1.0, 0.0).astype(np.float32)
        blocked_strict[~inside] = 1.0
        obstacle_only = np.where(obstacle, 1.0, 0.0).astype(np.float32)
        return {
            "h": H, "known": known, "z_plane": Z_plane,
            "h_res_smooth": H_res_smooth, "obstacle": obstacle,
            "blocked_strict": blocked_strict, "obstacle_only": obstacle_only,
            "occupied_frac": occupied_frac,
        }

    def test_build_and_finish(self) -> None:
        from utils.place_plan import DropZone, PlaceClosedLoopConfig, PlaceConfig  # noqa: PLC0415

        m = _rust()
        cl = PlaceClosedLoopConfig()
        cfg = PlaceConfig()
        zone = DropZone(name="t", xy_base_m=(0.45, -0.05), exclude_radius_m=0.11)
        rng = np.random.default_rng(21)
        h_img, w_img = 480, 640
        yy, xx = np.mgrid[0:h_img, 0:w_img]
        # tabletop-ish depth with a bump obstacle inside the zone
        mm = (620.0 + 30.0 * np.sin(xx / 40.0) + rng.normal(0, 3, (h_img, w_img))).astype(np.float32)
        K = np.array([[600.0, 0.0, w_img / 2.0], [0.0, 600.0, h_img / 2.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        # cam +z (forward/down) -> base -z; table lands near zone (0.45,-0.05)
        T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T[:3, 3] = [0.45, 0.02, 0.74]

        front = self._py_front(mm, K, T, zone, cl)
        self.assertGreater(front["roi_count"], 80, "fixture must produce ROI points")
        self.assertGreater(front["inside_idx_count"], 80, "fixture must fill grid cells")

        rs = m.place_grid_build(
            front["us"].astype(np.int64), front["vs"].astype(np.int64),
            np.ascontiguousarray(front["z_m"]), K, T,
            tuple(front["center_xy"]), float(zone.yaw_rad),
            zone.exclude_half_xy_m, float(zone.exclude_radius_m), float(cl.roi_radius_m),
            tuple(front["len_0"]), tuple(front["open_0"]),
            front["nu"], front["nv"], front["res"], front["rx"], front["ry"],
            float(cl.cell_height_quantile), float(cl.surface_percentile),
            float(cl.self_occlusion_depth_m),
        )
        nv, nu = front["nv"], front["nu"]
        np.testing.assert_allclose(np.asarray(rs["H"]).reshape(nv, nu), front["H"],
                                   atol=1e-9, rtol=1e-9, err_msg="H")
        np.testing.assert_array_equal(np.asarray(rs["counts"]).reshape(nv, nu), front["counts"], err_msg="counts")
        np.testing.assert_array_equal(np.asarray(rs["inside"]).reshape(nv, nu), front["inside"], err_msg="inside")
        np.testing.assert_array_equal(np.asarray(rs["known_raw"]).reshape(nv, nu), front["known_raw"], err_msg="known_raw")
        np.testing.assert_allclose(np.asarray(rs["XY"]).reshape(nv, nu, 2), front["XY"],
                                   atol=1e-12, rtol=0, err_msg="XY")
        np.testing.assert_allclose(np.asarray(rs["uu"]), front["uu"], atol=0, rtol=0)
        np.testing.assert_allclose(np.asarray(rs["vv"]), front["vv"], atol=0, rtol=0)
        for key, pv in (("roi_count", front["roi_count"]), ("pts_base_count", front["pts_base_count"]),
                        ("inside_idx_count", front["inside_idx_count"]), ("denom", front["denom"])):
            self.assertEqual(int(rs[key]), pv, key)
        self.assertAlmostEqual(float(rs["coverage"]), front["coverage"], places=12)

        tail = self._py_tail(front, cl, zone)
        rs2 = m.place_grid_finish(
            np.ascontiguousarray(tail["h"].reshape(-1)),
            np.ascontiguousarray(tail["known"].reshape(-1)),
            np.ascontiguousarray(front["inside"].reshape(-1)),
            np.ascontiguousarray(tail["z_plane"].reshape(-1)),
            nu, nv, float(cl.obstacle_height_m),
        )
        np.testing.assert_allclose(np.asarray(rs2["h_res_smooth"]).reshape(nv, nu),
                                   tail["h_res_smooth"], atol=1e-6, rtol=1e-6, err_msg="h_res_smooth")
        np.testing.assert_array_equal(np.asarray(rs2["obstacle"]).reshape(nv, nu),
                                      tail["obstacle"], err_msg="obstacle")
        np.testing.assert_allclose(np.asarray(rs2["blocked_strict"]).reshape(nv, nu),
                                   tail["blocked_strict"], atol=0, rtol=0, err_msg="blocked_strict")
        np.testing.assert_allclose(np.asarray(rs2["obstacle_only"]).reshape(nv, nu),
                                   tail["obstacle_only"], atol=0, rtol=0, err_msg="obstacle_only")
        self.assertAlmostEqual(float(rs2["occupied_frac"]), tail["occupied_frac"], places=12)

    def test_z0_quantile_scale_and_near_high_self_filter(self) -> None:
        from dataclasses import replace  # noqa: PLC0415
        from utils.place_plan import DropZone, PlaceClosedLoopConfig  # noqa: PLC0415

        m = _rust()
        cl = PlaceClosedLoopConfig()
        zone = DropZone(name="test", xy_base_m=(0.45, 0.0), tray_wall_m=0.0, tray_bottom_m=0.0, exclude_radius_m=0.12)

        h_img, w_img = 120, 160
        K = np.array([[600.0, 0.0, w_img / 2.0], [0.0, 600.0, h_img / 2.0], [0.0, 0.0, 1.0]])
        T = np.array([
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.38],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        cl_test = replace(cl, self_occlusion_depth_m=0.36, cloud_stride_px=1)
        mm = np.full((h_img, w_img), 400.0, dtype=np.float32)  # z_base = -0.02
        mm[48:64, 20:36] = 600.0    # low outliers in ROI -> z_base = -0.22
        mm[16:36, 20:40] = 350.0    # near kept pts -> z_base = +0.03 (kept when z0=-0.02, culled if 100x bug!)
        mm[16:36, 96:116] = 280.0   # near-high wrist pts -> z_base = +0.10 (> +0.06 -> must cull!)

        front = self._py_front(mm, K, T, zone, cl_test)
        culled = int(front["roi_count"]) - int(front["pts_base_count"])
        self.assertGreater(culled, 50, "fixture must exercise near_high_self culling")
        rs = m.place_grid_build(
            front["us"].astype(np.int64), front["vs"].astype(np.int64),
            np.ascontiguousarray(front["z_m"]), K, T,
            tuple(front["center_xy"]), float(zone.yaw_rad),
            zone.exclude_half_xy_m, float(zone.exclude_radius_m), float(cl_test.roi_radius_m),
            tuple(front["len_0"]), tuple(front["open_0"]),
            front["nu"], front["nv"], front["res"], front["rx"], front["ry"],
            float(cl_test.cell_height_quantile), float(cl_test.surface_percentile),
            float(cl_test.self_occlusion_depth_m),
        )
        self.assertEqual(int(rs["pts_base_count"]), front["pts_base_count"])
        self.assertEqual(int(rs["roi_count"]) - int(rs["pts_base_count"]), culled)
        np.testing.assert_allclose(np.asarray(rs["H"]).reshape(front["nv"], front["nu"]), front["H"], atol=1e-9, rtol=1e-9)
        np.testing.assert_array_equal(np.asarray(rs["counts"]).reshape(front["nv"], front["nu"]), front["counts"])

        # Sanity check: a 100x too-small quantile (0.002 vs 0.20) MUST drop the +0.03 m points too.
        rs_100x_small = m.place_grid_build(
            front["us"].astype(np.int64), front["vs"].astype(np.int64),
            np.ascontiguousarray(front["z_m"]), K, T,
            tuple(front["center_xy"]), float(zone.yaw_rad),
            zone.exclude_half_xy_m, float(zone.exclude_radius_m), float(cl_test.roi_radius_m),
            tuple(front["len_0"]), tuple(front["open_0"]),
            front["nu"], front["nv"], front["res"], front["rx"], front["ry"],
            float(cl_test.cell_height_quantile), float(cl_test.surface_percentile) / 100.0,
            float(cl_test.self_occlusion_depth_m),
        )
        self.assertLess(int(rs_100x_small["pts_base_count"]), int(rs["pts_base_count"]))


class WiredPipelineParityTests(unittest.TestCase):
    """T3 wired production paths: strided mesh + Scene3DWorker + place_plan rust_backend=True."""

    def test_build_mesh_packed_strided_views(self) -> None:
        from utils.scene_3d import Scene3DConfig  # noqa: PLC0415

        m = _rust()
        cfg = Scene3DConfig()
        rng = np.random.default_rng(42)
        mm_full = rng.uniform(450.0, 520.0, (48, 64)).astype(np.float32)
        bgr_full = rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)
        mm_strided = mm_full[::2, ::2]
        bgr_strided = bgr_full[::2, ::2]
        self.assertFalse(mm_strided.flags["C_CONTIGUOUS"])
        self.assertFalse(bgr_strided.flags["C_CONTIGUOUS"])
        K = np.array([[300.0, 0.0, 16.0], [0.0, 300.0, 12.0], [0.0, 0.0, 1.0]])
        T = np.array([
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.55],
            [0.0, 0.0, 0.0, 1.0],
        ])
        pkt_s, info_s = m.build_mesh_packed(
            bgr_strided, mm_strided, K, T,
            cfg.depth_stride, cfg.mesh_stride, cfg.min_depth_m, cfg.max_depth_m,
            cfg.mesh_tear_mm, cfg.mesh_tear_rel, cfg.workspace_x_m, cfg.workspace_y_m, cfg.workspace_z_m,
            None, None, True, cfg.neighbor_tol_mm, cfg.neighbor_rel_tol, cfg.neighbor_min_count, 0.01, 3,
        )
        pkt_c, info_c = m.build_mesh_packed(
            np.ascontiguousarray(bgr_strided), np.ascontiguousarray(mm_strided), K, T,
            cfg.depth_stride, cfg.mesh_stride, cfg.min_depth_m, cfg.max_depth_m,
            cfg.mesh_tear_mm, cfg.mesh_tear_rel, cfg.workspace_x_m, cfg.workspace_y_m, cfg.workspace_z_m,
            None, None, True, cfg.neighbor_tol_mm, cfg.neighbor_rel_tol, cfg.neighbor_min_count, 0.01, 3,
        )
        self.assertEqual(bytes(pkt_s), bytes(pkt_c))
        self.assertEqual(info_s["n_tris"], info_c["n_tris"])

    def test_denoiser_and_prepare_place_surface_rust_wiring(self) -> None:
        from utils.place_plan import (  # noqa: PLC0415
            DropZone,
            _prepare_place_surface_cloud,
            parse_place_config,
        )
        from utils.scene_3d import DepthTemporalDenoiser, Scene3DConfig, build_voxel_esdf  # noqa: PLC0415

        _rust()
        rng = np.random.default_rng(77)
        for _t in range(2):
            mm = np.full((60, 80), 500.0, dtype=np.float32)
            mm[10:20, 15:25] = 430.0
            d_py = DepthTemporalDenoiser(window=3, rust_backend=False)
            d_rs = DepthTemporalDenoiser(window=3, rust_backend=True)
            for _ in range(3):
                r_py = d_py.push(mm, edge_filter="neighbor_support")
                r_rs = d_rs.push(mm, edge_filter="neighbor_support")
                np.testing.assert_allclose(r_rs[2], r_py[2], atol=0, rtol=0)
                np.testing.assert_array_equal(r_rs[3], r_py[3])

        cfg_py = Scene3DConfig(rust_backend=False)
        cfg_rs = Scene3DConfig(rust_backend=True)
        K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
        T = np.array([[1.0, 0.0, 0.0, 0.45], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.55], [0.0, 0.0, 0.0, 1.0]])
        pts = rng.uniform([0.35, -0.1, 0.02], [0.55, 0.1, 0.12], (200, 3))
        cols = np.full((200, 3), 0.5, dtype=np.float32)
        med = np.full((60, 80), 500.0, dtype=np.float32)
        v_py = build_voxel_esdf(pts, cols, med, K, T, cfg_py, 0.02, carve_rays=True)
        v_rs = build_voxel_esdf(pts, cols, med, K, T, cfg_rs, 0.02, carve_rays=True)
        np.testing.assert_array_equal(v_rs["grid"], v_py["grid"])
        np.testing.assert_allclose(v_rs["esdf"], v_py["esdf"], atol=1e-6, rtol=1e-6)

        place_py = parse_place_config({})
        place_rs = parse_place_config({"pick_and_place": {"closed_loop": {"rust_backend": True}}})
        self.assertFalse(place_py.closed_loop.rust_backend)
        self.assertTrue(place_rs.closed_loop.rust_backend)
        zone = DropZone(name="test", xy_base_m=(0.45, 0.0), exclude_radius_m=0.12)
        depth_place = np.full((120, 160), 550.0, dtype=np.float32)
        K_p = np.array([[600.0, 0.0, 80.0], [0.0, 600.0, 60.0], [0.0, 0.0, 1.0]])
        T_p = np.array([[1.0, 0.0, 0.0, 0.45], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.55], [0.0, 0.0, 0.0, 1.0]])
        surf_py, dec_py = _prepare_place_surface_cloud(depth_place, K_p, T_p, zone, place_cfg=place_py)
        surf_rs, dec_rs = _prepare_place_surface_cloud(depth_place, K_p, T_p, zone, place_cfg=place_rs)
        self.assertEqual(dec_py.ok, dec_rs.ok)
        self.assertEqual(dec_py.reason, dec_rs.reason)
        if surf_py is not None and surf_rs is not None:
            np.testing.assert_allclose(surf_rs.H_res_smooth, surf_py.H_res_smooth, atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(surf_rs.obstacle, surf_py.obstacle)
            np.testing.assert_allclose(surf_rs.blocked_strict, surf_py.blocked_strict, atol=0, rtol=0)

    def test_place_grid_accepts_strided_views(self) -> None:
        m = _rust()
        us_full = np.arange(20, dtype=np.int64) % 160
        vs_full = np.arange(20, dtype=np.int64) % 120
        zm_full = np.linspace(0.45, 0.55, 20, dtype=np.float64)
        us_s, vs_s, zm_s = us_full[::2], vs_full[::2], zm_full[::2]
        self.assertFalse(zm_s.flags["C_CONTIGUOUS"])
        K = np.array([[600.0, 0.0, 80.0], [0.0, 600.0, 60.0], [0.0, 0.0, 1.0]])
        T = np.array([[1.0, 0.0, 0.0, 0.45], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.55], [0.0, 0.0, 0.0, 1.0]])
        rs_s = m.place_grid_build(
            us_s, vs_s, zm_s, K, T, (0.45, 0.0), 0.0, None, 0.12, 0.14,
            (1.0, 0.0), (0.0, 1.0), 9, 9, 0.02, 0.10, 0.10, 0.75, 0.20, 0.35,
        )
        rs_c = m.place_grid_build(
            np.ascontiguousarray(us_s), np.ascontiguousarray(vs_s), np.ascontiguousarray(zm_s),
            K, T, (0.45, 0.0), 0.0, None, 0.12, 0.14,
            (1.0, 0.0), (0.0, 1.0), 9, 9, 0.02, 0.10, 0.10, 0.75, 0.20, 0.35,
        )
        np.testing.assert_allclose(rs_s["H"], rs_c["H"], atol=0, rtol=0)
        np.testing.assert_array_equal(rs_s["counts"], rs_c["counts"])

        h = np.linspace(-0.01, 0.03, 50, dtype=np.float64)[::2]
        known = (np.arange(50) % 3 != 0)[::2]
        inside = np.ones(50, dtype=bool)[::2]
        zp = np.zeros(50, dtype=np.float64)[::2]
        self.assertFalse(h.flags["C_CONTIGUOUS"])
        f_s = m.place_grid_finish(h, known, inside, zp, 5, 5, 0.015)
        f_c = m.place_grid_finish(
            np.ascontiguousarray(h), np.ascontiguousarray(known),
            np.ascontiguousarray(inside), np.ascontiguousarray(zp),
            5, 5, 0.015,
        )
        np.testing.assert_allclose(f_s["h_res_smooth"], f_c["h_res_smooth"], atol=0, rtol=0)
        np.testing.assert_array_equal(f_s["obstacle"], f_c["obstacle"])
        np.testing.assert_allclose(f_s["blocked_strict"], f_c["blocked_strict"], atol=0, rtol=0)


class Pyo3BoundaryTests(unittest.TestCase):
    """Malformed shapes / singular matrices / out-of-range quantiles must raise ValueError, never SIGABRT."""

    def test_invalid_inputs_raise_value_error(self) -> None:
        m = _rust()
        K_good = np.eye(3, dtype=np.float64)
        T_good = np.eye(4, dtype=np.float64)

        with self.assertRaises(ValueError):
            m.neighbor_support_filter(np.zeros((4, 4), np.float32), np.zeros((4, 5), bool), 12.0, 0.025, 3)
        with self.assertRaises(ValueError):
            m.neighbor_support_filter(np.zeros((4, 4), np.float32), np.zeros((4, 4), bool), -1.0, 0.025, 3)
        with self.assertRaises(ValueError):
            m.neighbor_support_filter(np.zeros((4, 4), np.float32), np.zeros((4, 4), bool), 12.0, 0.025, -1)

        with self.assertRaises(ValueError):
            m.TemporalMedian(0, 0.1, 2.0)
        with self.assertRaises(ValueError):
            m.TemporalMedian(3, 2.0, 1.0)

        v1 = np.zeros(2, dtype=np.float64)
        with self.assertRaises(ValueError):
            m.backproject_pixels(v1, v1, v1, np.eye(2), T_good)
        with self.assertRaises(ValueError):
            m.backproject_pixels(v1, v1, v1, K_good, np.eye(3))
        K_zero_fx = np.array([[0.0, 0.0, 1.0], [0.0, 500.0, 1.0], [0.0, 0.0, 1.0]])
        with self.assertRaises(ValueError):
            m.backproject_pixels(v1, v1, v1, K_zero_fx, T_good)

        pts_bad = np.zeros((3, 2), dtype=np.float64)
        cols_bad = np.zeros((3, 3), dtype=np.float32)
        med = np.zeros((4, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            m.build_voxel_esdf_core(
                pts_bad, cols_bad, med, K_good, T_good,
                0.02, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), 1, 1, 0.1, 0.02, False,
            )
        with self.assertRaises(ValueError):
            m.build_voxel_esdf_core(
                np.zeros((3, 3), np.float64), np.zeros((2, 3), np.float32), med, K_good, T_good,
                0.02, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), 1, 1, 0.1, 0.02, False,
            )
        with self.assertRaises(ValueError):
            m.build_voxel_esdf_core(
                np.zeros((3, 3), np.float64), cols_bad, med, K_good, T_good,
                0.0, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), 1, 1, 0.1, 0.02, False,
            )

        with self.assertRaises(ValueError):
            m.build_mesh_packed(
                np.zeros((4, 4, 3), np.uint8), med, K_good, T_good,
                0, 1, 0.1, 2.0, 20.0, 0.03,
                (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), None, None, True, 12.0, 0.025, 3, 0.02, 1,
            )
        with self.assertRaises(ValueError):
            m.build_mesh_packed(
                np.zeros((4, 4, 3), np.uint8), med, K_zero_fx, T_good,
                1, 1, 0.1, 2.0, 20.0, 0.03,
                (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), None, None, True, 12.0, 0.025, 3, 0.02, 1,
            )

        vi = np.zeros(2, dtype=np.int64)
        with self.assertRaises(ValueError):
            # Reject 0..100 mistake for z0_quantile (must be [0, 1])
            m.place_grid_build(
                vi, vi, v1, K_good, T_good, (0.4, 0.0), 0.0, None, 0.12, 0.12,
                (1.0, 0.0), (0.0, 1.0), 5, 5, 0.02, 0.1, 0.1, 0.75, 20.0, 0.35,
            )
        with self.assertRaises(ValueError):
            m.place_grid_build(
                vi, vi, v1, K_good, np.eye(3), (0.4, 0.0), 0.0, None, 0.12, 0.12,
                (1.0, 0.0), (0.0, 1.0), 5, 5, 0.02, 0.1, 0.1, 0.75, 0.20, 0.35,
            )
        with self.assertRaises(ValueError):
            m.place_grid_finish(
                np.zeros(4, np.float64), np.zeros(4, bool), np.zeros(4, bool), np.zeros(4, np.float64),
                0, 2, 0.02,
            )


class RealSnapshotReplay(unittest.TestCase):
    """REBOT_RUST_PROFILE=1: replay Log/stop/20261128-181936_light_blue_coffee_cup
    through the Rust kernels vs the Python references on REAL recorded data.
    Missing snapshot/files are hard failures in profile mode, skips otherwise."""

    SNAP = DEVARM / "Log" / "stop" / "20261128-181936_light_blue_coffee_cup"

    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = os.environ.get("REBOT_RUST_PROFILE") == "1"
        if not cls.profile:
            raise unittest.SkipTest("REBOT_RUST_PROFILE!=1")
        import cv2  # noqa: PLC0415
        import json  # noqa: PLC0415

        if not cls.SNAP.is_dir():
            raise AssertionError(f"snapshot missing: {cls.SNAP}")
        info = json.loads((cls.SNAP / "info.json").read_text(encoding="utf-8"))
        depth = cv2.imread(str(cls.SNAP / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
        bgr = cv2.imread(str(cls.SNAP / "snapshot.png"), cv2.IMREAD_COLOR)
        if depth is None or bgr is None:
            raise AssertionError("snapshot images unreadable")
        cls.K = np.asarray(info["K"], dtype=np.float64)
        cls.T = np.asarray(info["T_cam2base"], dtype=np.float64)
        mm = depth.astype(np.float32)
        mm[mm <= 0] = np.nan
        cls.mm = np.ascontiguousarray(mm)
        cls.valid = np.isfinite(cls.mm)
        cls.bgr = np.ascontiguousarray(bgr)

    def test_neighbor_support_real_depth(self) -> None:
        from utils.scene_3d import neighbor_support_filter  # noqa: PLC0415

        m = _rust()
        py = neighbor_support_filter(self.mm, self.valid)
        rs = m.neighbor_support_filter(self.mm, self.valid, 12.0, 0.025, 3)
        self.assertTrue(np.array_equal(py, rs.reshape(py.shape)))

    def test_backproject_real_pixels(self) -> None:
        from utils.scene_3d import backproject_pixels  # noqa: PLC0415

        m = _rust()
        vs, us = np.nonzero(self.valid)
        step = max(1, len(vs) // 20000)
        vs, us = vs[::step].astype(np.float64), us[::step].astype(np.float64)
        z = (self.mm[vs.astype(np.int64), us.astype(np.int64)] * 0.001).astype(np.float64)
        py = backproject_pixels(vs, us, z, self.K, self.T)
        rs = m.backproject_pixels(vs, us, z, self.K, self.T).reshape(-1, 3)
        np.testing.assert_allclose(rs, py, atol=1e-12, rtol=0)

    def test_voxel_esdf_real_cloud(self) -> None:
        from utils.scene_3d import Scene3DConfig, backproject_pixels, build_voxel_esdf  # noqa: PLC0415

        m = _rust()
        cfg = Scene3DConfig()
        vs, us = np.nonzero(self.valid)
        step = max(1, len(vs) // 120000)
        vs, us = vs[::step], us[::step]
        z = (self.mm[vs, us] * 0.001).astype(np.float64)
        pts = backproject_pixels(vs.astype(np.float64), us.astype(np.float64), z, self.K, self.T)
        keep = np.isfinite(pts).all(axis=1)
        pts = pts[keep]
        cols = np.tile(np.array([0.5, 0.5, 0.5], dtype=np.float32), (len(pts), 1))
        med = np.where(self.valid, self.mm, 0.0).astype(np.float32)
        py = build_voxel_esdf(pts, cols, med, self.K, self.T, cfg, 0.02, carve_rays=True)
        nx, ny, nz = cfg.grid_shape()
        rs = m.build_voxel_esdf_core(
            np.ascontiguousarray(pts), np.ascontiguousarray(cols),
            np.ascontiguousarray(med), self.K, self.T,
            cfg.voxel_size_m, cfg.workspace_x_m, cfg.workspace_y_m, cfg.workspace_z_m,
            cfg.voxel_min_points, cfg.object_min_voxels,
            cfg.esdf_slice_z_m, 0.02, True,
        )
        shape = (nx, ny, nz)
        for key in ("grid", "occ", "unk", "esdf", "esdf_slice", "occ_xyzrgb", "unk_xyz", "fg_keep", "ix", "iy", "iz"):
            a = np.asarray(py[key])
            b = np.asarray(rs[key])
            if a.dtype == bool or a.dtype.kind in "iu":
                self.assertTrue(np.array_equal(a, b.reshape(a.shape) if b.ndim == 1 and a.ndim > 1 else b),
                                f"{key} mismatch")
            else:
                np.testing.assert_allclose(b.reshape(a.shape), a, atol=1e-6, rtol=1e-6,
                                           err_msg=f"{key} mismatch")
        self.assertAlmostEqual(float(py["esdf_slice_z_m"]), float(rs["esdf_slice_z_m"]), places=9)

    def test_mesh_packed_real_frame(self) -> None:
        from utils.scene_3d import (  # noqa: PLC0415
            Scene3DConfig, build_rgbd_surface_mesh, pack_mesh_binary,
        )

        m = _rust()
        cfg = Scene3DConfig()  # production defaults: depth_stride=2, mesh_stride=3
        # kernels take FULL-resolution inputs + strides (same as the worker);
        # pre-downsampling here would apply the stride twice.
        from utils.scene_3d import neighbor_support_filter  # noqa: PLC0415

        def edge_fn(mm_a, val_a):  # noqa: E731
            drop = neighbor_support_filter(
                mm_a, val_a, tol_mm=cfg.neighbor_tol_mm,
                rel_tol=cfg.neighbor_rel_tol, min_count=cfg.neighbor_min_count,
            )
            return val_a & ~drop

        verts, tris, info_py = build_rgbd_surface_mesh(
            self.bgr, self.mm, self.K, self.T, cfg,
            self_mask=None, valid_mask=None, edge_filter_fn=edge_fn, eff_min_h_m=0.02,
        )
        pkt_py = pack_mesh_binary(seq=7, verts=verts, tris=tris, eff_min_h_m=0.02)
        rs_pkt, rs_info = m.build_mesh_packed(
            self.bgr, self.mm, self.K, self.T,
            cfg.depth_stride, cfg.mesh_stride,
            cfg.min_depth_m, cfg.max_depth_m,
            cfg.mesh_tear_mm, cfg.mesh_tear_rel,
            cfg.workspace_x_m, cfg.workspace_y_m, cfg.workspace_z_m,
            None, None, True,
            cfg.neighbor_tol_mm, cfg.neighbor_rel_tol, cfg.neighbor_min_count,
            0.02, 7,
        )
        self.assertEqual(pkt_py, bytes(rs_pkt), "real-frame mesh packet bytes differ")
        for key in ("n_verts", "n_tris", "mesh_hw", "input_hw", "mesh_stride", "depth_stride", "eff_min_h_m", "height_top_m"):
            self.assertEqual(info_py[key], rs_info[key], key)

    def test_place_grid_real_195242_snapshot(self) -> None:
        import cv2  # noqa: PLC0415
        import json  # noqa: PLC0415
        from utils.camera_utils import load_config  # noqa: PLC0415
        from utils.place_plan import DropZone, parse_place_config  # noqa: PLC0415

        snap_dir = DEVARM / "Log" / "stop" / "20261127-195242_orange_rectangular_block"
        if not (snap_dir / "depth_mm.png").is_file() or not (snap_dir / "info.json").is_file():
            raise AssertionError(f"snapshot missing: {snap_dir}")
        info = json.loads((snap_dir / "info.json").read_text(encoding="utf-8"))
        depth = cv2.imread(str(snap_dir / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise AssertionError("195242 depth unreadable")
        K = np.asarray(info["K"], dtype=np.float64)
        T = np.asarray(info["T_cam2base"], dtype=np.float64)

        m = _rust()
        cfg = load_config(DEVARM / "config" / "default.yaml")
        cl = parse_place_config(cfg).closed_loop
        helper = PlaceGridParity()
        for xy in ((0.45, -0.05), (0.45, 0.00)):
            zone = DropZone(name="real_mat", xy_base_m=xy, tray_wall_m=0.0, tray_bottom_m=0.0, exclude_radius_m=0.12)
            front = helper._py_front(depth, K, T, zone, cl)
            self.assertGreater(front["pts_base_count"], 50)
            rs = m.place_grid_build(
                front["us"].astype(np.int64), front["vs"].astype(np.int64),
                np.ascontiguousarray(front["z_m"]), K, T,
                tuple(front["center_xy"]), float(zone.yaw_rad),
                zone.exclude_half_xy_m, float(zone.exclude_radius_m), float(cl.roi_radius_m),
                tuple(front["len_0"]), tuple(front["open_0"]),
                front["nu"], front["nv"], front["res"], front["rx"], front["ry"],
                float(cl.cell_height_quantile), float(cl.surface_percentile),
                float(cl.self_occlusion_depth_m),
            )
            nv, nu = front["nv"], front["nu"]
            np.testing.assert_allclose(np.asarray(rs["H"]).reshape(nv, nu), front["H"], atol=1e-9, rtol=1e-9)
            np.testing.assert_array_equal(np.asarray(rs["counts"]).reshape(nv, nu), front["counts"])
            np.testing.assert_array_equal(np.asarray(rs["inside"]).reshape(nv, nu), front["inside"])
            np.testing.assert_array_equal(np.asarray(rs["known_raw"]).reshape(nv, nu), front["known_raw"])
            np.testing.assert_allclose(np.asarray(rs["XY"]).reshape(nv, nu, 2), front["XY"], atol=1e-12, rtol=0)
            self.assertEqual(int(rs["pts_base_count"]), front["pts_base_count"])
            self.assertAlmostEqual(float(rs["coverage"]), front["coverage"], places=12)

            tail = helper._py_tail(front, cl, zone)
            rs2 = m.place_grid_finish(
                np.ascontiguousarray(tail["h"].reshape(-1)),
                np.ascontiguousarray(tail["known"].reshape(-1)),
                np.ascontiguousarray(front["inside"].reshape(-1)),
                np.ascontiguousarray(tail["z_plane"].reshape(-1)),
                nu, nv, float(cl.obstacle_height_m),
            )
            np.testing.assert_allclose(np.asarray(rs2["h_res_smooth"]).reshape(nv, nu), tail["h_res_smooth"], atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(np.asarray(rs2["obstacle"]).reshape(nv, nu), tail["obstacle"])
            np.testing.assert_allclose(np.asarray(rs2["blocked_strict"]).reshape(nv, nu), tail["blocked_strict"], atol=0, rtol=0)
            np.testing.assert_allclose(np.asarray(rs2["obstacle_only"]).reshape(nv, nu), tail["obstacle_only"], atol=0, rtol=0)
            self.assertAlmostEqual(float(rs2["occupied_frac"]), tail["occupied_frac"], places=12)


def _tristate_fixture(seed: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Depth/K/T fixture: flat table + raised box -> free + occ + shadow voxels."""
    rng = np.random.default_rng(seed)
    h, w = 90, 120
    mm = np.full((h, w), 700.0, dtype=np.float32)
    mm[30:60, 40:70] = 500.0 + rng.normal(0, 1.5, (30, 30)).astype(np.float32)
    mm[40:50, 55:65] = 380.0   # raised box -> occ + shadow voxels
    K = np.array([[500.0, 0.0, 60.0], [0.0, 500.0, 45.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.array([
        [1.0, 0.0, 0.0, 0.45],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.55],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return mm, K, T


class TriStateGridAndObbParity(unittest.TestCase):
    """T4: tristate voxel grid + batched OBB corridor audit vs numpy reference."""

    def test_tristate_grid_rust_backend_bit_exact(self) -> None:
        from utils.place_plan import build_planning_tristate_grid  # noqa: PLC0415

        _rust()
        mm, K, T = _tristate_fixture()
        g_py = build_planning_tristate_grid(
            mm, K, T, voxel_size_m=0.012, inflation_m=0.010, rust_backend=False)
        g_rs = build_planning_tristate_grid(
            mm, K, T, voxel_size_m=0.012, inflation_m=0.010, rust_backend=True)
        self.assertGreater(int(np.count_nonzero(g_py.grid == 1)), 0, "fixture must produce FREE voxels")
        self.assertGreater(int(np.count_nonzero(g_py.grid == 2)), 0, "fixture must produce OCC voxels")
        np.testing.assert_array_equal(g_rs.grid, g_py.grid, err_msg="tristate grid")
        np.testing.assert_array_equal(g_rs.occ_raw, g_py.occ_raw, err_msg="occ_raw")
        np.testing.assert_allclose(g_rs.origin_m, g_py.origin_m, atol=0, rtol=0)
        self.assertEqual(g_rs.stats, g_py.stats)

    def test_obb_counts_batch_parity(self) -> None:
        from utils.place_plan import _obb_grid_counts, build_planning_tristate_grid  # noqa: PLC0415

        m = _rust()
        mm, K, T = _tristate_fixture()
        g_py = build_planning_tristate_grid(
            mm, K, T, voxel_size_m=0.012, inflation_m=0.010, rust_backend=False)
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
            (np.eye(3), np.array([0.90, 0.0, 0.60]), np.array([0.05, 0.05, 0.05])),  # fully out
        ]
        rs = m.obb_grid_counts_batch(
            np.ascontiguousarray(g_py.grid),
            tuple(float(v) for v in g_py.origin_m),
            float(g_py.voxel_size_m),
            np.ascontiguousarray(np.stack([it[0] for it in items])),
            np.ascontiguousarray(np.stack([it[1] for it in items])),
            np.ascontiguousarray(np.stack([it[2] for it in items])),
        )
        for i, (R, c, s) in enumerate(items):
            py = _obb_grid_counts(g_py, R, c, s)
            row = [int(v) for v in rs[i]]
            exp = [py[k] for k in keys]
            self.assertEqual(row, exp, f"obb item {i}: rust {row} vs python {exp}")


class PlaceEvalYawsParity(unittest.TestCase):
    """T4: place_evaluate_yaws_batch vs _evaluate_surface_yaw cell loop."""

    def test_yaw_eval_rust_vs_python(self) -> None:
        from utils.place_plan import (  # noqa: PLC0415
            DropZone,
            _evaluate_surface_yaw,
            _prepare_place_surface_cloud,
            parse_place_config,
        )

        _rust()
        place_py = parse_place_config({})
        place_rs = parse_place_config({"pick_and_place": {"closed_loop": {"rust_backend": True}}})
        zone = DropZone(name="test", xy_base_m=(0.45, 0.0), exclude_radius_m=0.12)
        rng = np.random.default_rng(31)
        depth = np.full((120, 160), 550.0, dtype=np.float32)
        depth[50:70, 70:90] = 480.0   # raised blob -> obstacle cells
        depth += rng.normal(0, 1.0, depth.shape).astype(np.float32)
        K_p = np.array([[600.0, 0.0, 80.0], [0.0, 600.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_p = np.array([
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.55],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        surf, dec = _prepare_place_surface_cloud(depth, K_p, T_p, zone, place_cfg=place_py)
        self.assertTrue(dec.ok, f"fixture prepare failed: {dec.reason}")
        for yaw_deg, aligned in ((0.0, True), (15.0, False), (-30.0, False), (45.0, False)):
            yaw = np.radians(yaw_deg)
            c_py, big_py = _evaluate_surface_yaw(
                surf, yaw_offset_rad=yaw, aligned_primary=aligned, place_cfg=place_py)
            c_rs, big_rs = _evaluate_surface_yaw(
                surf, yaw_offset_rad=yaw, aligned_primary=aligned, place_cfg=place_rs)
            self.assertEqual(big_rs, big_py, f"too_big mismatch yaw={yaw_deg}")
            key = lambda c: (round(c.xy_m[0], 9), round(c.xy_m[1], 9))  # noqa: E731
            py_map = {key(c): c for c in c_py}
            rs_map = {key(c): c for c in c_rs}
            self.assertEqual(set(py_map), set(rs_map),
                             f"candidate set mismatch yaw={yaw_deg}: py={len(py_map)} rs={len(rs_map)}")
            for k, cp in py_map.items():
                cr = rs_map[k]
                self.assertAlmostEqual(cr.score, cp.score, places=9, msg=f"score @{k} yaw={yaw_deg}")
                self.assertAlmostEqual(cr.flatness_range_m, cp.flatness_range_m, places=9, msg=f"rough @{k}")
                self.assertAlmostEqual(cr.z_surface_local_m, cp.z_surface_local_m, places=9, msg=f"z @{k}")
                self.assertAlmostEqual(cr.visual_score, cp.visual_score, places=9, msg=f"vis @{k}")
                self.assertEqual(cr.yaw_rad, cp.yaw_rad)
                self.assertEqual(cr.aligned_primary, cp.aligned_primary)

    def test_multi_yaw_end_to_end_rust_vs_python(self) -> None:
        from utils.place_plan import (  # noqa: PLC0415
            DropZone,
            analyze_place_depth_multi_yaw,
            parse_place_config,
        )

        _rust()
        place_py = parse_place_config({})
        place_rs = parse_place_config({"pick_and_place": {"closed_loop": {"rust_backend": True}}})
        zone = DropZone(name="test", xy_base_m=(0.45, 0.0), exclude_radius_m=0.12)
        rng = np.random.default_rng(43)
        depth = np.full((240, 320), 550.0, dtype=np.float32)
        depth[90:130, 140:180] = 480.0
        depth += rng.normal(0, 1.0, depth.shape).astype(np.float32)
        K_p = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_p = np.array([
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.55],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        d_py = analyze_place_depth_multi_yaw(
            depth, K_p, T_p, zone, place_cfg=place_py, grasp_tilt_deg=45.0,
        )
        d_rs = analyze_place_depth_multi_yaw(
            depth, K_p, T_p, zone, place_cfg=place_rs, grasp_tilt_deg=45.0,
        )
        self.assertEqual(d_rs.ok, d_py.ok)
        self.assertEqual(d_rs.reason, d_py.reason)
        self.assertEqual(len(d_rs.candidates), len(d_py.candidates))
        self.assertGreater(len(d_py.candidates), 0)
        for cp, cr in zip(d_py.candidates, d_rs.candidates):
            self.assertAlmostEqual(cr.xy_m[0], cp.xy_m[0], delta=1e-9)
            self.assertAlmostEqual(cr.xy_m[1], cp.xy_m[1], delta=1e-9)
            self.assertEqual(cr.yaw_rad, cp.yaw_rad)
            self.assertEqual(cr.aligned_primary, cp.aligned_primary)
            self.assertAlmostEqual(cr.score, cp.score, delta=1e-9)
            self.assertAlmostEqual(cr.flatness_range_m, cp.flatness_range_m, delta=1e-9)
            self.assertAlmostEqual(cr.z_surface_local_m, cp.z_surface_local_m, delta=1e-9)
            self.assertAlmostEqual(cr.visual_score, cp.visual_score, delta=1e-9)


class TrimmedIcpParity(unittest.TestCase):
    """T4: trimmed_icp_rigid vs _estimate_trimmed_shift_mm + bidirectional refine loop."""

    def test_translation_median_icp(self) -> None:
        from utils.scene_3d_nbv_core import _estimate_trimmed_shift_mm  # noqa: PLC0415

        _rust()
        rng = np.random.default_rng(13)
        base = rng.uniform([0.35, -0.12, 0.02], [0.55, 0.12, 0.15], (1500, 3))
        shift = np.array([0.012, -0.008, 0.005])
        pts2 = base + shift + rng.normal(0, 0.0008, base.shape)
        pts1 = base + rng.normal(0, 0.0008, base.shape)
        r_py = _estimate_trimmed_shift_mm(pts1, pts2, use_rust=False)
        r_rs = _estimate_trimmed_shift_mm(pts1, pts2, use_rust=True)
        self.assertIsNotNone(r_py)
        self.assertEqual(r_rs, r_py, "trimmed translation ICP dict mismatch")

    def test_bidirectional_trimmed_mean_icp(self) -> None:
        from scipy.spatial import cKDTree  # noqa: PLC0415
        from utils.scene_3d_nbv_core import REFINE_GATES_M, _trimmed_mean_75  # noqa: PLC0415

        m = _rust()
        rng = np.random.default_rng(17)
        base = rng.uniform([0.36, -0.10, 0.02], [0.52, 0.10, 0.12], (2000, 3))
        shift = np.array([-0.010, 0.006, -0.004])
        p2 = base + shift + rng.normal(0, 0.001, base.shape)
        p1 = base + rng.normal(0, 0.001, base.shape)

        # Python reference: refine_second_view's bidirectional trimmed-mean loop.
        tree1 = cKDTree(p1)
        t_loc = np.zeros(3, dtype=np.float64)
        aborted_py = False
        n_pairs_py = 0
        for gate in REFINE_GATES_M:
            for _ in range(30):
                q2 = p2 + t_loc
                d12, idx2 = tree1.query(q2, distance_upper_bound=gate)
                m12 = np.isfinite(d12) & (idx2 < len(p1))
                tree_q = cKDTree(q2)
                d21, idx1 = tree_q.query(p1, distance_upper_bound=gate)
                m21 = np.isfinite(d21) & (idx1 < len(q2))
                n_pairs_py = min(int(m12.sum()), int(m21.sum()))
                if n_pairs_py < 30:
                    aborted_py = True
                    break
                step = 0.5 * (
                    _trimmed_mean_75(p1[idx2[m12]] - q2[m12])
                    + _trimmed_mean_75(p1[m21] - q2[idx1[m21]])
                )
                t_loc = t_loc + step
                if float(np.linalg.norm(step)) < 1e-5:
                    break
            if aborted_py:
                break

        rs = m.trimmed_icp_rigid(
            np.ascontiguousarray(p1), np.ascontiguousarray(p2),
            [float(g) for g in REFINE_GATES_M], max_iters=30,
            bidirectional=True, step_mode="trimmed_mean_75",
            trim_pct=80.0, trim_floor_m=1e-4, min_pairs=30,
            eps_m=1e-5, translation_only=True,
        )
        self.assertEqual(bool(rs["aborted"]), aborted_py)
        np.testing.assert_allclose(np.asarray(rs["shift_xyz_m"]), t_loc, atol=1e-9, rtol=0,
                                   err_msg="bidirectional ICP shift")

    def test_nonfinite_rejected_and_outlier_safe(self) -> None:
        from scipy.spatial import cKDTree  # noqa: PLC0415

        m = _rust()
        good = np.zeros((40, 3), dtype=np.float64)
        for bad_val in (np.nan, np.inf, -np.inf):
            bad = good.copy()
            bad[5, 1] = bad_val
            with self.assertRaises(ValueError):
                m.trimmed_icp_rigid(bad, good, [0.04], 5, False, "median", 80.0, 1e-4, 10, 1e-5, True)
            with self.assertRaises(ValueError):
                m.trimmed_icp_rigid(good, bad, [0.04], 5, False, "median", 80.0, 1e-4, 10, 1e-5, True)

        rng = np.random.default_rng(29)
        base = rng.uniform([0.36, -0.10, 0.02], [0.52, 0.10, 0.12], (300, 3))
        p1 = np.vstack([base, np.array([[50.0, -50.0, 20.0]])])
        shift = np.array([0.004, -0.003, 0.002])
        p2 = np.vstack([base + shift, np.array([[-40.0, 40.0, 10.0]])])
        gate = 0.01
        rs = m.trimmed_icp_rigid(
            np.ascontiguousarray(p1), np.ascontiguousarray(p2),
            [gate], 15, False, "median", 80.0, 1e-4, 30, 1e-5, True,
        )
        tree1 = cKDTree(p1)
        sh_py = np.zeros(3, dtype=np.float64)
        for _ in range(15):
            d, idx = tree1.query(p2 + sh_py, distance_upper_bound=gate)
            msk = np.isfinite(d) & (idx < len(p1))
            if int(np.count_nonzero(msk)) < 30:
                break
            keep_thr = float(np.percentile(d[msk], 80))
            km = msk & (d <= max(keep_thr, 1e-4))
            step = np.median(p1[idx[km]] - (p2[km] + sh_py), axis=0)
            sh_py += step
            if float(np.linalg.norm(step)) < 1e-5:
                break
        np.testing.assert_allclose(np.asarray(rs["shift_xyz_m"]), sh_py, atol=1e-9, rtol=0)


class NbvVisibilityGainParity(unittest.TestCase):
    """T4: nbv_visibility_gain_batch vs _hint_rays ray-cast loop."""

    def test_hint_rays_batch_counts(self) -> None:
        from types import SimpleNamespace  # noqa: PLC0415
        from utils.place_plan import OCC, UNKNOWN_SHADOW, build_planning_tristate_grid  # noqa: PLC0415
        from utils.scene_3d import Scene3DConfig  # noqa: PLC0415
        from utils.scene_3d_nbv_core import _hint_rays, _orbit_pose  # noqa: PLC0415
        import math  # noqa: PLC0415

        m = _rust()
        mm, K, T = _tristate_fixture()
        cfg = Scene3DConfig()
        g = build_planning_tristate_grid(
            mm, K, T, voxel_size_m=0.012, inflation_m=0.0,
            min_depth_m=cfg.min_depth_m, max_depth_m=cfg.max_depth_m,
            rust_backend=False)
        shadow = g.origin_m + (np.argwhere(g.grid == UNKNOWN_SHADOW) + 0.5) * g.voxel_size_m
        self.assertGreater(len(shadow), 0, "fixture must produce shadow voxels")
        view = SimpleNamespace(K=K, depth_mm=mm, T_cam2base_raw=T)
        aim = np.array([0.45, 0.0, 0.08])
        yaw = math.atan2(view.T_cam2base_raw[1, 3] - aim[1], view.T_cam2base_raw[0, 3] - aim[0])
        poses = [
            _orbit_pose(aim, yaw, 0.32),
            _orbit_pose(aim, yaw - math.radians(40.0), 0.32),
            _orbit_pose(aim, yaw + math.radians(40.0), 0.32),
        ]
        h, w = mm.shape
        counts = m.nbv_visibility_gain_batch(
            np.ascontiguousarray(g.grid),
            np.ascontiguousarray(g.bounds_m),
            float(g.voxel_size_m),
            np.ascontiguousarray(shadow),
            np.ascontiguousarray(K),
            np.ascontiguousarray(np.stack(poses)),
            (int(h), int(w)),
            int(cfg.top_clip_margin_px),
            float(cfg.min_depth_m),
            float(cfg.max_depth_m),
            0.32,
            int(OCC),
        )
        for i, pose in enumerate(poses):
            py = _hint_rays(g, view, pose, shadow, cfg)
            self.assertEqual(int(counts[i]), int(py), f"pose {i}: rust={counts[i]} python={py}")


if __name__ == "__main__":
    unittest.main()
