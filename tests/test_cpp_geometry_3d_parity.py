"""Parity, fail-closed, and performance tests for cpp_core geometry 3D kernels.

Task book 20261208-03a T3/T6:
- Migrates place_grid*3, place_evaluate_yaws_batch, container_rim*3,
  symmetric_nn_stats_core, trimmed_icp_rigid (median & trimmed_mean_75),
  and nbv_visibility_gain_batch parity tests to cpp_core.
"""
from __future__ import annotations

import math
import os
import statistics
import sys
import time
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (str(REPO), str(GRASP), str(GRASP.parent / "reBotArm_control_py")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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

REQUIRED = os.environ.get("REBOT_CPP_3D_REQUIRED") == "1"


def _cpp_geom():
    import cpp_core  # noqa: PLC0415

    try:
        return cpp_core.require_cpp_geometry_3d()
    except Exception as exc:  # noqa: BLE001
        if REQUIRED:
            raise
        raise unittest.SkipTest(f"cpp geometry_3d unavailable: {exc}")


class PlaceGridParity(unittest.TestCase):
    """place_grid_build/finish vs _prepare_place_surface_cloud Python reference."""

    def _py_front(self, depth_mm, K, T, zone, cl, open_xy_m=None):
        from utils.base_frame_grasp import _points_m, flying_pixels  # noqa: PLC0415
        from utils.place_plan import _resolve_ref_axes, _zone_contains_xy  # noqa: PLC0415

        mm = np.asarray(depth_mm, dtype=np.float32)
        K_arr = np.asarray(K, dtype=np.float64)
        valid = (
            np.isfinite(mm)
            & (mm >= float(cl.min_depth_m) * 1000.0)
            & (mm <= float(cl.max_depth_m) * 1000.0)
        )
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

        _radial, _j1_az, len_0, open_0 = _resolve_ref_axes(center_xy, zone, open_xy_m)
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
            0,
            np.maximum(cell_counts - 1, 0),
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

    def _py_tail(self, front, cl):
        import cv2  # noqa: PLC0415
        from utils.place_plan import _fit_tilted_plane_from_cells, _median_known_3x3, _plane_eval  # noqa: PLC0415

        H = front["H"].copy()
        counts = front["counts"].copy()
        inside = front["inside"]
        known = front["known_raw"].copy()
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
            front["XY"][..., 0], front["XY"][..., 1], H, inside_known, cl, zlo, z_flat
        )
        Z_plane = _plane_eval(np.asarray(plane_n, dtype=np.float64), plane_d, front["XY"][..., 0], front["XY"][..., 1])
        H_res = np.where(known, H - Z_plane, 0.0)
        obs_raw = known & (H_res > float(cl.obstacle_height_m))
        obs_nb = cv2.boxFilter(obs_raw.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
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

    def test_build_finish_and_strided_and_errors(self) -> None:
        from utils.place_plan import DropZone, PlaceClosedLoopConfig  # noqa: PLC0415

        m = _cpp_geom()
        cl = PlaceClosedLoopConfig()
        zone = DropZone(name="t", xy_base_m=(0.45, -0.05), exclude_radius_m=0.11)
        rng = np.random.default_rng(21)
        h_img, w_img = 480, 640
        _yy, xx = np.mgrid[0:h_img, 0:w_img]
        mm = (620.0 + 30.0 * np.sin(xx / 40.0) + rng.normal(0, 3, (h_img, w_img))).astype(np.float32)
        K = np.array([[600.0, 0.0, w_img / 2.0], [0.0, 600.0, h_img / 2.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        T[:3, 3] = [0.45, 0.02, 0.74]

        front = self._py_front(mm, K, T, zone, cl)
        c = m.place_grid_build(
            front["us"].astype(np.int64), front["vs"].astype(np.int64),
            np.ascontiguousarray(front["z_m"]), K, T,
            tuple(front["center_xy"]), float(zone.yaw_rad),
            zone.exclude_half_xy_m, float(zone.exclude_radius_m), float(cl.roi_radius_m),
            tuple(front["len_0"]), tuple(front["open_0"]),
            front["nu"], front["nv"], front["res"], front["rx"], front["ry"],
            float(cl.cell_height_quantile), float(cl.surface_percentile), float(cl.self_occlusion_depth_m),
        )
        nv, nu = front["nv"], front["nu"]
        np.testing.assert_allclose(np.asarray(c["H"]).reshape(nv, nu), front["H"], atol=1e-9, rtol=1e-9)
        np.testing.assert_array_equal(np.asarray(c["counts"]).reshape(nv, nu), front["counts"])
        np.testing.assert_array_equal(np.asarray(c["inside"]).reshape(nv, nu), front["inside"])
        np.testing.assert_array_equal(np.asarray(c["known_raw"]).reshape(nv, nu), front["known_raw"])
        np.testing.assert_allclose(np.asarray(c["XY"]).reshape(nv, nu, 2), front["XY"], atol=1e-12, rtol=0)
        for key in ("roi_count", "pts_base_count", "inside_idx_count", "denom"):
            self.assertEqual(int(c[key]), front[key])
        self.assertAlmostEqual(float(c["coverage"]), front["coverage"], places=12)

        tail = self._py_tail(front, cl)
        c2 = m.place_grid_finish(
            np.ascontiguousarray(tail["h"].reshape(-1)),
            np.ascontiguousarray(tail["known"].reshape(-1)),
            np.ascontiguousarray(front["inside"].reshape(-1)),
            np.ascontiguousarray(tail["z_plane"].reshape(-1)),
            nu, nv, float(cl.obstacle_height_m),
        )
        np.testing.assert_allclose(np.asarray(c2["h_res_smooth"]).reshape(nv, nu), tail["h_res_smooth"], atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(np.asarray(c2["obstacle"]).reshape(nv, nu), tail["obstacle"])
        np.testing.assert_allclose(np.asarray(c2["blocked_strict"]).reshape(nv, nu), tail["blocked_strict"], atol=0, rtol=0)
        np.testing.assert_allclose(np.asarray(c2["obstacle_only"]).reshape(nv, nu), tail["obstacle_only"], atol=0, rtol=0)
        self.assertAlmostEqual(float(c2["occupied_frac"]), tail["occupied_frac"], places=12)

        # Quantile [0,1] + finish shape validation
        vi = np.zeros(2, dtype=np.int64)
        v1 = np.zeros(2, dtype=np.float64)
        with self.assertRaises(ValueError):
            m.place_grid_build(
                vi, vi, v1, K, T, (0.4, 0.0), 0.0, None, 0.12, 0.12,
                (1.0, 0.0), (0.0, 1.0), 5, 5, 0.02, 0.1, 0.1, 0.75, 20.0, 0.35,
            )
        with self.assertRaises(ValueError):
            m.place_grid_finish(np.zeros(4, np.float64), np.zeros(4, bool), np.zeros(4, bool), np.zeros(4, np.float64), 0, 2, 0.02)

    def test_z0_quantile_scale_and_near_high_self_filter(self) -> None:
        from utils.place_plan import DropZone, PlaceClosedLoopConfig  # noqa: PLC0415

        m = _cpp_geom()
        cl = replace(PlaceClosedLoopConfig(), self_occlusion_depth_m=0.36, cloud_stride_px=1)
        zone = DropZone(name="test", xy_base_m=(0.45, 0.0), tray_wall_m=0.0, tray_bottom_m=0.0, exclude_radius_m=0.12)
        h_img, w_img = 120, 160
        K = np.array([[600.0, 0.0, w_img / 2.0], [0.0, 600.0, h_img / 2.0], [0.0, 0.0, 1.0]])
        T = np.array([[1.0, 0.0, 0.0, 0.45], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.38], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        mm = np.full((h_img, w_img), 400.0, dtype=np.float32)
        mm[48:64, 20:36] = 600.0
        mm[16:36, 20:40] = 350.0
        mm[16:36, 96:116] = 280.0
        front = self._py_front(mm, K, T, zone, cl)
        c = m.place_grid_build(
            front["us"].astype(np.int64), front["vs"].astype(np.int64), np.ascontiguousarray(front["z_m"]),
            K, T, tuple(front["center_xy"]), float(zone.yaw_rad), zone.exclude_half_xy_m,
            float(zone.exclude_radius_m), float(cl.roi_radius_m), tuple(front["len_0"]), tuple(front["open_0"]),
            front["nu"], front["nv"], front["res"], front["rx"], front["ry"],
            float(cl.cell_height_quantile), float(cl.surface_percentile), float(cl.self_occlusion_depth_m),
        )
        self.assertEqual(int(c["pts_base_count"]), front["pts_base_count"])
        np.testing.assert_allclose(np.asarray(c["H"]).reshape(front["nv"], front["nu"]), front["H"], atol=1e-9, rtol=1e-9)


class PlaceEvalYawsParity(unittest.TestCase):
    """place_evaluate_yaws_batch vs _evaluate_surface_yaw and multi_yaw end-to-end."""

    def test_yaw_eval_and_multi_yaw_cpp_vs_python(self) -> None:
        from utils.place_plan import (  # noqa: PLC0415
            DropZone,
            _evaluate_surface_yaw,
            _prepare_place_surface_cloud,
            analyze_place_depth_multi_yaw,
            parse_place_config,
        )

        _cpp_geom()
        place_py = parse_place_config({})
        place_cpp = parse_place_config({"pick_and_place": {"closed_loop": {"cpp_backend": True}}})
        zone = DropZone(name="test", xy_base_m=(0.45, 0.0), exclude_radius_m=0.12)
        rng = np.random.default_rng(31)
        depth = np.full((240, 320), 550.0, dtype=np.float32)
        depth[90:130, 140:180] = 480.0
        depth += rng.normal(0, 1.0, depth.shape).astype(np.float32)
        K_p = np.array([[600.0, 0.0, 160.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_p = np.array([[1.0, 0.0, 0.0, 0.45], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.55], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)

        surf, dec = _prepare_place_surface_cloud(depth, K_p, T_p, zone, place_cfg=place_py)
        self.assertTrue(dec.ok)
        for yaw_deg, aligned in ((0.0, True), (15.0, False), (-30.0, False), (45.0, False)):
            yaw = np.radians(yaw_deg)
            c_py, big_py = _evaluate_surface_yaw(surf, yaw_offset_rad=yaw, aligned_primary=aligned, place_cfg=place_py)
            c_cpp, big_cpp = _evaluate_surface_yaw(surf, yaw_offset_rad=yaw, aligned_primary=aligned, place_cfg=place_cpp)
            self.assertEqual(big_cpp, big_py)
            key = lambda c: (round(c.xy_m[0], 9), round(c.xy_m[1], 9))  # noqa: E731
            py_map = {key(c): c for c in c_py}
            cpp_map = {key(c): c for c in c_cpp}
            self.assertEqual(set(py_map), set(cpp_map))
            for k, cp in py_map.items():
                cc = cpp_map[k]
                self.assertAlmostEqual(cc.score, cp.score, places=9)
                self.assertAlmostEqual(cc.flatness_range_m, cp.flatness_range_m, places=9)
                self.assertAlmostEqual(cc.z_surface_local_m, cp.z_surface_local_m, places=9)

        d_py = analyze_place_depth_multi_yaw(depth, K_p, T_p, zone, place_cfg=place_py, grasp_tilt_deg=45.0)
        d_cpp = analyze_place_depth_multi_yaw(depth, K_p, T_p, zone, place_cfg=place_cpp, grasp_tilt_deg=45.0)
        self.assertEqual(d_cpp.ok, d_py.ok)
        self.assertEqual(len(d_cpp.candidates), len(d_py.candidates))
        self.assertGreater(len(d_py.candidates), 0)
        for cp, cc in zip(d_py.candidates, d_cpp.candidates):
            self.assertAlmostEqual(cc.xy_m[0], cp.xy_m[0], delta=1e-9)
            self.assertAlmostEqual(cc.xy_m[1], cp.xy_m[1], delta=1e-9)
            self.assertAlmostEqual(cc.score, cp.score, delta=1e-9)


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
        parts.append(np.column_stack([
            center[0] + rng.uniform(-0.025, 0.025, 900),
            center[1] + rng.uniform(-0.015, 0.015, 900),
            z_rim + rng.uniform(-0.006, 0.022, 900),
        ]))
    return np.vstack(parts), (float(center[0]), float(center[1])), table_z, z_rim, radius


class ContainerRimCppParity(unittest.TestCase):
    """container_rim 3 kernels (fit_cylinder_rim, fit_rim_locked_radius, inspect_in_hand_object)."""

    def test_fit_cylinder_rim_and_locked_parity(self) -> None:
        _cpp_geom()
        cfg = parse_container_place_config(None)
        self.assertFalse(cfg.cpp_backend)

        rng = np.random.default_rng(20261202)
        pts, rough_xy, tz, z_rim, _ = _synth_rim_cloud(rng, occluded_frac=0.0)
        py_free = fit_cylinder_rim(pts, rough_xy, tz, cfg, prior_height_m=z_rim - tz, use_cpp=False)
        cpp_free = fit_cylinder_rim(pts, rough_xy, tz, cfg, prior_height_m=z_rim - tz, use_cpp=True)
        self.assertEqual(py_free.ok, cpp_free.ok)
        self.assertEqual(py_free.inlier_count, cpp_free.inlier_count)
        self.assertAlmostEqual(py_free.center_xy_m[0], cpp_free.center_xy_m[0], places=9)
        self.assertAlmostEqual(py_free.center_xy_m[1], cpp_free.center_xy_m[1], places=9)
        self.assertAlmostEqual(py_free.radius_m, cpp_free.radius_m, places=9)
        self.assertAlmostEqual(py_free.z_rim_m, cpp_free.z_rim_m, places=9)
        self.assertAlmostEqual(py_free.arc_span_deg, cpp_free.arc_span_deg, places=7)

        py_auto = fit_cylinder_rim(pts, rough_xy, tz, cfg, use_cpp=False)
        cpp_auto = fit_cylinder_rim(pts, rough_xy, tz, cfg, use_cpp=True)
        self.assertEqual(py_auto.ok, cpp_auto.ok)
        self.assertAlmostEqual(py_auto.center_xy_m[0], cpp_auto.center_xy_m[0], places=9)
        self.assertAlmostEqual(py_auto.z_rim_m, cpp_auto.z_rim_m, places=9)

        pts_c, rough_c, _, z_rim_c, rad_c = _synth_rim_cloud(rng, occluded_frac=0.58, clutter=True)
        py_lk = fit_rim_locked_radius(pts_c, rough_c, rad_c, z_rim_c, cfg, use_cpp=False)
        cpp_lk = fit_rim_locked_radius(pts_c, rough_c, rad_c, z_rim_c, cfg, use_cpp=True)
        self.assertEqual(py_lk.ok, cpp_lk.ok)
        self.assertEqual(py_lk.inlier_count, cpp_lk.inlier_count)
        self.assertAlmostEqual(py_lk.center_xy_m[0], cpp_lk.center_xy_m[0], places=9)
        self.assertAlmostEqual(py_lk.center_xy_m[1], cpp_lk.center_xy_m[1], places=9)
        self.assertAlmostEqual(py_lk.z_rim_m, cpp_lk.z_rim_m, places=9)

    def test_inspect_in_hand_object_bench_and_fail_closed(self) -> None:
        _cpp_geom()
        cfg = parse_container_place_config({"cpp_backend": True})
        self.assertTrue(cfg.cpp_backend)
        with self.assertRaises(ValueError):
            parse_container_place_config({"cpp_backend": "yes"})

        K = np.array([[610.0, 0.0, 424.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = _tcp_cam_T()
        rng = np.random.default_rng(77)
        depth = np.zeros((480, 848), dtype=np.float32)
        depth[200:280, 380:470] = rng.uniform(118.0, 138.0, (80, 90)).astype(np.float32)
        depth[220:260, 480:505] = 95.0
        depth[220:260, 345:370] = 95.0

        py_est = inspect_in_hand_object(depth, K, T, 0.036, cfg, R_inner_m=0.0425, use_cpp=False)
        cpp_est = inspect_in_hand_object(depth, K, T, 0.036, cfg, R_inner_m=0.0425, use_cpp=True)
        self.assertTrue(py_est.present)
        self.assertEqual(py_est.n_pts, cpp_est.n_pts)
        np.testing.assert_allclose(py_est.center_tcp_m, cpp_est.center_tcp_m, atol=1e-9)
        np.testing.assert_allclose(py_est.center_cam_m, cpp_est.center_cam_m, atol=1e-9)
        self.assertAlmostEqual(py_est.protrusion_below_tcp_m, cpp_est.protrusion_below_tcp_m, places=9)
        np.testing.assert_allclose(py_est.points_tcp_m, cpp_est.points_tcp_m, atol=1e-6)

        empty_d = np.zeros((120, 160), dtype=np.float32)
        py_e = inspect_in_hand_object(empty_d, K, T, 0.030, cfg, use_cpp=False)
        cpp_e = inspect_in_hand_object(empty_d, K, T, 0.030, cfg, use_cpp=True)
        self.assertFalse(py_e.present)
        self.assertEqual(py_e.reason, cpp_e.reason)

        with mock.patch("cpp_core.require_cpp_geometry_3d", side_effect=RuntimeError("missing container_rim")):
            with self.assertRaises(RuntimeError):
                inspect_in_hand_object(depth, K, T, 0.036, cfg, use_cpp=True)


class TrimmedIcpAndNbvParity(unittest.TestCase):
    """symmetric_nn_stats_core, trimmed_icp_rigid, and nbv_visibility_gain_batch parity."""

    def test_symmetric_nn_and_evaluate_two_view_overlap(self) -> None:
        _cpp_geom()
        rng = np.random.default_rng(12345)
        pts1 = rng.uniform([0.2, -0.2, 0.0], [0.6, 0.2, 0.12], (4500, 3)).astype(np.float64)
        shift = np.array([0.004, -0.003, 0.002], dtype=np.float64)
        pts2 = pts1[:4200] + shift + rng.normal(0.0, 0.0005, (4200, 3))

        py = _symmetric_nn_stats(pts1, pts2, max_pts=4000, max_dist_m=0.050, use_cpp=False)
        cpp = _symmetric_nn_stats(pts1, pts2, max_pts=4000, max_dist_m=0.050, use_cpp=True)
        self.assertEqual(py["n_overlap"], cpp["n_overlap"])
        for k in ("median_3d_mm", "p90_3d_mm", "rms_3d_mm", "median_xy_mm", "p90_xy_mm", "median_z_mm", "p90_z_mm"):
            self.assertAlmostEqual(py[k], cpp[k], places=6, msg=k)

        t1 = np.eye(4, dtype=np.float64)
        t1[:3, 3] = [0.20, -0.15, 0.40]
        ang = math.radians(22.0)
        t2 = np.eye(4, dtype=np.float64)
        t2[:3, :3] = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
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
        rep_py = evaluate_two_view_overlap(v1, v2, cpp_backend=False)
        rep_cpp = evaluate_two_view_overlap(v1, v2, cpp_backend=True)
        self.assertEqual(rep_py["verdict_code"], rep_cpp["verdict_code"])
        self.assertEqual(rep_py["foreground_overlap"], rep_cpp["foreground_overlap"])
        self.assertEqual(rep_py["scene_overlap"], rep_cpp["scene_overlap"])

        with mock.patch("cpp_core.require_cpp_geometry_3d", side_effect=RuntimeError("missing symmetric_nn")):
            with self.assertRaises(RuntimeError):
                _symmetric_nn_stats(pts1, pts2, use_cpp=True)

    def test_trimmed_icp_modes_and_nonfinite_rejection(self) -> None:
        from scipy.spatial import cKDTree  # noqa: PLC0415
        from utils.scene_3d_nbv_core import REFINE_GATES_M, _estimate_trimmed_shift_mm, _trimmed_mean_75  # noqa: PLC0415

        m = _cpp_geom()
        rng = np.random.default_rng(13)
        base = rng.uniform([0.35, -0.12, 0.02], [0.55, 0.12, 0.15], (1500, 3))
        shift = np.array([0.012, -0.008, 0.005])
        pts2 = base + shift + rng.normal(0, 0.0008, base.shape)
        pts1 = base + rng.normal(0, 0.0008, base.shape)
        r_py = _estimate_trimmed_shift_mm(pts1, pts2, use_cpp=False)
        r_cpp = _estimate_trimmed_shift_mm(pts1, pts2, use_cpp=True)
        self.assertEqual(r_cpp, r_py)

        # Bidirectional trimmed_mean_75
        tree1 = cKDTree(pts1)
        t_loc = np.zeros(3, dtype=np.float64)
        aborted_py = False
        for gate in REFINE_GATES_M:
            for _ in range(30):
                q2 = pts2 + t_loc
                d12, idx2 = tree1.query(q2, distance_upper_bound=gate)
                m12 = np.isfinite(d12) & (idx2 < len(pts1))
                tree_q = cKDTree(q2)
                d21, idx1 = tree_q.query(pts1, distance_upper_bound=gate)
                m21 = np.isfinite(d21) & (idx1 < len(q2))
                if min(int(m12.sum()), int(m21.sum())) < 30:
                    aborted_py = True
                    break
                step = 0.5 * (
                    _trimmed_mean_75(pts1[idx2[m12]] - q2[m12])
                    + _trimmed_mean_75(pts1[m21] - q2[idx1[m21]])
                )
                t_loc = t_loc + step
                if float(np.linalg.norm(step)) < 1e-5:
                    break
            if aborted_py:
                break
        res = m.trimmed_icp_rigid(
            np.ascontiguousarray(pts1), np.ascontiguousarray(pts2),
            [float(g) for g in REFINE_GATES_M], 30, True, "trimmed_mean_75", 80.0, 1e-4, 30, 1e-5, True,
        )
        self.assertEqual(bool(res["aborted"]), aborted_py)
        np.testing.assert_allclose(np.asarray(res["shift_xyz_m"]), t_loc, atol=1e-9, rtol=0)

        # NaN/Inf rejection
        good = np.zeros((40, 3), dtype=np.float64)
        for bad_val in (np.nan, np.inf, -np.inf):
            bad = good.copy()
            bad[5, 1] = bad_val
            with self.assertRaises(ValueError):
                m.trimmed_icp_rigid(bad, good, [0.04], 5, False, "median", 80.0, 1e-4, 10, 1e-5, True)

    def test_hint_rays_batch_counts(self) -> None:
        from types import SimpleNamespace  # noqa: PLC0415
        from utils.corridor_audit import OCC, UNKNOWN_SHADOW, build_planning_tristate_grid  # noqa: PLC0415
        from utils.scene_3d import Scene3DConfig  # noqa: PLC0415
        from utils.scene_3d_nbv_core import _hint_rays, _orbit_pose  # noqa: PLC0415

        m = _cpp_geom()
        rng = np.random.default_rng(5)
        h, w = 90, 120
        mm = np.full((h, w), 700.0, dtype=np.float32)
        mm[30:60, 40:70] = 500.0 + rng.normal(0, 1.5, (30, 30)).astype(np.float32)
        mm[40:50, 55:65] = 380.0
        K = np.array([[500.0, 0.0, 60.0], [0.0, 500.0, 45.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.array([[1.0, 0.0, 0.0, 0.45], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.55], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        cfg = Scene3DConfig()
        g = build_planning_tristate_grid(
            mm, K, T, voxel_size_m=0.012, inflation_m=0.0,
            min_depth_m=cfg.min_depth_m, max_depth_m=cfg.max_depth_m, cpp_backend=False,
        )
        shadow = g.origin_m + (np.argwhere(g.grid == UNKNOWN_SHADOW) + 0.5) * g.voxel_size_m
        self.assertGreater(len(shadow), 0)
        view = SimpleNamespace(K=K, depth_mm=mm, T_cam2base_raw=T)
        aim = np.array([0.45, 0.0, 0.08])
        yaw = math.atan2(view.T_cam2base_raw[1, 3] - aim[1], view.T_cam2base_raw[0, 3] - aim[0])
        poses = [
            _orbit_pose(aim, yaw, 0.32),
            _orbit_pose(aim, yaw - math.radians(40.0), 0.32),
            _orbit_pose(aim, yaw + math.radians(40.0), 0.32),
        ]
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
            self.assertEqual(int(counts[i]), int(py), f"pose {i}: cpp={counts[i]} python={py}")


if __name__ == "__main__":
    unittest.main()
