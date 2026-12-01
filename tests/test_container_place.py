"""Pure offline tests for utils/container_place.py (task book 20261201-05)."""

from __future__ import annotations

import ast
import math
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (REPO, GRASP, GRASP.parent / "reBotArm_control_py"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils.container_place import (  # noqa: E402
    ContainerPlaceConfig,
    CylinderRimEstimate,
    InHandObjectEstimate,
    build_container_drop_poses,
    compute_same_frame_alignment,
    fit_cylinder_rim,
    fit_rim_locked_radius,
    inspect_in_hand_object,
    parse_container_place_config,
)

SEED = 20261201


def _rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


def _ang_diff(angle: np.ndarray, center: float) -> np.ndarray:
    return (angle - center + math.pi) % (2.0 * math.pi) - math.pi


def _synthetic_rim_scene(
    rng: np.random.Generator,
    *,
    occluded_frac: float = 0.0,
    radial_split_m: float = 0.0,
    cavity_fill: bool = False,
    n_wall: int = 4200,
) -> tuple[np.ndarray, tuple[float, float], float, float, float]:
    center = np.array([0.360, -0.045], dtype=np.float64)
    radius = 0.0425
    table_z = 0.0
    z_rim = table_z + 0.104
    ang = rng.uniform(0.0, 2.0 * math.pi, n_wall)
    zwall = z_rim - rng.uniform(0.0, 0.021, n_wall)
    rad = radius + rng.normal(0.0, 0.00065, n_wall)
    if radial_split_m > 0.0:
        rad = radius + rng.choice([-radial_split_m, radial_split_m], size=n_wall)
    keep = np.abs(_ang_diff(ang, math.pi)) > math.pi * float(occluded_frac)
    wall = np.column_stack([
        center[0] + rad[keep] * np.cos(ang[keep]),
        center[1] + rad[keep] * np.sin(ang[keep]),
        zwall[keep] + rng.normal(0.0, 0.00045, int(np.count_nonzero(keep))),
    ])
    ntop = 1600
    angt = rng.uniform(0.0, 2.0 * math.pi, ntop)
    radt = radius + rng.normal(0.0, 0.00045, ntop)
    keept = np.abs(_ang_diff(angt, math.pi)) > math.pi * float(occluded_frac)
    top = np.column_stack([
        center[0] + radt[keept] * np.cos(angt[keept]),
        center[1] + radt[keept] * np.sin(angt[keept]),
        z_rim + rng.normal(0.0, 0.00055, int(np.count_nonzero(keept))),
    ])
    nbg = 1600
    bg = np.column_stack([
        center[0] + rng.uniform(-0.09, 0.09, nbg),
        center[1] + rng.uniform(-0.09, 0.09, nbg),
        table_z + rng.normal(0.0, 0.0007, nbg),
    ])
    parts = [wall, top, bg]
    if cavity_fill:
        nf = 1000
        fill = np.column_stack([
            center[0] + rng.uniform(-0.018, 0.018, nf),
            center[1] + rng.uniform(-0.018, 0.018, nf),
            z_rim - rng.uniform(0.0, 0.018, nf),
        ])
        parts.append(fill)
    return np.vstack(parts), (float(center[0]), float(center[1])), table_z, z_rim, radius


def _add_block_finger_clutter(
    pts: np.ndarray,
    center_xy: tuple[float, float],
    z_rim: float,
    rng: np.random.Generator,
) -> np.ndarray:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    nb = 950
    block = np.column_stack([
        cx + rng.uniform(-0.027, 0.027, nb),
        cy + rng.uniform(-0.017, 0.017, nb),
        z_rim + rng.uniform(-0.006, 0.024, nb),
    ])
    strips = []
    for sign in (-1.0, 1.0):
        n = 275
        strips.append(np.column_stack([
            cx + rng.uniform(-0.026, 0.026, n),
            cy + sign * rng.uniform(0.043, 0.053, n),
            z_rim + rng.uniform(-0.012, 0.030, n),
        ]))
    nf = 400
    fly = np.column_stack([
        cx + rng.uniform(-0.07, 0.07, nf),
        cy + rng.uniform(-0.07, 0.07, nf),
        z_rim + rng.uniform(-0.025, 0.025, nf),
    ])
    return np.vstack([pts, block, *strips, fly])


def _rim_estimate(center: tuple[float, float], *, ok: bool = True, z_rim: float = 0.104) -> CylinderRimEstimate:
    return CylinderRimEstimate(
        ok=ok,
        reason="ok" if ok else "synthetic_failure",
        center_xy_m=(float(center[0]), float(center[1])),
        radius_m=0.0425,
        z_rim_m=float(z_rim),
        inlier_count=500,
        arc_span_deg=180.0,
        residual_mad_m=0.001,
        cavity_high_frac=0.0,
        cavity_fill_warn=False,
    )


def _manual_in_hand(points_tcp: np.ndarray) -> InHandObjectEstimate:
    pts = np.asarray(points_tcp, dtype=np.float32)
    center = np.median(pts, axis=0).astype(np.float64) if len(pts) else np.full(3, np.nan)
    return InHandObjectEstimate(
        present=True,
        reason="ok",
        n_pts=int(len(pts)),
        points_tcp_m=pts,
        center_tcp_m=center,
        protrusion_below_tcp_m=max(0.0, float(np.percentile(pts[:, 0], 95.0))) if len(pts) else 0.0,
        horiz_radius_m=0.02,
        clearance_m=0.02,
        center_cam_m=np.array([0.0, 0.0, 0.12], dtype=np.float64),
    )


def _tcp_camera_transform() -> np.ndarray:
    # camera x/y/z axes map to TCP y/z/x respectively; the camera sits 90 mm
    # behind TCP along tool x, so a 30 mm protruding object has ~120 mm depth.
    R = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [-0.090, 0.0, 0.0]
    return T


def _render_depth_from_tcp(points_tcp: np.ndarray, K: np.ndarray, shape: tuple[int, int],
                           T_cam2tcp: np.ndarray) -> np.ndarray:
    R = T_cam2tcp[:3, :3]
    t = T_cam2tcp[:3, 3]
    pts_cam = (np.asarray(points_tcp, dtype=np.float64) - t[None, :]) @ R
    z = pts_cam[:, 2]
    u = np.round(K[0, 0] * pts_cam[:, 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pts_cam[:, 1] / z + K[1, 2]).astype(int)
    h, w = shape
    depth = np.zeros((h, w), dtype=np.float32)
    valid = (z > 0.0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    for uu, vv, zz in zip(u[valid], v[valid], z[valid]):
        mm = float(1000.0 * zz)
        if depth[vv, uu] <= 0.0 or mm < float(depth[vv, uu]):
            depth[vv, uu] = mm
    return depth


def _block_grid(x_half: float = 0.012, y_half: float = 0.012, z_half: float = 0.007,
                x_center: float = 0.030) -> np.ndarray:
    xs = np.linspace(x_center - x_half, x_center + x_half, 9)
    ys = np.linspace(-y_half, y_half, 9)
    zs = np.linspace(-z_half, z_half, 5)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])


def _finger_points(jaw_gap_m: float) -> np.ndarray:
    half = 0.5 * float(jaw_gap_m)
    out = []
    for sign in (-1.0, 1.0):
        xs = np.linspace(0.0, 0.008, 5)
        ys = sign * np.linspace(half + 0.001, half + 0.015, 6)
        zs = np.linspace(-0.010, 0.010, 3)
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
        out.append(np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]))
    return np.vstack(out)


class TestContainerConfig(unittest.TestCase):
    def test_defaults_and_strict_rejections(self) -> None:
        cfg = parse_container_place_config(None)
        self.assertEqual((0.08, 0.24), cfg.in_hand_depth_range_m)
        self.assertEqual((15.0, 25.0), cfg.place_tilt_range_deg)
        self.assertEqual(2, cfg.max_refine_iters)
        self.assertAlmostEqual(0.003, cfg.converge_tol_m)
        bad_inputs = [
            {"unknown_key": 1},
            {"hover_above_rim_m": True},
            {"hover_above_rim_m": float("nan")},
            {"hover_above_rim_m": float("inf")},
            {"in_hand_depth_range_m": (0.24, 0.08)},
            {"place_tilt_range_deg": (30.0, 10.0)},
            {"place_tilt_range_deg": (-1.0, 20.0)},
            {"converge_tol_m": 0.010},
            {"max_refine_iters": 1.5},
        ]
        for raw in bad_inputs:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    parse_container_place_config(raw)

    def test_ast_no_layer_violating_imports(self) -> None:
        path = GRASP / "utils" / "container_place.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        forbidden = {
            "place_flow", "place_plan", "place_surface", "grasp_flow", "vlm_flow",
            "live_ui", "estop", "rt_backend", "safe_exit", "smooth_motion",
        }
        utils_imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[1] if alias.name.startswith("utils.") else alias.name.split(".")[0]
                    if alias.name.startswith("utils"):
                        utils_imports.add(root)
                    self.assertNotIn(root, forbidden)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[1] if mod.startswith("utils.") else mod.split(".")[0]
                if mod.startswith("utils") or node.level == 1:
                    utils_imports.add(root)
                self.assertNotIn(root, forbidden)
        self.assertEqual({"base_frame_grasp"}, utils_imports)


class TestCylinderRimFit(unittest.TestCase):
    def test_free_fit_with_background_and_noise(self) -> None:
        rng = _rng()
        pts, center, table_z, z_rim, radius = _synthetic_rim_scene(rng)
        cfg = parse_container_place_config(None)
        est = fit_cylinder_rim(pts, center, table_z, cfg, prior_height_m=z_rim - table_z)
        self.assertTrue(est.ok, est.reason)
        self.assertLess(math.hypot(est.center_xy_m[0] - center[0], est.center_xy_m[1] - center[1]), 0.003)
        self.assertLess(abs(est.radius_m - radius), 0.002)
        self.assertGreater(est.arc_span_deg, 350.0)
        self.assertFalse(est.cavity_fill_warn)

    def test_locked_radius_beats_free_under_occlusion_and_clutter(self) -> None:
        cfg = parse_container_place_config(None)
        for occ in (0.55, 0.65):
            with self.subTest(occlusion=occ):
                rng = np.random.default_rng(SEED + int(occ * 1000))
                pts, center, table_z, z_rim, radius = _synthetic_rim_scene(rng, occluded_frac=occ)
                pts = _add_block_finger_clutter(pts, center, z_rim, rng)
                free = fit_cylinder_rim(pts, center, table_z, cfg, prior_height_m=z_rim - table_z)
                locked = fit_rim_locked_radius(pts, center, radius, z_rim, cfg)
                self.assertTrue(locked.ok, locked.reason)
                err_locked = math.hypot(locked.center_xy_m[0] - center[0], locked.center_xy_m[1] - center[1])
                if free.ok:
                    err_free = math.hypot(free.center_xy_m[0] - center[0], free.center_xy_m[1] - center[1])
                else:
                    err_free = float("inf")
                self.assertLess(err_locked, err_free)
                self.assertLess(err_locked, 0.006)

    def test_hard_fit_gates(self) -> None:
        rng = _rng()
        cfg = parse_container_place_config(None)
        pts, center, table_z, z_rim, _radius = _synthetic_rim_scene(rng, occluded_frac=0.80)
        est = fit_cylinder_rim(pts, center, table_z, cfg, prior_height_m=z_rim - table_z)
        self.assertFalse(est.ok)
        self.assertIn(est.reason, {"arc_span_too_small", "insufficient_rim_inliers"})

        few = pts[:40]
        est_few = fit_cylinder_rim(few, center, table_z, cfg, prior_height_m=z_rim - table_z)
        self.assertFalse(est_few.ok)

        pts_noise, center, table_z, z_rim, _ = _synthetic_rim_scene(
            np.random.default_rng(SEED + 2), radial_split_m=0.009)
        est_noise = fit_cylinder_rim(pts_noise, center, table_z, cfg, prior_height_m=z_rim - table_z)
        self.assertFalse(est_noise.ok)
        self.assertEqual("residual_mad_too_large", est_noise.reason)

    def test_cavity_fill_is_warning_only(self) -> None:
        rng = _rng()
        pts, center, table_z, z_rim, _radius = _synthetic_rim_scene(rng, cavity_fill=True)
        cfg = parse_container_place_config(None)
        est = fit_cylinder_rim(pts, center, table_z, cfg, prior_height_m=z_rim - table_z)
        self.assertTrue(est.ok, est.reason)
        self.assertTrue(est.cavity_fill_warn)
        self.assertGreater(est.cavity_high_frac, cfg.cavity_warn_high_frac)


class TestInHandAndAlignment(unittest.TestCase):
    def test_finger_box_rejection_for_multiple_jaw_gaps(self) -> None:
        K = np.array([[300.0, 0.0, 180.0], [0.0, 300.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = _tcp_camera_transform()
        cfg = parse_container_place_config(None)
        for jaw_gap in (0.030, 0.050):
            with self.subTest(jaw_gap=jaw_gap):
                pts = np.vstack([_block_grid(), _finger_points(jaw_gap)])
                depth = _render_depth_from_tcp(pts, K, (120, 360), T)
                est = inspect_in_hand_object(depth, K, T, jaw_gap, cfg)
                self.assertTrue(est.present, est.reason)
                self.assertGreaterEqual(est.n_pts, cfg.min_in_hand_pts)
                self.assertGreater(est.points_tcp_m.size, 0)
                self.assertLessEqual(len(est.points_tcp_m), 2048)
                self.assertEqual(np.float32, est.points_tcp_m.dtype)
                self.assertLess(float(np.max(np.abs(est.points_tcp_m[:, 1]))), 0.5 * jaw_gap)
                self.assertAlmostEqual(0.030, float(est.center_tcp_m[0]), delta=0.008)
                self.assertGreater(est.protrusion_below_tcp_m, 0.025)

    def test_empty_gripper_and_object_too_wide(self) -> None:
        K = np.array([[300.0, 0.0, 180.0], [0.0, 300.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = _tcp_camera_transform()
        cfg = parse_container_place_config(None)
        depth_empty = _render_depth_from_tcp(_finger_points(0.04), K, (120, 360), T)
        empty = inspect_in_hand_object(depth_empty, K, T, 0.04, cfg)
        self.assertFalse(empty.present)
        self.assertEqual("object_missing_or_slipped", empty.reason)

        wide = _block_grid(x_half=0.008, y_half=0.042, z_half=0.004, x_center=0.020)
        depth_wide = _render_depth_from_tcp(wide, K, (120, 360), T)
        est = inspect_in_hand_object(depth_wide, K, T, 0.090, cfg, R_inner_m=0.0405)
        self.assertTrue(est.present)
        self.assertEqual("object_too_wide", est.reason)
        self.assertLess(est.clearance_m, cfg.min_radial_clearance_m)

    def _alignment_decision(self, dx: float, dy: float, iter_idx: int, *, rim_ok: bool = True):
        yaw = 0.4
        c, s = math.cos(yaw), math.sin(yaw)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        T[:3, 3] = [0.40, 0.20, 0.15]
        center_cam = np.array([0.012, -0.008, 0.120], dtype=np.float64)
        obj_base = T[:3, :3] @ center_cam + T[:3, 3]
        rim_center = (float(obj_base[0] + dx), float(obj_base[1] + dy))
        pts = np.tile(np.array([[0.02, 0.0, 0.0]], dtype=np.float32), (40, 1))
        obj = InHandObjectEstimate(
            present=True,
            reason="ok",
            n_pts=40,
            points_tcp_m=pts,
            center_tcp_m=np.array([0.02, 0.0, 0.0]),
            protrusion_below_tcp_m=0.02,
            horiz_radius_m=0.01,
            clearance_m=0.02,
            center_cam_m=center_cam,
        )
        rim = _rim_estimate(rim_center, ok=rim_ok)
        return compute_same_frame_alignment(obj, rim, T, parse_container_place_config(None), iter_idx=iter_idx)

    def test_alignment_all_state_branches(self) -> None:
        d = self._alignment_decision(0.0014, 0.0014, 0)
        self.assertEqual("converged", d.action)
        self.assertEqual(0, d.next_iter_idx)

        d = self._alignment_decision(0.0049, 0.0049, 0)  # 6.9 mm
        self.assertEqual("refine_once", d.action)
        self.assertEqual(1, d.next_iter_idx)

        d = self._alignment_decision(0.0049, 0.0049, 2)
        self.assertEqual("abort_no_release", d.action)
        self.assertEqual("refine_iters_exceeded", d.reason)

        d = self._alignment_decision(0.0127, 0.0127, 0)  # 18 mm
        self.assertEqual("refine_and_reverify", d.action)
        self.assertEqual(1, d.next_iter_idx)

        d = self._alignment_decision(0.0106, 0.0106, 1)  # 15 mm after one correction
        self.assertEqual("abort_no_release", d.action)
        self.assertEqual("reverify_large_offset_abort", d.reason)

        d = self._alignment_decision(0.025, 0.025, 0)
        self.assertEqual("abort_no_release", d.action)
        self.assertEqual("offset_exceeds_max_step", d.reason)

        d = self._alignment_decision(0.001, 0.001, 0, rim_ok=False)
        self.assertEqual("abort_no_release", d.action)
        self.assertTrue(d.reason.startswith("rim_unavailable:"))


class TestContainerDropPoses(unittest.TestCase):
    def _rim(self) -> CylinderRimEstimate:
        return _rim_estimate((0.360, -0.045), ok=True, z_rim=0.104)

    def test_dual_constraint_switch_and_hover_formula(self) -> None:
        cfg = parse_container_place_config(None)
        rim = self._rim()
        small = _block_grid(x_half=0.004, y_half=0.006, z_half=0.002, x_center=0.010)
        plan_small = build_container_drop_poses(rim, _manual_in_hand(small), 0.0, cfg, target_tilt_deg=20.0)
        self.assertTrue(plan_small.ok, plan_small.reason)
        gripper_bound = rim.z_rim_m + max(plan_small.tip_floor_drop_m, plan_small.palm_floor_drop_m) + cfg.min_tip_clear_m
        self.assertAlmostEqual(gripper_bound, plan_small.z_tcp_release_m, places=9)

        long_pts = _block_grid(x_half=0.025, y_half=0.006, z_half=0.002, x_center=0.035)
        plan_long = build_container_drop_poses(rim, _manual_in_hand(long_pts), 0.0, cfg, target_tilt_deg=20.0)
        self.assertTrue(plan_long.ok, plan_long.reason)
        block_bound = rim.z_rim_m + plan_long.block_drop_below_tcp_m + cfg.block_bottom_above_rim_m
        self.assertAlmostEqual(block_bound, plan_long.z_tcp_release_m, places=9)
        self.assertGreater(plan_long.z_tcp_release_m, gripper_bound)
        assert plan_long.T_hover is not None and plan_long.T_release is not None
        self.assertAlmostEqual(
            plan_long.T_release[2, 3] + cfg.hover_above_rim_m,
            plan_long.T_hover[2, 3],
            places=9,
        )

    def test_wide_block_25deg_exact_lowest_point(self) -> None:
        cfg = parse_container_place_config(None)
        rim = self._rim()
        xs = np.linspace(0.010, 0.020, 3)
        ys = np.linspace(-0.010, 0.010, 3)
        zs = np.linspace(-0.030, 0.030, 5)  # 60 mm width along tool z
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        plan = build_container_drop_poses(rim, _manual_in_hand(pts), 0.0, cfg, target_tilt_deg=25.0)
        self.assertTrue(plan.ok, plan.reason)
        expected = 0.020 * math.cos(math.radians(25.0)) + 0.030 * math.sin(math.radians(25.0))
        self.assertGreaterEqual(plan.block_drop_below_tcp_m, expected - 0.002)
        self.assertGreater(plan.z_tcp_release_m, rim.z_rim_m + 0.030)
        assert plan.T_release is not None
        R = plan.T_release[:3, :3]
        z_rel = (pts @ R.T)[:, 2]
        lowest_base_z = plan.z_tcp_release_m + float(np.percentile(z_rel, cfg.block_low_percentile))
        self.assertGreaterEqual(lowest_base_z, rim.z_rim_m + cfg.block_bottom_above_rim_m - 1e-9)
        self.assertAlmostEqual(0.0, float(R[2, 1]), places=12)  # tool_y remains horizontal (no roll)
        cos_tilt = float(R[:, 0] @ np.array([0.0, 0.0, -1.0]))
        self.assertAlmostEqual(25.0, math.degrees(math.acos(cos_tilt)), places=9)

    def test_tilt_bounds_and_ik_failure_fail_closed(self) -> None:
        cfg = parse_container_place_config(None)
        rim = self._rim()
        obj = _manual_in_hand(_block_grid())
        for bad_tilt in (14.9, 25.1):
            with self.subTest(bad_tilt=bad_tilt):
                with self.assertRaises(ValueError):
                    build_container_drop_poses(rim, obj, 0.0, cfg, target_tilt_deg=bad_tilt)

        seed = np.zeros(6, dtype=np.float64)

        def good_ik(_T: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
            return np.asarray(q_seed, dtype=np.float64) + 0.01

        plan = build_container_drop_poses(rim, obj, 0.0, cfg, ik_check=good_ik, q_seed=seed)
        self.assertTrue(plan.ok, plan.reason)
        self.assertIsNotNone(plan.q_hover)
        self.assertIsNotNone(plan.q_release)
        self.assertIsNotNone(plan.q_exit)

        def bad_ik(_T: np.ndarray, _q_seed: np.ndarray):
            return None

        bad = build_container_drop_poses(rim, obj, 0.0, cfg, ik_check=bad_ik, q_seed=seed)
        self.assertFalse(bad.ok)
        self.assertEqual("ik_hover_unreachable", bad.reason)
        self.assertIsNone(bad.T_release)

    def test_offline_script_selftest_exit_zero(self) -> None:
        script = GRASP / "scripts" / "analysis" / "container_rim_offline_check.py"
        res = subprocess.run(
            [sys.executable, str(script), "--selftest"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(0, res.returncode, res.stdout)
        self.assertIn("PASS", res.stdout)


if __name__ == "__main__":
    unittest.main()
