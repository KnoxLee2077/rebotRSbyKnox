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


def _make_realistic_hand_eye() -> np.ndarray:
    """Wrist camera ~13 cm behind TCP looking forward along +X_tcp."""
    # Camera +Z_cam -> +X_tcp; +X_cam -> -Y_tcp; +Y_cam -> -Z_tcp
    R_cam2tcp = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_cam2tcp
    T[:3, 3] = np.array([-0.130, 0.000, 0.000], dtype=np.float64)
    return T


def _render_container_depth_mm(
    T_tcp2base: np.ndarray,
    T_hand_eye: np.ndarray,
    K: np.ndarray,
    rim_center_xy: tuple[float, float],
    *,
    radius_m: float = 0.043,
    z_rim_m: float = 0.098,
    include_rim: bool = True,
    block_tcp_points: Optional[np.ndarray] = None,
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    """Render a synthetic pinhole depth image (mm) containing block + rim wall."""
    T_cam2base = np.asarray(T_tcp2base, dtype=np.float64) @ np.asarray(T_hand_eye, dtype=np.float64)
    T_base2cam = np.linalg.inv(T_cam2base)
    T_tcp2cam = np.linalg.inv(np.asarray(T_hand_eye, dtype=np.float64))

    pts_cam_chunks: list[np.ndarray] = []
    if block_tcp_points is not None and len(block_tcp_points) > 0:
        b_cam = (np.asarray(block_tcp_points, dtype=np.float64) @ T_tcp2cam[:3, :3].T) + T_tcp2cam[:3, 3]
        pts_cam_chunks.append(b_cam)

    if include_rim:
        ang = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
        zs = np.linspace(z_rim_m - 0.022, z_rim_m, 12)
        aa, zz = np.meshgrid(ang, zs, indexing="ij")
        rx = float(rim_center_xy[0]) + float(radius_m) * np.cos(aa.ravel())
        ry = float(rim_center_xy[1]) + float(radius_m) * np.sin(aa.ravel())
        rim_base = np.column_stack([rx, ry, zz.ravel()])
        r_cam = (rim_base @ T_base2cam[:3, :3].T) + T_base2cam[:3, 3]
        pts_cam_chunks.append(r_cam)

    depth_m = np.full((height, width), np.inf, dtype=np.float64)
    if not pts_cam_chunks:
        return np.zeros((height, width), dtype=np.uint16)

    pts_cam = np.vstack(pts_cam_chunks)
    z = pts_cam[:, 2]
    front = z > 0.05
    pts_cam = pts_cam[front]
    z = z[front]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = np.rint(pts_cam[:, 0] * fx / z + cx).astype(np.int32)
    v = np.rint(pts_cam[:, 1] * fy / z + cy).astype(np.int32)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            uu = u + du
            vv = v + dv
            ok = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            np.minimum.at(depth_m, (vv[ok], uu[ok]), z[ok])

    out = np.zeros((height, width), dtype=np.uint16)
    finite = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 2.0)
    out[finite] = np.rint(depth_m[finite] * 1000.0).astype(np.uint16)
    return out


class _FakeContainerController:
    def __init__(self, q_init: Optional[np.ndarray] = None) -> None:
        self._running = True
        self._n = 6
        self._q_target = (
            np.zeros(6, dtype=np.float64)
            if q_init is None
            else np.asarray(q_init, dtype=np.float64).copy()
        )
        self.move_to_traj_calls: list[tuple] = []

    def move_to_traj(self, *args, **kwargs) -> bool:
        self.move_to_traj_calls.append((args, kwargs))
        return True


class _FakeContainerDriver:
    def __init__(self, T_tcp: np.ndarray, *, grip_rad: float = 1.8) -> None:
        self.T_tcp = np.asarray(T_tcp, dtype=np.float64).copy()
        self.grip_rad = float(grip_rad)
        self.open_count = 0
        self.trace_events: list[tuple[str, dict]] = []

    def get_tcp_pose(self) -> np.ndarray:
        return self.T_tcp.copy()

    def get_gripper_position(self) -> float:
        return self.grip_rad

    def open_gripper(self) -> None:
        self.open_count += 1

    def record_trace(self, tag: str, **fields) -> None:
        self.trace_events.append((tag, fields))


class _FakeContainerCam:
    def __init__(self, depth_fn) -> None:
        self._depth_fn = depth_fn
        self.calls: list[int] = []

    def get_latest_frame(self):
        idx = len(self.calls)
        self.calls.append(idx)
        depth = self._depth_fn(idx)
        color = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
        return color, depth

    def get_frame(self):
        return self.get_latest_frame()


class TestContainerPlacePhase2Wiring(unittest.TestCase):
    def setUp(self) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        self.nullcontext = nullcontext
        self.SimpleNamespace = SimpleNamespace
        self.K = np.array(
            [[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.T_he = _make_realistic_hand_eye()
        self.ready_cfg = {
            "x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0,
        }
        self.grasp_cfg = {"table_z_m": 0.0, "max_reach_m": 0.65, "pregrasp_offset_m": 0.08}
        self.cfg = {
            "robot": {
                "max_joint_vel": [0.9, 0.9, 0.9, 1.5, 1.5, 1.5],
                "max_joint_jerk": [3.0, 3.0, 3.0, 6.0, 6.0, 6.0],
                "gripper": {"rs": {"angle_open": 5.408}},
            }
        }

    def _make_runtime(
        self,
        *,
        rim_xy_fn,
        block_present: bool = True,
        block_x_center: float = 0.022,
        rim_present_fn=None,
        container_enabled: bool = True,
        ready_depth_mm: Optional[np.ndarray] = None,
        ready_T_cam2base: Optional[np.ndarray] = None,
    ):
        from utils.place_flow import PlaceSessionState
        from utils.place_plan import DropZone, PlaceConfig, PlaceGraspContext

        zone = DropZone(
            name="pen_holder",
            xy_base_m=(0.36, -0.18),
            tray_wall_m=0.098,
            tray_bottom_m=0.005,
            exclude_radius_m=0.065,
            grid_shape=(1, 1),
            slot_spacing_m=0.0,
            kind="cylinder_container",
            container_radius_m=0.043,
            container_height_m=0.098,
        )
        pcfg = PlaceConfig(
            enabled=True,
            mode="static",
            default_zone="pen_holder",
            zones={"pen_holder": zone},
            container_enabled=container_enabled,
            container=parse_container_place_config(None),
        )
        state = PlaceSessionState(pcfg, forced_zone="pen_holder")

        T_init = np.eye(4, dtype=np.float64)
        T_init[:3, 3] = np.array([0.28, -0.05, 0.12], dtype=np.float64)
        ctrl = _FakeContainerController()
        drv = _FakeContainerDriver(T_init, grip_rad=1.8)

        blk = (
            _block_grid(x_half=0.012, y_half=0.006, z_half=0.012, x_center=block_x_center)
            if block_present else None
        )
        ptp_labels: list[tuple[str, np.ndarray]] = []
        blended_labels: list[str] = []
        ready_returns: list[bool] = []

        def depth_fn(idx: int) -> np.ndarray:
            inc_rim = True if rim_present_fn is None else bool(rim_present_fn(idx))
            return _render_container_depth_mm(
                drv.T_tcp,
                self.T_he,
                self.K,
                rim_xy_fn(idx),
                radius_m=0.043,
                z_rim_m=0.098,
                include_rim=inc_rim,
                block_tcp_points=blk,
            )

        cam = _FakeContainerCam(depth_fn)

        def fake_blended(_c, _d, T_target, *, log_prefix="", **_kw):
            blended_labels.append(str(log_prefix))
            drv.T_tcp = np.asarray(T_target, dtype=np.float64).copy()
            return 0.08

        def fake_ptp(_c, _d, T_target, *, label="", **_kw):
            T_arr = np.asarray(T_target, dtype=np.float64).copy()
            ptp_labels.append((str(label), T_arr))
            drv.T_tcp = T_arr
            return True

        def fake_move_ready_g(_c, _d, _rcfg, *_args, **_kw):
            ready_returns.append(True)
            T_r = np.eye(4, dtype=np.float64)
            T_r[:3, 3] = np.array([0.25, 0.0, 0.35], dtype=np.float64)
            drv.T_tcp = T_r

        ops = self.SimpleNamespace(
            estop_ctx=lambda _label: self.nullcontext(),
            blended_lift_to_pose=fake_blended,
            pregrasp_ptp=fake_ptp,
            wait_settle=lambda _s: None,
            wait_arm_still=lambda *_a, **_k: None,
            wait_motion=lambda *_a, **_k: None,
            read_arm_joint_positions=lambda c: c._q_target.copy(),
            move_ready_g=fake_move_ready_g,
            ik_check=lambda _T, q: np.asarray(q, dtype=np.float64) + 0.01,
        )
        ctx = PlaceGraspContext(
            grasp_tilt_deg=20.0,
            jaw_width_m=0.030,
            object_length_m=0.055,
            live_table_z_m=0.0,
            ready_depth_mm=ready_depth_mm,
            ready_T_cam2base=ready_T_cam2base,
        )
        return state, ctrl, drv, cam, ops, ctx, ptp_labels, blended_labels, ready_returns

    def test_zone_schema_roundtrip_and_default_yaml(self) -> None:
        import tempfile
        import yaml
        from utils.place_plan import _parse_zone, load_taught_zones, parse_place_config, save_taught_zone
        from utils.place_surface import DropZone

        z_tray = _parse_zone("legacy", {"xy_base_m": [0.35, -0.20]})
        self.assertEqual("tray", z_tray.kind)
        self.assertIsNone(z_tray.container_radius_m)

        with self.assertRaises(ValueError):
            _parse_zone("bad", {"xy_base_m": [0.35, -0.20], "kind": "bucket"})
        with self.assertRaises(ValueError):
            _parse_zone("bad_r", {"xy_base_m": [0.35, -0.20], "kind": "cylinder_container", "container_radius_m": 0.9})

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "place_zones.json"
            # Legacy JSON without "kind" remains readable.
            p.write_text(
                '{"schema": "rebotrs-place-zones-1", "zones": {"right_tray": {"xy_base_m": [0.35, -0.22]}}}',
                encoding="utf-8",
            )
            legacy_loaded = load_taught_zones(p)
            self.assertEqual("tray", legacy_loaded["right_tray"].kind)

            pen = DropZone(
                name="pen_holder",
                xy_base_m=(0.37, -0.17),
                tray_wall_m=0.098,
                kind="cylinder_container",
                container_radius_m=0.043,
                container_height_m=0.098,
                surface_z_m=0.002,
            )
            save_taught_zone(p, pen)
            reloaded = load_taught_zones(p)
            self.assertEqual("cylinder_container", reloaded["pen_holder"].kind)
            self.assertAlmostEqual(0.043, float(reloaded["pen_holder"].container_radius_m), places=9)
            self.assertAlmostEqual(0.098, float(reloaded["pen_holder"].container_height_m), places=9)
            self.assertAlmostEqual(0.002, float(reloaded["pen_holder"].surface_z_m), places=9)

        raw_default = yaml.safe_load((GRASP / "config" / "default.yaml").read_text(encoding="utf-8"))
        pcfg = parse_place_config(raw_default, project_root=GRASP)
        self.assertFalse(pcfg.container_enabled)
        self.assertEqual("right_tray", pcfg.default_zone)
        self.assertIn("pen_holder", pcfg.zones)
        self.assertEqual("cylinder_container", pcfg.zones["pen_holder"].kind)
        self.assertAlmostEqual(0.043, float(pcfg.zones["pen_holder"].container_radius_m), places=9)

    def test_cli_and_startup_fail_closed_gates(self) -> None:
        import io
        import yaml
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from scripts import main as main_mod
        from utils import cpp_backend as _cppb
        from utils.live_ui import prepare_live_startup

        orig_planner = _cppb.active_planner_backend()
        orig_rt = _cppb.active_rt_backend()

        args = main_mod.parse_args(["--place-container"])
        self.assertTrue(args.place_container)
        self.assertTrue(args.place)
        self.assertEqual("pen_holder", args.place_zone)

        for conflict in ("--stop", "--teach", "--no-estop"):
            with self.subTest(conflict=conflict):
                with self.assertRaises(SystemExit) as ctx_err:
                    main_mod.parse_args(["--place-container", conflict])
                self.assertEqual(2, ctx_err.exception.code)

        raw_default = yaml.safe_load((GRASP / "config" / "default.yaml").read_text(encoding="utf-8"))
        cam_calls: list[bool] = []

        def make_fake_ops():
            return SimpleNamespace(
                project_root=GRASP,
                parse_teach_joints=lambda _s: [False] * 6,
                load_config=lambda _p: yaml.safe_load(yaml.safe_dump(raw_default)),
                set_cpp_vision_enabled=lambda _v: None,
                vision_cpp=lambda: None,
                parse_j1lead_config=lambda _g: None,
                set_j1lead_config=lambda _c: None,
                parse_side_reobserve_cfg=lambda _r, _m: {"side_mode": "reobserve"},
                ensure_rebot_sdk_in_syspath=lambda _r: None,
                check_workspace_startup=lambda _c: None,
                make_camera=lambda _c: (cam_calls.append(True) or object()),
            )

        try:
            bad_args = main_mod.parse_args(["--place-container", "--place-zone", "right_tray"])
            buf = io.StringIO()
            with redirect_stdout(buf):
                res_bad = prepare_live_startup(bad_args, ops=make_fake_ops(), validate_side_gates_fn=lambda _a, _c: 0)
            self.assertIsNone(res_bad)
            self.assertEqual([], cam_calls)
            self.assertIn("cylinder_container", buf.getvalue())

            ok_args = main_mod.parse_args(["--place-container"])
            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                res_ok = prepare_live_startup(ok_args, ops=make_fake_ops(), validate_side_gates_fn=lambda _a, _c: 0)
            self.assertIsNotNone(res_ok)
            self.assertTrue(res_ok["place_cfg"].container_enabled)
            self.assertIn("[Place][Container] enabled", buf_ok.getvalue())
        finally:
            _cppb.set_planner_backend(orig_planner)
            _cppb.set_rt_backend(orig_rt)

    def test_e2e_container_converged_and_ready_stage0(self) -> None:
        from utils.place_flow import execute_place_sequence

        # Verify TCP +x gate excludes hover-distance rim points inside z_cam < 0.24 m.
        cfg0 = parse_container_place_config(None)
        T_rim_hover = build_container_drop_poses(
            _rim_estimate((0.370, -0.175), z_rim=0.098),
            _manual_in_hand(_block_grid()),
            0.0,
            cfg0,
            target_tilt_deg=20.0,
        ).T_hover
        assert T_rim_hover is not None
        rim_only_depth = _render_container_depth_mm(
            T_rim_hover, self.T_he, self.K, (0.370, -0.175),
            radius_m=0.043, z_rim_m=0.098, include_rim=True, block_tcp_points=None,
        )
        est_empty = inspect_in_hand_object(rim_only_depth, self.K, self.T_he, 0.030, cfg0, R_inner_m=0.041)
        self.assertFalse(est_empty.present)
        self.assertEqual("object_missing_or_slipped", est_empty.reason)

        # Project a real cup rim at (0.370, -0.175) — 11 mm from rough zone prior —
        # into the ready depth image so Stage 0 updates T_hover before moving.
        T_ready_cam2base = np.eye(4, dtype=np.float64)
        T_ready_cam2base[:3, :3] = np.array(
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            dtype=np.float64,
        )
        T_ready_cam2base[:3, 3] = np.array([0.370, -0.175, 0.420], dtype=np.float64)
        T_ready_tcp = T_ready_cam2base @ np.linalg.inv(self.T_he)
        ready_depth = _render_container_depth_mm(
            T_ready_tcp, self.T_he, self.K, (0.370, -0.175),
            radius_m=0.043, z_rim_m=0.098, include_rim=True, block_tcp_points=None,
        )

        state, ctrl, drv, cam, ops, ctx, ptp_labels, blended_labels, _ = self._make_runtime(
            rim_xy_fn=lambda _i: (0.370, -0.175),
            block_x_center=0.012,
            ready_depth_mm=ready_depth,
            ready_T_cam2base=T_ready_cam2base,
        )
        logs: list[str] = []
        res = execute_place_sequence(
            ctrl, drv, self.ready_cfg, self.cfg, self.grasp_cfg, state, "wood block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops,
            wrist_cam=cam, K=self.K, T_hand_eye=self.T_he,
            wrist_image_shape=(480, 640), grasp_context=ctx, log=logs.append,
        )
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["container"])
        self.assertTrue(any("ready 帧定位成功 center=(+0.370,-0.175)m" in m for m in logs), logs)
        self.assertEqual(1, drv.open_count)
        self.assertEqual(1, state.slot_counts["pen_holder"])
        self.assertEqual([], ctrl.move_to_traj_calls)
        self.assertEqual(1, len(cam.calls))
        self.assertEqual(["place-container-descend:pen_holder", "place-container-exit:pen_holder"],
                         [lbl for lbl, _ in ptp_labels])
        self.assertEqual(2, len(blended_labels))

    def test_e2e_container_refine_once_and_reverify(self) -> None:
        from utils.place_flow import execute_place_sequence

        # Case A: ~6 mm offset -> refine_once -> 1 refine move, 1 camera frame, then descend & open
        state_a, ctrl_a, drv_a, cam_a, ops_a, ctx_a, ptp_a, _, _ = self._make_runtime(
            rim_xy_fn=lambda _i: (0.366, -0.180),
            block_x_center=0.012,
        )
        res_a = execute_place_sequence(
            ctrl_a, drv_a, self.ready_cfg, self.cfg, self.grasp_cfg, state_a, "wood block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops_a,
            wrist_cam=cam_a, K=self.K, T_hand_eye=self.T_he,
            wrist_image_shape=(480, 640), grasp_context=ctx_a, log=lambda _s: None,
        )
        self.assertTrue(res_a["ok"], res_a)
        self.assertEqual(1, drv_a.open_count)
        self.assertEqual(1, len(cam_a.calls))
        self.assertEqual(
            ["place-container-refine:pen_holder", "place-container-descend:pen_holder", "place-container-exit:pen_holder"],
            [lbl for lbl, _ in ptp_a],
        )

        # Case B: ~15 mm offset -> refine_and_reverify -> 2nd frame converged -> descend & open
        state_b, ctrl_b, drv_b, cam_b, ops_b, ctx_b, ptp_b, _, _ = self._make_runtime(
            rim_xy_fn=lambda _i: (0.382, -0.175),
        )
        res_b = execute_place_sequence(
            ctrl_b, drv_b, self.ready_cfg, self.cfg, self.grasp_cfg, state_b, "wood block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops_b,
            wrist_cam=cam_b, K=self.K, T_hand_eye=self.T_he,
            wrist_image_shape=(480, 640), grasp_context=ctx_b, log=lambda _s: None,
        )
        self.assertTrue(res_b["ok"], res_b)
        self.assertEqual(1, drv_b.open_count)
        self.assertEqual(2, len(cam_b.calls))
        self.assertEqual(
            ["place-container-refine:pen_holder", "place-container-descend:pen_holder", "place-container-exit:pen_holder"],
            [lbl for lbl, _ in ptp_b],
        )

    def test_e2e_container_safety_aborts_never_open_gripper(self) -> None:
        from utils.container_place import inspect_in_hand_object
        from utils.place_flow import execute_place_sequence

        # 0) 95th percentile resists isolated edge/flying depth pixels while
        #    still flagging genuinely wide objects.
        cfg0 = parse_container_place_config(None)
        T_tcp_cam = _tcp_camera_transform()
        blk_pts = _block_grid(x_half=0.012, y_half=0.010, z_half=0.012, x_center=0.025)
        outlier = np.array([[0.025, 0.044, 0.000], [0.025, -0.044, 0.000]], dtype=np.float64)
        depth_out = _render_depth_from_tcp(np.vstack([blk_pts, outlier]), np.array(
            [[300.0, 0.0, 180.0], [0.0, 300.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64
        ), (120, 360), T_tcp_cam)
        est_out = inspect_in_hand_object(
            depth_out,
            np.array([[300.0, 0.0, 180.0], [0.0, 300.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            T_tcp_cam, 0.030, cfg0, R_inner_m=0.041,
        )
        self.assertTrue(est_out.present)
        self.assertEqual("ok", est_out.reason)

        # 1) Soft visual gates: missing block, occluded rim, and reverify drift ->
        #    warn & safely fall back to nominal/prior poses and still drop cleanly.
        logs1: list[str] = []
        state1, ctrl1, drv1, cam1, ops1, ctx1, _, _, _ = self._make_runtime(
            rim_xy_fn=lambda _i: (0.360, -0.180), block_present=False,
        )
        res1 = execute_place_sequence(
            ctrl1, drv1, self.ready_cfg, self.cfg, self.grasp_cfg, state1, "wood block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops1,
            wrist_cam=cam1, K=self.K, T_hand_eye=self.T_he, grasp_context=ctx1, log=logs1.append,
        )
        self.assertTrue(res1["ok"], res1)
        self.assertEqual(1, drv1.open_count)
        self.assertTrue(any("近口视觉软门禁(object_missing_or_slipped)放行" in m for m in logs1), logs1)

        logs2: list[str] = []
        state2, ctrl2, drv2, cam2, ops2, ctx2, _, _, _ = self._make_runtime(
            rim_xy_fn=lambda _i: (0.360, -0.180), rim_present_fn=lambda _i: False,
        )
        res2 = execute_place_sequence(
            ctrl2, drv2, self.ready_cfg, self.cfg, self.grasp_cfg, state2, "wood block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops2,
            wrist_cam=cam2, K=self.K, T_hand_eye=self.T_he, grasp_context=ctx2, log=logs2.append,
        )
        self.assertTrue(res2["ok"], res2)
        self.assertEqual(1, drv2.open_count)
        self.assertTrue(any("近口视觉软门禁(rim_unavailable" in m for m in logs2), logs2)

        logs3: list[str] = []
        state3, ctrl3, drv3, cam3, ops3, ctx3, _, _, _ = self._make_runtime(
            rim_xy_fn=lambda idx: (0.382, -0.175) if idx == 0 else (0.402, -0.175),
        )
        res3 = execute_place_sequence(
            ctrl3, drv3, self.ready_cfg, self.cfg, self.grasp_cfg, state3, "wood block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops3,
            wrist_cam=cam3, K=self.K, T_hand_eye=self.T_he, grasp_context=ctx3, log=logs3.append,
        )
        self.assertTrue(res3["ok"], res3)
        self.assertEqual(1, drv3.open_count)
        self.assertTrue(any("近口视觉软门禁(reverify_large_offset_abort)放行" in m for m in logs3), logs3)

        # 2) Hard safety aborts still refuse to open gripper:
        #    a) Target zone is cylinder_container but container_enabled=False -> fail-closed
        state4, ctrl4, drv4, cam4, ops4, ctx4, _, _, _ = self._make_runtime(
            rim_xy_fn=lambda _i: (0.360, -0.180), container_enabled=False,
        )
        res4 = execute_place_sequence(
            ctrl4, drv4, self.ready_cfg, self.cfg, self.grasp_cfg, state4, "wood block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops4,
            wrist_cam=cam4, K=self.K, T_hand_eye=self.T_he, grasp_context=ctx4, log=lambda _s: None,
        )
        self.assertFalse(res4["ok"])
        self.assertEqual("container_mode_disabled", res4["reason"])
        self.assertEqual(0, drv4.open_count)

        #    b) Descend PTP failure -> never open gripper in mid-air
        state5, ctrl5, drv5, cam5, ops5, ctx5, _, _, ret5 = self._make_runtime(
            rim_xy_fn=lambda _i: (0.360, -0.180), block_x_center=0.012,
        )
        orig_ptp = ops5.pregrasp_ptp

        def fail_descend_ptp(_c, _d, T_target, *, label="", **kw):
            if "descend" in label:
                return False
            return orig_ptp(_c, _d, T_target, label=label, **kw)

        ops5.pregrasp_ptp = fail_descend_ptp
        res5 = execute_place_sequence(
            ctrl5, drv5, self.ready_cfg, self.cfg, self.grasp_cfg, state5, "wood block",
            holding_at_grasp=True, table_z_m=0.0, ops=ops5,
            wrist_cam=cam5, K=self.K, T_hand_eye=self.T_he, grasp_context=ctx5, log=lambda _s: None,
        )
        self.assertFalse(res5["ok"])
        self.assertEqual("place_descend_failed", res5["reason"])
        self.assertEqual(0, drv5.open_count)
        self.assertTrue(res5["returned_ready"])
        self.assertEqual([True], ret5)

    def test_p_key_teach_preserves_container_metadata_without_tray_depth(self) -> None:
        import tempfile
        from unittest.mock import patch
        from utils.place_flow import PlaceSessionState, teach_drop_zone_key_p
        from utils.place_plan import DropZone, PlaceConfig, load_taught_zones

        with tempfile.TemporaryDirectory() as tmp:
            zones_file = Path(tmp) / "place_zones.json"
            pen = DropZone(
                name="pen_holder",
                xy_base_m=(0.35, -0.19),
                tray_wall_m=0.098,
                grid_shape=(1, 1),
                slot_spacing_m=0.0,
                surface_z_m=0.004,
                kind="cylinder_container",
                container_radius_m=0.043,
                container_height_m=0.098,
            )
            pcfg = PlaceConfig(
                enabled=True,
                zones_file=str(zones_file),
                default_zone="pen_holder",
                zones={"pen_holder": pen},
                container_enabled=True,
            )
            state = PlaceSessionState(pcfg, forced_zone="pen_holder")

            T_taught = np.eye(4, dtype=np.float64)
            T_taught[:3, 3] = np.array([0.38, -0.16, 0.25], dtype=np.float64)
            drv = _FakeContainerDriver(T_taught)
            ctrl = _FakeContainerController()
            fake_cv2 = self.SimpleNamespace(
                FONT_HERSHEY_SIMPLEX=0,
                INTER_AREA=0,
                putText=lambda *_a, **_k: None,
                resize=lambda img, *_a, **_k: img,
                imshow=lambda *_a, **_k: None,
                waitKey=lambda _ms: 13,
            )
            ops = self.SimpleNamespace(
                cv2=fake_cv2,
                estop_ctx=lambda _s: self.nullcontext(),
                move_ready_g=lambda *_a, **_k: None,
                stiffen_j1_and_update_ready=lambda *_a, **_k: (None, True),
                mount_free_j1=lambda *_a, **_k: (None, None, 0.0),
            )
            with patch(
                "utils.place_flow.analyze_place_depth",
                side_effect=AssertionError("flat-tray analyze_place_depth must not run for cylinder_container"),
            ):
                res = teach_drop_zone_key_p(
                    state,
                    wrist_cam=_FakeContainerCam(lambda _i: np.zeros((480, 640), dtype=np.uint16)),
                    controller=ctrl,
                    grasp_driver=drv,
                    cfg=self.cfg,
                    ready_cfg=self.ready_cfg,
                    grasp_cfg=self.grasp_cfg,
                    need_ready=False,
                    j1_soft_active=False,
                    j1_teach_session=None,
                    q_ready_orig=None,
                    ready_override_data=None,
                    project_root=Path(tmp),
                    ops=ops,
                    K=self.K,
                    T_hand_eye=self.T_he,
                    log=lambda _s: None,
                )
            self.assertTrue(res["saved"])
            self.assertEqual("pen_holder", res["zone"])
            loaded = load_taught_zones(zones_file)["pen_holder"]
            self.assertEqual("cylinder_container", loaded.kind)
            self.assertAlmostEqual(0.38, loaded.xy_base_m[0], places=6)
            self.assertAlmostEqual(-0.16, loaded.xy_base_m[1], places=6)
            self.assertAlmostEqual(0.043, float(loaded.container_radius_m), places=9)
            self.assertAlmostEqual(0.098, float(loaded.container_height_m), places=9)
            self.assertAlmostEqual(0.004, float(loaded.surface_z_m), places=9)


class TestPlaceTeachAndReplay(unittest.TestCase):
    def setUp(self) -> None:
        from contextlib import nullcontext
        from types import SimpleNamespace

        self.nullcontext = nullcontext
        self.SimpleNamespace = SimpleNamespace
        self.K = np.array(
            [[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.T_he = _make_realistic_hand_eye()
        self.ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        self.grasp_cfg = {"table_z_m": 0.0, "max_reach_m": 0.65}
        self.cfg = {
            "robot": {
                "max_joint_vel": [0.9, 0.9, 0.9, 1.5, 1.5, 1.5],
                "max_joint_jerk": [3.0, 3.0, 3.0, 6.0, 6.0, 6.0],
                "motion_smoothing": {"stop_decel_s": 0.15},
            },
            "estop": {"monitor": {"track_err_deg": 12.0, "track_hold_s": 0.25}},
        }

    def test_resample_taught_joint_trajectory_fast_smooth_and_pinned(self) -> None:
        from utils.place_flow import resample_taught_joint_trajectory

        q0 = np.array([0.0, 0.8, 1.2, -1.0, 0.0, 0.0], dtype=np.float64)
        q1 = np.array([0.4, 1.1, 1.5, -1.2, 0.1, -0.2], dtype=np.float64)
        # Include idle hesitation duplicates + noisy slow points -> should compress cleanly
        raw = [q0] * 5 + [q0 + 0.3 * (q1 - q0)] * 4 + [q0 + 0.7 * (q1 - q0), q1, q1]
        mjv = [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]
        Q = resample_taught_joint_trajectory(raw, max_joint_vel=mjv, vel_scale=1.45, dt=0.01)
        self.assertGreaterEqual(len(Q), 20)
        self.assertTrue(np.allclose(q0, Q[0], atol=1e-12))
        self.assertTrue(np.allclose(q1, Q[-1], atol=1e-12))
        v = np.max(np.abs(np.diff(Q, axis=0)) / 0.01, axis=0)
        v_lim = np.asarray(mjv) * 1.45
        self.assertTrue(np.all(v <= v_lim + 0.05), f"peak v={v} exceeded {v_lim}")

    def test_resample_taught_rdp_c2_spline_denoises_hand_tremor(self) -> None:
        from utils.place_flow import resample_taught_joint_trajectory

        rng = np.random.default_rng(2026)
        n = 120
        t = np.linspace(0.0, 1.0, n)
        q0 = np.array([0.0, 0.7, 1.1, -0.9, 0.1, 0.0], dtype=np.float64)
        q1 = np.array([0.5, 1.0, 1.4, -1.1, -0.2, 0.3], dtype=np.float64)
        clean = q0[None, :] + (q1 - q0)[None, :] * t[:, None]
        clean[:, 1] += 0.12 * np.sin(np.pi * t)
        clean[:, 2] -= 0.10 * np.sin(np.pi * t)
        # Inject realistic +/- 2 mmrad hand tremor on interior points
        noisy = clean.copy()
        noisy[1:-1] += rng.normal(0.0, 0.0025, size=(n - 2, 6))

        mjv = [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]
        Q = resample_taught_joint_trajectory(
            noisy, max_joint_vel=mjv, vel_scale=1.45, dt=0.01, rdp_eps_rad=0.006,
        )
        self.assertTrue(np.allclose(q0, Q[0], atol=1e-12))
        self.assertTrue(np.allclose(q1, Q[-1], atol=1e-12))
        v = np.max(np.abs(np.diff(Q, axis=0)) / 0.01, axis=0)
        v_lim = np.asarray(mjv) * 1.45
        self.assertTrue(np.all(v <= v_lim + 1e-6), f"peak v={v} exceeded {v_lim}")
        # Smooth C2 spline should have dramatically lower second-difference jitter than raw noisy path
        raw_d2 = float(np.max(np.abs(np.diff(noisy, n=2, axis=0))))
        out_d2 = float(np.max(np.abs(np.diff(Q, n=2, axis=0))))
        self.assertLess(out_d2, 0.25 * raw_d2)

        # Zero-motion edge case
        Q_zero = resample_taught_joint_trajectory([q0, q0], max_joint_vel=mjv, dt=0.01)
        self.assertTrue(np.allclose(Q_zero, q0[None, :], atol=1e-12))

    def test_place_teach_cli_gates_and_grasp_returns_ready(self) -> None:
        import io
        import yaml
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from scripts import main as main_mod
        from utils import cpp_backend as _cppb
        from utils.live_ui import prepare_live_startup
        from utils.vlm_flow import LiveSessionState, handle_grasp_trigger

        orig_p, orig_rt = _cppb.active_planner_backend(), _cppb.active_rt_backend()
        args = main_mod.parse_args(["--place-teach", "--dataset-log", "--place-container"])
        self.assertTrue(args.place_teach)
        self.assertTrue(args.dataset_log)
        for bad in ("--stop", "--teach", "--dry-run", "--no-estop"):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit) as cm:
                    main_mod.parse_args(["--place-teach", bad])
                self.assertEqual(2, cm.exception.code)

        raw_default = yaml.safe_load((GRASP / "config" / "default.yaml").read_text(encoding="utf-8"))
        try:
            fake_ops = self.SimpleNamespace(
                project_root=GRASP,
                parse_teach_joints=lambda _s: [False] * 6,
                load_config=lambda _p: yaml.safe_load(yaml.safe_dump(raw_default)),
                set_cpp_vision_enabled=lambda _v: None,
                vision_cpp=lambda: None,
                parse_j1lead_config=lambda _g: None,
                set_j1lead_config=lambda _c: None,
                parse_side_reobserve_cfg=lambda _r, _m: {"side_mode": "reobserve"},
                ensure_rebot_sdk_in_syspath=lambda _r: None,
                check_workspace_startup=lambda _c: None,
                make_camera=lambda _c: object(),
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                res_ok = prepare_live_startup(
                    main_mod.parse_args(["--place-teach"]),
                    ops=fake_ops,
                    validate_side_gates_fn=lambda _a, _c: 0,
                )
            self.assertIsNotNone(res_ok)
            self.assertIn("--place-teach enabled", buf.getvalue())
        finally:
            _cppb.set_planner_backend(orig_p)
            _cppb.set_rt_backend(orig_rt)

        # In --place-teach mode, G key returns to ready holding the block and never calls execute_place_sequence
        state = LiveSessionState()
        calls: list[dict] = []

        def fake_run_round(**kw):
            calls.append(kw)
            return {"grasp_ok": True, "held_low": False, "class_name": "red block", "should_break": False}

        vlm_ctrl = self.SimpleNamespace(locked_bbox=None, locked_label="", notify_round_done=lambda *_a, **_k: None)
        with patch("utils.vlm_flow.execute_place_sequence", side_effect=AssertionError("must not auto-place")):
            should_brk = handle_grasp_trigger(
                state, ops=self.SimpleNamespace(), vlm_ctrl=vlm_ctrl, place_state=object(),
                global_cam_session=None, args=args, cfg=self.cfg, ready_cfg=self.ready_cfg,
                grasp_cfg=self.grasp_cfg, j1lead_cfg=None, controller=object(), grasp_driver=object(),
                cam=object(), K=self.K, T_hand_eye=self.T_he, depth_mm=np.zeros((480, 640), dtype=np.uint16),
                estop=object(), window_name="w", display_scale=0.5, run_round_fn=fake_run_round,
            )
        self.assertFalse(should_brk)
        self.assertFalse(calls[0]["skip_return_ready"])
        self.assertTrue(calls[0]["remount_free_j1_on_done"])
        self.assertEqual("red block", state.last_grasped_class)

    def test_teach_and_replay_place_key_t_happy_cancel_and_dataset(self) -> None:
        import json
        import tempfile
        from utils.dataset_recorder import DatasetLogConfig, DatasetRecorder
        from utils.place_flow import teach_and_replay_place_key_t

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ds_root = tmp_p / "episodes"
            rec = DatasetRecorder(
                DatasetLogConfig(enabled=True, root_dir=str(ds_root), require_mount_root=None, min_free_gb=0.0),
                project_root=tmp_p,
                runtime_config={},
            )

            q_pose = [np.array([0.0, 0.8, 1.2, -1.0, 0.0, 0.0], dtype=np.float64)]
            path_q = [
                np.array([0.0, 0.8, 1.2, -1.0, 0.0, 0.0], dtype=np.float64),
                np.array([0.2, 0.95, 1.35, -1.1, 0.05, 0.0], dtype=np.float64),
                np.array([0.45, 1.15, 1.50, -1.25, 0.1, -0.1], dtype=np.float64),
            ]
            tick_idx = {"k": 0}

            def fake_wait_key(_ms: int) -> int:
                i = tick_idx["k"]
                tick_idx["k"] += 1
                if i < len(path_q):
                    q_pose[0] = path_q[i].copy()
                    return 255
                return 13

            fake_cv2 = self.SimpleNamespace(
                FONT_HERSHEY_SIMPLEX=0, INTER_AREA=0,
                putText=lambda *_a, **_k: None,
                resize=lambda img, *_a, **_k: img,
                imshow=lambda *_a, **_k: None,
                waitKey=fake_wait_key,
            )
            drv = _FakeContainerDriver(np.eye(4, dtype=np.float64), grip_rad=1.8)
            ctrl = _FakeContainerController(q_init=path_q[0])
            exec_legs: list[tuple[str, np.ndarray]] = []

            def fake_run_path(_c, _d, Q, _wd, _stop_s, label):
                exec_legs.append((str(label), np.asarray(Q, dtype=np.float64).copy()))
                q_pose[0] = np.asarray(Q[-1], dtype=np.float64).copy()
                return None

            ops = self.SimpleNamespace(
                cv2=fake_cv2,
                estop_ctx=lambda _s: self.nullcontext(),
                move_ready_g=lambda *_a, **_k: None,
                stiffen_j1_and_update_ready=lambda *_a, **_k: (None, True),
                mount_free_j1=lambda *_a, **_k: (None, None, 0.0),
                read_arm_joint_positions=lambda _c: q_pose[0].copy(),
                run_path=fake_run_path,
                wait_settle=lambda _s: None,
            )
            cam = _FakeContainerCam(lambda _i: np.full((60, 80), 250, dtype=np.uint16))

            res = teach_and_replay_place_key_t(
                wrist_cam=cam, controller=ctrl, grasp_driver=drv,
                cfg=self.cfg, ready_cfg=self.ready_cfg, grasp_cfg=self.grasp_cfg,
                need_ready=False, j1_soft_active=False, j1_teach_session=None,
                q_ready_orig=None, ready_override_data=None,
                target_class="orange block", dataset_recorder=rec,
                project_root=tmp_p, ops=ops, K=self.K, T_hand_eye=self.T_he, log=lambda _s: None,
            )
            self.assertTrue(res["saved"])
            self.assertTrue(res["replayed"])
            self.assertTrue(res["opened"])
            self.assertEqual(1, drv.open_count)
            self.assertEqual(
                ["place-teach-back-ready", "place-teach-replay", "place-teach-exit"],
                [lbl for lbl, _ in exec_legs],
            )
            self.assertTrue(np.allclose(path_q[-1], exec_legs[1][1][-1], atol=1e-9))
            self.assertTrue(np.allclose(path_q[0], exec_legs[2][1][-1], atol=1e-9))

            # Esc cancel -> open_count == 0 & dataset records abort_reason="esc"
            drv_esc = _FakeContainerDriver(np.eye(4, dtype=np.float64))
            ops_esc = self.SimpleNamespace(**{**ops.__dict__, "cv2": self.SimpleNamespace(
                FONT_HERSHEY_SIMPLEX=0, INTER_AREA=0,
                putText=lambda *_a, **_k: None, resize=lambda img, *_a, **_k: img,
                imshow=lambda *_a, **_k: None, waitKey=lambda _ms: 27,
            )})
            res_esc = teach_and_replay_place_key_t(
                wrist_cam=cam, controller=ctrl, grasp_driver=drv_esc,
                cfg=self.cfg, ready_cfg=self.ready_cfg, grasp_cfg=self.grasp_cfg,
                need_ready=False, j1_soft_active=False, j1_teach_session=None,
                q_ready_orig=None, ready_override_data=None,
                target_class="orange block", dataset_recorder=rec,
                project_root=tmp_p, ops=ops_esc, K=self.K, T_hand_eye=self.T_he, log=lambda _s: None,
            )
            self.assertFalse(res_esc["saved"])
            self.assertEqual(0, drv_esc.open_count)
            self.assertTrue(rec.close(3.0)["completed"])

            manifests = sorted(ds_root.glob("*/ep_*/manifest.json"))
            self.assertEqual(2, len(manifests))
            m0 = json.loads(manifests[0].read_text(encoding="utf-8"))
            self.assertTrue(m0["ok"])
            self.assertEqual("place_teach", m0["task_mode"])
            self.assertEqual("demo_trajectory.npz", m0.get("demo_trajectory_file"))
            self.assertGreaterEqual(int(m0.get("demo_frame_count", 0)), 1)
            traj_npz = np.load(manifests[0].parent / "demo_trajectory.npz", allow_pickle=True)
            self.assertIn("q_meas", traj_npz)
            self.assertIn("wrist_files", traj_npz)


if __name__ == "__main__":
    unittest.main()
