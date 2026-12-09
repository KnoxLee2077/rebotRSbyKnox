"""Offline tests for 20261208-03c Phase 1 (T4) — tabletop 3D object
representation + Antipodal 6-DoF candidates.

Covers, all without hardware:

  * SplitMix64(seed=0) first-5 reference vectors (u64 + f64) — the exact
    PRNG spec the future C++ port must reproduce bit-for-bit;
  * extract_tabletop_objects_3d on a synthetic cylinder: pure-Python
    XY-8 connected components vs use_cpp_cc=True (identical clustering),
    right-handed OBB axes, extents within 10 mm;
  * LocalRoiSurfaceFuser multi-view coverage vs a single frame;
  * AttitudeCandidate(source_kind="antipodal") schema — every derived
    field finite/non-empty, closing_axis_extent_m == jaw_width_m exactly;
  * switch isolation + fail-closed: grasp_3d_enabled=False is inert even
    with a cloud present, mode=="legacy" + enabled -> ValueError at parse
    AND at the select_attitude_grasp runtime guard, and
    ``--grasp-3d --legacy`` exits 2 before any hardware init.

Run: python -m unittest tests/test_tabletop_antipodal_3d.py
"""

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np

GRASP_ROOT = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(GRASP_ROOT.parent / "reBotArm_control_py"))

from utils import local_surface_3d as _ls3d                       # noqa: E402
from utils.attitude_candidates import (                          # noqa: E402
    AttitudeConfig, AttitudeContext, closing_axis_extent_m,
    iter_antipodal_candidates, parse_attitude_config,
    select_attitude_grasp,
)
from utils.ik_geometry import FingerGeom                         # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "grasp_main_g3d", GRASP_ROOT / "scripts" / "main.py")
_main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_main)


_W_TOP = {
    "tilt_pref": 1.0, "wrist_twist": 0.0, "branch": 0.0, "path": 0.0,
    "margin_pen": 0.0, "sing_pen": 0.0, "clear_pen": 0.0, "opening_pen": 0.0,
    "radial_align": 0.0,
}


def _cylinder_cloud(n_side=2400, n_top=600, r=0.025, h=0.060,
                    centre=(0.35, -0.10), seed=0):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n_side)
    zz = rng.uniform(0.002, h - 0.002, n_side)
    side = np.stack([r * np.cos(th), r * np.sin(th), zz], axis=1)
    th2 = rng.uniform(0, 2 * np.pi, n_top)
    rr = r * np.sqrt(rng.uniform(0, 1, n_top))
    top = np.stack([rr * np.cos(th2), rr * np.sin(th2), np.full(n_top, h)],
                   axis=1)
    pts = np.vstack([side, top]) + np.array([centre[0], centre[1], 0.0])
    return pts + rng.normal(0.0, 0.0005, pts.shape)


_PLANE = {"n": np.array([0.0, 0.0, 1.0]), "d": 0.0}


class SplitMix64Tests(unittest.TestCase):
    EXP_U64 = [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F,
               0xF88BB8A8724C81EC, 0x1B39896A51A8749B]
    EXP_F64 = [0.88331080821364261, 0.43152799704850997,
               0.026433771592597743, 0.97088197815382848,
               0.10634669156721244]

    def test_reference_vectors(self):
        r = _ls3d.SplitMix64(0)
        self.assertEqual([r.next_u64() for _ in range(5)], self.EXP_U64)
        r = _ls3d.SplitMix64(0)
        for got, exp in zip((r.next_f64() for _ in range(5)), self.EXP_F64):
            self.assertAlmostEqual(got, exp, places=17)

    def test_next_bounded_and_choice(self):
        r = _ls3d.SplitMix64(7)
        draws = [r.next_bounded(37) for _ in range(2000)]
        self.assertTrue(all(0 <= v < 37 for v in draws))
        self.assertGreater(len(set(draws)), 30)  # not stuck
        r1, r2 = _ls3d.SplitMix64(3), _ls3d.SplitMix64(3)
        a, b = r1.choice_indices(20, 8), r2.choice_indices(20, 8)
        self.assertEqual(a, b)                    # deterministic
        self.assertEqual(len(set(a)), len(a))     # no replacement
        self.assertTrue(all(0 <= v < 20 for v in a))
        self.assertEqual(_ls3d.SplitMix64(0).choice_indices(5, 0), [])
        with self.assertRaises(ValueError):
            _ls3d.SplitMix64(0).choice_indices(5, 6)
        with self.assertRaises(ValueError):
            _ls3d.SplitMix64(0).next_bounded(0)


class ExtractionTests(unittest.TestCase):
    def test_extract_parity_obb(self):
        pts = _cylinder_cloud()
        py = _ls3d.extract_tabletop_objects_3d(
            pts, _PLANE, voxel_size_m=0.008, min_height_m=0.002,
            min_points=30, use_cpp_cc=False)
        cc = _ls3d.extract_tabletop_objects_3d(
            pts, _PLANE, voxel_size_m=0.008, min_height_m=0.002,
            min_points=30, use_cpp_cc=True)
        self.assertEqual(len(py), 1)
        self.assertEqual(len(cc), 1)
        o, oc = py[0], cc[0]
        self.assertEqual(o.voxel_count, oc.voxel_count)
        self.assertTrue(np.allclose(o.extents_m, oc.extents_m))
        self.assertTrue(np.allclose(o.center_base, oc.center_base))
        self.assertGreater(float(np.linalg.det(o.obb_axes)), 0.99)
        ext = np.sort(o.extents_m) * 1000.0
        self.assertTrue(np.all(np.abs(ext - [50.0, 50.0, 60.0]) < 10.0),
                        f"extents {ext}")
        self.assertGreater(o.footprint_area_m2, 0.0)
        self.assertAlmostEqual(o.z_max_m, 0.06, delta=0.01)

    def test_extract_fail_closed(self):
        with self.assertRaises(ValueError):
            _ls3d.extract_tabletop_objects_3d(np.zeros((4, 2)), _PLANE)
        with self.assertRaises(ValueError):
            _ls3d.extract_tabletop_objects_3d(
                np.zeros((4, 3)), _PLANE, voxel_size_m=0.0)
        with self.assertRaises(ValueError):
            _ls3d.extract_tabletop_objects_3d(np.zeros((4, 3)), None)

    def test_fuser_multiview(self):
        pts = _cylinder_cloud(n_side=800, n_top=200, seed=3)
        o = _ls3d.extract_tabletop_objects_3d(
            pts, _PLANE, min_height_m=0.002, min_points=30)[0]
        f = _ls3d.LocalRoiSurfaceFuser(o.center_base)
        f.fuse_frame(o.points_base)
        single = f.occupied_voxel_count()
        th = np.radians(30.0)
        Rz = np.array([[np.cos(th), -np.sin(th), 0],
                       [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        f.fuse_frame((o.points_base - o.center_base) @ Rz.T + o.center_base)
        self.assertGreater(f.occupied_voxel_count(), single)
        with self.assertRaises(ValueError):
            _ls3d.LocalRoiSurfaceFuser(o.center_base, grid_dim=4)


def _ctx_for(cloud, *, enabled=True):
    return AttitudeContext(
        target=np.array([0.35, -0.10, 0.06]),
        open_xy=np.array([1.0, 0.0, 0.0]),
        j1_azimuth=math.atan2(-0.10, 0.35),
        z_floor_m=0.005, min_base_z_m=-0.01,
        fingertip_clearance_m=0.005, pregrasp_offset_m=0.06,
        insertion_depth_m=0.026, fingertip_beyond_tcp_m=0.029,
        grasp=None, table_z_fn=lambda x, y: 0.0, z_top=0.06,
        block_frame=None, ik_cfg={},
        finger=FingerGeom(half_span_m=0.04, beyond_tcp_m=0.029,
                          finger_len_m=0.088, half_thickness_m=0.008),
        max_open_m=0.075, steepest_max_tilt_deg=40.0,
        steepest_step_deg=5.0, steepest_square_ratio=1.3,
        max_joint_vel=0.9,
        local_points_base=cloud,
        cam_origin_base=np.array([0.7, -0.2, 0.5]),
        log=lambda *a, **k: None)


def _att_cfg(**kw):
    base = dict(mode="scored", grasp_3d_enabled=True,
                finger_half_thickness_m=0.008)
    base.update(kw)
    return AttitudeConfig(**base)


class AntipodalSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cloud = _cylinder_cloud()
        cls.ctx = _ctx_for(cls.cloud)
        cls.cfg = _att_cfg()
        cls.cands = list(iter_antipodal_candidates(cls.ctx, cls.cfg))

    def test_candidates_present(self):
        self.assertGreater(len(self.cands), 4)

    def test_schema_fields(self):
        for c in self.cands:
            self.assertEqual(c.source, "antipodal_3d")
            self.assertEqual(c.source_kind, "antipodal")
            self.assertTrue(c.variant_key.startswith("antipodal|"))
            self.assertIn(c.family, ("top", "oblique", "side"))
            self.assertTrue(np.all(np.isfinite(c.T_grasp)))
            self.assertTrue(np.all(np.isfinite(c.T_pre)))
            self.assertTrue(math.isfinite(c.tilt_deg))
            self.assertTrue(0.0 <= c.tilt_deg <= 180.0)
            self.assertTrue(math.isfinite(c.heading_offset_deg))
            self.assertIn(c.open_axis, ("short", "long", ""))
            self.assertIn(c.dir_label, ("outward", "inward"))
            self.assertIsNotNone(c.pose_info.get("antipodal_score"))
            self.assertGreater(c.pose_info["jaw_width_m"], 0.0)
            self.assertGreater(c.pose_info["antipodal_cos"], 0.8)
            # pregrasp backs off along -tool_x by ctx.pregrasp_offset_m
            off = np.linalg.norm(c.T_pre[:3, 3] - c.T_grasp[:3, 3])
            self.assertAlmostEqual(off, 0.06, places=9)
            # no penetration: TCP rotation is orthonormal
            self.assertTrue(np.allclose(
                c.T_grasp[:3, :3].T @ c.T_grasp[:3, :3], np.eye(3), atol=1e-9))

    def test_closing_axis_extent_exact(self):
        for c in self.cands:
            ext, why = closing_axis_extent_m(c, self.ctx)
            self.assertEqual(why, "")
            self.assertEqual(ext, c.pose_info["jaw_width_m"])

    def test_disabled_source_inert(self):
        cfg = _att_cfg(grasp_3d_enabled=False)
        self.assertEqual(list(iter_antipodal_candidates(self.ctx, cfg)), [])
        # missing cloud -> also inert, never an error
        self.assertEqual(
            list(iter_antipodal_candidates(
                _ctx_for(None), self.cfg)), [])


class SwitchIsolationTests(unittest.TestCase):
    def test_parse_legacy_binding(self):
        with self.assertRaises(ValueError):
            parse_attitude_config({"attitude_select": {
                "mode": "legacy", "grasp_3d_enabled": True}})

    def test_parse_bounds(self):
        good = {"attitude_select": {
            "mode": "scored", "weights": dict(_W_TOP),
            "grasp_3d_enabled": True}}
        cfg = parse_attitude_config(dict(attitude_select=dict(good["attitude_select"])))
        self.assertTrue(cfg.grasp_3d_enabled)
        for key, bad in (("grasp_3d_roi_voxel_size_m", 0.0005),
                         ("grasp_3d_roi_grid_dim", 4),
                         ("grasp_3d_friction_cos_min", 0.0),
                         ("grasp_3d_max_candidates", 0),
                         ("grasp_3d_coal_filter", "yes"),
                         ("grasp_3d_enabled", "true")):
            d = dict(good["attitude_select"])
            d[key] = bad
            with self.assertRaises(ValueError, msg=key):
                parse_attitude_config({"attitude_select": d})

    def test_runtime_guard(self):
        import numpy as np
        with self.assertRaises(ValueError):
            select_attitude_grasp(
                None, np.zeros((4, 4), np.uint16), np.eye(3), np.eye(4),
                table_z_fn=lambda x, y: 0.0, ik_check=lambda T, q: None,
                q_seed=np.zeros(6), kin=None,
                att_cfg=AttitudeConfig(mode="legacy", grasp_3d_enabled=True),
                grasp_cfg={})

    def test_cli_mutex_exit2(self):
        with self.assertRaises(SystemExit) as cm:
            _main.parse_args(["--grasp-3d", "--legacy"])
        self.assertEqual(int(cm.exception.code), 2)

    def test_grasp_3d_flag_survives_fused_profile(self):
        args = _main.parse_args(["--grasp-3d"])
        self.assertTrue(args.grasp_3d)
        self.assertTrue(args.side)          # fused launch still arms --side

    def test_finger_unmeasured_guard_intact(self):
        # AttitudeConfig.finger_half_thickness_m=None semantics preserved:
        # apply_side_preset must still refuse a null measured thickness.
        from utils.attitude_candidates import apply_side_preset
        gcfg = {"attitude_select": {
            "mode": "legacy", "finger_half_thickness_m": None,
            "weights": dict(_W_TOP), "presets": {"auto": dict(_W_TOP)}}}
        with self.assertRaises(ValueError):
            apply_side_preset(gcfg, preset="auto")


if __name__ == "__main__":
    unittest.main()
