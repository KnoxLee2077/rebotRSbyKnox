"""Offline tests for attitude_select (utils/attitude_candidates.py) — SWE v3.

Real RS URDF + the execution-equivalent IK chain (same as
scripts/analysis/reach_tilt_sweep.py): synthetic block detections from
scripts/checks/ik_steepest_offline_check.py::_make_block_detection, ready-pose IK
seed via utils.grasp_flow._ik_chain_for_plan, standalone pinocchio kinematics
via attitude_candidates.kinematics_for.

Run: python -m unittest tests/test_attitude_select.py
"""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(GRASP_ROOT.parent / "reBotArm_control_py"))

from types import SimpleNamespace  # noqa: E402

from utils.attitude_candidates import (  # noqa: E402
    AttitudeCandidate,
    AttitudeConfig,
    AttitudeContext,
    CandidateResult,
    _gate_check,
    _try_ik,
    closing_axis_extent_m,
    family_of,
    generate_candidates,
    is_non_top,
    kinematics_for,
    lift_after_grasp,
    parse_attitude_config,
    select_attitude_grasp,
    servo_allowed,
    to_score_policy,
    validate_candidate,
    validate_pool,
)
from utils.ik_plan import ScorePolicy, score_total  # noqa: E402
from utils.base_frame_grasp import build_base_frame_grasp  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.grasp_flow import _ik_chain_for_plan  # noqa: E402
from utils.smooth_motion import plan_safe_duration  # noqa: E402
from utils.transforms import mat4_to_pose6d, pose6d_to_mat4  # noqa: E402
import utils.grasp_flow as gf  # noqa: E402

BLOCK_Z_M = 0.035
JAW_WIDTH_M = 0.035
OBJECT_LENGTH_M = 0.067
READY = {"x": 0.212132, "y": -0.212132, "z": 0.3,
         "roll": 0.0, "pitch": 0.7, "yaw": -0.7853981634}

CFG = load_config(GRASP_ROOT / "config" / "default.yaml")
GCFG = dict(CFG["grasp_pipeline"]["grasp"])
IK_CFG = dict(GCFG.get("ik_candidates") or {})
READY_CFG = CFG["robot"]["ready_pose"]

WEIGHTS_TOP = {
    "tilt_pref": 1.0, "wrist_twist": 0.0, "branch": 0.0, "path": 0.0,
    "margin_pen": 0.0, "sing_pen": 0.0, "clear_pen": 0.0, "opening_pen": 0.0,
    "radial_align": 0.0,
}
WEIGHTS_SIDE = {
    "tilt_pref": -1.0, "wrist_twist": 0.0, "branch": 0.0, "path": 0.0,
    "margin_pen": 0.0, "sing_pen": 0.0, "clear_pen": 0.0, "opening_pen": 0.3,
    "radial_align": -0.25,
}


def _att(**kw) -> AttitudeConfig:
    base = dict(
        mode="scored", side_min_tilt_deg=60.0, ik_margin_deg=10.0,
        param_sweep=None, weights=dict(WEIGHTS_TOP), presets={},
        finger_half_thickness_m=0.010, servo_non_top=False,
        failed_mode="penalize", failed_penalty=5.0, sv_ref=0.15,
        top_k_report=8, post_grasp_lift=True)
    base.update(kw)
    return AttitudeConfig(**base)


def _short_dir(az_deg: float, orient_deg: float) -> np.ndarray:
    az = math.radians(az_deg)
    psi = math.atan2(math.cos(az), -math.sin(az)) + math.radians(orient_deg)
    return np.array([math.cos(psi), math.sin(psi), 0.0])


def _make_block_detection(*a, **kw):
    """Lazy import: scripts.checks.ik_steepest_offline_check pulls in
    scripts.main, which must stay un-imported until test_steepest_grasp's own
    lazy `import scripts.main` (its _wait_motion patch target) — importing it at
    collection time would rebind safe_exit._wait_motion_impl to a different
    main.py instance and break that suite's call-order assertions."""
    from scripts.checks.ik_steepest_offline_check import _make_block_detection as fn
    return fn(*a, **kw)


def _cell(reach=0.45, az=0.0, orient=0.0):
    p = np.array([reach * math.cos(math.radians(az)),
                  reach * math.sin(math.radians(az)), BLOCK_Z_M])
    return _make_block_detection(
        p, short_dir_xy=_short_dir(az, orient),
        jaw_width_m=JAW_WIDTH_M, object_length_m=OBJECT_LENGTH_M)


def _legacy_kwargs(ik_check, q_seed, **over):
    kw = dict(
        approach_mode="steepest", measure_mode="center_pixel",
        pregrasp_offset_m=float(GCFG.get("pregrasp_offset_m", 0.08)),
        insertion_depth_m=float(GCFG.get("insertion_depth_m", 0.026)),
        table_z_m=float(GCFG.get("table_z_m", 0.0)),
        min_base_z_m=float(GCFG.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(GCFG.get("fingertip_clearance_m", 0.005)),
        ik_check=ik_check, q_seed=q_seed,
        steepest_max_tilt_deg=float(GCFG.get("steepest_max_tilt_deg", 40.0)),
        steepest_step_deg=float(GCFG.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(GCFG.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(GCFG.get("steepest_max_open_m", 0.075)),
        steepest_fallback="reject",
        fingertip_beyond_tcp_m=float(GCFG.get("fingertip_beyond_tcp_m", 0.0)),
        max_reach_m=0.0, fallback_max_reach_m=0.0)
    kw.update(over)
    return kw


def _select_kwargs(ik_check, q_seed, att, ik_cfg=None, **over):
    kw = dict(
        table_z_fn=lambda x, y: 0.0,
        ik_check=ik_check, q_seed=q_seed, kin=KIN,
        att_cfg=att, grasp_cfg=GCFG, ik_cfg=ik_cfg if ik_cfg is not None else IK_CFG,
        max_joint_vel=0.9, log=lambda *a, **k: None,
        # same build_base_frame_grasp passthroughs main.py supplies
        measure_mode="center_pixel",
        pregrasp_offset_m=float(GCFG.get("pregrasp_offset_m", 0.08)),
        insertion_depth_m=float(GCFG.get("insertion_depth_m", 0.026)),
        table_z_m=float(GCFG.get("table_z_m", 0.0)),
        min_base_z_m=float(GCFG.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(GCFG.get("fingertip_clearance_m", 0.005)),
        top_band_m=float(GCFG.get("top_band_m", 0.008)),
        erode_px=int(GCFG.get("mask_erode_px", 3)),
        min_cloud_points=int(GCFG.get("min_cloud_points", 30)),
        steepest_max_tilt_deg=float(GCFG.get("steepest_max_tilt_deg", 40.0)),
        steepest_step_deg=float(GCFG.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(GCFG.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(GCFG.get("steepest_max_open_m", 0.075)),
        fingertip_beyond_tcp_m=float(GCFG.get("fingertip_beyond_tcp_m", 0.0)),
        max_reach_m=0.0)
    kw.update(over)
    return kw


def _setup_chain():
    ik, qs = _ik_chain_for_plan(
        None, READY_CFG, min_joint_margin_rad=math.radians(10.0))
    return ik, qs, kinematics_for()


IK_CHECK, Q_SEED, KIN = _setup_chain()


class ConfigParseTests(unittest.TestCase):
    def test_absent_block_is_legacy_none(self):
        self.assertIsNone(parse_attitude_config({}))
        self.assertIsNone(parse_attitude_config({"attitude_select": None}))

    def test_default_yaml_is_legacy(self):
        cfg = parse_attitude_config(GCFG)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.mode, "legacy")

    def test_scored_missing_weights_raises(self):
        g = dict(GCFG)
        g["attitude_select"] = {"mode": "scored"}
        with self.assertRaises(ValueError):
            parse_attitude_config(g)

    def test_scored_bad_mode_raises(self):
        g = dict(GCFG)
        g["attitude_select"] = {"mode": "bogus", "weights": dict(WEIGHTS_TOP)}
        with self.assertRaises(ValueError):
            parse_attitude_config(g)

    def test_weights_preset_name_resolves(self):
        g = dict(GCFG)
        g["attitude_select"] = {
            "mode": "scored",
            "presets": {"p1": dict(WEIGHTS_TOP)},
            "weights": "p1",
        }
        cfg = parse_attitude_config(g)
        self.assertEqual(cfg.weights["tilt_pref"], 1.0)

    def test_family_labels(self):
        self.assertEqual(family_of(10.0, 60.0), "top")
        self.assertEqual(family_of(45.0, 60.0), "oblique")
        self.assertEqual(family_of(70.0, 60.0), "side")

    def test_servo_and_lift_gates(self):
        top_cfg = _att()
        self.assertTrue(servo_allowed(top_cfg, "top"))
        self.assertFalse(servo_allowed(top_cfg, "side"))
        self.assertFalse(servo_allowed(top_cfg, "oblique"))
        self.assertTrue(lift_after_grasp(top_cfg, "side"))
        self.assertFalse(lift_after_grasp(top_cfg, "top"))
        cfg2 = _att(servo_non_top=True, post_grasp_lift=False)
        self.assertTrue(servo_allowed(cfg2, "side"))
        self.assertFalse(lift_after_grasp(cfg2, "side"))
        self.assertTrue(is_non_top("oblique"))
        self.assertFalse(is_non_top("top"))


class ScoredEqualsLegacyTests(unittest.TestCase):
    """S1: scored + default (min-tilt) weights reproduces legacy bit-for-bit
    on the cell proven by S0 (reach 0.45, az 0, orient 0 -> legacy tilt 10)."""

    def test_scored_pick_equals_legacy(self):
        grasp, depth, K, T_cb = _cell()
        g6_leg, p6_leg, info_leg = build_base_frame_grasp(
            grasp, depth, K, T_cb,
            # _att() pins finger_half_thickness_m=0.010 — T2-A threads it
            # into the steepest floor, so the legacy side must carry the
            # same value for a bit-identical pose.
            **_legacy_kwargs(IK_CHECK, Q_SEED, finger_half_thickness_m=0.010))
        self.assertIsNotNone(g6_leg)
        g6, p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb, **_select_kwargs(IK_CHECK, Q_SEED, _att()))
        self.assertIsNotNone(g6)
        for a, b in zip(g6, g6_leg):
            self.assertAlmostEqual(a, b, places=9)
        for a, b in zip(p6, p6_leg):
            self.assertAlmostEqual(a, b, places=9)
        sel = info["attitude_select"]
        self.assertEqual(sel["family"], "top")
        self.assertEqual(sel["source_kind"], "steepest")
        self.assertAlmostEqual(sel["tilt_deg"], float(info_leg["tilt_deg"]), places=6)

    def test_scored_rejects_when_nothing_feasible(self):
        grasp, depth, K, T_cb = _cell(reach=0.9)
        g6, p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb, **_select_kwargs(IK_CHECK, Q_SEED, _att()))
        self.assertIsNone(g6)
        self.assertIsNone(p6)
        self.assertIsNotNone(info)
        cands = info["attitude_select"]["candidates"]
        self.assertTrue(cands)
        self.assertTrue(all(not c["feasible"] for c in cands))
        self.assertTrue(all(c["dead_stage"] for c in cands))


class LateralSelectionTests(unittest.TestCase):
    """S0-proven cell: negative tilt_pref must select a lateral attitude."""

    def test_negative_tilt_pref_selects_side(self):
        grasp, depth, K, T_cb = _cell()
        att = _att(weights=dict(WEIGHTS_SIDE))
        g6, p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb, **_select_kwargs(IK_CHECK, Q_SEED, att))
        self.assertIsNotNone(g6)
        sel = info["attitude_select"]
        self.assertIn(sel["family"], ("side", "oblique"))
        self.assertGreater(sel["tilt_deg"], 45.0)
        self.assertEqual(sel["source_kind"], "template")

    def test_selected_pose_respects_joint_margin(self):
        grasp, depth, K, T_cb = _cell()
        att = _att(weights=dict(WEIGHTS_SIDE))
        _g6, _p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb, **_select_kwargs(IK_CHECK, Q_SEED, att))
        sel = info["attitude_select"]
        q = np.radians(np.asarray(sel["q_grasp_deg"], dtype=np.float64))
        margin = math.radians(float(att.ik_margin_deg))
        for qi, lo, hi in zip(q, KIN.lo, KIN.hi):
            self.assertGreaterEqual(qi - lo, margin - 1e-6)
            self.assertGreaterEqual(hi - qi, margin - 1e-6)

    def test_selected_pose_passes_path_sampling(self):
        """Re-run the real 20-point check on the selected poses."""
        grasp, depth, K, T_cb = _cell()
        att = _att()
        g6, p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb, **_select_kwargs(IK_CHECK, Q_SEED, att))
        self.assertIsNotNone(g6)
        T_pre = pose6d_to_mat4(*p6)
        T_g = pose6d_to_mat4(*g6)
        T_start = KIN.fk(np.asarray(Q_SEED, dtype=np.float64))
        dur1, _ = plan_safe_duration(IK_CHECK, Q_SEED, T_start, T_pre,
                                     nominal_s=2.0, max_joint_vel=0.9)
        self.assertIsNotNone(dur1)
        q_pre = IK_CHECK(T_pre, np.asarray(Q_SEED, dtype=np.float64))
        self.assertIsNotNone(q_pre)
        dur2, _ = plan_safe_duration(IK_CHECK, q_pre, T_pre, T_g,
                                     nominal_s=1.5, max_joint_vel=0.9)
        self.assertIsNotNone(dur2)


class FastRefineTests(unittest.TestCase):
    """prefer_variant_keys (2026-11-21 --side ready-preplan): the ready
    Top-3 short-list validates first; a hit wins directly (fast_refine_used),
    a miss falls back to the full pool without a false no-solution."""

    def test_prefer_keys_hit_returns_same_winner(self):
        grasp, depth, K, T_cb = _cell()
        att = _att(weights=dict(WEIGHTS_SIDE))
        g6, p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED, att))
        self.assertIsNotNone(g6)
        sel = info["attitude_select"]
        self.assertIn(sel["family"], ("side", "oblique"))
        win_key = sel["variant_key"]
        # refine seeded with the winner's own key must hit and reproduce
        # the identical (grasp6d, pre6d)
        g6b, p6b, infob = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED, att,
                             prefer_variant_keys=[win_key]))
        self.assertIsNotNone(g6b)
        self.assertIs(infob["attitude_select"]["fast_refine_used"], True)
        self.assertEqual(infob["attitude_select"]["fast_refine_keys"],
                         [win_key])
        for a, b in zip(g6, g6b):
            self.assertAlmostEqual(a, b, places=9)
        for a, b in zip(p6, p6b):
            self.assertAlmostEqual(a, b, places=9)

    def test_prefer_keys_miss_falls_back_to_pool(self):
        grasp, depth, K, T_cb = _cell()
        att = _att(weights=dict(WEIGHTS_SIDE))
        g6, p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED, att))
        self.assertIsNotNone(g6)
        g6b, p6b, infob = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED, att,
                             prefer_variant_keys=["__no_such_key__"]))
        self.assertIsNotNone(
            g6b, "unknown prefer keys must fall back to the full pool")
        self.assertIs(infob["attitude_select"]["fast_refine_used"], False)
        for a, b in zip(g6, g6b):
            self.assertAlmostEqual(a, b, places=9)

    def test_prefer_infeasible_key_falls_back_to_pool(self):
        grasp, depth, K, T_cb = _cell()
        att = _att(weights=dict(WEIGHTS_SIDE))
        g6, _p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED, att))
        self.assertIsNotNone(g6)
        dead = [c["variant_key"]
                for c in info["attitude_select"]["candidates"]
                if not c["feasible"]]
        self.assertTrue(dead, "test cell should contain infeasible candidates")
        g6b, _p6b, infob = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED, att,
                             prefer_variant_keys=dead[:2]))
        self.assertIsNotNone(
            g6b, "infeasible prefer keys must fall back to the full pool")
        self.assertIs(infob["attitude_select"]["fast_refine_used"], False)

    def test_no_prefer_keys_unchanged(self):
        grasp, depth, K, T_cb = _cell()
        att = _att(weights=dict(WEIGHTS_SIDE))
        _g6, _p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED, att))
        self.assertNotIn("fast_refine_used", info["attitude_select"])


class SourcePoolTests(unittest.TestCase):
    def _ctx_pool(self, att, ik_cfg=None):
        grasp, depth, K, T_cb = _cell()
        g6_leg, _p6, info = build_base_frame_grasp(
            grasp, depth, K, T_cb, **_legacy_kwargs(IK_CHECK, Q_SEED))
        self.assertIsNotNone(g6_leg)
        from utils.attitude_candidates import _ctx_from_legacy_info
        ctx = _ctx_from_legacy_info(
            grasp, depth, K, T_cb, info,
            table_z_fn=lambda x, y: 0.0,
            table_z_m=float(GCFG.get("table_z_m", 0.0)),
            min_base_z_m=float(GCFG.get("min_base_z_m", -0.01)),
            fingertip_clearance_m=float(GCFG.get("fingertip_clearance_m", 0.005)),
            pregrasp_offset_m=0.08, insertion_depth_m=0.026,
            fingertip_beyond_tcp_m=0.0, erode_px=3, top_band_m=0.008,
            min_cloud_points=30, ik_cfg=ik_cfg or IK_CFG, grasp_cfg=GCFG,
            steepest_max_tilt_deg=40.0, steepest_step_deg=5.0,
            steepest_square_ratio=1.3, steepest_max_open_m=0.075,
            max_joint_vel=0.9, log=lambda *a, **k: None)
        return ctx

    def test_param_sweep_on_off(self):
        ctx = self._ctx_pool(_att())
        pool_on = generate_candidates(ctx, _att(param_sweep={
            "tilt_deg": [0.0, 60.0, 30.0], "heading_offset_deg": [0.0],
            "open_axes": ["short"], "try_inward": False}))
        self.assertTrue(any(c.source_kind == "param" for c in pool_on))
        pool_off = generate_candidates(ctx, _att(param_sweep=None))
        self.assertFalse(any(c.source_kind == "param" for c in pool_off))

    def test_arbitrary_template_name_enters_pool(self):
        custom = {
            "name": "zz_operator_special",
            "approach_axis": "short",
            "tilt_below_horizontal_deg": 70.0,
            "heading_offset_deg": 0.0,
            "jaw_axis": "long",
            "tool_z_hint": "up",
            "tcp_height_m": 0.02,
            "q_taught_deg": [0.0, -1.2, 1.8, 0.0, 0.9, -0.9],
            "source": "test",
        }
        ik_cfg = dict(IK_CFG)
        ik_cfg["templates"] = [custom]
        grasp, depth, K, T_cb = _cell()
        _g6, _p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED, _att(), ik_cfg=ik_cfg))
        cands = info["attitude_select"]["candidates"]
        hits = [c for c in cands if c["source"] == "zz_operator_special"]
        self.assertTrue(hits, "custom-named template must enter the candidate pool")
        self.assertTrue(any(c["feasible"] or c["dead_stage"] for c in hits))

    def test_fht_null_gates_non_top_new_sources(self):
        """finger_half_thickness_m=null -> only top-family NEW-source
        candidates survive the gate (steepest incumbent family exempt)."""
        grasp, depth, K, T_cb = _cell()
        att = _att(finger_half_thickness_m=None)
        _g6, _p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb, **_select_kwargs(IK_CHECK, Q_SEED, att))
        self.assertIsNotNone(_g6)
        sel = info["attitude_select"]
        self.assertEqual(sel["family"], "top")
        gated = [c for c in info["attitude_select"]["candidates"]
                 if c["dead_stage"] == "gate"]
        self.assertTrue(gated, "expected gate rejections with fht=null")


class GateUnitTests(unittest.TestCase):
    def _ctx(self):
        return AttitudeContext(
            target=np.zeros(3), open_xy=np.array([1.0, 0.0, 0.0]),
            j1_azimuth=0.0, z_floor_m=0.0, min_base_z_m=-0.01,
            fingertip_clearance_m=0.005, pregrasp_offset_m=0.08,
            insertion_depth_m=0.026, fingertip_beyond_tcp_m=0.0,
            grasp=None, table_z_fn=lambda x, y: 0.0, z_top=0.035,
            block_frame=None, ik_cfg={}, finger=None,
            max_open_m=0.075, steepest_max_tilt_deg=40.0,
            steepest_step_deg=5.0, steepest_square_ratio=1.3,
            max_joint_vel=0.9)

    def _cand(self, family, kind="template", z=0.02):
        T = np.eye(4)
        T[2, 3] = z
        return AttitudeCandidate(
            source="t", source_kind=kind, variant_key="v", order=0,
            family=family, tilt_deg=70.0, heading_offset_deg=0.0,
            open_axis="", dir_label="", T_grasp=T, T_pre=None,
            prior_q=None, pregrasp_offset_m=0.08, pre_min_m=0.08)

    def test_height_band_rejects_low_tcp(self):
        cfg = _att(finger_half_thickness_m=0.010)
        # block top 0.035, table 0 -> band (0.010+0.005, 0.035) = (0.015, 0.035)
        ok, _ = _gate_check(self._cand("side", z=0.004), self._ctx(), cfg)
        self.assertFalse(ok)
        ok, _ = _gate_check(self._cand("side", z=0.025), self._ctx(), cfg)
        self.assertTrue(ok)

    def test_fht_null_blocks_side_template(self):
        cfg = _att(finger_half_thickness_m=None)
        ok, why = _gate_check(self._cand("side"), self._ctx(), cfg)
        self.assertFalse(ok)
        self.assertIn("finger_half_thickness", why)
        # steepest-source incumbent family is exempt (it IS the legacy path):
        # steepest tilt<=40deg can only be top/oblique, never 'side'
        ok, _ = _gate_check(self._cand("oblique", kind="steepest"), self._ctx(), cfg)
        self.assertTrue(ok)
        # but a NEW-source oblique still needs the measured thickness
        ok, _ = _gate_check(self._cand("oblique", kind="param"), self._ctx(), cfg)
        self.assertFalse(ok)


class ExecuteGraspLiftTests(unittest.TestCase):
    """post_grasp_lift: non-top grasps rise straight up before return-ready."""

    class _Ctrl:
        _send_thread = None
        _running = False
        def __init__(self):
            self.calls = []
        def move_to_traj(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
            self.calls.append((x, y, z, roll, pitch, yaw))
            return True

    class _Drv:
        def __init__(self):
            self.grasped = False
        def open_gripper(self):
            pass
        def grasp(self):
            self.grasped = True
            return True
        def rest_gripper(self):
            pass
        def get_tcp_pose(self):
            return np.eye(4)

    GRASP6D = (0.30, -0.20, 0.02, 0.1, 1.5, -0.6)   # z below ceiling -> no tabletop corr
    PRE6D = (0.30, -0.20, 0.10, 0.1, 1.5, -0.6)
    READY = {"x": 0.2, "y": 0.0, "z": 0.3, "roll": 0.0, "pitch": 0.7, "yaw": 0.0}
    LIFT6D = (0.30, -0.20, 0.14, 0.1, 1.5, -0.6)   # distinct from PRE6D/GRASP6D

    def _run(self, lift6d, held_out=None):
        ctrl, drv = self._Ctrl(), self._Drv()
        ready_calls = []
        with mock.patch.object(gf, "_wait_motion"), \
             mock.patch.object(gf, "_lift_ik_check",
                               return_value=(lambda T, q: np.zeros(6), np.zeros(6))), \
             mock.patch.object(gf, "_feasible_lift6d", return_value=lift6d), \
             mock.patch.object(gf, "_move_ready_g",
                               lambda *a, **k: ready_calls.append(a)):
            ok = gf._execute_grasp(
                ctrl, drv, self.GRASP6D, self.PRE6D, self.READY,
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                held_out=held_out if held_out is not None else [],
                post_grasp_lift=True)
        return ok, ctrl.calls, ready_calls, held_out

    def test_lift_then_ready(self):
        held = []
        ok, calls, ready_calls, _ = self._run(self.LIFT6D, held)
        self.assertTrue(ok)
        self.assertFalse(held)
        # the lift pose must be commanded before _move_ready_g runs
        self.assertIn(self.LIFT6D, calls)
        self.assertTrue(ready_calls)

    def test_lift_infeasible_holds_configuration(self):
        held = []
        ok, calls, ready_calls, _ = self._run(None, held)
        self.assertTrue(ok)          # grasp itself succeeded
        self.assertTrue(held)        # held_out convention: do NOT go ready
        self.assertFalse(ready_calls)
        self.assertNotIn(self.LIFT6D, calls)

    def test_empty_grasp_lift_infeasible_retreats_to_ready(self):
        ctrl, drv = self._Ctrl(), self._Drv()
        drv.grasp = lambda: False
        held = []
        rep = {}
        retreat_calls = []
        with mock.patch.object(gf, "_wait_motion"), \
             mock.patch.object(gf, "_lift_ik_check",
                               return_value=(lambda T, q: np.zeros(6), np.zeros(6))), \
             mock.patch.object(gf, "_feasible_lift6d", return_value=None), \
             mock.patch.object(gf, "_retreat_to_ready",
                               lambda *a, **k: (retreat_calls.append(a), True)[1]):
            ok = gf._execute_grasp(
                ctrl, drv, self.GRASP6D, self.PRE6D, self.READY,
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                held_out=held, post_grasp_lift=True, exec_report=rep)
        self.assertFalse(ok)
        self.assertFalse(held)
        self.assertFalse(rep["held_low"])
        self.assertEqual(len(retreat_calls), 1)

    def test_empty_grasp_lift_infeasible_retreat_fails_holds_low(self):
        ctrl, drv = self._Ctrl(), self._Drv()
        drv.grasp = lambda: False
        held = []
        rep = {}
        retreat_calls = []
        with mock.patch.object(gf, "_wait_motion"), \
             mock.patch.object(gf, "_lift_ik_check",
                               return_value=(lambda T, q: np.zeros(6), np.zeros(6))), \
             mock.patch.object(gf, "_feasible_lift6d", return_value=None), \
             mock.patch.object(gf, "_retreat_to_ready",
                               lambda *a, **k: (retreat_calls.append(a), False)[1]):
            ok = gf._execute_grasp(
                ctrl, drv, self.GRASP6D, self.PRE6D, self.READY,
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                held_out=held, post_grasp_lift=True, exec_report=rep)
        self.assertFalse(ok)
        self.assertTrue(held)
        self.assertTrue(rep["held_low"])
        self.assertEqual(len(retreat_calls), 1)

    def test_no_lift_flag_keeps_legacy_path(self):
        ctrl, drv = self._Ctrl(), self._Drv()
        ready_calls = []
        with mock.patch.object(gf, "_wait_motion"), \
             mock.patch.object(gf, "_move_ready_g",
                               lambda *a, **k: ready_calls.append(a)):
            ok = gf._execute_grasp(
                ctrl, drv, self.GRASP6D, self.PRE6D, self.READY,
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                post_grasp_lift=False)
        self.assertTrue(ok)
        self.assertTrue(ready_calls)
        self.assertNotIn(self.LIFT6D, ctrl.calls)


def _ns_ctx(jaw=0.035, ln=0.067, frame=None):
    """Minimal ctx namespace for closing_axis_extent_m / compute_terms."""
    return SimpleNamespace(
        grasp=SimpleNamespace(jaw_width_m=jaw, object_length_m=ln),
        block_frame=frame, max_open_m=0.075)


def _ns_cand(open_axis="", jaw_axis=None, T_g=None):
    tpl = SimpleNamespace(jaw_axis=jaw_axis) if jaw_axis else None
    return SimpleNamespace(T_grasp=T_g, open_axis=open_axis, template=tpl)


class ClosingAxisExtentTests(unittest.TestCase):
    """closing_axis_extent_m — the shared gate/score measurement."""

    T_ID = np.eye(4)   # tool_y = +Y world — XY component exists

    def test_steepest_param_axes(self):
        ctx = _ns_ctx()
        ext, _ = closing_axis_extent_m(_ns_cand(open_axis="short", T_g=self.T_ID), ctx)
        self.assertAlmostEqual(ext, 0.035)
        ext, _ = closing_axis_extent_m(_ns_cand(open_axis="long", T_g=self.T_ID), ctx)
        self.assertAlmostEqual(ext, 0.067)

    def test_template_uses_jaw_axis_not_approach(self):
        # side_long-style template: candidate open_axis is the APPROACH axis
        # ("long") while the jaw actually closes across the short edge.
        ctx = _ns_ctx()
        ext, _ = closing_axis_extent_m(
            _ns_cand(open_axis="long", jaw_axis="short", T_g=self.T_ID), ctx)
        self.assertAlmostEqual(ext, 0.035)

    def test_unknown_axis_assumes_worst(self):
        ctx = _ns_ctx()
        ext, _ = closing_axis_extent_m(_ns_cand(T_g=self.T_ID), ctx)
        self.assertAlmostEqual(ext, 0.067)

    def test_no_pose_reports_reason(self):
        ext, why = closing_axis_extent_m(_ns_cand(T_g=None), _ns_ctx())
        self.assertIsNone(ext)
        self.assertIn("grasp pose", why)


class OpeningPenaltyTests(unittest.TestCase):
    """opening_pen scores the required jaw opening so a narrow feasible
    lateral grasp beats a wide one (the 163221 26-vs-61mm miss)."""

    def _terms_ctx(self):
        return AttitudeContext(
            target=np.zeros(3), open_xy=np.array([1.0, 0.0, 0.0]),
            j1_azimuth=0.0, z_floor_m=0.0, min_base_z_m=-0.01,
            fingertip_clearance_m=0.005, pregrasp_offset_m=0.045,
            insertion_depth_m=0.026, fingertip_beyond_tcp_m=0.0,
            grasp=SimpleNamespace(jaw_width_m=0.026, object_length_m=0.061),
            table_z_fn=lambda x, y: 0.0, z_top=0.035,
            block_frame=None, ik_cfg={},
            finger=SimpleNamespace(points_local=lambda: np.zeros((2, 3))),
            max_open_m=0.075, steepest_max_tilt_deg=40.0,
            steepest_step_deg=5.0, steepest_square_ratio=1.3,
            max_joint_vel=0.9)

    def _cand_res(self, axis):
        cand = AttitudeCandidate(
            source="param", source_kind="param", variant_key=f"p|{axis}",
            order=0, family="side", tilt_deg=80.0, heading_offset_deg=0.0,
            open_axis=axis, dir_label="outward",
            T_grasp=np.eye(4), T_pre=np.eye(4), prior_q=None,
            pregrasp_offset_m=0.045, pre_min_m=0.045)
        res = CandidateResult(cand=cand, feasible=True,
                              q_pre=np.zeros(6), q_g=np.zeros(6), q_m=np.zeros(6))
        return cand, res

    def test_opening_term_tracks_extent(self):
        from utils.attitude_candidates import compute_terms
        ctx = self._terms_ctx()
        cand, res = self._cand_res("short")
        t_short = compute_terms(cand, res, ctx, np.zeros(6), None, ScorePolicy())
        cand, res = self._cand_res("long")
        t_long = compute_terms(cand, res, ctx, np.zeros(6), None, ScorePolicy())
        self.assertAlmostEqual(t_short["opening_pen"], 0.026 / 0.075, places=6)
        self.assertAlmostEqual(t_long["opening_pen"], 0.061 / 0.075, places=6)

    def test_narrow_scores_lower_under_prefer_side(self):
        from utils.attitude_candidates import compute_terms
        ctx = self._terms_ctx()
        att = _att(weights=dict(WEIGHTS_SIDE))
        policy = to_score_policy(att)
        self.assertGreater(policy.w_opening_pen, 0.0)
        cand, res = self._cand_res("short")
        s_short = score_total(
            compute_terms(cand, res, ctx, np.zeros(6), None, policy), policy)
        cand, res = self._cand_res("long")
        s_long = score_total(
            compute_terms(cand, res, ctx, np.zeros(6), None, policy), policy)
        self.assertLess(s_short, s_long)

    def test_zero_weight_is_bit_identical(self):
        # prefer_top/balanced keep opening_pen 0 -> scored output unchanged.
        policy = ScorePolicy()
        terms = {"dmax_norm": 0.1, "dsum_norm": 0.2, "path_norm": 0.3,
                 "margin_pen": 0.4, "sing_pen": 0.5, "opening_pen": 0.9}
        before = score_total({k: v for k, v in terms.items()
                              if k != "opening_pen"}, policy)
        self.assertAlmostEqual(score_total(terms, policy), before, places=12)


class AltSeedTests(unittest.TestCase):
    """_try_ik alternative taught seed: prior_q with J1 = j1_needed."""

    J1N = 0.30

    def _check(self, ok_primary=False, ok_alt=True, r1="no_ik", r2="no_ik"):
        calls = []
        def check(T, seed):
            calls.append(np.asarray(seed, dtype=np.float64).copy())
            if len(calls) == 1:
                check.last_reason = r1
                return np.zeros(6) if ok_primary else None
            check.last_reason = r2
            return np.full(6, 0.7) if ok_alt else None
        check.last_reason = ""
        return check, calls

    PRIOR = np.array([0.55, 1.2, 1.1, 0.2, 0.9, -0.4])
    SEED = np.array([-1.0, 1.0, 1.0, 0.0, 0.5, 0.0])
    T = np.eye(4)

    def test_primary_seed_wins_first(self):
        check, calls = self._check(ok_primary=True)
        q, alt, why = _try_ik(check, self.T, self.SEED,
                              j1_needed=self.J1N, prior_q=self.PRIOR)
        self.assertIsNotNone(q)
        self.assertFalse(alt)
        self.assertEqual(len(calls), 1)

    def test_alt_taught_seed_rescues(self):
        check, calls = self._check()
        q, alt, why = _try_ik(check, self.T, self.SEED,
                              j1_needed=self.J1N, prior_q=self.PRIOR)
        self.assertIsNotNone(q)
        self.assertTrue(alt)
        self.assertEqual(len(calls), 2)
        # alt seed = taught config with J1 corrected to the needed azimuth
        self.assertAlmostEqual(calls[1][0], self.J1N)
        np.testing.assert_allclose(calls[1][1:], self.PRIOR[1:])

    def test_no_prior_single_seed_behaviour(self):
        check, calls = self._check()
        q, alt, why = _try_ik(check, self.T, self.SEED, j1_needed=self.J1N)
        self.assertIsNone(q)
        self.assertEqual(len(calls), 1)          # non-template: unchanged
        self.assertEqual(why, "no_ik")

    def test_failure_reasons_surface(self):
        check, calls = self._check(ok_alt=False, r1="no_ik", r2="limit J3")
        q, alt, why = _try_ik(check, self.T, self.SEED,
                              j1_needed=self.J1N, prior_q=self.PRIOR)
        self.assertIsNone(q)
        self.assertIn("no_ik", why)
        self.assertIn("alt_seed limit J3", why)

    def test_validate_candidate_marks_alt_seed(self):
        """End-to-end through validate_candidate: a template candidate whose
        pregrasp only solves from the taught seed is feasible + flagged."""
        check, calls = self._check()
        ctx = AttitudeContext(
            target=np.zeros(3), open_xy=np.array([1.0, 0.0, 0.0]),
            j1_azimuth=0.0, z_floor_m=0.0, min_base_z_m=-0.01,
            fingertip_clearance_m=0.005, pregrasp_offset_m=0.045,
            insertion_depth_m=0.026, fingertip_beyond_tcp_m=0.0,
            grasp=SimpleNamespace(jaw_width_m=0.026, object_length_m=0.061),
            table_z_fn=lambda x, y: 0.0, z_top=0.035,
            block_frame=None, ik_cfg={},
            finger=SimpleNamespace(points_local=lambda: np.zeros((2, 3))),
            max_open_m=0.075, steepest_max_tilt_deg=40.0,
            steepest_step_deg=5.0, steepest_square_ratio=1.3,
            max_joint_vel=0.9, j1_needed_rad=self.J1N)
        cand = AttitudeCandidate(
            source="side_long", source_kind="template", variant_key="t|0",
            order=0, family="top", tilt_deg=0.0, heading_offset_deg=0.0,
            open_axis="", dir_label="",
            T_grasp=np.eye(4), T_pre=np.eye(4), prior_q=self.PRIOR,
            pregrasp_offset_m=0.045, pre_min_m=0.045,
            template=SimpleNamespace(jaw_axis="short", is_side=False))
        res = validate_candidate(
            cand, ctx, _att(), ik_check=check, q_seed=self.SEED, kin=None,
            policy=to_score_policy(_att()))
        self.assertTrue(res.feasible)
        self.assertTrue(res.alt_seed)
        self.assertAlmostEqual(calls[1][0], self.J1N)
        np.testing.assert_allclose(calls[1][1:], self.PRIOR[1:])


class ParamSweepOffsetTests(unittest.TestCase):
    """2026-11-22 task book T1/T2: param_sweep gains pregrasp_offset_m and
    forward_push_m — validated in parse_attitude_config, applied by
    iter_param_candidates to _poses_for_rotation + candidate metadata."""

    def _sweep(self, **over):
        base = {
            "tilt_deg": [55.0, 65.0, 5.0],
            "heading_offset_deg": [-15.0, 15.0, 15.0],
            "open_axes": ["short", "long"],
            "try_inward": False,
            "pregrasp_offset_m": 0.050,
            "forward_push_m": 0.012,
        }
        base.update(over)
        return base

    def _g(self, sweep):
        g = dict(GCFG)
        g["attitude_select"] = {
            "mode": "scored",
            "weights": dict(WEIGHTS_TOP),
            "param_sweep": sweep,
        }
        return g

    def test_parse_picks_up_optional_fields(self):
        cfg = parse_attitude_config(self._g(self._sweep()))
        self.assertAlmostEqual(cfg.param_sweep["pregrasp_offset_m"], 0.050)
        self.assertAlmostEqual(cfg.param_sweep["forward_push_m"], 0.012)

    def test_parse_defaults(self):
        # absent both -> offset falls back to ctx at iter time, push is 0.0
        cfg = parse_attitude_config(self._g({
            "tilt_deg": [60.0, 60.0, 5.0],
            "heading_offset_deg": [0.0, 0.0, 15.0],
            "open_axes": ["short"], "try_inward": False}))
        self.assertIsNone(cfg.param_sweep["pregrasp_offset_m"])
        self.assertEqual(cfg.param_sweep["forward_push_m"], 0.0)
        # explicit null offset is legal (same as absent)
        cfg2 = parse_attitude_config(self._g(self._sweep(
            pregrasp_offset_m=None)))
        self.assertIsNone(cfg2.param_sweep["pregrasp_offset_m"])

    def test_illegal_values_raise(self):
        for key, bad in (
                ("pregrasp_offset_m", -0.01),
                ("pregrasp_offset_m", 0.0),
                ("pregrasp_offset_m", True),
                ("pregrasp_offset_m", "abc"),
                ("pregrasp_offset_m", float("nan")),
                ("forward_push_m", -0.001),
                ("forward_push_m", False),
                ("forward_push_m", "x"),
                ("forward_push_m", float("inf"))):
            with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                parse_attitude_config(self._g(self._sweep(**{key: bad})))

    def test_offset_reaches_poses(self):
        """pregrasp_offset_m=0.050 -> ||T_g[:3,3]-T_p[:3,3]|| == 0.050 on
        every generated param candidate; forward_push shifts the grasp
        point horizontally by push*sin(tilt)."""
        from utils.attitude_candidates import _ctx_from_legacy_info
        grasp, depth, K, T_cb = _cell()
        g6_leg, _p6, info = build_base_frame_grasp(
            grasp, depth, K, T_cb, **_legacy_kwargs(IK_CHECK, Q_SEED))
        self.assertIsNotNone(g6_leg)
        ctx = _ctx_from_legacy_info(
            grasp, depth, K, T_cb, info,
            table_z_fn=lambda x, y: 0.0,
            table_z_m=float(GCFG.get("table_z_m", 0.0)),
            min_base_z_m=float(GCFG.get("min_base_z_m", -0.01)),
            fingertip_clearance_m=float(GCFG.get("fingertip_clearance_m", 0.005)),
            pregrasp_offset_m=0.08, insertion_depth_m=0.026,
            fingertip_beyond_tcp_m=0.0, erode_px=3, top_band_m=0.008,
            min_cloud_points=30, ik_cfg=IK_CFG, grasp_cfg=GCFG,
            steepest_max_tilt_deg=40.0, steepest_step_deg=5.0,
            steepest_square_ratio=1.3, steepest_max_open_m=0.075,
            max_joint_vel=0.9, log=lambda *a, **k: None)
        cands = [c for c in generate_candidates(
            ctx, _att(param_sweep=self._sweep()))
            if c.source_kind == "param"]
        self.assertTrue(cands)
        for c in cands:
            self.assertAlmostEqual(
                float(np.linalg.norm(
                    c.T_grasp[:3, 3] - c.T_pre[:3, 3])), 0.050, places=9,
                msg=f"{c.variant_key} pregrasp offset")
            self.assertAlmostEqual(c.pregrasp_offset_m, 0.050)
        # forward push: the same sweep with push=0 must produce exactly the
        # same orientations but grasp xy shifted by 0.012*sin(tilt).
        no_push = {c.variant_key: c for c in generate_candidates(
            ctx, _att(param_sweep=self._sweep(forward_push_m=0.0)))
            if c.source_kind == "param"}
        self.assertEqual(set(no_push), {c.variant_key for c in cands})
        for c in cands:
            c0 = no_push[c.variant_key]
            dp = c.T_grasp[:3, 3] - c0.T_grasp[:3, 3]
            self.assertAlmostEqual(
                float(np.linalg.norm(dp[:2])),
                0.012 * math.sin(math.radians(c.tilt_deg)), places=9,
                msg=f"{c.variant_key} forward push")
            self.assertAlmostEqual(float(dp[2]), 0.0, places=12)


class HeadingFallbackTests(unittest.TestCase):
    """2026-11-22 --side S6 task book T2: the main pool is locked to
    heading_offset_deg=0° (正对短轴推进). The optional
    fallback_heading_offset_deg sweep (±15°) generates a supplementary
    short-axis pool ONLY when no feasible non-top 'short' candidate
    survives the main-pool validation + side gates."""

    def _sweep(self, **over):
        # PARSED param_sweep values (what parse_attitude_config stores —
        # _range_spec output lists, NOT raw [lo,hi,step] yaml triples).
        base = {
            "tilt_deg": [55.0, 60.0, 65.0],
            "heading_offset_deg": [0.0],
            "fallback_heading_offset_deg": [-15.0, 0.0, 15.0],
            "open_axes": ["short", "long"],
            "try_inward": False,
            "pregrasp_offset_m": 0.062,
            "forward_push_m": 0.012,
        }
        base.update(over)
        return base

    def _g(self, sweep):
        g = dict(GCFG)
        g["attitude_select"] = {
            "mode": "scored",
            "weights": dict(WEIGHTS_SIDE),
            "param_sweep": sweep,
        }
        return g

    def test_parse_fallback_spec(self):
        raw = {
            "tilt_deg": [55.0, 65.0, 5.0],
            "heading_offset_deg": [0.0, 0.0, 15.0],
            "fallback_heading_offset_deg": [-15.0, 15.0, 15.0],
            "open_axes": ["short", "long"],
        }
        cfg = parse_attitude_config(self._g(raw))
        self.assertEqual(cfg.param_sweep["fallback_heading_offset_deg"],
                         [-15.0, 0.0, 15.0])
        self.assertEqual(cfg.param_sweep["heading_offset_deg"], [0.0])
        cfg2 = parse_attitude_config(self._g({
            "tilt_deg": [55.0, 65.0, 5.0],
            "heading_offset_deg": [0.0, 0.0, 15.0],
            "open_axes": ["short"]}))
        self.assertIsNone(cfg2.param_sweep["fallback_heading_offset_deg"])

    def test_zero_heading_primary_no_fallback(self):
        """h=0 non-top short is feasible on the default cell -> the
        fallback pool must NOT fire: heading_fallback_used is False and no
        param candidate carries a non-zero heading."""
        grasp, depth, K, T_cb = _cell()
        g6, p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb,
            **_select_kwargs(IK_CHECK, Q_SEED,
                             _att(param_sweep=self._sweep(),
                                  weights=dict(WEIGHTS_SIDE))))
        at = info["attitude_select"]
        self.assertFalse(at["heading_fallback_used"])
        for c in at["candidates"]:
            if c["source_kind"] != "param":
                continue
            self.assertAlmostEqual(float(c["heading_offset_deg"]), 0.0,
                                   places=9,
                                   msg=f"non-zero heading without fallback: {c['variant_key']}")
        self.assertIsNotNone(g6)

    def test_fallback_fires_when_zero_heading_short_infeasible(self):
        """A side gate that kills every h=0 / non-param non-top candidate
        forces the ±15° supplementary short pool — validated + side-gated
        like the rest — and the winner is a non-top |h|=15 'short' param
        candidate."""
        from types import SimpleNamespace as _SN
        import utils.side_gates as _sg

        side = _SN(planner=None, collision_enabled=False,
                   collision_status="unchecked")

        def _fake_gate(r, ctx, att_cfg, side, **kw):
            ok = (abs(float(r.cand.heading_offset_deg)) > 1e-9
                  and r.cand.source_kind == "param")
            return {
                "ok": ok,
                "detail": {},
                "dead_stage": "" if ok else "side_gate",
                "dead_reason": "" if ok else "h0 / non-param blocked",
            }

        grasp, depth, K, T_cb = _cell()
        with mock.patch.object(_sg, "check_side_candidate",
                               side_effect=_fake_gate):
            g6, p6, info = select_attitude_grasp(
                grasp, depth, K, T_cb,
                **_select_kwargs(IK_CHECK, Q_SEED,
                                 _att(param_sweep=self._sweep(),
                                      weights=dict(WEIGHTS_SIDE)),
                                 side=side))
        at = info["attitude_select"]
        self.assertTrue(at["heading_fallback_used"])
        fb_cands = [c for c in at["candidates"]
                    if c["source_kind"] == "param"
                    and abs(float(c["heading_offset_deg"])) > 1e-9]
        self.assertTrue(fb_cands, "fallback pool must append ±15 candidates")
        for c in fb_cands:
            self.assertEqual(c["open_axis"], "short",
                             "fallback only tops up the short axis")
            self.assertAlmostEqual(abs(float(c["heading_offset_deg"])), 15.0,
                                   places=6)
        feas_fb = [c for c in fb_cands
                   if c["feasible"] and is_non_top(c["family"])]
        self.assertTrue(feas_fb, "±15° fallback must yield a feasible non-top short")
        self.assertIsNotNone(g6)
        top_rank = at["ranking"][0]
        self.assertIn(top_rank["family"], ("side", "oblique"))
        self.assertAlmostEqual(
            abs(float(top_rank["heading_offset_deg"])), 15.0, places=6,
            msg="winner must be a ±15° fallback short candidate")
        self.assertEqual(top_rank["open_axis"], "short")


class PostGraspPullbackLiftTests(unittest.TestCase):
    """Far-reach post-grasp lift fallback (20261201-145514 held_low fix) & UI prompt."""

    def test_pullback_fallback_when_straight_up_fails(self):
        from utils.safe_exit import _feasible_lift6d

        pose = (0.58, -0.28, 0.02, 0.0, 0.96, -0.49)
        r0 = math.hypot(pose[0], pose[1])

        def ik_far(T, q_seed):
            r = math.hypot(float(T[0, 3]), float(T[1, 3]))
            # Straight-up keeps r == r0 -> unreachable; radial pullback shrinks r
            if r >= r0 - 0.010:
                return None
            return np.asarray(q_seed, dtype=np.float64)

        self.assertIsNone(_feasible_lift6d(ik_far, np.zeros(6), pose, 0.08))
        out = _feasible_lift6d(
            ik_far, np.zeros(6), pose, 0.08, allow_pullback=True,
        )
        self.assertIsNotNone(out)
        self.assertGreaterEqual(out[2] - pose[2], 0.030 - 1e-6)
        self.assertLess(math.hypot(out[0], out[1]), r0)

    def test_pre6d_retract_fallback_and_min_dz_guard(self):
        from utils.safe_exit import _feasible_lift6d

        pose = (0.58, -0.28, 0.02, 0.0, 0.96, -0.49)
        pre_ok = (0.52, -0.24, 0.09, 0.0, 0.96, -0.49)
        pre_low = (0.52, -0.24, 0.04, 0.0, 0.96, -0.49)  # dz = 20mm < 30mm

        def ik_only_pre_path(T, q_seed):
            # Reject pure radial line (same angle & exact dr in 15..40mm) unless z >= 0.055
            if float(T[2, 3]) < 0.050:
                return None
            # Only allow near the pre_ok ray (where x <= 0.56 and z >= 0.052)
            if float(T[0, 3]) <= 0.56 and float(T[2, 3]) >= 0.052:
                return np.asarray(q_seed, dtype=np.float64)
            return None

        out = _feasible_lift6d(
            ik_only_pre_path, np.zeros(6), pose, 0.08,
            allow_pullback=True, pre6d=pre_ok,
        )
        self.assertIsNotNone(out)
        self.assertGreaterEqual(out[2] - pose[2], 0.030 - 1e-6)

        # When both straight-up and radial pullback fail, and pre6d dz < 30mm, stay None
        self.assertIsNone(_feasible_lift6d(
            lambda T, q: None, np.zeros(6), pose, 0.08,
            allow_pullback=True, pre6d=pre_low,
        ))

    def test_execute_grasp_uses_pullback_lift_to_clear_held_low(self):
        ctrl = ExecuteGraspLiftTests._Ctrl()
        drv = ExecuteGraspLiftTests._Drv()
        grasp = (0.58, -0.28, 0.02, 0.0, 0.96, -0.49)
        pre = (0.54, -0.25, 0.09, 0.0, 0.96, -0.49)
        ready = {"x": 0.27, "y": -0.12, "z": 0.30, "roll": 0.0, "pitch": 0.7, "yaw": -0.43}
        T_actual = pose6d_to_mat4(*grasp)
        drv.get_tcp_pose = lambda: T_actual.copy()
        r0 = math.hypot(grasp[0], grasp[1])

        def ik_far(T, q_seed):
            if math.hypot(float(T[0, 3]), float(T[1, 3])) >= r0 - 0.010:
                return None
            return np.asarray(q_seed, dtype=np.float64)

        held = []
        rep = {}
        ready_calls = []
        with mock.patch.object(gf, "_wait_motion"), \
             mock.patch.object(gf, "_lift_ik_check",
                               return_value=(ik_far, np.zeros(6))), \
             mock.patch.object(gf, "_move_ready_g",
                               lambda *a, **k: ready_calls.append(a)):
            ok = gf._execute_grasp(
                ctrl, drv, grasp, pre, ready,
                dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                held_out=held, post_grasp_lift=True, exec_report=rep,
            )
        self.assertTrue(ok)
        self.assertFalse(held)
        self.assertFalse(rep["held_low"])
        self.assertTrue(ready_calls)
        self.assertGreaterEqual(rep["post_grasp_lift_dz_m"], 0.030 - 1e-6)

    def test_145514_real_urdf_regression_pullback_lifts(self):
        from utils.safe_exit import _feasible_lift6d

        ik_5deg, _ = _ik_chain_for_plan(
            None, READY_CFG, min_joint_margin_rad=math.radians(5.0),
        )
        cur6d = (0.581748, -0.276527, 0.020448, 0.0, 0.959931, -0.491862)
        pre6d = (0.541653, -0.251730, 0.089217, 0.0, 0.959931, -0.491862)
        q_end = np.radians([24.85, 160.58, 151.42, -46.23, -1.78, -2.57])

        # Old straight-up only behavior fails on 145514 actual boundary pose
        self.assertIsNone(_feasible_lift6d(ik_5deg, q_end, cur6d, 0.080))
        # Pullback lift succeeds with >=30mm vertical lift & inward radial move
        out = _feasible_lift6d(
            ik_5deg, q_end, cur6d, 0.080, allow_pullback=True, pre6d=pre6d,
        )
        self.assertIsNotNone(out)
        self.assertGreaterEqual(out[2] - cur6d[2], 0.030 - 1e-6)
        self.assertLess(
            math.hypot(out[0], out[1]),
            math.hypot(cur6d[0], cur6d[1]),
        )

    def test_frozen_held_low_banner_drawn(self):
        from utils.live_ui import render_live_preview

        bg = np.zeros((240, 640, 3), dtype=np.uint8)
        recorded = []

        class _FakeCv:
            FONT_HERSHEY_SIMPLEX = 0
            def putText(self, img, text, *args, **kwargs):
                recorded.append(text)
            def resize(self, img, *args, **kwargs):
                return img

        render_live_preview(
            color_bgr=bg,
            frozen=True,
            last_display=bg,
            last_grasps=[],
            best_live=None,
            need_ready=True,
            j1_soft_active=False,
            j1_teach_session=None,
            fps_value=30.0,
            T_hand_eye=None,
            grasp_driver=None,
            cfg=CFG,
            estop_warn="",
            display_scale=1.0,
            cam_to_base_fn=lambda *a: None,
            render_display_fn=lambda *a, **k: bg,
            cv2_mod=_FakeCv(),
        )
        self.assertIn("[FROZEN]", recorded)
        self.assertTrue(any("HELD LOW" in t for t in recorded))


if __name__ == "__main__":
    unittest.main()
