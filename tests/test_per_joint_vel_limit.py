"""Offline tests for per-joint max_joint_vel (SWE task 2026-11-20).

plan_safe_duration / get_max_joint_vel accept a positive scalar (legacy
uniform cap, bit-identical results) or a length-6 array of finite positive
per-joint caps — slow rs-06 big arm J1-J3 at 0.9 rad/s (reuses
ik_candidates.motion.exec_joint_vel), fast rs-00 wrist J4-J6 at 1.5 rad/s
(aligned with motion_smoothing.vel_ff_max). The ~83 deg wrist turn on the
lateral observe->pregrasp leg used to drag the whole move past 3 s.

Also regresses the default.yaml settings: yolo cuda:0,
rest_settle.still_deg [0.5]*6, and verified auto-poweroff (confirm_before_poweroff false).

Run: python -m unittest tests/test_per_joint_vel_limit.py
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(GRASP_ROOT.parent / "reBotArm_control_py"))

from utils.camera_utils import load_config  # noqa: E402
from utils.grasp_flow import get_max_joint_vel, get_max_joint_jerk  # noqa: E402
from utils.smooth_motion import plan_safe_duration  # noqa: E402

N = 20  # plan_safe_duration default sampling


def _traj_ik(dq_deg, n_samples=N):
    """Fake ik_check returning a linear joint ramp q0 + u*dq — deterministic
    per-joint displacement for the 20-pt sampling loop."""
    dq = np.radians(np.asarray(dq_deg, dtype=np.float64))
    calls = {"i": 0}

    def ik_check(_T, _q):
        u = calls["i"] / float(n_samples - 1)
        calls["i"] += 1
        return u * dq

    return ik_check, dq


def _dur(dq_deg, max_joint_vel, nominal_s=1.0):
    ik_check, _dq = _traj_ik(dq_deg)
    dur, info = plan_safe_duration(
        ik_check, np.zeros(6), np.eye(4), np.eye(4),
        nominal_s=nominal_s, max_joint_vel=max_joint_vel, n_samples=N)
    return dur, info


class ScalarCompatTests(unittest.TestCase):
    """1) Scalar input must stay bit-identical to the pre-change behaviour."""

    def test_scalar_vs_uniform_array_bitwise(self):
        dq = [15.0, 60.0, 30.0, 82.7, 10.0, 8.0]
        dur_s, info_s = _dur(dq, 0.9)
        dur_v, info_v = _dur(dq, [0.9] * 6)
        dur_a, info_a = _dur(dq, np.full(6, 0.9))
        self.assertEqual(dur_s, dur_v)
        self.assertEqual(dur_s, dur_a)
        self.assertEqual(info_s, info_v)   # whole dict, float bits identical
        self.assertEqual(info_s, info_a)

    def test_null_config_falls_back_to_exec_joint_vel(self):
        # null -> grasp_pipeline.grasp.ik_candidates.motion.exec_joint_vel
        # (default 0.9); the legacy top-level ik_candidates.motion path still
        # works when the nested key is absent.
        self.assertEqual(get_max_joint_vel(
            {"robot": {"motion_limits": {"max_joint_vel_rad_s": None}}}), 0.9)
        self.assertEqual(get_max_joint_vel({}), 0.9)
        self.assertEqual(get_max_joint_vel({"robot": {}}), 0.9)
        self.assertAlmostEqual(get_max_joint_vel({
            "robot": {"motion_limits": {"max_joint_vel_rad_s": None}},
            "grasp_pipeline": {"grasp": {"ik_candidates": {
                "motion": {"exec_joint_vel": 0.7}}}}}), 0.7)
        self.assertAlmostEqual(get_max_joint_vel({
            "robot": {"motion_limits": {"max_joint_vel_rad_s": None}},
            "ik_candidates": {"motion": {"exec_joint_vel": 0.66}}}), 0.66)

    def test_scalar_config_returns_float(self):
        out = get_max_joint_vel(
            {"robot": {"motion_limits": {"max_joint_vel_rad_s": 1.2}}})
        self.assertIsInstance(out, float)
        self.assertAlmostEqual(out, 1.2)


class WristDominantSpeedupTests(unittest.TestCase):
    """2) Big-arm micro-move + big wrist turn: the vector cap shortens the
    leg ~40% while every joint keeps its own ceiling."""

    DQ = [15.0, 2.0, 3.0, 82.7, 5.0, 4.0]     # deg: J1 15, wrist J4 ~83
    VEC = [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]

    def test_wrist_leg_shortens(self):
        dur_s, info_s = _dur(self.DQ, 0.9)
        dur_v, info_v = _dur(self.DQ, self.VEC)
        # J4 dominates: 1.875 * 82.7deg / 0.9 = ~3.01 s scalar, ~1.80 s vector
        self.assertAlmostEqual(dur_s, 1.875 * math.radians(82.7) / 0.9, places=4)
        self.assertAlmostEqual(dur_v, 1.875 * math.radians(82.7) / 1.5, places=4)
        self.assertEqual(info_s["worst_joint_name"], "J4")
        self.assertEqual(info_v["worst_joint_name"], "J4")
        self.assertLessEqual(dur_v / dur_s, 0.61)      # ~40% shorter
        # per-joint peaks under the vector cap: J4<=1.5, J1-J3<=0.9
        dq = np.radians(np.asarray(self.DQ, dtype=np.float64))
        peaks_v = 1.875 * dq / dur_v
        self.assertTrue(np.all(peaks_v[:3] <= 0.9 + 1e-9))
        self.assertTrue(np.all(peaks_v[3:] <= 1.5 + 1e-9))
        self.assertLessEqual(info_v["max_joint_vel_final"], 1.5 + 1e-9)
        # and the scalar cap held every joint at <=0.9
        self.assertLessEqual(info_s["max_joint_vel_final"], 0.9 + 1e-9)


class ArmDominantSafetyTests(unittest.TestCase):
    """3) Big-arm-dominated leg: the wrist cap never loosens J1-J3."""

    DQ = [5.0, 60.0, 5.0, 20.0, 5.0, 5.0]      # deg: J2 60 dominates
    VEC = [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]

    def test_arm_leg_duration_unchanged(self):
        dur_s, info_s = _dur(self.DQ, 0.9)
        dur_v, info_v = _dur(self.DQ, self.VEC)
        self.assertEqual(dur_s, dur_v)          # J2 at 0.9 decides both
        self.assertEqual(info_s, info_v)
        self.assertEqual(info_v["worst_joint_name"], "J2")


class AttitudeChainTests(unittest.TestCase):
    """4) select_attitude_grasp with a (6,) ndarray: no float() TypeError,
    the 20-pt leg path sampling still runs to completion."""

    @classmethod
    def setUpClass(cls):
        from types import SimpleNamespace
        from utils.attitude_candidates import kinematics_for
        from utils.grasp_flow import _ik_chain_for_plan
        cfg = load_config(GRASP_ROOT / "config" / "default.yaml")
        cls.GCFG = dict(cfg["grasp_pipeline"]["grasp"])
        cls.IK_CFG = dict(cls.GCFG.get("ik_candidates") or {})
        ready = cfg["robot"]["ready_pose"]
        # SimpleNamespace container: a bare function stored on the class would
        # bind as a method on self.* access and break the ik_check(T, q) call.
        ik_check, q_seed = _ik_chain_for_plan(
            None, ready, min_joint_margin_rad=math.radians(10.0))
        cls.chain = SimpleNamespace(ik_check=ik_check, q_seed=q_seed)
        cls.KIN = kinematics_for()

    def test_select_attitude_grasp_accepts_vector(self):
        from utils.attitude_candidates import (
            AttitudeConfig, select_attitude_grasp)
        from scripts.checks.ik_steepest_offline_check import _make_block_detection

        def _short_dir(az_deg, orient_deg):
            az = math.radians(az_deg)
            psi = math.atan2(math.cos(az), -math.sin(az)) + math.radians(orient_deg)
            return np.array([math.cos(psi), math.sin(psi), 0.0])

        p = np.array([0.45, 0.0, 0.035])
        grasp, depth, K, T_cb = _make_block_detection(
            p, short_dir_xy=_short_dir(0.0, 0.0),
            jaw_width_m=0.035, object_length_m=0.067)
        att = AttitudeConfig(
            mode="scored", side_min_tilt_deg=60.0, ik_margin_deg=10.0,
            param_sweep=None,
            weights={"tilt_pref": 1.0, "wrist_twist": 0.0, "branch": 0.0,
                     "path": 0.0, "margin_pen": 0.0, "sing_pen": 0.0,
                     "clear_pen": 0.0, "opening_pen": 0.0, "radial_align": 0.0},
            presets={}, finger_half_thickness_m=0.010, servo_non_top=False,
            failed_mode="penalize", failed_penalty=5.0, sv_ref=0.15,
            top_k_report=8, post_grasp_lift=True)
        gcfg = self.GCFG
        g6, p6, info = select_attitude_grasp(
            grasp, depth, K, T_cb,
            table_z_fn=lambda x, y: 0.0,
            ik_check=self.chain.ik_check, q_seed=self.chain.q_seed, kin=self.KIN,
            att_cfg=att, grasp_cfg=gcfg, ik_cfg=self.IK_CFG,
            max_joint_vel=np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5]),
            log=lambda *a, **k: None,
            measure_mode="center_pixel",
            pregrasp_offset_m=float(gcfg.get("pregrasp_offset_m", 0.08)),
            insertion_depth_m=float(gcfg.get("insertion_depth_m", 0.026)),
            table_z_m=float(gcfg.get("table_z_m", 0.0)),
            min_base_z_m=float(gcfg.get("min_base_z_m", -0.01)),
            fingertip_clearance_m=float(gcfg.get("fingertip_clearance_m", 0.005)),
            top_band_m=float(gcfg.get("top_band_m", 0.008)),
            erode_px=int(gcfg.get("mask_erode_px", 3)),
            min_cloud_points=int(gcfg.get("min_cloud_points", 30)),
            steepest_max_tilt_deg=float(gcfg.get("steepest_max_tilt_deg", 40.0)),
            steepest_step_deg=float(gcfg.get("steepest_step_deg", 5.0)),
            steepest_square_ratio=float(gcfg.get("steepest_square_ratio", 1.3)),
            steepest_max_open_m=float(gcfg.get("steepest_max_open_m", 0.075)),
            fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
            max_reach_m=0.0)
        self.assertIsNotNone(g6)
        self.assertIsNotNone(p6)
        sel = info["attitude_select"]
        self.assertTrue(sel["candidates"])
        # the 20-pt leg sampling actually ran under the vector cap
        self.assertTrue(any(c["feasible"] for c in sel["candidates"]))


class IllegalInputTests(unittest.TestCase):
    """5) Illegal config interception.

    get_max_joint_vel is the STARTUP gate: every illegal yaml value raises
    ValueError — bad scalars included. plan_safe_duration only validates the
    NEW sequence form (arrays + non-numeric scalars); a numeric scalar keeps
    the legacy max(float(v), 1e-6) clamp semantics bit-for-bit (backward-
    compat red line), so 0/-1/NaN/inf as SCALARS are not errors there."""

    BAD_SCALARS = (0, -1.0, float("nan"), float("inf"), True, "fast")
    BAD_ARRAYS = (
        [0.9] * 5, [0.9] * 7,                      # wrong length
        [0.9, 0.9, 0.9, 0.0, 1.5, 1.5],            # zero
        [0.9, 0.9, 0.9, -1.5, 1.5, 1.5],           # negative
        [0.9, 0.9, 0.9, float("nan"), 1.5, 1.5],   # NaN
        [0.9, 0.9, 0.9, float("inf"), 1.5, 1.5],   # inf
        [0.9, 0.9, 0.9, True, 1.5, 1.5],           # bool element
        ["0.9"] * 6,                               # strings
    )
    BAD_NONSCALAR = (True, "fast", None)           # not int/float -> sequence path -> ValueError

    def test_get_max_joint_vel_rejects_bad_values(self):
        for bad in self.BAD_SCALARS + self.BAD_ARRAYS:
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                get_max_joint_vel(
                    {"robot": {"motion_limits": {"max_joint_vel_rad_s": bad}}})

    def test_plan_safe_duration_rejects_bad_limits(self):
        ik = lambda T, q: np.asarray(q, dtype=np.float64)  # noqa: E731
        for bad in self.BAD_NONSCALAR + self.BAD_ARRAYS:
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                plan_safe_duration(
                    ik, np.zeros(6), np.eye(4), np.eye(4),
                    nominal_s=1.0, max_joint_vel=bad)

    def test_plan_safe_duration_scalar_keeps_legacy_clamp(self):
        # max(float(0), 1e-6) = 1e-6 -> the pre-change clamp, unchanged.
        dur, info = _dur([15.0, 2.0, 3.0, 82.7, 5.0, 4.0], 0.0)
        self.assertGreater(dur, 1e5)   # 1.875*dq/1e-6 — astronomically long
        self.assertEqual(info["worst_joint_name"], "J4")  # same as before


class DefaultYamlRegressionTests(unittest.TestCase):
    """6) The shipped default.yaml carries the 2026-11-20 changes."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(GRASP_ROOT / "config" / "default.yaml")

    def test_yolo_cuda_device(self):
        self.assertEqual(self.cfg["yolo"]["device"], "cuda:0")

    def test_rest_settle_still_deg(self):
        rs = self.cfg["robot"]["rest_settle"]
        self.assertEqual(list(rs["still_deg"]), [0.5] * 6)
        self.assertIs(rs["confirm_before_poweroff"], False)

    def test_per_joint_limits_value(self):
        out = get_max_joint_vel(self.cfg)
        self.assertIsInstance(out, np.ndarray)
        np.testing.assert_allclose(out, [0.9, 0.9, 0.9, 1.5, 1.5, 1.5])


class MaxJointJerkTests(unittest.TestCase):
    """2026-11-23 Phase-2 T2: robot.motion_limits.max_joint_jerk_rad_s3 —
    the global P75 jerk floor parser. null/omitted -> None (legacy
    unchanged); scalar -> float; length-6 array -> per-joint caps via the
    same _as_joint_vel_limits validator; every illegal value raises
    ValueError at startup."""

    P75 = [5.6, 12.1, 7.4, 7.5, 12.2, 9.2]

    def test_null_and_missing_return_none(self):
        self.assertIsNone(get_max_joint_jerk({}))
        self.assertIsNone(get_max_joint_jerk({"robot": {}}))
        self.assertIsNone(get_max_joint_jerk(
            {"robot": {"motion_limits": {"max_joint_jerk_rad_s3": None}}}))
        self.assertIsNone(get_max_joint_jerk(
            {"robot": {"motion_limits": {}}}))

    def test_scalar_returns_float(self):
        out = get_max_joint_jerk(
            {"robot": {"motion_limits": {"max_joint_jerk_rad_s3": 8.0}}})
        self.assertIsInstance(out, float)
        self.assertAlmostEqual(out, 8.0)

    def test_array_returns_per_joint_caps(self):
        out = get_max_joint_jerk(
            {"robot": {"motion_limits": {"max_joint_jerk_rad_s3": list(self.P75)}}})
        self.assertIsInstance(out, np.ndarray)
        np.testing.assert_allclose(out, self.P75)
        out2 = get_max_joint_jerk(
            {"robot": {"motion_limits": {
                "max_joint_jerk_rad_s3": np.asarray(self.P75)}}})
        np.testing.assert_allclose(out2, self.P75)

    def test_illegal_values_raise(self):
        bad = (0, -5.6, float("nan"), float("inf"), True, "fast",
               [5.6] * 5, [5.6] * 7,
               [5.6, 12.1, 0.0, 7.5, 12.2, 9.2],
               [5.6, 12.1, -7.4, 7.5, 12.2, 9.2],
               [5.6, 12.1, float("nan"), 7.5, 12.2, 9.2],
               [5.6, 12.1, float("inf"), 7.5, 12.2, 9.2],
               [5.6, 12.1, True, 7.5, 12.2, 9.2],
               ["5.6"] * 6)
        for v in bad:
            with self.assertRaises(ValueError, msg=f"bad={v!r}"):
                get_max_joint_jerk(
                    {"robot": {"motion_limits": {"max_joint_jerk_rad_s3": v}}})

    def test_default_yaml_carries_p75(self):
        cfg = load_config(GRASP_ROOT / "config" / "default.yaml")
        out = get_max_joint_jerk(cfg)
        self.assertIsInstance(out, np.ndarray)
        np.testing.assert_allclose(out, self.P75)


if __name__ == "__main__":
    unittest.main()
