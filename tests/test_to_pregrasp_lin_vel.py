"""Offline tests for grasp_pipeline.grasp.to_pregrasp_lin_vel_m_s.

The configured TCP linear speed turns the fixed 2.0 s to-pregrasp nominal
into dist(current_TCP->pregrasp6d)/speed — still floored by
plan_safe_duration's joint-velocity check (it can only EXTEND). null
preserves the legacy behaviour byte-for-byte. Symmetric to
tests/test_descend_lin_vel.py.

Run: python -m unittest tests/test_to_pregrasp_lin_vel.py
"""

import inspect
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

from utils.grasp_flow import (  # noqa: E402
    TO_PREGRASP_NOMINAL_S,
    _attempt_close,
    _execute_grasp,
    _retry_grasp,
    parse_to_pregrasp_lin_vel_m_s,
    parse_to_pregrasp_scales,
    to_pregrasp_nominal_s,
)
from utils.camera_utils import load_config  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402
import utils.grasp_flow as gf  # noqa: E402

START6D = (0.25, -0.10, 0.1441, 0.0, 0.7, -0.78)   # current TCP, 44.1 mm above pre
PRE6D = (0.25, -0.10, 0.10, 0.0, 0.7, -0.78)
GRASP6D = (0.25, -0.10, 0.055, 0.0, 0.7, -0.78)    # 45 mm descend, same rpy


class ParseTests(unittest.TestCase):
    def test_null_and_absent_map_to_none(self):
        self.assertIsNone(parse_to_pregrasp_lin_vel_m_s({}))
        self.assertIsNone(parse_to_pregrasp_lin_vel_m_s(None))
        self.assertIsNone(parse_to_pregrasp_lin_vel_m_s(
            {"to_pregrasp_lin_vel_m_s": None}))

    def test_positive_value_parses(self):
        self.assertAlmostEqual(
            parse_to_pregrasp_lin_vel_m_s({"to_pregrasp_lin_vel_m_s": 0.10}), 0.10)

    def test_illegal_values_raise(self):
        for bad in (0.0, -0.05, "fast", float("nan"), float("inf"), True):
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                parse_to_pregrasp_lin_vel_m_s({"to_pregrasp_lin_vel_m_s": bad})


class NominalTests(unittest.TestCase):
    def test_none_is_legacy_2p0(self):
        # null -> the pre-change fixed nominal; also the _execute_grasp
        # fallback when the TCP pose or the safety check cannot run.
        self.assertEqual(TO_PREGRASP_NOMINAL_S, 2.0)
        self.assertEqual(to_pregrasp_nominal_s(START6D, PRE6D, None), 2.0)
        self.assertEqual(to_pregrasp_nominal_s(START6D, PRE6D), 2.0)

    def test_nominal_from_cartesian_distance(self):
        # 44.1 mm at 100 mm/s -> 0.441 s, not the fixed 2.0 s that parked
        # J1 at ~0.045 rad/s inside the stick-slip band.
        self.assertAlmostEqual(
            to_pregrasp_nominal_s(START6D, PRE6D, 0.10), 0.0441 / 0.10, places=9)
        # xy offsets count too — it is the real current->pregrasp distance.
        s6 = (0.28, -0.07, 0.136, 0.0, 0.7, -0.78)
        p6 = (0.25, -0.10, 0.10, 0.0, 0.7, -0.78)
        dist = math.hypot(0.03, math.hypot(0.03, 0.036))
        self.assertAlmostEqual(
            to_pregrasp_nominal_s(s6, p6, 0.10), dist / 0.10, places=9)

    def test_short_distance_fast_nominal(self):
        # 10 mm at 100 mm/s -> 0.10 s: a nearby pregrasp just goes straight
        # there instead of dragging the leg out over 2.0 s.
        s6 = (0.25, -0.10, 0.11, 0.0, 0.7, -0.78)
        self.assertAlmostEqual(
            to_pregrasp_nominal_s(s6, PRE6D, 0.10), 0.10, places=9)


class WiringTests(unittest.TestCase):
    def test_all_three_grasp_functions_accept_the_option(self):
        for fn in (_attempt_close, _execute_grasp, _retry_grasp):
            params = inspect.signature(fn).parameters
            self.assertIn("to_pregrasp_lin_vel_m_s", params, fn.__name__)
            self.assertIsNone(params["to_pregrasp_lin_vel_m_s"].default)


class _Ctrl:
    """No _model/_running -> the plan_safe_duration branch is skipped, so the
    commanded duration IS the computed nominal."""
    def __init__(self):
        self.calls = []

    def move_to_traj(self, *pose, **kw):
        self.calls.append((pose, kw.get("duration", 2.0)))
        return True


class _Drv:
    def __init__(self, tcp6d=START6D):
        self._tcp = pose6d_to_mat4(*tcp6d)

    def open_gripper(self, *a, **k):
        return True

    def rest_gripper(self):
        return True

    def grasp(self):
        return True

    def get_tcp_pose(self):
        return self._tcp


class NominalReplacesDurationTests(unittest.TestCase):
    """_execute_grasp actually commands the computed nominal as the
    to-pregrasp duration (safety layer absent on the fake controller)."""

    def test_speed_config_shortens_pregrasp(self):
        ctrl, drv = _Ctrl(), _Drv()
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g"):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, {}, False,
                to_pregrasp_lin_vel_m_s=0.10)
        self.assertTrue(ok)
        (pre_pose, pre_dur), (grasp_pose, grasp_dur) = ctrl.calls
        self.assertAlmostEqual(pre_dur, 0.0441 / 0.10, places=9)
        # The descend leg keeps its own legacy nominal — untouched.
        self.assertAlmostEqual(grasp_dur, 1.5, places=9)

    def test_null_keeps_legacy_duration(self):
        ctrl, drv = _Ctrl(), _Drv()
        with mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g"):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, {}, False,
                to_pregrasp_lin_vel_m_s=None)
        self.assertTrue(ok)
        (pre_pose, pre_dur), _ = ctrl.calls
        self.assertAlmostEqual(pre_dur, 2.0, places=9)


class PregraspScaleTests(unittest.TestCase):
    def test_parse_defaults_and_bounds(self):
        for cfg in (None, {}, {"to_pregrasp_vel_scale": None,
                               "to_pregrasp_jerk_scale": None}):
            out = parse_to_pregrasp_scales(cfg)
            self.assertEqual(out, {"vel_scale": 1.0, "jerk_scale": 1.0})
        out = parse_to_pregrasp_scales(
            {"to_pregrasp_vel_scale": 1.25, "to_pregrasp_jerk_scale": 2.5})
        self.assertEqual(out, {"vel_scale": 1.25, "jerk_scale": 2.5})
        for key, bad_vals in (
            ("to_pregrasp_vel_scale", (0.0, -0.5, 2.1, True, float("nan"), "1")),
            ("to_pregrasp_jerk_scale", (0.0, -1.0, 5.1, True, float("inf"), "2")),
        ):
            for bad in bad_vals:
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    parse_to_pregrasp_scales({key: bad})

    def test_shipped_default_yaml_values(self):
        cfg = load_config(GRASP_ROOT / "config" / "default.yaml")
        g = cfg["grasp_pipeline"]["grasp"]
        self.assertAlmostEqual(parse_to_pregrasp_lin_vel_m_s(g), 0.30)
        self.assertEqual(
            parse_to_pregrasp_scales(g),
            {"vel_scale": 1.75, "jerk_scale": 3.5},
        )

    def test_execute_grasp_signature_defaults(self):
        params = inspect.signature(_execute_grasp).parameters
        self.assertEqual(params["to_pregrasp_vel_scale"].default, 1.0)
        self.assertEqual(params["to_pregrasp_jerk_scale"].default, 1.0)

    def test_execute_grasp_scales_pregrasp_only_not_descend(self):
        ctrl, drv = _Ctrl(), _Drv()
        v_base = np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5], dtype=np.float64)
        j_base = np.array([5.6, 12.1, 7.4, 7.5, 12.2, 9.2], dtype=np.float64)
        ptp_calls = []
        close_calls = []

        def fake_ptp(controller, grasp_driver, T_goal, **kw):
            ptp_calls.append(kw)
            return True

        def fake_close(controller, grasp_driver, grasp6d, pre6d, *a, **kw):
            close_calls.append({"max_joint_vel": kw.get("max_joint_vel"),
                                "max_joint_jerk": kw.get("max_joint_jerk"),
                                "args": a})
            return {"ok": True, "status": "holding"}

        with mock.patch.object(gf, "_pregrasp_ptp", side_effect=fake_ptp), \
                mock.patch.object(gf, "_attempt_close", side_effect=fake_close), \
                mock.patch.object(gf, "_wait_motion"), \
                mock.patch.object(gf, "_move_ready_g"):
            ok = _execute_grasp(
                ctrl, drv, GRASP6D, PRE6D, {}, False,
                max_joint_vel=v_base,
                max_joint_jerk=j_base,
                pregrasp_joint_ptp=True,
                to_pregrasp_lin_vel_m_s=0.15,
                to_pregrasp_vel_scale=1.25,
                to_pregrasp_jerk_scale=2.5,
            )
        self.assertTrue(ok)
        self.assertEqual(len(ptp_calls), 1)
        np.testing.assert_allclose(ptp_calls[0]["max_joint_vel"], v_base * 1.25)
        np.testing.assert_allclose(ptp_calls[0]["max_joint_jerk"], j_base * 2.5)
        self.assertEqual(len(close_calls), 1)
        np.testing.assert_allclose(close_calls[0]["max_joint_vel"], v_base)
        np.testing.assert_allclose(close_calls[0]["max_joint_jerk"], j_base)


if __name__ == "__main__":
    unittest.main()
