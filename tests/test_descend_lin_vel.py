"""Offline tests for grasp_pipeline.grasp.descend_lin_vel_m_s (lever 1).

The configured TCP linear speed turns the fixed 1.5 s descend nominal into
dist(pre6d->grasp6d)/speed — still floored by plan_safe_duration's
joint-velocity check. null preserves the legacy behaviour byte-for-byte.

Run: python -m unittest tests/test_descend_lin_vel.py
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
    DESCEND_NOMINAL_S,
    _attempt_close,
    _execute_grasp,
    _retry_grasp,
    descend_nominal_s,
    parse_descend_lin_vel_m_s,
)
import utils.grasp_flow as gf  # noqa: E402

PRE6D = (0.25, -0.10, 0.10, 0.0, 0.7, -0.78)
GRASP6D = (0.25, -0.10, 0.055, 0.0, 0.7, -0.78)   # 45 mm descend, same rpy


class ParseTests(unittest.TestCase):
    def test_null_and_absent_map_to_none(self):
        self.assertIsNone(parse_descend_lin_vel_m_s({}))
        self.assertIsNone(parse_descend_lin_vel_m_s(None))
        self.assertIsNone(parse_descend_lin_vel_m_s(
            {"descend_lin_vel_m_s": None}))

    def test_positive_value_parses(self):
        self.assertAlmostEqual(
            parse_descend_lin_vel_m_s({"descend_lin_vel_m_s": 0.055}), 0.055)

    def test_illegal_values_raise(self):
        for bad in (0.0, -0.05, "fast", float("nan"), float("inf"), True):
            with self.assertRaises(ValueError, msg=f"bad={bad!r}"):
                parse_descend_lin_vel_m_s({"descend_lin_vel_m_s": bad})


class NominalTests(unittest.TestCase):
    def test_none_is_legacy_1p5(self):
        # null -> the pre-change fixed nominal; also the _attempt_close
        # fallback when the safety check cannot run.
        self.assertEqual(DESCEND_NOMINAL_S, 1.5)
        self.assertEqual(descend_nominal_s(PRE6D, GRASP6D, None), 1.5)
        self.assertEqual(descend_nominal_s(PRE6D, GRASP6D), 1.5)

    def test_nominal_from_cartesian_distance(self):
        # 45 mm at 55 mm/s -> 0.818 s (the --side descend that leaves the
        # J1 stick-slip band), not the fixed 1.5 s.
        self.assertAlmostEqual(
            descend_nominal_s(PRE6D, GRASP6D, 0.055), 0.045 / 0.055, places=9)
        # xy offsets count too — it is the real pre->grasp distance.
        g6 = (0.25, -0.10, 0.075, 0.0, 0.7, -0.78)
        pre = (0.28, -0.07, 0.111, 0.0, 0.7, -0.78)
        dist = math.hypot(0.03, math.hypot(0.03, 0.036))
        self.assertAlmostEqual(
            descend_nominal_s(pre, g6, 0.055), dist / 0.055, places=9)

    def test_top_down_distance_is_near_legacy(self):
        # 80 mm top-down offset at 55 mm/s -> ~1.45 s: the ordinary grasp
        # keeps essentially its old timing; only the 45 mm side push-in
        # speeds up.
        g6 = (0.25, -0.10, 0.02, 0.0, 0.7, -0.78)
        pre = (0.25, -0.10, 0.10, 0.0, 0.7, -0.78)
        self.assertAlmostEqual(
            descend_nominal_s(pre, g6, 0.055), 0.08 / 0.055, places=9)


class WiringTests(unittest.TestCase):
    def test_all_three_grasp_functions_accept_the_option(self):
        for fn in (_attempt_close, _execute_grasp, _retry_grasp):
            params = inspect.signature(fn).parameters
            self.assertIn("descend_lin_vel_m_s", params, fn.__name__)
            self.assertIsNone(params["descend_lin_vel_m_s"].default)


class _Ctrl:
    """No _model/_running -> the plan_safe_duration branch is skipped, so the
    commanded duration IS the computed nominal."""
    def __init__(self):
        self.calls = []

    def move_to_traj(self, *pose, **kw):
        self.calls.append((pose, kw.get("duration", 2.0)))
        return True


class _Drv:
    def grasp(self):
        return True


class AttemptCloseDurationTests(unittest.TestCase):
    """_attempt_close actually commands the computed nominal as the descend
    duration (safety layer absent on the fake controller)."""

    def test_speed_config_shortens_descend(self):
        ctrl, drv = _Ctrl(), _Drv()
        with mock.patch.object(gf, "_wait_motion"):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=0.055)
        self.assertEqual(res["status"], "holding")
        (pose, dur), = ctrl.calls
        self.assertAlmostEqual(dur, 0.045 / 0.055, places=9)

    def test_null_keeps_legacy_duration(self):
        ctrl, drv = _Ctrl(), _Drv()
        with mock.patch.object(gf, "_wait_motion"):
            res = _attempt_close(
                ctrl, drv, GRASP6D, pre6d=PRE6D, ready_cfg={},
                descend_lin_vel_m_s=None)
        self.assertEqual(res["status"], "holding")
        (pose, dur), = ctrl.calls
        self.assertAlmostEqual(dur, 1.5, places=9)


if __name__ == "__main__":
    unittest.main()
