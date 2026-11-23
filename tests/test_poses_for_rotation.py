#!/usr/bin/env python3
"""T2-A offline check: _poses_for_rotation floor clamp must include the
finger half-thickness term.

The 20261121 task book blocking bug: the fingertip floor only counted
``L*|tool_x.z|`` (fingertip extension along tool_x) and missed the finger
body's ``t/2*|tool_z.z|`` — at tilt 70 deg the true margin is ~9.2 mm but
the code enforced ~1.7 mm, so lateral candidates floor-clamped ~7.5 mm
too low and scored/grasp IK failed (or grazed the table).

Asserts:
  * tilt=70 deg, z_floor=0, L=5 mm, t/2=8 mm -> floor_z ~= 9.2 mm
    (old formula gave ~1.7 mm);
  * tilt=0 deg (vertical) -> floor_z ~= 5.0 mm, identical to the legacy
    formula (|tool_z.z| ~ 0 — top/legacy behaviour preserved);
  * _iter_steepest_poses forwards the value (monkeypatched call);
  * _solve_steepest/build_base_frame_grasp signatures carry the param.

Run: python tests/test_poses_for_rotation.py
"""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))

from utils.base_frame_grasp import (  # noqa: E402
    _iter_steepest_poses,
    _poses_for_rotation,
    _tilted_rotation,
    build_base_frame_grasp,
    _solve_steepest,
)
from utils.transforms import canonicalize_parallel_gripper_tcp_rotation  # noqa: E402

L = 0.005    # fingertip_beyond_tcp_m
HT = 0.008   # finger_half_thickness_m


class PosesForRotationFloorTests(unittest.TestCase):
    def _floor(self, tilt_deg: float, ht: float = HT) -> float:
        oxy = np.array([1.0, 0.0, 0.0])
        R = canonicalize_parallel_gripper_tcp_rotation(
            _tilted_rotation(oxy, math.radians(tilt_deg), math.radians(-90.0)))
        _Tg, _Tp, _Tm, floor_z, _cl, _rp = _poses_for_rotation(
            R, np.array([0.30, -0.10, 0.03]),
            pregrasp_offset_m=0.08, insertion_depth_m=0.026,
            z_floor_m=0.0, fingertip_beyond_tcp_m=L,
            finger_half_thickness_m=ht)
        return floor_z

    def test_tilt70_floor_includes_half_thickness(self):
        # |tool_x.z| = cos(70) -> L term ~1.71 mm;
        # |tool_z.z| = sin(70) -> t/2 term ~7.52 mm; total ~9.23 mm.
        floor_mm = self._floor(70.0) * 1000.0
        expect = (L * math.cos(math.radians(70.0))
                  + HT * math.sin(math.radians(70.0))) * 1000.0
        self.assertAlmostEqual(floor_mm, expect, places=3)
        self.assertGreater(floor_mm, 9.0,
                           f"tilt 70 floor {floor_mm:.2f} mm must include the "
                           f"half-thickness term (~9.2 mm, not ~1.7 mm)")
        # The old buggy formula's value:
        old_mm = L * math.cos(math.radians(70.0)) * 1000.0
        self.assertGreater(floor_mm - old_mm, 7.0)

    def test_tilt0_floor_matches_legacy(self):
        # Vertical: |tool_z.z| ~ 0 -> new term ~0; floor = L*cos(0) = 5 mm.
        floor_mm = self._floor(0.0) * 1000.0
        self.assertAlmostEqual(floor_mm, 5.0, places=2)

    def test_term_scales_with_given_thickness(self):
        f8 = self._floor(70.0, ht=0.008)
        f12 = self._floor(70.0, ht=0.012)
        self.assertAlmostEqual(
            (f12 - f8) * 1000.0, 4.0 * math.sin(math.radians(70.0)), places=3)


class ForwardPushTests(unittest.TestCase):
    """2026-11-22 task book T2: forward_push_m slides p_g along tool_x[:2]
    (horizontal infeed) by forward_push_m * sin(tilt) — the finger pad lands
    on the block centre instead of the fingertip vertex."""

    def _poses(self, tilt_deg, forward_push_m):
        oxy = np.array([1.0, 0.0, 0.0])
        R = canonicalize_parallel_gripper_tcp_rotation(
            _tilted_rotation(oxy, math.radians(tilt_deg), math.radians(-90.0)))
        return R, _poses_for_rotation(
            R, np.array([0.30, -0.10, 0.03]),
            pregrasp_offset_m=0.050, insertion_depth_m=0.026,
            z_floor_m=0.0, fingertip_beyond_tcp_m=L,
            forward_push_m=forward_push_m)

    def test_tilt0_bit_identical(self):
        # Vertical: tool_x[:2] == 0 -> p_g strictly unchanged.
        _R, base = self._poses(0.0, 0.0)
        _R2, pushed = self._poses(0.0, 0.012)
        np.testing.assert_array_equal(base[0][:3, 3], pushed[0][:3, 3])

    def test_tilt60_horizontal_shift(self):
        _, base = self._poses(60.0, 0.0)
        R, pushed = self._poses(60.0, 0.012)
        dp = pushed[0][:3, 3] - base[0][:3, 3]
        tool_x = R[:3, 0]
        np.testing.assert_allclose(dp[:2], tool_x[:2] * 0.012, atol=1e-12)
        self.assertAlmostEqual(
            float(np.linalg.norm(dp[:2])) * 1000.0,
            12.0 * math.sin(math.radians(60.0)), places=6)
        self.assertAlmostEqual(float(dp[2]), 0.0, places=12)

    def test_default_kwarg_matches_legacy(self):
        R, base = self._poses(60.0, 0.0)
        default = _poses_for_rotation(
            R, np.array([0.30, -0.10, 0.03]),
            pregrasp_offset_m=0.050, insertion_depth_m=0.026,
            z_floor_m=0.0, fingertip_beyond_tcp_m=L)
        np.testing.assert_array_equal(base[0], default[0])


class PropagationTests(unittest.TestCase):
    def test_iter_steepest_poses_forwards_fht(self):
        seen = {}
        grasp = mock.Mock()
        grasp.jaw_width_m = 0.05
        grasp.object_length_m = 0.06
        with mock.patch(
                "utils.base_frame_grasp._poses_for_rotation",
                side_effect=lambda R, t, **kw: (seen.update(kw),
                                              (np.eye(4), np.eye(4),
                                               np.eye(4), 0.0, False, 0.0))[1]):
            poses = list(_iter_steepest_poses(
                np.array([0.30, -0.10, 0.03]), np.array([1.0, 0.0, 0.0]),
                grasp, j1_azimuth=0.0,
                pregrasp_offset_m=0.08, insertion_depth_m=0.026,
                z_floor_m=0.0, fingertip_beyond_tcp_m=L,
                max_tilt_deg=0.0, step_deg=5.0,
                square_ratio=1.3, max_open_m=0.075,
                finger_half_thickness_m=0.012))
        self.assertTrue(poses)
        self.assertEqual(seen.get("finger_half_thickness_m"), 0.012)

    def test_solve_and_build_signatures_carry_param(self):
        import inspect
        self.assertIn("finger_half_thickness_m",
                      inspect.signature(_solve_steepest).parameters)
        self.assertIn("finger_half_thickness_m",
                      inspect.signature(build_base_frame_grasp).parameters)
        self.assertIn("finger_half_thickness_m",
                      inspect.signature(_poses_for_rotation).parameters)


if __name__ == "__main__":
    unittest.main()
