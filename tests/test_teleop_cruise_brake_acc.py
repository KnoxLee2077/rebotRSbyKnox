"""Offline acceleration-bound regression for 20261208-01 T4."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEVARM = ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(DEVARM))

from utils.hand_servo_core import plan_teleop_cruise_brake_chunk  # noqa: E402


class TeleopCruiseBrakeAccTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vmax = np.array([1.5, 1.5, 1.5, 2.0, 2.0, 2.0], dtype=np.float64)
        self.amax = np.array([5.5, 5.5, 5.5, 7.0, 7.0, 7.0], dtype=np.float64)
        self.lo = -np.array([2.9, 1.9, 1.9, 2.9, 1.9, 2.9], dtype=np.float64) * 0.8
        self.hi = -self.lo

    def _plan(self, q0, qd0, qdd0, qgoal, qdgoal=None):
        return plan_teleop_cruise_brake_chunk(
            q0, qd0, qdd0, qgoal, qd_goal=qdgoal, dt=0.002,
            max_joint_vel=self.vmax, max_joint_acc_vec=self.amax,
            vel_scale=1.0, cruise_s=0.03, look_s=0.04,
            joint_lo=self.lo, joint_hi=self.hi,
        )

    def _assert_contract(self, ch):
        self.assertTrue(bool(ch["ok"]))
        self.assertLessEqual(float(ch["acc_ratio_max"]), 1.05)
        self.assertLessEqual(float(ch["vel_ratio_max"]), 1.08)
        self.assertTrue(np.allclose(ch["V"][-1], 0.0, atol=1e-12))
        self.assertTrue(np.allclose(ch["A"][-1], 0.0, atol=1e-12))
        self.assertTrue(np.all(ch["Q"] >= self.lo[None, :] - 1e-6))
        self.assertTrue(np.all(ch["Q"] <= self.hi[None, :] + 1e-6))

    def test_random_2000_seed42_all_within_limits(self):
        rng = np.random.default_rng(42)
        worst_a = 0.0
        worst_v = 0.0
        for _ in range(2000):
            q0 = rng.uniform(-0.35, 0.35, 6)
            qd0 = rng.uniform(-self.vmax, self.vmax)
            qdd0 = rng.uniform(-self.amax, self.amax)
            qgoal = q0 + rng.uniform(-math.radians(18.0), math.radians(18.0), 6)
            qdgoal = rng.uniform(-self.vmax, self.vmax)
            ch = self._plan(q0, qd0, qdd0, qgoal, qdgoal)
            self._assert_contract(ch)
            worst_a = max(worst_a, float(ch["acc_ratio_max"]))
            worst_v = max(worst_v, float(ch["vel_ratio_max"]))
        self.assertLessEqual(worst_a, 1.05)
        self.assertLessEqual(worst_v, 1.08)

    def test_extreme_stop_reverse_and_step_boundaries(self):
        z6 = np.zeros(6)
        cases = {
            "large_step": (z6, z6, z6, np.full(6, math.radians(18.0)), z6),
            "sudden_stop": (z6, self.vmax.copy(), z6, z6, z6),
            "full_acc_stop": (z6, self.vmax.copy(), self.amax.copy(), z6, z6),
            "reverse": (z6, self.vmax.copy(), self.amax.copy(), np.full(6, -math.radians(18.0)), z6),
        }
        for name, (q0, qd0, qdd0, qgoal, qdgoal) in cases.items():
            with self.subTest(case=name):
                ch = self._plan(q0, qd0, qdd0, qgoal, qdgoal)
                self._assert_contract(ch)
                if name == "sudden_stop":
                    self.assertLessEqual(float(ch.get("stage_a_duration_s", 99.0)), 0.05)


if __name__ == "__main__":
    unittest.main()
