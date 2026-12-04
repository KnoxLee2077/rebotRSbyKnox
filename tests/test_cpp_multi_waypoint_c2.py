"""N6 offline parity, safety-gate, and speed tests for plan_multi_waypoint_c2."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
SDK = REPO / "reference" / "reBotArm_control_py"
for _p in (str(GRASP), str(SDK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.place_teach_flow import resample_taught_joint_trajectory  # noqa: E402
from utils.rs_kinematics.model import resolve_urdf  # noqa: E402
from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame  # noqa: E402


def _have_cpp_n6() -> bool:
    try:
        from utils import cpp_backend as _cppb

        return _cppb.is_available() and _cppb.planner_has("plan_multi_waypoint_c2")
    except Exception:
        return False


@unittest.skipUnless(_have_cpp_n6(), "cpp_core N6 plan_multi_waypoint_c2 not built")
class CppMultiWaypointC2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from cpp_core import _rebot_cpp_core as C

        cls.C = C
        urdf_path, _, _ = resolve_urdf(None)
        cls.core = C.IkPlannerCore(str(urdf_path), str(get_end_effector_frame()), 6, {}, 0.0)

    def test_clamped_cubic_spline_parity_exact_and_smoothed(self) -> None:
        t = np.linspace(0.0, 1.0, 60)
        q_start = np.array([0.0, 0.5, 1.0, -0.3, 0.6, 0.0], dtype=np.float64)
        q_end = np.array([0.4, 1.1, 1.5, 0.1, 1.1, 0.3], dtype=np.float64)
        wp = q_start[None, :] + t[:, None] * (q_end - q_start)[None, :]
        # Curved interior detour + tremor
        wp[:, 1] += 0.15 * np.sin(np.pi * t)
        wp[:, 2] -= 0.10 * np.sin(2.0 * np.pi * t)
        wp[0] = q_start
        wp[-1] = q_end

        v_lim = np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5], dtype=np.float64)

        # 1. Exact clamped cubic spline parity without Gaussian smoothing
        Q_py0 = resample_taught_joint_trajectory(
            wp, max_joint_vel=v_lim, smooth_sigma=0.0, rdp_eps_rad=0.006, use_cpp=False,
        )
        Q_cpp0 = resample_taught_joint_trajectory(
            wp, max_joint_vel=v_lim, smooth_sigma=0.0, rdp_eps_rad=0.006,
            use_cpp=True, cpp_planner=self.core,
        )
        self.assertEqual(Q_py0.shape, Q_cpp0.shape)
        self.assertLess(float(np.max(np.abs(Q_py0 - Q_cpp0))), 1e-9)

        # 2. Full RDP + odd-reflect padded Gaussian smoothing parity
        Q_py1 = resample_taught_joint_trajectory(
            wp, max_joint_vel=v_lim, smooth_sigma=1.5, rdp_eps_rad=0.006, use_cpp=False,
        )
        Q_cpp1 = resample_taught_joint_trajectory(
            wp, max_joint_vel=v_lim, smooth_sigma=1.5, rdp_eps_rad=0.006,
            use_cpp=True, cpp_planner=self.core,
        )
        self.assertEqual(Q_py1.shape, Q_cpp1.shape)
        self.assertLess(float(np.max(np.abs(Q_py1 - Q_cpp1))), 1e-9)
        np.testing.assert_allclose(Q_cpp1[0], q_start, atol=1e-12)
        np.testing.assert_allclose(Q_cpp1[-1], q_end, atol=1e-12)

    def test_analytic_derivatives_and_limits_enforcement(self) -> None:
        wp = np.array(
            [
                [0.0, 0.6, 1.0, -0.4, 0.5, 0.0],
                [0.2, 0.8, 1.2, -0.2, 0.7, 0.1],
                [0.5, 1.0, 1.4, 0.0, 0.9, 0.2],
                [0.7, 1.1, 1.5, 0.1, 1.0, 0.3],
            ],
            dtype=np.float64,
        )
        v_lim = np.array([0.8, 0.8, 0.8, 1.2, 1.2, 1.2], dtype=np.float64)
        dt = 0.01
        res = self.core.plan_multi_waypoint_c2(
            wp,
            {
                "dt": dt,
                "max_vel": v_lim,
                "max_acc": 3.5,
                "max_step_rad": np.deg2rad(1.0),
                "has_jerk_cap": True,
                "jerk_cap": np.full(6, 20.0),
                "vel_scale": 1.0,
                "smooth_sigma": 0.0,
                "rdp_eps_rad": 0.004,
                "enforce_limits_gate": True,
            },
        )
        self.assertTrue(res["ok"], res["reason"])
        Q, V, A = res["Q"], res["V"], res["A"]
        np.testing.assert_allclose(Q[0], wp[0], atol=1e-12)
        np.testing.assert_allclose(Q[-1], wp[-1], atol=1e-12)
        np.testing.assert_allclose(V[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(V[-1], 0.0, atol=1e-12)
        np.testing.assert_allclose(A[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(A[-1], 0.0, atol=1e-12)

        # Analytic V vs central finite difference
        v_num = (Q[2:] - Q[:-2]) / (2.0 * dt)
        self.assertLess(float(np.max(np.abs(V[1:-1] - v_num))), 2e-3)

        # Respect velocity, step, and acceleration bounds
        self.assertTrue(np.all(np.max(np.abs(V), axis=0) <= v_lim + 1e-6))
        self.assertLessEqual(float(np.max(np.abs(np.diff(Q, axis=0)))), np.deg2rad(1.0) + 1e-6)
        self.assertLessEqual(float(np.max(np.abs(A))), 3.5 + 0.05)

    def test_table_clearance_gate_rejects_low_trajectory(self) -> None:
        wp = np.array(
            [
                [0.0, 0.8, 1.0, -0.5, 0.5, 0.0],
                [0.2, 1.0, 1.2, -0.4, 0.6, 0.1],
            ],
            dtype=np.float64,
        )
        cfg_base = {
            "dt": 0.01,
            "max_vel": np.full(6, 0.8),
            "max_acc": 4.0,
            "max_step_rad": np.deg2rad(2.0),
            "check_clearance": True,
            "finger_pts": np.array([[0.04, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            "housing_pts": np.array([[-0.08, 0.0, 0.0]]),
            "body_frames": ["link5", "link6"],
            "finger_clearance_m": 0.005,
            "body_clearance_m": 0.02,
        }
        # High floor -> reject
        bad_cfg = dict(cfg_base, tz=np.array([0.0, 0.0, 0.80]))
        bad = self.core.plan_multi_waypoint_c2(wp, bad_cfg)
        self.assertFalse(bad["ok"])
        self.assertIn("finger", bad["reason"].lower())

        # Low floor -> pass
        ok_cfg = dict(cfg_base, tz=np.array([0.0, 0.0, -0.50]))
        ok = self.core.plan_multi_waypoint_c2(wp, ok_cfg)
        self.assertTrue(ok["ok"], ok["reason"])

    def test_degenerate_invalid_and_fail_closed(self) -> None:
        # Constant waypoints -> safe stationary dwell
        wp_const = np.tile(np.array([[0.1, 0.5, 0.8, 0.0, 0.4, 0.0]]), (5, 1))
        res = self.core.plan_multi_waypoint_c2(wp_const, {"max_vel": np.full(6, 0.9), "min_duration_s": 0.4})
        self.assertTrue(res["ok"])
        self.assertTrue(np.allclose(res["Q"], wp_const[0]))
        self.assertTrue(np.allclose(res["V"], 0.0))

        # Invalid inputs fail-closed
        bad = self.core.plan_multi_waypoint_c2(np.array([[np.nan] * 6, [0.0] * 6]), {"max_vel": np.full(6, 0.9)})
        self.assertFalse(bad["ok"])
        with self.assertRaises(RuntimeError):
            resample_taught_joint_trajectory(
                wp_const, max_joint_vel=0.9, use_cpp=True, cpp_planner=object(),
            )
        with mock.patch("utils.cpp_backend.planner_has", return_value=False):
            with mock.patch("utils.place_teach_flow._N6_PLANNER_CACHE", {}):
                with self.assertRaises(RuntimeError):
                    resample_taught_joint_trajectory(wp_const, max_joint_vel=0.9, use_cpp=True)

    def test_100_waypoint_speed(self) -> None:
        t = np.linspace(0.0, 1.0, 100)
        q0 = np.array([-0.3, 0.4, 0.9, -0.5, 0.5, -0.2], dtype=np.float64)
        q1 = np.array([0.5, 0.9, 1.3, 0.2, 1.0, 0.4], dtype=np.float64)
        wp = q0[None, :] + t[:, None] * (q1 - q0)[None, :]
        wp[:, 1] += 0.12 * np.sin(2.0 * np.pi * t)
        cfg = {
            "dt": 0.01,
            "max_vel": np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5]),
            "max_acc": 4.0,
            "max_step_rad": np.deg2rad(1.0),
            "vel_scale": 1.45,
        }
        # Warmup
        self.core.plan_multi_waypoint_c2(wp, cfg)
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            r = self.core.plan_multi_waypoint_c2(wp, cfg)
            ts.append((time.perf_counter() - t0) * 1e3)
            self.assertTrue(r["ok"])
        med_ms = float(np.median(ts))
        print(f"[N6 bench] 100-wp C2 spline median: {med_ms:.3f} ms (knots={r['n_knots']}, rows={len(r['Q'])})")
        self.assertLess(med_ms, 2.0)


if __name__ == "__main__":
    unittest.main()
