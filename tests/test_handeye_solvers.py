"""Offline test of the H1 hand-eye solver comparison + reprojection
refinement: recover a known X from synthetic AX=XB samples, then verify the
pixel-level GN refinement beats the raw solver output under pixel noise."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP))

import cv2  # noqa: E402
from utils.handeye_verify import (  # noqa: E402
    ax_xb_residuals,
    marker_scatter_stats,
    refine_hand_eye,
    solve_hand_eye_multi,
)


def _rt(rpy_deg, t):
    r = cv2.Rodrigues(np.radians(rpy_deg).astype(np.float64))[0]
    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def _inv(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def _pose_err_deg(Ra, Rb):
    Rd = Ra.T @ Rb
    return math.degrees(math.acos(float(np.clip((np.trace(Rd) - 1.0) / 2.0, -1.0, 1.0))))


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        cls.X_true = _rt([3.0, -160.0, 178.0], [-0.107, 0.005, 0.109])
        cls.B_true = _rt([0.0, 0.0, 8.0], [0.30, -0.05, 0.02])
        cls.T_g2b = []
        cls.T_t2c = []
        # 30 arm poses spanning pitch 0.3-1.4, roll +/-0.6, yaw +/-0.8 —
        # the wide-set envelope from the task book. Keep only poses where a
        # real camera could see the marker: board 0.15-0.5 m in front.
        while len(cls.T_g2b) < 30:
            rpy = [
                rng.uniform(-0.6, 0.6),
                rng.uniform(0.3, 1.4),
                rng.uniform(-0.8, 0.8),
            ]
            t = [rng.uniform(0.22, 0.38), rng.uniform(-0.2, 0.2), rng.uniform(0.22, 0.4)]
            Tg = _rt(np.degrees(rpy), t)
            T_t2c = _inv(cls.X_true) @ _inv(Tg) @ cls.B_true
            if not 0.15 < T_t2c[2, 3] < 0.5:
                continue
            cls.T_g2b.append(Tg)
            cls.T_t2c.append(T_t2c)

    def test_multi_method_recovers_x(self):
        out = solve_hand_eye_multi(self.T_g2b, self.T_t2c)
        self.assertIn("TSAI", out)
        self.assertIn("PARK", out)
        for name, res in out.items():
            self.assertLess(_pose_err_deg(res["T"][:3, :3], self.X_true[:3, :3]), 0.5,
                            f"{name} rotation off")
            self.assertLess(np.linalg.norm(res["T"][:3, 3] - self.X_true[:3, 3]), 0.005,
                            f"{name} translation off")
            self.assertLess(res["rot_res_deg"], 0.5, name)
            self.assertLess(res["tr_res_mm"], 5.0, name)

    def test_residuals_detect_bad_x(self):
        X_bad = self.X_true.copy()
        X_bad[:3, :3] = cv2.Rodrigues(cv2.Rodrigues(self.X_true[:3, :3])[0] + np.array([0, 0, 0.05]))[0]
        rot_deg, tr_mm = ax_xb_residuals(self.T_g2b, self.T_t2c, X_bad)
        self.assertGreater(rot_deg, 1.0)

    def test_refine_beats_raw_under_noise(self):
        # Corners of a 5cm marker observed per sample; 1px noise.
        rng = np.random.default_rng(3)
        K = np.array([[690.0, 0, 640.0], [0, 690.0, 360.0], [0, 0, 1.0]])
        D = np.zeros(5)
        h = 0.025
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
        corners = []
        for Tg in self.T_g2b:
            T_b2c = _inv(self.X_true) @ _inv(Tg) @ self.B_true
            rvec = cv2.Rodrigues(T_b2c[:3, :3])[0]
            px, _ = cv2.projectPoints(obj.reshape(-1, 1, 3), rvec, T_b2c[:3, 3], K, D)
            corners.append(px.reshape(-1, 2) + rng.normal(0, 1.0, (4, 2)))
        # Perturbed start: X off by ~2 deg and 5 mm; B off by 2 cm.
        # (Right-multiply a small rotation delta — adding raw degrees to an
        # rvec near the +-pi Rodrigues boundary explodes, which is exactly
        # why the refinement works in the tangent space.)
        X0 = self.X_true.copy()
        X0[:3, :3] = self.X_true[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, 0.035]))[0]
        X0[:3, 3] += np.array([0.005, -0.003, 0.002])
        B0 = self.B_true.copy()
        B0[:3, 3] += np.array([0.02, -0.015, 0.01])
        out = refine_hand_eye(self.T_g2b, corners, obj, K, D, X0, B0)
        self.assertLess(out["rms_px"], 1.5)
        err_before = _pose_err_deg(X0[:3, :3], self.X_true[:3, :3])
        err_after = _pose_err_deg(out["T_cam2gripper"][:3, :3], self.X_true[:3, :3])
        self.assertLess(err_after, err_before)
        self.assertLess(np.linalg.norm(out["T_cam2gripper"][:3, 3] - self.X_true[:3, 3]), 0.01)

    def test_marker_scatter(self):
        pos = [np.array([0.3, -0.2, 0.01]) + np.array([0.001, -0.002, 0.0005]) * i for i in range(6)]
        st = marker_scatter_stats(pos)
        self.assertEqual(st["n"], 6)
        self.assertLess(st["max_dev_mm"], 10.0)


if __name__ == "__main__":
    unittest.main()
