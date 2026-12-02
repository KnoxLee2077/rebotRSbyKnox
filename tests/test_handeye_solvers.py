"""Offline test of the H1 hand-eye solver comparison + reprojection
refinement: recover a known X from synthetic AX=XB samples, then verify the
pixel-level GN refinement beats the raw solver output under pixel noise."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP))

import cv2  # noqa: E402
from calibration.aruco_pose import ArUcoDetector  # noqa: E402
from scripts.collect_handeye_eih import (  # noqa: E402
    main as collect_main,
    plan_joint_offset_approach,
)
from utils.lift_path import load_lift_path  # noqa: E402
from utils.handeye_verify import (  # noqa: E402
    analyze_single_axis_backlash,
    apply_vision_joint_offset,
    diagnose_handeye_zero_offset,
    ax_xb_residuals,
    detect_aruco_with_corners,
    enable_aruco_subpix,
    fit_depth_plane_cam,
    marker_scatter_stats,
    refine_hand_eye,
    rgb_vs_depth_normal_angle_deg,
    solve_and_refine_hand_eye,
    solve_hand_eye_multi,
    solve_joint_offset_and_hand_eye,
)
from utils.rs_kinematics.model import RobotModel  # noqa: E402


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

    def test_enable_aruco_subpix_and_detect_with_corners(self):
        K = np.array([[690.0, 0.0, 320.0], [0.0, 690.0, 240.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)
        det = ArUcoDetector(marker_length_m=0.10, aruco_dict_id=0, target_marker_id=0)
        self.assertTrue(enable_aruco_subpix(det))
        if getattr(det, "_detector", None) is not None:
            self.assertEqual(
                det._detector.getDetectorParameters().cornerRefinementMethod,
                cv2.aruco.CORNER_REFINE_SUBPIX,
            )

        dictionary = cv2.aruco.getPredefinedDictionary(0)
        tag = cv2.aruco.generateImageMarker(dictionary, 0, 160)
        img = np.full((480, 640, 3), 255, dtype=np.uint8)
        img[160:320, 240:400] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
        res1 = detect_aruco_with_corners(det, img, K, D)
        self.assertIsNotNone(res1)
        self.assertEqual(res1["id"], 0)
        self.assertEqual(res1["n_markers_same_id"], 1)
        self.assertEqual(res1["corners_px"].shape, (4, 2))
        self.assertEqual(res1["obj_pts"].shape, (4, 3))

        img2 = np.full((480, 640, 3), 255, dtype=np.uint8)
        img2[160:320, 60:220] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
        img2[160:320, 420:580] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
        res2 = detect_aruco_with_corners(det, img2, K, D)
        self.assertIsNotNone(res2)
        self.assertEqual(res2["n_markers_same_id"], 2)

    def test_solve_and_refine_rejects_outliers_and_recovers_x(self):
        rng = np.random.default_rng(11)
        K = np.array([[690.0, 0.0, 640.0], [0.0, 690.0, 360.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)
        h = 0.05
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
        T_t2c_noisy = []
        corners = []
        R_z90 = _rt([0.0, 0.0, 90.0], [0.0, 0.0, 0.0])
        outlier_idx = {3, 12, 21}
        for idx, Tg in enumerate(self.T_g2b[:24]):
            T_b2c = _inv(self.X_true) @ _inv(Tg) @ self.B_true
            if idx in outlier_idx:
                T_b2c = T_b2c @ R_z90
            rvec = cv2.Rodrigues(T_b2c[:3, :3])[0]
            px, _ = cv2.projectPoints(obj.reshape(-1, 1, 3), rvec, T_b2c[:3, 3], K, D)
            c_noisy = px.reshape(-1, 2) + rng.normal(0.0, 0.6, (4, 2))
            corners.append(c_noisy)
            ok, rv_est, tv_est = cv2.solvePnP(obj, c_noisy, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            self.assertTrue(ok)
            T_est = np.eye(4)
            T_est[:3, :3] = cv2.Rodrigues(rv_est)[0]
            T_est[:3, 3] = tv_est.reshape(3)
            T_t2c_noisy.append(T_est)

        out = solve_and_refine_hand_eye(
            self.T_g2b[:24],
            T_t2c_noisy,
            corners_px_list=corners,
            obj_pts=obj,
            K=K,
            D=D,
        )
        self.assertTrue(out["accepted"], out["reject_reasons"])
        self.assertEqual(set(out["outlier_indices"]), outlier_idx)
        self.assertLess(_pose_err_deg(out["T_result"][:3, :3], self.X_true[:3, :3]), 0.5)
        self.assertLess(np.linalg.norm(out["T_result"][:3, 3] - self.X_true[:3, 3]) * 1000.0, 5.0)

    def test_solve_and_refine_blocks_half_rotated_bad_session(self):
        R_z90 = _rt([0.0, 0.0, 90.0], [0.0, 0.0, 0.0])
        T_t2c_bad = [
            (T @ R_z90 if i >= 12 else T.copy())
            for i, T in enumerate(self.T_t2c[:24])
        ]
        out = solve_and_refine_hand_eye(self.T_g2b[:24], T_t2c_bad)
        self.assertFalse(out["accepted"])
        self.assertTrue(len(out["reject_reasons"]) > 0)

    def test_rgb_vs_depth_normal_angle_deg(self):
        K = np.array([[408.0, 0.0, 212.0], [0.0, 408.0, 120.0], [0.0, 0.0, 1.0]])
        T_m2c = _rt([18.0, -10.0, 5.0], [0.02, -0.01, 0.45])
        h, w = 240, 424
        vs, us = np.mgrid[0:h, 0:w]
        rays = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones((h, w))], axis=-1)

        def _render_plane(n_cam: np.ndarray, p0: np.ndarray) -> np.ndarray:
            denom = rays @ n_cam
            t = np.where(np.abs(denom) > 1e-4, float(n_cam @ p0) / denom, 0.0)
            return np.where((t > 0.15) & (t < 0.95), np.rint(t * 1000.0), 0.0).astype(np.float32)

        n_aligned = T_m2c[:3, 2].copy()
        d_aligned = _render_plane(n_aligned, T_m2c[:3, 3])
        res_ok = rgb_vs_depth_normal_angle_deg(T_m2c, d_aligned, K)
        self.assertIsNotNone(res_ok)
        self.assertLess(res_ok["angle_deg"], 0.5)

        R_tilt = cv2.Rodrigues(np.array([math.radians(4.0), 0.0, 0.0]))[0]
        n_tilted = R_tilt @ n_aligned
        d_tilted = _render_plane(n_tilted, T_m2c[:3, 3])
        res_tilt = rgb_vs_depth_normal_angle_deg(T_m2c, d_tilted, K)
        self.assertIsNotNone(res_tilt)
        self.assertGreater(res_tilt["angle_deg"], 3.5)
        self.assertLess(res_tilt["angle_deg"], 4.5)

    def test_collect_reprocess_offline(self):
        K = np.array([[690.0, 0.0, 640.0], [0.0, 690.0, 360.0], [0.0, 0.0, 1.0]])
        D = np.zeros(5)
        h = 0.05
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
        corners = []
        for Tg, Tt in zip(self.T_g2b[:20], self.T_t2c[:20]):
            rvec = cv2.Rodrigues(Tt[:3, :3])[0]
            px, _ = cv2.projectPoints(obj.reshape(-1, 1, 3), rvec, Tt[:3, 3], K, D)
            corners.append(px.reshape(-1, 2))
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            np.savez_compressed(
                str(sdir / "samples.npz"),
                T_g2b=np.stack(self.T_g2b[:20], axis=0),
                T_m2c=np.stack(self.T_t2c[:20], axis=0),
                corners_px=np.stack(corners, axis=0),
                obj_pts=obj,
                K=K,
                D=D,
            )
            rc = collect_main(["--reprocess", str(sdir)])
            self.assertEqual(rc, 0)
            summary_path = sdir / "reprocessed_summary.json"
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["accepted"])


class _JointOffsetScene:
    """Synthetic single-axis + depth-plane scene driven by the real RobotModel.

    Ground truth: gripper FK uses q+dq (encoder reads q), camera extrinsic X is
    T_gripper2cam, board pose B is T_base2marker; per-stop Depth plane is the
    base table z=0 transformed into the camera frame with ~1 mm noise.
    """

    Q_BASE = np.array([
        math.radians(8.0), math.radians(56.0), math.radians(76.0),
        math.radians(-60.0), 0.0, 0.0,
    ])

    def __init__(self, seed: int = 42) -> None:
        self.rm = RobotModel()
        self.rng = np.random.default_rng(seed)
        X = np.array([
            [-0.017, -0.522, 0.853, -0.107],
            [-0.997, 0.067, 0.022, 0.005],
            [-0.069, -0.850, -0.522, 0.109],
            [0.0, 0.0, 0.0, 1.0],
        ])
        u, _, vt = np.linalg.svd(X[:3, :3])
        X[:3, :3] = u @ vt
        if np.linalg.det(X[:3, :3]) < 0:
            u[:, -1] *= -1
            X[:3, :3] = u @ vt
        self.X_true = X
        self.B_true = np.eye(4)
        self.B_true[:3, :3] = cv2.Rodrigues(
            np.array([math.radians(80.0), 0.0, math.radians(10.0)])
        )[0]
        self.B_true[:3, 3] = np.array([0.40, -0.17, 0.02])
        self.K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
        self.D = np.zeros(5)
        self.obj_pts = np.array([
            [-0.05, -0.05, 0.0], [0.05, -0.05, 0.0],
            [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0],
        ])

    def fk(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.rm.placement(np.asarray(q, dtype=np.float64), "gripper_end").homogeneous,
            dtype=np.float64,
        )

    def make_sample(self, q_cmd: np.ndarray, tag: str, direction: int,
                    dq_rad: np.ndarray, backlash_rad: float = 0.0,
                    backlash_axis: int = -1) -> dict:
        q_true = np.asarray(q_cmd, dtype=np.float64) + np.asarray(dq_rad, dtype=np.float64)
        if backlash_rad and backlash_axis >= 0:
            q_true[backlash_axis] += direction * 0.5 * float(backlash_rad)
        C = self.fk(q_true) @ self.X_true
        T_m2c = np.linalg.inv(C) @ self.B_true
        rvec, _ = cv2.Rodrigues(T_m2c[:3, :3])
        px = cv2.projectPoints(
            self.obj_pts.reshape(-1, 1, 3), rvec.reshape(1, 3),
            T_m2c[:3, 3].reshape(1, 3), self.K, self.D,
        )[0].reshape(4, 2)
        px = px + self.rng.normal(0.0, 0.4, px.shape)
        R_cb, t_cb = C[:3, :3], C[:3, 3]
        n_b = np.array([0.0, 0.0, 1.0])
        n_c = R_cb.T @ n_b
        d_c = float(n_b @ t_cb)
        n_c = n_c + self.rng.normal(0.0, 0.001, 3)
        n_c /= np.linalg.norm(n_c)
        d_c += float(self.rng.normal(0.0, 0.001))
        return {
            "T_g2b": self.fk(q_cmd), "T_m2c": T_m2c, "corners_px": px,
            "obj_pts": self.obj_pts, "q6": np.asarray(q_cmd, dtype=np.float64).copy(),
            "dq_deg": 0.0, "pose_idx": -1, "wall_ts": float(self.rng.random()),
            "axis_tag": tag, "sweep_dir": int(direction),
            "plane_n_cam": n_c, "plane_d_cam": d_c, "plane_res_mm": 2.0,
            "K": self.K, "D": self.D,
        }

    def build_samples(self, dq_deg: np.ndarray, *, backlash_deg: float = 0.0,
                      backlash_axis: int = -1, n_wide: int = 10) -> list[dict]:
        dq_rad = np.radians(np.asarray(dq_deg, dtype=np.float64))
        bl_rad = math.radians(float(backlash_deg))
        out: list[dict] = []
        for j, tag in ((1, "J2"), (2, "J3"), (3, "J4")):
            for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
                for d in (1, -1):
                    q = self.Q_BASE.copy()
                    q[j] = self.Q_BASE[j] + frac * math.radians(10.0)
                    out.append(self.make_sample(
                        q, tag, d, dq_rad,
                        backlash_rad=bl_rad,
                        backlash_axis=(j if j == backlash_axis else -1),
                    ))
        for _ in range(int(n_wide)):
            q = self.Q_BASE + self.rng.normal(0.0, math.radians(8.0), 6)
            out.append(self.make_sample(q, "wide", 0, dq_rad))
        out.append(self.make_sample(self.Q_BASE.copy(), "base", 0, dq_rad))
        return out


class JointOffsetSolverTests(unittest.TestCase):
    """L3 joint-offset + backlash solvers on synthetic RobotModel scenes."""

    @classmethod
    def setUpClass(cls):
        cls.scene = _JointOffsetScene(seed=42)

    def test_single_axis_offset_identification(self):
        # dq2=+4 / dq3=-4 / dq4=-4 deg: solver must pick the right axis within
        # 0.25 deg and drive reprojection rms down to the noise floor.
        cases = [
            ("J2", 1, 4.0),
            ("J3", 2, -4.0),
            ("J4", 3, -4.0),
        ]
        for tag, axis, inj in cases:
            with self.subTest(axis=tag):
                dq = np.zeros(6)
                dq[axis] = inj
                samples = self.scene.build_samples(dq)
                rep = solve_joint_offset_and_hand_eye(
                    samples, self.scene.rm, iters=20
                )
                self.assertTrue(rep["accepted"], rep["reject_reasons"])
                qoff = np.asarray(rep["q_offset_deg"], dtype=np.float64)
                self.assertEqual(int(np.argmax(np.abs(qoff))), axis)
                self.assertLess(abs(qoff[axis] - inj), 0.25)
                self.assertLess(rep["rms_px"], 1.0)
                rec = rep["recommended"]
                fold_arr = np.asarray(rep["fold_q_offset_deg"][rec], dtype=np.float64)
                self.assertGreater(fold_arr.shape[0], 0)
                self.assertAlmostEqual(float(np.median(fold_arr[:, axis])), inj, delta=0.5)

    def test_backlash_1deg_detection(self):
        samples = self.scene.build_samples(
            np.zeros(6), backlash_deg=1.0, backlash_axis=2
        )
        rep = analyze_single_axis_backlash(
            samples, robot_model=self.scene.rm, T_hand_eye=self.scene.X_true
        )
        j3 = rep["axes"]["J3"]
        self.assertIsNotNone(j3["backlash_deg_median"])
        self.assertAlmostEqual(j3["backlash_deg_median"], 1.0, delta=0.3)
        self.assertGreater(j3["hysteresis_rot_deg_median"], 0.5)
        for other in ("J2", "J4"):
            bl = rep["axes"][other]["backlash_deg_median"]
            self.assertTrue(bl is None or abs(bl) < 0.3, (other, bl))

    def test_fit_depth_plane_cam_recovers_table_plane(self):
        # Render a synthetic depth map of the z=0 table seen by a known camera.
        h, w = 240, 424
        K = np.array([[408.0, 0.0, 212.0], [0.0, 408.0, 120.0], [0.0, 0.0, 1.0]])
        # T_base2cam: camera ~0.55 m above the table, tilted ~20 deg off nadir.
        R_bc = cv2.Rodrigues(np.array([math.radians(160.0), 0.0, math.radians(12.0)]))[0]
        T_base2cam = np.eye(4)
        T_base2cam[:3, :3] = R_bc
        T_base2cam[:3, 3] = np.array([0.05, -0.02, 0.55])
        vs, us = np.mgrid[0:h, 0:w]
        rays = np.stack(
            [(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones((h, w))],
            axis=-1,
        )
        # plane n_b=(0,0,1), d_b=0 in base -> cam frame n_c,d_c (n.p+d=0)
        R_cb, t_cb = T_base2cam[:3, :3], T_base2cam[:3, 3]
        n_b = np.array([0.0, 0.0, 1.0])
        n_c = R_cb.T @ n_b
        d_c = float(n_b @ t_cb)
        denom = rays @ n_c
        t = np.where(np.abs(denom) > 1e-4, -d_c / denom, 0.0)
        depth = np.where((t > 0.15) & (t < 0.95), t * 1000.0, 0.0).astype(np.float32)
        res = fit_depth_plane_cam(depth, K, trials=60, min_inliers=500)
        self.assertIsNotNone(res)
        n_fit = np.asarray(res["n_cam"], dtype=np.float64)
        n_fit = n_fit / np.linalg.norm(n_fit)
        n_ref = n_c / np.linalg.norm(n_c)
        self.assertLess(
            math.degrees(math.acos(float(np.clip(abs(n_fit @ n_ref), -1.0, 1.0)))),
            1.0,
        )
        self.assertLess(abs(res["d_cam"] - d_c), 0.01)

    def test_apply_vision_joint_offset_contract(self):
        q6 = np.zeros(6)
        self.assertTrue(np.allclose(apply_vision_joint_offset(q6, [0.0] * 6), q6))
        out = apply_vision_joint_offset(q6, [10.0, -5.0, 0.0, 0.0, 0.0, 0.0])
        self.assertTrue(np.allclose(out, np.radians([10.0, -5.0, 0, 0, 0, 0])))
        for bad in ([1.0, 2.0, 3.0], [0.0] * 7, [0.0, 20.0, 0, 0, 0, 0],
                    [0.0, float("nan"), 0, 0, 0, 0], [0.0, float("inf"), 0, 0, 0, 0]):
            with self.assertRaises(ValueError, msg=f"offset {bad} must fail closed"):
                apply_vision_joint_offset(q6, bad)

    def test_plan_joint_offset_approach_from_folded_rest(self):
        lp_file = REPO / "config" / "rs_lift_path.json"
        rest_q, _points, _home = load_lift_path(lp_file)
        obs_pose = (0.28, 0.00, 0.30, 0.00, 0.50, 0.00)
        wps = plan_joint_offset_approach(
            rest_q, obs_pose, self.scene.rm, lift_path_file=lp_file
        )
        self.assertGreater(len(wps), 2)
        # First lifts straight up on the 90 deg cradle side before swinging to front
        self.assertGreater(math.degrees(wps[0][0]), 80.0)
        self.assertGreater(math.degrees(wps[-2][0]), 80.0)
        q_obs = wps[-1]
        self.assertLess(abs(math.degrees(q_obs[0])), 5.0)
        tcp_obs = self.scene.fk(q_obs)[:3, 3]
        self.assertTrue(np.allclose(tcp_obs, [0.28, 0.00, 0.30], atol=0.005), tcp_obs)
        # Every interpolated step stays within joint limits and above physical floor;
        # the final swing leg to front observe stays >= 0.21 m.
        for prev, nxt in zip(wps[:-1], wps[1:]):
            for alpha in np.linspace(0.0, 1.0, 6):
                q = prev + float(alpha) * (nxt - prev)
                self.assertTrue(self.scene.rm.within_limits(q), q)
                self.assertGreaterEqual(float(self.scene.fk(q)[2, 3]), 0.13)
        for alpha in np.linspace(0.0, 1.0, 11):
            q = wps[-2] + float(alpha) * (wps[-1] - wps[-2])
            self.assertGreaterEqual(float(self.scene.fk(q)[2, 3]), 0.21)
        # Non-folded start skips lift_path and moves directly to q_obs
        wps_direct = plan_joint_offset_approach(
            self.scene.Q_BASE, obs_pose, self.scene.rm, lift_path_file=lp_file
        )
        self.assertEqual(len(wps_direct), 1)
        self.assertTrue(np.allclose(wps_direct[0], q_obs, atol=1e-4))

    def test_multi_board_joint_offset_solve_and_no_plane(self):
        # Two sessions with board moved 200 mm between them + one without depth plane
        dq = np.array([0.0, 0.0, -3.0, 0.0, 0.0, 0.0])
        dq_rad = np.radians(dq)
        scene_b0 = _JointOffsetScene(seed=101)
        s0 = scene_b0.build_samples(dq, n_wide=4)
        for r in s0:
            r["board_id"] = "session_0"

        scene_b1 = _JointOffsetScene(seed=102)
        scene_b1.B_true = scene_b0.B_true.copy()
        scene_b1.B_true[:3, 3] = scene_b0.B_true[:3, 3] + np.array([0.18, 0.08, 0.0])
        s1 = []
        for _ in range(14):
            q = scene_b1.Q_BASE + scene_b1.rng.normal(0.0, math.radians(10.0), 6)
            rec = scene_b1.make_sample(q, "merged", 0, dq_rad)
            rec["plane_n_cam"] = None
            rec["plane_d_cam"] = None
            rec["plane_res_mm"] = None
            rec["board_id"] = "merged_1"
            s1.append(rec)

        rep = solve_joint_offset_and_hand_eye(
            s0 + s1, scene_b0.rm, T_hand_eye0=scene_b0.X_true, iters=25
        )
        self.assertTrue(rep["accepted"], rep["reject_reasons"])
        self.assertEqual(rep["n_boards"], 2)
        qoff = np.asarray(rep["q_offset_deg"], dtype=np.float64)
        self.assertEqual(int(np.argmax(np.abs(qoff))), 2)
        self.assertLess(abs(qoff[2] - (-3.0)), 0.25)
        self.assertLess(rep["rms_px"], 1.0)

        # Pure no-plane dataset (like wide session without depth) must not crash
        rep_np = solve_joint_offset_and_hand_eye(
            s1, scene_b0.rm, T_hand_eye0=scene_b0.X_true, holdout=False, iters=15
        )
        self.assertTrue(rep_np["accepted"], rep_np["reject_reasons"])
        self.assertEqual(rep_np["n_plane_samples"], 0)

    def test_zero_offset_diagnose_pseudo_cancel_j3_j4(self):
        # 20261130-02 T7: J3(+3°)/J4(-3°) 反向伪抵消 + board_z 超阈红色预警；
        # 体检只读——不返回也不改任何 T_result。
        dq = np.array([0.0, 0.0, 3.0, -3.0, 0.0, 0.0])
        samples = self.scene.build_samples(dq)
        q_before = np.asarray(samples[0]["q6"]).copy()
        diag = diagnose_handeye_zero_offset(
            samples, self.scene.rm, T_hand_eye0=self.scene.X_true
        )
        self.assertTrue(diag["ok"], diag)
        dq_j34 = np.asarray(diag["dq_j3_j4_deg"], dtype=np.float64)
        self.assertGreater(float(dq_j34[2]), 2.0)
        self.assertLess(float(dq_j34[3]), -2.0)
        self.assertTrue(diag["pseudo_cancel_j3_j4"], diag)
        dq25 = np.asarray(diag["dq2_5_deg"], dtype=np.float64)
        self.assertGreater(float(dq25[2]), 2.0)
        self.assertLess(float(dq25[3]), -2.0)
        self.assertIsNotNone(diag["board_z_mm"])
        self.assertGreater(abs(float(diag["board_z_mm"])), 5.0)
        warns = "\n".join(diag["warnings"])
        self.assertIn("伪抵消", warns)
        self.assertIn("board_z", warns)
        self.assertTrue(np.allclose(np.asarray(samples[0]["q6"]), q_before))

    def test_zero_offset_diagnose_clean_offsets_no_pseudo_cancel(self):
        # 20261130-02 T7: 单轴同向零偏不触发伪抵消；只读契约保持。
        dq = np.array([0.0, 0.0, -3.0, 0.0, 0.0, 0.0])
        samples = self.scene.build_samples(dq)
        diag = diagnose_handeye_zero_offset(
            samples, self.scene.rm, T_hand_eye0=self.scene.X_true
        )
        self.assertTrue(diag["ok"], diag)
        self.assertFalse(diag["pseudo_cancel_j3_j4"], diag)
        dq_j34 = np.asarray(diag["dq_j3_j4_deg"], dtype=np.float64)
        self.assertLess(float(dq_j34[2]), -2.0)

    def test_only_j5_structure_registered_and_recovers_offset(self):
        from utils.joint_offset_calib import JOINT_OFFSET_STRUCTURES
        self.assertIn(("only_j5", (4,)), JOINT_OFFSET_STRUCTURES)
        scene_j5 = _JointOffsetScene(seed=105)
        dq = np.array([0.0, 0.0, 0.0, 0.0, -1.0, 0.0])
        samples = scene_j5.build_samples(dq)
        rep = solve_joint_offset_and_hand_eye(
            samples,
            scene_j5.rm,
            T_hand_eye0=scene_j5.X_true,
            structures=(("only_j5", (4,)),),
            holdout=False,
            iters=20,
        )
        self.assertTrue(rep["accepted"], rep["reject_reasons"])
        qoff = np.asarray(rep["q_offset_deg"], dtype=np.float64)
        self.assertLess(abs(float(qoff[4]) - (-1.0)), 0.25)


if __name__ == "__main__":
    unittest.main()
