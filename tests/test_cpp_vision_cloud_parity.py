"""C++ vision-cloud parity and speed gates (task book 20261125-02/T4).

The Python implementations in utils/base_frame_grasp.py remain the reference.
The production dispatch is intentionally default-off; these tests enable it
explicitly inside small scopes and restore the switch afterwards.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
if str(DEVARM) not in sys.path:
    sys.path.insert(0, str(DEVARM))

import cpp_core  # noqa: E402
import utils.base_frame_grasp as bfg  # noqa: E402


def _have_vision_cpp() -> bool:
    try:
        return cpp_core.vision_available()
    except Exception:
        return False


def _median_call_ms(fn, repeats: int) -> float:
    vals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(vals))


def _median_batch_us(fn, inner: int, repeats: int) -> float:
    vals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        vals.append((time.perf_counter() - t0) * 1e6 / inner)
    return float(np.median(vals))


def _synthetic_scene(seed: int, H: int = 90, W: int = 120):
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[:H, :W]
    mm = (650.0 + 0.08 * (u - W / 2) + 0.03 * (v - H / 2)
          + rng.normal(0.0, 0.18, (H, W))).astype(np.float32)
    mask = np.zeros((H, W), np.uint8)
    if seed % 3 == 0:
        mask[0:34, 0:48] = 1       # touches top/left image edges
    elif seed % 3 == 1:
        mask[H - 36:H, W - 52:W] = 1  # touches bottom/right edges
    else:
        mask[22:58, 34:76] = 1
    mm[mask.astype(bool)] -= 42.0 + (seed % 5)
    holes = rng.random((H, W)) < 0.012
    vals = np.where(rng.random((H, W)) < 0.5, np.nan, np.inf)
    mm[holes] = vals[holes]
    K = np.array([[520.0, 0.0, W / 2.0],
                  [0.0, 515.0, H / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [0.11, -0.02, 0.04]
    return mm, mask, K, T


@unittest.skipUnless(_have_vision_cpp(), "cpp vision extension not built")
class CppVisionCloudParityTests(unittest.TestCase):
    def setUp(self):
        self._old_flag = bfg._USE_CPP_VISION
        bfg.set_cpp_vision_enabled(False)

    def tearDown(self):
        bfg.set_cpp_vision_enabled(self._old_flag)

    def test_default_closed_and_explicit_dispatch(self):
        self.assertFalse(bfg._USE_CPP_VISION)
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        py = bfg.canonicalize_parallel_gripper_tcp_rotation(R)
        bfg.set_cpp_vision_enabled(True)
        cc = bfg.canonicalize_parallel_gripper_tcp_rotation(R)
        np.testing.assert_allclose(cc, py, atol=1e-12, rtol=0.0)
        self.assertIsInstance(bfg.mat4_to_pose6d(np.eye(4)), tuple)

    def test_flying_pixels_exact_mixed_depths_and_borders(self):
        from cpp_core import _rebot_cpp_core as C
        rng = np.random.default_rng(20261125)
        for H, W in ((1, 1), (1, 9), (9, 1), (17, 23), (48, 64), (96, 128)):
            for _ in range(12):
                mm = (rng.normal(size=(H, W)) * 350.0 + 650.0).astype(np.float32)
                r = rng.random((H, W))
                mm[r < 0.06] = np.nan
                mm[(r >= 0.06) & (r < 0.11)] = np.inf
                mm[(r >= 0.11) & (r < 0.15)] = -np.inf
                # Deliberately independent valid bits: the reference semantics
                # use invalid neighbours as +/-1e9 but still gate only on valid.
                valid = rng.random((H, W)) < 0.72
                for ks in (1, 3, 5, 7):
                    py = bfg.flying_pixels(mm, valid, ks=ks)
                    cc = C.flying_pixels(mm, valid.astype(np.uint8), ks).astype(bool)
                    self.assertTrue(np.array_equal(py, cc),
                                    f"flying mismatch H{H} W{W} ks{ks}")

    def test_ellipse_erode_dilate_exact_opencv_radius_1_to_15(self):
        from cpp_core import _rebot_cpp_core as C
        rng = np.random.default_rng(7)
        base = (rng.random((53, 47)) < 0.32).astype(np.uint8)
        base[:, 0] = 1
        base[0, :] = 1
        base[10:32, 12:35] = 1  # solid interior so erosion is non-trivial
        for r in range(1, 16):
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            er_py = cv2.erode(base, kern)
            di_py = cv2.dilate(base, kern)
            er_cc = C._ellipse_erode(base, r)
            di_cc = C._ellipse_dilate(base, r)
            self.assertTrue(np.array_equal(er_py, er_cc), f"erode r{r}")
            self.assertTrue(np.array_equal(di_py, di_cc), f"dilate r{r}")
        # OpenCV ignores outside-image kernel samples; a full mask therefore
        # stays full even at the border. This edge case is part of the gate.
        full = np.ones((19, 23), np.uint8)
        for r in (1, 7, 15):
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            self.assertTrue(np.array_equal(cv2.erode(full, kern), C._ellipse_erode(full, r)))

    def test_mask_cloud_base_exact_points_none_and_edge_masks(self):
        from cpp_core import _rebot_cpp_core as C
        checked_nonempty = 0
        for seed in range(8):
            mm, mask, K, T = _synthetic_scene(seed)
            erode_px = 1 + seed % 8
            for min_points in (5, 30, 100000):
                py = bfg.mask_cloud_base(mm, mask, K, T,
                                         erode_px=erode_px, min_points=min_points)
                cc = C.mask_cloud_base(mm, mask, K, T, erode_px, min_points,
                                       3.0, 0.02, 5, 15.0, 0.04)
                self.assertEqual(py is None, cc is None,
                                 f"None mismatch seed{seed} min{min_points}")
                if py is None:
                    continue
                cc = np.asarray(cc)
                self.assertEqual(py.shape, cc.shape)
                self.assertLessEqual(float(np.max(np.abs(py - cc))), 1e-12)
                checked_nonempty += 1
        self.assertGreater(checked_nonempty, 0)

    def test_mask_cloud_base_real_log_frame_when_available(self):
        from cpp_core import _rebot_cpp_core as C
        log_dir = DEVARM / "Log" / "stop"
        if not log_dir.is_dir():
            self.skipTest("no real stop-frame Log directory")
        sample = None
        for session in sorted(log_dir.iterdir()):
            if ((session / "depth_mm.png").is_file()
                    and (session / "mask.png").is_file()):
                sample = session
                break
        if sample is None:
            self.skipTest("no depth_mm.png/mask.png stop frame")
        depth = cv2.imread(str(sample / "depth_mm.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(sample / "mask.png"), cv2.IMREAD_UNCHANGED)
        H, W = depth.shape[:2]
        K = np.array([[600.0, 0.0, W / 2.0],
                      [0.0, 600.0, H / 2.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.eye(4)
        py = bfg.mask_cloud_base(depth, mask, K, T, min_points=30)
        cc = C.mask_cloud_base(depth, mask, K, T, 3, 30, 3.0, 0.02,
                               5, 15.0, 0.04)
        self.assertEqual(py is None, cc is None)
        if py is not None:
            self.assertEqual(py.shape, cc.shape)
            self.assertLessEqual(float(np.max(np.abs(py - np.asarray(cc)))), 1e-12)

    def test_measure_local_table_z_exact_and_wrapper_resize(self):
        from cpp_core import _rebot_cpp_core as C
        H, W = 90, 120
        checked = 0
        for seed in range(5):
            mm, mask, K, T = _synthetic_scene(20 + seed, H, W)
            obj = np.array([-0.0104 + 0.002 * seed, -0.0255, 0.72], dtype=np.float64)
            for use_mask in (mask, None):
                py = bfg.measure_local_table_z(mm, use_mask, K, T, obj, min_points=10)
                cc = C.measure_local_table_z(mm, use_mask, K, T, obj,
                                             0.04, 0.22, 0.9, 10)
                self.assertEqual(py is None, cc is None)
                if py is not None:
                    self.assertLessEqual(abs(float(py) - float(cc)), 1e-12)
                    checked += 1
        self.assertGreater(checked, 0)

        # Edge cases: narrow/tiny shapes, all-zero/all-one/edge-touching masks,
        # and degenerate radius parameters.
        rng = np.random.default_rng(20261126)
        for nh in (1, 3, 5, 17):
            for nw in (1, 2, 3, 4, 5, 19):
                nmm = (650.0 + rng.normal(0.0, 0.5, (nh, nw))).astype(np.float32)
                nK = np.array([[500.0, 0.0, nw / 2.0],
                               [0.0, 500.0, nh / 2.0],
                               [0.0, 0.0, 1.0]], dtype=np.float64)
                nT = np.eye(4, dtype=np.float64)
                nobj = np.array([0.0, 0.0, 0.80], dtype=np.float64)
                zmask = np.zeros((nh, nw), dtype=np.uint8)
                omask = np.ones((nh, nw), dtype=np.uint8)
                emask = np.zeros((nh, nw), dtype=np.uint8)
                emask[0, 0] = 1
                emask[-1, -1] = 1
                for m_case in (None, zmask, omask, emask):
                    py = bfg.measure_local_table_z(
                        nmm, m_case, nK, nT, nobj, r_in_m=0.0, r_out_m=0.5, min_points=1)
                    cc = C.measure_local_table_z(
                        nmm, m_case, nK, nT, nobj, 0.0, 0.5, 0.9, 1)
                    self.assertEqual(py is None, cc is None)
                    if py is not None:
                        self.assertLessEqual(abs(float(py) - float(cc)), 1e-12)

        mm_deg, mask_deg, K_deg, T_deg = _synthetic_scene(33, H, W)
        obj_deg = np.array([-0.01, -0.02, 0.72], dtype=np.float64)
        for r_in, r_out in ((0.25, 0.10), (-0.1, -0.05)):
            py = bfg.measure_local_table_z(
                mm_deg, mask_deg, K_deg, T_deg, obj_deg,
                r_in_m=r_in, r_out_m=r_out, min_points=1)
            cc = C.measure_local_table_z(
                mm_deg, mask_deg, K_deg, T_deg, obj_deg, r_in, r_out, 0.9, 1)
            self.assertIsNone(py)
            self.assertIsNone(cc)

        # The Python dispatch performs the NEAREST resize before calling C++.
        mm, mask, K, T = _synthetic_scene(99, H, W)
        small = mask[::2, ::2]
        obj = np.array([-0.0104, -0.0255, 0.72], dtype=np.float64)
        py = bfg.measure_local_table_z(mm, small, K, T, obj, min_points=10)
        bfg.set_cpp_vision_enabled(True)
        cc = bfg.measure_local_table_z(mm, small, K, T, obj, min_points=10)
        self.assertEqual(py is None, cc is None)
        if py is not None:
            self.assertLessEqual(abs(float(py) - float(cc)), 1e-12)

    def test_measure_local_table_z_real_log_frame_when_available(self):
        import json
        from cpp_core import _rebot_cpp_core as C
        log_dir = DEVARM / "Log" / "stop"
        if not log_dir.is_dir():
            self.skipTest("no real stop-frame Log directory")
        samples = []
        for session in sorted(log_dir.iterdir(), reverse=True):
            inf_p = session / "info.json"
            dep_p = session / "depth_mm.png"
            msk_p = session / "mask.png"
            if inf_p.is_file() and dep_p.is_file() and msk_p.is_file():
                try:
                    info = json.loads(inf_p.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if all(k in info and info[k] is not None
                       for k in ("K", "T_cam2base", "object_top_xyz_m")):
                    samples.append((session, info))
                    if len(samples) >= 5:
                        break
        if not samples:
            self.skipTest("no stop frame with K/T_cam2base/object_top_xyz_m")
        for session, info in samples:
            depth = cv2.imread(
                str(session / "depth_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
            mask = cv2.imread(str(session / "mask.png"), cv2.IMREAD_UNCHANGED)
            K = np.asarray(info["K"], dtype=np.float64)
            T = np.asarray(info["T_cam2base"], dtype=np.float64)
            obj = np.asarray(info["object_top_xyz_m"], dtype=np.float64).reshape(3)
            for use_mask in (mask, None):
                py = bfg.measure_local_table_z(depth, use_mask, K, T, obj)
                m_arg = (use_mask > 0).astype(np.uint8) if use_mask is not None else None
                cc = C.measure_local_table_z(depth, m_arg, K, T, obj)
                self.assertEqual(py is None, cc is None, f"{session.name} mask={use_mask is not None}")
                if py is not None:
                    self.assertLessEqual(
                        abs(float(py) - float(cc)), 1e-12,
                        f"{session.name} mask={use_mask is not None}: py={py} cc={cc}")

    def test_rotation_cleanup_exactness_and_invalid_input(self):
        from cpp_core import _rebot_cpp_core as C
        from utils.transforms import (
            canonicalize_parallel_gripper_tcp_rotation as py_canon,
            mat4_to_pose6d as py_pose,
            rotation_matrix_to_euler_zyx as py_euler,
        )
        rng = np.random.default_rng(11)
        max_canon = max_euler = max_pose = 0.0
        for _ in range(500):
            A = rng.normal(size=(3, 3))
            Q, _ = np.linalg.qr(A)
            if np.linalg.det(Q) < 0:
                Q[:, 0] *= -1.0
            R = Q + 1e-7 * rng.normal(size=(3, 3))
            c_err = np.max(np.abs(C.canonicalize_parallel_gripper_tcp_rotation(R) - py_canon(R)))
            e_err = np.max(np.abs(C.rotation_matrix_to_euler_zyx(R) - np.asarray(py_euler(R))))
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = rng.normal(size=3)
            p_err = np.max(np.abs(np.asarray(C.mat4_to_pose6d(T)) - np.asarray(py_pose(T))))
            max_canon = max(max_canon, float(c_err))
            max_euler = max(max_euler, float(e_err))
            max_pose = max(max_pose, float(p_err))
            out = C.canonicalize_parallel_gripper_tcp_rotation(R)
            self.assertAlmostEqual(float(np.linalg.det(out)), 1.0, places=10)
            self.assertLessEqual(float(np.max(np.abs(out @ out.T - np.eye(3)))), 1e-10)
        self.assertLessEqual(max_canon, 1e-12)
        self.assertLessEqual(max_euler, 1e-12)
        self.assertLessEqual(max_pose, 1e-12)
        # Gimbal-lock boundary: sy <= 1e-6 must use the same rz=0 branch.
        for ang in (np.pi / 2.0, -np.pi / 2.0):
            Ry = np.array([[np.cos(ang), 0.0, np.sin(ang)],
                           [0.0, 1.0, 0.0],
                           [-np.sin(ang), 0.0, np.cos(ang)]])
            np.testing.assert_allclose(C.rotation_matrix_to_euler_zyx(Ry),
                                       np.asarray(py_euler(Ry)),
                                       atol=1e-12, rtol=0.0)
        for bad in (np.nan, np.inf):
            R = np.eye(3)
            R[0, 0] = bad
            with self.assertRaises(ValueError):
                C.rotation_matrix_to_euler_zyx(R)
            with self.assertRaises(ValueError):
                C.canonicalize_parallel_gripper_tcp_rotation(R)

    def test_top_cloud_and_attitude_imports_follow_dispatch(self):
        from utils.ik_geometry import _top_cloud_base
        import utils.attitude_candidates as attitude
        mm, mask, K, T = _synthetic_scene(2)
        py = _top_cloud_base(mm, mask, K, T, erode_px=3, band_m=0.008, min_points=5)
        self.assertIsNotNone(py)
        bfg.set_cpp_vision_enabled(True)
        cc = _top_cloud_base(mm, mask, K, T, erode_px=3, band_m=0.008, min_points=5)
        self.assertIsNotNone(cc)
        np.testing.assert_allclose(cc[0], py[0], atol=1e-12, rtol=0.0)
        self.assertAlmostEqual(cc[1], py[1], delta=1e-12)
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(attitude.canonicalize_parallel_gripper_tcp_rotation(R),
                                   bfg.canonicalize_parallel_gripper_tcp_rotation(R),
                                   atol=1e-12, rtol=0.0)
        self.assertEqual(attitude.mat4_to_pose6d(np.eye(4)), bfg.mat4_to_pose6d(np.eye(4)))

    def test_speed_gates_mask_cloud_and_tcp_canonicalize(self):
        from cpp_core import _rebot_cpp_core as C
        H, W = 480, 640
        v, u = np.mgrid[:H, :W]
        fmm = (650.0 + 0.04 * (u - W / 2) + 0.02 * (v - H / 2)).astype(np.float32)
        mask = np.zeros((H, W), np.uint8)
        mask[200:280, 280:360] = 1
        fmm[mask.astype(bool)] -= 45.0
        mm = np.rint(fmm).astype(np.uint16)
        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        # Warm both paths.
        bfg.mask_cloud_base(mm, mask, K, T, min_points=30)
        C.mask_cloud_base(mm, mask, K, T, 3, 30, 3.0, 0.02, 5, 15.0, 0.04)
        # Interleave the two implementations and alternate order. This keeps
        # the ratio meaningful when the whole offline test suite is running
        # concurrently on a loaded machine, without weakening the >=10x gate.
        py_samples, cc_samples = [], []
        py_call = lambda: bfg.mask_cloud_base(mm, mask, K, T, min_points=30)
        cc_call = lambda: C.mask_cloud_base(mm, mask, K, T, 3, 30, 3.0, 0.02,
                                            5, 15.0, 0.04)
        for i in range(21):
            first, second = (py_call, cc_call) if i % 2 == 0 else (cc_call, py_call)
            t0 = time.perf_counter(); first(); dt_first = time.perf_counter() - t0
            t0 = time.perf_counter(); second(); dt_second = time.perf_counter() - t0
            if i % 2 == 0:
                py_samples.append(dt_first * 1e3); cc_samples.append(dt_second * 1e3)
            else:
                cc_samples.append(dt_first * 1e3); py_samples.append(dt_second * 1e3)
        py_ms = float(np.median(py_samples))
        cc_ms = float(np.median(cc_samples))
        ratio = py_ms / cc_ms
        print(f"[vision-speed] mask_cloud python={py_ms:.3f}ms cpp={cc_ms:.3f}ms ratio={ratio:.1f}x")
        self.assertGreaterEqual(ratio, 10.0)

        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        py_us = _median_batch_us(
            lambda: bfg._py_canonicalize_parallel_gripper_tcp_rotation(R), 20, 7)
        cc_us = _median_batch_us(
            lambda: C.canonicalize_parallel_gripper_tcp_rotation(R), 200, 7)
        cratio = py_us / cc_us
        print(f"[vision-speed] canonicalize python={py_us:.2f}us cpp={cc_us:.2f}us ratio={cratio:.1f}x")
        self.assertGreaterEqual(cratio, 5.0)

    def test_speed_gate_measure_local_table_z_720p(self):
        from cpp_core import _rebot_cpp_core as C
        H, W = 720, 1280
        rng = np.random.default_rng(20261126)
        v, u = np.mgrid[:H, :W]
        # Tilted camera ~40 deg looking at table z=0 around (0.50, 0.0, 0.04)
        obj = np.array([0.50, 0.0, 0.045], dtype=np.float64)
        K = np.array([[612.0, 0.0, W / 2.0],
                      [0.0, 612.0, H / 2.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.array([
            [0.0, -0.766, 0.643, 0.15],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -0.643, -0.766, 0.38],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        # Synthesize a depth image hitting the z=0 plane in base frame
        x_n = (u - K[0, 2]) / K[0, 0]
        y_n = (v - K[1, 2]) / K[1, 1]
        dir_z = T[2, 0] * x_n + T[2, 1] * y_n + T[2, 2]
        z_cam = np.where(dir_z < -0.1, -T[2, 3] / dir_z, 0.0)
        mm = (z_cam * 1000.0 + rng.normal(0.0, 0.3, (H, W))).astype(np.float32)
        mm[(z_cam <= 0.05) | (z_cam > 0.95)] = 0.0
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[320:400, 600:680] = 1
        mm[mask.astype(bool)] -= 45.0

        py_ref = bfg.measure_local_table_z(mm, mask, K, T, obj)
        cc_ref = C.measure_local_table_z(mm, mask, K, T, obj)
        self.assertIsNotNone(py_ref)
        self.assertIsNotNone(cc_ref)
        self.assertLessEqual(abs(float(py_ref) - float(cc_ref)), 1e-12)

        for use_mask in (mask, None):
            py_call = lambda m=use_mask: bfg.measure_local_table_z(mm, m, K, T, obj)
            cc_call = lambda m=use_mask: C.measure_local_table_z(mm, m, K, T, obj)
            py_call()
            cc_call()
            py_samples, cc_samples = [], []
            for i in range(9):
                first, second = (py_call, cc_call) if i % 2 == 0 else (cc_call, py_call)
                t0 = time.perf_counter(); first(); dt_first = (time.perf_counter() - t0) * 1e3
                t0 = time.perf_counter(); second(); dt_second = (time.perf_counter() - t0) * 1e3
                if i % 2 == 0:
                    py_samples.append(dt_first); cc_samples.append(dt_second)
                else:
                    cc_samples.append(dt_first); py_samples.append(dt_second)
            py_ms = float(np.median(py_samples))
            cc_ms = float(np.median(cc_samples))
            ratio = py_ms / cc_ms
            tag = "mask" if use_mask is not None else "nomask"
            print(f"[vision-speed] measure_local_table_z 720x1280 ({tag}) python={py_ms:.2f}ms cpp={cc_ms:.2f}ms ratio={ratio:.1f}x")
            self.assertGreaterEqual(ratio, 5.0)
            self.assertLess(cc_ms, 12.0)

    def test_fit_table_plane_base_parity_and_boundaries(self):
        from cpp_core import _rebot_cpp_core as C

        # Empty / sparse / insufficient points return None on both paths.
        H, W = 240, 320
        K = np.array([[400.0, 0.0, W / 2.0],
                      [0.0, 400.0, H / 2.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        for bad_mm in (
            np.zeros((H, W), dtype=np.float32),
            np.full((H, W), np.nan, dtype=np.float32),
            np.full((H, W), 1200.0, dtype=np.float32),  # > max_depth_m=0.9
        ):
            bfg.set_cpp_vision_enabled(False)
            self.assertIsNone(bfg.fit_table_plane_base(bad_mm, K, T))
            bfg.set_cpp_vision_enabled(True)
            self.assertIsNone(bfg.fit_table_plane_base(bad_mm, K, T))
            self.assertIsNone(C.fit_table_plane_base(bad_mm, None, K, T))

        # Synthetic tilted table + outliers + exclude_mask (including mismatched mask resize).
        H, W = 480, 640
        K = np.array([[520.0, 0.0, W / 2.0],
                      [0.0, 520.0, H / 2.0],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        ang = np.deg2rad(3.5)
        Rx = np.array([[1.0, 0.0, 0.0],
                       [0.0, np.cos(ang), -np.sin(ang)],
                       [0.0, np.sin(ang), np.cos(ang)]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rx
        T[:3, 3] = [0.10, -0.05, 0.42]
        rng = np.random.default_rng(20261126)
        v, u = np.mgrid[:H, :W]
        mm = (560.0 + 0.02 * (u - W / 2.0) + rng.normal(0.0, 0.35, (H, W))).astype(np.float32)
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[160:280, 220:380] = 255
        mm[mask > 0] -= 65.0  # elevated object block
        outliers = rng.random((H, W)) < 0.04
        mm[outliers] -= 95.0

        bfg.set_cpp_vision_enabled(False)
        py_res = bfg.fit_table_plane_base(mm, K, T, exclude_mask=mask)
        bfg.set_cpp_vision_enabled(True)
        cc_res = bfg.fit_table_plane_base(mm, K, T, exclude_mask=mask)
        self.assertIsNotNone(py_res)
        self.assertIsNotNone(cc_res)
        self.assertEqual(set(cc_res.keys()), {"n", "d", "n_inliers", "tilt_deg", "height_m"})
        self.assertIsInstance(cc_res["n"], list)
        self.assertIsInstance(cc_res["n_inliers"], int)

        n_py = np.asarray(py_res["n"], dtype=np.float64)
        n_cc = np.asarray(cc_res["n"], dtype=np.float64)
        ang_err_deg = float(np.degrees(np.arccos(np.clip(float(n_py @ n_cc), -1.0, 1.0))))
        self.assertLess(ang_err_deg, 0.05)
        self.assertLess(abs(float(py_res["height_m"]) - float(cc_res["height_m"])) * 1000.0, 0.5)
        self.assertLess(abs(float(py_res["tilt_deg"]) - float(cc_res["tilt_deg"])), 0.05)
        self.assertLess(
            abs(int(py_res["n_inliers"]) - int(cc_res["n_inliers"])) / max(1, int(py_res["n_inliers"])),
            0.02,
        )

        # Mismatched exclude_mask shape resizes cleanly via INTER_NEAREST in wrapper.
        cc_small_mask = bfg.fit_table_plane_base(mm, K, T, exclude_mask=mask[::2, ::2])
        self.assertIsNotNone(cc_small_mask)
        self.assertLess(abs(float(cc_small_mask["tilt_deg"]) - float(py_res["tilt_deg"])), 0.05)

        # Custom rng stays strictly on Python baseline even when _USE_CPP_VISION=True.
        py_custom_a = bfg.fit_table_plane_base(mm, K, T, exclude_mask=mask, rng=np.random.default_rng(77))
        bfg.set_cpp_vision_enabled(False)
        py_custom_b = bfg.fit_table_plane_base(mm, K, T, exclude_mask=mask, rng=np.random.default_rng(77))
        self.assertEqual(py_custom_a, py_custom_b)

    def test_fit_table_plane_base_real_snapshot_192504_parity_and_speed(self):
        import json
        snap_dir = DEVARM / "Log" / "stop" / "20261126-192504_orange_rectangular_block"
        if not (snap_dir / "depth_mm.png").is_file() or not (snap_dir / "info.json").is_file():
            self.skipTest("20261126-192504 snapshot absent")

        info = json.loads((snap_dir / "info.json").read_text(encoding="utf-8"))
        depth = cv2.imread(str(snap_dir / "depth_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        mask = cv2.imread(str(snap_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
        K = np.asarray(info["K"], dtype=np.float64)
        T = np.asarray(info["T_cam2base"], dtype=np.float64)

        bfg.set_cpp_vision_enabled(False)
        py_res = bfg.fit_table_plane_base(depth, K, T, exclude_mask=mask)
        bfg.set_cpp_vision_enabled(True)
        cc_res = bfg.fit_table_plane_base(depth, K, T, exclude_mask=mask)
        self.assertIsNotNone(py_res)
        self.assertIsNotNone(cc_res)
        n_py = np.asarray(py_res["n"], dtype=np.float64)
        n_cc = np.asarray(cc_res["n"], dtype=np.float64)
        ang_err = float(np.degrees(np.arccos(np.clip(float(n_py @ n_cc), -1.0, 1.0))))
        self.assertLess(
            abs(int(py_res["n_inliers"]) - int(cc_res["n_inliers"])) / max(1, int(py_res["n_inliers"])),
            0.15,
        )
        self.assertLess(ang_err, 3.0)

        def _py_call():
            bfg.set_cpp_vision_enabled(False)
            return bfg.fit_table_plane_base(depth, K, T, exclude_mask=mask)

        def _cc_call():
            bfg.set_cpp_vision_enabled(True)
            return bfg.fit_table_plane_base(depth, K, T, exclude_mask=mask)

        _py_call()
        _cc_call()
        py_samples, cc_samples = [], []
        for i in range(15):
            first, second = (_py_call, _cc_call) if i % 2 == 0 else (_cc_call, _py_call)
            t0 = time.perf_counter(); first(); dt_first = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter(); second(); dt_second = (time.perf_counter() - t0) * 1e3
            if i % 2 == 0:
                py_samples.append(dt_first); cc_samples.append(dt_second)
            else:
                cc_samples.append(dt_first); py_samples.append(dt_second)
        bfg.set_cpp_vision_enabled(False)
        py_ms = float(np.median(py_samples))
        cc_ms = float(np.median(cc_samples))
        ratio = py_ms / cc_ms
        print(f"[vision-speed] fit_table_plane_base 192504 (848x480) python={py_ms:.2f}ms cpp={cc_ms:.2f}ms ratio={ratio:.1f}x")
        self.assertLess(cc_ms, 5.0)
        self.assertGreaterEqual(ratio, 5.0)


if __name__ == "__main__":
    unittest.main()
