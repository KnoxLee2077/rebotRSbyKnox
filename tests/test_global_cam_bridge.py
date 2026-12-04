"""Offline tests for the global-camera bridge + J1 look-at relay
(20261123-06). All geometry is synthetic — no camera, no arm, no CAN.

Covers the four task-book gates:
1. shared-view "paper bridge" recovers T_global2base to <1 mm / <0.1 deg
   for BOTH pinhole and fisheye images, and rejects a 25 deg tilted page
   or 12 mm of inter-frame jitter with ValueError;
2. the out-of-box Linear-preset HFOV estimate (86 deg vs a true 78 deg)
   keeps the J1 look-at error < 5 deg at a far blind-spot target;
3. select_global_lookat_target obeys the J1 = -atan2(y,x) sign contract
   and drops over-reach / J1-limit candidates;
4. rotate_j1_to_rad keeps the extracted _j1_lead motion tail bit-compatible
   (delegation + the trajectory shape gates), reusing the FakeController
   harness from tests/test_j1_lead.py.
"""

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

GRASP_ROOT = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import utils.global_cam_bridge as gcb  # noqa: E402
from utils import grasp_flow  # noqa: E402
from utils.base_frame_grasp import j1_needed_rad  # noqa: E402
from utils.transforms import pose6d_to_mat4, rotation_matrix_to_euler_zyx  # noqa: E402
from tests.test_j1_lead import (  # noqa: E402
    FakeController, FakeDriver, JL, READY6, _ik_q1, _run_lead,
)

W, H = 2560, 1440
MARKER_LEN = 0.10
MARKER_ID = 0
DICT_ID = 0


# ---------------------------------------------------------------------------
# synthetic camera + marker rendering helpers
# ---------------------------------------------------------------------------

def _k_hfov(w, h, hfov_deg):
    fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[fx, 0.0, w / 2.0], [0.0, fx, h / 2.0], [0.0, 0.0, 1.0]])


def _intr(K, D, model):
    return gcb.GlobalIntrinsics(
        K=np.asarray(K, dtype=np.float64), D=np.asarray(D, dtype=np.float64).reshape(1, -1),
        model=model, width=W, height=H, source="test")


def _look_at(cam_pos, target, roll_deg=0.0):
    """T_global2base whose +Z optical axis aims at `target` (+ y ~ down)."""
    z = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    if roll_deg:
        c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cam_pos
    return T


def _flat_marker(x, y, z, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    T[:3, 3] = [x, y, z]
    return T


def _marker_texture(side_px=240):
    d = cv2.aruco.getPredefinedDictionary(DICT_ID)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(d, MARKER_ID, side_px, borderBits=1)
    return cv2.aruco.drawMarker(d, MARKER_ID, sidePx=side_px, borderBits=1)


def _distort_image(ideal_gray, K, D, model):
    """Apply the distortion model to an ideal pinhole image (full-res map —
    any interpolation error would land inside the marker quad)."""
    if D is None or not np.any(np.asarray(D, dtype=np.float64)):
        return ideal_gray
    xs = np.arange(W, dtype=np.float64)
    ys = np.arange(H, dtype=np.float64)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 1, 2)
    if model == "fisheye":
        und = cv2.fisheye.undistortPoints(grid, K, np.asarray(D).reshape(4, 1), P=K)
    else:
        und = cv2.undistortPoints(grid, K, np.asarray(D).reshape(-1, 1), P=K)
    und = und.reshape(H, W, 2)
    return cv2.remap(ideal_gray, und[..., 0].astype(np.float32),
                     und[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderValue=255)


def _render_marker_image(T_marker2base, T_global2base, K, D, model):
    """Draw the flat ArUco page as the global camera would see it. The quad
    warp always targets the IDEAL pinhole projection — _distort_image then
    synthesises the pixel-level distortion (double-distorting would shift
    the corners by pixels)."""
    half = MARKER_LEN / 2.0
    corners = np.array(
        [[-half, half, 0.0], [half, half, 0.0],
         [half, -half, 0.0], [-half, -half, 0.0]], dtype=np.float64)
    T_m2g = np.linalg.inv(T_global2base) @ T_marker2base
    rvec, _ = cv2.Rodrigues(T_m2g[:3, :3])
    tvec = T_m2g[:3, 3]
    pts = cv2.projectPoints(
        corners.reshape(-1, 1, 3), rvec, tvec, K,
        np.zeros(5, dtype=np.float64))[0].reshape(-1, 2)
    tex = _marker_texture(480)
    # the generated texture IS the whole marker (its black border is part of
    # the pattern) — outer corners map to the marker's physical corners.
    src = np.array([[0.0, 0.0], [480.0, 0.0], [480.0, 480.0], [0.0, 480.0]], np.float32)
    # 4x supersampled warp + INTER_AREA downsample keeps the marker edge
    # sub-pixel exact — corner detection is CORNER_REFINE_NONE upstream.
    ss = 4
    Hm = cv2.getPerspectiveTransform(src, (pts * ss).astype(np.float32))
    ideal_big = np.full((H * ss, W * ss), 255, np.uint8)
    cv2.warpPerspective(tex, Hm, (W * ss, H * ss), dst=ideal_big,
                        flags=cv2.INTER_LINEAR, borderValue=255)
    ideal = cv2.resize(ideal_big, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(_distort_image(ideal, K, D, model), cv2.COLOR_GRAY2BGR)


def _project(T_global2base, K, D, model, xyz):
    """Project a base-frame 3D point into the synthetic global image."""
    T = np.linalg.inv(T_global2base)
    pc = T[:3, :3] @ np.asarray(xyz, dtype=np.float64) + T[:3, 3]
    rvec = np.zeros(3)
    if model == "fisheye":
        pts = cv2.fisheye.projectPoints(
            pc.reshape(1, 1, 3), rvec, np.zeros(3), K, np.asarray(D).reshape(4))[0].reshape(-1, 2)
    else:
        pts = cv2.projectPoints(
            pc.reshape(1, 3), rvec, np.zeros(3), K, np.asarray(D).reshape(-1))[0].reshape(-1, 2)
    return float(pts[0, 0]), float(pts[0, 1])


def _pose_err(T_est, T_gt):
    dt = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    dR = np.asarray(T_gt[:3, :3]).T @ np.asarray(T_est[:3, :3])
    ang = math.degrees(math.acos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
    return dt, ang


# ---------------------------------------------------------------------------
# 1 — bridge extrinsics recovery (pinhole + fisheye) and rejection gates
# ---------------------------------------------------------------------------

class BridgeSolveTests(unittest.TestCase):
    # Hand-held global camera ~0.25 m from the page, aimed near its centre
    # (a slanted side view with 15 deg roll). The upstream detector runs
    # CORNER_REFINE_NONE and the default approxPolyDP accuracy, so the
    # render needs a centred, large marker for the <1 mm / <0.1 deg gate.
    T_G2B = _look_at((0.44, -0.18, 0.18), (0.38, -0.12, 0.0), roll_deg=15.0)
    T_M2B = _flat_marker(0.38, -0.12, 0.002, yaw_deg=30.0)

    def _roundtrip(self, model):
        K = _k_hfov(W, H, 86.0)
        if model == "fisheye":
            D = np.array([-0.012, 0.002, -0.0002, 0.0001])
        else:
            D = np.array([-0.008, 0.002, 0.0, 0.0, 0.0])
        intr = _intr(K, D, model)
        img = _render_marker_image(self.T_M2B, self.T_G2B, K, D, model)
        pose = gcb.detect_marker_global(img, intr, MARKER_LEN, DICT_ID, MARKER_ID)
        self.assertIsNotNone(pose, f"{model}: marker not detected in synthetic image")
        self.assertEqual(pose.id, MARKER_ID)
        samples = [(self.T_M2B.copy(), pose.T_marker2cam.copy()) for _ in range(8)]
        ext = gcb.solve_bridge_extrinsics(samples)
        dt, ang = _pose_err(ext.T_global2base, self.T_G2B)
        self.assertLess(dt, 1.0e-3, f"{model}: translation error {dt*1000:.2f} mm")
        self.assertLess(ang, 0.1, f"{model}: rotation error {ang:.3f} deg")
        self.assertAlmostEqual(ext.marker_z_base_m, 0.002, places=6)
        return ext

    def test_pinhole_recovers_extrinsics(self):
        self._roundtrip("pinhole")

    def test_fisheye_recovers_extrinsics(self):
        self._roundtrip("fisheye")

    def test_tilted_page_rejected(self):
        # marker tilted 25 deg off the table: R[:,2] tips from vertical.
        tilt = np.eye(4)
        c, s = math.cos(math.radians(25.0)), math.sin(math.radians(25.0))
        tilt[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        T_tilted = tilt @ self.T_M2B
        T_tilted[:3, 3] = self.T_M2B[:3, 3]
        samples = [(T_tilted.copy(), np.eye(4)) for _ in range(8)]
        with self.assertRaises(ValueError):
            gcb.solve_bridge_extrinsics(samples)

    def test_jittered_page_rejected(self):
        samples = [(self.T_M2B.copy(), np.eye(4)) for _ in range(8)]
        moved = self.T_M2B.copy()
        moved[0, 3] += 0.012  # 12 mm frame-to-frame translation
        samples[4] = (moved, np.eye(4))
        with self.assertRaises(ValueError):
            gcb.solve_bridge_extrinsics(samples)


# ---------------------------------------------------------------------------
# 2 — estimated-Linear intrinsics tolerance at a far blind-spot target
# ---------------------------------------------------------------------------

class EstimatedIntrinsicsTests(unittest.TestCase):
    def test_hfov78_vs_hfov86_j1_error(self):
        K_real = _k_hfov(W, H, 78.0)
        K_est = _k_hfov(W, H, 86.0)
        D0 = np.zeros(5)
        T_g2b = _look_at((0.05, -0.62, 0.72), (0.36, -0.08, 0.0), roll_deg=15.0)
        # bridge anchor: the page near the arm's forward workspace centre
        T_m2b = _flat_marker(0.40, -0.05, 0.002, yaw_deg=20.0)
        img = _render_marker_image(T_m2b, T_g2b, K_real, D0, "pinhole")
        intr_est = _intr(K_est, D0, "pinhole")
        pose = gcb.detect_marker_global(img, intr_est, MARKER_LEN, DICT_ID, MARKER_ID)
        self.assertIsNotNone(pose)
        ext = gcb.solve_bridge_extrinsics(
            [(T_m2b.copy(), pose.T_marker2cam.copy()) for _ in range(8)])
        # far blind-spot target — pixel from the REAL camera geometry
        z_plane = 0.002 + 0.015
        u, v = _project(T_g2b, K_real, D0, "pinhole", (0.38, 0.28, z_plane))
        self.assertTrue(0.0 < u < W and 0.0 < v < H,
                        f"target pixel ({u:.0f},{v:.0f}) outside synthetic image")
        hit = gcb.ray_plane_xy_base(u, v, intr_est, ext.T_global2base, z_plane)
        self.assertIsNotNone(hit)
        q_est = j1_needed_rad(hit)
        q_true = j1_needed_rad((0.38, 0.28))
        err_deg = abs(math.degrees(q_est - q_true))
        self.assertLess(err_deg, 5.0,
                        f"estimated intrinsics J1 error {err_deg:.2f} deg >= 5 deg")


# ---------------------------------------------------------------------------
# 3 — J1 sign contract + reach/limit filtering
# ---------------------------------------------------------------------------

class _T:
    def __init__(self, arr):
        self._a = np.asarray(arr, dtype=np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self._a


class _Box:
    def __init__(self, xyxy, cls_id, conf):
        self.xyxy = [_T(xyxy)]
        self.cls = [cls_id]
        self.conf = [conf]


class _Boxes(list):
    pass


def _fake_result(dets, names):
    """dets: list of (center_px, cls_id, conf)."""
    rows = []
    for (u, v), cid, conf in dets:
        rows.append(_Box((u - 25, v - 18, u + 25, v + 18), cid, conf))
    return SimpleNamespace(
        masks=None, boxes=_Boxes(rows), obb=None,
        names=names, orig_shape=(H, W, 3))


class SelectLookatTests(unittest.TestCase):
    INTR = _intr(_k_hfov(W, H, 86.0), np.zeros(5), "pinhole")
    J1_LIM = (math.radians(-160.0), math.radians(160.0))
    MARGIN = math.radians(8.0)

    def _run(self, det_points):
        """det_points: {(u,v): (x,y) or None}; dets pick up the mapping."""
        names = {i: f"obj{i}" for i in range(len(det_points))}
        dets = [((u, v), i, c) for i, ((u, v), c) in enumerate(det_points)]
        res = _fake_result(dets, names)
        intr = self.INTR
        return gcb.select_global_lookat_target(
            [res], intr, np.eye(4), z_plane_m=0.0, max_reach_m=0.65,
            j1_limits=self.J1_LIM, j1_margin_rad=self.MARGIN)

    def test_sign_and_filtering(self):
        # left-front, right-front, over-reach, beyond-J1-limit, too-close.
        mapping = {
            (640, 300): ((0.40, 0.20), 0.95),    # left: best conf -> selected
            (300, 200): ((0.40, -0.20), 0.88),
            (100, 100): ((0.90, 0.00), 0.99),    # reach 0.90 > 0.65
            (500, 600): ((-0.40, 0.10), 0.97),   # J1 ~ -166 deg beyond -160
            (900, 650): ((0.05, 0.05), 0.99),    # reach 0.07 < 0.12 dead zone
        }
        rays = {k: v[0] for k, v in mapping.items()}
        with mock.patch.object(
                gcb, "ray_plane_xy_base",
                side_effect=lambda u, v, intr, T, z: rays.get((int(u), int(v)))):
            tgt, stats = self._run([(k, v[1]) for k, v in mapping.items()])
        self.assertIsNotNone(tgt)
        self.assertAlmostEqual(tgt.xy_base_m[0], 0.40, places=6)
        self.assertAlmostEqual(tgt.xy_base_m[1], 0.20, places=6)
        self.assertLess(tgt.q1_goal_rad, 0.0, "left-front must give J1 < 0")
        self.assertEqual(stats["detections"], 5)
        self.assertEqual(stats["dropped_reach"], 1)
        self.assertEqual(stats["dropped_close"], 1)
        self.assertEqual(stats["dropped_j1"], 1)

    def test_right_front_positive_j1(self):
        mapping = {(640, 300): ((0.40, 0.20), 0.50),
                   (300, 200): ((0.40, -0.20), 0.95)}
        rays = {k: v[0] for k, v in mapping.items()}
        with mock.patch.object(
                gcb, "ray_plane_xy_base",
                side_effect=lambda u, v, intr, T, z: rays.get((int(u), int(v)))):
            tgt, _ = self._run([(k, v[1]) for k, v in mapping.items()])
        self.assertIsNotNone(tgt)
        self.assertAlmostEqual(tgt.xy_base_m[1], -0.20, places=6)
        self.assertGreater(tgt.q1_goal_rad, 0.0, "right-front must give J1 > 0")

    def test_nearest_of_near_top_confidence(self):
        # same side, nearer wins inside the confidence eps window.
        mapping = {(640, 300): ((0.40, 0.20), 0.90),   # reach 0.447
                   (300, 200): ((0.30, -0.10), 0.88)}  # reach 0.316 -> picked
        rays = {k: v[0] for k, v in mapping.items()}
        with mock.patch.object(
                gcb, "ray_plane_xy_base",
                side_effect=lambda u, v, intr, T, z: rays.get((int(u), int(v)))):
            tgt, _ = self._run([(k, v[1]) for k, v in mapping.items()])
        self.assertIsNotNone(tgt)
        self.assertAlmostEqual(tgt.reach_m, math.hypot(0.30, -0.10), places=6)

    def test_real_geometry_end_to_end(self):
        # No mocks: project two points through a real synthetic camera and
        # confirm the select path yields the expected J1 signs.
        K = _k_hfov(W, H, 86.0)
        D0 = np.zeros(5)
        T_g2b = _look_at((0.05, -0.62, 0.72), (0.36, -0.08, 0.0), roll_deg=15.0)
        intr = _intr(K, D0, "pinhole")
        z = 0.017
        px_l = _project(T_g2b, K, D0, "pinhole", (0.40, 0.20, z))
        px_r = _project(T_g2b, K, D0, "pinhole", (0.40, -0.20, z))
        for px in (px_l, px_r):
            self.assertTrue(0 < px[0] < W and 0 < px[1] < H)
        res = _fake_result([(px_l, 0, 0.90), (px_r, 0, 0.95)], {0: "block"})
        tgt, stats = gcb.select_global_lookat_target(
            [res], intr, T_g2b, z_plane_m=z, max_reach_m=0.65,
            j1_limits=self.J1_LIM, j1_margin_rad=self.MARGIN)
        self.assertIsNotNone(tgt)
        self.assertGreater(tgt.q1_goal_rad, 0.0)   # (0.40,-0.20) wins (conf)
        hit_l = gcb.ray_plane_xy_base(px_l[0], px_l[1], intr, T_g2b, z)
        np.testing.assert_allclose(hit_l, (0.40, 0.20), atol=2e-3)


# ---------------------------------------------------------------------------
# 4 — rotate_j1_to_rad refactor regression (delegation + identical legs)
# ---------------------------------------------------------------------------

class RotateJ1Tests(unittest.TestCase):
    """The extracted motion tail must behave exactly like the old _j1_lead
    tail; the wrapper only resolves the IK J1 and forwards it."""

    @classmethod
    def setUpClass(cls):
        probe = FakeController(np.zeros(6))
        cls.T_ready = pose6d_to_mat4(*READY6)
        chk = grasp_flow.make_controller_ik_check(probe)
        q = chk(cls.T_ready, np.zeros(6))
        if q is None:
            raise RuntimeError("IK has no solution for the ready pose")
        cls.q_ready = np.asarray(q, dtype=np.float64)
        cls.q_start = cls.q_ready.copy()
        cls.q_start[0] += np.radians(15.0)

    def _run_rotate(self, ctrl, drv, q1_goal, jl=JL, label="[global-lookat]"):
        captured = {}

        def fake_run_path(controller, grasp_driver, Q, wd, stop_s, lbl):
            captured["Q"] = np.asarray(Q, dtype=np.float64).copy()
            captured["label"] = lbl
            return None

        with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_run_path), \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None):
            res = grasp_flow.rotate_j1_to_rad(
                ctrl, drv, q1_goal, jl, label=label)
        return res, captured

    def test_j1_lead_delegates_to_rotate(self):
        ctrl = FakeController(self.q_start)
        drv = FakeDriver([])
        spy = mock.Mock(return_value=True)
        q1g = _ik_q1(ctrl, self.T_ready, self.q_start)
        self.assertIsNotNone(q1g)
        with mock.patch.object(grasp_flow, "rotate_j1_to_rad", spy):
            res = grasp_flow._j1_lead(ctrl, drv, self.T_ready, JL)
        self.assertTrue(res)
        spy.assert_called_once()
        args, kwargs = spy.call_args
        self.assertAlmostEqual(float(args[2]), q1g, places=12)
        self.assertEqual(kwargs.get("label"), "[j1-lead]")

    def test_rotate_disabled_is_noop(self):
        ctrl = FakeController(self.q_start)
        before = ctrl._q_target.copy()
        res, cap = self._run_rotate(ctrl, FakeDriver([]), 0.5,
                                    jl={"enabled": False, "min_delta_deg": 3.0,
                                        "j1_vel_rad_s": 0.5})
        self.assertFalse(res)
        self.assertNotIn("Q", cap)
        np.testing.assert_array_equal(ctrl._q_target, before)

    def test_rotate_below_min_delta(self):
        ctrl = FakeController(self.q_start)
        res, cap = self._run_rotate(ctrl, FakeDriver([]),
                                    float(self.q_start[0]) + math.radians(1.0))
        self.assertFalse(res)
        self.assertNotIn("Q", cap)

    def test_rotate_moves_only_j1_to_goal(self):
        ctrl = FakeController(self.q_start)
        q1g = float(self.q_start[0]) - math.radians(35.0)
        res, cap = self._run_rotate(ctrl, FakeDriver([]), q1g)
        self.assertTrue(res)
        Q = cap["Q"]
        self.assertEqual(cap["label"], "[global-lookat]")
        for j in range(1, 6):
            np.testing.assert_allclose(Q[:, j], self.q_start[j], atol=1e-9)
        self.assertAlmostEqual(float(Q[0, 0]), float(self.q_start[0]), places=9)
        self.assertAlmostEqual(float(Q[-1, 0]), q1g, places=9)
        vj = float(np.max(np.abs(np.diff(Q[:, 0])) / 0.01))
        self.assertLessEqual(vj, JL["j1_vel_rad_s"] + 1e-9)

    def test_j1_lead_label_and_leg_unchanged(self):
        # The legacy entry must still emit the [j1-lead] leg end-to-end.
        ctrl = FakeController(self.q_start)
        res, Q = _run_lead(ctrl, FakeDriver([]), self.T_ready, jl=JL)
        self.assertTrue(res)
        self.assertIsNotNone(Q)
        q1g = _ik_q1(ctrl, self.T_ready, self.q_start)
        self.assertAlmostEqual(float(Q[-1, 0]), q1g, places=9)


# ---------------------------------------------------------------------------
# 5 — 20261127-01 T3/T4/T2 hardening regression tests
# ---------------------------------------------------------------------------

class GlobalCamHardeningTests(unittest.TestCase):
    def test_pinhole_intrinsics_solver_float32_no_crash(self):
        import tempfile
        from scripts.calib import calibrate_global_intrinsics as cgi

        cols, rows, sq = 9, 6, 0.025
        objp = np.zeros((rows * cols, 3), dtype=np.float64)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq

        w, h = 1280, 720
        K_true = _k_hfov(w, h, 78.0)
        D_true = np.array([-0.04, 0.01, 0.0, 0.0, 0.0], dtype=np.float64)
        obj_pts, img_pts = [], []
        poses = [
            ((0.1, -0.2, 0.05), (-0.10, -0.06, 0.55)),
            ((-0.2, 0.15, -0.1), (-0.08, -0.05, 0.60)),
            ((0.25, 0.1, 0.2), (-0.12, -0.08, 0.65)),
            ((-0.15, -0.25, 0.3), (-0.09, -0.04, 0.50)),
            ((0.3, -0.1, -0.25), (-0.11, -0.07, 0.58)),
            ((-0.25, 0.2, 0.15), (-0.07, -0.06, 0.62)),
            ((0.05, 0.3, -0.15), (-0.10, -0.09, 0.52)),
            ((-0.3, -0.1, 0.25), (-0.13, -0.05, 0.68)),
            ((0.2, 0.2, 0.4), (-0.06, -0.08, 0.57)),
            ((-0.1, -0.3, -0.3), (-0.12, -0.04, 0.63)),
            ((0.15, -0.15, 0.5), (-0.08, -0.07, 0.54)),
            ((-0.2, 0.25, -0.35), (-0.11, -0.06, 0.59)),
            ((0.28, -0.22, 0.1), (-0.09, -0.05, 0.66)),
            ((-0.18, 0.12, -0.2), (-0.10, -0.08, 0.51)),
            ((0.12, 0.28, 0.35), (-0.07, -0.06, 0.61)),
            ((0.0, 0.0, 0.0), (-0.10, -0.06, 0.56)),
        ]
        for rv, tv in poses:
            pts, _ = cv2.projectPoints(
                objp.reshape(-1, 1, 3),
                np.asarray(rv, dtype=np.float64),
                np.asarray(tv, dtype=np.float64),
                K_true, D_true,
            )
            obj_pts.append(objp.copy())  # float64 input like main()
            img_pts.append(pts.reshape(-1, 2).astype(np.float64))

        rms, K_est, D_est = cgi.solve_intrinsics_from_points(
            obj_pts, img_pts, (w, h), model="pinhole")
        self.assertLess(rms, 0.5)
        self.assertEqual(K_est.shape, (3, 3))
        self.assertAlmostEqual(float(K_est[0, 2]), w / 2.0, delta=10.0)
        self.assertAlmostEqual(float(K_est[1, 2]), h / 2.0, delta=10.0)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            np.savez(
                str(tdp / "intrinsics.npz"),
                K=K_est, D=D_est,
                distortion_model=np.array(["pinhole"]),
                image_size=np.array([w, h]),
            )
            loaded = gcb.load_or_estimate_global_intrinsics(tdp, width=w, height=h)
            self.assertEqual((loaded.width, loaded.height), (w, h))
            self.assertEqual(loaded.source, "calibrated_npz")

    def test_theoretical_wrist2base_j1_sign(self):
        from scripts.calib import calibrate_global_bridge as cgb

        ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        T_eye = np.eye(4, dtype=np.float64)
        for j1_deg in (30.0, -45.0):
            Twb = cgb._theoretical_wrist2base(ready_cfg, T_eye, {}, j1_deg=j1_deg)
            q1 = j1_needed_rad((float(Twb[0, 3]), float(Twb[1, 3])))
            self.assertAlmostEqual(q1, math.radians(j1_deg), delta=1e-6)

        ready_off = {"x": 0.20, "y": 0.12, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        for j1_deg in (30.0, -45.0):
            Twb = cgb._theoretical_wrist2base(ready_off, T_eye, {}, j1_deg=j1_deg)
            q1 = j1_needed_rad((float(Twb[0, 3]), float(Twb[1, 3])))
            self.assertAlmostEqual(q1, math.radians(j1_deg), delta=1e-6)

    def test_bridge_rejects_flipped_normal_global_flip_underground_and_roundtrip(self):
        T_m2b = _flat_marker(0.38, -0.12, 0.002, yaw_deg=30.0)
        T_g2b = _look_at((0.44, -0.18, 0.35), (0.38, -0.12, 0.0), roll_deg=15.0)
        T_m2g = np.linalg.inv(T_g2b) @ T_m2b

        # 1. Wrist marker upside-down normal (R[2,2] == -1)
        T_flip_b = T_m2b.copy()
        T_flip_b[:3, :3] = np.diag([1.0, -1.0, -1.0])
        with self.assertRaises(ValueError):
            gcb.solve_bridge_extrinsics([(T_flip_b.copy(), T_m2g.copy()) for _ in range(8)])

        # 2. Global side PnP flip in 2 of 8 frames while wrist is static
        rot90 = np.eye(4, dtype=np.float64)
        rot90[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        samples_flip = [(T_m2b.copy(), T_m2g.copy()) for _ in range(8)]
        samples_flip[2] = (T_m2b.copy(), rot90 @ T_m2g)
        samples_flip[5] = (T_m2b.copy(), rot90 @ T_m2g)
        with self.assertRaises(ValueError):
            gcb.solve_bridge_extrinsics(samples_flip)

        # 3a. Camera solved underground (z < marker_z)
        T_g_under = _look_at((0.44, -0.18, -0.20), (0.38, -0.12, 0.0))
        T_m2g_under = np.linalg.inv(T_g_under) @ T_m2b
        with self.assertRaises(ValueError):
            gcb.solve_bridge_extrinsics([(T_m2b.copy(), T_m2g_under.copy()) for _ in range(8)])

        # 3b. Camera above table but optical axis pointing up (opt_z > 0)
        T_g_up = _look_at((0.44, -0.18, 0.50), (0.64, -0.18, 1.50))
        T_m2g_up = np.linalg.inv(T_g_up) @ T_m2b
        with self.assertRaises(ValueError):
            gcb.solve_bridge_extrinsics([(T_m2b.copy(), T_m2g_up.copy()) for _ in range(8)])

        # 4. Roundtrip 2D error > 20 mm (relax spread gate to verify Gate 4 catches roundtrip)
        samples_rt = []
        for k in range(8):
            tg_k = T_m2g.copy()
            if k < 4:
                tg_k[0, 3] += 0.025
            else:
                tg_k[0, 3] -= 0.025
            samples_rt.append((T_m2b.copy(), tg_k))
        with self.assertRaises(ValueError):
            gcb.solve_bridge_extrinsics(samples_rt, max_global_spread_m=0.10)

    def test_capture_bridge_samples_deduplicates_global_ts(self):
        class _FakeWrist:
            def __init__(self):
                self.calls = 0

            def get_frame(self):
                self.calls += 1
                return np.zeros((60, 80, 3), np.uint8), np.zeros((60, 80), np.uint16)

            def detect_aruco(self, _bgr):
                return gcb.MarkerPose(id=0, T_marker2cam=np.eye(4, dtype=np.float64))

        class _FakeGlobal:
            def __init__(self):
                self.idx = 0
                # Duplicate every timestamp (simulating 60 Hz wrist vs 30 Hz global)
                self.seq = [t for t in range(1, 10) for _ in range(2)]

            def latest(self):
                ts = float(self.seq[min(self.idx, len(self.seq) - 1)])
                self.idx += 1
                img = np.zeros((60, 80, 3), np.uint8)
                return img, ts, None

        wrist = _FakeWrist()
        gcam = _FakeGlobal()
        intr = gcb.GlobalIntrinsics(
            K=_k_hfov(80, 60, 86.0), D=np.zeros((1, 5)),
            model="pinhole", width=80, height=60, source="test",
        )
        seen_x = [0.0]

        def _fake_detect(bgr, _intr, *_a, **_kw):
            T = np.eye(4, dtype=np.float64)
            seen_x[0] += 0.01
            T[0, 3] = seen_x[0]
            return gcb.MarkerPose(id=0, T_marker2cam=T)

        with mock.patch.object(gcb, "detect_marker_global", side_effect=_fake_detect):
            samples = gcb.capture_bridge_samples(
                wrist, gcam, intr, lambda: np.eye(4, dtype=np.float64),
                n_frames=8, timeout_s=2.0,
            )
        self.assertEqual(len(samples), 8)
        self.assertGreaterEqual(wrist.calls, 15, "duplicate _gts frames must be skipped")
        xs = [float(s[1][0, 3]) for s in samples]
        self.assertEqual(len(set(xs)), 8, "all 8 samples must come from distinct global frames")

    def test_adapt_intrinsics_to_frame_rescales_mismatch(self):
        K_1080 = _k_hfov(1920, 1080, 86.0)
        intr = gcb.GlobalIntrinsics(
            K=K_1080, D=np.zeros((1, 5)), model="pinhole",
            width=1920, height=1080, source="estimated_linear_hfov",
        )
        intr_720 = gcb.adapt_intrinsics_to_frame(intr, (720, 1280))
        self.assertEqual((intr_720.width, intr_720.height), (1280, 720))
        self.assertAlmostEqual(float(intr_720.K[0, 2]), 640.0, places=6)
        self.assertAlmostEqual(float(intr_720.K[1, 2]), 360.0, places=6)
        self.assertAlmostEqual(
            float(intr_720.K[0, 0]),
            float(K_1080[0, 0]) * (1280.0 / 1920.0),
            places=6,
        )

        # Aspect-ratio mismatch on calibrated_npz scales cx/fx and cy/fy independently
        intr_cal = gcb.GlobalIntrinsics(
            K=K_1080, D=np.zeros((1, 5)), model="pinhole",
            width=1920, height=1080, source="calibrated_npz",
        )
        logs: list[str] = []
        intr_crop = gcb.adapt_intrinsics_to_frame(intr_cal, (960, 1280), log=logs.append)
        self.assertAlmostEqual(float(intr_crop.K[0, 2]), 640.0, places=6)
        self.assertAlmostEqual(float(intr_crop.K[1, 2]), 480.0, places=6)
        self.assertTrue(any("[GlobalCam][WARN]" in s for s in logs))

    def test_global_cam_flow_resnap_drains_4_and_remounts_free_j1_on_failure(self):
        from utils import global_cam_flow as gcf

        T_g2b = _look_at((0.44, -0.18, 0.45), (0.38, -0.12, 0.0))
        intr = gcb.GlobalIntrinsics(
            K=_k_hfov(640, 480, 86.0), D=np.zeros((1, 5)),
            model="pinhole", width=640, height=480, source="estimated_linear_hfov",
        )
        bridge = gcb.BridgeExtrinsics(
            T_global2base=T_g2b, marker_z_base_m=0.0, n_samples=8, spread_m=0.001,
        )
        gtgt = gcb.GlobalTarget(
            class_name="block", conf=0.95, center_px=(320.0, 240.0),
            xy_base_m=(0.40, 0.20), reach_m=0.447, q1_goal_rad=-0.46,
        )
        fake_best = SimpleNamespace(
            class_name="block", conf=0.95, position=np.array([0.0, 0.0, 0.30]),
        )

        def _make_ops(*, rotated=True):
            return SimpleNamespace(
                rotate_j1_to_rad=mock.Mock(return_value=rotated),
                get_max_joint_jerk=lambda _cfg: None,
                estop_ctx=lambda *_a, **_k: None,
                estop_recover=lambda *_a, **_k: True,
                wait_arm_still=lambda *_a, **_k: {"settled": True},
                read_arm_joint_positions=lambda _c: np.zeros(6),
                update_ready_cfg_for_j1=lambda *_a, **_k: {"j1_deg": -26.0},
                estop_get=lambda: None,
                estimate_grasps=lambda *_a, **_k: [fake_best],
                cam_to_base=lambda *_a, **_k: np.eye(4),
            )

        def _make_session(g_frame=np.zeros((480, 640, 3), np.uint8)):
            gcam = SimpleNamespace(latest=lambda: (g_frame, 1.0, None))
            return gcf.GlobalCamSession(
                cam=gcam, intr=intr, bridge=bridge, calib_dir=Path("."),
                cfg={"resnap_drain_frames": 4, "lookat_reach_slack_m": 0.06, "mask_y_quantile": 0.80},
            )

        model = SimpleNamespace(predict=lambda *_a, **_kw: [])
        ctrl = SimpleNamespace(_n=6, _q_target=np.zeros(6), _send_thread=None)
        drv = SimpleNamespace(_model=SimpleNamespace())
        common = dict(
            model=model, yolo_opts={"device": "cpu"}, K=np.eye(3), depth_quantile=0.75,
            T_hand_eye=np.eye(4), cfg={}, grasp_cfg={}, ready_cfg={}, j1lead_cfg=None,
            max_reach=0.65, j1_limits=(-2.8, 2.8), j1_margin_rad=0.14,
            controller=ctrl, grasp_driver=drv, estop=None, window_name="w",
            display_scale=0.5, dry_run=False, need_ready=False,
            q_ready_orig=np.zeros(6), ready_override_data=None, log=lambda _s: None,
        )

        # 1. Success: 4 drain frames + 1 snap frame = 5 calls
        wcam_ok = mock.Mock()
        wcam_ok.get_frame.return_value = (
            np.zeros((480, 640, 3), np.uint8), np.full((480, 640), 300, np.uint16),
        )
        with mock.patch.object(gcb, "select_global_lookat_target", return_value=(gtgt, {})), \
                mock.patch.object(gcf, "select_grasp_within_reach", return_value=(fake_best, 0.4, 0)):
            res_ok = gcf.try_global_blindspot_resnap(
                _make_session(), wrist_cam=wcam_ok, ops=_make_ops(rotated=True), **common,
            )
        self.assertEqual(res_ok["status"], "found")
        self.assertEqual(wcam_ok.get_frame.call_count, 5)
        self.assertFalse(res_ok["remount_free_j1"])

        # 2. Take frame failure after turn -> still drains 4 + tries 1 (=5) and remounts Free-J1
        wcam_fail = mock.Mock()
        wcam_fail.get_frame.side_effect = [
            (np.zeros((10, 10, 3), np.uint8), np.ones((10, 10), np.uint16)),
        ] * 4 + [(None, None)]
        with mock.patch.object(gcb, "select_global_lookat_target", return_value=(gtgt, {})):
            res_fail = gcf.try_global_blindspot_resnap(
                _make_session(), wrist_cam=wcam_fail, ops=_make_ops(rotated=True), **common,
            )
        self.assertEqual(res_fail["status"], "resnap_failed")
        self.assertEqual(wcam_fail.get_frame.call_count, 5)
        self.assertTrue(res_fail["remount_free_j1"])

        # 3. Turn not executed -> remounts Free-J1
        with mock.patch.object(gcb, "select_global_lookat_target", return_value=(gtgt, {})):
            res_noturn = gcf.try_global_blindspot_resnap(
                _make_session(), wrist_cam=wcam_ok, ops=_make_ops(rotated=False), **common,
            )
        self.assertEqual(res_noturn["status"], "turn_failed")
        self.assertTrue(res_noturn["remount_free_j1"])

        # 4. Post-turn wrist has best=None -> remounts Free-J1
        with mock.patch.object(gcb, "select_global_lookat_target", return_value=(gtgt, {})), \
                mock.patch.object(gcf, "select_grasp_within_reach", return_value=(None, None, 1)):
            res_nobest = gcf.try_global_blindspot_resnap(
                _make_session(), wrist_cam=wcam_ok, ops=_make_ops(rotated=True), **common,
            )
        self.assertEqual(res_nobest["status"], "resnap_no_best")
        self.assertTrue(res_nobest["remount_free_j1"])

        # 5. Global frame unavailable -> fallback_wrist_diag with remount_free_j1=True
        res_nog = gcf.try_global_blindspot_resnap(
            _make_session(g_frame=None), wrist_cam=wcam_ok, ops=_make_ops(), **common,
        )
        self.assertEqual(res_nog["status"], "fallback_wrist_diag")
        self.assertTrue(res_nog["remount_free_j1"])

    def test_tall_object_mask_y_quantile_and_reach_slack(self):
        K = _k_hfov(W, H, 86.0)
        D0 = np.zeros(5)
        # Oblique desk camera looking from the side/front at a tall bottle at (0.62, 0.12)
        T_g2b = _look_at((0.0, -0.55, 0.65), (0.55, 0.0, 0.05))
        intr = _intr(K, D0, "pinhole")
        z_plane = 0.017
        u_base, v_base = _project(T_g2b, K, D0, "pinhole", (0.62, 0.12, z_plane))
        u_top, v_top = _project(T_g2b, K, D0, "pinhole", (0.62, 0.12, 0.22))
        self.assertTrue(0 < u_base < W and 0 < v_base < H)
        self.assertTrue(0 < u_top < W and 0 < v_top < H)

        mask = np.zeros((H, W), dtype=np.uint8)
        n_steps = 40
        for s in range(n_steps + 1):
            t = s / float(n_steps)
            uu = int(round(u_top + t * (u_base - u_top)))
            vv = int(round(v_top + t * (v_base - v_top)))
            cv2.circle(mask, (uu, vv), 12, 255, -1)

        box = _Box(
            (min(u_top, u_base) - 15, min(v_top, v_base) - 15,
             max(u_top, u_base) + 15, max(v_top, v_base) + 15),
            0, 0.92,
        )
        res = SimpleNamespace(
            masks=SimpleNamespace(data=[_T((mask > 0).astype(np.float32))]),
            boxes=_Boxes([box]),
            obb=None, names={0: "bottle"}, orig_shape=(H, W, 3),
        )

        # Legacy centroid (q=0.5, slack=0.0) projects mid-body onto table -> overshoots 0.65m
        tgt_old, st_old = gcb.select_global_lookat_target(
            [res], intr, T_g2b, z_plane_m=z_plane, max_reach_m=0.65,
            j1_limits=(math.radians(-160.0), math.radians(160.0)),
            j1_margin_rad=math.radians(8.0),
        )
        self.assertIsNone(tgt_old)
        self.assertEqual(st_old["dropped_reach"], 1)

        # New grounded quantile (0.80) + reach_slack_m=0.06 keeps the bottle!
        tgt_new, st_new = gcb.select_global_lookat_target(
            [res], intr, T_g2b, z_plane_m=z_plane, max_reach_m=0.65,
            j1_limits=(math.radians(-160.0), math.radians(160.0)),
            j1_margin_rad=math.radians(8.0),
            reach_slack_m=0.06, mask_y_quantile=0.80,
        )
        self.assertIsNotNone(tgt_new)
        self.assertEqual(st_new["dropped_reach"], 0)

    def test_make_subpix_aruco_detector_enables_subpix(self):
        det = gcb.make_subpix_aruco_detector(0.10, 0, 0)
        self.assertEqual(det._params.cornerRefinementMethod, cv2.aruco.CORNER_REFINE_SUBPIX)
        if det._detector is not None and hasattr(det._detector, "getDetectorParameters"):
            self.assertEqual(
                det._detector.getDetectorParameters().cornerRefinementMethod,
                cv2.aruco.CORNER_REFINE_SUBPIX,
            )

    def test_diagnose_bridge_samples_and_save_diag_log(self):
        empty = gcb.diagnose_bridge_samples([])
        self.assertEqual(empty, {"n_samples": 0})

        K = _k_hfov(W, H, 86.0)
        intr = _intr(K, np.zeros(5), "pinhole")
        T_g2b = _look_at((0.05, -0.60, 0.72), (0.35, 0.0, 0.0))
        T_m2b = np.eye(4)
        T_m2b[2, 3] = 0.01
        T_m2g = np.linalg.inv(T_g2b) @ T_m2b
        samples = [(T_m2b.copy(), T_m2g.copy()) for _ in range(6)]
        # Perturb one global sample along X by 10 mm
        T_m2g_p = T_m2g.copy()
        T_m2g_p[0, 3] += 0.010
        samples.append((T_m2b.copy(), T_m2g_p))
        diag = gcb.diagnose_bridge_samples(samples)
        self.assertEqual(diag["n_samples"], 7)
        self.assertGreater(diag["global_spread_mm"], 8.0)
        self.assertEqual(len(diag["t_g2b_xyz_m"]), 7)
        self.assertIn("roundtrip_err_mm", diag)
        self.assertIn("cam_dist_m", diag)

        with tempfile.TemporaryDirectory() as td:
            preview = np.zeros((40, 80, 3), dtype=np.uint8)
            jpath = gcb.save_bridge_diag_log(
                Path(td),
                status="reject",
                reason="test reject",
                diag=diag,
                intr=intr,
                meta={"elapsed_s": 0.25, "last_wrist_bgr": preview},
                preview_bgr=preview,
            )
            self.assertTrue(jpath.is_file())
            self.assertIn("_bridge_reject.json", jpath.name)
            jpg_path = jpath.with_suffix(".jpg")
            self.assertTrue(jpg_path.is_file())
            import json
            loaded = json.loads(jpath.read_text(encoding="utf-8"))
            self.assertEqual(loaded["status"], "reject")
            self.assertEqual(loaded["reason"], "test reject")
            self.assertEqual(loaded["diagnostics"]["n_samples"], 7)
            self.assertNotIn("last_wrist_bgr", loaded["capture_meta"])

    def test_run_bridge_key_b_logs_diag_and_saves_only_when_args_log(self):
        from utils import global_cam_flow as gcf

        K = _k_hfov(W, H, 86.0)
        intr = _intr(K, np.zeros(5), "pinhole")
        T_m2b = np.eye(4)
        T_m2g_a = np.eye(4); T_m2g_a[2, 3] = 0.80
        T_m2g_b = np.eye(4); T_m2g_b[2, 3] = 0.85  # 50mm jitter -> reject (>25mm)
        bad_samples = [(T_m2b, T_m2g_a)] * 4 + [(T_m2b, T_m2g_b)] * 4

        def _make_ops(root: Path):
            return SimpleNamespace(
                project_root=root,
                cv2=SimpleNamespace(
                    namedWindow=lambda *_a, **_k: None,
                    imshow=lambda *_a, **_k: None,
                    waitKey=lambda *_a, **_k: 255,
                    destroyWindow=lambda *_a, **_k: None,
                    resize=cv2.resize, cvtColor=cv2.cvtColor,
                    putText=cv2.putText, FONT_HERSHEY_SIMPLEX=cv2.FONT_HERSHEY_SIMPLEX,
                    COLOR_BGR2GRAY=cv2.COLOR_BGR2GRAY, WINDOW_NORMAL=cv2.WINDOW_NORMAL,
                    aruco=cv2.aruco,
                ),
                stiffen_j1_and_update_ready=lambda *_a, **_k: (None, False),
                mount_free_j1=lambda *_a, **_k: (None, None, 0.0),
                cam_to_base=lambda *_a, **_k: np.eye(4),
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            session = gcf.GlobalCamSession(
                cam=SimpleNamespace(latest=lambda: (None, 0.0, None)),
                intr=intr, bridge=None, calib_dir=root / "calib", cfg={"bridge_frames": 8, "bridge_min_valid": 5},
            )
            logs_off: list[str] = []
            with mock.patch.object(gcb, "capture_bridge_samples", return_value=bad_samples):
                gcf.run_bridge_calibration_key_b(
                    session, wrist_cam=SimpleNamespace(), T_hand_eye=np.eye(4),
                    grasp_driver=SimpleNamespace(), controller=SimpleNamespace(),
                    cfg={}, ready_cfg={}, grasp_cfg={}, need_ready=False,
                    j1_soft_active=False, j1_teach_session=None, q_ready_orig=None,
                    ready_override_data=None, ops=_make_ops(root), args_log=False,
                    log=logs_off.append,
                )
            self.assertTrue(any("[GlobalCam][Diag]" in line for line in logs_off))
            self.assertFalse((root / "Log" / "global_bridge").exists())

            logs_on: list[str] = []
            with mock.patch.object(gcb, "capture_bridge_samples", return_value=bad_samples):
                gcf.run_bridge_calibration_key_b(
                    session, wrist_cam=SimpleNamespace(), T_hand_eye=np.eye(4),
                    grasp_driver=SimpleNamespace(), controller=SimpleNamespace(),
                    cfg={}, ready_cfg={}, grasp_cfg={}, need_ready=False,
                    j1_soft_active=False, j1_teach_session=None, q_ready_orig=None,
                    ready_override_data=None, ops=_make_ops(root), args_log=True,
                    log=logs_on.append,
                )
            self.assertTrue(any("[GlobalCam][Diag]" in line for line in logs_on))
            files = list((root / "Log" / "global_bridge").glob("*_bridge_reject.json"))
            self.assertEqual(len(files), 1)

    def test_undistort_image_fisheye_pinhole_and_noop(self):
        K = _k_hfov(W, H, 100.0)
        ideal_gray = np.full((H, W), 240, dtype=np.uint8)
        cv2.rectangle(ideal_gray, (200, 180), (W - 200, H - 180), 40, 12)
        cv2.line(ideal_gray, (150, 300), (W - 150, 300), 20, 8)
        ideal_bgr = cv2.cvtColor(ideal_gray, cv2.COLOR_GRAY2BGR)

        intr_noop = _intr(K, np.zeros(5), "pinhole")
        out_noop = gcb.undistort_image(ideal_bgr, intr_noop)
        self.assertIsNot(out_noop, ideal_bgr)
        self.assertTrue(np.array_equal(out_noop, ideal_bgr))

        D_fish = np.array([-0.08, 0.01, 0.0, 0.0], dtype=np.float64)
        dist_fish = cv2.cvtColor(_distort_image(ideal_gray, K, D_fish, "fisheye"), cv2.COLOR_GRAY2BGR)
        out_fish = gcb.undistort_image(dist_fish, _intr(K, D_fish, "fisheye"), balance=0.0)
        self.assertEqual(out_fish.shape, dist_fish.shape)
        self.assertEqual(out_fish.dtype, np.uint8)
        self.assertGreater(int(out_fish.max()), 100)
        self.assertFalse(np.array_equal(out_fish, dist_fish))

        D_pin = np.array([-0.25, 0.08, 0.0, 0.0, 0.0], dtype=np.float64)
        dist_pin = cv2.cvtColor(_distort_image(ideal_gray, K, D_pin, "pinhole"), cv2.COLOR_GRAY2BGR)
        out_pin = gcb.undistort_image(dist_pin, _intr(K, D_pin, "pinhole"), balance=0.0)
        self.assertEqual(out_pin.shape, dist_pin.shape)
        self.assertEqual(out_pin.dtype, np.uint8)
        self.assertGreater(int(out_pin.max()), 100)
        self.assertFalse(np.array_equal(out_pin, dist_pin))

    def test_make_chessboard_image_detectable(self):
        import importlib.util
        mod_path = GRASP_ROOT / "scripts" / "calib" / "calibrate_global_intrinsics.py"
        spec = importlib.util.spec_from_file_location("calibrate_global_intrinsics", mod_path)
        self.assertIsNotNone(spec)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        board = mod.make_chessboard_image(9, 6, square_px=40, border_px=50)
        self.assertEqual(board.dtype, np.uint8)
        self.assertEqual(board.ndim, 3)
        self.assertEqual(board.shape[2], 3)
        gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, (9, 6))
        self.assertTrue(ok)
        self.assertEqual(corners.shape, (54, 1, 2))

    def test_fisheye_intrinsics_solver_robust_off_center_and_corrupt_view(self):
        from scripts.calib import calibrate_global_intrinsics as cgi

        w, h = 1920, 1080
        cols, rows = 9, 6
        objp = np.zeros((rows * cols, 3), dtype=np.float64)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * 0.025
        K_true = np.array([[850.0, 0.0, 960.0], [0.0, 850.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        D_true = np.array([-0.10, 0.02, -0.005, 0.001], dtype=np.float64).reshape(4, 1)

        rng = np.random.default_rng(123)
        objs_a, imgs_a = [], []
        for _ in range(17):
            rvec = rng.uniform(-0.45, 0.45, (3, 1))
            tvec = np.array([
                [rng.uniform(-0.18, 0.18) + 0.30],
                [rng.uniform(-0.12, 0.12)],
                [rng.uniform(0.32, 0.65)],
            ])
            pts, _ = cv2.fisheye.projectPoints(objp.reshape(1, -1, 3), rvec, tvec, K_true, D_true)
            pts = pts.reshape(-1, 2) + rng.normal(0.0, 0.25, (rows * cols, 2))
            objs_a.append(objp.copy())
            imgs_a.append(pts)

        rms_a, K_a, D_a = cgi.solve_intrinsics_from_points(objs_a, imgs_a, (w, h), model="fisheye")
        self.assertLess(rms_a, 1.0)
        self.assertEqual(D_a.shape, (1, 4))
        self.assertLess(abs(float(K_a[0, 0]) - 850.0), 120.0)
        self.assertTrue(cgi._fisheye_is_monotonic(K_a, D_a, w, h))

        # Scenario B: corrupt/reversed corner order on 1 of the 17 views
        objs_b = [o.copy() for o in objs_a]
        imgs_b = [m.copy() for m in imgs_a]
        imgs_b[5] = imgs_b[5][::-1].copy()
        rms_b, K_b, D_b = cgi.solve_intrinsics_from_points(objs_b, imgs_b, (w, h), model="fisheye")
        self.assertLess(rms_b, 1.0)
        self.assertEqual(D_b.shape, (1, 4))
        self.assertTrue(cgi._fisheye_is_monotonic(K_b, D_b, w, h))

        dummy_bgr = np.full((h, w, 3), 200, dtype=np.uint8)
        cv2.rectangle(dummy_bgr, (200, 150), (w - 200, h - 150), (20, 20, 20), 10)
        intr_b = gcb.GlobalIntrinsics(K=K_b, D=D_b, model="fisheye", width=w, height=h, source="test")
        und = gcb.undistort_image(dummy_bgr, intr_b, balance=0.0)
        self.assertEqual(und.shape, dummy_bgr.shape)
        self.assertEqual(und.dtype, np.uint8)


# ---------------------------------------------------------------------------
# 6 — 20261127-03 T1-T4 dual live view, high-res global infer & G diagnostics
# ---------------------------------------------------------------------------

class GlobalDualViewAndDiagTests(unittest.TestCase):
    INTR = _intr(_k_hfov(W, H, 86.0), np.zeros(5), "pinhole")
    J1_LIM = (math.radians(-160.0), math.radians(160.0))
    MARGIN = math.radians(8.0)

    def test_evaluate_global_detections_reasons_and_selected_flag(self):
        mapping = {
            (640, 300): ((0.40, 0.20), 0.90),    # ok, reach ~0.447
            (720, 320): ((0.30, -0.10), 0.87),   # ok, inside conf_eps=0.05 & nearer -> selected!
            (100, 100): ((0.90, 0.00), 0.99),    # far (>0.65)
            (900, 650): ((0.05, 0.05), 0.99),    # near (<0.12)
            (500, 600): ((-0.40, 0.10), 0.97),   # j1_limit
            (200, 200): (None, 0.80),            # no_ray
        }
        names = {i: f"cls{i}" for i in range(len(mapping))}
        dets = [(px, i, c) for i, (px, (_xy, c)) in enumerate(mapping.items())]
        res = _fake_result(dets, names)
        rays = {k: v[0] for k, v in mapping.items()}

        with mock.patch.object(
                gcb, "ray_plane_xy_base",
                side_effect=lambda u, v, intr, T, z: rays.get((int(u), int(v)))):
            tgt_eval, stats_eval, evals = gcb.evaluate_global_detections(
                [res], self.INTR, np.eye(4), z_plane_m=0.0, max_reach_m=0.65,
                j1_limits=self.J1_LIM, j1_margin_rad=self.MARGIN,
            )
            evals_out: list[gcb.GlobalDetectionEval] = []
            tgt_compat, stats_compat = gcb.select_global_lookat_target(
                [res], self.INTR, np.eye(4), z_plane_m=0.0, max_reach_m=0.65,
                j1_limits=self.J1_LIM, j1_margin_rad=self.MARGIN,
                evals_out=evals_out,
            )
            tgt_plain, stats_plain = gcb.select_global_lookat_target(
                [res], self.INTR, np.eye(4), z_plane_m=0.0, max_reach_m=0.65,
                j1_limits=self.J1_LIM, j1_margin_rad=self.MARGIN,
            )

        self.assertEqual(tgt_eval, tgt_compat)
        self.assertEqual(tgt_compat, tgt_plain)
        self.assertEqual(stats_eval, stats_compat)
        self.assertEqual(stats_compat, stats_plain)
        self.assertEqual(len(evals), 6)
        self.assertEqual(len(evals_out), 6)
        self.assertEqual(
            [e.status for e in evals],
            ["ok", "ok", "far", "near", "j1_limit", "no_ray"],
        )
        self.assertEqual(evals[0].reason, "OK")
        self.assertTrue(evals[2].reason.startswith("FAR "))
        self.assertTrue(evals[3].reason.startswith("NEAR "))
        self.assertTrue(evals[4].reason.startswith("J1-LIM "))
        self.assertEqual(evals[5].reason, "NO-RAY")
        selected = [i for i, e in enumerate(evals) if e.selected]
        self.assertEqual(selected, [1])
        self.assertAlmostEqual(tgt_eval.reach_m, math.hypot(0.30, -0.10), places=6)

    def test_project_table_ring_px_and_render_global_overlay(self):
        w, h = 1920, 1080
        K = np.array([[620.0, 0.0, w / 2.0], [0.0, 620.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        D = np.array([-0.08, 0.01, 0.0, 0.0], dtype=np.float64).reshape(1, 4)
        intr = gcb.GlobalIntrinsics(K=K, D=D, model="fisheye", width=w, height=h, source="test")
        # Camera positioned beside the desk looking forward-down so part of the
        # 0.70m ring sits behind the camera (z_cam <= 0.05) and forces a clean split.
        T_g2b = _look_at((0.30, -0.55, 0.45), (0.35, 0.25, 0.0))

        segs_inner = gcb.project_table_ring_px(0.12, 0.0, intr, T_g2b, n_samples=120)
        segs_outer = gcb.project_table_ring_px(0.70, 0.0, intr, T_g2b, n_samples=120)
        self.assertTrue(len(segs_outer) >= 1)
        max_jump = max(w, h) * 0.35
        for seg in segs_inner + segs_outer:
            self.assertEqual(seg.ndim, 3)
            self.assertEqual(seg.shape[1:], (1, 2))
            self.assertEqual(seg.dtype, np.int32)
            pts = seg.reshape(-1, 2)
            if len(pts) >= 2:
                diffs = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
                self.assertTrue(np.all(diffs <= max_jump + 1.5))

        # 1) bgr=None -> black canvas with red diagnostic text
        no_frame = gcb.render_global_overlay(
            None, intr, None, [], z_plane_m=0.0, max_reach_m=0.70, err_text="timeout",
        )
        self.assertEqual(no_frame.shape, (480, 854, 3))
        self.assertGreater(int(no_frame[:, :, 2].max()), 150)

        # 2) uncalibrated (bridge=None) with raw_boxes
        frame = np.full((h, w, 3), 40, dtype=np.uint8)
        uncal = gcb.render_global_overlay(
            frame, intr, None, [], z_plane_m=0.0, max_reach_m=0.70,
            raw_boxes=[("block", 0.77, (100, 120, 220, 260))],
        )
        self.assertEqual(uncal.shape, frame.shape)
        self.assertFalse(np.array_equal(uncal, frame))

        # 3) calibrated with mixed eval statuses
        bridge = gcb.BridgeExtrinsics(T_global2base=T_g2b, marker_z_base_m=0.0, n_samples=8, spread_m=0.001)
        evals = [
            gcb.GlobalDetectionEval("block", 0.90, (300, 300, 420, 420), (360.0, 360.0), (0.35, 0.10), 0.36, -0.28, "ok", "OK", True),
            gcb.GlobalDetectionEval("cup", 0.65, (80, 80, 140, 150), (110.0, 115.0), (0.82, 0.10), 0.83, -0.12, "far", "FAR 0.83>0.76m", False),
            gcb.GlobalDetectionEval("pen", 0.50, (900, 500, 960, 560), (930.0, 530.0), None, None, None, "no_ray", "NO-RAY", False),
        ]
        cal = gcb.render_global_overlay(
            frame, intr, bridge, evals, z_plane_m=0.0, max_reach_m=0.70,
            min_reach_m=0.12, reach_slack_m=0.06, fps_value=29.5,
        )
        self.assertEqual(cal.shape, frame.shape)
        self.assertGreater(int(cal[:, :, 1].max()), 180)

    def test_predict_global_frame_uses_global_imgsz_conf_and_falls_back(self):
        from utils import global_cam_flow as gcf

        seen: list[dict] = []

        class _GoodModel:
            def predict(self, img, **kw):
                seen.append(dict(kw))
                return ["ok"]

        class _NoImgszModel:
            def predict(self, img, verbose=False, device="cpu", conf=0.5, iou=0.45):
                seen.append({"verbose": verbose, "device": device, "conf": conf, "iou": iou})
                return ["fallback"]

        img = np.zeros((108, 192, 3), dtype=np.uint8)
        yolo_opts = {"device": "cpu", "conf": 0.50, "iou": 0.45}
        gcam_cfg = {"infer_imgsz": 1280, "conf_threshold": 0.25}

        out1 = gcf.predict_global_frame(_GoodModel(), img, yolo_opts, gcam_cfg)
        self.assertEqual(out1, ["ok"])
        self.assertEqual(seen[-1]["imgsz"], 1280)
        self.assertAlmostEqual(seen[-1]["conf"], 0.25)

        out2 = gcf.predict_global_frame(_NoImgszModel(), img, yolo_opts, gcam_cfg)
        self.assertEqual(out2, ["fallback"])
        self.assertNotIn("imgsz", seen[-1])
        self.assertAlmostEqual(seen[-1]["conf"], 0.25)

    def test_live_infer_worker_serializes_global_and_quiesces_both(self):
        import threading
        import time
        from utils.live_ui import _LiveInferWorker

        active_lock = threading.Lock()
        active_cnt = 0
        max_active = 0
        order: list[str] = []
        w_start = threading.Event()
        w_gate = threading.Event()
        g_start = threading.Event()
        g_gate = threading.Event()

        def wrist_runner(c, d):
            nonlocal active_cnt, max_active
            with active_lock:
                active_cnt += 1
                max_active = max(max_active, active_cnt)
            order.append("wrist")
            w_start.set()
            w_gate.wait(2.0)
            with active_lock:
                active_cnt -= 1
            return ([c], [])

        def global_runner(g):
            nonlocal active_cnt, max_active
            with active_lock:
                active_cnt += 1
                max_active = max(max_active, active_cnt)
            order.append("global")
            g_start.set()
            g_gate.wait(2.0)
            with active_lock:
                active_cnt -= 1
            return ["g_ok"]

        worker = _LiveInferWorker(
            wrist_runner, global_runner=global_runner, global_min_interval_s=0.01,
        )
        try:
            f = np.zeros((4, 4, 3), np.uint8)
            d = np.zeros((4, 4), np.uint16)
            # Queue wrist first (blocks on w_gate), then submit both global and
            # another wrist frame; wrist must drain before global executes.
            worker.submit(f, d)
            self.assertTrue(w_start.wait(1.0))
            worker.submit_global(f)
            worker.submit(f, d)
            g_gate.set()
            w_gate.set()

            deadline = time.monotonic() + 2.0
            g_out = None
            while time.monotonic() < deadline:
                g_out = worker.poll_global()
                if g_out is not None:
                    break
                time.sleep(0.005)
            self.assertEqual(g_out, ["g_ok"])
            self.assertEqual(order, ["wrist", "wrist", "global"])
            self.assertEqual(max_active, 1)

            # Now block inside global_runner and verify quiesce() waits & discards.
            g_start.clear()
            g_gate.clear()
            time.sleep(0.02)
            worker.submit_global(f)
            self.assertTrue(g_start.wait(1.0))
            done_q: list[int] = []
            qt = threading.Thread(target=lambda: (worker.quiesce(), done_q.append(1)))
            qt.start()
            time.sleep(0.04)
            self.assertFalse(done_q, "quiesce must wait out in-flight global pass")
            g_gate.set()
            qt.join(2.0)
            self.assertTrue(done_q)
            self.assertIsNone(worker.poll_global())
            worker.submit_global(f)
            time.sleep(0.03)
            self.assertIsNone(worker.poll_global())
        finally:
            w_gate.set()
            g_gate.set()
            worker.close()

    def test_try_global_blindspot_resnap_logs_per_det_and_saves_only_when_args_log(self):
        import json
        from utils import global_cam_flow as gcf

        K = _k_hfov(640, 480, 86.0)
        intr = gcb.GlobalIntrinsics(
            K=K, D=np.zeros((1, 5)), model="pinhole", width=640, height=480,
            source="estimated_linear_hfov",
        )
        T_g2b = _look_at((0.0, -0.55, 0.65), (0.55, 0.0, 0.05))
        bridge = gcb.BridgeExtrinsics(
            T_global2base=T_g2b, marker_z_base_m=0.0, n_samples=8, spread_m=0.001,
        )
        fake_best = SimpleNamespace(
            class_name="block", conf=0.92, position=np.array([0.0, 0.0, 0.30]),
        )

        px_ok = _project(T_g2b, K, np.zeros(5), "pinhole", (0.40, 0.15, 0.015))
        px_far = _project(T_g2b, K, np.zeros(5), "pinhole", (0.95, 0.05, 0.015))
        self.assertTrue(0 < px_ok[0] < 640 and 0 < px_ok[1] < 480)
        self.assertTrue(0 < px_far[0] < 640 and 0 < px_far[1] < 480)
        res_det = _fake_result([(px_ok, 0, 0.85), (px_far, 1, 0.91)], {0: "block", 1: "cup"})
        res_det.orig_shape = (480, 640, 3)
        res_far_only = _fake_result([(px_far, 1, 0.91)], {1: "cup"})
        res_far_only.orig_shape = (480, 640, 3)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_ops(*, rotated=True):
                return SimpleNamespace(
                    project_root=root,
                    cv2=cv2,
                    rotate_j1_to_rad=mock.Mock(return_value=rotated),
                    get_max_joint_jerk=lambda _cfg: None,
                    estop_ctx=lambda *_a, **_k: None,
                    estop_recover=lambda *_a, **_k: True,
                    wait_arm_still=lambda *_a, **_k: {"settled": True},
                    read_arm_joint_positions=lambda _c: np.zeros(6),
                    update_ready_cfg_for_j1=lambda *_a, **_k: {"j1_deg": -20.0},
                    estop_get=lambda: None,
                    estimate_grasps=lambda *_a, **_k: [fake_best],
                    cam_to_base=lambda *_a, **_k: np.eye(4),
                )

            g_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            session = gcf.GlobalCamSession(
                cam=SimpleNamespace(latest=lambda: (g_frame, 2.0, None), fps=30.0),
                intr=intr,
                bridge=bridge,
                calib_dir=root / "calib",
                cfg={
                    "resnap_drain_frames": 2,
                    "lookat_reach_slack_m": 0.06,
                    "mask_y_quantile": 0.80,
                    "infer_imgsz": 1280,
                    "conf_threshold": 0.25,
                    "preview_dual_view": True,
                },
            )
            wcam = mock.Mock()
            wcam.get_frame.return_value = (
                np.zeros((480, 640, 3), np.uint8), np.full((480, 640), 300, np.uint16),
            )
            ctrl = SimpleNamespace(_n=6, _q_target=np.zeros(6), _send_thread=None)
            drv = SimpleNamespace(_model=SimpleNamespace())
            base_kw = dict(
                wrist_cam=wcam, yolo_opts={"device": "cpu", "conf": 0.50},
                K=np.eye(3), depth_quantile=0.75, T_hand_eye=np.eye(4),
                cfg={}, grasp_cfg={}, ready_cfg={}, j1lead_cfg=None,
                max_reach=0.65, j1_limits=(-2.8, 2.8), j1_margin_rad=0.14,
                controller=ctrl, grasp_driver=drv, estop=None, window_name="w",
                display_scale=0.5, dry_run=False, need_ready=False,
                q_ready_orig=np.zeros(6), ready_override_data=None,
            )

            # Compose dual preview helper check (off vs on)
            wrist_disp = np.zeros((360, 640, 3), dtype=np.uint8)
            self.assertIs(
                gcf.compose_dual_live_preview(
                    wrist_disp, None, [], grasp_cfg={}, max_reach=0.65,
                    j1_limits=(-2.8, 2.8), j1_margin_rad=0.14,
                ),
                wrist_disp,
            )
            dual_disp = gcf.compose_dual_live_preview(
                wrist_disp, session, [res_det], grasp_cfg={}, max_reach=0.65,
                j1_limits=(-2.8, 2.8), j1_margin_rad=0.14,
            )
            self.assertEqual(dual_disp.shape[0], 360)
            self.assertGreater(dual_disp.shape[1], 640)

            # 1) args_log=False -> logs per-det diagnostics, writes nothing to disk
            logs_off: list[str] = []
            model_det = SimpleNamespace(predict=lambda *_a, **_kw: [res_det])
            with mock.patch.object(gcf, "select_grasp_within_reach", return_value=(fake_best, 0.4, 0)):
                r_off = gcf.try_global_blindspot_resnap(
                    session, model=model_det, ops=_make_ops(rotated=True),
                    args_log=False, log=logs_off.append, **base_kw,
                )
            self.assertEqual(r_off["status"], "found")
            self.assertTrue(any("[GlobalCam][Det] #0 block" in s and "[OK]" in s for s in logs_off))
            self.assertTrue(any("[GlobalCam][Det] #1 cup" in s and "FAR" in s for s in logs_off))
            self.assertFalse((root / "Log" / "global_bridge").exists())

            # 2) args_log=True across no_target, turn_failed, resnap_no_best, found
            model_far = SimpleNamespace(predict=lambda *_a, **_kw: [res_far_only])
            logs_nt: list[str] = []
            r_nt = gcf.try_global_blindspot_resnap(
                session, model=model_far, ops=_make_ops(rotated=True),
                args_log=True, log=logs_nt.append, **base_kw,
            )
            self.assertEqual(r_nt["status"], "no_target")

            logs_tf: list[str] = []
            r_tf = gcf.try_global_blindspot_resnap(
                session, model=model_det, ops=_make_ops(rotated=False),
                args_log=True, log=logs_tf.append, **base_kw,
            )
            self.assertEqual(r_tf["status"], "turn_failed")

            logs_nb: list[str] = []
            with mock.patch.object(gcf, "select_grasp_within_reach", return_value=(None, None, 1)):
                r_nb = gcf.try_global_blindspot_resnap(
                    session, model=model_det, ops=_make_ops(rotated=True),
                    args_log=True, log=logs_nb.append, **base_kw,
                )
            self.assertEqual(r_nb["status"], "resnap_no_best")

            logs_ok: list[str] = []
            with mock.patch.object(gcf, "select_grasp_within_reach", return_value=(fake_best, 0.4, 0)):
                r_ok = gcf.try_global_blindspot_resnap(
                    session, model=model_det, ops=_make_ops(rotated=True),
                    args_log=True, log=logs_ok.append, **base_kw,
                )
            self.assertEqual(r_ok["status"], "found")

            log_dir = root / "Log" / "global_bridge"
            for st in ("no_target", "turn_failed", "resnap_no_best", "found"):
                jsons = list(log_dir.glob(f"*_lookat_{st}.json"))
                self.assertEqual(len(jsons), 1, f"missing lookat json for {st}")
                self.assertTrue(jsons[0].with_suffix(".jpg").is_file(), f"missing jpg for {st}")
                loaded = json.loads(jsons[0].read_text(encoding="utf-8"))
                self.assertEqual(loaded["status"], st)
                self.assertGreaterEqual(len(loaded["evals"]), 1)
                self.assertIn("intrinsics", loaded)

    def test_bridge_staleness_warning_against_wrist_handeye(self):
        import os
        import tempfile
        from utils import global_cam_flow as gcf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            he_dir = root / "config" / "calibration" / "orbbec_gemini2"
            gc_dir = root / "config" / "calibration" / "insta360"
            he_dir.mkdir(parents=True)
            gc_dir.mkdir(parents=True)
            he_path = he_dir / "hand_eye.npz"
            br_path = gc_dir / "bridge_extrinsics.npz"
            he_path.write_bytes(b"he")
            br_path.write_bytes(b"br")
            cfg = {"camera": {"type": "orbbec_gemini2"}}

            # Fresh bridge (newer than wrist hand_eye) -> no warning
            os.utime(he_path, (1_700_000_000, 1_700_000_000))
            os.utime(br_path, (1_700_000_100, 1_700_000_100))
            logs_fresh: list[str] = []
            self.assertFalse(gcf._warn_if_bridge_older_than_handeye(
                br_path, cfg, project_root=root, log=logs_fresh.append))
            self.assertEqual(logs_fresh, [])

            # Stale bridge (older than wrist hand_eye) -> emits [GlobalCam][WARN]
            os.utime(br_path, (1_699_000_000, 1_699_000_000))
            logs_stale: list[str] = []
            self.assertTrue(gcf._warn_if_bridge_older_than_handeye(
                br_path, cfg, project_root=root, log=logs_stale.append))
            self.assertTrue(any("[GlobalCam][WARN]" in s and "B 键" in s for s in logs_stale))


if __name__ == "__main__":
    unittest.main()
