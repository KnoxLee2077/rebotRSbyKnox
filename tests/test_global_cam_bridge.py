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


if __name__ == "__main__":
    unittest.main()
