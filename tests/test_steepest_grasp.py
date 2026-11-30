"""Phase-2 offline tests: H2 plane correction, G1 steepest attitude
(pinhole reachability with the real RS URDF + official solve_ik),
G2/G3 helpers, G4 reach-aware selection."""
import json
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
SDK = REPO / "reference" / "reBotArm_control_py"
sys.path.insert(0, str(GRASP))

from utils.base_frame_grasp import (  # noqa: E402
    apply_plane_correction,
    build_base_frame_grasp,
    centroid_to_base_xy,
    fit_table_plane_base,
    make_controller_ik_check,
    observe_pose_for,
    plane_height_at,
    predict_pixel,
    reassociate_grasp,
    select_grasp_within_reach,
)
from utils.transforms import pose6d_to_mat4  # noqa: E402

try:
    import pinocchio as pin
    sys.path.insert(0, str(SDK))
    from reBotArm_control_py.kinematics.inverse_kinematics import (
        IKParams,
        pos_rot_to_se3,
        solve_ik,
    )

    _URDF = SDK / "urdf" / "RS" / "urdf" / "ReBot_Arm_RS.urdf"
    _HAS_IK = _URDF.exists()
except Exception:
    _HAS_IK = False


K_TEST = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
DEPTH_500 = np.full((480, 640), 500.0, np.float32)


class _FakeGrasp:
    def __init__(self, pos, rot, jaw=0.035, olen=0.08, cls="block", px=(320, 240), conf=0.9):
        self.position = np.asarray(pos, dtype=np.float64)
        self.rotation = np.asarray(rot, dtype=np.float64)
        self.tcp_rotation = np.asarray(rot, dtype=np.float64)
        self.jaw_width_m = jaw
        self.object_length_m = olen
        self.class_name = cls
        self.center_px = px
        self.conf = conf
        self.mask = None
        self.valid_depth_pixels = 100
        self.angle_deg = 0.0


def _grasp_at(reach, az, short_deg, jaw=0.035, olen=0.08, z=0.035, conf=0.9):
    """GraspPose-like at base-frame (reach, az); short axis toward short_deg."""
    th = math.radians(short_deg)
    oxy = np.array([math.cos(th), math.sin(th), 0.0])
    rot = np.column_stack([np.array([-oxy[1], oxy[0], 0.0]), oxy, np.array([0.0, 0.0, 1.0])])
    return _FakeGrasp(
        np.array([reach * math.cos(az), reach * math.sin(az), z]), rot,
        jaw=jaw, olen=olen, conf=conf,
    )


def _ik_chain():
    model = pin.buildModelFromUrdf(str(_URDF))
    data = model.createData()
    fid = model.getFrameId("gripper_end")
    params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
    ns = types.SimpleNamespace(_model=model, _data=data, _end_frame_id=fid, _n=6, _ik_solver_params=params)
    ik = make_controller_ik_check(ns)
    T_ready = pos_rot_to_se3(
        np.array([0.212132, -0.212132, 0.3]), roll=0.0, pitch=0.7, yaw=-math.pi / 4
    )
    r = solve_ik(model, data, fid, T_ready, np.zeros(6), params, controlled_joints=6)
    assert r.success, "ready-pose IK failed — test setup broken"
    return ik, r.q[:6]


@unittest.skipUnless(_HAS_IK, "pinocchio or RS URDF unavailable")
class SteepestReachabilityTests(unittest.TestCase):
    """Reproduce the task book's reachability table on the official chain."""

    @classmethod
    def setUpClass(cls):
        cls.ik, cls.q_seed = _ik_chain()
        cls.az = math.radians(-45)
        cls.kw = dict(
            approach_mode="steepest",
            measure_mode="center_pixel",
            ik_check=cls.ik,
            q_seed=cls.q_seed,
            insertion_depth_m=0.026,
            pregrasp_offset_m=0.08,
            table_z_m=0.0,
            min_base_z_m=-0.01,
        )

    def _solve(self, reach, short_deg, jaw=0.035, olen=0.08):
        g = _grasp_at(reach, self.az, short_deg, jaw=jaw, olen=olen)
        return build_base_frame_grasp(g, DEPTH_500, K_TEST, np.eye(4), **self.kw)

    def _assert_level_open_axis(self, g6):
        R = pose6d_to_mat4(*g6)
        self.assertLess(abs(R[2, 1]), 0.01, "open axis (tool_y) must stay horizontal")
        self.assertLess(R[2, 0], -0.5, "tool_x must point downward-ish")

    def test_near_vertical(self):
        # reach <= 0.30 -> tilt 0 (book acceptance)
        g6, p6, info = self._solve(0.30, math.degrees(self.az) + 90)
        self.assertIsNotNone(g6)
        self.assertEqual(info["tilt_deg"], 0.0)
        self._assert_level_open_axis(g6)

    def test_tilt_grows_with_reach(self):
        for reach, bound in ((0.40, 5.0), (0.50, 15.0), (0.55, 25.0), (0.60, 35.0)):
            g6, p6, info = self._solve(reach, math.degrees(self.az) + 90)
            self.assertIsNotNone(g6, f"reach {reach} unexpectedly rejected")
            self.assertLessEqual(info["tilt_deg"], bound, f"reach {reach}")
            self.assertEqual(info["tilt_dir"], "outward")
            self._assert_level_open_axis(g6)

    def test_far_side_tilt_rejected(self):
        # 0.65 with the short axis RADIAL on a non-square object: needs a side
        # lean the arm cannot reach -> reject, never fall back.
        g6, p6, info = self._solve(0.65, math.degrees(self.az), olen=0.080)
        self.assertIsNone(g6)
        self.assertIn("rejected", info)

    def test_near_square_axis_swap(self):
        # 40x35mm (ratio 1.14 < 1.3) short axis radial at 0.50: the long axis
        # becomes the open axis so the lean can be radial-outward.
        g6, p6, info = self._solve(0.50, math.degrees(self.az), jaw=0.035, olen=0.040)
        self.assertIsNotNone(g6)
        self.assertEqual(info["open_axis"], "long")
        self._assert_level_open_axis(g6)

    def test_long_object_no_swap(self):
        # 80x35mm long object, short axis radial: only the short axis allowed
        # (long edge 80mm > jaw 75mm) -> side lean -> reject at 0.50.
        g6, p6, info = self._solve(0.50, math.degrees(self.az), jaw=0.035, olen=0.080)
        self.assertIsNone(g6)
        self.assertIn("rejected", info)

    def test_search_log_recorded(self):
        g6, p6, info = self._solve(0.50, math.degrees(self.az) + 90)
        self.assertIn("search", info)
        self.assertTrue(all("ok" in s for s in info["search"]))

    def test_tilt_floor_raises_z(self):
        # fingertip extension + measured plane lift the floor while tilted.
        plane = {"n": [0.0, 0.0, 1.0], "d": 0.0, "height_m": 0.0}
        g6, p6, info = build_base_frame_grasp(
            _grasp_at(0.50, self.az, math.degrees(self.az) + 90, z=0.01),
            DEPTH_500, K_TEST, np.eye(4), table_plane=plane,
            fingertip_beyond_tcp_m=0.06, **self.kw,
        )
        self.assertIsNotNone(g6)
        tilt = math.radians(info["tilt_deg"])
        floor = 0.005 + 0.06 * math.cos(tilt)
        self.assertGreaterEqual(g6[2] + 1e-9, floor)


class PlaneCorrectionTests(unittest.TestCase):
    def test_fit_and_correct_synthetic(self):
        # Synthetic tilted table: points on plane z = 0.05*x + 0.02 (2.86 deg).
        mm = np.full((480, 640), np.nan, np.float32)
        us, vs = np.meshgrid(np.arange(640), np.arange(480))
        px = (us - 320.0) / 600.0
        py = (vs - 240.0) / 600.0
        # plane in cam frame: z = 0.5; after T tilt the base-frame plane tilts.
        zc = np.full_like(px, 0.5)
        pts_cam = np.stack([px * zc, py * zc, zc], -1).reshape(-1, 3)
        # fake T with a small roll tilt about x
        ang = math.radians(3.0)
        R = np.array([[1, 0, 0], [0, math.cos(ang), -math.sin(ang)], [0, math.sin(ang), math.cos(ang)]])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [0.0, 0.0, 0.35]
        pts_base = pts_cam @ R.T + T[:3, 3]
        # project back into the image at their cam coords
        zz = np.linalg.norm(pts_cam, axis=1) * 1000.0  # range ~ depth for the fit
        # simpler: use z_c as depth (plane fits on base-frame backprojection)
        mm_img = np.where(np.isfinite(mm), mm, 0.0)
        mm_img[vs.reshape(-1), us.reshape(-1)] = (pts_cam[:, 2] * 1000.0).astype(np.float32)
        plane = fit_table_plane_base(mm_img, K_TEST, T)
        self.assertIsNotNone(plane)
        self.assertGreater(plane["tilt_deg"], 2.0)
        T2, corr = apply_plane_correction(T, plane, 0.0)
        self.assertTrue(corr["applied"])
        n2 = T2[:3, :3] @ np.zeros(3)  # sanity only
        # after correction, backprojected table normal ~ +Z:
        pts_base2 = pts_cam @ T2[:3, :3].T + T2[:3, 3]
        n = np.linalg.svd(pts_base2 - pts_base2.mean(0), full_matrices=False)[2][-1]
        self.assertGreater(abs(n[2]), 0.999)

    def test_fit_rejects_sparse(self):
        mm = np.zeros((480, 640), np.float32)
        self.assertIsNone(fit_table_plane_base(mm, K_TEST, np.eye(4)))


class CaptureReplayTests(unittest.TestCase):
    """Replay the two real Log/stop captures: expect the ~2.4-2.8 deg tilt
    the task book measured (hand-eye rotation error hypothesis)."""

    def _load(self, name):
        d = GRASP / "Log" / "stop" / name
        if not (d / "depth_mm.png").exists():
            self.skipTest(f"{d} absent")
        import cv2

        info = json.loads((d / "info.json").read_text())
        K = np.asarray(info["K"], np.float64)
        T = np.asarray(info["T_cam2base"], np.float64)
        depth = cv2.imread(str(d / "depth_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        mask_path = d / "mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
        return depth, mask, K, T

    def test_run_202931(self):
        depth, mask, K, T = self._load("20261108-202931_orange_rectangular_block")
        plane = fit_table_plane_base(depth, K, T, exclude_mask=mask)
        self.assertIsNotNone(plane)
        self.assertTrue(1.5 < plane["tilt_deg"] < 4.0)
        self.assertGreater(plane["n_inliers"], 100000)

    def test_run_204301(self):
        depth, mask, K, T = self._load("20261108-204301_orange_rectangular_block")
        plane = fit_table_plane_base(depth, K, T, exclude_mask=mask)
        self.assertIsNotNone(plane)
        self.assertTrue(1.5 < plane["tilt_deg"] < 4.0)


class HelperTests(unittest.TestCase):
    def test_observe_pose_camera_above(self):
        T_he = np.eye(4)  # identity hand-eye: tcp == cam
        target = np.array([0.4, -0.2, 0.03])
        obs = observe_pose_for(target, 0.27, T_he)
        T_obs = pose6d_to_mat4(*obs)
        cam_z = T_obs[:3, 2]
        self.assertAlmostEqual(cam_z[2], -1.0, places=5)
        np.testing.assert_allclose(T_obs[:3, 3][:2], target[:2], atol=1e-9)
        self.assertAlmostEqual(T_obs[2, 3], 0.30, places=5)

    def test_predict_pixel_roundtrip(self):
        # T_cam2base with known rotation; a point at cam +z maps to centre.
        T = np.eye(4)
        T[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
        T[:3, 3] = [0.1, -0.05, 0.4]
        p_cam = np.array([0.02, -0.03, 0.5])
        p_base = T[:3, :3] @ p_cam + T[:3, 3]
        px = predict_pixel(p_base, T, K_TEST)
        self.assertIsNotNone(px)
        exp_u = 600.0 * p_cam[0] / p_cam[2] + 320.0
        exp_v = 600.0 * p_cam[1] / p_cam[2] + 240.0
        self.assertAlmostEqual(px[0], exp_u, places=6)
        self.assertAlmostEqual(px[1], exp_v, places=6)

    def test_reassociate(self):
        g1 = _FakeGrasp([0, 0, 0.3], np.eye(3), cls="block", px=(400, 300))
        g2 = _FakeGrasp([0, 0, 0.3], np.eye(3), cls="block", px=(420, 300))
        g3 = _FakeGrasp([0, 0, 0.3], np.eye(3), cls="bottle", px=(405, 300))
        pick = reassociate_grasp([g1, g2, g3], "block", (418, 300), 80)
        self.assertIs(pick, g2)
        self.assertIsNone(reassociate_grasp([g1], "block", (700, 300), 80))

    def test_centroid_to_base_xy(self):
        T = np.eye(4)
        # camera looking straight down: cam +z = base -z (right-handed).
        T[:3, :3] = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
        T[:3, 3] = [0.2, 0.0, 0.5]
        xy = centroid_to_base_xy((320, 240), 0.0, T, K_TEST)
        np.testing.assert_allclose(xy, [0.2, 0.0], atol=1e-9)

    def test_select_within_reach(self):
        T = np.eye(4)
        far = _FakeGrasp([0.6, 0.0, 0.3], np.eye(3), conf=0.95)
        near = _FakeGrasp([0.3, 0.0, 0.3], np.eye(3), conf=0.92)
        best, reach, dropped = select_grasp_within_reach([far, near], T, 0.5)
        self.assertIs(best, near)
        self.assertEqual(dropped, 1)
        # far conf clearly higher (> 0.05 band) -> conf wins even with tie-break
        best, reach, dropped = select_grasp_within_reach(
            [_FakeGrasp([0.6, 0, 0.3], np.eye(3), conf=0.95),
             _FakeGrasp([0.3, 0, 0.3], np.eye(3), conf=0.80)], T, 0.0)
        self.assertAlmostEqual(best.position[0], 0.6)
        # near-tie confidences -> prefer nearer
        best, reach, dropped = select_grasp_within_reach(
            [_FakeGrasp([0.4, 0, 0.3], np.eye(3), conf=0.90),
             _FakeGrasp([0.3, 0, 0.3], np.eye(3), conf=0.92)], T, 0.0)
        self.assertAlmostEqual(best.position[0], 0.3)


class PlaneHeightTests(unittest.TestCase):
    def test_plane_height_at(self):
        plane = {"n": [0.0, 0.0, 1.0], "d": -0.02}
        self.assertAlmostEqual(plane_height_at(plane, 0.5, -0.3), 0.02)
        plane = {"n": [0.1, 0.0, math.sqrt(1 - 0.01)], "d": -0.01}
        z = plane_height_at(plane, 1.0, 0.0)
        self.assertAlmostEqual(z, -(0.1 * 1.0 - 0.01) / math.sqrt(0.99))


class ReobserveFlowTests(unittest.TestCase):
    """G2 with a fake controller/camera/model: call order, association,
    fallback on observe-IK failure and on association loss."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(SDK))
        import scripts.main as m
        from utils import grasp_flow as gf

        cls.m = m
        cls.gf = gf

    def _setup(self, ik_ok=True, second_grasps=None):
        m = self.m
        calls = []

        ctrl = types.SimpleNamespace()
        ctrl.move_to_traj = lambda *a, **kw: (calls.append(("move", a[:3])) or ik_ok)
        cam = types.SimpleNamespace()
        cam.get_frame = lambda: (calls.append(("frame",)) or (np.zeros((4, 4, 3), np.uint8), np.ones((4, 4), np.float32)))
        model = types.SimpleNamespace()
        model.predict = lambda *a, **kw: (calls.append(("predict",)) or object())
        driver = types.SimpleNamespace()
        driver.get_tcp_pose = lambda: np.eye(4)

        self._old_est, self._old_c2b, self._old_wait = m.estimate_grasps, m._cam_to_base, m._wait_motion
        self._old_gf_est, self._old_gf_c2b = self.gf.estimate_grasps, self.gf._cam_to_base
        self._old_wmi = getattr(self.gf._safe_exit_mod, "_wait_motion_impl", None)
        est = lambda *a, **kw: (calls.append(("estimate",)) or (second_grasps or []))
        c2b = lambda *a, **kw: np.eye(4)
        m.estimate_grasps = est
        m._cam_to_base = c2b
        m._wait_motion = lambda *a, **kw: calls.append(("wait",))
        # scripts/main.py is exec'd as several importlib instances across the
        # suite; whichever loaded last owns safe_exit._wait_motion_impl, so
        # patching only scripts.main._wait_motion is order-dependent. Patch the
        # delegation hook itself — grasp_flow._wait_motion routes through it.
        self.gf._safe_exit_mod._wait_motion_impl = lambda *a, **kw: calls.append(("wait",))
        self.gf.estimate_grasps = est
        self.gf._cam_to_base = c2b
        return calls, ctrl, cam, model, driver

    def tearDown(self):
        self.m.estimate_grasps, self.m._cam_to_base, self.m._wait_motion = (
            self._old_est, self._old_c2b, self._old_wait)
        self.gf.estimate_grasps, self.gf._cam_to_base = self._old_gf_est, self._old_gf_c2b
        self.gf._safe_exit_mod._wait_motion_impl = self._old_wmi

    def test_success_path_and_order(self):
        obj = np.array([0.4, -0.2, 0.03])
        px = predict_pixel(obj, np.eye(4), K_TEST)  # predicted under T=I
        g = _FakeGrasp(obj, np.eye(3), px=(int(px[0]) + 5, int(px[1]) - 3))
        calls, ctrl, cam, model, drv = self._setup(ik_ok=True, second_grasps=[g])
        rec = self.m._reobserve(ctrl, cam, model, drv, {"device": "cpu"}, K_TEST, 0.75,
                                obj, "block", np.eye(4), {}, {"cam_dist_m": 0.27, "max_reassoc_px": 80.0})
        self.assertTrue(rec["used"])
        self.assertIs(rec["best"], g)
        order = [c[0] for c in calls]
        self.assertEqual(order, ["move", "wait", "frame", "predict", "estimate"])

    def test_observe_ik_failure_falls_back(self):
        calls, ctrl, cam, model, drv = self._setup(ik_ok=False)
        rec = self.m._reobserve(ctrl, cam, model, drv, {"device": "cpu"}, K_TEST, 0.75,
                                np.array([0.4, -0.2, 0.03]), "block", np.eye(4), {}, {})
        self.assertFalse(rec["used"])
        self.assertEqual(rec["reason"], "observe_ik_failed")
        self.assertEqual([c[0] for c in calls], ["move"])  # no frame/predict after failure

    def test_assoc_lost_falls_back(self):
        calls, ctrl, cam, model, drv = self._setup(ik_ok=True, second_grasps=[])
        rec = self.m._reobserve(ctrl, cam, model, drv, {"device": "cpu"}, K_TEST, 0.75,
                                np.array([0.4, -0.2, 0.03]), "block", np.eye(4), {}, {})
        self.assertFalse(rec["used"])
        self.assertEqual(rec["reason"], "assoc_lost")


if __name__ == "__main__":
    unittest.main()
