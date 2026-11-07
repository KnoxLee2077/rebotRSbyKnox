"""Offline tests for rs_grasp — math/planning only, no CAN, no camera."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / 'scripts'))
sys.path.insert(0, str(_ROOT / 'src'))

import rs_grasp as grasp
from rebot_rs.safety import BASE_LIMIT_RAD, valid_pose
from rebot_rs.route_latch import RouteController
from rs_kinematics.model import RobotModel, FLANGE_FRAME, TCP_FRAME
from rs_kinematics.handeye import t_base_camera
from rs_kinematics.grasp import APPROACH_PRESETS, ApproachSpec, evaluate_grasp
from rs_kinematics.collision import Scene, CollisionModel
from rs_kinematics.solve import validate_se3

D = math.radians
NPZ = (_ROOT / 'reference/reBot-DevArm-Grasp/config/calibration'
       / 'orbbec_gemini2/hand_eye.npz')
OBSERVE = [D(v) for v in (86.4, 34.6, 45.9, -49.6, 1.5, -0.5)]


class NpzConversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()
        cls.he = grasp._load_npz_transform(NPZ, cls.robot, OBSERVE)

    def test_flange_camera_is_valid_se3(self):
        self.assertIsNone(validate_se3(self.he.T_flange_camera))
        # strict legacy semantics must not be claimed for a bare npz
        self.assertFalse(self.he.verified)
        self.assertEqual(self.he.camera_frame, 'rgb_optical')

    def test_camera_offset_is_plausible(self):
        """Wrist-bracket offset from the flange must sit in a plausible
        band — an order of magnitude off would mean a bad npz or frame."""
        t_cam = np.linalg.norm(self.he.T_flange_camera[:3, 3])
        self.assertGreater(t_cam, 0.05)
        self.assertLess(t_cam, 0.35)

    def test_base_camera_at_observe_pose(self):
        T = t_base_camera(self.robot, OBSERVE, self.he)
        self.assertIsNone(validate_se3(T))
        # wrist camera well above the base, roughly over the forward reach
        z = T[2, 3]
        self.assertTrue(0.05 < z < 0.6, f'camera base z={z:.3f} m')


class ProjectionTests(unittest.TestCase):
    def test_pixel_cam_roundtrip(self):
        K = {'fx': 600.0, 'fy': 600.0, 'cx': 320.0, 'cy': 240.0}
        p = grasp._pixel_to_cam(400, 300, 0.45, K)
        self.assertTrue(np.allclose(p[:2], [(400 - 320) * .45 / 600,
                                            (300 - 240) * .45 / 600]))
        self.assertAlmostEqual(p[2], 0.45)
        u, v = grasp._cam_to_pixel(p, K)
        self.assertAlmostEqual(u, 400.0, places=6)
        self.assertAlmostEqual(v, 300.0, places=6)
        self.assertIsNone(grasp._cam_to_pixel(np.array([0., 0., -0.1]), K))

    def test_cam_base_cam_roundtrip(self):
        robot = RobotModel()
        he = grasp._load_npz_transform(NPZ, robot, OBSERVE)
        p_cam = np.array([0.05, -0.03, 0.40])
        T = t_base_camera(robot, OBSERVE, he)
        p_base = T[:3, :3] @ p_cam + T[:3, 3]
        back = np.linalg.inv(T) @ np.append(p_base, 1.0)
        self.assertTrue(np.allclose(back[:3], p_cam, atol=1e-9))

    def test_depth_window_median_and_rejects(self):
        mm = np.zeros((20, 20), np.float32)
        mm[8:12, 8:12] = 300.0
        self.assertAlmostEqual(grasp._depth_at(mm, 10, 10), 0.300)
        self.assertIsNone(grasp._depth_at(mm, 0, 0))


class PlanSmokeTests(unittest.TestCase):
    """evaluate_grasp runs the same offline ranking here that rs_grasp drives
    live; the test only asserts structure, not feasibility on the real desk."""

    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()

    def test_plan_waypoints_are_valid_poses(self):
        specs = [ApproachSpec('top', APPROACH_PRESETS['top'].direction,
                              0.10, 0.04, (0.,), 'x')]
        # no scene: collision gating is exercised by the kinematics suite;
        # here we only need SOME converged candidate with valid waypoints.
        plan = evaluate_grasp(self.robot, [0.30, 0.0, 0.10], specs,
                              list(OBSERVE), collision_model=CollisionModel(self.robot),
                              lock_j1=False)
        conv = [c for c in plan.candidates if c.converged]
        self.assertTrue(conv, 'no converged candidate for a reachable point')
        c = conv[0]
        way = [list(OBSERVE)] + ([list(c.pre_q)] if c.pre_q is not None else []) + [list(c.q_view)]
        for q in way:
            self.assertTrue(valid_pose(q), q)

    def test_preparation_accepts_the_route(self):
        specs = [ApproachSpec('top', APPROACH_PRESETS['top'].direction,
                              0.10, 0.04, (0.,), 'x')]
        plan = evaluate_grasp(self.robot, [0.30, 0.0, 0.10], specs,
                              list(OBSERVE), collision_model=CollisionModel(self.robot),
                              lock_j1=False)
        conv = [c for c in plan.candidates if c.converged]
        self.assertTrue(conv)
        c = conv[0]
        route = [list(OBSERVE)] + ([list(c.pre_q)] if c.pre_q is not None else []) \
            + [list(c.q_view)]
        ctl = RouteController(route, math.radians(1.0), BASE_LIMIT_RAD,
                              1000.0)
        cmd = ctl.step(1000.01, route[0])
        self.assertEqual(cmd.phase, 'ramp')
        self.assertEqual(len(cmd.target), 6)


if __name__ == '__main__':
    unittest.main()
