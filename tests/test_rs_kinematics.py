"""Offline tests for rs_kinematics — model space only, no hardware anywhere."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
# Package location differs between staging (root) and project (scripts/).
_pkg = _ROOT / 'scripts'
sys.path.insert(0, str(_pkg if (_pkg / 'rs_kinematics').is_dir() else _ROOT))

from rs_kinematics import (ARM_JOINTS, BASE_FRAME, TCP_FRAME, CollisionModel,
                           PoseTarget, RobotModel, Scene, check_configuration,
                           check_path, fk, model_to_motor, motor_to_model,
                           report, solve_ik, target_from_xyz_quat,
                           target_from_xyz_rpy)
from rs_kinematics.handeye import (camera_point_to_base, load_hand_eye,
                                   t_base_camera)
from rs_kinematics.solve import (_error_and_jac, _residuals, axis_angle,
                                 axis_error, target_from_xyz_rpy as _txr)

D = math.radians
HOME = [D(v) for v in (85.7, 27.0, 42.9, -65.3, 1.4, -0.4)]
FOLDED = [0.0] * 6
MID = [D(v) for v in (20, 45, 60, -20, 10, 30)]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()

    def test_wrong_model_rejected(self):
        with self.assertRaises(ValueError):
            RobotModel('/home/knox/rebot_ros2_ws/install/rebotarm_bringup/share/'
                       'rebotarm_bringup/description/DM/urdf/ReBot_Arm_DM.urdf')

    def test_joint_order_and_limits(self):
        info = self.robot.info
        self.assertEqual(info.arm_joints, ARM_JOINTS)
        self.assertAlmostEqual(info.upper[0], 2.8)
        self.assertAlmostEqual(info.lower[1], 0.0)
        self.assertAlmostEqual(info.upper[3], 1.57)

    def test_fk_known_poses(self):
        T0 = fk(self.robot, FOLDED)
        # Folded rest: TCP forward +x ~0.30 m, ~0.22 m high (URDF geometry).
        self.assertAlmostEqual(T0[0, 3], 0.302, places=2)
        self.assertAlmostEqual(T0[2, 3], 0.218, places=2)
        T = fk(self.robot, HOME)
        self.assertTrue(abs(T[2, 3] - 0.15) < 0.05)

    def test_fk_rejects_bad_input(self):
        for bad in ([1.0] * 5, [float('nan')] * 6, [10.0] * 6):
            with self.assertRaises(ValueError):
                fk(self.robot, bad)


class IkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()

    def _home_target(self):
        return PoseTarget(fk(self.robot, HOME))

    def test_fk_ik_fk_roundtrip(self):
        for q in (HOME, MID, [D(10), D(30), D(50), D(-40), D(20), D(45)]):
            target = PoseTarget(fk(self.robot, q))
            seed = [v + D(3) for v in q]
            res = solve_ik(self.robot, target, seed)
            self.assertTrue(res.success, res.failure)
            self.assertLess(res.pos_residual_m, 1e-3)
            self.assertLess(res.rot_residual_rad, D(1))
            self.assertLess(res.max_joint_change, D(6),
                            'solution drifted far from seed')

    def test_seed_continuity(self):
        # From the fold the home pose is reachable; the solver must return the
        # branch near the seed, not jump elbow/wrist.
        res = solve_ik(self.robot, self._home_target(), FOLDED,
                       extra_seeds=3)
        self.assertTrue(res.success, res.failure)
        self.assertLess(res.max_joint_change, D(120))

    def test_unreachable_is_honest_failure(self):
        far = PoseTarget(np.array(
            [[1, 0, 0, 3.0], [0, 1, 0, 0], [0, 0, 1, 0.5], [0, 0, 0, 1]]))
        res = solve_ik(self.robot, far, FOLDED)
        self.assertFalse(res.success)
        self.assertIsNone(res.q_solution)
        self.assertIn('不代表目标不可达', res.failure)
        self.assertGreater(res.pos_residual_m, 0.5)

    def test_limits_enforced_no_wrap(self):
        # Target beyond j1 range sideways; solution must stay inside limits.
        res = solve_ik(self.robot, self._home_target(),
                       [D(150), D(20), D(40), D(-60), 0, 0], extra_seeds=3)
        if res.q_solution is not None:
            self.assertTrue(self.robot.within_limits(res.q_solution))
        res = solve_ik(self.robot, PoseTarget(fk(self.robot, MID)),
                       [D(300)] + [0.0] * 5)
        self.assertFalse(res.success)  # seed sanity bound rejects absurd input

    def test_lock_j1_extra_seeds_cannot_move_locked_joint(self):
        # Reproduced bug: fallback seeds silently changed the locked joint.
        q = [D(v) for v in (85.7, 27, 42.9, -65.3, 1.4, -0.4)]
        mid_q = (self.robot.lower + self.robot.upper) / 2
        target = PoseTarget(fk(self.robot, mid_q))
        res = solve_ik(self.robot, target, q, lock_j1=True,
                       extra_seeds=1, max_iter=8, max_time_s=2.0)
        if res.success:
            self.assertAlmostEqual(res.q_solution[0], q[0], places=6)
        else:
            # honest failure OK — but a returned solution must keep the lock
            self.assertTrue(res.failure)
        self.assertEqual(res.locked, ('joint1',))

    def test_lock_j1_fallback_participation(self):
        # Force a solve that only the fallback seed can reach quickly, j1 held.
        q = [D(v) for v in (85.7, 27, 42.9, -65.3, 1.4, -0.4)]
        near = [D(v) for v in (85.7, 60, 80, -30, 10, 0)]
        target = PoseTarget(fk(self.robot, near).copy(), mode='position')
        res = solve_ik(self.robot, target, q, lock_j1=True, extra_seeds=2)
        if res.success:
            self.assertAlmostEqual(res.q_solution[0], q[0], places=6)
            self.assertLess(res.pos_residual_m, 1e-3)

    def test_nonrotation_rejected(self):
        T = np.eye(4)
        T[:3, :3] = np.diag([2.0, 0.5, 1.0])   # det=1 but not orthogonal
        res = solve_ik(self.robot, PoseTarget(T), FOLDED)
        self.assertFalse(res.success)
        self.assertIn('orthonormal', res.failure)
        T2 = np.eye(4)
        T2[:3, :3] = np.diag([1.0, 1.0, -1.0])  # orthogonal but det=-1
        res = solve_ik(self.robot, PoseTarget(T2), FOLDED)
        self.assertFalse(res.success)

    def test_invalid_solver_params(self):
        good = self._home_target()
        for kw in ({'tol_pos': 0}, {'tol_rot': -1}, {'damping': 0},
                   {'step_limit': float('nan')}, {'max_time_s': 0},
                   {'max_iter': 0}, {'tol_pos': float('inf')}):
            res = solve_ik(self.robot, good, HOME, **kw)
            self.assertFalse(res.success, f'{kw} accepted')
            self.assertTrue(res.failure)

    def test_final_residual_matches_final_q(self):
        target = self._home_target()
        res = solve_ik(self.robot, target, HOME)
        self.assertTrue(res.success)
        q = np.array(res.q_solution)
        T = fk(self.robot, q)
        ep = float(np.linalg.norm(target.pose[:3, 3] - T[:3, 3]))
        self.assertAlmostEqual(res.pos_residual_m, ep, places=6)

    def test_bad_inputs(self):
        good = self._home_target()
        for seed in ([float('nan')] * 6, [1, 2, 3], None):
            res = solve_ik(self.robot, good, seed)
            self.assertFalse(res.success)
            self.assertTrue(res.failure)
        with self.assertRaises(ValueError):
            target_from_xyz_quat([0, 0, 0], [0, 0, 0, 0])
        with self.assertRaises(ValueError):
            target_from_xyz_quat([0, 0, float('inf')], [0, 0, 0, 1])
        with self.assertRaises(ValueError):
            target_from_xyz_rpy([0, 0, 0], [0, 0, 0], frame_id='map')
        with self.assertRaises(ValueError):
            target_from_xyz_rpy([0, 0, 0], [float('nan'), 0, 0])
        bad = PoseTarget(np.eye(3))  # wrong shape
        res = solve_ik(self.robot, bad, FOLDED)
        self.assertFalse(res.success)

    def test_position_only_mode(self):
        T = fk(self.robot, HOME)
        target = PoseTarget(T.copy(), mode='position')
        res = solve_ik(self.robot, target, FOLDED)
        self.assertTrue(res.success, res.failure)
        self.assertIsNone(res.rot_residual_rad)
        self.assertIn('tool orientation (3 dof)', res.unconstrained)

    def test_pos_axis_mode(self):
        # Target axis taken from an FK-known pose: reachable by construction.
        T = fk(self.robot, HOME)
        target = _txr(T[:3, 3].tolist(), [0, 0, 0], mode='pos_axis',
                      axis_z=T[:3, 2].tolist())
        res = solve_ik(self.robot, target, FOLDED, extra_seeds=3)
        self.assertTrue(res.success, res.failure)
        self.assertLess(res.pos_residual_m, 1e-3)
        self.assertIn('rotation about tool z-axis', res.unconstrained)

    def test_pos_axis_lock_j1_kept_under_extra_seeds(self):
        # Direction task with locked j1: every fallback seed must keep the
        # ORIGINAL seed's j1, and the final answer must keep it too.
        T = fk(self.robot, HOME)
        target = PoseTarget(T.copy(), mode='pos_axis',
                            axis_z=T[:3, 2].copy())
        res = solve_ik(self.robot, target, HOME, lock_j1=True,
                       extra_seeds=2)
        self.assertEqual(res.locked, ('joint1',))
        if res.q_solution is not None:
            self.assertAlmostEqual(res.q_solution[0], HOME[0], places=6)
        if res.success:
            self.assertLess(res.rot_residual_rad, math.radians(1))

    def test_pos_axis_near_limit_seed(self):
        # Seed near the joint2 upper limit: solution must stay inside limits.
        q = list(HOME)
        q[1] = self.robot.upper[1] - D(0.5)
        T = fk(self.robot, q)
        target = PoseTarget(T.copy(), mode='pos_axis',
                            axis_z=T[:3, 2].copy())
        res = solve_ik(self.robot, target, q)
        self.assertTrue(res.limits_ok)
        self.assertFalse(res.limit_violations)

    def test_pos_axis_continuous_targets(self):
        # Neighbouring axis targets must return neighbouring solutions.
        T = fk(self.robot, HOME)
        sols = []
        for dz in (-0.02, 0.0, 0.02):
            ax = T[:3, 2] + np.array([dz, 0.0, 0.0])
            ax /= np.linalg.norm(ax)
            target = PoseTarget(T.copy(), mode='pos_axis', axis_z=ax)
            res = solve_ik(self.robot, target, HOME)
            self.assertTrue(res.success, res.failure)
            sols.append(np.array(res.q_solution))
        for a, b in ((sols[0], sols[1]), (sols[1], sols[2])):
            self.assertLess(float(np.max(np.abs(a - b))), D(15))

    def test_pos_axis_hard_direction_reports_residual(self):
        # Tool z straight down may not be reachable; failure must be honest,
        # not silent orientation relaxation.
        target = _txr([0.15, -0.2, 0.2], [0, 0, 0], mode='pos_axis',
                      axis_z=[0, 0, -1])
        res = solve_ik(self.robot, target, MID, extra_seeds=3)
        if not res.success:
            self.assertNotEqual(res.failure, '')
            self.assertGreater(res.rot_residual_rad, math.radians(5))

    def test_pos_axis_antiparallel_repro(self):
        # Reproduced bug: cross-product error is zero at both parallel AND
        # antiparallel — a 180° axis error must never report success.
        q = [D(v) for v in (85.7, 27, 42.9, -65.3, 1.4, -0.4)]
        T = fk(self.robot, q)
        target = PoseTarget(T.copy(), mode='pos_axis',
                            axis_z=(-T[:3, 2]).copy())
        res = solve_ik(self.robot, target, q, extra_seeds=3)
        if res.success:
            # It may legitimately converge by rotating 180° — but the verified
            # residual must be the true angle, near zero.
            self.assertLess(res.rot_residual_rad, math.radians(1))
        else:
            # Honest failure is acceptable; a fake success is not.
            self.assertTrue(res.failure)
            self.assertGreater(res.rot_residual_rad, math.radians(90))

    def test_axis_error_angle_values(self):
        z = np.array([0., 0., 1.])
        self.assertAlmostEqual(np.linalg.norm(axis_error(z, z)), 0.0, places=9)
        self.assertAlmostEqual(axis_angle(z, z), 0.0, places=9)
        q90 = np.array([1., 0., 0.])
        self.assertAlmostEqual(np.linalg.norm(axis_error(z, q90)),
                               math.pi / 2, places=6)
        self.assertAlmostEqual(axis_angle(z, q90), math.pi / 2, places=6)
        near = np.array([0.05, 0., -math.sqrt(1 - 0.0025)])
        self.assertAlmostEqual(axis_angle(z, near), math.pi - 0.05, places=3)
        neg = -z.copy()
        self.assertAlmostEqual(np.linalg.norm(axis_error(z, neg)),
                               math.pi, places=6)
        self.assertAlmostEqual(axis_angle(z, neg), math.pi, places=9)
        # antiparallel error must be a valid pi-magnitude perpendicular swing
        e = axis_error(z, neg)
        self.assertAlmostEqual(np.linalg.norm(e), math.pi, places=6)
        self.assertAlmostEqual(float(np.dot(e, z)), 0.0, places=6)

    def test_axis_jacobian_fd(self):
        # Central-difference validation, per spec: numerical derivative =
        # (e(q+h)-e(q-h))/2h divided by h, compared against the IMPLEMENTED
        # J — across multiple step sizes, poses and error magnitudes.
        # The implemented direction J is itself a central FD of the same
        # error (documented), so agreement must be tight where the error is
        # smooth; the antiparallel band is excluded there (handled separately).
        rng = np.random.default_rng(20261101)
        worst = 0.0
        for _ in range(6):
            q = self.robot.clamp(MID + rng.uniform(-0.3, 0.3, 6))
            for z_t in (np.array([0., -0.7, 0.7]), np.array([1., 0., 0.]),
                        np.array([0., 0., -1.])):
                z_t = z_t / np.linalg.norm(z_t)
                # skip the degenerate ~180deg band (FD undefined there by
                # design — the solver kicks out of it, tested separately)
                T = self.robot.placement(q, TCP_FRAME)
                if axis_angle(T.rotation[:, 2], z_t) > math.radians(160):
                    continue
                tgt = PoseTarget(fk(self.robot, q).copy(), mode='pos_axis',
                                 axis_z=z_t)
                _, J = _error_and_jac(self.robot, q, T, tgt)
                for h in (1e-4, 1e-5, 1e-6):
                    Jnum = np.zeros((5, 6))
                    for i in range(6):
                        dq = np.zeros(6); dq[i] = h
                        def _e(qq):
                            Tx = self.robot.placement(qq, TCP_FRAME)
                            return _error_and_jac(
                                self.robot, qq, Tx, tgt)[0]
                        Jnum[:, i] = (_e(q + dq) - _e(q - dq)) / (2 * h)
                    # Solver convention: e(q+dq) ≈ e - J·dq, so J = -de/dq.
                    # Jnum is the raw +de/dq central difference.
                    dev = float(np.max(np.abs(Jnum[3:] + J[3:])))
                    worst = max(worst, dev)
        self.assertLess(worst, 5e-3,
                        f'direction-task Jacobian vs central FD deviates {worst}')

    def test_axis_jacobian_fd_near_parallel(self):
        # Same check at small direction error (near-aligned): first-order
        # behaviour must be even tighter.
        rng = np.random.default_rng(7)
        worst = 0.0
        for _ in range(5):
            q = self.robot.clamp(MID + rng.uniform(-0.2, 0.2, 6))
            T = self.robot.placement(q, TCP_FRAME)
            z_t = T.rotation[:, 2].copy()
            tgt = PoseTarget(fk(self.robot, q).copy(), mode='pos_axis',
                             axis_z=z_t)
            _, J = _error_and_jac(self.robot, q, T, tgt)
            for h in (1e-5, 1e-6):
                Jnum = np.zeros((5, 6))
                for i in range(6):
                    dq = np.zeros(6); dq[i] = h
                    def _e(qq):
                        Tx = self.robot.placement(qq, TCP_FRAME)
                        return _error_and_jac(self.robot, qq, Tx, tgt)[0]
                    Jnum[:, i] = (_e(q + dq) - _e(q - dq)) / (2 * h)
                worst = max(worst,
                            float(np.max(np.abs(Jnum[3:] + J[3:]))))
        self.assertLess(worst, 1e-3)

    def test_pos_axis_error_is_five_dimensional(self):
        # The constrained task is 3 pos + 2 tilt = 5 dims; tool spin is free.
        q = MID
        T = self.robot.placement(q, TCP_FRAME)
        tgt = PoseTarget(fk(self.robot, q).copy(), mode='pos_axis',
                         axis_z=np.array([1., 0., 0.]))
        e, J = _error_and_jac(self.robot, q, T, tgt)
        self.assertEqual(e.shape, (5,))
        self.assertEqual(J.shape, (5, 6))

    def test_lock_j1_position(self):
        target = PoseTarget(fk(self.robot, HOME).copy(), mode='position')
        res = solve_ik(self.robot, target, HOME, lock_j1=True)
        self.assertTrue(res.success, res.failure)
        self.assertEqual(res.locked, ('joint1',))
        self.assertAlmostEqual(res.q_solution[0], HOME[0], places=6)

    def test_lock_j1_full_pose_failure_or_large_residual(self):
        # Full-pose target that needs joint1 to move; with j1 locked the
        # solver must not silently drop orientation.
        T = fk(self.robot, HOME)
        q_other = [D(v) for v in (-60, 27, 42.9, -65.3, 1.4, -0.4)]
        target_other = PoseTarget(fk(self.robot, q_other))
        res = solve_ik(self.robot, target_other, HOME, lock_j1=True)
        self.assertAlmostEqual(res.q_solution[0] if res.q_solution else HOME[0],
                               HOME[0], places=6)
        if res.success:
            self.assertLess(res.rot_residual_rad, D(1))
        else:
            self.assertNotEqual(res.failure, '')

    def test_singularity_diagnostic(self):
        # Reach straight out along +x, fully stretched — Jacobian loses rank.
        T = np.eye(4)
        T[:3, 3] = [0.62, 0, 0.22]
        res = solve_ik(self.robot, PoseTarget(T), FOLDED, extra_seeds=3)
        self.assertIsNotNone(res.min_singular)
        if res.min_singular < 0.02:
            self.assertIn('奇异', res.failure)

    def test_multi_seed_deterministic(self):
        target = self._home_target()
        a = solve_ik(self.robot, target, FOLDED, extra_seeds=3)
        b = solve_ik(self.robot, target, FOLDED, extra_seeds=3)
        self.assertEqual(a.success, b.success)
        self.assertEqual(a.q_solution, b.q_solution)

    def test_result_fields_complete(self):
        res = solve_ik(self.robot, self._home_target(), HOME)
        for f in ('success', 'q_solution', 'pos_residual_m',
                  'rot_residual_rad', 'max_joint_change', 'limits_ok',
                  'min_singular', 'near_singular', 'collision', 'calibration',
                  'solve_time_s', 'iterations', 'mode', 'failure'):
            self.assertTrue(hasattr(res, f), f)
        self.assertIn('tcp', res.calibration)
        self.assertIn('motor_map', res.calibration)

    def test_serialization_keeps_unverified_states(self):
        from rs_kinematics.cli import _result_dict
        res = solve_ik(self.robot, self._home_target(), HOME)
        d = _result_dict(res)
        s = str(d)
        self.assertIn('unverified', s)          # mapping/tcp honesty preserved
        self.assertIn('not_checked', s)         # collision not silently 'safe'
        self.assertNotEqual(d['collision'], 'pass')

    def test_continuity_nearby_targets(self):
        # Slightly moved targets on the same TCP must return near-identical
        # solutions — no elbow/wrist flips between neighbouring queries.
        base = fk(self.robot, HOME)
        sols = []
        for dx in (-0.005, 0.0, 0.005):
            T = base.copy()
            T[0, 3] += dx
            res = solve_ik(self.robot, PoseTarget(T), HOME)
            self.assertTrue(res.success, res.failure)
            sols.append(np.array(res.q_solution))
        for a, b in ((sols[0], sols[1]), (sols[1], sols[2])):
            self.assertLess(float(np.max(np.abs(a - b))), math.radians(5))

    def test_seeded_random_pose_stats(self):
        # Fixed-seed random legal poses: FK targets solved back, success rate
        # and INDEPENDENT FK residuals reported — failures stay in the stats.
        rng = np.random.default_rng(20261101)
        n, ok, worst_p, worst_r = 24, 0, 0.0, 0.0
        reasons = {}
        for _ in range(n):
            q = np.array([rng.uniform(l, u) for l, u in
                          zip(self.robot.lower, self.robot.upper)])
            target = PoseTarget(fk(self.robot, q))
            seed = q + rng.uniform(-0.15, 0.15, 6)
            seed = self.robot.clamp(seed)
            res = solve_ik(self.robot, target, seed, extra_seeds=2)
            if res.success:
                ok += 1
                ep, er = _residuals(self.robot, res.q_solution, target)
                worst_p = max(worst_p, ep)
                worst_r = max(worst_r, er or 0)
            else:
                key = res.failure.split('（')[0]
                reasons[key] = reasons.get(key, 0) + 1
        print(f'\n[stats] {ok}/{n} solved; worst FK residual '
              f'{worst_p*1000:.2f}mm {math.degrees(worst_r):.3f}deg; '
              f'failures: {reasons}')
        self.assertGreaterEqual(ok, int(0.7 * n),
                                f'only {ok}/{n} solved: {reasons}')
        self.assertLess(worst_p, 1e-3)
        self.assertLess(worst_r, math.radians(1))


class MappingTests(unittest.TestCase):
    def test_roundtrip(self):
        for q in (HOME, MID, FOLDED):
            back = model_to_motor(motor_to_model(q))
            np.testing.assert_allclose(back, q, atol=1e-12)

    def test_report(self):
        r = report()
        self.assertEqual(r.joints, ARM_JOINTS)
        self.assertIn('unverified', r.status)
        self.assertIn('not a motor command', r.status)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            motor_to_model([0, 0, 0])


class CollisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()
        cls.cm = CollisionModel(cls.robot)

    def test_adjacent_pairs_excluded_with_reasons(self):
        pairs = self.cm.allowed_pairs()
        self.assertTrue(pairs)
        names = {(a, b) for (a, b), _ in pairs}
        self.assertIn(('link1_0', 'link2_0'), names)
        for (a, b), reason in pairs:
            self.assertTrue(reason)
        # folded must not be killed by construction-adjacent pairs
        rep = self.cm.check(FOLDED)
        self.assertNotIn('link1_0<->link2_0', rep.hits)

    def test_known_self_collision_fails(self):
        # j2=90 straight up folds the gripper into the base tower.
        rep = self.cm.check([0, math.pi / 2, 0, 0, 0, 0])
        self.assertEqual(rep.status, 'fail')
        self.assertEqual(rep.self_check, 'fail')
        self.assertTrue(rep.hits)

    def test_known_separated_pose(self):
        rep = self.cm.check(HOME)
        self.assertEqual(rep.self_check, 'pass')
        self.assertFalse(rep.hits)

    def test_scene_table(self):
        scene = Scene.tabletop(-0.075)
        rep = self.cm.check(HOME, scene)
        self.assertEqual(rep.scene_check, 'pass')
        self.assertIn('camera', ' '.join(rep.missing_geometry))
        # missing geometry keeps coverage partial — never a clean 'pass'
        self.assertEqual(rep.coverage, 'partial')
        self.assertEqual(rep.status, 'partial')

    def test_no_scene_reports_incomplete(self):
        rep = self.cm.check(FOLDED)
        self.assertEqual(rep.scene_check, 'not_checked')
        self.assertNotEqual(rep.status, 'pass')
        self.assertIn(rep.status, ('partial', 'not_checked'))
        self.assertEqual(rep.coverage, 'partial')

    def test_scene_hit_fails(self):
        # A sphere planted at the folded TCP position must collide.
        scene = Scene()
        scene.add_sphere('obstacle', [0.302, 0.0, 0.218], 0.05)
        rep = self.cm.check(FOLDED, scene)
        self.assertEqual(rep.status, 'fail')
        self.assertEqual(rep.scene_check, 'fail')
        self.assertTrue(any('obstacle<' in h for h in rep.hits))
        # the same scene, moved clear of the arm, reports clean
        scene2 = Scene()
        scene2.add_sphere('obstacle', [1.5, 1.5, 0.0], 0.05)
        rep2 = self.cm.check(FOLDED, scene2)
        self.assertEqual(rep2.scene_check, 'pass')
        self.assertNotEqual(rep2.status, 'fail')

    def test_check_configuration(self):
        status, detail, _ = check_configuration(
            self.robot, [D(200), 0, 0, 0, 0, 0], None, self.cm)
        self.assertEqual(status, 'fail')
        status, detail, _ = check_configuration(self.robot, FOLDED, None, self.cm)
        self.assertEqual(status, 'partial')
        status, detail, rep = check_configuration(self.robot, FOLDED, None, None)
        self.assertEqual(status, 'not_checked')


class HandEyeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()

    def test_missing_calibration(self):
        self.assertIsNone(load_hand_eye('/nonexistent/hand_eye.npz'))
        self.assertIsNone(t_base_camera(self.robot, HOME, None))
        conv = camera_point_to_base(self.robot, HOME, None, [0.1, 0, 0.4])
        self.assertIsNone(conv.point)
        self.assertFalse(conv.verified)

    def test_legacy_file_requires_explicit_assumption(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_result=np.eye(4))
        with self.assertRaises(ValueError):
            load_hand_eye(Path(tmp.name) / 'he.npz')
        he = load_hand_eye(Path(tmp.name) / 'he.npz',
                           assumed_semantics='flange_camera')
        self.assertFalse(he.verified)
        self.assertIn('UNVERIFIED', he.status)
        self.assertEqual(he.camera_frame, 'unknown')

    def test_invalid_matrix_rejected(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        T = np.eye(4)
        T[:3, :3] = np.diag([2.0, 0.5, 1.0])
        np.savez(Path(tmp.name) / 'bad.npz', T_flange_camera=T)
        with self.assertRaises(ValueError):
            load_hand_eye(Path(tmp.name) / 'bad.npz')

    def test_loaded_calibration(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        T = np.eye(4)
        T[:3, 3] = [0.03, -0.02, 0.06]
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=T,
                 camera_frame='rgb_optical', units='m',
                 source_frame='rgb_optical', target_frame='flange')
        he = load_hand_eye(Path(tmp.name) / 'he.npz')
        self.assertIsNotNone(he)
        self.assertEqual(he.camera_frame, 'rgb_optical')
        self.assertFalse(he.verified)  # loaded ≠ verified
        Tcam = t_base_camera(self.robot, FOLDED, he)
        Tfl = self.robot.placement(FOLDED, 'link6').homogeneous
        np.testing.assert_allclose(Tcam, Tfl @ T, atol=1e-9)
        conv = camera_point_to_base(self.robot, FOLDED, he, [0, 0, 0])
        self.assertEqual(conv.sync_status, 'unknown')
        np.testing.assert_allclose(conv.point, (Tfl @ T)[:3, 3], atol=1e-9)

    # --- strict validation regressions (2026-11-01) ---
    def test_verified_string_false_rejected(self):
        # 'false' the string must NEVER become True via bool().
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                 verified='false', units='m',
                 source_frame='rgb_optical', target_frame='flange',
                 camera_frame='rgb_optical')
        with self.assertRaises(ValueError):
            load_hand_eye(Path(tmp.name) / 'he.npz')

    def test_verified_non_bool_types_rejected(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for bad in ('yes', 1, np.array([True])):
            np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                     verified=bad, units='m', source_frame='rgb_optical',
                     target_frame='flange', camera_frame='rgb_optical')
            with self.assertRaises(ValueError):
                load_hand_eye(Path(tmp.name) / 'he.npz')

    def test_verified_true_bool_scalar(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                 verified=np.bool_(True), units='m',
                 source_frame='rgb_optical', target_frame='flange',
                 camera_frame='rgb_optical')
        he = load_hand_eye(Path(tmp.name) / 'he.npz')
        self.assertTrue(he.verified)

    def test_units_mm_converted_and_recorded(self):
        # mm file is importable ONLY via explicit conversion that is logged.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        T = np.eye(4)
        T[:3, 3] = [30.0, -20.0, 60.0]  # millimetres
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=T,
                 units='mm', source_frame='rgb_optical',
                 target_frame='flange', camera_frame='rgb_optical')
        he = load_hand_eye(Path(tmp.name) / 'he.npz')
        np.testing.assert_allclose(he.T_flange_camera[:3, 3],
                                   [0.03, -0.02, 0.06], atol=1e-12)
        self.assertIn('mm', he.meta.get('unit_conversion', ''))
        self.assertFalse(he.verified)

    def test_units_unknown_rejected(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                 units='pixels', source_frame='rgb_optical',
                 target_frame='flange', camera_frame='rgb_optical')
        with self.assertRaises(ValueError):
            load_hand_eye(Path(tmp.name) / 'he.npz')

    def test_missing_units_is_legacy(self):
        # no units → no trustworthy scale → legacy path only
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                 camera_frame='rgb_optical')
        with self.assertRaises(ValueError):
            load_hand_eye(Path(tmp.name) / 'he.npz')
        he = load_hand_eye(Path(tmp.name) / 'he.npz',
                           assumed_semantics='flange_camera',
                           assumed_units='m')
        self.assertFalse(he.verified)
        self.assertIn('UNVERIFIED', he.status)

    def test_wrong_frames_rejected(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                 units='m', source_frame='table', target_frame='gripper',
                 camera_frame='rgb_optical')
        with self.assertRaises(ValueError):
            load_hand_eye(Path(tmp.name) / 'he.npz')

    def test_inverted_direction_rejected(self):
        # T_flange_camera maps camera->flange; declaring source=flange is the
        # inverse transform and must be rejected, not silently flipped.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                 units='m', source_frame='flange', target_frame='rgb_optical',
                 camera_frame='rgb_optical')
        with self.assertRaises(ValueError):
            load_hand_eye(Path(tmp.name) / 'he.npz')

    def test_matched_but_old_stamps_is_outdated(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                 units='m', source_frame='rgb_optical',
                 target_frame='flange', camera_frame='rgb_optical')
        he = load_hand_eye(Path(tmp.name) / 'he.npz')
        conv = camera_point_to_base(
            self.robot, FOLDED, he, [0, 0, 0],
            image_stamp=10.0, state_stamp=10.05,
            t_now=60.0, max_age_s=0.5)
        self.assertEqual(conv.sync_status, 'outdated')
        conv2 = camera_point_to_base(
            self.robot, FOLDED, he, [0, 0, 0],
            image_stamp=10.0, state_stamp=10.05,
            t_now=10.1, max_age_s=0.5)
        self.assertEqual(conv2.sync_status, 'matched')
        self.assertIn('age', conv2.freshness)

    def test_sync_status_checked(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        np.savez(Path(tmp.name) / 'he.npz', T_flange_camera=np.eye(4),
                 camera_frame='rgb_optical', units='m',
                 source_frame='rgb_optical', target_frame='flange')
        he = load_hand_eye(Path(tmp.name) / 'he.npz')
        conv = camera_point_to_base(self.robot, FOLDED, he, [0, 0, 0],
                                    image_stamp=10.0, state_stamp=10.05)
        self.assertEqual(conv.sync_status, 'matched')
        conv = camera_point_to_base(self.robot, FOLDED, he, [0, 0, 0],
                                    image_stamp=10.0, state_stamp=11.0)
        self.assertEqual(conv.sync_status, 'stale')


class NoHardwareTests(unittest.TestCase):
    def test_no_hardware_modules_loaded(self):
        for mod in ('motorbridge', 'rclpy', 'can', 'serial'):
            self.assertNotIn(mod, sys.modules,
                             f'{mod} was imported — hardware leak')


class PathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()
        cls.cm = CollisionModel(cls.robot)

    def test_clean_path_is_partial_not_pass(self):
        res = check_path(self.robot, HOME,
                         [v + D(10) for v in HOME], collision_model=self.cm)
        self.assertEqual(res.status, 'partial')
        self.assertFalse(res.violations)
        self.assertIn('discrete', res.method)
        self.assertIn('camera', ' '.join(res.missing_geometry))

    def test_path_through_self_collision(self):
        # folded -> j2=90° folded-up pose passes through the base collision
        res = check_path(self.robot, FOLDED,
                         [0, math.pi / 2, 0, 0, 0, 0], collision_model=self.cm)
        self.assertEqual(res.status, 'fail')
        self.assertTrue(res.violations)
        kinds = {v.kind for v in res.violations}
        self.assertIn('self_collision', kinds)

    def test_path_limit_violation(self):
        res = check_path(self.robot, HOME,
                         [0, D(200), 0, 0, 0, 0], collision_model=self.cm)
        self.assertEqual(res.status, 'fail')
        self.assertTrue(any(v.kind == 'limits' for v in res.violations))

    def test_no_model_is_not_checked(self):
        res = check_path(self.robot, HOME, MID, collision_model=None)
        self.assertEqual(res.status, 'not_checked')

    def test_serialized_result_reports_discrete(self):
        res = check_path(self.robot, HOME,
                         [v + D(10) for v in HOME], collision_model=self.cm)
        s = str(res)
        self.assertIn('NOT a continuous-collision guarantee', s)


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()

    def test_render_writes_png(self):
        from rs_kinematics.preview import render
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = str(Path(tmp.name) / 'p.png')
        pts = render(self.robot, MID, out=out)
        self.assertTrue(Path(out).exists())
        self.assertIn('gripper_end', pts)
        self.assertGreater(pts['gripper_end'][2], 0)


class IkCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()

    def _set(self, target=None, **kw):
        from rs_kinematics.solve import solve_ik_candidates
        target = target or PoseTarget(fk(self.robot, HOME))
        return solve_ik_candidates(self.robot, target, FOLDED,
                                   extra_seeds=3, **kw)

    def test_no_early_stop_after_first_convergence(self):
        # candidate mode must not exit on the first converged seed —
        # every attempt is recorded, converged or not
        s = self._set()
        self.assertGreaterEqual(s.n_attempts, 2)
        self.assertTrue(s.any_converged)
        self.assertEqual(len(s.candidates), s.n_attempts)

    def test_residuals_recomputed_per_final_q(self):
        # every candidate's recorded residual must equal an INDEPENDENT
        # recompute on its own final q — never the solver's stale last-iterate
        s = self._set()
        tgt = PoseTarget(fk(self.robot, HOME))
        for c in s.candidates:
            ep, er = _residuals(self.robot, c.q, tgt)
            self.assertAlmostEqual(c.pos_residual_m, ep, places=9)
            self.assertAlmostEqual(c.rot_residual_rad or 0, er or 0, places=9)
            self.assertEqual(c.converged,
                             ep < 1e-3 and er < D(1))

    def test_all_candidates_keep_locked_j1(self):
        s = self._set(lock_j1=True)
        self.assertGreater(len(s.candidates), 1)
        for c in s.candidates:
            self.assertAlmostEqual(c.q[0], FOLDED[0], places=9)
            self.assertTrue(c.lock_ok)
            self.assertEqual(c.free_dofs, 5)

    def test_dedup_flags_near_identical(self):
        # all seeds collapse into one basin -> one keeper, rest flagged.
        # (pos_axis/tool-x target: actually converges under lock_j1 —
        # a 6-dim full target cannot, the arm is underactuated then.)
        T = np.eye(4)
        T[:3, 3] = [0.2, 0, 0.15]
        tgt = PoseTarget(T, mode='pos_axis', axis_z=[0, 0, -1], axis_col=0)
        s = self._set(target=tgt, lock_j1=True)
        self.assertTrue(s.any_converged, s.note)
        keepers = [c for c in s.candidates
                   if c.converged and c.dedup_of < 0]
        self.assertEqual(len(keepers), 1)
        dups = [c for c in s.candidates
                if c.converged and c.dedup_of >= 0]
        self.assertGreaterEqual(len(dups), 1)
        self.assertEqual(len(s.selectable()), 1)

    def test_budget_exhaustion_honest_wording(self):
        s = self._set(max_time_s=1e-5)
        self.assertFalse(s.failure)
        self.assertTrue(s.exhausted or not s.any_converged)
        self.assertIn('not found', s.note.lower())
        self.assertNotIn('不可达', s.note)

    def test_nan_seed_rejected_cleanly(self):
        from rs_kinematics.solve import solve_ik_candidates
        s = solve_ik_candidates(self.robot, PoseTarget(fk(self.robot, HOME)),
                                [float('nan')] * 6)
        self.assertFalse(s.candidates)
        self.assertTrue(s.failure)

    def test_task_metrics_and_underactuation(self):
        s = self._set(lock_j1=True)
        for c in s.candidates:
            self.assertEqual(c.task_dim, 6)       # full pose task
            self.assertEqual(c.free_dofs, 5)
            self.assertTrue(c.underactuated)      # 5 dofs can never span 6
            self.assertLessEqual(c.task_rank, 5)
        s2 = self._set(
            PoseTarget(fk(self.robot, HOME), mode='pos_axis',
                       axis_z=fk(self.robot, HOME)[:3, 2]))
        for c in s2.candidates:
            self.assertEqual(c.task_dim, 5)
            self.assertFalse(c.underactuated)
            self.assertIsNotNone(c.min_sv_rot)    # dir rows, unit ~rad/rad

    def test_limits_report_detects_violations(self):
        from rs_kinematics.solve import _limits_report
        ok, bad = _limits_report(self.robot, HOME)
        self.assertTrue(ok)
        q = np.array(HOME)
        q[0] = self.robot.upper[0] + 0.1
        ok, bad = _limits_report(self.robot, q)
        self.assertFalse(ok)
        self.assertIn('joint1', bad)


class GraspPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()
        cls.cm = CollisionModel(cls.robot)

    def _spec(self, rolls=(0.0,), **kw):
        from rs_kinematics.grasp import ApproachSpec
        d = dict(label='top', direction=(0.0, 0.0, -1.0),
                 pregrasp_offset_m=0.04, view_offset_m=0.03,
                 rolls_deg=rolls, tool_axis='x')
        d.update(kw)
        return ApproachSpec(**d)

    def _plan(self, scene=None, point=(0.20, 0.0, 0.12), **kw):
        from rs_kinematics.grasp import evaluate_grasp
        kw.setdefault('collision_model', self.cm)
        return evaluate_grasp(self.robot, np.array(point), [self._spec()],
                              FOLDED, scene=scene, **kw)

    def test_policy_pass_and_never_executable(self):
        # free j1 + full pose is the only configuration whose commanded
        # task is generically full-rank — lock_j1 + pos_axis at this
        # in-plane point is honestly rank-deficient (see
        # test_locked_j1_inplane_solution_is_rank_deficient)
        plan = self._plan(scene=Scene.tabletop(-0.075), lock_j1=False)
        ok = [c for c in plan.candidates if c.policy_pass]
        self.assertTrue(ok, 'expected at least one selected candidate')
        self.assertGreaterEqual(plan.chosen, 0)
        for c in plan.candidates:
            self.assertFalse(c.executable,
                             'partial coverage can never certify execution')
        self.assertIn('nothing can be marked executable',
                      ' '.join(plan.notes))

    def test_route_collision_rejects_not_endpoint(self):
        # two-phase: find the converged route first, then plant a sphere on
        # its exact joint-midpoint FK — endpoint stays clean, path fails
        scene0 = Scene.tabletop(-0.075)
        plan0 = self._plan(scene=scene0, lock_j1=False)
        ok = [c for c in plan0.candidates if c.policy_pass]
        self.assertTrue(ok)
        c0 = ok[0]
        waypoint = c0.pre_q if c0.pre_q is not None else c0.q_view
        q_mid = 0.5 * (np.asarray(FOLDED) + np.asarray(waypoint))
        p_mid = fk(self.robot, q_mid)[:3, 3]
        # endpoints must be clean in the new scene
        scene = Scene()
        scene.add_sphere('block', p_mid, 0.03)
        self.assertNotEqual(self.cm.check(FOLDED, scene).status, 'fail')
        self.assertNotEqual(
            self.cm.check(np.asarray(c0.q_view), scene).status, 'fail')
        plan1 = self._plan(scene=scene, lock_j1=False)
        c1 = next(c for c in plan1.candidates
                  if c.approach == c0.approach
                  and c.roll_deg == c0.roll_deg
                  and np.allclose(c.q_view, c0.q_view)
                  and (c.pre_q is None if c0.pre_q is None
                       else c.pre_q is not None
                       and np.allclose(c.pre_q, c0.pre_q)))
        self.assertFalse(c1.policy_pass)
        self.assertFalse(c1.executable)
        self.assertTrue(any('route collision' in r for r in c1.rejects),
                        c1.rejects)
        self.assertEqual(c1.route.status, 'fail')
        self.assertTrue(any(v.t0 > 1e-6 or v.t1 < 1 - 1e-6
                            for s in c1.route.segments
                            for v in s.violations),
                        'violation must be interior, not endpoint')

    def test_no_collision_model_blocks_selection(self):
        plan = self._plan(collision_model=None, lock_j1=False)
        self.assertTrue(plan.candidates, 'converged candidates exist')
        for c in plan.candidates:
            self.assertFalse(c.policy_pass)
            self.assertFalse(c.executable)
            self.assertTrue(any('not fully checked' in r
                                for r in c.rejects))
        self.assertLess(plan.chosen, 0)

    def test_three_tiers_stay_distinct(self):
        # no collision model: converged is True yet policy/executable False
        plan = self._plan(collision_model=None, lock_j1=False)
        conv = [c for c in plan.candidates if c.converged]
        self.assertTrue(conv)
        self.assertTrue(all(not c.policy_pass and not c.executable
                            for c in conv))
        # with a model: policy_pass may hold, executable still never does
        plan2 = self._plan(scene=Scene.tabletop(-0.075), lock_j1=False)
        self.assertTrue(any(c.policy_pass for c in plan2.candidates))
        self.assertTrue(all(not c.executable for c in plan2.candidates))

    def test_near_singular_gate_is_configurable(self):
        from rs_kinematics.grasp import GraspPolicy
        strict = self._plan(policy=GraspPolicy(sv_eps_pos=1e6),
                            lock_j1=False)
        for c in strict.candidates:
            self.assertFalse(c.policy_pass)
            self.assertTrue(any('near-singular' in r for r in c.rejects))
        lax = self._plan(scene=Scene.tabletop(-0.075), lock_j1=False,
                         policy=GraspPolicy(reject_near_singular=False,
                                            path_sv_eps=0.0))
        self.assertTrue(any(c.policy_pass for c in lax.candidates))

    def test_roll_candidates_change_constraints(self):
        from rs_kinematics.grasp import approach_poses
        spec = self._spec(rolls=(0.0, 60.0))
        poses = approach_poses(np.array([0.2, 0, 0.12]), spec)
        self.assertEqual(len(poses), 2)
        r0, r60 = poses[0][2][:3, :3], poses[1][2][:3, :3]
        self.assertFalse(np.allclose(r0, r60),
                         'roll targets must be distinct constraints')
        self.assertTrue(np.allclose(r0[:, 0], r60[:, 0]),
                        'approach axis unchanged — only the spin differs')
        # same shared constraint under pos_axis collapses to one solve —
        # converged candidates exist even when policy rejects them
        plan = self._plan(scene=Scene.tabletop(-0.075))
        self.assertTrue(plan.candidates)
        self.assertIn('solved once', ' '.join(plan.notes))
        # free j1 + full mode makes each roll a real constraint
        plan_full = self._plan(scene=Scene.tabletop(-0.075), lock_j1=False,
                               mode='full')
        rolls = {c.roll_deg for c in plan_full.candidates}
        self.assertTrue(rolls <= {0.0, 60.0})

    def test_state_key_tracks_seed(self):
        from rs_kinematics.grasp import state_key
        self.assertEqual(state_key(FOLDED), state_key(FOLDED))
        moved = np.array(FOLDED); moved[0] = D(30)
        self.assertNotEqual(state_key(FOLDED), state_key(moved))
        self.assertNotEqual(state_key(FOLDED, state_stamp=1.0),
                            state_key(FOLDED, state_stamp=2.0))

    def test_chosen_carries_explainable_score(self):
        from rs_kinematics.grasp import plan_to_dict
        plan = self._plan(scene=Scene.tabletop(-0.075), lock_j1=False)
        self.assertGreaterEqual(plan.chosen, 0)
        c = plan.candidates[plan.chosen]
        for k in ('dmax_norm', 'dsum_norm', 'path_norm', 'margin_pen',
                  'sing_pen'):
            self.assertIn(k, c.score_parts)
            self.assertGreaterEqual(c.score_parts[k], 0.0)
            self.assertLessEqual(c.score_parts[k], 1.0 + 1e-9)
        d = plan_to_dict(plan)
        self.assertIn('disclaimer', d)
        self.assertIn('state_key', d)
        self.assertEqual(d['candidates'][0]['rank'], 0)
        self.assertIn('waypoints_deg', d['candidates'][0]['route'])

    def test_visibility_unknown_without_calibration(self):
        plan = self._plan(scene=Scene.tabletop(-0.075), lock_j1=False)
        ok = [c for c in plan.candidates if c.policy_pass]
        self.assertTrue(ok)
        self.assertEqual(ok[0].visibility['status'], 'unknown')
        self.assertIn('hand-eye', ok[0].visibility['reason'])

    @staticmethod
    def _ik_cand(q, name='seed', **over):
        """A converged, limit-clean, fully-ranked candidate — individual
        fields overridden per test. `reject=''` + `dedup_of<0` keeps it
        selectable()."""
        from rs_kinematics.solve import IkCandidate
        c = IkCandidate(q=np.asarray(q, float), seed_name=name,
                        converged=True)
        c.pos_residual_m = 0.0
        c.rot_residual_rad = 0.0
        c.limits_ok = True
        c.lock_ok = True
        c.min_sv_pos = 1.0          # position block looks healthy
        c.min_sv_rot = 1.0          # rotation block looks healthy
        c.min_singular = 1.0
        c.task_sv_min = 1.0
        c.task_dim = 6
        c.task_rank = 6
        c.free_dofs = 6
        for k, v in over.items():
            setattr(c, k, v)
        return c

    def test_locked_j1_inplane_solution_is_rank_deficient(self):
        """Real-kinematics regression of the combined-rank counterexample:
        with j1 locked and the chain reaching in the base x-z plane, the
        converged pos_axis solution sits exactly on a singularity — the
        position block min sigma (~0.2 m/rad) and the rotation block
        (~1.0) each look fine, yet the combined task rank is 4 < 5 (the
        uncontrollable direction is essentially base-y translation).
        Block-only gating would have passed it; combined rank must not."""
        plan = self._plan(scene=Scene.tabletop(-0.075))
        conv = [c for c in plan.candidates if c.converged]
        self.assertTrue(conv, 'converged candidates exist')
        for c in conv:
            self.assertTrue(c.rank_deficient,
                            f'{c.seed_name} rank {c.task_rank}/'
                            f'{c.task_dim}')
            self.assertFalse(c.policy_pass)
            self.assertTrue(any('rank' in r for r in c.rejects), c.rejects)
            if c.min_sv_pos is not None and c.min_sv_rot is not None:
                self.assertGreater(c.min_sv_pos, 0.05)
                self.assertGreater(c.min_sv_rot, 0.05)
        self.assertLess(plan.chosen, 0)

    def test_combined_rank_gate_policy_wiring(self):
        """Synthetic counterexample straight from review: both block sigmas
        healthy (1.0 each), combined task rank 3 < 5 — the gate must
        reject on rank, not on the near-singular block check."""
        from unittest import mock
        from rs_kinematics import grasp as G
        from rs_kinematics.solve import IkCandidateSet
        cand = self._ik_cand(np.zeros(6), task_dim=5, task_rank=3,
                             rank_deficient=True, task_sv_min=1e-9,
                             free_dofs=5)
        s = IkCandidateSet(mode='pos_axis', target_pose=np.eye(4))
        s.candidates = [cand]
        with mock.patch.object(G, 'solve_ik_candidates',
                               lambda *a, **k: s):
            plan = G.evaluate_grasp(self.robot, np.array([0.2, 0, 0.12]),
                                    [self._spec()], FOLDED,
                                    collision_model=self.cm)
        self.assertTrue(plan.candidates)
        for c in plan.candidates:
            self.assertFalse(c.policy_pass)
            self.assertTrue(any('rank' in r for r in c.rejects), c.rejects)
            self.assertFalse(any('near-singular endpoint' in r
                                 for r in c.rejects),
                             'block check must not fire — blocks are fine')
        self.assertLess(plan.chosen, 0)

    def test_deadline_is_one_absolute_clock(self):
        """Virtual-clock regression: a 100 ms total budget must not hand
        out 240 ms of staged grants — every grant <= remaining at issue,
        total consumed work <= the deadline, then `incomplete`."""
        from unittest import mock
        from rs_kinematics import grasp as G
        from rs_kinematics.solve import IkCandidateSet
        clock = {'t': 0.0}
        grants = []

        def fake_solve(*a, **kw):
            grants.append((clock['t'], kw['max_time_s']))
            clock['t'] += min(kw['max_time_s'], 0.06)  # burns its grant
            return IkCandidateSet(mode='pos_axis',
                                  target_pose=np.eye(4))

        with mock.patch.object(G, 'solve_ik_candidates', fake_solve), \
                mock.patch.object(G.time, 'monotonic',
                                  lambda: clock['t']):
            plan = G.evaluate_grasp(self.robot, np.array([0.2, 0, 0.12]),
                                    [self._spec()], FOLDED,
                                    collision_model=self.cm,
                                    max_time_s=0.1)
        for t_issued, g in grants:
            self.assertLessEqual(g, 0.1 - t_issued + 1e-9,
                                 f'grant {g}s issued with {0.1 - t_issued}s '
                                 'left — deadline extended')
        self.assertLessEqual(clock['t'], 0.1 + 1e-9,
                             'total work exceeded the single deadline')
        self.assertTrue(plan.incomplete)
        self.assertIn('incomplete', ' '.join(plan.notes))

    def test_colliding_nearest_pregrasp_loses_to_alternative(self):
        """Combination regression: the nearest pregrasp's route collides,
        so a farther pregrasp must still be evaluated and win — provenance
        records which pre/view solutions produced each result."""
        from unittest import mock
        from rs_kinematics import grasp as G
        from rs_kinematics.path import PathCheckResult, PathViolation
        from rs_kinematics.solve import IkCandidateSet
        q_near = np.radians([0, 10, 10, -10, 0, 0])
        q_far = np.radians([0, 30, 40, -40, 20, 10])
        q_view = np.radians([0, 25, 30, -25, 15, 5])
        pre = IkCandidateSet(mode='full', target_pose=np.eye(4))
        pre.candidates = [self._ik_cand(q_near, 'seed'),
                          self._ik_cand(q_far, 'extra:far')]
        view = IkCandidateSet(mode='full', target_pose=np.eye(4))
        view.candidates = [self._ik_cand(q_view)]
        sets = iter((pre, view))

        def fake_route(robot, waypoints, **kw):
            r = G.RouteCheck(status='partial', coverage='partial',
                             path_len_rad=1.0, min_sv_along=0.5,
                             min_rank_along=6, task_dim=6,
                             min_margin_norm=0.8)
            if len(waypoints) > 2 and np.allclose(waypoints[1], q_near):
                r.status = 'fail'
                r.segments = (PathCheckResult(
                    status='fail',
                    violations=[PathViolation(
                        0.4, 0.5, [], 'self_collision', 'stub')]),)
            return r

        with mock.patch.object(G, 'solve_ik_candidates',
                               lambda *a, **k: next(sets)), \
                mock.patch.object(G, 'check_route', fake_route):
            plan = G.evaluate_grasp(self.robot, np.array([0.2, 0, 0.12]),
                                    [self._spec()], FOLDED,
                                    lock_j1=False, mode='full',
                                    collision_model=self.cm)
        self.assertEqual(plan.combos_total, 2)
        self.assertEqual(plan.combos_evaluated, 2)
        self.assertGreaterEqual(plan.chosen, 0)
        c = plan.candidates[plan.chosen]
        self.assertTrue(np.allclose(c.pre_q, q_far),
                        'the farther pregrasp must win when the nearer '
                        'one collides')
        self.assertEqual(c.pre_seed_name, 'extra:far')
        loser = [x for x in plan.candidates
                 if x is not c and x.pre_q is not None
                 and np.allclose(x.pre_q, q_near)]
        self.assertTrue(loser and not loser[0].policy_pass)

    def test_check_route_honours_deadline_per_sample(self):
        """Virtual-clock regression: a 20 ms route budget must not run 180
        ms of conditioning samples — the SAME deadline gates every sample
        and every new segment; once spent, nothing new starts."""
        from unittest import mock
        from rs_kinematics import grasp as G
        clock = {'t': 0.0}
        calls = {'sv': 0, 'path': 0}

        def fake_sv(*a, **k):
            calls['sv'] += 1
            clock['t'] += 0.01                # each sample costs 10 ms
            return 0.5, 6

        def fake_path(*a, **k):
            calls['path'] += 1
            clock['t'] += 0.05
            from rs_kinematics.path import PathCheckResult
            return PathCheckResult(status='partial', checked_points=3)

        qs = [np.zeros(6), np.ones(6), np.ones(6) * 2]
        import types
        tgt = types.SimpleNamespace(mode='pos_axis')
        with mock.patch.object(G, '_task_sv_rank', fake_sv), \
                mock.patch.object(G, 'check_path', fake_path), \
                mock.patch.object(G.time, 'monotonic',
                                  lambda: clock['t']):
            r = G.check_route(self.robot, qs, scene=Scene(),
                              collision_model=self.cm, budget_s=0.02,
                              n_samples=9,
                              segment_targets=[tgt, tgt])
        self.assertLessEqual(calls['sv'], 3,
                             'sampling must stop at the deadline, not '
                             'finish all 18 samples')
        self.assertEqual(calls['path'], 0,
                         'an over-budget segment must not let the next '
                         'one start a path check')
        self.assertEqual(r.coverage, 'timeout')
        self.assertLessEqual(clock['t'], 0.03,
                             'total work bounded by the deadline')

    def test_fk_generated_target_converges_with_locked_j1(self):
        """lock_j1 + full is underactuated, not 'never converges': an
        FK-generated target on the reachable submanifold converges with
        joint1 pinned to the seed."""
        from rs_kinematics.solve import solve_ik_candidates
        q_reach = np.array(FOLDED, dtype=float)
        q_reach[1:] = np.radians([30.0, 40.0, -35.0, 20.0, 10.0])
        tgt = PoseTarget(fk(self.robot, q_reach), BASE_FRAME, 'full')
        seed = q_reach.copy()
        seed[1:] += 0.02
        s = solve_ik_candidates(self.robot, tgt, seed, lock_j1=True,
                                extra_seeds=0)
        conv = [c for c in s.candidates if c.converged]
        self.assertTrue(conv, 'FK target must converge under lock_j1+full')
        self.assertAlmostEqual(conv[0].q[0], seed[0], places=9,
                               msg='locked joint1 stays pinned to the seed')
        self.assertTrue(conv[0].underactuated,
                        '5 free dofs vs 6-dim task is still structural')


class CliCompatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel()

    def test_solve_ik_signature_and_result(self):
        import inspect
        params = inspect.signature(solve_ik).parameters
        for name in ('robot', 'target', 'q_seed6', 'lock_j1', 'tol_pos',
                     'tol_rot', 'max_iter', 'max_time_s', 'damping',
                     'step_limit', 'extra_seeds', 'collision_check'):
            self.assertIn(name, params)
        res = solve_ik(self.robot, PoseTarget(fk(self.robot, HOME)),
                       FOLDED, extra_seeds=3)
        self.assertTrue(res.success)
        self.assertIsInstance(res.joint_names, tuple)
        self.assertIsInstance(res.unconstrained, tuple)

    def test_cli_ik_still_works(self):
        import io
        from contextlib import redirect_stdout
        from rs_kinematics import cli
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(['ik', '--xyz', '0.2,0,0.15',
                             '--mode', 'position',
                             '--seed', '0,0,0,0,0,0', '--json'])
        self.assertIn(code, (0, 2))
        out = json.loads(buf.getvalue())
        self.assertIn('success', out)
        self.assertIn('mode', out)

    def test_cli_grasp_json(self):
        import io
        from contextlib import redirect_stdout
        from rs_kinematics import cli
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(['grasp', '--point', '0.2,0,0.12',
                             '--seed', '0,0,0,0,0,0',
                             '--approach', 'top', '--table', '-0.075',
                             '--json'])
        out = json.loads(buf.getvalue())
        self.assertIn('candidates', out)
        self.assertIn('disclaimer', out)
        self.assertIn('state_key', out)
        if code == 0:
            chosen = [c for c in out['candidates'] if c['chosen']]
            self.assertTrue(chosen)
            self.assertFalse(chosen[0]['executable'])


if __name__ == '__main__':
    unittest.main()
