"""Offline tests for the J1-lead pre-position in the ordinary G flow.

``grasp_pipeline.grasp.j1_lead`` walks J1 alone to the segment's IK J1
angle at >= ``j1_vel_rad_s`` before the unchanged ``move_to_traj``, so the
slow Cartesian leg no longer drags J1 through the stick-slip band. The
return-ready path instead runs as two verified joint-space legs — fold
J2..J6 with J1 locked, then rotate J1 alone. Any failure falls back to the
plain segment. Fake controller + real RS URDF; ``_run_path`` is patched so
the J1-lead stream never needs a control thread / CAN.

Run: python -m unittest tests/test_j1_lead.py
"""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

GRASP_ROOT = Path(__file__).resolve().parents[1] / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(GRASP_ROOT))
from utils import grasp_flow  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402

from reBotArm_control_py.kinematics import (  # noqa: E402
    compute_fk,
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
    pos_rot_to_se3,
)
from reBotArm_control_py.kinematics.inverse_kinematics import (  # noqa: E402
    IKParams as TrajIKParams,
    solve_ik,
)
from reBotArm_control_py.trajectory import (  # noqa: E402
    IKParams as ClikIKParams,
    TrajPlanParams,
    plan_cartesian_geodesic_trajectory,
    track_trajectory,
)

JL = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 0.5}
JL_OFF = {"enabled": False, "min_delta_deg": 3.0, "j1_vel_rad_s": 0.5}

# Reachable tabletop pick poses (same family as test_grasp_main_stop).
READY6 = (0.21, -0.21, 0.30, 0.0, 0.7, -0.785)
PRE6 = (0.28, -0.19, 0.09, 0.0, 1.2, -0.6)
GRASP6 = (0.30, -0.20, 0.02, 0.0, 1.2, -0.6)


class FakeController:
    """Offline RebotArmEndPose stand-in: real RS URDF + real IK/CLIK planning
    for ``move_to_traj`` (so the residual-J1 test measures the true tracked
    trajectory), but no threads / CAN — joint targets are only recorded."""

    def __init__(self, q6):
        self._model = load_robot_model()
        self._data = self._model.createData()
        self._end_frame_id = get_end_effector_frame_id(self._model)
        self._n = 6
        self._ik_solver_params = TrajIKParams(
            max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
        self._traj_params = TrajPlanParams(dt=0.01)
        self._clik_params = ClikIKParams(
            max_iter=200, tolerance=1e-4, damping=1e-6, step_size=0.8)
        self._running = True
        self._smooth_stream = None
        self._q_target = np.zeros(self._n)
        self._qd_target = np.zeros(self._n)
        self._q_full = np.zeros(self._model.nq)
        self.calls: list = []
        self._traj: list[np.ndarray] = []
        self.rebotarm = mock.Mock()
        nv = self._model.nv
        self.rebotarm.get_state.side_effect = lambda request_feedback=False: (
            self._q_full.copy(), np.zeros(nv), np.zeros(nv))
        self._set_joints(q6)

    def _set_joints(self, q6):
        q6 = np.asarray(q6, dtype=np.float64).reshape(-1)[: self._n]
        self._q_full[: self._n] = q6
        self._q_target[: self._n] = q6

    def measured6(self):
        return self._q_full[: self._n].copy()

    def move_to_traj(self, x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
        self.calls.append(("move", (float(x), float(y), float(z),
                                    float(roll), float(pitch), float(yaw),
                                    float(duration))))
        if not self._running:
            return False
        q_start = pad_q_for_model(self._model, self._q_full, self._n)
        T_target = pos_rot_to_se3(np.array([x, y, z]), roll=roll, pitch=pitch, yaw=yaw)
        ik = solve_ik(self._model, self._data, self._end_frame_id, T_target,
                      q_start, self._ik_solver_params, controlled_joints=self._n)
        if not ik.success:
            return False
        q_end = pad_q_for_model(self._model, ik.q, self._n)
        T_start = compute_fk(self._model, q_start)[2]
        T_end = compute_fk(self._model, q_end)[2]
        cart = plan_cartesian_geodesic_trajectory(T_start, T_end, duration, self._traj_params)
        jt = track_trajectory(self._model, self._end_frame_id, cart.trajectory,
                              q_start, self._clik_params, null_gain=0.1)
        if not jt:
            return False
        self._traj = [pt.q[: self._n].copy() for pt in jt]
        end = self._traj[-1]
        self._q_full[: self._n] = end
        self._q_target[: self._n] = end
        return True


class FakeDriver:
    """Minimal grasp_driver: no arm group / teach lock (watchdog feedback
    gates are N/A offline), gripper calls recorded."""

    def __init__(self, log):
        self.log = log
        self._arm_group = None
        self._teach_lock = None

    def open_gripper(self):
        self.log.append(("open",))

    def release_gripper(self):
        self.log.append(("release",))

    def grasp(self):
        self.log.append(("close",))
        return True

    def rest_gripper(self):
        self.log.append(("rest",))

    def get_tcp_pose(self):
        return pose6d_to_mat4(*PRE6)


def _ik_q1(ctrl, T_goal, q_seed):
    """J1 of the IK solution — the same chain _j1_lead uses."""
    chk = grasp_flow.make_controller_ik_check(ctrl)
    q = chk(np.asarray(T_goal, dtype=np.float64), np.asarray(q_seed, dtype=np.float64))
    return None if q is None else float(np.asarray(q, dtype=np.float64)[0])


def _run_lead(ctrl, drv, T_goal, jl=JL, run_path=None, jerk=None):
    """Call _j1_lead with _run_path / clearance patched. Returns
    (result, captured_Q_or_None)."""
    captured = {}

    def fake_run_path(controller, grasp_driver, Q, wd, stop_s, label):
        captured["Q"] = np.asarray(Q, dtype=np.float64).copy()
        captured["label"] = label
        return run_path

    with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_run_path), \
            mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
            mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None):
        res = grasp_flow._j1_lead(ctrl, drv, T_goal, jl, max_joint_jerk=jerk)
    return res, captured.get("Q")


class J1LeadConfigTests(unittest.TestCase):
    def test_disabled_returns_dict(self):
        self.assertEqual(
            grasp_flow.parse_j1lead_config({"j1_lead": JL_OFF}), JL_OFF)

    def test_missing_returns_none(self):
        self.assertIsNone(grasp_flow.parse_j1lead_config({}))
        self.assertIsNone(grasp_flow.parse_j1lead_config(None))

    def test_enabled_null_raises(self):
        for key in ("min_delta_deg", "j1_vel_rad_s"):
            bad = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 0.5}
            bad[key] = None
            with self.assertRaises(ValueError):
                grasp_flow.parse_j1lead_config({"j1_lead": bad})

    def test_enabled_valid_ok(self):
        self.assertEqual(grasp_flow.parse_j1lead_config({"j1_lead": JL}), JL)

    def test_invalid_j1_jerk_scale_and_acc_cap_raises(self):
        for key in ("j1_jerk_scale", "j1_acc_cap", "fold_vel_scale"):
            for bad in (0.0, -1.0, True, "fast", float("nan"), float("inf")):
                cfg = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 1.40, key: bad}
                with self.assertRaises(ValueError, msg=f"{key}={bad!r}"):
                    grasp_flow.parse_j1lead_config({"j1_lead": cfg})
        ok_cfg = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 1.40,
                  "j1_jerk_scale": 5.0, "j1_acc_cap": 3.5, "fold_vel_scale": 1.50}
        self.assertEqual(grasp_flow.parse_j1lead_config({"j1_lead": ok_cfg}), ok_cfg)


class J1LeadUnitTests(unittest.TestCase):
    """_j1_lead decision + trajectory-shape tests on the real URDF model."""

    @classmethod
    def setUpClass(cls):
        cls.ctrl = FakeController(np.zeros(6))
        cls.drv = FakeDriver([])
        cls.T_ready = pose6d_to_mat4(*READY6)
        cls.T_pre = pose6d_to_mat4(*PRE6)
        # IK full solution seeded at zero gives a plausible arm pose; J1 is
        # then rotated +15 deg so the lead delta clears min_delta_deg.
        chk = grasp_flow.make_controller_ik_check(cls.ctrl)
        q_full = chk(cls.T_ready, np.zeros(6))
        if q_full is None:
            raise RuntimeError("IK has no solution for the ready pose")
        cls.q_full_ready = np.asarray(q_full, dtype=np.float64)
        cls.q_start = cls.q_full_ready.copy()
        cls.q_start[0] += np.radians(15.0)

    def setUp(self):
        self.ctrl = FakeController(self.q_start)
        self.drv = FakeDriver([])

    def test_disabled_is_noop(self):
        before = self.ctrl._q_target.copy()
        res, Q = _run_lead(self.ctrl, self.drv, self.T_ready, jl=JL_OFF)
        self.assertFalse(res)
        self.assertIsNone(Q, "disabled must not build/run a lead trajectory")
        np.testing.assert_array_equal(self.ctrl._q_target, before)

    def test_below_min_delta_no_lead(self):
        # J1 already at the IK goal -> dq ~ 0 < min_delta_deg.
        q1g = _ik_q1(self.ctrl, self.T_ready, self.q_start)
        self.assertIsNotNone(q1g)
        q = self.q_start.copy()
        q[0] = q1g  # measured+commanded J1 already at goal
        self.ctrl._set_joints(q)
        res, Q = _run_lead(self.ctrl, self.drv, self.T_ready, jl=JL)
        self.assertFalse(res)
        self.assertIsNone(Q)

    def test_lead_moves_only_j1_within_speed_and_reaches_goal(self):
        q1g = _ik_q1(self.ctrl, self.T_ready, self.q_start)
        self.assertIsNotNone(q1g)
        res, Q = _run_lead(self.ctrl, self.drv, self.T_ready, jl=JL)
        self.assertTrue(res, "lead should run for a >3 deg J1 delta")
        self.assertIsNotNone(Q)
        Q = np.asarray(Q, dtype=np.float64)
        self.assertEqual(Q.shape[1], 6)
        # only J1 changes: joints 1..5 hold their commanded start values.
        for j in range(1, 6):
            np.testing.assert_allclose(Q[:, j], self.q_start[j], atol=1e-9,
                                       err_msg=f"joint {j} must not move")
        # starts at the commanded J1, ends exactly at q1_goal.
        self.assertAlmostEqual(float(Q[0, 0]), float(self.q_start[0]), places=9)
        self.assertAlmostEqual(float(Q[-1, 0]), q1g, places=9)
        # J1 peak speed <= j1_vel_rad_s (samples are 10 ms).
        vj = np.max(np.abs(np.diff(Q[:, 0])) / 0.01)
        self.assertLessEqual(vj, JL["j1_vel_rad_s"] + 1e-9)
        # verify_traj accepts the generated trajectory (real motion limits).
        from utils.estop import verify_traj
        model = self.ctrl._model
        lo = np.asarray(model.lowerPositionLimit[:6], dtype=np.float64)
        hi = np.asarray(model.upperPositionLimit[:6], dtype=np.float64)
        mcfg = grasp_flow._j1lead_full_cfg()["grasp_pipeline"]["grasp"]["ik_candidates"]["motion"]
        ok, why, stats = verify_traj(
            Q, Q[0].copy(),
            max_step_rad=np.radians(float(mcfg["max_joint_step_deg"])),
            max_vel=float(mcfg["max_joint_vel"]),
            max_acc=float(mcfg["max_joint_acc"]), lo=lo, hi=hi)
        self.assertTrue(ok, f"verify_traj rejected lead: {why} {stats}")

    def test_ik_failure_falls_back(self):
        # Unreachable target -> ik_check returns None -> no lead, no run.
        T_bad = pose6d_to_mat4(5.0, 5.0, 5.0, 0.0, 0.0, 0.0)
        with mock.patch.object(grasp_flow, "_run_path") as rp, \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None):
            res = grasp_flow._j1_lead(self.ctrl, self.drv, T_bad, JL)
        self.assertFalse(res)
        rp.assert_not_called()

    def test_clearance_failure_falls_back(self):
        with mock.patch.object(grasp_flow, "_run_path") as rp, \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", return_value="table"):
            res = grasp_flow._j1_lead(self.ctrl, self.drv, self.T_ready, JL)
        self.assertFalse(res)
        rp.assert_not_called()

    def test_planner_unavailable_falls_back(self):
        with mock.patch.object(grasp_flow, "_run_path") as rp, \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=None):
            res = grasp_flow._j1_lead(self.ctrl, self.drv, self.T_ready, JL)
        self.assertFalse(res)
        rp.assert_not_called()

    def test_watchdog_abort_falls_back(self):
        # _run_path reports a leg failure reason -> _j1_lead returns False so
        # the caller still runs the original move_to_traj.
        res, Q = _run_lead(self.ctrl, self.drv, self.T_ready, jl=JL,
                           run_path="[j1-lead] 跟踪误差超限")
        self.assertFalse(res)
        self.assertIsNotNone(Q, "trajectory was built before the abort")

    def test_estop_abort_propagates(self):
        from utils.estop import EStopAbort

        def raising(*a, **k):
            raise EStopAbort("急停")

        with mock.patch.object(grasp_flow, "_run_path", side_effect=raising), \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None):
            with self.assertRaises(EStopAbort):
                grasp_flow._j1_lead(self.ctrl, self.drv, self.T_ready, JL)


class J1LeadJerkFloorTests(unittest.TestCase):
    """2026-11-23 Phase-2 T2: the global P75 jerk floor
    (robot.motion_limits.max_joint_jerk_rad_s3) lengthens the J1-lead and
    the two-segment return [ready-j1] legs — the measured +10.5 deg swing
    decelerates at ~228 deg/s^2 unfloored vs <45 deg/s^2 floored."""

    P75 = [5.6, 12.1, 7.4, 7.5, 12.2, 9.2]
    JL65 = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 0.65}
    READY_CFG = {"x": READY6[0], "y": READY6[1], "z": READY6[2],
                 "roll": READY6[3], "pitch": READY6[4], "yaw": READY6[5]}

    @classmethod
    def setUpClass(cls):
        probe = FakeController(np.zeros(6))
        chk = grasp_flow.make_controller_ik_check(probe)
        cls.T_ready = pose6d_to_mat4(*READY6)
        q = chk(cls.T_ready, np.zeros(6))
        if q is None:
            raise RuntimeError("IK has no solution for the ready pose")
        cls.q_ready = np.asarray(q, dtype=np.float64)
        cls.q_start = cls.q_ready.copy()
        cls.q_start[0] += np.radians(10.5)          # the measured +10.5 deg leg

    @staticmethod
    def _dur_acc(Q):
        """(duration_s, peak |d2q/dt2| on J1 in deg/s^2) of a sampled leg."""
        Q = np.asarray(Q, dtype=np.float64)
        dur = (len(Q) - 1) * 0.01
        a = np.diff(Q[:, 0], n=2) / 0.01 ** 2
        peak = math.degrees(float(np.max(np.abs(a)))) if len(a) else 0.0
        return dur, peak

    def _staged_j1_leg(self, jerk):
        """Run _move_ready_g, return the [ready-j1] leg samples."""
        captured: list = []

        def fake_run_path(controller, grasp_driver, Q, wd, stop_s, label):
            captured.append((label, np.asarray(Q, dtype=np.float64).copy()))
            return None

        ctrl = FakeController(self.q_start)
        drv = FakeDriver([])
        with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_run_path), \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None), \
                mock.patch.object(grasp_flow, "_move_ready") as mready:
            res = grasp_flow._move_ready_g(
                ctrl, drv, self.READY_CFG, self.JL65, max_joint_jerk=jerk)
        mready.assert_not_called()
        self.assertIsNone(res, "staged return should complete")
        legs = [Q for lbl, Q in captured if "ready-j1" in lbl]
        self.assertEqual(len(legs), 1, "exactly one ready-j1 leg expected")
        return legs[0]

    def test_j1_lead_floor_lengthens_and_softens(self):
        ctrl = FakeController(self.q_start)
        res0, Q0 = _run_lead(ctrl, FakeDriver([]), self.T_ready, jl=self.JL65)
        self.assertTrue(res0)
        d0, a0 = self._dur_acc(Q0)
        self.assertAlmostEqual(d0, 0.53, delta=0.06)   # ~0.50 s legacy
        self.assertGreater(a0, 150.0)                  # unfloored ~228 deg/s^2

        ctrl = FakeController(self.q_start)
        res1, Q1 = _run_lead(ctrl, FakeDriver([]), self.T_ready,
                             jl=self.JL65, jerk=self.P75)
        self.assertTrue(res1)
        d1, a1 = self._dur_acc(Q1)
        self.assertAlmostEqual(d1, 1.25, delta=0.06)   # jerk-floor duration
        self.assertLess(a1, 45.0)                      # soft-brake target
        dq = abs(float(Q1[-1, 0] - Q1[0, 0]))
        self.assertLessEqual(60.0 * dq / (d1 ** 3), 5.6 + 1e-9)
        # J1 still reaches the IK goal; other joints untouched.
        self.assertAlmostEqual(float(Q1[-1, 0]), float(Q0[-1, 0]), places=9)
        np.testing.assert_allclose(
            Q1[:, 1:], np.broadcast_to(self.q_start[1:], Q1[:, 1:].shape),
            atol=1e-9)

    def test_j1_lead_none_jerk_is_legacy(self):
        ctrl = FakeController(self.q_start)
        res, Q = _run_lead(ctrl, FakeDriver([]), self.T_ready,
                           jl=self.JL65, jerk=None)
        self.assertTrue(res)
        d, _ = self._dur_acc(Q)
        self.assertAlmostEqual(d, 0.53, delta=0.06)

    def test_ready_j1_leg_floor_lengthens_and_softens(self):
        Q0 = self._staged_j1_leg(None)
        d0, a0 = self._dur_acc(Q0)
        self.assertAlmostEqual(d0, 0.53, delta=0.06)
        self.assertGreater(a0, 150.0)

        Q1 = self._staged_j1_leg(self.P75)
        d1, a1 = self._dur_acc(Q1)
        self.assertAlmostEqual(d1, 1.25, delta=0.06)
        self.assertLess(a1, 45.0)
        dq = abs(float(Q1[-1, 0] - Q1[0, 0]))
        self.assertLessEqual(60.0 * dq / (d1 ** 3), 5.6 + 1e-9)


class J1LeadResidualTests(unittest.TestCase):
    """After a successful lead, the following move_to_traj keeps J1 ~still."""

    @classmethod
    def setUpClass(cls):
        probe = FakeController(np.zeros(6))
        chk = grasp_flow.make_controller_ik_check(probe)
        q = chk(pose6d_to_mat4(*READY6), np.zeros(6))
        if q is None:
            raise RuntimeError("IK has no solution for the ready pose")
        cls.q_ready = np.asarray(q, dtype=np.float64)
        cls.q_start = cls.q_ready.copy()
        cls.q_start[0] += np.radians(15.0)

    def test_move_to_traj_j1_residual_under_1deg(self):
        ctrl = FakeController(self.q_start)
        drv = FakeDriver([])
        T_goal = pose6d_to_mat4(*READY6)
        res, Q = _run_lead(ctrl, drv, T_goal, jl=JL)
        self.assertTrue(res)
        self.assertIsNotNone(Q)
        q1g = float(Q[-1, 0])
        # Simulate the post-lead settled state: J1 at goal, others held.
        q_post = self.q_start.copy()
        q_post[0] = q1g
        ctrl._set_joints(q_post)
        # The real move_to_traj (IK + CLIK track) to the same goal pose.
        ok = ctrl.move_to_traj(*READY6, duration=3.0)
        self.assertTrue(ok, "move_to_traj IK/track failed")
        self.assertTrue(ctrl._traj)
        traj = np.asarray(ctrl._traj, dtype=np.float64)
        j1_range_deg = float(np.degrees(np.max(traj[:, 0]) - np.min(traj[:, 0])))
        self.assertLess(j1_range_deg, 1.0,
                        f"residual J1 excursion {j1_range_deg:.3f} deg >= 1 deg")


class J1LeadMoveReadyTests(unittest.TestCase):
    """_move_ready_g: with j1_lead enabled the return runs as two verified
    joint-space legs (fold J2..J6 with J1 locked, then rotate J1 alone) —
    any failure falls back to the shared Cartesian _move_ready, which is
    itself never modified."""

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
        cls.q_start[0] += np.radians(15.0)   # >3 deg J1 delta -> staged path
        cls.q_start[1] += np.radians(10.0)   # J2 offset -> leg 1 has work

    def setUp(self):
        self.ctrl = FakeController(self.q_start)
        self.drv = FakeDriver([])
        self.ready_cfg = dict(zip(
            ("x", "y", "z", "roll", "pitch", "yaw", "duration"), READY6 + (3.0,)))

    def _run_staged(self, clearances=(None, None), run_results=(None, None)):
        """Drive _move_ready_g with all external leg machinery faked.
        Returns (run_Qs, clearance_calls, mr_mock, es_mock)."""
        captured = {"Q": [], "labels": [], "clr": []}
        # _make_watchdog reads lo/hi/latched off the estop — a plain Mock
        # auto-fabricates them; give them real values instead.
        es = mock.Mock()
        es.lo = None
        es.hi = None
        es.latched = False

        def fake_run_path(controller, grasp_driver, Q, wd, stop_s, label):
            captured["Q"].append(np.asarray(Q, dtype=np.float64).copy())
            captured["labels"].append(label)
            return run_results[min(len(captured["Q"]) - 1,
                                   len(run_results) - 1)]

        clr_iter = iter(clearances)

        def fake_clearance(planner, qa, qb):
            captured["clr"].append((np.asarray(qa).copy(),
                                    np.asarray(qb).copy()))
            return next(clr_iter, None)

        with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_run_path), \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", side_effect=fake_clearance), \
                mock.patch.object(grasp_flow, "_estop_get", return_value=es), \
                mock.patch.object(grasp_flow, "_move_ready", return_value=None) as mr:
            grasp_flow._move_ready_g(self.ctrl, self.drv, self.ready_cfg, JL)
        return captured, mr, es

    def test_disabled_delegates_to_move_ready(self):
        with mock.patch.object(grasp_flow, "_move_ready", return_value=None) as mr, \
                mock.patch.object(grasp_flow, "_run_path") as rp:
            grasp_flow._move_ready_g(self.ctrl, self.drv, self.ready_cfg, JL_OFF)
        rp.assert_not_called()
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_two_leg_order_and_j1_isolation(self):
        captured, mr, _es = self._run_staged()
        self.assertEqual(len(captured["Q"]), 2, "expect leg1 fold + leg2 J1")
        mr.assert_not_called()
        self.assertEqual(captured["labels"], ["[ready-fold]", "[ready-j1]"])
        q1_fold, q2_home = captured["Q"]
        qa = self.q_start
        # IK is seeded with the measured state — recompute the same goal the
        # staged path solved (different seeds give ~0.01 deg variations).
        q_goal = grasp_flow.make_controller_ik_check(self.ctrl)(
            self.T_ready, self.q_start)
        q_goal = np.asarray(q_goal, dtype=np.float64)
        # leg1: J1 held at qa[0] everywhere, J2..J6 fold to q_goal[1:].
        np.testing.assert_allclose(q1_fold[:, 0], qa[0], atol=1e-12)
        np.testing.assert_allclose(q1_fold[0], qa, atol=1e-9)
        np.testing.assert_allclose(q1_fold[-1, 1:], q_goal[1:], atol=1e-9)
        # leg2: only J1 moves, ends at q_goal[0], peak <= j1_vel_rad_s.
        self.assertAlmostEqual(float(q2_home[0, 0]), float(qa[0]), places=9)
        self.assertAlmostEqual(float(q2_home[-1, 0]), float(q_goal[0]), places=9)
        for j in range(1, 6):
            np.testing.assert_allclose(q2_home[:, j], q_goal[j], atol=1e-9)
        vj = float(np.max(np.abs(np.diff(q2_home[:, 0])) / 0.01))
        self.assertLessEqual(vj, JL["j1_vel_rad_s"] + 1e-9)
        # clearance checked both legs: qa->fold, then fold->home.
        self.assertEqual(len(captured["clr"]), 2)
        np.testing.assert_allclose(captured["clr"][0][0], qa, atol=1e-9)
        np.testing.assert_allclose(captured["clr"][0][1][1:], q_goal[1:], atol=1e-9)
        np.testing.assert_allclose(captured["clr"][1][1][0], q_goal[0], atol=1e-9)

    def test_staged_mark_rest_on_success(self):
        _captured, mr, es = self._run_staged()
        mr.assert_not_called()
        es.mark_rest.assert_called_once()
        np.testing.assert_allclose(es.mark_rest.call_args[0][0],
                                   self.ctrl._q_target, atol=1e-9)

    def test_staged_leg1_clearance_fail_falls_back(self):
        captured, mr, _es = self._run_staged(clearances=("table", None))
        self.assertEqual(len(captured["Q"]), 0, "leg1 must not run")
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_leg2_clearance_fail_falls_back(self):
        captured, mr, _es = self._run_staged(clearances=(None, "table"))
        self.assertEqual(len(captured["Q"]), 1, "leg1 ran before leg2 failed")
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_leg1_abort_falls_back(self):
        captured, mr, _es = self._run_staged(run_results=("watchdog",))
        self.assertEqual(len(captured["Q"]), 1)
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_leg2_abort_falls_back(self):
        captured, mr, _es = self._run_staged(run_results=(None, "watchdog"))
        self.assertEqual(len(captured["Q"]), 2)
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_verify_traj_fail_falls_back(self):
        with mock.patch("utils.estop.verify_traj",
                        return_value=(False, "bad", {})), \
                mock.patch.object(grasp_flow, "_run_path") as rp, \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None), \
                mock.patch.object(grasp_flow, "_move_ready", return_value=None) as mr:
            grasp_flow._move_ready_g(self.ctrl, self.drv, self.ready_cfg, JL)
        rp.assert_not_called()
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_planner_unavailable_falls_back(self):
        with mock.patch.object(grasp_flow, "_run_path") as rp, \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=None), \
                mock.patch.object(grasp_flow, "_move_ready", return_value=None) as mr:
            grasp_flow._move_ready_g(self.ctrl, self.drv, self.ready_cfg, JL)
        rp.assert_not_called()
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_ik_unavailable_falls_back(self):
        with mock.patch.object(grasp_flow, "make_controller_ik_check",
                               return_value=lambda *a: None), \
                mock.patch.object(grasp_flow, "_run_path") as rp, \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_move_ready", return_value=None) as mr:
            grasp_flow._move_ready_g(self.ctrl, self.drv, self.ready_cfg, JL)
        rp.assert_not_called()
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_below_min_delta_falls_back(self):
        ctrl = FakeController(self.q_ready)   # J1 already at goal
        with mock.patch.object(grasp_flow, "_run_path") as rp, \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_move_ready", return_value=None) as mr:
            grasp_flow._move_ready_g(ctrl, self.drv, self.ready_cfg, JL)
        rp.assert_not_called()
        mr.assert_called_once_with(ctrl, self.ready_cfg)

    def test_staged_exception_falls_back(self):
        with mock.patch.object(grasp_flow, "_read_arm_joint_positions",
                               side_effect=RuntimeError("x")), \
                mock.patch.object(grasp_flow, "_move_ready", return_value=None) as mr:
            grasp_flow._move_ready_g(self.ctrl, self.drv, self.ready_cfg, JL)
        mr.assert_called_once_with(self.ctrl, self.ready_cfg)

    def test_staged_estop_propagates(self):
        from utils.estop import EStopAbort

        def raising(*a, **k):
            raise EStopAbort("急停")

        with mock.patch.object(grasp_flow, "_run_path", side_effect=raising), \
                mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None), \
                mock.patch.object(grasp_flow, "_move_ready", return_value=None) as mr:
            with self.assertRaises(EStopAbort):
                grasp_flow._move_ready_g(self.ctrl, self.drv, self.ready_cfg, JL)
        mr.assert_not_called()

    def test_staged_small_j1_direct_joint_fold_and_legacy_compat(self):
        from utils import estop as _estop_mod

        q_small_j1 = self.q_ready.copy()
        q_small_j1[0] += np.radians(1.5)   # |ΔJ1| < 3.0 deg
        q_small_j1[1] += np.radians(40.0)  # large J2 fold
        q_goal = np.asarray(
            grasp_flow.make_controller_ik_check(self.ctrl)(
                self.T_ready, q_small_j1),
            dtype=np.float64,
        )

        # 1) Default / explicit False keeps legacy fallback to _move_ready.
        for extra in ({}, {"joint_fold_when_small_j1": False}):
            ctrl_off = FakeController(q_small_j1)
            jl_off = {**JL, **extra}
            with mock.patch.object(grasp_flow, "_run_path") as rp, \
                    mock.patch.object(grasp_flow, "_exit_clearance_planner",
                                      return_value=object()), \
                    mock.patch.object(grasp_flow, "_move_ready",
                                      return_value=None) as mr:
                grasp_flow._move_ready_g(ctrl_off, self.drv, self.ready_cfg, jl_off)
            rp.assert_not_called()
            mr.assert_called_once_with(ctrl_off, self.ready_cfg)

        # 2) Enabled: single direct joint leg -> verify_traj + clearance + mark_rest.
        ctrl_on = FakeController(q_small_j1)
        jl_on = {**JL, "fold_vel_scale": 1.50, "joint_fold_when_small_j1": True}
        captured_Q = []
        captured_labels = []
        es = mock.Mock()
        es.lo = None
        es.hi = None
        es.latched = False

        def fake_rp(controller, grasp_driver, Q, wd, stop_s, label):
            captured_Q.append(np.asarray(Q, dtype=np.float64).copy())
            captured_labels.append(label)
            return None

        with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_rp), \
                mock.patch("utils.estop.verify_traj",
                           wraps=_estop_mod.verify_traj) as vt, \
                mock.patch.object(grasp_flow, "_exit_clearance_planner",
                                  return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance",
                                  return_value=None) as clr, \
                mock.patch.object(grasp_flow, "_estop_get", return_value=es), \
                mock.patch.object(grasp_flow, "_move_ready",
                                  return_value=None) as mr:
            grasp_flow._move_ready_g(ctrl_on, self.drv, self.ready_cfg, jl_on)

        mr.assert_not_called()
        self.assertEqual(captured_labels, ["[ready-direct-joint]"])
        self.assertEqual(len(captured_Q), 1)
        np.testing.assert_allclose(captured_Q[0][0], q_small_j1, atol=1e-9)
        np.testing.assert_allclose(captured_Q[0][-1], q_goal, atol=1e-9)
        vt.assert_called_once()
        clr.assert_called_once()
        es.mark_rest.assert_called_once()

        # 3) Startup validator rejects non-bool joint_fold_when_small_j1 fail-closed.
        for bad in ("true", 1, 0, 1.0, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    grasp_flow.parse_j1lead_config({
                        "j1_lead": {**JL, "joint_fold_when_small_j1": bad}
                    })
        parsed = grasp_flow.parse_j1lead_config({
            "j1_lead": {**JL, "joint_fold_when_small_j1": True}
        })
        self.assertIs(parsed["joint_fold_when_small_j1"], True)


class J1LeadReobserveTests(unittest.TestCase):
    """_reobserve runs _j1_lead before the observe move_to_traj when
    j1lead is enabled; a skipped/failed lead leaves the original move
    unchanged (observe_ik_failed short-circuits before cam/predict here)."""

    def setUp(self):
        self.ctrl = FakeController(np.zeros(6))
        self.drv = FakeDriver([])
        self.kw = dict(
            cam=None, model=None, grasp_driver=self.drv, yolo_opts={},
            K=np.eye(3), depth_quantile=0.75,
            obj_est=np.array([0.30, -0.15, 0.05]), cls_name="block",
            T_hand_eye=np.eye(4), cfg={},
            reobs={"cam_dist_m": 0.27, "max_reassoc_px": 80.0})

    def _call(self, jl, lead_ret=True, lead_exc=None):
        order = []

        def fake_lead(c, d, T, cfg, **kw):
            order.append("lead")
            if lead_exc is not None:
                raise lead_exc
            return lead_ret

        def fake_move(*a, **k):
            order.append("move")
            return False

        self.ctrl.move_to_traj = fake_move
        with mock.patch.object(grasp_flow, "_j1_lead", side_effect=fake_lead) as lead:
            rec = grasp_flow._reobserve(self.ctrl, j1lead=jl, **self.kw)
        return rec, order, lead

    def test_reobserve_lead_runs_before_move(self):
        rec, order, lead = self._call(JL)
        lead.assert_called_once()
        self.assertEqual(order, ["lead", "move"])
        self.assertEqual(rec["reason"], "observe_ik_failed")

    def test_reobserve_disabled_no_lead(self):
        for jl in (None, JL_OFF):
            _rec, order, lead = self._call(jl)
            lead.assert_not_called()
            self.assertEqual(order, ["move"])

    def test_reobserve_lead_skip_still_moves(self):
        _rec, order, _lead = self._call(JL, lead_ret=False)
        self.assertEqual(order, ["lead", "move"])

    def test_reobserve_estop_propagates(self):
        from utils.estop import EStopAbort
        with self.assertRaises(EStopAbort):
            self._call(JL, lead_exc=EStopAbort("急停"))


class J1LeadExecuteGraspSequenceTests(unittest.TestCase):
    """enabled:false -> the G-flow call sequence is identical to no-lead."""

    def _run(self, j1lead):
        # Simple modeless fake: _execute_grasp guards on _model so motion
        # planning is skipped; move_to_traj only logs. j1lead must be a
        # no-op here either way.
        import types
        ctrl = types.SimpleNamespace(
            calls=[], _send_thread=None, _q_target=np.zeros(6),
            rebotarm=mock.Mock(),
        )
        q = np.zeros(7)
        ctrl.rebotarm.get_state.return_value = (q, np.zeros(7), np.zeros(7))

        def move(x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
            ctrl.calls.append(("move", (x, y, z, roll, pitch, yaw)))
            return True
        ctrl.move_to_traj = move
        drv = FakeDriver(ctrl.calls)
        with mock.patch.object(grasp_flow, "_wait_motion"):
            grasp_flow._execute_grasp(
                ctrl, drv, (0.30, -0.20, 0.02, 0.0, 1.2, -0.6),
                (0.28, -0.19, 0.09, 0.0, 1.2, -0.6),
                {"x": 0.21, "y": -0.21, "z": 0.3, "roll": 0.0, "pitch": 0.7,
                 "yaw": -0.785, "duration": 3.0},
                dry_run=False, j1lead=j1lead)
        return ctrl.calls

    def test_disabled_sequence_matches_baseline(self):
        base = self._run(None)
        off = self._run(JL_OFF)
        self.assertEqual([c[0] for c in base], [c[0] for c in off])
        self.assertEqual(base, off)

    def _run_pregrasp(self, lead_ret):
        """_execute_grasp up to the pregrasp move_to_traj (which we fail)
        while counting plan_safe_duration calls. FakeController carries the
        real model so the _model/_running gate opens."""
        ctrl = FakeController(np.zeros(6))
        ctrl.move_to_traj = lambda *a, **k: False   # stop after pregrasp leg
        drv = FakeDriver([])
        plan_calls = []

        def fake_plan(ik, q, Ts, Tg, nominal_s, max_joint_vel):
            plan_calls.append(1)
            return 2.0, {}

        with mock.patch.object(grasp_flow, "plan_safe_duration",
                               side_effect=fake_plan), \
                mock.patch.object(grasp_flow, "_j1_lead",
                                  return_value=lead_ret):
            grasp_flow._execute_grasp(
                ctrl, drv, (0.30, -0.20, 0.02, 0.0, 1.2, -0.6),
                (0.28, -0.19, 0.09, 0.0, 1.2, -0.6),
                {"x": 0.21, "y": -0.21, "z": 0.3, "roll": 0.0, "pitch": 0.7,
                 "yaw": -0.785, "duration": 3.0},
                dry_run=False, j1lead=JL)
        return plan_calls

    def test_pregrasp_dur_recomputed_after_successful_lead(self):
        # lead ran -> plan_safe_duration evaluated again from the post-lead
        # start before move_to_traj(*pre6d, duration=dur_pre).
        self.assertEqual(len(self._run_pregrasp(lead_ret=True)), 2)

    def test_pregrasp_dur_not_recomputed_when_lead_skips(self):
        self.assertEqual(len(self._run_pregrasp(lead_ret=False)), 1)


class J1LeadReobservePregraspTests(unittest.TestCase):
    """reobserve -> pregrasp coordination (2026-11-19): once the G flow
    really moved to the observe pose (record.moved_to_observe), the
    following _execute_grasp skips its pregrasp _j1_lead — the observe
    lead already aligned J1 at full reach, and a second single-axis lead
    to the nearby pregrasp would first swing the TCP sideways and pull it
    back (measured ~10.5 cm out-and-back on trace 20261119-154725).
    return_ready keeps its staged two-leg return either way, and a G that
    went ready->pregrasp directly keeps the lead + dur recompute."""

    @classmethod
    def setUpClass(cls):
        probe = FakeController(np.zeros(6))
        cls.T_ready = pose6d_to_mat4(*READY6)
        chk = grasp_flow.make_controller_ik_check(probe)
        q = chk(cls.T_ready, np.zeros(6))
        if q is None:
            raise RuntimeError("IK has no solution for the ready pose")
        cls.q_ready = np.asarray(q, dtype=np.float64)
        # J1 +15 deg / J2 +10 deg off ready -> both staged return legs run.
        cls.q_start = cls.q_ready.copy()
        cls.q_start[0] += np.radians(15.0)
        cls.q_start[1] += np.radians(10.0)

    def setUp(self):
        self.ctrl = FakeController(self.q_start)
        self.drv = FakeDriver([])
        self.ready_cfg = dict(zip(
            ("x", "y", "z", "roll", "pitch", "yaw", "duration"),
            READY6 + (3.0,)))

    def _drive(self, do_reobserve):
        """The main.py G sequence offline: optional _reobserve (frame
        capture fails -> used=False but the arm DID move to the observe
        pose), then _execute_grasp with pregrasp_j1lead derived exactly
        like main.py. move_to_traj is faked so the arm state stays at
        q_start for the staged return. _j1_lead/_run_path are recording
        fakes — a _j1_lead entry means a single-axis lead ran, a
        [ready-*] label means a staged return leg ran."""
        lead_calls, move_calls = [], []
        captured = {"labels": [], "Q": []}
        es = mock.Mock()
        es.lo, es.hi, es.latched = None, None, False
        cam = mock.Mock()
        cam.get_frame.return_value = (None, None)

        def fake_lead(c, d, T, cfg, **kw):
            lead_calls.append(np.asarray(T, dtype=np.float64).copy())
            return True

        def fake_move(x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
            move_calls.append((float(x), float(y), float(z), float(roll),
                               float(pitch), float(yaw), float(duration)))
            return True
        self.ctrl.move_to_traj = fake_move

        def fake_run_path(controller, grasp_driver, Q, wd, stop_s, label):
            captured["labels"].append(label)
            captured["Q"].append(np.asarray(Q, dtype=np.float64).copy())
            return None

        rec = None
        with mock.patch.object(grasp_flow, "_j1_lead",
                               side_effect=fake_lead), \
                mock.patch.object(grasp_flow, "_wait_motion"), \
                mock.patch.object(grasp_flow, "plan_safe_duration",
                                  return_value=(2.0, {})) as plan, \
                mock.patch.object(grasp_flow, "_run_path",
                                  side_effect=fake_run_path), \
                mock.patch.object(grasp_flow, "_exit_clearance_planner",
                                  return_value=object()), \
                mock.patch.object(grasp_flow, "_home_leg_clearance",
                                  return_value=None), \
                mock.patch.object(grasp_flow, "_estop_get",
                                  return_value=es):
            if do_reobserve:
                rec = grasp_flow._reobserve(
                    self.ctrl, cam, None, self.drv, {}, np.eye(3), 0.75,
                    np.array([0.30, -0.15, 0.05]), "block", np.eye(4), {},
                    {"cam_dist_m": 0.27, "max_reassoc_px": 80.0},
                    j1lead=JL)
            ok = grasp_flow._execute_grasp(
                self.ctrl, self.drv, GRASP6, PRE6, self.ready_cfg,
                dry_run=False, j1lead=JL,
                # same derivation as main.py's _execute_grasp call
                pregrasp_j1lead=not bool(
                    (rec or {}).get("moved_to_observe", False)))
        return rec, ok, lead_calls, move_calls, captured, plan, es

    def test_reobserve_then_grasp_skips_pregrasp_lead(self):
        rec, ok, lead_calls, move_calls, captured, plan, es = \
            self._drive(do_reobserve=True)
        # _reobserve: observe lead ran, arm went to the observe pose even
        # though the second frame capture failed (used=False).
        self.assertTrue(rec.get("moved_to_observe"))
        self.assertFalse(rec["used"])
        self.assertEqual(rec["reason"], "frame_capture_failed")
        self.assertTrue(grasp_flow._reobserve_public(rec)["moved_to_observe"])
        # exactly ONE lead in the whole sequence: the observe leg's.
        self.assertEqual(len(lead_calls), 1,
                         "pregrasp _j1_lead must be skipped after reobserve")
        np.testing.assert_allclose(
            lead_calls[0], pose6d_to_mat4(*rec["observe6d"]), atol=1e-9)
        # the pregrasp leg went straight through move_to_traj with the
        # first (un-recomputed) duration.
        np.testing.assert_allclose(
            [m[:6] for m in move_calls],
            [tuple(rec["observe6d"]), PRE6, GRASP6], atol=1e-9)
        self.assertEqual(move_calls[1][6], 2.0)
        self.assertTrue(ok)
        # plan_safe_duration: _pre_dur once (no post-lead recompute) +
        # _attempt_close once.
        self.assertEqual(plan.call_count, 2)
        # return_ready still ran the staged two-leg return + marked rest.
        self.assertEqual(captured["labels"], ["[ready-fold]", "[ready-j1]"])
        es.mark_rest.assert_called_once()

    def test_no_reobserve_pregrasp_and_return_leads_run(self):
        _rec, ok, lead_calls, move_calls, captured, plan, _es = \
            self._drive(do_reobserve=False)
        self.assertTrue(ok)
        # ready -> pregrasp directly: the pregrasp _j1_lead fires with the
        # pregrasp IK target, then dur_pre is recomputed.
        self.assertEqual(len(lead_calls), 1)
        np.testing.assert_allclose(
            lead_calls[0], pose6d_to_mat4(*PRE6), atol=1e-9)
        np.testing.assert_allclose(
            [m[:6] for m in move_calls], [PRE6, GRASP6], atol=1e-9)
        self.assertEqual(plan.call_count, 3,
                         "_pre_dur initial + post-lead recompute + close")
        self.assertEqual(captured["labels"], ["[ready-fold]", "[ready-j1]"])

    def test_observe_ik_failure_leaves_flag_unset(self):
        # observe move_to_traj fails -> the arm never left ready -> no
        # moved_to_observe -> the caller keeps the pregrasp lead.
        self.ctrl.move_to_traj = lambda *a, **k: False
        with mock.patch.object(grasp_flow, "_j1_lead", return_value=True), \
                mock.patch.object(grasp_flow, "_wait_motion"):
            rec = grasp_flow._reobserve(
                self.ctrl, mock.Mock(), None, self.drv, {}, np.eye(3), 0.75,
                np.array([0.30, -0.15, 0.05]), "block", np.eye(4), {},
                {"cam_dist_m": 0.27, "max_reassoc_px": 80.0}, j1lead=JL)
        self.assertEqual(rec["reason"], "observe_ik_failed")
        self.assertFalse(rec.get("moved_to_observe", False),
                         "arm never left ready -> pregrasp lead must stay")


class J1LeadPtpSuppressionTests(unittest.TestCase):
    """2026-11-22 --side task book T5 (P5): under a joint-space PTP leg the
    single-axis _j1_lead is redundant — the 6-axis min-jerk owns the J1
    swing and the extra lead + hard brake was the measured pre-PTP jolt.
    The lead only re-enters in the incumbent order when the Cartesian
    fallback actually takes over."""

    def setUp(self):
        self.ctrl = FakeController(np.zeros(6))
        self.drv = FakeDriver([])
        self.cam = mock.Mock()
        self.cam.get_frame.return_value = (None, None)
        self.kw = dict(
            cam=self.cam, model=None, grasp_driver=self.drv, yolo_opts={},
            K=np.eye(3), depth_quantile=0.75,
            obj_est=np.array([0.30, -0.15, 0.05]), cls_name="block",
            T_hand_eye=np.eye(4), cfg={},
            reobs={"cam_dist_m": 0.27, "max_reassoc_px": 80.0})
        self.ready_cfg = dict(zip(
            ("x", "y", "z", "roll", "pitch", "yaw", "duration"),
            READY6 + (3.0,)))

    def test_observe_ptp_success_skips_lead(self):
        with mock.patch.object(grasp_flow, "_j1_lead") as lead, \
                mock.patch.object(grasp_flow, "_pregrasp_ptp",
                                  return_value=True) as ptp:
            rec = grasp_flow._reobserve(
                self.ctrl, j1lead=JL, observe_joint_ptp=True, **self.kw)
        lead.assert_not_called()
        ptp.assert_called_once()
        self.assertTrue(rec["moved_to_observe"])
        self.assertEqual(rec["reason"], "frame_capture_failed")

    def test_observe_ptp_fallback_restores_lead(self):
        order = []

        def fake_lead(c, d, T, cfg, **kw):
            order.append("lead")
            return True

        def fake_move(*a, **k):
            order.append("move")
            return False

        self.ctrl.move_to_traj = fake_move
        with mock.patch.object(grasp_flow, "_j1_lead", side_effect=fake_lead), \
                mock.patch.object(grasp_flow, "_pregrasp_ptp",
                                  return_value=False):
            rec = grasp_flow._reobserve(
                self.ctrl, j1lead=JL, observe_joint_ptp=True, **self.kw)
        self.assertEqual(order, ["lead", "move"],
                         "PTP fallback must restore lead-then-move order")
        self.assertEqual(rec["reason"], "observe_ik_failed")
        self.assertTrue(rec["moved_to_observe"])

    def test_pregrasp_ptp_success_skips_lead(self):
        self.ctrl.move_to_traj = lambda *a, **k: False  # fast descend exit
        with mock.patch.object(grasp_flow, "_j1_lead") as lead, \
                mock.patch.object(grasp_flow, "_pregrasp_ptp",
                                  return_value=True) as ptp, \
                mock.patch.object(grasp_flow, "plan_safe_duration",
                                  return_value=(2.0, {})), \
                mock.patch.object(grasp_flow, "_wait_motion"):
            grasp_flow._execute_grasp(
                self.ctrl, self.drv, GRASP6, PRE6, self.ready_cfg,
                dry_run=False, j1lead=JL,
                pregrasp_j1lead=True, pregrasp_joint_ptp=True)
        lead.assert_not_called()
        ptp.assert_called_once()

    def test_pregrasp_ptp_fallback_restores_lead(self):
        order = []

        def fake_lead(c, d, T, cfg, **kw):
            order.append("lead")
            return True

        def fake_move(*a, **k):
            order.append("move")
            return False

        self.ctrl.move_to_traj = fake_move
        with mock.patch.object(grasp_flow, "_j1_lead", side_effect=fake_lead), \
                mock.patch.object(grasp_flow, "_pregrasp_ptp",
                                  return_value=False), \
                mock.patch.object(grasp_flow, "plan_safe_duration",
                                  return_value=(2.0, {})):
            grasp_flow._execute_grasp(
                self.ctrl, self.drv, GRASP6, PRE6, self.ready_cfg,
                dry_run=False, j1lead=JL,
                pregrasp_j1lead=True, pregrasp_joint_ptp=True)
        self.assertEqual(order[:2], ["lead", "move"],
                         "PTP fallback must restore lead-then-move order")


class StiffenMarkRestTests(unittest.TestCase):
    """2026-11-22 task book T6 (P5): after a Free-J1 manual push + stiffen,
    the e-stop retrace anchor must move to the freshly commanded config —
    not the stale ready captured before the push."""

    def _call(self, ctrl, drv):
        import utils.teach_flow as tf
        ready_cfg = {"x": 0.21, "y": -0.21, "z": 0.3,
                     "roll": 0.0, "pitch": 0.7, "yaw": -0.785}
        cfg = {"grasp_pipeline": {"workspace": {"end_margin_deg": 5.0}}}
        es = mock.Mock()
        with mock.patch.object(tf, "_estop_get", return_value=es):
            res = tf._stiffen_j1_and_update_ready(
                None, ctrl, drv, cfg, ready_cfg, None, log=lambda s: None)
        return res, es

    def test_mark_rest_called_after_stiffen(self):
        ctrl = FakeController(np.zeros(6))
        drv = FakeDriver([])
        drv._model = load_robot_model()
        (_override, ok), es = self._call(ctrl, drv)
        self.assertTrue(ok)
        es.mark_rest.assert_called_once()
        np.testing.assert_allclose(es.mark_rest.call_args[0][0],
                                   ctrl._q_target)

    def test_mark_rest_skipped_while_send_thread_alive(self):
        ctrl = FakeController(np.zeros(6))
        drv = FakeDriver([])
        drv._model = load_robot_model()
        th = mock.Mock()
        th.is_alive.return_value = True
        ctrl._send_thread = th
        (_override, ok), es = self._call(ctrl, drv)
        self.assertTrue(ok)
        es.mark_rest.assert_not_called()

    def test_mark_rest_noop_without_estop(self):
        import utils.teach_flow as tf
        ctrl = FakeController(np.zeros(6))
        drv = FakeDriver([])
        drv._model = load_robot_model()
        ready_cfg = {"x": 0.21, "y": -0.21, "z": 0.3,
                     "roll": 0.0, "pitch": 0.7, "yaw": -0.785}
        cfg = {"grasp_pipeline": {"workspace": {"end_margin_deg": 5.0}}}
        with mock.patch.object(tf, "_estop_get", return_value=None):
            _override, ok = tf._stiffen_j1_and_update_ready(
                None, ctrl, drv, cfg, ready_cfg, None, log=lambda s: None)
        self.assertTrue(ok)


class J1LeadSpeedScaleTests(unittest.TestCase):
    """2026-11-26: verify j1_vel_rad_s=0.95 + j1_jerk_scale=3.5 + j1_acc_cap=2.5
    speeds up J1 moves while respecting velocity and acceleration caps, and
    keeps legacy behavior unchanged when omitted."""

    P75 = [5.6, 12.1, 7.4, 7.5, 12.2, 9.2]

    def test_j1_jerk_scale_and_acc_cap_speed_up_10deg(self):
        ctrl = FakeController(np.zeros(6))
        chk = grasp_flow.make_controller_ik_check(ctrl)
        q_ready = np.asarray(chk(pose6d_to_mat4(*READY6), np.zeros(6)), dtype=np.float64)
        q_start = q_ready.copy()
        q_start[0] += np.radians(10.5)
        q1_goal = float(q_ready[0])

        jl_legacy = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 0.65}
        jl_fast = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 0.95,
                   "j1_jerk_scale": 3.5, "j1_acc_cap": 2.5}

        def _capture(jl):
            c = FakeController(q_start)
            d = FakeDriver([])
            cap = []

            def fake_rp(controller, grasp_driver, Q, wd, stop_s, label):
                cap.append(np.asarray(Q, dtype=np.float64).copy())
                return None

            with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_rp), \
                    mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                    mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None):
                ok = grasp_flow.rotate_j1_to_rad(
                    c, d, q1_goal, jl, max_joint_jerk=self.P75, label="[j1-aim]")
            self.assertTrue(ok)
            Q = cap[0]
            dur = (len(Q) - 1) * 0.01
            vj = float(np.max(np.abs(np.diff(Q[:, 0])) / 0.01))
            aj = float(np.max(np.abs(np.diff(Q[:, 0], n=2)) / 0.01 ** 2))
            return dur, vj, aj

        dur_leg, vj_leg, _ = _capture(jl_legacy)
        dur_fast, vj_fast, aj_fast = _capture(jl_fast)
        self.assertLess(dur_fast, dur_leg * 0.75,
                        f"expected >=25% speedup, got fast={dur_fast:.2f}s vs leg={dur_leg:.2f}s")
        self.assertGreater(vj_fast, vj_leg)
        self.assertLessEqual(vj_fast, 0.95 + 1e-6)
        self.assertLessEqual(aj_fast, 2.55)

    def test_j1_180_ceiling_tier_passes_verify_traj_on_40_and_60deg(self):
        ctrl = FakeController(np.zeros(6))
        chk = grasp_flow.make_controller_ik_check(ctrl)
        q_ready = np.asarray(chk(pose6d_to_mat4(*READY6), np.zeros(6)), dtype=np.float64)
        q1_goal = float(q_ready[0])
        jl_ceil = {"enabled": True, "min_delta_deg": 3.0, "j1_vel_rad_s": 1.80,
                   "j1_jerk_scale": 7.5, "j1_acc_cap": 3.9}
        for deg in (40.0, 60.0):
            q_start = q_ready.copy()
            q_start[0] += np.radians(deg)
            c = FakeController(q_start)
            d = FakeDriver([])
            cap = []

            def fake_rp(controller, grasp_driver, Q, wd, stop_s, label):
                cap.append(np.asarray(Q, dtype=np.float64).copy())
                return None

            with mock.patch.object(grasp_flow, "_run_path", side_effect=fake_rp), \
                    mock.patch.object(grasp_flow, "_exit_clearance_planner", return_value=object()), \
                    mock.patch.object(grasp_flow, "_home_leg_clearance", return_value=None):
                ok = grasp_flow.rotate_j1_to_rad(
                    c, d, q1_goal, jl_ceil, max_joint_jerk=self.P75, label="[j1-aim]")
            self.assertTrue(ok, f"{deg} deg move rejected")
            Q = cap[0]
            vj = float(np.max(np.abs(np.diff(Q[:, 0])) / 0.01))
            aj = float(np.max(np.abs(np.diff(Q[:, 0], n=2)) / 0.01 ** 2))
            self.assertGreater(vj, 1.25)
            self.assertLessEqual(vj, 1.80 + 1e-6)
            self.assertLessEqual(aj, 3.95)


if __name__ == "__main__":
    unittest.main()
