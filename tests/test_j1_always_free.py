"""Tests for J1 Always-Free compliant following, stiffen, and safe_exit pre-rotation.

Validates requirements and properties defined in .kiro/specs/j1-always-free/
Property-Based Tests (Hypothesis, >=100 iterations) + Example-Based Tests.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from hypothesis import given, settings, strategies as st

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
SDK = REPO / "reference" / "reBotArm_control_py"
for p in (str(GRASP), str(SDK)):
    if p not in sys.path:
        sys.path.insert(0, p)

from reBotArm_control_py.actuator import load_gravity_compensation_config
from reBotArm_control_py.kinematics import get_end_effector_frame_id
from reBotArm_control_py.kinematics.inverse_kinematics import IKParams
from reBotArm_control_py.kinematics.robot_model import load_robot_model
from utils.lift_path import load_lift_path
from utils.safe_exit import (
    _update_ready_cfg_for_j1,
    safe_exit,
)
from utils.teach_lock import TeachKinematics, TeachLock
from utils.transforms import rotation_matrix_to_euler_zyx

# Load main module dynamically
spec = importlib.util.spec_from_file_location("main", GRASP / "scripts" / "main.py")
main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(main)


from types import SimpleNamespace

# Helpers for TeachLock snapshots
def _snap(q, status=0, t_mos=40.0):
    return SimpleNamespace(pos=float(q), vel=0.0, torq=0.0, status_code=status, t_mos=t_mos)

def _snaps(q):
    return [_snap(v) for v in q]

# The folded rest now comes from the measured lift path (rs_lift_path.json),
# not a configurable rest_joints_deg list.
_REST_RAD, _POINTS_RAD, _HOME_RAD = load_lift_path(REPO / "config" / "rs_lift_path.json")
REST_RAD = np.asarray(_REST_RAD, dtype=np.float64)


def _safe_exit_cfg(**over):
    """cfg for safe_exit: real measured lift path + instant verified poweroff."""
    rs = {
        "still_deg": [5.0] * 6,
        "confirm_before_poweroff": False,
        "max_vel_rad_s": 1.0,
        "window_s": 0.05,
    }
    rs.update(over)
    return {"robot": {"lift_path": str(REPO / "config" / "rs_lift_path.json"),
                      "rest_settle": rs}}

def make_test_model():
    return load_robot_model()


def make_test_teach_lock(model, teach_mask=None):
    n = 6
    kin = TeachKinematics.for_arm(model, n)
    params = load_gravity_compensation_config("velocity_lock")
    mask = [True, False, False, False, False, False] if teach_mask is None else teach_mask
    return TeachLock(
        n_joints=n,
        kin=kin,
        hold_kp=np.array([50.0, 150.0, 150.0, 50.0, 50.0, 50.0], dtype=np.float64),
        hold_kd=np.array([5.0, 10.0, 10.0, 5.0, 5.0, 5.0], dtype=np.float64),
        params=params,
        teach_mask=np.asarray(mask, dtype=bool),
        joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
        joint_lo=np.asarray(model.lowerPositionLimit[:n], dtype=np.float64),
        joint_hi=np.asarray(model.upperPositionLimit[:n], dtype=np.float64),
        timeout_s=float("inf"),
        always_follow=True,
    )


class MockController:
    """Mock controller for testing transitions and trajectories."""
    def __init__(self, n=6, q_init=None, model=None):
        self._n = n
        self._running = True
        self._q_target = np.zeros(n, dtype=np.float64) if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
        self._qd_target = np.zeros(n, dtype=np.float64)
        self._model = model if model is not None else load_robot_model()
        self._data = self._model.createData()
        self._end_frame_id = get_end_effector_frame_id(self._model)
        self._ik_solver_params = IKParams()
        self.rebotarm = mock.Mock()
        self.rebotarm.get_state.side_effect = lambda *a, **k: (
            self._q_target.copy(),
            np.zeros(n),
            np.zeros(n),
        )
        self.disabled_called = False
        self.ended = False
        self.calls = []

    def get_joint_positions(self):
        return self._q_target.copy()

    def move_to_traj(self, *args, **kwargs):
        self.calls.append(("move_to_traj", args, kwargs))
        return True

    def end(self):
        self.ended = True
        self.calls.append(("end",))

    def disable(self):
        self.disabled_called = True


class MockGraspDriver:
    """Mock GraspDriver with teach_lock attachment support.

    Pass ``ctrl`` to make the per-motor snapshots echo ``ctrl._q_target``
    (fake-but-live feedback for the measured-path descent in safe_exit);
    without it every joint reports a static 0.0 — which the new shutdown
    correctly treats as 'not folded home', NOT as rest."""
    def __init__(self, model=None, ctrl=None):
        self._model = model if model is not None else load_robot_model()
        self._teach_lock = None
        self._arm_group = mock.Mock()
        self._arm_group._mit_kp = [50.0, 150.0, 150.0, 50.0, 50.0, 50.0]
        self._arm_group._mit_kd = [5.0, 10.0, 10.0, 5.0, 5.0, 5.0]
        self._arm_group._jcfgs = [mock.Mock(name=f"joint{i+1}") for i in range(6)]
        for i, jc in enumerate(self._arm_group._jcfgs):
            jc.name = f"joint{i+1}"
        self._arm_group.get_positions.return_value = np.zeros(6)
        if ctrl is None:
            self._arm_group._mm = {jc.name: mock.Mock(get_state=mock.Mock(return_value=_snap(0.0))) for jc in self._arm_group._jcfgs}
        else:
            self._arm_group._mm = {
                jc.name: mock.Mock(get_state=mock.Mock(
                    side_effect=lambda _i=i: _snap(ctrl._q_target[_i])))
                for i, jc in enumerate(self._arm_group._jcfgs)
            }

    def attach_teach_lock(self, session):
        self._teach_lock = session

    def open_gripper(self):
        pass

    def release_gripper(self):
        pass

    def get_tcp_pose(self):
        kin = TeachKinematics.for_arm(self._model, 6)
        p, R = kin.fk(np.array([math.radians(25.0), 0.1, 0.2, 0.0, 0.5, 0.0]))
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = p
        return T


# ---------------------------------------------------------------------------
# Property-Based Tests
# ---------------------------------------------------------------------------

class TestJ1AlwaysFreeProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_test_model()

    @settings(max_examples=100)
    @given(
        hold_kp=st.lists(st.floats(min_value=20.0, max_value=200.0), min_size=6, max_size=6),
        hold_kd=st.lists(st.floats(min_value=1.0, max_value=20.0), min_size=6, max_size=6),
        q_pos=st.lists(st.floats(min_value=-1.5, max_value=1.5), min_size=6, max_size=6),
    )
    def test_property_1_j1_free_holds_j2j6_rigid(self, hold_kp, hold_kd, q_pos):
        """Feature: j1-always-free, Property 1: J1 柔顺时 J2-J6 保持刚性

        Validates: Requirements 1.2
        When teach_mask=[True, False, False, False, False, False], joints 1:6
        kp and kd must strictly equal hold_kp[1:6] and hold_kd[1:6].
        """
        n = 6
        kin = TeachKinematics.for_arm(self.model, n)
        params = load_gravity_compensation_config("velocity_lock")
        tl = TeachLock(
            n_joints=n,
            kin=kin,
            hold_kp=np.asarray(hold_kp, dtype=np.float64),
            hold_kd=np.asarray(hold_kd, dtype=np.float64),
            params=params,
            teach_mask=np.array([True, False, False, False, False, False], dtype=bool),
            joint_names=("j1", "j2", "j3", "j4", "j5", "j6"),
            joint_lo=np.asarray(self.model.lowerPositionLimit[:n], dtype=np.float64),
            joint_hi=np.asarray(self.model.upperPositionLimit[:n], dtype=np.float64),
            timeout_s=float("inf"),
            always_follow=True,
        )
        tl.request_begin()

        # Step through 50 ticks with random positions
        q = np.asarray(q_pos, dtype=np.float64)
        for i in range(50):
            t = 1000.0 + i * 0.002
            q_jitter = q + 1e-6 * np.sin(i * 0.31 + np.arange(n) * 1.7)
            cmd = tl.tick(_snaps(q_jitter), now=t, dt=0.002)
            # J2-J6 (indices 1..5) gains must match hold_kp/kd
            np.testing.assert_allclose(cmd["kp"][1:], hold_kp[1:], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(cmd["kd"][1:], hold_kd[1:], rtol=1e-5, atol=1e-5)

    @settings(max_examples=100)
    @given(
        j1_rad=st.floats(min_value=-2.5, max_value=2.5),
        j2_j6=st.lists(st.floats(min_value=-1.0, max_value=1.0), min_size=5, max_size=5),
    )
    def test_property_2_fk_update_consistency(self, j1_rad, j2_j6):
        """Feature: j1-always-free, Property 2: FK 更新一致性（stiffen round-trip）

        Validates: Requirements 2.2, 3.3, 4.1, 4.2
        _update_ready_cfg_for_j1 writes xyz/rpy consistent with TeachKinematics FK.
        """
        ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        override = _update_ready_cfg_for_j1(
            j1_rad=j1_rad,
            orig_j2_j6=j2_j6,
            model=self.model,
            n_joints=6,
            ready_cfg=ready_cfg,
            log=lambda s: None,
        )

        q_full = np.array([j1_rad, *j2_j6], dtype=np.float64)
        kin = TeachKinematics.for_arm(self.model, 6)
        p, R = kin.fk(q_full)
        rpy = rotation_matrix_to_euler_zyx(R)

        np.testing.assert_allclose(override["xyz"], p, atol=1e-5)
        np.testing.assert_allclose(override["rpy"], rpy, atol=1e-5)
        self.assertAlmostEqual(ready_cfg["x"], p[0], places=5)
        self.assertAlmostEqual(ready_cfg["y"], p[1], places=5)
        self.assertAlmostEqual(ready_cfg["z"], p[2], places=5)
        self.assertAlmostEqual(ready_cfg["roll"], rpy[0], places=5)
        self.assertAlmostEqual(ready_cfg["pitch"], rpy[1], places=5)
        self.assertAlmostEqual(ready_cfg["yaw"], rpy[2], places=5)
        self.assertAlmostEqual(ready_cfg["j1_rad"], j1_rad, places=5)

    @settings(max_examples=100)
    @given(
        j1_raw=st.floats(min_value=-4.0, max_value=4.0),
        j2_j6=st.lists(st.floats(min_value=-1.5, max_value=1.5), min_size=5, max_size=5),
    )
    def test_property_3_j1_clamp_within_physical_limits(self, j1_raw, j2_j6):
        """Feature: j1-always-free, Property 3: J1 目标硬限位夹紧 (±160.4°)

        Validates: J1 > 160.4° twitch prevention
        When J1 is moved beyond physical limits, _q_target[0] and cmd['pos'][0]
        must strictly be clamped to [joint_lo[0], joint_hi[0]] (±2.7993 rad).
        """
        n = 6
        kin = TeachKinematics.for_arm(self.model, n)
        params = load_gravity_compensation_config("velocity_lock")
        j1_lo = float(self.model.lowerPositionLimit[0])
        j1_hi = float(self.model.upperPositionLimit[0])
        tl = TeachLock(
            n_joints=n,
            kin=kin,
            hold_kp=np.array([50.0, 150.0, 150.0, 50.0, 50.0, 50.0], dtype=np.float64),
            hold_kd=np.array([5.0, 10.0, 10.0, 5.0, 5.0, 5.0], dtype=np.float64),
            params=params,
            teach_mask=np.array([True, False, False, False, False, False], dtype=bool),
            joint_names=("j1", "j2", "j3", "j4", "j5", "j6"),
            joint_lo=np.asarray(self.model.lowerPositionLimit[:n], dtype=np.float64),
            joint_hi=np.asarray(self.model.upperPositionLimit[:n], dtype=np.float64),
            timeout_s=float("inf"),
            always_follow=True,
        )
        tl.request_begin()

        # Step through SOFTEN into ACTIVE
        q = np.array([j1_raw, *j2_j6], dtype=np.float64)
        cmd = None
        for i in range(260):  # transition_duration=0.5s -> 250 ticks to reach ACTIVE
            t = 1000.0 + i * 0.002
            cmd = tl.tick(_snaps(q), now=t, dt=0.002)

        self.assertIsNotNone(cmd)
        # J1 target in cmd['pos'] must never exceed physical limits
        self.assertGreaterEqual(cmd["pos"][0], j1_lo - 1e-6)
        self.assertLessEqual(cmd["pos"][0], j1_hi + 1e-6)
        self.assertGreaterEqual(tl._q_target[0], j1_lo - 1e-6)
        self.assertLessEqual(tl._q_target[0], j1_hi + 1e-6)

    @settings(max_examples=100, deadline=None)
    @given(
        q1_start=st.floats(min_value=-2.7, max_value=2.7),
    )
    def test_property_4_safe_exit_ready_then_home(self, q1_start):
        """Feature: j1-always-free, Property 4: safe_exit 4步安全归位（到位验证后才断电）

        Validates: Requirements 3.1, 3.2
        safe_exit routes through _move_ready(controller, ready_cfg), descends the
        measured lift path to the folded rest without calling controller.end(),
        verifies settlement, then calls controller.rebotarm.disconnect() once.
        """
        q_init = np.array([q1_start, 0.1, 0.2, 0.0, 0.5, 0.0], dtype=np.float64)
        ctrl = MockController(q_init=q_init, model=self.model)
        driver = MockGraspDriver(self.model, ctrl=ctrl)
        driver.get_tcp_pose = lambda: np.array(
            [[1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.50], [0.0, 0.0, 0.0, 1.0]])
        ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        cfg = _safe_exit_cfg()
        order = []
        ctrl.rebotarm.disconnect.side_effect = lambda: order.append("disconnect")

        with mock.patch("time.sleep", return_value=None):
            with mock.patch(
                "utils.safe_exit._move_ready",
                side_effect=lambda *a, **k: order.append("move_ready"),
            ) as mock_move_ready:
                res = safe_exit(ctrl, driver, ready_cfg, estop=None, cfg=cfg)
                self.assertEqual(res, "ended")
                self.assertFalse(ctrl.ended)
                self.assertFalse(ctrl._running)
                mock_move_ready.assert_called_once_with(
                    ctrl, ready_cfg, watch=mock.ANY, stop_s=mock.ANY)
                self.assertEqual(order, ["move_ready", "disconnect"])
                np.testing.assert_allclose(ctrl._q_target, REST_RAD, atol=1e-5)

    @settings(max_examples=100)
    @given(
        j1_angle=st.floats(min_value=-2.8, max_value=2.8),
    )
    def test_property_5_stiffen_always_updates_ready(self, j1_angle):
        """Feature: j1-always-free, Property 5: 接近限位始终更新 ready_cfg

        Validates: Requirements 4.1, 4.2, 4.3
        _stiffen_j1_and_update_ready returns ok=True and updates ready_cfg even near limits.
        """
        ctrl = MockController(q_init=[j1_angle, 0.1, 0.2, 0.3, 0.4, 0.5])
        driver = MockGraspDriver(self.model)
        ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        cfg = {"grasp_pipeline": {"workspace": {"end_margin_deg": 5.0}}}

        override, ok = main._stiffen_j1_and_update_ready(
            session=None,
            controller=ctrl,
            grasp_driver=driver,
            cfg=cfg,
            ready_cfg=ready_cfg,
            q_ready_orig=None,
            log=lambda s: None,
        )

        self.assertTrue(ok)
        self.assertIsNotNone(override)
        self.assertAlmostEqual(ready_cfg["j1_rad"], j1_angle, places=5)
        self.assertAlmostEqual(override["j1_rad"], j1_angle, places=5)


# ---------------------------------------------------------------------------
# Example-Based Tests
# ---------------------------------------------------------------------------

class TestJ1AlwaysFreeExamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_test_model()

    def test_ready_auto_mounts_j1_teach(self):
        """Requirement 1.1, 1.3: _mount_free_j1 mounts TeachLock with always_follow=True."""
        ctrl = MockController(q_init=[0.2, 0, 0, 0, 0, 0], model=self.model)
        driver = MockGraspDriver(self.model)
        session, q_ready, t_start = main._mount_free_j1(ctrl, driver, grasp_cfg={})

        self.assertIsNotNone(session)
        self.assertTrue(session.always_follow)
        self.assertTrue(driver._teach_lock is session)
        self.assertEqual(session._mask[0], True)
        self.assertFalse(any(session._mask[1:]))
        np.testing.assert_allclose(q_ready, [0.2, 0, 0, 0, 0, 0])

    def test_g_key_stiffens_then_remounts(self):
        """Requirement 2.1, 2.4: G key stiffens TeachLock and remounts after grasp."""
        ctrl = MockController(q_init=[0.3, 0, 0, 0, 0, 0], model=self.model)
        driver = MockGraspDriver(self.model)
        ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        cfg = {"grasp_pipeline": {"workspace": {"end_margin_deg": 5.0}}}

        session, q_ready, _ = main._mount_free_j1(ctrl, driver, grasp_cfg={})
        self.assertIsNotNone(driver._teach_lock)

        # 1. G key stiffen
        override, ok = main._stiffen_j1_and_update_ready(
            session, ctrl, driver, cfg, ready_cfg, q_ready
        )
        self.assertTrue(ok)
        self.assertIsNone(driver._teach_lock)  # detached after stiffen
        self.assertAlmostEqual(ready_cfg["j1_rad"], 0.3, places=5)

        # 2. Simulate grasp completion -> remount
        session2, q_ready2, _ = main._mount_free_j1(ctrl, driver, grasp_cfg={})
        self.assertIsNotNone(driver._teach_lock)
        self.assertTrue(driver._teach_lock is session2)
        self.assertTrue(session2.always_follow)

    def test_no_free_j1_arg(self):
        """Requirement 1.4: argparse must not accept --free-j1."""
        with mock.patch("sys.argv", ["main.py", "--free-j1"]):
            with self.assertRaises(SystemExit):
                main.parse_args()

    def test_no_disable_in_transitions(self):
        """Requirement 5.1: controller.disable() is never called during transitions."""
        ctrl = MockController(q_init=[0.1, 0, 0, 0, 0, 0], model=self.model)
        driver = MockGraspDriver(self.model)
        ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0}
        cfg = {"grasp_pipeline": {"workspace": {"end_margin_deg": 5.0}}}

        session, q_ready, _ = main._mount_free_j1(ctrl, driver, grasp_cfg={})
        override, ok = main._stiffen_j1_and_update_ready(session, ctrl, driver, cfg, ready_cfg, q_ready)
        self.assertFalse(ctrl.disabled_called)

    def test_j1_clamp_exceeding_limit(self):
        """Test J1 exceeding limit (185° / 3.23 rad) is clamped to 160.4° / 2.7993 rad."""
        n = 6
        kin = TeachKinematics.for_arm(self.model, n)
        params = load_gravity_compensation_config("velocity_lock")
        j1_hi = float(self.model.upperPositionLimit[0])  # ~2.7993 rad = 160.4°
        tl = TeachLock(
            n_joints=n,
            kin=kin,
            hold_kp=np.array([50.0, 150.0, 150.0, 50.0, 50.0, 50.0], dtype=np.float64),
            hold_kd=np.array([5.0, 10.0, 10.0, 5.0, 5.0, 5.0], dtype=np.float64),
            params=params,
            teach_mask=np.array([True, False, False, False, False, False], dtype=bool),
            joint_names=("j1", "j2", "j3", "j4", "j5", "j6"),
            joint_lo=np.asarray(self.model.lowerPositionLimit[:n], dtype=np.float64),
            joint_hi=np.asarray(self.model.upperPositionLimit[:n], dtype=np.float64),
            timeout_s=float("inf"),
            always_follow=True,
        )
        tl.request_begin()

        # Feed 185° (exceeding limit)
        q_over = np.array([math.radians(185.0), 0.1, 0.2, 0.0, 0.5, 0.0])
        cmd = None
        for i in range(260):  # transition to ACTIVE
            t = 1000.0 + i * 0.002
            cmd = tl.tick(_snaps(q_over), now=t, dt=0.002)

        self.assertIsNotNone(cmd)
        # Target must be clamped to j1_hi (160.4°)
        self.assertAlmostEqual(cmd["pos"][0], j1_hi, places=4)
        self.assertAlmostEqual(tl._q_target[0], j1_hi, places=4)

        # Stiffen and handover should also freeze at clamped target
        tl.request_stiffen()
        for i in range(260):
            t = 1001.0 + i * 0.002
            cmd = tl.tick(_snaps(q_over), now=t, dt=0.002)
        handover = tl.take_handover()
        self.assertIsNotNone(handover)
        self.assertAlmostEqual(handover[0], j1_hi, places=4)

    def test_safe_exit_ready_then_home_from_arbitrary_j1(self):
        """safe_exit from arbitrary J1 (e.g. 183°) routes through _move_ready, homes to rest, and disconnects."""
        q_extreme = np.array([math.radians(183.0), 0.1, 0.2, 0.0, 0.5, 0.0])
        ctrl = MockController(q_init=q_extreme, model=self.model)
        driver = MockGraspDriver(self.model, ctrl=ctrl)
        driver.get_tcp_pose = lambda: np.array(
            [[1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.50], [0.0, 0.0, 0.0, 1.0]])
        ready_cfg = {"x": 0.271892, "y": -0.126785, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": -0.43633}
        cfg = _safe_exit_cfg()
        order = []
        ctrl.rebotarm.disconnect.side_effect = lambda: order.append("disconnect")

        with mock.patch("time.sleep", return_value=None):
            with mock.patch(
                "utils.safe_exit._move_ready",
                side_effect=lambda *a, **k: order.append("move_ready"),
            ) as mock_move_ready:
                result = safe_exit(ctrl, driver, ready_cfg, estop=None, cfg=cfg)
                self.assertEqual(result, "ended")
                self.assertFalse(ctrl.ended)
                self.assertFalse(ctrl._running)
                mock_move_ready.assert_called_once_with(
                    ctrl, ready_cfg, watch=mock.ANY, stop_s=mock.ANY)
                self.assertEqual(order, ["move_ready", "disconnect"])
                np.testing.assert_allclose(ctrl._q_target, REST_RAD, atol=1e-5)

    def test_safe_exit_with_lift_if_low(self):
        """safe_exit lifts when TCP z is below ready_z, then _move_ready, then disconnects."""
        q_normal = np.array([math.radians(28.0), 0.1, 0.2, 0.0, 0.5, 0.0])
        ctrl = MockController(q_init=q_normal, model=self.model)
        driver = MockGraspDriver(self.model, ctrl=ctrl)
        # Mock TCP pose with low z (0.15m < ready_z 0.35m)
        def low_tcp_pose():
            kin = TeachKinematics.for_arm(driver._model, 6)
            p, R = kin.fk(np.array([math.radians(25.0), 0.1, 0.2, 0.0, 0.5, 0.0]))
            p[2] = 0.15  # Low z requiring lift
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = p
            return T
        driver.get_tcp_pose = low_tcp_pose

        ready_cfg = {"x": 0.271892, "y": -0.126785, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": -0.43633}
        order = []
        orig_move = ctrl.move_to_traj

        def tracked_move(*args, **kwargs):
            order.append("lift")
            return orig_move(*args, **kwargs)

        ctrl.move_to_traj = tracked_move
        ctrl.rebotarm.disconnect.side_effect = lambda: order.append("disconnect")

        with mock.patch("time.sleep", return_value=None):
            with mock.patch("utils.safe_exit._feasible_lift6d", return_value=(0.27, -0.12, 0.22, 0.0, 1.2, -0.43)):
                with mock.patch(
                    "utils.safe_exit._move_ready",
                    side_effect=lambda *a, **k: order.append("move_ready"),
                ) as mock_move_ready:
                    result = safe_exit(ctrl, driver, ready_cfg, estop=None, cfg=_safe_exit_cfg())
                    self.assertEqual(result, "ended")
                    self.assertFalse(ctrl.ended)
                    self.assertFalse(ctrl._running)
                    move_calls = [c for c in ctrl.calls if c[0] == "move_to_traj"]
                    self.assertGreaterEqual(len(move_calls), 1)
                    mock_move_ready.assert_called_once_with(
                        ctrl, ready_cfg, watch=mock.ANY, stop_s=mock.ANY)
                    self.assertEqual(order, ["lift", "move_ready", "disconnect"])

    def test_safe_exit_holds_without_disconnect_when_not_settled(self):
        """safe_exit holds without disconnect when the measured pose never
        matches the path — no blind homing, no blind power cut."""
        q_stalled = np.array([math.radians(25.0), 0.5, 0.8, -0.5, 0.0, 0.0], dtype=np.float64)
        ctrl = MockController(q_init=q_stalled, model=self.model)
        ctrl.rebotarm.get_state = mock.Mock(return_value=(q_stalled.copy(), np.zeros(6), np.zeros(6)))
        driver = MockGraspDriver(self.model)  # no ctrl bind -> motors report static 0.0
        driver.get_tcp_pose = lambda: np.array(
            [[1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.50], [0.0, 0.0, 0.0, 1.0]])
        ready_cfg = {"x": 0.271892, "y": -0.126785, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": -0.43633}
        cfg = _safe_exit_cfg()

        with mock.patch("time.sleep", return_value=None), \
                mock.patch("builtins.input", side_effect=EOFError):
            with mock.patch("utils.safe_exit._move_ready"):
                res = safe_exit(ctrl, driver, ready_cfg, estop=None, cfg=cfg)
                self.assertEqual(res, "held")
                ctrl.rebotarm.disconnect.assert_not_called()
                self.assertTrue(ctrl._running)
                self.assertFalse(ctrl.ended)

    def test_safe_exit_default_config_auto_poweroff_and_rejects_rest_j1_offset(self):
        """Shipped default.yaml powers off automatically once settled at rest,
        but holds (no disconnect) when J1 stays >10 deg away from rest."""
        from utils.camera_utils import load_config
        from utils.safe_exit import _verify_rest_settle

        shipped = load_config(GRASP / "config" / "default.yaml")
        self.assertIs(shipped["robot"]["rest_settle"]["confirm_before_poweroff"], False)

        # 1. Shipped default settings on a normal return -> auto poweroff, no input prompt
        q_init = np.array([math.radians(25.0), 0.1, 0.2, 0.0, 0.5, 0.0], dtype=np.float64)
        ctrl = MockController(q_init=q_init, model=self.model)
        driver = MockGraspDriver(self.model, ctrl=ctrl)
        driver.get_tcp_pose = lambda: np.array(
            [[1.0, 0.0, 0.0, 0.25], [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.50], [0.0, 0.0, 0.0, 1.0]])
        ready_cfg = dict(shipped["robot"]["ready_pose"])
        cfg = {
            "robot": {
                **shipped["robot"],
                "lift_path": str(REPO / "config" / "rs_lift_path.json"),
                "rest_settle": {
                    **shipped["robot"]["rest_settle"],
                    "window_s": 0.05,
                    "max_vel_rad_s": 1.0,
                },
            },
            "estop": shipped.get("estop") or {},
        }
        input_guard = mock.Mock(side_effect=AssertionError("unexpected Enter prompt"))
        with mock.patch("time.sleep", return_value=None), \
                mock.patch("builtins.input", input_guard), \
                mock.patch("utils.safe_exit._move_ready", return_value=None):
            res = safe_exit(ctrl, driver, ready_cfg, estop=None, cfg=cfg)
        self.assertEqual(res, "ended")
        input_guard.assert_not_called()
        ctrl.rebotarm.disconnect.assert_called_once()

        # 2. Even if J2/J3 are folded (0 deg) and still, J1 >10 deg off rest must fail settle
        q_off_j1 = REST_RAD.copy()
        q_off_j1[0] -= math.radians(15.0)
        ctrl_bad = MockController(q_init=q_off_j1, model=self.model)
        drv_bad = MockGraspDriver(self.model, ctrl=ctrl_bad)
        ok, report = _verify_rest_settle(drv_bad, REST_RAD, 0.05, [0.5] * 6, 6)
        self.assertFalse(ok)
        self.assertIn("末帧误差超过10°", report)


if __name__ == "__main__":
    unittest.main()
