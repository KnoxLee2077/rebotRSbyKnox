"""C++ payload-injection parity tests (task book 20261125-04 T2)."""

import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
CONTROL_ROOT = REPO_ROOT / "reference" / "reBotArm_control_py"
for _p in (str(GRASP_ROOT), str(CONTROL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cpp_core import _rebot_cpp_core as C  # noqa: E402
from drivers.robot.grasp_driver import GraspDriver  # noqa: E402
from reBotArm_control_py.dynamics import (  # noqa: E402
    compute_generalized_gravity,
    compute_inverse_dynamics,
)
from reBotArm_control_py.kinematics import (  # noqa: E402
    load_robot_model,
    pad_q_for_model,
)
from reBotArm_control_py.kinematics import robot_model  # noqa: E402
from utils.payload import apply_payload, parse_payload  # noqa: E402

_URDF, _ = robot_model._resolve_urdf(None)
_BASE_MODEL = load_robot_model()
_LO = np.asarray(_BASE_MODEL.lowerPositionLimit[:6], dtype=np.float64)
_HI = np.asarray(_BASE_MODEL.upperPositionLimit[:6], dtype=np.float64)
_Q0 = np.array([0.1, -0.4, 0.8, 0.0, 0.6, 0.2])
_COM = np.array([0.08, -0.003, 0.045], dtype=np.float64)
_BOX = np.array([0.06, 0.05, 0.05], dtype=np.float64)


def _spec(scale=1.0):
    return parse_payload({
        "enabled": True,
        "mass_kg": 0.12,
        "com_link6_m": list(_COM),
        "scale": scale,
    })


def _planner():
    return C.IkPlannerCore(str(_URDF), "gripper_end", 6, {}, 0.0)


def _python_payload_model(scale=1.0):
    model = load_robot_model()
    apply_payload(model, _spec(scale))
    return model


def _python_dyn(model, q, qd, qdd):
    qp = pad_q_for_model(model, q, 6)
    vp = np.zeros(model.nv, dtype=np.float64)
    ap = np.zeros(model.nv, dtype=np.float64)
    vp[:6] = qd
    ap[:6] = qdd
    data = model.createData()
    g = compute_generalized_gravity(model, qp, data)[:6]
    r = compute_inverse_dynamics(model, qp, vp, ap, data=data)[:6]
    return g, r


def _rt_cfg():
    return dict(
        dt=0.002,
        mode="mit",
        use_gravity_ff=True,
        lo=_LO,
        hi=_HI,
        monitor=dict(enabled=True,
                     track_err_rad=math.radians(12),
                     track_hold_s=0.25,
                     limit_overshoot_rad=math.radians(4),
                     active_tail_s=0.6),
    )


def _make_rt():
    rt = C.RtLoopCore(str(_URDF), "gripper_end", 6, _rt_cfg())
    mock_abi = C.MockMotorAbi(6)
    rt.set_sink(mock_abi.make_sink())
    for i in range(6):
        mock_abi.set_state(i, float(_Q0[i]), 0.0, 0.0)
    sh = rt.shared
    for name, vals in [
            ("q_target", _Q0),
            ("qd_target", np.zeros(6)),
            ("mit_kp", np.full(6, 20.0)),
            ("mit_kd", np.full(6, 1.5)),
            ("pv_vlim", np.full(6, 1.0)),
    ]:
        sh.commit(name, np.asarray(vals, dtype=np.float64))
    sh.sync_baseline()
    return rt, mock_abi


def _driver_payload_cfg(scale=1.0):
    return {
        "enabled": True,
        "mass_kg": 0.12,
        "com_link6_m": list(_COM),
        "scale": scale,
    }


def _fake_arm_controller():
    fake_arm = SimpleNamespace(
        groups={
            "arm": SimpleNamespace(num_joints=6),
            "gripper": SimpleNamespace(
                _jcfgs=[SimpleNamespace(name="gripper")]),
        },
        has_gripper=True,
    )
    fake_ctrl = SimpleNamespace(
        _model=load_robot_model(),
        _arm_control_mode="mit",
        _ctrl_rate=500.0,
        _use_gravity_ff=True,
    )
    return fake_arm, fake_ctrl


class TestCppPayloadParity(unittest.TestCase):
    def test_planner_payload_gravity_rnea_200_random_samples(self):
        scale = 1.0
        spec = _spec(scale)
        model = _python_payload_model(scale)
        core = _planner()
        plain = _planner()
        core.add_payload(str(spec.parent_joint),
                         float(spec.mass_kg * spec.scale),
                         np.asarray(spec.com, dtype=np.float64),
                         np.asarray(spec.box_m, dtype=np.float64))
        self.assertTrue(core.payload_applied)
        self.assertFalse(plain.payload_applied)

        rng = np.random.default_rng(2026112504)
        max_g_err = 0.0
        max_r_err = 0.0
        max_uninjected_j23 = 0.0
        for _ in range(200):
            q = rng.uniform(_LO, _HI)
            qd = rng.uniform(-0.8, 0.8, size=6)
            qdd = rng.uniform(-3.0, 3.0, size=6)
            g_py, r_py = _python_dyn(model, q, qd, qdd)
            g_cpp = np.asarray(core.gravity(q), dtype=np.float64)
            r_cpp = np.asarray(core.rnea(q, qd, qdd), dtype=np.float64)
            max_g_err = max(max_g_err, float(np.max(np.abs(g_cpp - g_py))))
            max_r_err = max(max_r_err, float(np.max(np.abs(r_cpp - r_py))))
            g_plain = np.asarray(plain.gravity(q), dtype=np.float64)
            max_uninjected_j23 = max(
                max_uninjected_j23,
                float(np.max(np.abs((g_plain - g_py)[1:3]))),
            )
        self.assertLess(max_g_err, 1e-9)
        self.assertLess(max_r_err, 1e-9)
        self.assertGreater(max_uninjected_j23, 1e-3)

    def test_planner_payload_rejections(self):
        spec = _spec(1.0)
        core = _planner()
        core.add_payload("joint6", 0.12, _COM, _BOX)
        with self.assertRaises(RuntimeError):
            core.add_payload("joint6", 0.12, _COM, _BOX)

        for parent, mass, box in [
                ("jointX", 0.12, _BOX),
                ("joint6", 0.0, _BOX),
                ("joint6", 1.5, _BOX),
                ("joint6", 0.12, np.array([0.06, 0.0, 0.05])),
        ]:
            with self.subTest(parent=parent, mass=mass, box=box):
                with self.assertRaises((ValueError, RuntimeError)):
                    _planner().add_payload(parent, mass, _COM, box)
        self.assertEqual(spec.parent_joint, "joint6")

    def test_rt_loop_payload_parity_and_running_guard(self):
        spec = _spec(1.0)
        model = _python_payload_model(1.0)
        rt, _mock_abi = _make_rt()
        rt.add_payload(str(spec.parent_joint),
                       float(spec.mass_kg * spec.scale),
                       np.asarray(spec.com, dtype=np.float64),
                       np.asarray(spec.box_m, dtype=np.float64))
        self.assertTrue(rt.payload_applied)
        rng = np.random.default_rng(2026112505)
        for _ in range(20):
            q = rng.uniform(_LO, _HI)
            qd = rng.uniform(-0.8, 0.8, size=6)
            qdd = rng.uniform(-3.0, 3.0, size=6)
            g_py, r_py = _python_dyn(model, q, qd, qdd)
            np.testing.assert_allclose(rt.gravity(q), g_py, atol=1e-9, rtol=0.0)
            np.testing.assert_allclose(rt.rnea(q, qd, qdd), r_py,
                                       atol=1e-9, rtol=0.0)

        rt_running, _mock_running = _make_rt()
        host = threading.Thread(target=rt_running.run_loop, daemon=True)
        host.start()
        time.sleep(0.03)
        try:
            self.assertTrue(rt_running.is_running)
            with self.assertRaises(RuntimeError):
                rt_running.add_payload("joint6", 0.12, _COM, _BOX)
        finally:
            rt_running.request_stop()
            rt_running.stop_and_join()
            host.join(timeout=1.0)

    def test_grasp_driver_cpp_payload_integration_and_mismatch_gate(self):
        fake_arm, fake_ctrl = _fake_arm_controller()
        with mock.patch("utils.cpp_backend.active_rt_backend", return_value="cpp"):
            gd = GraspDriver(
                fake_arm,
                fake_ctrl,
                repo_root=str(CONTROL_ROOT),
                motion_config={"enabled": True},
                payload=_driver_payload_cfg(scale=0.5),
            )
        self.assertTrue(gd._rt_core.payload_applied)
        self.assertTrue(gd._payload_info["applied"])

        orig_cls = C.RtLoopCore

        class HalfMassRtLoopCore:
            def __init__(self, *args, **kwargs):
                self._core = orig_cls(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._core, name)

            def add_payload(self, parent_joint, mass_kg, com, box):
                return self._core.add_payload(parent_joint, mass_kg * 0.5,
                                              com, box)

        def half_factory(*args, **kwargs):
            return HalfMassRtLoopCore(*args, **kwargs)

        fake_arm2, fake_ctrl2 = _fake_arm_controller()
        with mock.patch.object(C, "RtLoopCore", half_factory):
            with mock.patch("utils.cpp_backend.active_rt_backend", return_value="cpp"):
                with self.assertRaises(RuntimeError) as ctx:
                    GraspDriver(
                        fake_arm2,
                        fake_ctrl2,
                        repo_root=str(CONTROL_ROOT),
                        motion_config={"enabled": True},
                        payload=_driver_payload_cfg(scale=0.5),
                    )
        self.assertIn("Pinocchio model mismatch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
