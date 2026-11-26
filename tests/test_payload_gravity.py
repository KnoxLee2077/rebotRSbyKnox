"""Offline unit tests for 20261125-03 wrist payload runtime injection."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pinocchio as pin

REPO_ROOT = Path(__file__).resolve().parents[1]
GRASP_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
CONTROL_ROOT = REPO_ROOT / "reference" / "reBotArm_control_py"
for _p in (str(GRASP_ROOT), str(CONTROL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reBotArm_control_py.dynamics import compute_generalized_gravity  # noqa: E402
from reBotArm_control_py.kinematics import (  # noqa: E402
    load_robot_model,
    pad_q_for_model,
)
from drivers.robot.grasp_driver import GraspDriver  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.payload import (  # noqa: E402
    apply_payload,
    parse_payload,
    payload_gravity_delta_regressor,
)


def _snapshot_inertias(model: pin.Model) -> list[tuple[float, np.ndarray, np.ndarray]]:
    return [
        (
            float(iner.mass),
            np.array(iner.lever, dtype=np.float64, copy=True),
            np.array(iner.inertia, dtype=np.float64, copy=True),
        )
        for iner in model.inertias
    ]


class TestPayloadGravity(unittest.TestCase):
    def test_1_parse_payload_validation(self) -> None:
        self.assertIsNone(parse_payload(None))
        self.assertIsNone(parse_payload({}))
        self.assertIsNone(parse_payload({"enabled": False}))
        self.assertIsNone(
            parse_payload(
                {
                    "enabled": False,
                    "mass_kg": None,
                    "com_link6_m": None,
                    "scale": None,
                }
            )
        )

        valid = {
            "enabled": True,
            "mass_kg": 0.12,
            "com_link6_m": [0.08, -0.003, 0.045],
            "scale": 0.5,
        }
        spec = parse_payload(valid)
        self.assertIsNotNone(spec)
        self.assertAlmostEqual(spec.mass_kg, 0.12)
        self.assertAlmostEqual(spec.scale, 0.5)
        self.assertEqual(spec.parent_joint, "joint6")

        bad_cases = [
            {"enabled": True, "mass_kg": None, "com_link6_m": [0, 0, 0], "scale": 1.0},
            {"enabled": True, "mass_kg": 0.1, "com_link6_m": None, "scale": 1.0},
            {"enabled": True, "mass_kg": 0.1, "com_link6_m": [0, 0, 0], "scale": None},
            {"enabled": True, "mass_kg": 0.0, "com_link6_m": [0, 0, 0], "scale": 1.0},
            {"enabled": True, "mass_kg": -0.1, "com_link6_m": [0, 0, 0], "scale": 1.0},
            {"enabled": True, "mass_kg": 1.5, "com_link6_m": [0, 0, 0], "scale": 1.0},
            {"enabled": True, "mass_kg": True, "com_link6_m": [0, 0, 0], "scale": 1.0},
            {"enabled": True, "mass_kg": "0.1", "com_link6_m": [0, 0, 0], "scale": 1.0},
            {"enabled": True, "mass_kg": 0.1, "com_link6_m": [0, 0], "scale": 1.0},
            {"enabled": True, "mass_kg": 0.1, "com_link6_m": [0.5, 0, 0], "scale": 1.0},
            {"enabled": True, "mass_kg": 0.1, "com_link6_m": [0, 0, 0], "scale": 0.0},
            {"enabled": True, "mass_kg": 0.1, "com_link6_m": [0, 0, 0], "scale": 1.2},
            {"enabled": True, "mass_kg": 0.1, "com_link6_m": [0, 0, 0], "scale": True},
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                parse_payload(bad)

    def test_2_apply_none_is_bitwise_noop(self) -> None:
        model = load_robot_model()
        before = _snapshot_inertias(model)
        info = apply_payload(model, None)
        after = _snapshot_inertias(model)
        self.assertEqual(info, {"applied": False})
        self.assertEqual(len(before), len(after))
        for (m0, c0, i0), (m1, c1, i1) in zip(before, after):
            self.assertEqual(m0, m1)
            np.testing.assert_array_equal(c0, c1)
            np.testing.assert_array_equal(i0, i1)

    def test_3_gravity_delta_and_fk_invariance(self) -> None:
        m_ref = load_robot_model()
        m_pay = load_robot_model()
        d_ref = m_ref.createData()
        d_pay = m_pay.createData()
        fid = m_ref.getFrameId("gripper_end")

        com = [0.08, -0.003, 0.045]
        spec = parse_payload(
            {
                "enabled": True,
                "mass_kg": 0.12,
                "com_link6_m": com,
                "scale": 1.0,
            }
        )
        info = apply_payload(m_pay, spec)
        self.assertTrue(info["applied"])

        jid = m_ref.getJointId("joint6")
        theta = np.r_[0.12, 0.12 * np.asarray(com, dtype=np.float64)]
        rng = np.random.default_rng(20261125)
        for _ in range(5):
            q6 = rng.uniform(-1.0, 1.0, size=6)
            qp = pad_q_for_model(m_ref, q6, 6)
            g0 = compute_generalized_gravity(m_ref, qp, d_ref)[:6]
            g1 = compute_generalized_gravity(m_pay, qp, d_pay)[:6]
            A = payload_gravity_delta_regressor(m_ref, d_ref, qp, jid)[:6, :]
            dg_pred = A @ theta
            np.testing.assert_allclose(g1 - g0, dg_pred, atol=1e-9, rtol=0.0)

            pin.framesForwardKinematics(m_ref, d_ref, qp)
            pin.framesForwardKinematics(m_pay, d_pay, qp)
            np.testing.assert_array_equal(
                d_ref.oMf[fid].homogeneous, d_pay.oMf[fid].homogeneous
            )

    def test_4_scale_half_is_exact_half_delta_g(self) -> None:
        m0 = load_robot_model()
        m_half = load_robot_model()
        m_full = load_robot_model()
        d0, d_half, d_full = m0.createData(), m_half.createData(), m_full.createData()

        base_cfg = {
            "enabled": True,
            "mass_kg": 0.12,
            "com_link6_m": [0.08, -0.003, 0.045],
        }
        apply_payload(m_half, parse_payload({**base_cfg, "scale": 0.5}))
        apply_payload(m_full, parse_payload({**base_cfg, "scale": 1.0}))

        qp = pad_q_for_model(m0, np.array([0.3, 0.8, -0.6, 0.4, 0.9, -0.5]), 6)
        g0 = compute_generalized_gravity(m0, qp, d0)[:6]
        gh = compute_generalized_gravity(m_half, qp, d_half)[:6]
        gf = compute_generalized_gravity(m_full, qp, d_full)[:6]
        np.testing.assert_allclose(gh - g0, 0.5 * (gf - g0), atol=1e-12, rtol=0.0)

    def test_5_double_apply_and_unknown_joint_guards(self) -> None:
        model = load_robot_model()
        spec = parse_payload(
            {
                "enabled": True,
                "mass_kg": 0.12,
                "com_link6_m": [0.08, -0.003, 0.045],
                "scale": 0.5,
            }
        )
        apply_payload(model, spec)
        with self.assertRaises(RuntimeError):
            apply_payload(model, spec)

        m_bad = load_robot_model()
        bad_spec = parse_payload(
            {
                "enabled": True,
                "mass_kg": 0.12,
                "com_link6_m": [0.08, -0.003, 0.045],
                "scale": 0.5,
                "parent_joint": "jointX",
            }
        )
        with self.assertRaises(ValueError):
            apply_payload(m_bad, bad_spec)

    def test_6_grasp_driver_apply_payload_and_cpp_constructible(self) -> None:
        cfg = {
            "enabled": True,
            "mass_kg": 0.12,
            "com_link6_m": [0.08, -0.003, 0.045],
            "scale": 0.5,
        }
        # Two distinct models (driver + controller)
        gd = GraspDriver.__new__(GraspDriver)
        gd._model = load_robot_model()
        ctrl = SimpleNamespace(_model=load_robot_model())
        gd._apply_payload(cfg, ctrl)
        self.assertTrue(gd._payload_info["applied"])
        q = pad_q_for_model(gd._model, np.array([0.2, 0.6, 0.7, -0.4, 0.3, 0.1]), 6)
        g_gd = compute_generalized_gravity(gd._model, q, gd._model.createData())[:6]
        g_ct = compute_generalized_gravity(ctrl._model, q, ctrl._model.createData())[:6]
        np.testing.assert_allclose(g_gd, g_ct, atol=1e-12, rtol=0.0)

        # None payload -> unchanged and _payload_info == {"applied": False}
        gd_none = GraspDriver.__new__(GraspDriver)
        gd_none._model = load_robot_model()
        ctrl_none = SimpleNamespace(_model=load_robot_model())
        snap_g = _snapshot_inertias(gd_none._model)
        snap_c = _snapshot_inertias(ctrl_none._model)
        gd_none._apply_payload(None, ctrl_none)
        self.assertEqual(gd_none._payload_info, {"applied": False})
        self.assertEqual(snap_g[6][0], gd_none._model.inertias[6].mass)
        self.assertEqual(snap_c[6][0], ctrl_none._model.inertias[6].mass)

        # Shared model instance -> applied only once (no RuntimeError)
        gd_shared = GraspDriver.__new__(GraspDriver)
        shared_m = load_robot_model()
        gd_shared._model = shared_m
        ctrl_shared = SimpleNamespace(_model=shared_m)
        gd_shared._apply_payload(cfg, ctrl_shared)
        self.assertTrue(gd_shared._payload_info["applied"])

        # 20261125-04 T2: rt_backend == "cpp" + enabled payload now constructs;
        # RtLoopCore receives the same payload and the startup g/rnea parity gate
        # remains the fail-closed backstop.
        fake_arm = SimpleNamespace(
            groups={
                "arm": SimpleNamespace(num_joints=6),
                "gripper": SimpleNamespace(_jcfgs=[SimpleNamespace(name="gripper")]),
            },
            has_gripper=True,
        )
        fake_ctrl = SimpleNamespace(
            _model=load_robot_model(),
            _arm_control_mode="mit",
            _ctrl_rate=500.0,
            _use_gravity_ff=True,
        )
        with mock.patch("utils.cpp_backend.active_rt_backend", return_value="cpp"):
            gd_cpp = GraspDriver(
                fake_arm,
                fake_ctrl,
                repo_root=str(CONTROL_ROOT),
                motion_config={"enabled": True},
                payload=cfg,
            )
        self.assertTrue(gd_cpp._payload_info["applied"])
        self.assertTrue(gd_cpp._rt_core.payload_applied)

    def test_7_default_yaml_payload_enabled_scale_1(self) -> None:
        default_cfg = load_config(GRASP_ROOT / "config" / "default.yaml")
        payload_cfg = default_cfg["robot"]["payload"]
        self.assertTrue(payload_cfg["enabled"])
        spec = parse_payload(payload_cfg)
        self.assertIsNotNone(spec)
        self.assertAlmostEqual(spec.mass_kg, 0.12)
        self.assertAlmostEqual(spec.scale, 1.0)
        np.testing.assert_allclose(spec.com, [0.080, -0.003, 0.045], atol=1e-12)
        self.assertEqual(spec.parent_joint, "joint6")


if __name__ == "__main__":
    unittest.main()
