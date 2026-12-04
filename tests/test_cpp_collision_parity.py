"""N4 offline parity, fail-closed, and performance tests for Pinocchio+Coal collision."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
SDK = REPO / "reference" / "reBotArm_control_py"
for _p in (str(GRASP), str(SDK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.arm_planner import (  # noqa: E402
    PROVISIONAL_CAM_BRACKET_BOX_LINK6,
    ArmPlanner,
    MotionLimits,
)
from utils.ik_geometry import FingerGeom  # noqa: E402
from utils.rs_kinematics import Scene  # noqa: E402
from utils.rs_kinematics.model import resolve_urdf  # noqa: E402
from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame  # noqa: E402


def _have_cpp_collision() -> bool:
    try:
        from utils import cpp_backend as _cppb

        return _cppb.is_available() and _cppb.planner_has("check_collision_traj_batch")
    except Exception:
        return False


def _q_low() -> np.ndarray:
    return np.deg2rad(np.array([40.9, 132.5, 109.5, -66.8, -2.4, -49.9], dtype=np.float64))


def _q_high() -> np.ndarray:
    return np.deg2rad(np.array([40.0, 80.0, 80.0, 0.0, 40.0, 0.0], dtype=np.float64))


def _q_side_short() -> np.ndarray:
    return np.deg2rad(np.array([66.2, 116.2, 38.2, 39.0, 59.2, 33.0], dtype=np.float64))


def _make_planner(*, enabled: bool = True, cpp_collision: bool = False, bracket=PROVISIONAL_CAM_BRACKET_BOX_LINK6) -> ArmPlanner:
    cc = {"enabled": enabled, "sample_step_deg": 1.0, "cpp_collision": cpp_collision}
    if bracket is not None:
        cc["camera_bracket"] = bracket
    return ArmPlanner(
        np.eye(4),
        MotionLimits(),
        FingerGeom(half_span_m=0.04, beyond_tcp_m=0.0, finger_len_m=0.042, half_thickness_m=0.008),
        lambda _x, _y: 0.0,
        collision_cfg=cc,
    )


@unittest.skipUnless(_have_cpp_collision(), "cpp_core N4 collision engine not built")
class CppCollisionParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from cpp_core import _rebot_cpp_core as C

        cls.C = C
        cls.py_planner = _make_planner(cpp_collision=False)
        cls.cpp_planner = _make_planner(cpp_collision=True)
        urdf_path, pkg_dirs, _ = resolve_urdf(None)
        cls.urdf_path = str(urdf_path)
        cls.pkg_dirs = list(pkg_dirs)
        cls.ee_frame = str(get_end_effector_frame())

    def test_single_config_hit_set_parity(self) -> None:
        self.assertTrue(self.py_planner._ensure_collision_model())
        core = self.C.IkPlannerCore(self.urdf_path, self.ee_frame, 6, {}, 0.0)
        core.init_collision_model(
            self.pkg_dirs,
            np.array([0.04, 0.04], dtype=np.float64),
            dict(PROVISIONAL_CAM_BRACKET_BOX_LINK6),
        )
        self.assertTrue(core.collision_ready)
        self.assertFalse(core.collision_missing_geometry)

        scene = Scene.tabletop(0.0)
        scene.add_sphere("obstacle", [0.35, 0.0, 0.25], 0.05)
        T_blk = np.eye(4, dtype=np.float64)
        T_blk[:3, 3] = np.array([0.42, -0.05, 0.08], dtype=np.float64)
        scene.add_box("block", [0.04, 0.04, 0.04], T_blk)
        scene_specs = ArmPlanner._scene_to_cpp_specs(scene)

        q_table_hit = np.deg2rad(np.array([-96.4, 169.5, 65.7, -71.0, 23.2, 153.7], dtype=np.float64))
        q_block = np.deg2rad(np.array([-7.0, 128.0, 72.0, -25.0, 0.0, 0.0], dtype=np.float64))
        configs = [_q_low(), _q_high(), np.zeros(6, dtype=np.float64), q_table_hit, q_block]

        for q in configs:
            for mode in ("none", "no_fingers", "all"):
                py_hits = sorted(self.py_planner._collision_check_q(q, scene, mode))
                cpp_hits = sorted(core.check_collision_q(q, scene_specs, mode))
                self.assertEqual(py_hits, cpp_hits, f"mismatch for q={q.tolist()} mode={mode}")

    def test_held_object_narrow_exemption_parity(self) -> None:
        core = self.C.IkPlannerCore(self.urdf_path, self.ee_frame, 6, {}, 0.0)
        core.init_collision_model(
            self.pkg_dirs,
            np.array([0.04, 0.04], dtype=np.float64),
            dict(PROVISIONAL_CAM_BRACKET_BOX_LINK6),
        )
        q = _q_high()
        held_size = np.array([0.03, 0.03, 0.03], dtype=np.float64)

        T_ok = np.eye(4, dtype=np.float64)
        T_ok[:3, 3] = [0.05, 0.0, 0.0]
        core.attach_held_object_box(held_size, T_ok)
        self.assertEqual([], core.check_collision_q(q, [], "all"))

        core.clear_held_objects()
        T_back = np.eye(4, dtype=np.float64)
        T_back[:3, 3] = [-0.08, 0.0, 0.0]
        core.attach_held_object_box(held_size, T_back)
        hits_back = core.check_collision_q(q, [], "all")
        self.assertTrue(any("gripper_end_0<->held_object" in h for h in hits_back), hits_back)

        core.clear_held_objects()
        T_bracket = np.eye(4, dtype=np.float64)
        T_bracket[:3, 3] = [-0.10, 0.0, 0.08]
        core.attach_held_object_box(held_size, T_bracket)
        hits_bracket = core.check_collision_q(q, [], "all")
        self.assertTrue(any("camera_bracket<->held_object" in h for h in hits_bracket), hits_bracket)

        core.clear_held_objects()
        self.assertEqual([], core.check_collision_q(q, [], "all"))

    def test_traj_sparse_and_interpolated_parity(self) -> None:
        q0, q1 = _q_side_short(), _q_high()
        qm = 0.5 * (q0 + q1)
        # Put a block box right at link6/gripper center of midpoint pose qm.
        self.assertTrue(self.py_planner._ensure_collision_model())
        cm = self.py_planner._cm
        cm._update(qm)
        gid = cm.geom.getGeometryId("camera_bracket")
        center_mid = np.asarray(cm.gdata.oMg[gid].translation, dtype=np.float64)

        scene = Scene()
        T_obs = np.eye(4, dtype=np.float64)
        T_obs[:3, 3] = center_mid
        scene.add_box("block", [0.03, 0.03, 0.03], T_obs)
        pts = np.stack([q0, q1])

        for interp in (False, True):
            for mode in ("none", "no_fingers", "all"):
                ok_py, info_py = self.py_planner.check_collision_traj(
                    pts, scene, mode, step_deg=2.0, fail_on_unchecked=True, interpolate=interp,
                )
                ok_cpp, info_cpp = self.cpp_planner.check_collision_traj(
                    pts, scene, mode, step_deg=2.0, fail_on_unchecked=True, interpolate=interp,
                )
                self.assertEqual(ok_py, ok_cpp, (interp, mode, info_py, info_cpp))
                self.assertEqual(info_py["checked"], info_cpp["checked"])
                self.assertEqual(sorted(info_py["hits"]), sorted(info_cpp["hits"]))
                if interp:
                    self.assertEqual(info_py["densified"], info_cpp["densified"])
                if not ok_py:
                    self.assertEqual(info_py["first_sample"], info_cpp["first_sample"])

    def test_fail_closed_validation(self) -> None:
        core = self.C.IkPlannerCore(self.urdf_path, self.ee_frame, 6, {}, 0.0)
        core.init_collision_model(self.pkg_dirs, np.array([0.04, 0.04]), None)
        self.assertTrue(core.collision_missing_geometry)

        # Missing bracket fails when fail_on_unchecked=True
        no_br_cpp = _make_planner(cpp_collision=True, bracket=None)
        ok, info = no_br_cpp.check_collision_traj(np.zeros((2, 6)), None, "all", fail_on_unchecked=True)
        self.assertFalse(ok)
        self.assertTrue(info["unchecked"])

        # Bad inputs
        with self.assertRaises(Exception):
            core.check_collision_q(np.zeros(6), [], "bad_mode")
        with self.assertRaises(ValueError):
            self.cpp_planner.check_collision_traj(np.array([[np.nan] * 6]), None, "all")

        bad_scene = Scene()
        bad_scene.objects.append(("mystery", object(), np.eye(4)))
        with self.assertRaises(ValueError):
            self.cpp_planner.check_collision_traj(np.zeros((2, 6)), bad_scene, "all")

        # Missing C++ symbol must fail-closed, never fall back silently
        fresh = _make_planner(cpp_collision=True)
        with mock.patch("utils.cpp_backend.planner_has", return_value=False):
            with self.assertRaises(RuntimeError):
                fresh.check_collision_traj(np.zeros((2, 6)), None, "all")

    def test_200_sample_speed_and_parity(self) -> None:
        q0, q1 = _q_side_short(), _q_high()
        traj = np.linspace(q0, q1, 200)
        scene = Scene.tabletop(-0.05)

        # Warm up both planners
        self.py_planner.check_collision_traj(traj[:2], scene, "all", step_deg=0.1)
        self.cpp_planner.check_collision_traj(traj[:2], scene, "all", step_deg=0.1)

        py_times, cpp_times = [], []
        ok_py = ok_cpp = None
        for _ in range(5):
            t0 = time.perf_counter()
            ok_py, info_py = self.py_planner.check_collision_traj(traj, scene, "all", step_deg=0.1)
            py_times.append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            ok_cpp, info_cpp = self.cpp_planner.check_collision_traj(traj, scene, "all", step_deg=0.1)
            cpp_times.append((time.perf_counter() - t0) * 1e3)

        self.assertEqual((ok_py, info_py), (ok_cpp, info_cpp))
        py_med = float(np.median(py_times))
        cpp_med = float(np.median(cpp_times))
        speedup = py_med / max(cpp_med, 1e-6)
        print(f"[N4 bench] 200-pt collision median: Python={py_med:.2f} ms, C++={cpp_med:.2f} ms ({speedup:.1f}x)")
        self.assertLess(cpp_med, 20.0)
        self.assertGreater(speedup, 2.5)


if __name__ == "__main__":
    unittest.main()
