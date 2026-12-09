"""Offline verification for teleop-only ready_pose J1 alignment (+86.30 deg matching rest)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
TOOLS = REPO / "tools"
for p in (str(DEVARM), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cpp_core import _rebot_cpp_core as C  # noqa: E402
from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame  # noqa: E402
import teleop_collect  # noqa: E402
from utils.rs_kinematics.model import resolve_urdf  # noqa: E402
from utils.teleop_bridge import (  # noqa: E402
    build_teleop_ready_pose,
    parse_teleop_config,
    with_teleop_ready_pose,
)
from utils.transforms import pose6d_to_mat4  # noqa: E402


class TeleopReadyJ1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        cls.lift = json.loads((REPO / "config" / "rs_lift_path.json").read_text(encoding="utf-8"))
        cls.rest = np.asarray(cls.lift["rest"], dtype=np.float64)
        urdf, _, _ = resolve_urdf(None)
        cls.planner = C.IkPlannerCore(str(urdf), str(get_end_effector_frame()), 6, {}, math.radians(5.0))

    def test_default_yaml_keeps_global_robot_ready_pose_and_sets_teleop_86_3(self):
        rp = self.cfg["robot"]["ready_pose"]
        self.assertAlmostEqual(float(rp["x"]), 0.271892, places=6)
        self.assertAlmostEqual(float(rp["y"]), -0.126785, places=6)
        self.assertAlmostEqual(float(rp["yaw"]), -0.436332313, places=6)
        tc = parse_teleop_config(self.cfg["teleop"])
        self.assertAlmostEqual(float(tc.ready_pose_j1_deg), 86.3, places=6)
        self.assertAlmostEqual(math.degrees(float(self.rest[0])), 86.3, places=3)

    def test_rotated_teleop_ready_pose_matches_rest_j1_and_solves_ik(self):
        orig_json = json.dumps(self.cfg, sort_keys=True)
        cfg_teleop = with_teleop_ready_pose(self.cfg)
        self.assertEqual(orig_json, json.dumps(self.cfg, sort_keys=True))

        rp = cfg_teleop["robot"]["ready_pose"]
        self.assertAlmostEqual(math.hypot(float(rp["x"]), float(rp["y"])), 0.30, places=4)
        self.assertAlmostEqual(float(rp["z"]), 0.30, places=6)
        self.assertAlmostEqual(float(rp["pitch"]), 0.70, places=6)
        self.assertAlmostEqual(math.degrees(float(rp["yaw"])), -86.3, places=4)

        T = pose6d_to_mat4(rp["x"], rp["y"], rp["z"], rp["roll"], rp["pitch"], rp["yaw"])
        q_ik, _ = self.planner.solve_ik_checked(T, self.rest, math.radians(5.0))
        self.assertIsNotNone(q_ik)
        q_arr = np.asarray(q_ik, dtype=np.float64)
        self.assertLess(abs(math.degrees(float(q_arr[0] - self.rest[0]))), 0.5)

        rp90 = build_teleop_ready_pose(self.cfg["robot"]["ready_pose"], 90.0)
        self.assertAlmostEqual(float(rp90["x"]), 0.0, places=5)
        self.assertAlmostEqual(float(rp90["y"]), -0.30, places=5)
        self.assertAlmostEqual(math.degrees(float(rp90["yaw"])), -90.0, places=4)

    def test_run_live_applies_teleop_ready_pose_without_mutating_caller_cfg(self):
        cfg = json.loads(json.dumps(self.cfg))
        seen: dict[str, object] = {}
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text(
                (DEVARM / "config" / "calibration" / "teleop" / "leader_102_map.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            cfg["teleop"]["map_path"] = str(mpath)
            cfg["teleop"]["ready_pose_j1_deg"] = 86.3

            class _FakeCam:
                def get_frame(self):
                    return np.zeros((480, 848, 3), np.uint8), np.full((480, 848), 400, np.uint16)
                def warm_up(self, _n): pass
                def set_tap(self, _fn): pass
                def close(self): pass

            class _FakeRunner:
                def __init__(self, run_cfg, *a, camera=None, **k):
                    seen["runner_ready"] = dict((run_cfg.get("robot") or {}).get("ready_pose") or {})
                    self.camera = camera
                    self.ik = SimpleNamespace(
                        lo=np.array([-2.9, 0.0, 0.0, -2.9, -1.9, -2.9]),
                        hi=np.array([2.9, math.pi, math.pi, 2.9, 1.9, 2.9]),
                        fk_tcp=self.planner.fk if hasattr(self, "planner") else staticmethod(lambda q: np.eye(4)),
                        finger_pts=None,
                        housing_pts=None,
                    )
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9] * 6
                    self._ready_cfg = dict(seen["runner_ready"])
                    self.estop = None
                    self.grasp_driver = SimpleNamespace(_trace=object())
                    self.controller = SimpleNamespace(_smooth_stream=SimpleNamespace(active=False))

                def connect_and_ready(self): pass
                def _read_cached_q(self):
                    return np.array([math.radians(86.3), 0.978, 1.325, -1.046, 0.0, 0.0], dtype=np.float64)
                def _wait_stream_cut(self, *a, **k): pass
                def close(self, *, direct_to_rest=False):
                    if self.camera is not None:
                        self.camera.close()

            _FakeRunner.planner = self.planner

            class _OkLeader:
                def __init__(self, *a, **k): pass
                def connect(self): pass
                def poll_once(self):
                    return SimpleNamespace(raw_deg=[3.6, 55.8, -76.3, 59.0, -1.0, 2.2, 20.0], timestamp=1.0, ok=True)
                def close(self): pass

            class _OkRec:
                def __init__(self, *a, **k):
                    self.enabled = True
                    self.disabled_reason = ""
                def start_episode(self, **k): return "ep0"
                def append_frame(self, *a, **k): return True
                def end_episode(self, *a, **k): pass
                def discard_episode(self, *a, **k): return True
                def close(self, **k): pass

            class _FakeArmPl:
                def _ensure_collision_model(self): return True
                def _collision_check_q(self, *a, **k): return []

            hw = {
                "check_can": lambda iface="can0": None,
                "resolve_backend": lambda *a: "python",
                "open_wrist_camera": lambda *a, **k: _FakeCam(),
                "load_hand_eye": lambda: np.eye(4),
                "LiveHandServoRunner": _FakeRunner,
                "ArmPlanner": _FakeArmPl,
                "DatasetRecorder": _OkRec,
                "LeaderArmReader": _OkLeader,
            }
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = teleop_collect.run_live(
                    teleop_collect.build_parser().parse_args(["--live", "--no-preview"]),
                    cfg,
                    max_loops=0,
                    hw_factories=hw,
                )
            self.assertEqual(0, rc)
            self.assertAlmostEqual(float(seen["runner_ready"]["x"]), 0.019360, places=5)
            self.assertAlmostEqual(float(seen["runner_ready"]["y"]), -0.299374, places=5)
            self.assertAlmostEqual(math.degrees(float(seen["runner_ready"]["yaw"])), -86.3, places=4)
            self.assertAlmostEqual(float(cfg["robot"]["ready_pose"]["x"]), 0.271892, places=6)

    def test_cli_ready_j1_deg_and_fail_closed_validation(self):
        self.assertEqual(0, teleop_collect.main(["--sim-only", "--ready-j1-deg", "90.0"]))
        for bad in (float("nan"), float("inf"), True, 166.0, -166.0):
            with self.assertRaises(ValueError):
                parse_teleop_config({"ready_pose_j1_deg": bad})
        for bad_cli in ("nan", "inf", "170.0", "-170.0"):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(2, teleop_collect.main(["--sim-only", "--ready-j1-deg", bad_cli]))


if __name__ == "__main__":
    unittest.main()
