"""Integration gates for the opt-in native teleop backend wiring."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
TOOLS = REPO / "tools"
TOOL = TOOLS / "teleop_collect.py"
for _p in (str(DEVARM), str(TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import teleop_collect  # noqa: E402
from cpp_core import _rebot_cpp_core as C  # noqa: E402
from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame  # noqa: E402
from utils.rs_kinematics.model import resolve_urdf  # noqa: E402


def _make_map_payload():
    return {
        "schema_version": 1,
        "joints": [
            *[
                {
                    "leader_id": i,
                    "direction": 1.0,
                    "scale": 1.0,
                    "leader_zero_deg": 0.0,
                    "follower_zero_rad": 0.0,
                    "leader_range_deg": [-120.0, 120.0],
                    "follower_limit_rad": [-2.5, 2.5],
                }
                for i in range(6)
            ],
            {
                "leader_id": 6,
                "direction": 1.0,
                "scale": 1.0,
                "leader_zero_deg": 5.0,
                "follower_zero_rad": 0.0,
                "leader_range_deg": [-10.0, 70.0],
                "follower_limit_rad": [0.0, 5.3],
                "leader_closed_deg": 5.0,
                "leader_open_deg": 50.0,
            },
        ],
    }


class CppTeleopIntegrationTests(unittest.TestCase):
    def test_cli_default_remains_python_and_cpp_is_explicit(self):
        tree = ast.parse(TOOL.read_text(encoding="utf-8"), filename=str(TOOL))
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--teleop-backend":
                    found = True
                    kws = {kw.arg: kw.value for kw in node.keywords}
                    self.assertEqual("python", ast.literal_eval(kws["default"]))
        self.assertTrue(found, "--teleop-backend is missing")

    def test_no_silent_fallback_wording_in_entry(self):
        txt = TOOL.read_text(encoding="utf-8")
        self.assertIn("--teleop-backend cpp unavailable", txt)
        self.assertIn("teleop_configure", txt)
        self.assertIn("except Exception as exc:\n                raise StartupGateError", txt)

    def test_sim_only_with_cpp_backend_fails_closed(self):
        res = subprocess.run(
            [sys.executable, str(TOOL), "--sim-only", "--teleop-backend", "cpp"],
            capture_output=True, text=True,
        )
        self.assertEqual(2, res.returncode)
        self.assertIn("mutually exclusive", res.stderr)

    def test_real_runner_lifecycle_python_and_cpp_preflight_space_freeze_and_recording(self):
        cfg_base = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        q_hover = np.array([0.0, 1.4, 1.4, 0.0, 0.0, 0.0], dtype=np.float64)
        lo = np.array([-2.9, 0.0, 0.0, -2.9, -1.9, -2.9], dtype=np.float64)
        hi = np.array([2.9, math.pi, math.pi, 2.9, 1.9, 2.9], dtype=np.float64)
        urdf, _pkg, _ = resolve_urdf(None)

        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text(json.dumps(_make_map_payload()), encoding="utf-8")
            cfg = dict(cfg_base)
            cfg["teleop"] = {
                **dict(cfg.get("teleop") or {}),
                "map_path": str(mpath),
                "poll_hz": 50.0,
            }

            class _FakeTapCam:
                def __init__(self):
                    self.tap = None
                def get_frame(self):
                    time.sleep(0.005)
                    return np.zeros((480, 848, 3), np.uint8), np.full((480, 848), 400, np.uint16)
                def warm_up(self, _n): pass
                def set_tap(self, fn): self.tap = fn
                def close(self): pass

            class _FakeArmPl:
                def _ensure_collision_model(self): return True
                def _collision_check_q(self, *a, **k): return []

            class _FakeIK:
                def __init__(self):
                    self.lo = lo
                    self.hi = hi
                    self.finger_pts = None
                    self.housing_pts = None
                    self._planner = C.IkPlannerCore(
                        str(urdf), str(get_end_effector_frame()), 6, {}, 0.0
                    )
                def fk_tcp(self, q):
                    return self._planner.fk(np.asarray(q, dtype=np.float64))

            # 1. Default python backend with real LiveHandServoRunner contract:
            #    grasp_driver is None in __init__ and created inside connect_and_ready().
            events = {"connected": False}

            class _RealContractPyRunner:
                def __init__(self, *a, camera=None, **k):
                    self.camera = camera
                    self.ik = _FakeIK()
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]
                    self._ready_cfg = {}
                    self.estop = type("E", (), {"latched": False})()
                    self.grasp_driver = None
                    self.controller = None
                def connect_and_ready(self):
                    events["connected"] = True
                    gd = teleop_collect._FakeGripper()
                    gd._trace = teleop_collect._FakeTrace()
                    self.grasp_driver = gd
                    self.controller = type("C", (), {"_smooth_stream": teleop_collect._FakeStream()})()
                def _read_cached_q(self): return q_hover.copy()
                def _wait_stream_cut(self, *a, **k): pass
                def close(self):
                    if self.camera is not None:
                        self.camera.close()

            class _FakeLeader:
                def __init__(self, *a, **k): pass
                def connect(self): pass
                def close(self): pass
                def read(self):
                    deg = [math.degrees(float(v)) for v in q_hover] + [25.0]
                    return type("S", (), {"ok": True, "positions_deg": np.array(deg), "error": ""})()

            class _FakeRec:
                def __init__(self, *a, **k):
                    self.enabled = True
                    self.disabled_reason = ""
                    self.frames = []
                def begin_episode(self, **k): return "ep_live_test"
                def push_demo_frame(self, eid, **kw):
                    self.frames.append((eid, kw))
                    return True
                def end_episode(self, *a, **k): pass
                def discard_episode(self, *a): pass
                def close(self, **k): pass

            rc_py = teleop_collect.run_live(
                teleop_collect.build_parser().parse_args(["--live"]),
                cfg, max_loops=2,
                hw_factories={
                    "check_can": lambda iface="can0": None,
                    "resolve_backend": lambda *a: "cpp",
                    "open_wrist_camera": lambda *a, **k: _FakeTapCam(),
                    "load_hand_eye": lambda: np.eye(4),
                    "LiveHandServoRunner": _RealContractPyRunner,
                    "ArmPlanner": _FakeArmPl,
                    "DatasetRecorder": _FakeRec,
                    "LeaderArmReader": _FakeLeader,
                    "joint_return_ready": lambda: True,
                    "read_key": lambda i: "q" if i == 2 else None,
                },
            )
            self.assertEqual(0, rc_py)
            self.assertTrue(events["connected"])

            # 2. Cpp backend preflight must fail BEFORE connect_and_ready() when jerk is invalid
            bad_cfg = json.loads(json.dumps(cfg))
            bad_cfg["robot"]["motion_limits"]["max_joint_jerk_rad_s3"][0] = float("nan")
            events_bad = {"connected": False}

            class _BadRunner(_RealContractPyRunner):
                def connect_and_ready(self):
                    events_bad["connected"] = True
                    super().connect_and_ready()

            with contextlib.redirect_stderr(io.StringIO()):
                rc_bad = teleop_collect.run_live(
                    teleop_collect.build_parser().parse_args(["--live", "--teleop-backend", "cpp"]),
                    bad_cfg, max_loops=2,
                    hw_factories={
                        "check_can": lambda iface="can0": None,
                        "resolve_backend": lambda *a: "cpp",
                        "open_wrist_camera": lambda *a, **k: _FakeTapCam(),
                        "load_hand_eye": lambda: np.eye(4),
                        "LiveHandServoRunner": _BadRunner,
                        "ArmPlanner": _FakeArmPl,
                        "DatasetRecorder": _FakeRec,
                        "LeaderArmReader": _FakeLeader,
                    },
                )
            self.assertEqual(2, rc_bad)
            self.assertFalse(events_bad["connected"], "preflight must fail before motor power-on")

            # 3. Full cpp run_live with real RtLoopCore + MockMotorAbi:
            #    connect_and_ready -> Space auto-align -> ACTIVE recording -> Space freeze -> Q exit
            from utils.dataset_recorder import ThreadedWristCamTap

            class _DirectTapCam(ThreadedWristCamTap):
                def __init__(self):
                    self._tap_cb = None
                    self._raw = _FakeTapCam()
                def warm_up(self, _n): pass
                def set_tap(self, fn): self._tap_cb = fn
                def emit_frame(self):
                    if self._tap_cb is not None:
                        t_now = time.monotonic()
                        self._tap_cb(
                            np.zeros((480, 848, 3), np.uint8),
                            None,
                            {"tap_seq": 1, "t_mono_arrival": t_now},
                            t_now,
                        )
                def close(self): pass

            tap_cam = _DirectTapCam()
            rec_cpp = _FakeRec()
            rt_holder = {}

            class _RealContractCppRunner(_RealContractPyRunner):
                def connect_and_ready(self):
                    super().connect_and_ready()
                    rt = C.RtLoopCore(
                        str(urdf), str(get_end_effector_frame()), 6,
                        {"n": 6, "lo": lo, "hi": hi, "mode": "mit"},
                    )
                    mock = C.MockMotorAbi(6)
                    rt.set_sink(mock.make_sink())
                    for i in range(6):
                        mock.set_state(i, float(q_hover[i]), 0.0, 0.0, True)
                    mock.set_freeze_plant(True)
                    rt_holder["rt"] = rt
                    rt_holder["mock"] = mock
                    self.grasp_driver._rt_core = rt
                def _read_cached_q(self):
                    rt = rt_holder.get("rt")
                    if rt is not None and rt.teleop_configured:
                        rt.step_once_for_test(time.monotonic())
                        s = rt.teleop_snapshot()
                        if s is not None:
                            return np.asarray(s["q_cmd"], dtype=np.float64)
                    return q_hover.copy()

            class _MovingLeader(_FakeLeader):
                def __init__(self, *a, **k):
                    self.n = 0
                def read(self):
                    self.n += 1
                    deg = [math.degrees(float(v)) for v in q_hover] + [25.0]
                    if self.n == 1:
                        deg[0] += 20.0
                    return type("S", (), {"ok": True, "positions_deg": np.array(deg), "error": ""})()

            states_seen = []

            def _read_key_cpp(loop_i):
                rt = rt_holder["rt"]
                if loop_i == 1:
                    time.sleep(0.015)
                    rt.step_once_for_test(time.monotonic())
                    return " "  # start auto-align + auto-record
                if loop_i == 2:
                    rt.step_once_for_test(time.monotonic())
                    return None
                if loop_i == 3:
                    rt.step_once_for_test(time.monotonic())
                    tap_cam.emit_frame()
                    return None
                if loop_i == 4:
                    rt.step_once_for_test(time.monotonic())
                    states_seen.append(("pre_freeze", int(rt.teleop_snapshot()["state"])))
                    return " "  # must call bridge.freeze(), NOT ignored bridge.arm()
                if loop_i == 5:
                    rt.step_once_for_test(time.monotonic())
                    states_seen.append(("post_freeze", int(rt.teleop_snapshot()["state"])))
                    return "q"
                return None

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_cpp = teleop_collect.run_live(
                    teleop_collect.build_parser().parse_args(["--live", "--teleop-backend", "cpp"]),
                    cfg, max_loops=7,
                    hw_factories={
                        "check_can": lambda iface="can0": None,
                        "resolve_backend": lambda *a: "cpp",
                        "open_wrist_camera": lambda *a, **k: tap_cam,
                        "load_hand_eye": lambda: np.eye(4),
                        "LiveHandServoRunner": _RealContractCppRunner,
                        "ArmPlanner": _FakeArmPl,
                        "DatasetRecorder": lambda *a, **k: rec_cpp,
                        "LeaderArmReader": _MovingLeader,
                        "joint_return_ready": lambda: True,
                        "read_key": _read_key_cpp,
                    },
                )
            self.assertEqual(0, rc_cpp, buf.getvalue())
            self.assertIn("[teleop][FREEZE]", buf.getvalue())
            self.assertGreaterEqual(len(rec_cpp.frames), 1, "native recording dropped ACTIVE frame")
            fr = rec_cpp.frames[-1][1]
            self.assertEqual((6,), np.asarray(fr["q_cmd"]).shape)
            self.assertEqual((6,), np.asarray(fr["qd_meas"]).shape)
            self.assertEqual(("pre_freeze", 2), states_seen[0])
            self.assertEqual(("post_freeze", 1), states_seen[1], "Space in cpp mode failed to freeze ACTIVE -> ALIGNING")


if __name__ == "__main__":
    unittest.main()
