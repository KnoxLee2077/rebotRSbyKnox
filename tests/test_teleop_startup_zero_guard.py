"""Offline regression tests locking down the 13:18 startup serial & C++ zero-target safety holes."""
from __future__ import annotations

import builtins
import contextlib
import io
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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
from utils import safe_exit  # noqa: E402
from utils.rs_kinematics.model import resolve_urdf  # noqa: E402
from utils.teleop_bridge import JointMapCalibration, parse_teleop_config  # noqa: E402
from utils.teleop_native import NativeTeleopController, build_flat_teleop_config  # noqa: E402


Q_READY = np.array([0.436023, 0.978347, 1.324829, -1.046478, 0.0, 0.0], dtype=np.float64)


class TeleopStartupZeroGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        cls.tc = parse_teleop_config(cls.cfg["teleop"])
        mp = DEVARM / "config" / "calibration" / "teleop" / "leader_102_map.json"
        cls.jm = JointMapCalibration(json.loads(mp.read_text(encoding="utf-8")))
        cls.lo = np.array([-2.9, 0.0, 0.0, -2.9, -1.9, -2.9], dtype=np.float64)
        cls.hi = np.array([2.9, math.pi, math.pi, 2.9, 1.9, 2.9], dtype=np.float64)
        cls.urdf, cls.pkg_dirs, _ = resolve_urdf(None)
        cbox = (cls.cfg.get("scene_3d") or {}).get("camera_box_tcp") or {}
        tc = parse_teleop_config(cls.cfg["teleop"])
        if tc.gripper_open_max_rad is None:
            tc.gripper_open_max_rad = float(cls.jm.joints[6]["follower_limit_rad"][1])
        cls.flat = build_flat_teleop_config(
            tc=tc,
            joint_map_entries=cls.jm.joints,
            joint_lo=cls.lo,
            joint_hi=cls.hi,
            max_joint_vel=tc.max_joint_vel,
            max_joint_acc=[tc.max_joint_acc_arm] * 3 + [tc.max_joint_acc_wrist] * 3,
            max_joint_jerk=cls.cfg["robot"]["motion_limits"]["max_joint_jerk_rad_s3"],
            T_hand_eye=np.eye(4),
            T_he_comp=np.eye(4),
            cam_box_size_m=cbox["size_m"],
            cam_box_offset_m=cbox["center_offset_from_cam_m"],
            fingertip_beyond_tcp_m=0.029,
            finger_half_thickness_m=0.008,
            palm_half_z_m=0.034,
            palm_back_x_m=0.083,
        )

    def _new_rt(self, *, configure: bool = True):
        rt = C.RtLoopCore(
            str(self.urdf),
            str(get_end_effector_frame()),
            6,
            {"n": 6, "lo": self.lo, "hi": self.hi, "mode": "mit"},
        )
        mock_abi = C.MockMotorAbi(6)
        rt.set_sink(mock_abi.make_sink())
        for i in range(6):
            mock_abi.set_state(i, float(Q_READY[i]), 0.0, 0.0, True)
        mock_abi.set_freeze_plant(True)
        rt.shared.commit("q_target", Q_READY)
        rt.shared.commit("qd_target", np.zeros(6, dtype=np.float64))
        rt.shared.sync_baseline()
        if configure:
            rt.teleop_configure(self.flat, list(self.pkg_dirs))
        return rt, mock_abi

    def test_arm_then_immediate_disarm_and_disable_never_leaks_zero_target(self):
        # Subcase A: single-thread race where arm() -> disarm() -> teleop_set_enabled(False)
        # happens before tick500Hz consumes CMD_ARM (exact 13:18:55 failure sequence).
        rt, mock_abi = self._new_rt()
        rt.teleop_set_enabled(True)
        rt.teleop_arm(Q_READY)
        rt.teleop_disarm()
        rt.teleop_set_enabled(False)
        self.assertFalse(bool(rt.teleop_owning))
        rt.step_once_for_test(1.0)
        q_target_now, _ = rt.shared.read("q_target")
        self.assertTrue(
            np.allclose(q_target_now, Q_READY, atol=1e-6),
            f"unapplied arm+disable corrupted CH_Q_TARGET to {q_target_now}",
        )
        for i in range(6):
            cnt = int(mock_abi.sent_count(i))
            self.assertGreaterEqual(cnt, 1)
            pos = float(mock_abi.sent_frame(i, cnt - 1)["pos"])
            self.assertAlmostEqual(pos, float(Q_READY[i]), places=5)

        # Subcase B: real 500 Hz background thread + NativeTeleopController.arm -> immediate close()
        rt2, mock_abi2 = self._new_rt(configure=False)
        th = threading.Thread(target=rt2.run_loop, daemon=True)
        th.start()
        try:
            deadline = time.monotonic() + 1.0
            while rt2.ticks() < 3 and time.monotonic() < deadline:
                time.sleep(0.002)
            ctrl = NativeTeleopController(rt2, self.flat, self.pkg_dirs, joint_map=self.jm, full_cfg=self.cfg)
            ctrl.arm(Q_READY)
            ctrl.close()
            t_after = rt2.ticks()
            deadline = time.monotonic() + 1.0
            while rt2.ticks() < t_after + 6 and time.monotonic() < deadline:
                time.sleep(0.002)
        finally:
            rt2.stop_and_join()
            th.join(timeout=1.0)

        q_tgt2, _ = rt2.shared.read("q_target")
        self.assertTrue(
            np.allclose(q_tgt2, Q_READY, atol=1e-5),
            f"500 Hz close leaked zero/corrupt CH_Q_TARGET: {q_tgt2}",
        )
        for i in range(6):
            for k in range(int(mock_abi2.sent_count(i))):
                pos = float(mock_abi2.sent_frame(i, k)["pos"])
                self.assertAlmostEqual(
                    pos, float(Q_READY[i]), delta=1e-4,
                    msg=f"motor axis {i} frame {k} drifted toward zero: {pos} vs {Q_READY[i]}",
                )

    def test_arm_without_feedback_or_seed_refuses_zero_fallback(self):
        rt, mock_abi = self._new_rt()
        mock_abi.set_state(0, float(Q_READY[0]), 0.0, 0.0, False)
        rt.teleop_set_enabled(True)
        rt.teleop_arm()  # no seed pose and meas_ok == False
        rt.step_once_for_test(1.0)
        snap = rt.teleop_snapshot()
        self.assertIsNotNone(snap)
        self.assertEqual(3, int(snap["state"]), f"expected FAULT_HOLD without feedback/seed, got {snap}")
        q_tgt, _ = rt.shared.read("q_target")
        self.assertTrue(np.allclose(q_tgt, Q_READY, atol=1e-6))

    def test_run_live_leader_serial_failure_and_disabled_recorder_fail_before_poweron(self):
        cfg_base = json.loads(json.dumps(self.cfg))
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text((DEVARM / "config" / "calibration" / "teleop" / "leader_102_map.json").read_text(), encoding="utf-8")
            cfg = dict(cfg_base)
            cfg["teleop"] = {
                **dict(cfg.get("teleop") or {}),
                "map_path": str(mpath),
                "leader_port": "/dev/nonexistent_ttyUSB_test",
                "poll_hz": 50.0,
            }
            events = {"connected": False, "cam_closed": False}

            class _TrackingRunner:
                def __init__(self, *a, camera=None, **k):
                    self.camera = camera
                    self.ik = SimpleNamespace(
                        lo=np.array([-2.9] * 6),
                        hi=np.array([2.9] * 6),
                        fk_tcp=staticmethod(lambda q: np.eye(4)),
                        finger_pts=None,
                        housing_pts=None,
                    )
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9] * 6
                    self._ready_cfg = {}
                    self.estop = None
                    self.grasp_driver = None
                    self.controller = None

                def connect_and_ready(self):
                    events["connected"] = True

                def close(self, *, direct_to_rest=False):
                    if self.camera is not None:
                        self.camera.close()

            class _FakeCam:
                def get_frame(self):
                    return np.zeros((480, 848, 3), np.uint8), np.full((480, 848), 400, np.uint16)

                def warm_up(self, _n): pass
                def set_tap(self, fn): pass
                def close(self):
                    events["cam_closed"] = True

            class _FailLeader:
                def __init__(self, *a, **k): pass
                def connect(self):
                    raise RuntimeError("serial error: No such file or directory")
                def close(self): pass

            class _OkLeader:
                def __init__(self, *a, **k): pass
                def connect(self): pass
                def close(self): pass

            class _OkRec:
                def __init__(self, *a, **k):
                    self.enabled = True
                    self.disabled_reason = ""
                def close(self, **k): pass

            class _BadRec:
                def __init__(self, *a, **k):
                    self.enabled = False
                    self.disabled_reason = "disk full test"
                def close(self, **k): pass

            class _FakeArmPl:
                def _ensure_collision_model(self): return True
                def _collision_check_q(self, *a, **k): return []

            common_hw = {
                "check_can": lambda iface="can0": None,
                "resolve_backend": lambda *a: "cpp",
                "open_wrist_camera": lambda *a, **k: _FakeCam(),
                "load_hand_eye": lambda: np.eye(4),
                "LiveHandServoRunner": _TrackingRunner,
                "ArmPlanner": _FakeArmPl,
            }

            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                rc_ser = teleop_collect.run_live(
                    teleop_collect.build_parser().parse_args(["--live", "--teleop-backend", "cpp", "--leader-port", "/dev/nonexistent_ttyUSB_test"]),
                    cfg, max_loops=2,
                    hw_factories={**common_hw, "DatasetRecorder": _OkRec, "LeaderArmReader": _FailLeader},
                )
            self.assertEqual(2, rc_ser)
            self.assertFalse(events["connected"], "motors powered on despite missing leader serial port")
            self.assertTrue(events["cam_closed"])

            events["connected"] = False
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                rc_rec = teleop_collect.run_live(
                    teleop_collect.build_parser().parse_args(["--live", "--teleop-backend", "cpp"]),
                    cfg, max_loops=2,
                    hw_factories={**common_hw, "DatasetRecorder": _BadRec, "LeaderArmReader": _OkLeader},
                )
            self.assertEqual(2, rc_rec)
            self.assertFalse(events["connected"], "motors powered on despite disabled DatasetRecorder")

    def test_safe_exit_wait_operator_poweroff_never_chases_zeroed_q_target(self):
        ctrl = SimpleNamespace(
            _n=6,
            _q_target=np.zeros(6, dtype=np.float64),
            _qd_target=np.ones(6, dtype=np.float64),
            _smooth_stream=None,
        )
        grp = SimpleNamespace(
            _jcfgs=[SimpleNamespace(name=f"j{i+1}") for i in range(6)],
            _mm={f"j{i+1}": SimpleNamespace(get_state=lambda v=float(Q_READY[i]): SimpleNamespace(pos=v, status_code=0))
                 for i in range(6)},
        )
        gd = SimpleNamespace(_arm_group=grp, _controller=ctrl)

        old_in = builtins.input
        builtins.input = mock.Mock(side_effect=EOFError)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                res = safe_exit._wait_operator_poweroff("[test] hold", ctrl, gd)
        finally:
            builtins.input = old_in

        self.assertEqual("held", res)
        self.assertTrue(
            np.allclose(ctrl._q_target, Q_READY, atol=1e-6),
            f"_wait_operator_poweroff left corrupted zero _q_target instead of locking real Q_READY: {ctrl._q_target}",
        )
        self.assertTrue(np.allclose(ctrl._qd_target, 0.0, atol=1e-9))


if __name__ == "__main__":
    unittest.main()
