from __future__ import annotations

import math
import sys
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEVARM = ROOT / "reference" / "reBot-DevArm-Grasp"
sys.path.insert(0, str(DEVARM))
sys.path.insert(0, str(ROOT / "tools"))

from drivers.robot.grasp_driver import GraspDriver  # noqa: E402
from utils import rt_backend  # noqa: E402
from utils.dataset_recorder import (  # noqa: E402
    DatasetRecorder,
    estimate_cam_exposure_mono,
    parse_dataset_log_config,
    preprocess_vla_image,
)
from utils.teleop_bridge import JointMapCalibration, LeaderArmReader, TeleopSafetyBridge, parse_teleop_config  # noqa: E402
from utils.teleop_collect_flow import TeleopCollectSession, validate_teleop_startup  # noqa: E402
import teleop_collect  # noqa: E402


def _map_payload():
    return {"schema_version": 1, "joints": [
        *[{"leader_id": i, "direction": 1.0, "scale": 1.0,
           "leader_zero_deg": 0.0, "follower_zero_rad": 0.0,
           "leader_range_deg": [-120.0, 120.0], "follower_limit_rad": [-1.0, 1.0]}
          for i in range(6)],
        {"leader_id": 6, "direction": 1.0, "scale": 1.0, "leader_zero_deg": 5.0,
         "follower_zero_rad": 0.0, "leader_range_deg": [-10.0, 70.0],
         "follower_limit_rad": [0.0, 5.30], "leader_closed_deg": 5.0, "leader_open_deg": 50.0},
    ]}


def _fk(q):
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    T[2, 3] = 0.30
    return T


def _bare_gripper():
    d = GraspDriver.__new__(GraspDriver)
    d._state_lock = threading.Lock()
    d._state = d._STATE_IDLE
    d._target_pos = 0.0
    d._position_reached = False
    d._grasp_result = None
    d._open_lo = 0.0
    d._open_hi = 5.30
    d._angle_open = 5.30
    d._open_sign = 1.0
    d._tau_max = 1.5
    d._last_gripper_state = None
    d._grip_cmd_pos = None
    d._grip_locked = None
    d._grip_offset = 0.0
    d._gripper_state_fresh = True
    d._teleop_move_tau_limit_nm = 1.5
    d._teleop_hold_tau_limit_nm = 0.8
    d._teleop_kp = 4.0
    d._teleop_kd = 0.2
    d._teleop_hold_err_rad = 0.15
    d._teleop_open_stall_ticks = 3
    d._teleop_open_stall_count = 0
    d._ensure_running = lambda: None
    d._estop_check = lambda: None
    d._gripper_ready_check = lambda: None
    d.sent = []
    d._send_gripper_mit = lambda pos, vel=0.0, kp=0.0, kd=0.0, tau=0.0: d.sent.append((pos, vel, kp, kd, tau))
    d._meas = [0.0, 0.0, 0.0]
    d._read_gripper_state_cached = lambda: (d._meas[0], d._meas[1], d._meas[2])
    return d


class PreprocessAndExposureTests(unittest.TestCase):
    def test_preprocess_roi_no_stretch(self):
        img = np.zeros((480, 848, 3), np.uint8)
        img[:, 400:448] = 255
        out = preprocess_vla_image(img, target_wh=(320, 240), crop_mode="center", output_rgb=True)
        self.assertEqual(out.shape, (240, 320, 3))
        # 4:3 center crop keeps the full vertical field and does not stretch.
        self.assertEqual(out.dtype, np.uint8)
        roi = preprocess_vla_image(img, target_wh=(320, 240), crop_mode="roi", roi_norm=(0.15, 0.2, 0.85, 0.9), output_rgb=True)
        self.assertEqual(roi.shape, (240, 320, 3))
        with self.assertRaises(ValueError):
            preprocess_vla_image(img, crop_mode="bad")

    def test_exposure_owner(self):
        meta = {"color_global_ts_us": 2_000_000}
        t = estimate_cam_exposure_mono(meta, 0.01)
        self.assertAlmostEqual(t, 2.01)
        self.assertIsNone(estimate_cam_exposure_mono({}, 0.01))


class TeleopBridgeTests(unittest.TestCase):
    def test_align_active_fault_contracts(self):
        cal = JointMapCalibration(_map_payload())
        cfg = parse_teleop_config({"enabled": True})
        br = TeleopSafetyBridge(cfg, cal, joint_lo=[-1] * 6, joint_hi=[1] * 6, fk_tcp_fn=_fk)
        br.arm(np.zeros(6))
        out = br.update([80, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.0)
        self.assertEqual(out.state, "ALIGNING")
        self.assertFalse(out.recording_allowed)
        out = br.update([0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.02)
        self.assertEqual(out.state, "ACTIVE")
        self.assertTrue(out.recording_allowed)
        out = br.update(None, np.zeros(6), now=1.05)
        self.assertNotEqual(out.state, "FAULT_HOLD")
        out = br.update(None, np.zeros(6), now=1.20)
        self.assertEqual(out.state, "FAULT_HOLD")
        self.assertTrue(np.all(np.isfinite(out.q_cmd)))

    def test_trajectory_self_collision_and_map_gripper(self):
        cal = JointMapCalibration(_map_payload())
        q, grip = cal.map_leader([0, 0, 0, 0, 0, 0, 50.0])
        self.assertTrue(np.allclose(q, 0.0))
        self.assertAlmostEqual(grip, 5.30)

        class Planner:
            def _collision_check_q(self, q, scene=None, block_mode="none"):
                return ["link3-link5"] if q[0] > 0.2 else []
        cfg = parse_teleop_config({"enabled": True})
        br = TeleopSafetyBridge(cfg, cal, joint_lo=[-1] * 6, joint_hi=[1] * 6, fk_tcp_fn=_fk, arm_planner=Planner())
        Q = np.tile(np.linspace(0, 0.5, 10)[:, None], (1, 6))
        ok, why = br.validate_quintic_chunk(Q, dt=0.01)
        self.assertFalse(ok)
        self.assertIn("self_collision", why)

    def test_quintic_cpp_batch_and_slew_and_post_clamp_realign(self):
        cal = JointMapCalibration(_map_payload())
        cfg = parse_teleop_config({"enabled": True, "vel_scale": 0.35, "engage_tol_deg": 8.0})

        class FakeCppPlanner:
            def check_points_batch(self, arr, finger_pts, housing_pts, body_names, T_he, plane):
                out = np.full((len(arr), 3), 0.10, dtype=np.float64)
                out[len(arr) // 2, 0] = 0.005  # mid-trajectory floor dip
                return out

        def fk_cond(q):
            T = _fk(q)
            if abs(float(q[1])) > 0.002:
                T[2, 3] = 0.01  # trigger z_floor clamp on slew step
            return T

        br = TeleopSafetyBridge(
            cfg, cal, joint_lo=[-1] * 6, joint_hi=[1] * 6, fk_tcp_fn=fk_cond,
            cpp_planner=FakeCppPlanner(), finger_pts=np.zeros((2, 3)), housing_pts=np.zeros((2, 3)),
        )
        ok, why = br.validate_quintic_chunk(np.zeros((6, 6)), dt=0.01)
        self.assertFalse(ok)
        self.assertEqual(why, "traj_finger_clearance")

        br.arm(np.zeros(6))
        out = br.update([0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.0)
        self.assertEqual(out.state, "ACTIVE")
        # Slew limit should prevent an instant 7 deg jump in one 20 ms tick.
        out = br.update([7.0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.02)
        self.assertEqual(out.state, "ACTIVE")
        self.assertLess(abs(float(out.q_cmd[0])), math.radians(2.0))
        # Driving J2 deep pulls leader >8 deg from frozen q_safe -> return ALIGNING.
        out = br.update([0, 20.0, 0, 0, 0, 0, 30], np.zeros(6), now=1.04)
        self.assertEqual(out.state, "ALIGNING")
        self.assertFalse(out.recording_allowed)


class TeleopGripperTests(unittest.TestCase):
    def test_pure_torque_impedance_limits_and_holding_guards(self):
        d = _bare_gripper()
        target = d.set_gripper_teleop_angle_async(0.0, hold_err_rad=0.15, open_stall_ticks=3)
        self.assertIsNotNone(target)
        self.assertEqual(d._state, GraspDriver._STATE_TELEOP_IMPEDANCE)
        # Near target: kp must be 0.0 and torque proportional (no bang-bang chatter).
        d._meas[:] = [0.01, 0.0, 0.0]
        d.gripper_tick(0.002)
        pos_cmd, _vel_cmd, kp_cmd, kd_cmd, tau_cmd = d.sent[-1]
        self.assertEqual(pos_cmd, 0.0)
        self.assertEqual(kp_cmd, 0.0)
        self.assertLessEqual(kd_cmd, 0.25)
        self.assertAlmostEqual(tau_cmd, -0.04, places=4)
        # High velocity uses move_tau_limit_nm (1.5 N.m).
        d._meas[:] = [2.0, -0.5, 0.0]
        d.gripper_tick(0.002)
        self.assertLessEqual(abs(d.sent[-1][4]), 1.50 + 1e-9)
        self.assertGreater(abs(d.sent[-1][4]), 0.80)
        # Blocked close near 0 velocity uses hold_tau_limit_nm (0.80 N.m) & marks holding.
        d._meas[:] = [float(target) + 0.30, 0.0, 0.0]
        d._last_gripper_state = tuple(d._meas)
        d.gripper_tick(0.002)
        self.assertEqual(d.sent[-1][2], 0.0)
        self.assertLessEqual(abs(d.sent[-1][4]), 0.80 + 1e-9)
        self.assertTrue(d.is_teleop_holding())
        self.assertIsNone(d.set_gripper_opening_async(5.3))
        with self.assertRaises(RuntimeError):
            d.open_gripper()
        d._estop_freeze_gripper()
        self.assertEqual(d._state, GraspDriver._STATE_TELEOP_IMPEDANCE)
        self.assertEqual(d._target_pos, 0.0)
        self.assertEqual(rt_backend._GRIP_CODES["teleop_impedance"], 4)

    def test_open_stall_persists_across_50hz_updates_and_feedback_loss(self):
        d = _bare_gripper()
        d._meas[:] = [0.0, 0.0, 0.0]
        for _ in range(3):
            d.set_gripper_teleop_angle_async(5.0, open_stall_ticks=3)
            d.gripper_tick(0.002)
        self.assertEqual(d.sent[-1][2], 0.0)
        self.assertEqual(d.sent[-1][4], 0.0)
        d._read_gripper_state_cached = lambda: None
        d.gripper_tick(0.002)
        self.assertEqual(d.sent[-1], (0.0, 0.0, 0.0, 0.25, 0.0))


class FlowAndCalibAndRecorderTests(unittest.TestCase):
    def test_calib_ids_zero_to_six_and_unit_scale(self):
        sys.path.insert(0, str(DEVARM / "scripts" / "calib"))
        import teleop_map_calib as calib
        self.assertEqual(calib.JOINT_IDS, [0, 1, 2, 3, 4, 5, 6])
        payload = calib.build_map_payload([0] * 7, [[30], [-30], [30], [-30], [30], [-30]], 5.0, 50.0)
        cal = JointMapCalibration(payload)
        self.assertEqual(cal.leader_ids(), [0, 1, 2, 3, 4, 5, 6])
        q, g = cal.map_leader([30, 0, 0, 0, 0, 0, 50.0])
        self.assertAlmostEqual(float(q[0]), math.radians(30.0), places=9)
        self.assertAlmostEqual(g, 5.30, places=9)

    def test_threaded_discard_episode_leaves_no_partial_or_index(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "datasets"
            dcfg = parse_dataset_log_config(
                {"root_dir": str(root), "require_mount_root": None, "save_trace": False},
                cli_enabled=True, cli_stream=True, cli_stream_fps=30.0,
            )
            rec = DatasetRecorder(dcfg, project_root=Path(td))
            ep = rec.begin_episode(task_mode="teleop", target_class="object")
            self.assertIsNotNone(ep)
            rec.push_demo_frame(ep, color_bgr=np.zeros((24, 32, 3), np.uint8), q_meas=np.zeros(6))
            self.assertTrue(rec.discard_episode(ep))
            res = rec.close(timeout_s=3.0)
            self.assertTrue(res["completed"])
            partials = list(root.rglob("*.partial"))
            self.assertEqual(partials, [])
            idx = root.parent / "manifests" / "index.jsonl"
            self.assertFalse(idx.exists() and idx.read_text().strip())

    def test_flow_records_real_q_meas_raw_image_and_cuts_on_fault(self):
        cal = JointMapCalibration(_map_payload())
        tc = parse_teleop_config({"enabled": True, "disconnect_timeout_s": 0.05})
        br = TeleopSafetyBridge(tc, cal, joint_lo=teleop_collect._FakeIK.lo, joint_hi=teleop_collect._FakeIK.hi, fk_tcp_fn=teleop_collect._FakeIK().fk_tcp)
        br.arm(np.zeros(6))
        stream = teleop_collect._FakeStream()
        grip = teleop_collect._FakeGripper()
        rec = teleop_collect._FakeRecorder()
        sess = TeleopCollectSession(bridge=br, recorder=rec, stream=stream, grasp_driver=grip, ik=teleop_collect._FakeIK(), teleop_cfg=tc)
        sess.start_episode(placement_slot="G1")
        q_meas = np.array([0.04, 0.0, 0.0, 0.0, 0.0, 0.0])
        out = sess.execute_sample([2.0, 0, 0, 0, 0, 0, 30], q_meas, now=1.0)
        self.assertEqual(out.state, "ACTIVE")
        sess.begin_recording()
        raw = np.zeros((480, 848, 3), np.uint8)
        self.assertTrue(sess.handle_camera_frame(raw, now=1.10))
        fr = rec.frames[-1][1]
        self.assertTrue(np.allclose(fr["q_meas"], q_meas))
        self.assertFalse(np.allclose(fr["q_meas"], fr["q_cmd"]))
        self.assertEqual(fr["color_bgr"].shape, (480, 848, 3))
        self.assertEqual(fr["qd_meas"].shape, (6,))
        self.assertEqual(fr["tcp_mat4"].shape, (4, 4))
        self.assertEqual(fr["T_cam2base"].shape, (4, 4))
        self.assertTrue(np.all(np.isfinite(fr["qd_meas"])))
        self.assertTrue(np.all(np.isfinite(fr["tcp_mat4"])))
        self.assertTrue(np.all(np.isfinite(fr["T_cam2base"])))
        # swap_late does not break ACTIVE.
        stream.schedule_swap = lambda *a, **k: -1
        out_late = sess.execute_sample([2.1, 0, 0, 0, 0, 0, 30], q_meas, now=1.12)
        self.assertEqual(out_late.state, "ACTIVE")
        # Fault hold cuts the live stream.
        br.update(None, q_meas, now=1.20)
        sess.execute_sample([2.1, 0, 0, 0, 0, 0, 30], np.full(6, np.nan), now=1.25)
        self.assertTrue(stream.cuts)
        sess.finish_episode(ok=True)
        self.assertIsNotNone(rec.ctrl[-1][2]["trace_dump_fn"])

    def test_t3_real_recorder_npz_pose_and_qd_fields_are_finite(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "datasets"
            dcfg = parse_dataset_log_config(
                {"root_dir": str(root), "require_mount_root": None, "save_trace": False},
                cli_enabled=True, cli_stream=True, cli_stream_fps=30.0,
            )
            rec = DatasetRecorder(dcfg, project_root=Path(td))
            cal = JointMapCalibration(_map_payload())
            tc = parse_teleop_config({"enabled": True})
            ik = teleop_collect._FakeIK()
            br = TeleopSafetyBridge(tc, cal, joint_lo=ik.lo, joint_hi=ik.hi, fk_tcp_fn=ik.fk_tcp)
            br.arm(np.zeros(6))
            sess = TeleopCollectSession(
                bridge=br, recorder=rec, stream=teleop_collect._FakeStream(),
                grasp_driver=teleop_collect._FakeGripper(), ik=ik, teleop_cfg=tc,
            )
            sess.start_episode(placement_slot="G1")
            sess.execute_sample([0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.0)
            sess.begin_recording()
            t = 1.10
            self.assertTrue(sess.handle_camera_frame(
                np.zeros((24, 32, 3), np.uint8), now=t, t_cam_mono=t, q_meas=np.zeros(6),
            ))
            sess.finish_episode(ok=True)
            res = rec.close(timeout_s=5.0)
            self.assertTrue(res["completed"], res)
            npz_hits = list(root.rglob("demo_trajectory.npz"))
            self.assertEqual(len(npz_hits), 1)
            with np.load(str(npz_hits[0]), allow_pickle=True) as z:
                for key in ("qd_meas", "tcp_mat4", "T_cam2base"):
                    self.assertIn(key, z.files)
                    arr = np.asarray(z[key], dtype=np.float64)
                    self.assertTrue(np.all(np.isfinite(arr)), key)
                self.assertEqual(np.asarray(z["tcp_mat4"]).shape, (1, 4, 4))
                self.assertEqual(np.asarray(z["T_cam2base"]).shape, (1, 4, 4))
                self.assertEqual(np.asarray(z["qd_meas"]).shape, (1, 6))

    def test_cross_env_preprocess_max_diff_le_1(self):
        vla_py = Path("/home/knox/miniforge3/envs/rebot-vla/bin/python")
        if not vla_py.is_file():
            self.skipTest("rebot-vla env missing")
        import subprocess
        import tempfile
        rng = np.random.default_rng(7)
        bgr = rng.integers(0, 256, (480, 848, 3), dtype=np.uint8)
        ref = preprocess_vla_image(bgr, target_wh=(320, 240), crop_mode="roi", roi_norm=(0.15, 0.2, 0.85, 0.9), output_rgb=True)
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "in.npy"
            outp = Path(td) / "out.npy"
            np.save(inp, bgr)
            code = (
                "import sys, numpy as np; "
                f"sys.path.insert(0, {str(DEVARM)!r}); "
                "from utils.dataset_recorder import preprocess_vla_image; "
                f"arr = np.load({str(inp)!r}); "
                "res = preprocess_vla_image(arr, target_wh=(320, 240), crop_mode='roi', roi_norm=(0.15, 0.2, 0.85, 0.9), output_rgb=True); "
                f"np.save({str(outp)!r}, res)"
            )
            subprocess.run([str(vla_py), "-c", code], check=True)
            other = np.load(outp)
            diff = np.abs(ref.astype(np.int16) - other.astype(np.int16))
            self.assertLessEqual(int(diff.max()), 1)
            self.assertLess(float(diff.mean()), 0.05)


class StartupGateTests(unittest.TestCase):
    def test_cli_selftest_and_no_lerobot_import(self):
        self.assertEqual(teleop_collect._selftest(), 0)
        text = (ROOT / "tools" / "teleop_collect.py").read_text(encoding="utf-8")
        self.assertNotIn("import lerobot", text)

    def test_gate_rejects_unsafe_combinations(self):
        import yaml
        cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        self.assertTrue(validate_teleop_startup(cfg, live=True, no_estop=True, project_root=DEVARM))
        self.assertTrue(validate_teleop_startup(cfg, live=True, sim_only=True, project_root=DEVARM))
        bad = dict(cfg)
        bad["robot"] = dict(cfg.get("robot") or {})
        bad["robot"]["rest_settle"] = {"allow_unfolded_poweroff": True}
        self.assertTrue(any("allow_unfolded_poweroff" in e for e in validate_teleop_startup(bad, live=False, project_root=DEVARM)))

    def test_tap_name_peek_seq_dedup_auto_align_and_run_live_wiring(self):
        import json, tempfile, time, yaml
        from utils.dataset_recorder import ThreadedWristCamTap
        from scripts.analysis.export_lerobot_dataset import build_arg_parser as exp_parser
        from scripts.analysis.generate_placement_plan import build_parser as plan_parser
        import scripts.calib.teleop_map_calib as tcalib

        # 1. CLI defaults fixed for real pipeline
        ea = exp_parser().parse_args([])
        self.assertTrue(ea.input.endswith("/datasets/grasp_episodes"), ea.input)
        self.assertEqual(ea.wrist_size, "320x240")
        self.assertEqual(ea.global_size, "320x240")
        self.assertEqual(ea.split, "train")
        pa = plan_parser().parse_args([])
        self.assertTrue(pa.out.endswith("/datasets/teleop_plans/plan_80.json"), pa.out)

        # 2. calib dry-run-sim runs cleanly
        self.assertEqual(tcalib.main(["--dry-run-sim"]), 0)

        # 3. ThreadedWristCamTap(name=, peek_latest) + tap_seq dedup
        class _RawCam:
            def __init__(self):
                self.K = np.array([[570.0, 0, 424.0], [0, 570.0, 240.0], [0, 0, 1.0]])
                self.last_frame_meta = {"t_wall_arrival": time.time()}
                self._i = 0

            def get_frame(self):
                self._i += 1
                self.last_frame_meta = {"t_wall_arrival": time.time()}
                return np.full((240, 320, 3), self._i % 200, np.uint8), np.full((240, 320), 400, np.uint16)

            def close(self):
                pass

        tap = ThreadedWristCamTap(_RawCam(), poll_timeout_s=0.3, name="teleop-wrist-cam")
        self.assertEqual(tap.name, "teleop-wrist-cam")
        tap.open()
        try:
            deadline = time.monotonic() + 1.5
            seq = 0
            while time.monotonic() < deadline and seq < 1:
                _c, _d, meta, seq = tap.peek_latest()
                time.sleep(0.01)
            self.assertGreaterEqual(seq, 1)
            self.assertEqual(meta.get("tap_seq"), seq)
        finally:
            tap.close()

        # 4. Auto-align smooth convergence + dedup in TeleopCollectSession
        jm = JointMapCalibration(_map_payload())
        tc = parse_teleop_config({})
        stream = teleop_collect._FakeStream()
        br = TeleopSafetyBridge(
            tc, jm, joint_lo=np.full(6, -2.5), joint_hi=np.full(6, 2.5),
            fk_tcp_fn=teleop_collect._FakeIK().fk_tcp, max_joint_vel=[0.9] * 6,
        )
        q_init = np.zeros(6)
        br.arm(q_init)
        rec = teleop_collect._FakeRecorder()
        sess = TeleopCollectSession(bridge=br, recorder=rec, stream=stream, grasp_driver=teleop_collect._FakeGripper(), ik=teleop_collect._FakeIK(), teleop_cfg=tc)
        leader_target = np.array([25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0])
        self.assertTrue(sess.enable_auto_align(leader_target))
        out1 = sess.step_auto_align(leader_target, q_init, now=1.0)
        self.assertEqual(out1.state, "ALIGNING")
        self.assertTrue(stream.loaded)
        # Sudden >15 deg leader jerk cancels auto-align safely
        out_mv = sess.step_auto_align(leader_target + np.array([20.0, 0, 0, 0, 0, 0, 0]), q_init, now=1.2)
        self.assertEqual(out_mv.reason, "auto_align_leader_moved")
        self.assertFalse(sess.auto_align_active)
        # Normal convergence to ACTIVE + duplicate seq rejection
        sess.execute_sample([0, 0, 0, 0, 0, 0, 25.0], q_init, now=2.0)
        sess.start_episode()
        sess.begin_recording()
        img = np.zeros((240, 320, 3), np.uint8)
        self.assertTrue(sess.handle_camera_frame(img, frame_seq=7, t_cam_mono=10.0, now=2.10))
        self.assertFalse(sess.handle_camera_frame(img, frame_seq=7, t_cam_mono=10.05, now=2.20))
        self.assertFalse(sess.handle_camera_frame(img, frame_seq=8, t_cam_mono=10.0, now=2.30))
        self.assertTrue(sess.handle_camera_frame(img, frame_seq=8, t_cam_mono=10.04, now=2.40))
        sess.finish_episode(ok=True)

        # 5. teleop_collect.run_live full injected smoke (tap wraps cam, global_cam gets tap, H & A keys)
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text(json.dumps(_map_payload()), encoding="utf-8")
            cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
            cfg = dict(cfg)
            cfg["teleop"] = {**dict(cfg.get("teleop") or {}), "map_path": str(mpath), "poll_hz": 50.0}
            seen = {"global_cam_got_tap": False, "get_frame_in_loop": 0, "handoff_called": False, "tap_pushed": 0}

            class _FakeTapCam(_RawCam):
                def get_frame(self):
                    seen["get_frame_in_loop"] += 1
                    return super().get_frame()

            class _FakeLeader:
                def __init__(self, *a, **k): pass
                def connect(self): pass
                def close(self): pass
                def read(self):
                    return type("S", (), {"ok": True, "positions_deg": np.array([25.0, 0, 0, 0, 0, 0, 40.0])})()

            class _FakePlanner:
                lo = np.full(6, -2.5); hi = np.full(6, 2.5)
                finger_pts = None; housing_pts = None
                def fk_tcp(self, q): return teleop_collect._FakeIK().fk_tcp(q)
                class _P:
                    def solve_ik_checked(self, T, seed, m): return np.array([0.0, 0.1, -0.1, 0.0, 0.0, 0.0]), "ok"
                    def margin_deg(self, q): return 20.0
                    def task_sv_min(self, q): return 0.25
                    def plan_phase_sync_ptp(self, T, qa, qs, c):
                        return {"ok": True, "Q": np.zeros((5, 6)), "V": np.zeros((5, 6)), "A": np.zeros((5, 6)), "duration_s": 0.05}
                _planner = _P()

            class _FakeRunner:
                def __init__(self, *a, camera=None, **k):
                    self.camera = camera
                    self.ik = _FakePlanner()
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9] * 6
                    self._ready_cfg = {}
                    self.estop = type("E", (), {"latched": False})()
                    gd = teleop_collect._FakeGripper()
                    gd._trace = teleop_collect._FakeTrace()
                    self.grasp_driver = gd
                    self.controller = type("C", (), {"_smooth_stream": teleop_collect._FakeStream()})()
                def connect_and_ready(self): pass
                def _read_cached_q(self): return np.zeros(6)
                def _wait_stream_cut(self, *a, **k): pass
                def close(self, *, direct_to_rest=False):
                    seen["direct_to_rest"] = bool(direct_to_rest)
                    if self.camera is not None:
                        self.camera.close()

            class _FakeRec:
                def __init__(self, *a, **k): self.enabled = True; self.disabled_reason = ""; self.frames = []
                def begin_episode(self, **k): return "ep_test"
                def push_demo_frame(self, *a, **k): seen["tap_pushed"] += 1; return True
                def end_episode(self, *a, **k): pass
                def close(self, **k): pass

            class _FakeArmPl:
                def _ensure_collision_model(self): return True
                def _collision_check_q(self, *a, **k): return []

            def _fake_init_gc(cfg_, args_, wrist_cam, root_):
                seen["global_cam_got_tap"] = isinstance(wrist_cam, ThreadedWristCamTap)
                return type("GC", (), {"latest": lambda self, max_age_s=0.5: (np.zeros((240, 320, 3), np.uint8), time.monotonic(), None), "close": lambda self: None})()

            def _locator(_rt):
                seen["handoff_called"] = True
                return {"x": 0.35, "y": 0.0, "z_top": 0.04, "table_z_m": 0.0}

            keys = {1: "h", 2: "a", 4: "q"}
            args = teleop_collect.build_parser().parse_args(["--live", "--global-cam"])
            rc = teleop_collect.run_live(
                args, cfg, max_loops=5,
                hw_factories={
                    "check_can": lambda iface="can0": None,
                    "resolve_backend": lambda *a: "cpp",
                    "open_wrist_camera": lambda *a, **k: _FakeTapCam(),
                    "load_hand_eye": lambda: np.eye(4),
                    "init_global_cam_session": _fake_init_gc,
                    "LiveHandServoRunner": _FakeRunner,
                    "ArmPlanner": _FakeArmPl,
                    "DatasetRecorder": _FakeRec,
                    "LeaderArmReader": _FakeLeader,
                    "target_locator_fn": _locator,
                    "move_ready": lambda *a, **k: None,
                    "read_key": lambda i: keys.get(i),
                },
            )
            self.assertEqual(rc, 0)
            self.assertTrue(seen["global_cam_got_tap"])
            self.assertTrue(seen["handoff_called"])


class LeaderArmReaderTests(unittest.TestCase):
    def test_near_zero_reliable_false_recovery_and_fail_closed(self) -> None:
        from types import SimpleNamespace

        class _FakeBus:
            def __init__(self, raw_fn=None):
                self.loss_thresh = None
                self.raw_fn = raw_fn
                self.mon = {i: SimpleNamespace(angle_deg=float(i * 5.0 + 2.0), reliable=True, status=0) for i in range(7)}

            def set_loss_threshold(self, t): self.loss_thresh = t
            def ping(self, sid): return True
            def unlock(self, sid): pass
            def reset_multi_turn(self, sid): pass
            def sync_monitor(self, sids): return {sid: self.mon[sid] for sid in sids}
            def close(self): pass

        bus = _FakeBus()
        bus.read_raw_angle = lambda sid: -0.15 if sid == 1 else float(sid)
        rdr = LeaderArmReader("/dev/ttyUSB0", 1_000_000, list(range(7)), bus=bus)
        rdr.connect()
        self.assertEqual(bus.loss_thresh, 5)
        sm_ok = rdr.read()
        self.assertTrue(sm_ok.ok)

        # Near-zero reliable=False with status=0 recovers via read_raw_angle,
        # even when sync_monitor froze mon.angle_deg at a previous non-zero angle.
        bus.mon[1] = SimpleNamespace(angle_deg=-5.3, reliable=False, status=0)
        bus.read_raw_angle = lambda sid: -0.2 if sid == 1 else float(sid)
        sm_rec = rdr.read()
        self.assertTrue(sm_rec.ok)
        self.assertAlmostEqual(float(sm_rec.positions_deg[1]), -0.2, places=6)

        # Non-zero live raw angle under reliable=False stays fail-closed.
        bus.mon[1] = SimpleNamespace(angle_deg=25.0, reliable=False, status=0)
        bus.read_raw_angle = lambda sid: 25.0 if sid == 1 else float(sid)
        sm_nonzero = rdr.read()
        self.assertFalse(sm_nonzero.ok)
        self.assertEqual(sm_nonzero.error, "servo_1_stale")

        # Non-zero status stays fail-closed even near zero.
        bus.mon[1] = SimpleNamespace(angle_deg=-0.1, reliable=False, status=1)
        sm_bad_st = rdr.read()
        self.assertFalse(sm_bad_st.ok)
        self.assertEqual(sm_bad_st.error, "servo_1_stale")

        # Real timeout on read_raw_angle stays fail-closed.
        def _timeout(_sid):
            raise RuntimeError("timeout")

        bus.mon[1] = SimpleNamespace(angle_deg=-0.1, reliable=False, status=0)
        bus.read_raw_angle = _timeout
        sm_to = rdr.read()
        self.assertFalse(sm_to.ok)
        self.assertEqual(sm_to.error, "servo_1_stale")

        # Bus without read_raw_angle stays fail-closed.
        bus2 = _FakeBus()
        bus2.mon[1] = SimpleNamespace(angle_deg=-0.1, reliable=False, status=0)
        rdr2 = LeaderArmReader("/dev/ttyUSB0", 1_000_000, list(range(7)), bus=bus2)
        rdr2.connect()
        sm_no_raw = rdr2.read()
        self.assertFalse(sm_no_raw.ok)
        self.assertEqual(sm_no_raw.error, "servo_1_stale")

    def test_leader_damping_and_filtering_contracts(self) -> None:
        from types import SimpleNamespace
        from utils.teleop_bridge import (
            FASHIONSTAR_STOP_MODE_DAMPING,
            MAX_LEADER_DAMPING_MW,
            normalize_leader_damping_mw,
        )

        # Config parsing: scalar / 6-seq / 7-seq + fail-closed invalid values.
        self.assertEqual(normalize_leader_damping_mw(None), (0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(normalize_leader_damping_mw(500), (500, 500, 500, 500, 500, 500, 0))
        self.assertEqual(
            normalize_leader_damping_mw([650, 650, 550, 400, 400, 350]),
            (650, 650, 550, 400, 400, 350, 0),
        )
        cfg_ok = parse_teleop_config({
            "enabled": True,
            "leader_damping_power_mw": [650, 650, 550, 400, 400, 350, 0],
            "leader_filter_alpha": 0.4,
            "leader_deadzone_deg": 0.35,
        })
        self.assertEqual(cfg_ok.leader_damping_power_mw, (650, 650, 550, 400, 400, 350, 0))
        self.assertAlmostEqual(cfg_ok.leader_filter_alpha, 0.4)
        self.assertAlmostEqual(cfg_ok.leader_deadzone_deg, 0.35)
        for bad_raw in (
            {"leader_damping_power_mw": True},
            {"leader_damping_power_mw": -10},
            {"leader_damping_power_mw": MAX_LEADER_DAMPING_MW + 1},
            {"leader_damping_power_mw": [500, 500]},
            {"leader_damping_power_mw": [500, False, 500, 500, 500, 500, 0]},
            {"leader_damping_power_mw": [500, 500, 500, 500, 500, 500, MAX_LEADER_DAMPING_MW + 100]},
            {"leader_filter_alpha": 0.01},
            {"leader_filter_alpha": 1.2},
            {"leader_deadzone_deg": -0.1},
            {"leader_deadzone_deg": 6.0},
        ):
            with self.assertRaises(ValueError):
                parse_teleop_config(bad_raw)

        # LeaderArmReader damping call sequence and close() unlock.
        class _DampBus:
            def __init__(self):
                self.calls = []
                self.mon = {i: SimpleNamespace(angle_deg=0.0, reliable=True, status=0) for i in range(7)}

            def set_loss_threshold(self, t): self.calls.append(("loss", t))
            def ping(self, sid): self.calls.append(("ping", sid)); return True
            def unlock(self, sid): self.calls.append(("unlock", sid))
            def reset_multi_turn(self, sid): self.calls.append(("reset", sid))
            def set_stop_mode(self, sid, mode, power): self.calls.append(("stop_mode", sid, mode, power))
            def sync_monitor(self, sids): return {sid: self.mon[sid] for sid in sids}
            def close(self): self.calls.append(("close",))

        dbus = _DampBus()
        rdr = LeaderArmReader("/dev/ttyUSB0", 1_000_000, list(range(7)), bus=dbus, damping_power_mw=500)
        rdr.connect()
        reset_idx = max(i for i, c in enumerate(dbus.calls) if c[0] == "reset")
        stop_calls = [(i, c) for i, c in enumerate(dbus.calls) if c[0] == "stop_mode"]
        self.assertEqual(len(stop_calls), 6)
        for idx, c in stop_calls:
            self.assertGreater(idx, reset_idx)
            self.assertEqual(c[2], FASHIONSTAR_STOP_MODE_DAMPING)
            self.assertEqual(c[3], 500)
        self.assertIn(("unlock", 6), dbus.calls[reset_idx:])
        self.assertFalse(any(c[0] == "stop_mode" and c[1] == 6 for c in dbus.calls))
        dbus.calls.clear()
        rdr.close()
        for sid in range(7):
            self.assertIn(("unlock", sid), dbus.calls)
        self.assertEqual(dbus.calls[-1], ("close",))

        # Fail-closed when damping_power_mw > 0 and bus lacks set_stop_mode.
        class _NoStopBus:
            def ping(self, sid): return True
            def unlock(self, sid): pass
            def reset_multi_turn(self, sid): pass
            def close(self): pass

        rdr_no_stop = LeaderArmReader("/dev/ttyUSB0", 1_000_000, list(range(7)), bus=_NoStopBus(), damping_power_mw=300)
        with self.assertRaises(RuntimeError):
            rdr_no_stop.connect()

        # TeleopSafetyBridge deadzone + EMA filtering + ALIGNING raw err_deg + reset.
        cal = JointMapCalibration(_map_payload())
        cfg_f = parse_teleop_config({
            "enabled": True,
            "vel_scale": 0.85,
            "engage_tol_deg": 8.0,
            "leader_filter_alpha": 0.5,
            "leader_deadzone_deg": 1.0,
            "soft_deadzone_enabled": False,
        })
        br = TeleopSafetyBridge(
            cfg_f, cal, joint_lo=[-1.0] * 6, joint_hi=[1.0] * 6, fk_tcp_fn=_fk, max_joint_vel=[5.0] * 6,
        )
        br.arm(np.zeros(6))
        out_al = br.update([12.0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.0)
        self.assertEqual(out_al.state, "ALIGNING")
        self.assertAlmostEqual(out_al.align_err_deg, 12.0, places=5)
        out_act = br.update([0.0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.02)
        self.assertEqual(out_act.state, "ACTIVE")
        # Sub-deadzone (< 1.0 deg) jitter around q_safe=0 is suppressed.
        out_dz = br.update([0.5, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.04)
        self.assertAlmostEqual(float(out_dz.q_cmd[0]), 0.0, places=9)
        # Step change (4.0 deg) is smoothed by EMA (alpha=0.5 -> ~2.0 deg).
        out_ema = br.update([4.0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.06)
        self.assertAlmostEqual(math.degrees(float(out_ema.q_cmd[0])), 2.0, places=3)
        self.assertIsNotNone(br._q_filt)
        br.disarm()
        self.assertIsNone(br._q_filt)
        br.arm(np.zeros(6))
        self.assertIsNone(br._q_filt)

        # CLI parsing for damping / filter / deadzone flags.
        args = teleop_collect.build_parser().parse_args([
            "--leader-damping-mw", "650,650,550,400,400,350,0",
            "--leader-filter-alpha", "0.45",
            "--leader-deadzone-deg", "0.3",
        ])
        self.assertEqual(teleop_collect._parse_damping_cli(args.leader_damping_mw), [650, 650, 550, 400, 400, 350, 0])
        self.assertAlmostEqual(args.leader_filter_alpha, 0.45)
        self.assertAlmostEqual(args.leader_deadzone_deg, 0.3)
        self.assertEqual(teleop_collect._parse_damping_cli("500"), 500)
        with self.assertRaises(teleop_collect.StartupGateError):
            teleop_collect._parse_damping_cli("-10")
        rc_bad = teleop_collect.main(["--sim-only", "--leader-damping-mw", "bad"])
        self.assertEqual(rc_bad, 2)

    def test_damped_near_zero_bit0_and_fault_bits_fail_closed(self) -> None:
        from types import SimpleNamespace

        class _FakeDampBus:
            def __init__(self):
                self.mon = {i: SimpleNamespace(angle_deg=float(i * 5.0 + 2.0), reliable=True, status=1 if i < 6 else 0) for i in range(7)}
                self.raw_vals = {i: -0.1 for i in range(7)}

            def set_loss_threshold(self, t): pass
            def ping(self, sid): return True
            def unlock(self, sid): pass
            def reset_multi_turn(self, sid): pass
            def set_stop_mode(self, sid, mode, power): pass
            def sync_monitor(self, sids): return {sid: self.mon[sid] for sid in sids}
            def read_raw_angle(self, sid): return self.raw_vals[sid]
            def close(self): pass

        bus = _FakeDampBus()
        rdr = LeaderArmReader("/dev/ttyUSB0", 1_000_000, list(range(7)), bus=bus, damping_power_mw=500)
        rdr.connect()

        # Near-zero reliable=False with status=1 (BIT0 executing damping) on damped ID 1 succeeds.
        bus.mon[1] = SimpleNamespace(angle_deg=-5.0, reliable=False, status=1)
        bus.raw_vals[1] = -0.12
        sm_ok = rdr.read()
        self.assertTrue(sm_ok.ok)
        self.assertAlmostEqual(float(sm_ok.positions_deg[1]), -0.12, places=6)

        # Any fault bit (BIT1=2, BIT2=4, BIT0+BIT2=5, BIT7=0x80) still fails closed.
        for bad_st in (2, 4, 5, 0x80):
            bus.mon[1] = SimpleNamespace(angle_deg=-0.1, reliable=False, status=bad_st)
            sm_bad = rdr.read()
            self.assertFalse(sm_bad.ok, f"status={bad_st} must fail closed")
            self.assertEqual(sm_bad.error, "servo_1_stale")

        # Unlocked gripper axis (ID 6, damping=0) with status=1 still fails closed.
        bus.mon[1] = SimpleNamespace(angle_deg=5.0, reliable=True, status=1)
        bus.mon[6] = SimpleNamespace(angle_deg=0.0, reliable=False, status=1)
        bus.raw_vals[6] = 0.0
        sm_grip = rdr.read()
        self.assertFalse(sm_grip.ok)
        self.assertEqual(sm_grip.error, "servo_6_stale")

    def test_run_live_announces_fault_hold_and_recovers_with_a_key(self) -> None:
        import contextlib
        import io
        import json
        import tempfile
        import time
        import yaml

        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text(json.dumps(_map_payload()), encoding="utf-8")
            cfg = dict(yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8")))
            cfg["teleop"] = {
                **dict(cfg.get("teleop") or {}),
                "map_path": str(mpath),
                "poll_hz": 50.0,
                "disconnect_timeout_s": 0.02,
            }

            class _FakeLeader:
                def __init__(self, *a, **k):
                    self.calls = 0

                def connect(self): pass
                def close(self): pass

                def read(self):
                    self.calls += 1
                    # Ticks 1..2: OK (aligned at 0 deg)
                    # Ticks 3..5: leader stale fault (> disconnect_timeout_s=0.02s triggers FAULT_HOLD)
                    # Ticks 6..8: leader OK again -> A key triggers recovery
                    if 3 <= self.calls <= 5:
                        if self.calls == 4:
                            time.sleep(0.03)
                        return type("S", (), {"ok": False, "positions_deg": None, "error": "servo_1_stale"})()
                    return type("S", (), {"ok": True, "positions_deg": np.array([0.0, 0, 0, 0, 0, 0, 30.0]), "error": ""})()

            class _FakeTapCam:
                def get_frame(self):
                    time.sleep(0.01)
                    return np.zeros((480, 848, 3), np.uint8), np.full((480, 848), 400, np.uint16)
                def warm_up(self, n): pass
                def set_tap(self, fn): pass
                def close(self): pass

            class _FakePlanner:
                lo = np.full(6, -2.5); hi = np.full(6, 2.5)
                finger_pts = None; housing_pts = None
                def fk_tcp(self, q): return teleop_collect._FakeIK().fk_tcp(q)
                class _P:
                    def solve_ik_checked(self, T, seed, m): return np.zeros(6), "ok"
                    def margin_deg(self, q): return 20.0
                    def task_sv_min(self, q): return 0.25
                _planner = _P()

            class _FakeRunner:
                def __init__(self, *a, camera=None, **k):
                    self.camera = camera
                    self.ik = _FakePlanner()
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9] * 6
                    self._ready_cfg = {}
                    self.estop = type("E", (), {"latched": False})()
                    gd = teleop_collect._FakeGripper()
                    gd._trace = teleop_collect._FakeTrace()
                    self.grasp_driver = gd
                    self.controller = type("C", (), {"_smooth_stream": teleop_collect._FakeStream()})()
                def connect_and_ready(self): pass
                def _read_cached_q(self): return np.zeros(6)
                def _wait_stream_cut(self, *a, **k): pass
                def close(self, *, direct_to_rest=False):
                    seen["direct_to_rest"] = bool(direct_to_rest)
                    if self.camera is not None:
                        self.camera.close()

            class _FakeRec:
                def __init__(self, *a, **k): self.enabled = True; self.disabled_reason = ""
                def begin_episode(self, **k): return "ep_test"
                def push_demo_frame(self, *a, **k): return True
                def end_episode(self, *a, **k): pass
                def close(self, **k): pass

            class _FakeArmPl:
                def _ensure_collision_model(self): return True
                def _collision_check_q(self, *a, **k): return []

            keys = {6: "a", 8: "q"}
            buf = io.StringIO()
            args = teleop_collect.build_parser().parse_args(["--live"])
            with contextlib.redirect_stdout(buf):
                rc = teleop_collect.run_live(
                    args, cfg, max_loops=8,
                    hw_factories={
                        "check_can": lambda iface="can0": None,
                        "resolve_backend": lambda *a: "cpp",
                        "open_wrist_camera": lambda *a, **k: _FakeTapCam(),
                        "load_hand_eye": lambda: np.eye(4),
                        "LiveHandServoRunner": _FakeRunner,
                        "ArmPlanner": _FakeArmPl,
                        "DatasetRecorder": _FakeRec,
                        "LeaderArmReader": _FakeLeader,
                        "move_ready": lambda *a, **k: None,
                        "read_key": lambda i: keys.get(i),
                    },
                )
            self.assertEqual(rc, 0)
            out_text = buf.getvalue()
            self.assertIn("[teleop][HOLD]", out_text)
            self.assertIn("servo_1_stale", out_text)
            self.assertIn("recovered from FAULT_HOLD", out_text)

    def test_wall_slide_auto_align_drift_and_space_q_workflow(self) -> None:
        import contextlib
        import io
        import json
        import tempfile
        import time
        import yaml

        # 1. wall_slide_mode: per-axis joint clamp & z_floor sliding stay ACTIVE.
        cal = JointMapCalibration(_map_payload())
        cfg_ws = parse_teleop_config({
            "enabled": True,
            "vel_scale": 0.60,
            "joint_margin_deg": 2.0,
            "floor_extra_margin_m": 0.010,
            "wall_slide_mode": True,
            "chunk_min_duration_s": 0.08,
        })
        self.assertTrue(cfg_ws.wall_slide_mode)
        self.assertAlmostEqual(cfg_ws.chunk_min_duration_s, 0.08)

        def fk_wall(q):
            T = _fk(q)
            # Pushing J2 > 0.01 rad dips below z_floor; J1 remains completely safe.
            if float(q[1]) > 0.01:
                T[2, 3] = 0.005
            return T

        br = TeleopSafetyBridge(
            cfg_ws, cal,
            joint_lo=[-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
            joint_hi=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            fk_tcp_fn=fk_wall,
        )
        br.arm(np.zeros(6))
        out0 = br.update([0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.0)
        self.assertEqual(out0.state, "ACTIVE")
        # Push J4 past -1.0 rad (-57.3 deg) while moving J1 -> J4 clamped, J1 moves, stays ACTIVE!
        out_j4 = br.update([5.0, 0, 0, -80.0, 0, 0, 30], np.zeros(6), now=1.02)
        self.assertEqual(out_j4.state, "ACTIVE")
        self.assertTrue(out_j4.recording_allowed)
        self.assertIn("joint_limit", out_j4.violations)
        self.assertGreater(float(out_j4.q_cmd[0]), 0.0)
        self.assertGreaterEqual(float(out_j4.q_cmd[3]), -1.0 + math.radians(2.0) - 1e-6)
        # Push J2 deep below z_floor while moving J1 -> J1 slides safely, stays ACTIVE, reports z_floor!
        q_before_wall = out_j4.q_cmd.copy()
        out_z = br.update([12.0, 30.0, 0, 0, 0, 0, 30], q_before_wall, now=1.04)
        self.assertEqual(out_z.state, "ACTIVE")
        self.assertTrue(out_z.recording_allowed)
        self.assertIn("z_floor", out_z.violations)
        self.assertGreater(float(out_z.q_cmd[0]), float(q_before_wall[0]))
        self.assertLessEqual(float(out_z.q_cmd[1]), 0.01 + 1e-6)

        # 2. step_auto_align tolerates slow cumulative drift (>15 deg) but cancels on sudden >25 deg yank.
        br2 = TeleopSafetyBridge(cfg_ws, cal, joint_lo=[-1.5] * 6, joint_hi=[1.5] * 6, fk_tcp_fn=_fk)
        br2.arm(np.zeros(6))
        sess2 = TeleopCollectSession(
            bridge=br2, recorder=teleop_collect._FakeRecorder(),
            stream=teleop_collect._FakeStream(), grasp_driver=teleop_collect._FakeGripper(),
            ik=teleop_collect._FakeIK(), teleop_cfg=cfg_ws,
        )
        self.assertTrue(sess2.enable_auto_align([30.0, 0, 0, 0, 0, 0, 30.0]))
        for step_i in range(4):
            # 6 deg per tick = 24 deg total cumulative drift (>15 deg old limit), should stay active.
            sess2.step_auto_align([30.0 + (step_i + 1) * 6.0, 0, 0, 0, 0, 0, 30.0], np.zeros(6), now=2.0 + step_i * 0.02)
            self.assertTrue(sess2.auto_align_active)
        # Sudden 30 deg single-tick yank cancels auto-align safely.
        out_yank = sess2.step_auto_align([85.0, 0, 0, 0, 0, 0, 30.0], np.zeros(6), now=2.2)
        self.assertFalse(sess2.auto_align_active)
        self.assertEqual(out_yank.reason, "auto_align_leader_moved")

        # 3. Simplified Space toggle (start+record -> freeze) + Q (auto-save + joint-space return).
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text(json.dumps(_map_payload()), encoding="utf-8")
            cfg = dict(yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8")))
            cfg["teleop"] = {**dict(cfg.get("teleop") or {}), "map_path": str(mpath), "poll_hz": 50.0}
            seen = {"ended_ok": None, "joint_ret": False, "direct_to_rest": None}

            class _FakeLeader:
                def __init__(self, *a, **k):
                    self.n = 0
                def connect(self): pass
                def close(self): pass
                def read(self):
                    self.n += 1
                    # Start unaligned (20 deg) on tick 1 so Space initiates auto-align,
                    # then converge within engage_tol_deg on tick 2+.
                    deg0 = 20.0 if self.n == 1 else 2.0
                    return type("S", (), {"ok": True, "positions_deg": np.array([deg0, 0, 0, 0, 0, 0, 30.0]), "error": ""})()

            class _FakeTapCam:
                def __init__(self): self.tap = None
                def get_frame(self):
                    time.sleep(0.01)
                    return np.zeros((480, 848, 3), np.uint8), np.full((480, 848), 400, np.uint16)
                def warm_up(self, n): pass
                def set_tap(self, fn): self.tap = fn
                def close(self): pass

            class _FakePlanner:
                lo = np.full(6, -2.5); hi = np.full(6, 2.5)
                finger_pts = None; housing_pts = None
                def fk_tcp(self, q): return teleop_collect._FakeIK().fk_tcp(q)
                class _P:
                    def solve_ik_checked(self, T, seed, m): return np.zeros(6), "ok"
                    def margin_deg(self, q): return 20.0
                    def task_sv_min(self, q): return 0.25
                _planner = _P()

            class _FakeRunner:
                def __init__(self, *a, camera=None, **k):
                    self.camera = camera
                    self.ik = _FakePlanner()
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9] * 6
                    self._ready_cfg = {}
                    self.estop = type("E", (), {"latched": False})()
                    gd = teleop_collect._FakeGripper()
                    gd._trace = teleop_collect._FakeTrace()
                    self.grasp_driver = gd
                    self.controller = type("C", (), {"_smooth_stream": teleop_collect._FakeStream()})()
                def connect_and_ready(self): pass
                def _read_cached_q(self): return np.zeros(6)
                def _wait_stream_cut(self, *a, **k): pass
                def close(self, *, direct_to_rest=False):
                    seen["direct_to_rest"] = bool(direct_to_rest)
                    if self.camera is not None:
                        self.camera.close()

            class _FakeRec:
                def __init__(self, *a, **k): self.enabled = True; self.disabled_reason = ""
                def begin_episode(self, **k): return "ep_space_test"
                def push_demo_frame(self, *a, **k): return True
                def end_episode(self, eid, **k): seen["ended_ok"] = k.get("ok")
                def discard_episode(self, eid): seen["ended_ok"] = "discarded"
                def close(self, **k): pass

            class _FakeArmPl:
                def _ensure_collision_model(self): return True
                def _collision_check_q(self, *a, **k): return []

            tap_cam = _FakeTapCam()

            def _read_key(loop_i):
                if loop_i == 1:
                    return " "  # start align -> auto-record
                if loop_i == 3 and tap_cam.tap is not None:
                    # Push one synthetic frame so recorded_frames > 0
                    tap_cam.tap(np.zeros((480, 848, 3), np.uint8), None, {"tap_seq": 1, "t_mono_arrival": 1.0}, 1.0)
                    return None
                if loop_i == 4:
                    return " "  # freeze
                if loop_i == 5:
                    return "q"  # save + joint-space return
                return None

            buf = io.StringIO()
            args = teleop_collect.build_parser().parse_args(["--live"])
            with contextlib.redirect_stdout(buf):
                rc = teleop_collect.run_live(
                    args, cfg, max_loops=7,
                    hw_factories={
                        "check_can": lambda iface="can0": None,
                        "resolve_backend": lambda *a: "cpp",
                        "open_wrist_camera": lambda *a, **k: tap_cam,
                        "load_hand_eye": lambda: np.eye(4),
                        "LiveHandServoRunner": _FakeRunner,
                        "ArmPlanner": _FakeArmPl,
                        "DatasetRecorder": _FakeRec,
                        "LeaderArmReader": _FakeLeader,
                        "move_ready": lambda *a, **k: None,
                        "joint_return_ready": lambda: (seen.__setitem__("joint_ret", True) or True),
                        "read_key": _read_key,
                    },
                )
            self.assertEqual(rc, 0)
            out_s = buf.getvalue()
            self.assertIn("[teleop][FREEZE]", out_s)
            self.assertFalse(seen["joint_ret"], "Q exit must skip ready and return direct_to_rest")
            self.assertTrue(seen["direct_to_rest"])
            self.assertTrue(seen["ended_ok"])

    def test_continuous_unwrap_no_360_flip_on_j3_past_180(self):
        # Match real RS J2/J3 URDF [0, pi] with J3 direction=-1 and symmetric
        # leader_range_deg=[-120, 120]: bending leader past -180 deg must clamp
        # at upper limit (~178 deg), never wrap +360 deg into lower limit (+2 deg).
        payload = _map_payload()
        payload["joints"][1]["leader_range_deg"] = [-120.2, 119.8]
        payload["joints"][2]["direction"] = -1.0
        payload["joints"][2]["leader_range_deg"] = [-120.2, 119.8]
        cal = JointMapCalibration(payload)
        cfg = parse_teleop_config({
            "enabled": True,
            "wall_slide_mode": True,
            "joint_margin_deg": 2.0,
            "vel_scale": 0.70,
            "max_lead_deg": 5.0,
        })
        lo = [-2.8, 0.0, 0.0, -1.57, -1.57, -3.14]
        hi = [2.8, math.pi, math.pi, 1.57, 1.57, 3.14]
        br = TeleopSafetyBridge(cfg, cal, joint_lo=lo, joint_hi=hi, fk_tcp_fn=_fk)
        q_start = np.array([0.0, math.radians(90.0), math.radians(170.0), 0.0, 0.0, 0.0])
        br.arm(q_start)
        t = 1.0
        q_cur = q_start.copy()
        for raw_j3 in (-172.0, -179.5, -181.1, -203.0, -244.9):
            out = br.update([0.0, 90.0, raw_j3, 0.0, 0.0, 0.0, 30.0], q_cur, now=t)
            self.assertEqual(out.state, "ACTIVE")
            self.assertGreaterEqual(math.degrees(float(out.q_cmd[2])), 169.9)
            self.assertLessEqual(math.degrees(float(out.q_cmd[2])), 178.1)
            q_cur = out.q_cmd.copy()
            t += 0.02

    def test_max_lead_deg_caps_windup_and_sheds_lead_on_reversal(self):
        cal = JointMapCalibration(_map_payload())
        cfg = parse_teleop_config({
            "enabled": True,
            "wall_slide_mode": True,
            "vel_scale": 0.70,
            "max_lead_deg": 5.0,
        })
        br = TeleopSafetyBridge(cfg, cal, joint_lo=[-2.5] * 6, joint_hi=[2.5] * 6, fk_tcp_fn=_fk)
        q_cur = np.zeros(6)
        br.arm(q_cur)
        br.update([0, 0, 0, 0, 0, 0, 30], q_cur, now=1.0)
        # Hold q_follower stationary while pulling leader +40 deg for 30 ticks:
        # q_safe must stay capped near max_lead_deg (~5.8 deg on J1..J3), not wind up 15+ deg.
        t = 1.02
        for _ in range(30):
            out = br.update([40.0, 40.0, 0, 0, 0, 0, 30], q_cur, now=t)
            t += 0.02
        self.assertLessEqual(math.degrees(float(out.q_cmd[0] - q_cur[0])), 6.2)
        self.assertLessEqual(math.degrees(float(out.q_cmd[1] - q_cur[1])), 6.2)
        # Reversing leader past q_cur immediately sheds opposite-sign phantom lead.
        out_rev = br.update([-10.0, -10.0, 0, 0, 0, 0, 30], q_cur, now=t)
        self.assertLess(float(out_rev.q_cmd[0]), float(q_cur[0]))
        self.assertLess(float(out_rev.q_cmd[1]), float(q_cur[1]))

    def test_step_auto_align_updates_last_leader_raw(self):
        cal = JointMapCalibration(_map_payload())
        tc = parse_teleop_config({"enabled": True, "wall_slide_mode": True})
        br = TeleopSafetyBridge(tc, cal, joint_lo=teleop_collect._FakeIK.lo, joint_hi=teleop_collect._FakeIK.hi, fk_tcp_fn=teleop_collect._FakeIK().fk_tcp)
        br.arm(np.zeros(6))
        sess = TeleopCollectSession(
            bridge=br,
            recorder=teleop_collect._FakeRecorder(),
            stream=teleop_collect._FakeStream(),
            grasp_driver=teleop_collect._FakeGripper(),
            ik=teleop_collect._FakeIK(),
            teleop_cfg=tc,
        )
        sess.enable_auto_align([15.0, 0, 0, 0, 0, 0, 30.0])
        sess.step_auto_align([15.0, 0, 0, 0, 0, 0, 30.0], np.zeros(6), now=1.0)
        self.assertIsNotNone(sess.last_leader_raw)
        self.assertAlmostEqual(float(sess.last_leader_raw[0]), 15.0, places=5)

    def test_one_euro_and_soft_deadzone_suppress_hand_tremor(self):
        cal = JointMapCalibration(_map_payload())
        cfg = parse_teleop_config({
            "enabled": True,
            "wall_slide_mode": True,
            "vel_scale": 0.70,
            "leader_damping_power_mw": [3000, 3600, 3000, 2200, 1800, 1600, 0],
            "leader_one_euro_min_cutoff": 1.2,
            "leader_one_euro_beta": 3.0,
            "leader_deadzone_deg": 0.45,
        })
        self.assertEqual(cfg.leader_damping_power_mw, (3000, 3600, 3000, 2200, 1800, 1600, 0))
        br = TeleopSafetyBridge(cfg, cal, joint_lo=[-2.5] * 6, joint_hi=[2.5] * 6, fk_tcp_fn=_fk)
        q_cur = np.zeros(6)
        br.arm(q_cur)
        br.update([0, 0, 0, 0, 0, 0, 30], q_cur, now=1.0)
        # Inject 8 Hz +/-0.6 deg human hand tremor around 0 deg: denoiser + soft
        # deadzone must hold output virtually stationary (peak < 0.15 deg).
        peak_deg = 0.0
        t = 1.02
        for k in range(50):
            tremor = 0.6 * math.sin(2.0 * math.pi * 8.0 * (k * 0.02))
            out = br.update([tremor, -tremor, 0, 0, 0, 0, 30.0 + 0.05 * tremor], q_cur, now=t)
            peak_deg = max(peak_deg, math.degrees(float(np.max(np.abs(out.q_cmd)))))
            t += 0.02
        self.assertLess(peak_deg, 0.15)
        # Intentional steady move (+25 deg) must still track cleanly past deadzone.
        for _ in range(30):
            out = br.update([25.0, 0, 0, 0, 0, 0, 30.0], q_cur, now=t)
            q_cur = out.q_cmd.copy()
            t += 0.02
        self.assertGreater(math.degrees(float(out.q_cmd[0])), 15.0)

    def test_gripper_leader_open_ratio_and_max_rad_cap(self):
        # Map trigger travel 0.1..54.0 deg with follower limit 0..5.3 rad.
        payload = _map_payload()
        payload["joints"][6]["leader_closed_deg"] = 0.1
        payload["joints"][6]["leader_open_deg"] = 54.0
        payload["joints"][6]["leader_range_deg"] = [-10.0, 64.0]
        payload["joints"][6]["follower_limit_rad"] = [0.0, 5.3]
        cal = JointMapCalibration(payload)

        # Default (ratio=1.0, max_rad=None) stays backward-compatible.
        _, g_default_full = cal.map_leader([0, 0, 0, 0, 0, 0, 54.0])
        self.assertAlmostEqual(g_default_full, 5.3, places=6)

        # Configured ergonomic open ratio (0.65 -> full open at ~35.1 deg) + hard cap 4.75 rad.
        cfg = parse_teleop_config({
            "enabled": True,
            "gripper_leader_open_ratio": 0.65,
            "gripper_open_max_rad": 4.75,
        })
        br = TeleopSafetyBridge(cfg, cal, joint_lo=[-2.5] * 6, joint_hi=[2.5] * 6, fk_tcp_fn=_fk)
        br.arm(np.zeros(6))
        out_closed = br.update([0, 0, 0, 0, 0, 0, 0.1], np.zeros(6), now=1.0)
        self.assertAlmostEqual(out_closed.grip_rad, 0.0, places=6)
        half_deg = 0.1 + 0.5 * 0.65 * (54.0 - 0.1)
        out_half = br.update([0, 0, 0, 0, 0, 0, half_deg], np.zeros(6), now=1.02)
        self.assertAlmostEqual(out_half.grip_rad, 0.5 * 4.75, places=5)
        full_comfortable_deg = 0.1 + 0.65 * (54.0 - 0.1)
        out_comfort = br.update([0, 0, 0, 0, 0, 0, full_comfortable_deg], np.zeros(6), now=1.04)
        self.assertAlmostEqual(out_comfort.grip_rad, 4.75, places=6)
        # Pulling all the way to mechanical stop (54 deg) must remain hard-capped at 4.75 rad.
        out_wide = br.update([0, 0, 0, 0, 0, 0, 54.0], np.zeros(6), now=1.06)
        self.assertAlmostEqual(out_wide.grip_rad, 4.75, places=6)

        # Fail-closed validation on invalid ratio / cap.
        for bad in (
            {"gripper_leader_open_ratio": 0.2},
            {"gripper_leader_open_ratio": 1.2},
            {"gripper_leader_open_ratio": True},
            {"gripper_open_max_rad": 0.1},
            {"gripper_open_max_rad": 5.6},
            {"gripper_open_max_rad": False},
        ):
            with self.assertRaises(ValueError):
                parse_teleop_config(bad)

    def test_hover_lock_pinch_hold_precision_and_inertia_acc_caps(self):
        cal = JointMapCalibration(_map_payload())
        cfg = parse_teleop_config({
            "enabled": True,
            "wall_slide_mode": True,
            "vel_scale": 0.45,
            "max_joint_acc_arm": 1.4,
            "max_joint_acc_wrist": 2.0,
            "leader_one_euro_min_cutoff": 0.8,
            "leader_one_euro_beta": 2.0,
            "leader_deadzone_deg": 0.45,
            "hover_lock_arm_deg": 1.2,
            "hover_lock_wrist_deg": 1.6,
            "hover_lock_hold_s": 0.15,
            "pinch_hold_s": 0.25,
            "precision_scale": 0.40,
        })
        br = TeleopSafetyBridge(cfg, cal, joint_lo=[-2.5] * 6, joint_hi=[2.5] * 6, fk_tcp_fn=_fk)
        sess = TeleopCollectSession(
            bridge=br,
            recorder=teleop_collect._FakeRecorder(),
            stream=teleop_collect._FakeStream(),
            grasp_driver=teleop_collect._FakeGripper(),
            ik=teleop_collect._FakeIK(),
            teleop_cfg=cfg,
        )
        self.assertEqual(sess.max_joint_acc_vec, [1.4, 1.4, 1.4, 2.0, 2.0, 2.0])

        q_cur = np.zeros(6)
        br.arm(q_cur)
        br.update([0, 0, 0, 0, 0, 0, 30.0], q_cur, now=1.0)
        # 1) Hover lock: +/-0.9 deg arm & +/-1.3 deg wrist wobble stays locked at 0.
        t = 1.02
        for _ in range(10):
            out = br.update([0.9, -0.9, 0.8, 1.3, -1.3, 1.2, 30.0], q_cur, now=t)
            self.assertAlmostEqual(float(np.max(np.abs(out.q_cmd))), 0.0, places=9)
            t += 0.02
        # 2) Pinch-hold: rapid gripper squeeze suppresses <=4 deg wrist (J4..J6) wobble,
        # while larger intentional wrist turns (>4 deg) ramp smoothly without a step jump.
        out_pinch = br.update([0, 0, 0, 3.5, -3.5, 3.0, 5.0], q_cur, now=t)
        self.assertAlmostEqual(float(np.max(np.abs(out_pinch.q_cmd[3:6]))), 0.0, places=9)
        for step_p in range(1, 5):
            out_pinch_ramp = br.update([0, 0, 0, 14.0, 0, 0, 5.0], q_cur, now=t + 0.02 * step_p)
        self.assertGreater(math.degrees(float(out_pinch_ramp.q_cmd[3])), 0.5)
        self.assertLess(math.degrees(float(out_pinch_ramp.q_cmd[3])), 10.0)
        t += 0.35
        # 3) Precision mode (0.40x): moving leader +20 deg moves follower <= ~8 deg.
        self.assertTrue(br.toggle_precision_mode(True))
        for _ in range(40):
            out_p = br.update([20.0, 0, 0, 0, 0, 0, 5.0], q_cur, now=t)
            q_cur = out_p.q_cmd.copy()
            t += 0.02
        j1_deg = math.degrees(float(out_p.q_cmd[0]))
        self.assertGreater(j1_deg, 4.0)
        self.assertLess(j1_deg, 9.0)
        self.assertFalse(br.toggle_precision_mode(False))

    def test_cruise_brake_mode_tracks_fast_human_swing_with_safe_stop_tail(self):
        from utils.hand_servo_core import plan_teleop_cruise_brake_chunk

        cal = JointMapCalibration(_map_payload())
        cfg = parse_teleop_config({
            "enabled": True,
            "wall_slide_mode": True,
            "cruise_brake_mode": True,
            "vel_scale": 0.95,
            "max_joint_vel": [1.5, 1.5, 1.5, 2.0, 2.0, 2.0],
            "max_joint_acc_arm": 5.5,
            "max_joint_acc_wrist": 7.0,
            "max_lead_deg": 18.0,
            "leader_one_euro_min_cutoff": 2.5,
            "leader_one_euro_beta": 10.0,
            "leader_deadzone_deg": 0.20,
        })
        self.assertEqual(cfg.max_joint_vel, (1.5, 1.5, 1.5, 2.0, 2.0, 2.0))
        self.assertTrue(cfg.cruise_brake_mode)
        for bad in (
            {"max_joint_vel": [1.5, 1.5]},
            {"max_joint_vel": [3.0, 1.5, 1.5, 2.0, 2.0, 2.0]},
            {"max_joint_vel": [0.1, 1.5, 1.5, 2.0, 2.0, 2.0]},
            {"cruise_brake_mode": "yes"},
        ):
            with self.assertRaises(ValueError):
                parse_teleop_config(bad)

        lo = [-2.5] * 6
        hi = [2.5] * 6
        br = TeleopSafetyBridge(cfg, cal, joint_lo=lo, joint_hi=hi, fk_tcp_fn=_fk)
        q0 = np.zeros(6)
        qd0 = np.zeros(6)
        qdd0 = np.zeros(6)
        br.arm(q0)
        br.update([0, 0, 0, 0, 0, 0, 30.0], q0, now=1.0)

        max_vel_deg = 0.0
        t_reach_58 = None
        for step in range(1, 65):  # 1.28 s at 50 Hz
            dt_t = step * 0.02
            s = min(1.0, dt_t / 0.80)
            leader_j2 = 60.0 * (10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5)
            out = br.update([0.0, leader_j2, 0.0, 0.0, 0.0, 0.0, 30.0], q0, now=1.0 + dt_t)
            self.assertEqual(out.state, "ACTIVE")
            ch = plan_teleop_cruise_brake_chunk(
                q0, qd0, qdd0, out.q_cmd,
                qd_goal=br.last_qd_target,
                dt=0.01,
                max_joint_vel=cfg.max_joint_vel,
                max_joint_acc_vec=[5.5, 5.5, 5.5, 7.0, 7.0, 7.0],
                vel_scale=cfg.vel_scale,
                joint_lo=lo,
                joint_hi=hi,
            )
            self.assertTrue(ch["ok"])
            self.assertTrue(np.allclose(ch["V"][-1], 0.0, atol=1e-9))
            self.assertTrue(np.allclose(ch["A"][-1], 0.0, atol=1e-9))
            self.assertGreaterEqual(ch["duration_s"], 0.14)
            idx = min(2, len(ch["Q"]) - 1)
            q0, qd0, qdd0 = ch["Q"][idx], ch["V"][idx], ch["A"][idx]
            max_vel_deg = max(max_vel_deg, abs(math.degrees(float(qd0[1]))))
            if t_reach_58 is None and math.degrees(float(q0[1])) >= 58.0:
                t_reach_58 = dt_t
        self.assertIsNotNone(t_reach_58)
        self.assertLessEqual(float(t_reach_58), 1.05)
        self.assertGreaterEqual(max_vel_deg, 70.0)
        self.assertAlmostEqual(math.degrees(float(q0[1])), 60.0, delta=0.8)


class TeleopSimWebTests(unittest.TestCase):
    def test_cpp_500hz_tracking_safety_and_http_ui(self) -> None:
        import json
        import time
        import urllib.error
        import urllib.request
        import teleop_sim_web

        rt = teleop_sim_web.TeleopCppSimRuntime()
        try:
            rt.handle_control({"action": "align_ready"})
            st0 = rt.step_once()
            self.assertEqual(st0["state"], "ACTIVE")
            self.assertEqual(st0["overruns"], 0)
            self.assertEqual(st0["gil_acquires"], 0)

            q0 = np.asarray(st0["q_meas"], dtype=np.float64)
            ld = np.asarray(st0["leader_deg"], dtype=np.float64)
            ld[0] += 8.0
            ld[4] += 10.0  # official RS J5 direction = -1.0 -> follower moves negative
            ld[6] = float(rt.joint_map.joints[6]["leader_open_deg"])
            rt.handle_control({"action": "set_leader", "leader_deg": ld.tolist()})
            for _ in range(40):
                st = rt.step_once()
                time.sleep(0.02)
            q1 = np.asarray(st["q_meas"], dtype=np.float64)
            self.assertGreater(q1[0] - q0[0], math.radians(4.5))
            self.assertLess(q1[4] - q0[4], -math.radians(5.5))
            self.assertGreater(st["grip_pos_rad"], 4.0)
            self.assertEqual(st["overruns"], 0)
            self.assertEqual(st["gil_acquires"], 0)

            # Table floor intercept
            rt.handle_control({"action": "align_ready"})
            rt.step_once()
            rt.handle_control({"action": "test_table_hit"})
            caught = ""
            for _ in range(160):
                st = rt.step_once()
                if st.get("caught_violation"):
                    caught = st["caught_violation"]
                    if "z_floor" in caught:
                        break
                time.sleep(0.02)
            self.assertIn("z_floor", caught)

            # Disconnect fault hold
            rt.handle_control({"action": "recover"})
            rt.step_once()
            rt.handle_control({"action": "test_disconnect"})
            for _ in range(15):
                st = rt.step_once()
                if st["state"] == "FAULT_HOLD":
                    break
                time.sleep(0.02)
            self.assertEqual(st["state"], "FAULT_HOLD")

            # HTTP UI loopback contract + token guard
            rt.handle_control({"action": "recover"})
            with teleop_sim_web.TeleopSimUIServer(
                host="127.0.0.1",
                port=0,
                state_provider=rt.state,
                control_handler=rt.handle_control,
                urdf_assets=rt.urdf_assets,
                leader_urdf_assets=rt.leader_urdf_assets,
            ) as srv:
                html = urllib.request.urlopen(srv.url + "/", timeout=3.0).read().decode("utf-8")
                self.assertIn("reBot Arm 102", html)
                manifest = json.loads(urllib.request.urlopen(srv.url + "/api/urdf_manifest", timeout=3.0).read().decode("utf-8"))
                self.assertGreaterEqual(int(manifest["link_count"]), 8)
                l_manifest = json.loads(urllib.request.urlopen(srv.url + "/api/leader_urdf_manifest", timeout=3.0).read().decode("utf-8"))
                self.assertEqual((l_manifest["link_count"], l_manifest["visual_count"], l_manifest["mesh_count"]), (9, 9, 9))
                l_stl = urllib.request.urlopen(srv.url + "/api/leader_stl/base_link", timeout=3.0).read()
                self.assertGreater(len(l_stl), 84)
                state_json = json.loads(urllib.request.urlopen(srv.url + "/api/state", timeout=3.0).read().decode("utf-8"))
                self.assertIn("link_poses", state_json)
                self.assertEqual(len(state_json["leader_link_poses"]), 9)
                self.assertIn("link7_left", state_json["leader_link_poses"])
                self.assertIn("link7_right", state_json["leader_link_poses"])
                l6_before = list(state_json["leader_link_poses"]["link6"][:3])

                bad_req = urllib.request.Request(
                    srv.url + "/api/control",
                    data=json.dumps({"action": "align_ready"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req, timeout=3.0)
                self.assertEqual(ctx.exception.code, 403)

                ok_req = urllib.request.Request(
                    srv.url + "/api/control",
                    data=json.dumps({"action": "set_params", "j1_zero_mode": "table", "vel_scale": 0.45}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-Token": srv.token},
                    method="POST",
                )
                resp = json.loads(urllib.request.urlopen(ok_req, timeout=3.0).read().decode("utf-8"))
                self.assertTrue(resp["ok"])
                self.assertEqual(resp["state"]["j1_zero_mode"], "table")
                self.assertAlmostEqual(float(resp["state"]["vel_scale"]), 0.45, places=5)
                l6_after = list(resp["state"]["leader_link_poses"]["link6"][:3])
                self.assertGreater(float(np.linalg.norm(np.array(l6_after) - np.array(l6_before))), 0.01)
        finally:
            rt.close()


class TeleopSafetyRegressions20261208Tests(unittest.TestCase):
    def _bridge(self, cfg_raw=None, fk=None):
        cfg = parse_teleop_config({"enabled": True, "max_tilt_deg": 135.0, **(cfg_raw or {})})
        return TeleopSafetyBridge(
            cfg, JointMapCalibration(_map_payload()), joint_lo=[-3.0] * 6, joint_hi=[3.0] * 6,
            fk_tcp_fn=(fk or _fk),
        )

    def test_t10_dataset_gate_selftest(self):
        import subprocess
        proc = subprocess.run(
            [sys.executable, str(DEVARM / "scripts" / "checks" / "teleop_dataset_gate_offline_check.py"), "--selftest"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(0, proc.returncode, proc.stderr)
        self.assertIn("SELFTEST PASS", proc.stdout)

    def test_t1_record_grid_60hz_and_post_stall_no_catchup_burst(self):
        tc = parse_teleop_config({"enabled": True, "record_fps": 30.0})
        br = TeleopSafetyBridge(tc, JointMapCalibration(_map_payload()), joint_lo=teleop_collect._FakeIK.lo, joint_hi=teleop_collect._FakeIK.hi, fk_tcp_fn=teleop_collect._FakeIK().fk_tcp)
        br.arm(np.zeros(6))
        sess = TeleopCollectSession(bridge=br, recorder=teleop_collect._FakeRecorder(), stream=teleop_collect._FakeStream(), grasp_driver=teleop_collect._FakeGripper(), ik=teleop_collect._FakeIK(), teleop_cfg=tc)
        sess.start_episode(placement_slot="G1")
        sess.execute_sample([0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=99.9)
        sess.begin_recording()
        img = np.zeros((8, 8, 3), np.uint8)
        accepted = []
        for i in range(600):
            t = 100.0 + i / 60.0
            if sess.handle_camera_frame(img, now=t, t_cam_mono=t):
                accepted.append(t)
        self.assertGreaterEqual(len(accepted), 285)
        fps = (len(accepted) - 1) / (accepted[-1] - accepted[0])
        self.assertGreaterEqual(fps, 29.5)
        self.assertLessEqual(fps, 30.5)
        dms = np.diff(accepted) * 1000.0
        self.assertGreaterEqual(float(dms.min()), 25.0)

        # A 200 ms input stall must not cause two immediate catch-up writes.
        stall_t = accepted[-1] + 0.200
        post = []
        for i in range(90):
            t = stall_t + i / 60.0
            if sess.handle_camera_frame(img, now=t, t_cam_mono=t):
                post.append(t)
        self.assertGreaterEqual(len(post), 20)
        self.assertGreaterEqual(float(np.diff(post).min() * 1000.0), 25.0)

    def test_t5_soft_deadzone_bypasses_j1_hard_freeze(self):
        def ramp(soft):
            br = self._bridge({
                "soft_deadzone_enabled": soft, "leader_deadzone_deg": 0.5,
                "cruise_brake_mode": True,
            })
            br.arm(np.zeros(6))
            vals = []
            for k in range(30):
                out = br.update([0.05 * k, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.0 + 0.02 * k)
                vals.append(float(np.degrees(out.q_cmd[0])))
            return np.asarray(vals)

        soft_vals = ramp(True)
        hard_vals = ramp(False)
        self.assertLessEqual(float(np.diff(soft_vals).max()), 0.051)
        self.assertGreater(float(np.diff(hard_vals).max()), 0.45)
        self.assertGreater(float(soft_vals[-1]), 0.80)


        # The execute/planner path must bypass the legacy J1 hard deadzone only
        # when the continuous soft deadzone is enabled.
        from unittest import mock
        calls = {}
        for soft in (True, False):
            tc = parse_teleop_config({
                "enabled": True, "soft_deadzone_enabled": soft, "leader_deadzone_deg": 0.28,
                "cruise_brake_mode": True, "max_tilt_deg": 135.0,
            })
            ik = teleop_collect._FakeIK()
            br = TeleopSafetyBridge(tc, JointMapCalibration(_map_payload()), joint_lo=ik.lo, joint_hi=ik.hi, fk_tcp_fn=ik.fk_tcp)
            br.arm(np.zeros(6))
            sess = TeleopCollectSession(bridge=br, recorder=teleop_collect._FakeRecorder(), stream=teleop_collect._FakeStream(), grasp_driver=teleop_collect._FakeGripper(), ik=ik, teleop_cfg=tc)
            sess.start_episode()
            sess.execute_sample([0, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.0)
            with mock.patch("utils.teleop_collect_flow.apply_j1_deadzone", side_effect=lambda qgoal, q0, hcfg: qgoal) as patched:
                sess.execute_sample([1, 0, 0, 0, 0, 0, 30], np.zeros(6), now=1.02)
            calls[soft] = patched.call_count
        self.assertEqual(calls[True], 0)
        self.assertEqual(calls[False], 1)

    def test_t6_raw_trigger_outer_zone_and_ramped_pinch_release(self):
        br = self._bridge({
            "pinch_hold_s": 0.20, "pinch_trigger_deg_s": 15.0,
            "pinch_release_ramp_s": 0.10, "gripper_leader_open_ratio": 0.65,
            "cruise_brake_mode": True,
        })
        br.arm(np.zeros(6))
        br.update([0, 0, 0, 0, 0, 0, 50.0], np.zeros(6), now=1.0)
        out = br.update([0, 0, 0, 3, 3, 3, 49.5], np.zeros(6), now=1.02)
        self.assertTrue(np.allclose(out.q_cmd[3:6], 0.0, atol=1e-12))
        vals = []
        for k in range(1, 18):
            t = 1.02 + k * 0.02
            out = br.update([0, 0, 0, 5, 5, 5, 49.5], np.zeros(6), now=t)
            vals.append(float(np.degrees(out.q_cmd[3])))
        inc = np.diff(vals)
        ramp_inc = inc[np.abs(inc) > 1e-9]
        self.assertTrue(np.all(ramp_inc <= 0.95 + 1e-9), ramp_inc)
        self.assertAlmostEqual(vals[-1], 5.0, places=6)
        with self.assertRaises(ValueError):
            parse_teleop_config({"pinch_trigger_deg_s": 0.5})
        with self.assertRaises(ValueError):
            parse_teleop_config({"pinch_release_ramp_s": -0.1})

    def test_t7_camera_box_high_tilt_low_box_and_upward_escape(self):
        R_low = np.array([
            [-0.5288118988975357, 0.37377348436629837, 0.7620048280483914],
            [-0.8338951222034359, -0.061631017185327874, -0.5484710957616805],
            [-0.15804081988429183, -0.9254701508451679, 0.34427910065079853],
        ])
        z0 = 0.0945
        def fk_low(q):
            T = np.eye(4)
            T[:3, :3] = R_low
            T[2, 3] = z0 + float(q[0])
            return T
        br = self._bridge({"floor_extra_margin_m": 0.04, "camera_min_z_m": 0.08}, fk=fk_low)
        viol = br._q_safety_violations(np.zeros(6), now=1.0)
        self.assertNotIn("camera_box_floor", viol)
        down = np.array([-0.006, 0, 0, 0, 0, 0])
        deep_down = np.array([-0.025, 0, 0, 0, 0, 0])
        up = np.array([0.006, 0, 0, 0, 0, 0])
        self.assertIn("camera_box_floor", br._q_safety_violations(down, now=1.0))
        self.assertNotIn("camera_box_floor", br._q_safety_violations(up, now=1.0))
        ok_down, reason_down = br.validate_quintic_chunk(np.stack([np.zeros(6), deep_down]), dt=0.002)
        ok_up, reason_up = br.validate_quintic_chunk(np.stack([np.zeros(6), up]), dt=0.002)
        self.assertFalse(ok_down)
        self.assertIn("traj_camera_box_clearance", reason_down)
        self.assertTrue(ok_up, reason_up)

        # If tracking lag already put the box slightly below the trajectory
        # threshold, downward continuation is rejected but a monotone upward
        # escape is explicitly allowed.
        z_low = z0 - 0.022
        def fk_escape(q):
            T = np.eye(4)
            T[:3, :3] = R_low
            T[2, 3] = z_low + float(q[0])
            return T
        br_escape = self._bridge({"floor_extra_margin_m": 0.04, "camera_min_z_m": 0.08}, fk=fk_escape)
        esc_down = np.array([-0.005, 0, 0, 0, 0, 0])
        esc_up = np.array([0.015, 0, 0, 0, 0, 0])
        ok_ed, reason_ed = br_escape.validate_quintic_chunk(np.stack([np.zeros(6), esc_down]), dt=0.002)
        ok_eu, reason_eu = br_escape.validate_quintic_chunk(np.stack([np.zeros(6), esc_up]), dt=0.002)
        self.assertFalse(ok_ed)
        self.assertTrue(ok_eu, reason_eu)

        # High-air tilt in the production 85..115 deg band remains legal.
        th = math.radians(-10.0)  # tool-x tilt is 100 deg in this convention
        Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
        def fk_high(q):
            T = np.eye(4)
            T[:3, :3] = Ry
            T[2, 3] = 0.25
            return T
        br_high = self._bridge({}, fk=fk_high)
        self.assertNotIn("camera_box_floor", br_high._q_safety_violations(np.zeros(6), now=1.0))
        self.assertNotIn("tilt", br_high._q_safety_violations(np.zeros(6), now=1.0))
        br_rest = self._bridge({})
        self.assertEqual(br_rest._q_safety_violations(np.zeros(6), now=1.0), [])

        bad_full = {"scene_3d": {"camera_box_tcp": {"size_m": [0.0, 0.1, 0.04], "center_offset_from_cam_m": [0, 0, 0]}}}
        with self.assertRaises(ValueError):
            TeleopSafetyBridge(
                parse_teleop_config({"enabled": True}), JointMapCalibration(_map_payload()),
                joint_lo=[-3] * 6, joint_hi=[3] * 6, fk_tcp_fn=_fk, full_cfg=bad_full,
            )

    def test_t9_self_collision_cache_invalidates_on_main_arm_motion(self):
        class Planner:
            def __init__(self):
                self.calls = 0
            def _collision_check_q(self, q, scene=None, block_mode="none"):
                self.calls += 1
                return ["link3-link5"] if float(q[0]) > 0.2 else []
        planner = Planner()
        cfg = parse_teleop_config({"enabled": True, "max_tilt_deg": 135.0})
        br = TeleopSafetyBridge(cfg, JointMapCalibration(_map_payload()), joint_lo=[-3] * 6, joint_hi=[3] * 6, fk_tcp_fn=_fk, arm_planner=planner)
        hit = br._q_safety_violations(np.array([0.3, 0, 0, 0, 0, 0]), now=1.0)
        self.assertIn("self_collision:link3-link5", hit)
        micro = br._q_safety_violations(np.array([0.3 + math.radians(0.1), 0, 0, 0, 0, 0]), now=1.005)
        self.assertIn("self_collision:link3-link5", micro)
        self.assertEqual(planner.calls, 1)
        cleared = br._q_safety_violations(np.zeros(6), now=1.006)
        self.assertNotIn("self_collision:link3-link5", cleared)
        self.assertEqual(planner.calls, 2)

    def test_t8_floor_projection_no_upbounce_or_xy_reversal_real_urdf(self):
        sys.path.insert(0, str(DEVARM.parent / "reBotArm_control_py"))
        from utils.ik_candidates import ArmPlanner, FingerGeom, MotionLimits
        from utils.base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m

        planner = ArmPlanner(
            np.eye(4), MotionLimits(),
            FingerGeom(half_span_m=0.045, beyond_tcp_m=0.029, finger_len_m=0.088, half_thickness_m=0.008),
            lambda x, y: 0.0,
        )
        full = {"scene_3d": {"camera_box_tcp": {"size_m": [0.001, 0.001, 0.001], "center_offset_from_cam_m": [0, 0, 0]}}}
        cfg = parse_teleop_config({
            "enabled": True, "max_tilt_deg": 175.0, "joint_margin_deg": 0.0,
            "floor_extra_margin_m": 0.01, "camera_min_z_m": 0.03,
        })
        br = TeleopSafetyBridge(
            cfg, JointMapCalibration(_map_payload()), joint_lo=planner.lo, joint_hi=planner.hi,
            fk_tcp_fn=planner.fk, full_cfg=full, fingertip_beyond_tcp_m=0.029, finger_half_thickness_m=0.008,
        )
        def zfloor(T):
            R = T[:3, :3]
            return max(
                float(fingertip_floor_drop_m(R, fingertip_beyond_tcp_m=0.029, finger_half_thickness_m=0.008)),
                float(palm_housing_floor_drop_m(R)),
            ) + 0.01

        rng = np.random.default_rng(3)
        cases = []
        for _ in range(20000):
            q = rng.uniform(planner.lo, planner.hi)
            clear = float(planner.fk(q)[2, 3] - zfloor(planner.fk(q)))
            if not (0.002 <= clear <= 0.005) or br._q_safety_violations(q):
                continue
            for s2 in (-1, 1):
                for s3 in (-1, 1):
                    qs = q.copy()
                    qs[1] += s2 * 0.05
                    qs[2] += s3 * 0.05
                    if br._q_safety_violations(qs):
                        cases.append((q.copy(), qs.copy()))
                        break
                if cases:
                    break
            if len(cases) >= 3:
                break
        self.assertGreaterEqual(len(cases), 3)
        for q, qs in cases[:3]:
            pw = planner.fk(qs)[:3, 3] - planner.fk(q)[:3, 3]
            qp = br._project_safe_step(q, qs, now=1.0)
            pg = planner.fk(qp)[:3, 3] - planner.fk(q)[:3, 3]
            self.assertLessEqual(float(pg[2] - max(0.0, float(pw[2]))), 0.002 + 1e-9)
            xy_dot = float(pg[0] * pw[0] + pg[1] * pw[1])
            self.assertGreaterEqual(xy_dot, -1e-6)
            if abs(float(pw[0])) + abs(float(pw[1])) > 1e-4:
                self.assertGreater(xy_dot, 1e-9)


class DirectToRestExitAndOrderTests(unittest.TestCase):
    """2026-12-09 Q-exit catapult fix + direct_to_rest regression suite."""

    def _make_fake_arm(self, q_init, cfg):
        from types import SimpleNamespace
        from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath
        ensure_rebot_sdk_in_syspath((cfg.get("robot") or {}).get("repo_root"))
        from reBotArm_control_py.kinematics import load_robot_model
        q_cur = np.asarray(q_init, dtype=np.float64).copy()

        class _Ctrl:
            def __init__(self):
                self._q_target = q_cur.copy()
                self._smooth_stream = None
                self._running = True
                self._model = load_robot_model()
                self.rebotarm = SimpleNamespace(disconnect=lambda: None)

        ctrl = _Ctrl()

        class _Motor:
            def __init__(self, idx):
                self._idx = idx
            def get_state(self):
                return SimpleNamespace(pos=float(ctrl._q_target[self._idx]), status_code=0)

        mm = {f"j{i+1}": _Motor(i) for i in range(6)}
        group = SimpleNamespace(
            _jcfgs=[SimpleNamespace(name=f"j{i+1}") for i in range(6)],
            _mm=mm,
            _mit_kp=np.ones(6, dtype=np.float64),
            _mit_kd=np.ones(6, dtype=np.float64),
            send_mit=lambda *a, **k: None,
        )
        gd = SimpleNamespace(_arm_group=group, _rt_core=None, _trace=None)
        return ctrl, gd

    def _base_cfg(self):
        import copy, yaml
        cfg = copy.deepcopy(yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8")))
        cfg["robot"]["rest_settle"] = {
            **dict(cfg["robot"].get("rest_settle") or {}),
            "still_deg": 2.0,
            "confirm_before_poweroff": False,
            "window_s": 0.04,
            "max_vel_rad_s": 0.70,
            "mode": "scurve",
            "keep_j1": False,
        }
        return cfg

    def test_scenario_a_safe_exit_direct_to_rest_1leg_from_near_rest(self):
        import utils.safe_exit as SE
        from unittest.mock import patch

        cfg = self._base_cfg()
        q_today = np.radians([82.7, 2.3, 2.3, -2.5, -3.1, -7.2])
        ready_cfg = dict(cfg["robot"]["ready_pose"])

        # 1. Opt-in direct_to_rest=True completes in 1 leg with zero _move_ready / _feasible_lift6d calls
        ctrl, gd = self._make_fake_arm(q_today, cfg)
        ready_calls = []
        lift_calls = []
        legs_seen = []
        orig_run_path = SE._run_path

        def _spy_run_path(c, g, Q, *a, **k):
            legs_seen.append(np.asarray(Q, dtype=np.float64).copy())
            return orig_run_path(c, g, Q, *a, **k)

        with patch.object(SE, "_move_ready", side_effect=lambda *a, **k: ready_calls.append(1) or None), \
             patch.object(SE, "_feasible_lift6d", side_effect=lambda *a, **k: lift_calls.append(1) or None), \
             patch.object(SE, "_run_path", side_effect=_spy_run_path):
            res = SE.safe_exit(ctrl, gd, ready_cfg, None, cfg, direct_to_rest=True)

        self.assertEqual("ended", res)
        self.assertEqual([], ready_calls, "direct_to_rest near rest must NOT call _move_ready")
        self.assertEqual([], lift_calls, "direct_to_rest near rest must NOT call _feasible_lift6d")
        self.assertEqual(1, len(legs_seen), "near rest must take a single 1-leg S-curve directly to rest")
        rest_target, _pts_a, _home_a = SE._load_lift_cfg(cfg)
        self.assertLess(float(np.max(np.abs(ctrl._q_target - rest_target))), math.radians(0.2))

        # 2. Default direct_to_rest=False preserves legacy _move_ready path bitwise
        ctrl2, gd2 = self._make_fake_arm(q_today, cfg)
        ready_calls2 = []
        with patch.object(SE, "_move_ready", side_effect=lambda *a, **k: ready_calls2.append(1) or None):
            res2 = SE.safe_exit(ctrl2, gd2, ready_cfg, None, cfg)
        self.assertEqual("ended", res2)
        self.assertEqual([1], ready_calls2, "default safe_exit(direct_to_rest=False) must preserve _move_ready")

    def test_scenario_b_safe_exit_direct_to_rest_2leg_lift_and_fallback(self):
        import utils.safe_exit as SE
        from unittest.mock import patch

        cfg = self._base_cfg()
        q_low = np.radians([-20.0, 70.0, 95.0, -45.0, 10.0, 5.0])
        ready_cfg = dict(cfg["robot"]["ready_pose"])
        rest_rad, _pts, home_rad = SE._load_lift_cfg(cfg)
        orig_clear = SE._home_leg_clearance

        # B1: 1-leg (q_low -> rest) fails clearance, 2-leg (q_low -> q_lift[j1=-20°] -> rest) passes
        def _clear_reject_1leg(planner, q_a, q_b, *a, **k):
            if np.allclose(q_a, q_low, atol=1e-4) and np.allclose(q_b, rest_rad, atol=1e-4):
                return "模拟1段贴桌间隙不足"
            return orig_clear(planner, q_a, q_b, *a, **k)

        ctrl, gd = self._make_fake_arm(q_low, cfg)
        ready_calls = []
        legs_seen = []
        orig_run_path = SE._run_path

        def _spy_run_path(c, g, Q, *a, **k):
            legs_seen.append(np.asarray(Q, dtype=np.float64).copy())
            return orig_run_path(c, g, Q, *a, **k)

        with patch.object(SE, "_home_leg_clearance", side_effect=_clear_reject_1leg), \
             patch.object(SE, "_move_ready", side_effect=lambda *a, **k: ready_calls.append(1) or None), \
             patch.object(SE, "_run_path", side_effect=_spy_run_path):
            res = SE.safe_exit(ctrl, gd, ready_cfg, None, cfg, direct_to_rest=True)

        self.assertEqual("ended", res)
        self.assertEqual([], ready_calls, "2-leg direct_to_rest must NOT fall back to _move_ready")
        self.assertEqual(2, len(legs_seen), "expected lift leg + fold leg")
        # End of leg 1 must preserve J1 == q_low[0] while matching home[1:]
        q_lift_expected = np.concatenate([[q_low[0]], np.asarray(home_rad, dtype=np.float64)[1:]])
        self.assertLess(float(np.max(np.abs(legs_seen[0][-1] - q_lift_expected))), 1e-3)
        self.assertLess(float(np.max(np.abs(ctrl._q_target - rest_rad))), math.radians(0.2))

        # B2: Both 1-leg and 2-leg rejected -> cleanly falls back to _move_ready -> home -> rest
        ctrl_fb, gd_fb = self._make_fake_arm(q_low, cfg)
        ready_calls_fb = []

        def _fake_move_ready(c, *_a, **_k):
            ready_calls_fb.append(1)
            c._q_target[:len(home_rad)] = home_rad
            return None

        with patch.object(SE, "_plan_verified_scurve_legs", return_value=(None, "所有直接路径均碰桌")):
            with patch.object(SE, "_move_ready", side_effect=_fake_move_ready):
                res_fb = SE.safe_exit(ctrl_fb, gd_fb, ready_cfg, None, cfg, direct_to_rest=True)
        self.assertEqual("ended", res_fb)
        self.assertEqual([1], ready_calls_fb, "un-clearable direct_to_rest must fall back to _move_ready")

    def test_scenario_c_teleop_collect_q_vs_y_exit_order(self):
        import contextlib, io, json, tempfile, time, yaml
        from unittest.mock import patch
        cfg_base = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text(json.dumps({
                "schema_version": 1,
                "joints": [
                    {
                        "name": f"j{i+1}", "follower_idx": i, "leader_id": i,
                        "direction": 1.0, "scale": 1.0,
                        "leader_zero_deg": 0.0, "follower_zero_rad": 0.0,
                        "leader_range_deg": [-150.0, 150.0],
                        "follower_limit_rad": [-2.9, 2.9],
                    } for i in range(6)
                ] + [{
                    "name": "gripper", "follower_idx": 6, "leader_id": 6,
                    "direction": 1.0, "scale": 1.0,
                    "leader_zero_deg": 5.0, "follower_zero_rad": 0.0,
                    "leader_range_deg": [-10.0, 70.0], "follower_limit_rad": [0.0, 5.3],
                    "leader_closed_deg": 5.0, "leader_open_deg": 50.0,
                }],
            }), encoding="utf-8")
            cfg = dict(cfg_base)
            cfg["teleop"] = {**dict(cfg.get("teleop") or {}), "map_path": str(mpath), "poll_hz": 50.0}

            call_log = []

            class _OrderBridge(teleop_collect.TeleopSafetyBridge):
                def disarm(self, *a, **k):
                    call_log.append("bridge.disarm")
                    return super().disarm(*a, **k)
                def close(self, *a, **k):
                    call_log.append("bridge.close")

            class _FakeTapCam:
                def __init__(self): self.tap = None
                def get_frame(self):
                    time.sleep(0.005)
                    return np.zeros((480, 848, 3), np.uint8), np.full((480, 848), 400, np.uint16)
                def warm_up(self, _n): pass
                def set_tap(self, fn): self.tap = fn
                def close(self): call_log.append("cam.close")

            class _FakeRunner:
                def __init__(self, *a, camera=None, **k):
                    self.camera = camera
                    self.ik = type("IK", (), {
                        "lo": np.array([-2.9] * 6),
                        "hi": np.array([2.9] * 6),
                        "fk_tcp": staticmethod(lambda q: np.eye(4)),
                        "finger_pts": None,
                        "housing_pts": None,
                    })()
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9] * 6
                    self._ready_cfg = {}
                    self.estop = type("E", (), {"latched": False})()
                    gd = teleop_collect._FakeGripper()
                    gd._trace = teleop_collect._FakeTrace()
                    self.grasp_driver = gd
                    self.controller = type("C", (), {"_smooth_stream": teleop_collect._FakeStream()})()
                def connect_and_ready(self): pass
                def _read_cached_q(self): return np.zeros(6)
                def _wait_stream_cut(self, *a, **k): pass
                def close(self, *, direct_to_rest=False):
                    call_log.append(("runtime.close", bool(direct_to_rest)))
                    if self.camera is not None:
                        self.camera.close()

            class _FakeLeader:
                def __init__(self, *a, **k): pass
                def connect(self): pass
                def read(self): return type("S", (), {"ok": True, "positions_deg": np.zeros(7), "error": ""})()
                def close(self): pass

            class _FakeRec:
                def __init__(self, *a, **k): self.enabled = True; self.disabled_reason = ""
                def begin_episode(self, **k): return "ep_order_test"
                def push_demo_frame(self, *a, **k): return True
                def end_episode(self, *a, **k): pass
                def discard_episode(self, *a, **k): pass
                def close(self, **k): pass

            class _FakeArmPl:
                def _ensure_collision_model(self): return True
                def _collision_check_q(self, *a, **k): return []

            def _read_key(loop_i):
                if loop_i == 1:
                    return "s"  # start an episode so Y has an active episode to save + lift
                if loop_i == 2:
                    return "y"  # Y must still call joint_return_ready
                if loop_i == 3:
                    return "q"  # Q must disarm -> close bridge -> runtime.close(direct_to_rest=True)
                return None

            with patch.object(teleop_collect, "TeleopSafetyBridge", _OrderBridge), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = teleop_collect.run_live(
                    teleop_collect.build_parser().parse_args(["--live"]),
                    cfg, max_loops=6,
                    hw_factories={
                        "check_can": lambda iface="can0": None,
                        "resolve_backend": lambda *a: "python",
                        "open_wrist_camera": lambda *a, **k: _FakeTapCam(),
                        "load_hand_eye": lambda: np.eye(4),
                        "LiveHandServoRunner": _FakeRunner,
                        "ArmPlanner": _FakeArmPl,
                        "DatasetRecorder": _FakeRec,
                        "LeaderArmReader": _FakeLeader,
                        "joint_return_ready": lambda: (call_log.append("joint_return_ready") or True),
                        "read_key": _read_key,
                    },
                )
            self.assertEqual(0, rc)
            self.assertEqual(1, call_log.count("joint_return_ready"), "Y key must still call joint_return_ready once")
            # Q exit must disarm & close bridge BEFORE runtime.close(direct_to_rest=True)
            rt_idx = call_log.index(("runtime.close", True))
            q_disarm_idxs = [i for i, e in enumerate(call_log) if e == "bridge.disarm"]
            close_idx = call_log.index("bridge.close")
            self.assertTrue(any(i < close_idx < rt_idx for i in q_disarm_idxs), f"bad Q order: {call_log}")
            # Y key's joint_return_ready must happen BEFORE Q's bridge.close -> runtime.close(True)
            self.assertLess(call_log.index("joint_return_ready"), close_idx, f"joint_return_ready ran during Q: {call_log}")


class TeleopFreezeHardening20261209Tests(unittest.TestCase):
    def test_udp_estop_token_and_sim_isolation(self):
        import tempfile, time
        from types import SimpleNamespace
        from utils import estop as ES

        old_active = ES._ACTIVE
        try:
            ctrl = SimpleNamespace(_n=6, _stop_send=SimpleNamespace(set=lambda: None),
                                   _q_target=np.zeros(6), _qd_target=np.zeros(6),
                                   move_to_traj=lambda *a, **k: True, move_to_ik=lambda *a, **k: True)
            gd = SimpleNamespace(_model=None, attach_estop=lambda _es: None)
            with tempfile.TemporaryDirectory() as td:
                cfg = {**ES.DEFAULTS, "backends": ["udp"], "gnome_shortcut": "never",
                       "udp_port": 0, "allow_sim_udp": False, "recovery_mode": "hold_only"}
                es, hk = ES.install(cfg, ctrl, gd, Path(td))
                try:
                    self.assertIsNotNone(hk.udp)
                    port = int(hk.udp.port)
                    self.assertGreater(port, 0)
                    tok = ES.read_udp_token(port)
                    self.assertTrue(bool(tok))
                    # Rogue sim-udp without token MUST be ignored on live listener
                    ES.send_udp_trigger(port, "sim-udp")
                    time.sleep(0.05)
                    self.assertFalse(es.latched)
                    # Wrong token MUST be ignored
                    ES.send_udp_trigger(port, "hotkey", token="deadbeef00")
                    time.sleep(0.05)
                    self.assertFalse(es.latched)
                    # Matching runtime token triggers cleanly
                    ES.send_udp_trigger(port, "hotkey", token=tok)
                    t0 = time.monotonic()
                    while not es.latched and time.monotonic() - t0 < 1.0:
                        time.sleep(0.01)
                    self.assertTrue(es.latched)
                finally:
                    hk.stop()
                self.assertIsNone(ES.read_udp_token(port))
        finally:
            ES._ACTIVE = old_active

    def test_safe_exit_folded_drop_skips_lift_and_hold_only_no_4x_loop(self):
        import builtins
        from types import SimpleNamespace
        from unittest.mock import patch
        from utils import safe_exit as SE

        cfg = DirectToRestExitAndOrderTests()._base_cfg()
        ready_cfg = dict(cfg["robot"]["ready_pose"])
        q_folded = np.array([1.03, 0.01, -0.02, -0.05, 0.0, 0.0], dtype=np.float64)
        q_cmd_air = np.array([1.03, 0.80, 1.97, -0.38, 0.0, 0.0], dtype=np.float64)

        class _Ctrl:
            def __init__(self, qt):
                self._n = 6
                self._running = True
                self._q_target = np.asarray(qt, dtype=np.float64).copy()
                self._qd_target = np.zeros(6, dtype=np.float64)
                self._model = None
                self._smooth_stream = None
                self.move_calls = 0
            def move_to_traj(self, *a, **k):
                self.move_calls += 1
                return True

        class _Mot:
            def __init__(self, p): self._p = float(p)
            def get_state(self): return SimpleNamespace(pos=self._p, status_code=0)

        ctrl = _Ctrl(q_cmd_air)
        grp = SimpleNamespace(_jcfgs=[SimpleNamespace(name=f"j{i+1}") for i in range(6)],
                              _mm={f"j{i+1}": _Mot(q_folded[i]) for i in range(6)})
        gd = SimpleNamespace(_arm_group=grp, _trace=None,
                             get_tcp_pose=lambda: np.eye(4))
        lift_calls, mr_calls = [], []
        old_in = builtins.input
        builtins.input = lambda *_a: (_ for _ in ()).throw(EOFError())
        try:
            with patch.object(SE, "_feasible_lift6d", side_effect=lambda *a, **k: lift_calls.append(1) or None), \
                 patch.object(SE, "_move_ready", side_effect=lambda *a, **k: mr_calls.append(1) or None):
                res = SE.safe_exit(ctrl, gd, ready_cfg, None, cfg, direct_to_rest=False)
        finally:
            builtins.input = old_in
        self.assertEqual("held", res)
        self.assertEqual([], lift_calls, "collapsed folded arm must NOT attempt exit_lift")
        self.assertEqual([], mr_calls, "collapsed folded arm must NOT attempt _move_ready")
        self.assertEqual(0, ctrl.move_calls)

        # hold_only EStopAbort during shutdown must NOT auto-retry 4 times
        attempts = [0]
        ctrl2 = _Ctrl(q_cmd_air)
        es_hold = SimpleNamespace(latched=True, owns_arm=False, cfg={"recovery_mode": "hold_only"})

        def _abort_once(*_a, **_k):
            attempts[0] += 1
            raise SE.EStopAbort("track err")

        old_in = builtins.input
        builtins.input = lambda *_a: (_ for _ in ()).throw(EOFError())
        try:
            with patch.object(SE, "_safe_exit_once", side_effect=_abort_once), \
                 patch.object(SE, "_estop_exit_hold", return_value=True):
                res2 = SE.safe_exit(ctrl2, gd, ready_cfg, es_hold, cfg, direct_to_rest=True)
        finally:
            builtins.input = old_in
        self.assertEqual("held", res2)
        self.assertEqual(1, attempts[0], f"hold_only shutdown E-STOP retried {attempts[0]} times")

    def test_teleop_collect_a_key_hold_only_estop_recovery(self):
        import contextlib, io, json, tempfile, time, yaml
        from types import SimpleNamespace
        from pathlib import Path

        cfg_base = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "map.json"
            mpath.write_text(json.dumps(_map_payload()), encoding="utf-8")
            cfg = dict(cfg_base)
            cfg["teleop"] = {**dict(cfg.get("teleop") or {}), "map_path": str(mpath), "poll_hz": 50.0}

            state = {"status_code": 0x20, "releases": 0}

            class _ES:
                def __init__(self):
                    self.latched = True
                    self.finished = True
                    self.cfg = {"recovery_mode": "hold_only"}
                def release(self, _ctrl):
                    state["releases"] += 1
                    self.latched = False
                    return {"released": True}

            es = _ES()

            class _FakeRunner:
                def __init__(self, *a, camera=None, **k):
                    self.camera = camera
                    self.ik = type("IK", (), {
                        "lo": np.array([-2.9] * 6), "hi": np.array([2.9] * 6),
                        "fk_tcp": staticmethod(lambda q: np.eye(4)),
                        "finger_pts": None, "housing_pts": None,
                    })()
                    self.T_he = np.eye(4)
                    self.robot = None
                    self._max_jvel = [0.9] * 6
                    self._ready_cfg = {}
                    self.estop = es
                    grp = SimpleNamespace(
                        _jcfgs=[SimpleNamespace(name=f"j{i+1}") for i in range(6)],
                        _mm={f"j{i+1}": SimpleNamespace(get_state=lambda: SimpleNamespace(pos=0.0, status_code=state["status_code"]))
                             for i in range(6)},
                    )
                    gd = teleop_collect._FakeGripper()
                    gd._trace = teleop_collect._FakeTrace()
                    gd._arm_group = grp
                    self.grasp_driver = gd
                    self.controller = SimpleNamespace(
                        _smooth_stream=teleop_collect._FakeStream(),
                        _q_target=np.zeros(6),
                        _qd_target=np.zeros(6),
                    )
                def connect_and_ready(self): pass
                def _read_cached_q(self): return np.zeros(6)
                def _wait_stream_cut(self, *a, **k): pass
                def close(self, *, direct_to_rest=False): pass

            class _FakeCam:
                def get_frame(self):
                    time.sleep(0.005)
                    return np.zeros((480, 848, 3), np.uint8), np.full((480, 848), 400, np.uint16)
                def warm_up(self, _n): pass
                def set_tap(self, fn): pass
                def close(self): pass

            class _FakeLeader:
                def __init__(self, *a, **k): pass
                def connect(self): pass
                def read(self): return SimpleNamespace(ok=True, positions_deg=np.zeros(7), error="")
                def close(self): pass

            class _FakeRec:
                def __init__(self, *a, **k): self.enabled = True; self.disabled_reason = ""
                def begin_episode(self, **k): return "ep_a_key_test"
                def push_demo_frame(self, *a, **k): return True
                def end_episode(self, *a, **k): pass
                def discard_episode(self, *a, **k): pass
                def close(self, **k): pass

            class _FakeArmPl:
                def _ensure_collision_model(self): return True
                def _collision_check_q(self, *a, **k): return []

            def _read_key(loop_i):
                if loop_i == 1:
                    return "a"  # must refuse while status_code=0x20
                if loop_i == 2:
                    assert es.latched and state["releases"] == 0
                    state["status_code"] = 0
                    return "a"  # now healthy -> release & recover to ALIGNING
                if loop_i == 4:
                    return "q"
                return None

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = teleop_collect.run_live(
                    teleop_collect.build_parser().parse_args(["--live"]),
                    cfg, max_loops=6,
                    hw_factories={
                        "check_can": lambda iface="can0": None,
                        "resolve_backend": lambda *a: "python",
                        "open_wrist_camera": lambda *a, **k: _FakeCam(),
                        "load_hand_eye": lambda: np.eye(4),
                        "LiveHandServoRunner": _FakeRunner,
                        "ArmPlanner": _FakeArmPl,
                        "DatasetRecorder": _FakeRec,
                        "LeaderArmReader": _FakeLeader,
                        "move_ready": lambda *a, **k: None,
                        "read_key": _read_key,
                    },
                )
            self.assertEqual(0, rc, buf.getvalue())
            self.assertEqual(1, state["releases"])
            self.assertFalse(es.latched)
            self.assertIn("已确认安全并原地解除急停", buf.getvalue())


class TeleopFullPickPlacePlanAlignmentTests(unittest.TestCase):
    def test_generate_plan_full_pick_place_notes_and_counts(self):
        from scripts.analysis.generate_placement_plan import generate_plan

        plan = generate_plan(
            task_text="pick up the pen and place it into the pen holder",
            episode_scope="full_pick_place",
            in_dist_per_train_cell=1,
            schedule_order="two_round",
        )
        self.assertEqual(plan["counts"], {"train": 63, "val_holdout": 10, "total": 80, "recovery": 10, "val_in_dist": 7})
        self.assertEqual(plan["episode_scope"], "full_pick_place")
        train_norm = [e for e in plan["episodes"] if e["split_tag"] == "train" and not e["is_recovery_demo"]]
        train_rec = [e for e in plan["episodes"] if e["split_tag"] == "train" and e["is_recovery_demo"]]
        self.assertTrue(train_norm and "放入容器段" in train_norm[0]["operator_note"])
        self.assertTrue(train_rec and "放入容器段" in train_rec[0]["operator_note"])

    def test_teleop_collect_plan_syncs_scope_and_missing_plan_fails_closed(self):
        import contextlib
        import io
        import json
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            plan_path = Path(td) / "plan_pp.json"
            plan_path.write_text(json.dumps({
                "episode_scope": "full_pick_place",
                "task_text": "pick up the pen and place it into the pen holder",
                "episodes": [],
            }), encoding="utf-8")
            with mock.patch.object(teleop_collect, "validate_teleop_startup", return_value=[]) as vmock:
                rc = teleop_collect.main(["--sim-only", "--plan", str(plan_path)])
            self.assertEqual(0, rc)
            self.assertEqual(vmock.call_args.args[0]["teleop"]["episode_scope"], "full_pick_place")

            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc_bad = teleop_collect.main(["--sim-only", "--plan", str(Path(td) / "missing.json")])
            self.assertEqual(2, rc_bad)
            self.assertIn("--plan file does not exist", buf.getvalue())

    def test_dataset_gate_float32_trace_and_full_pick_place_hysteresis(self):
        import json
        import tempfile
        from scripts.checks.teleop_dataset_gate_offline_check import check_episode

        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "ep_pp"
            ep.mkdir(parents=True, exist_ok=True)
            n = 91
            t = 100.0 + np.arange(n) / 30.0
            q = np.zeros((n, 6), dtype=np.float64)
            q[:, 0] = np.linspace(0.0, 0.2, n)
            # Micro-wobble (<1.0 rad) must not count as open; partial open to 2.1 rad (<3.2) MUST count.
            gt = np.full(n, 4.5)
            gt[30:60] = 0.2
            gt[40] = 0.8   # +0.6 rad jitter (< 1.0 rad swing) -> must NOT count as open
            gt[60:] = 2.1  # +1.9 rad partial open for thin pen -> MUST count as open
            tcp = np.repeat(np.eye(4)[None], n, axis=0)
            np.savez_compressed(
                str(ep / "demo_trajectory.npz"),
                t_mono=t, t_cam_mono=t, q_meas=q, q_cmd=q, qd_meas=np.zeros((n, 6)),
                tcp_mat4=tcp, T_cam2base=tcp, grip_pos=gt, grip_target=gt,
                leader_raw=np.zeros((n, 7)), phase=np.asarray(["teleop_active"] * n),
                wrist_files=np.asarray([""] * n), global_files=np.asarray([""] * n),
                dt_cam_q_ms=np.zeros(n),
            )
            tt = np.arange(t[0], t[-1] + 0.001, 0.002)
            cols = ["gen", "cb_ms", *[f"q_cmd_{i}" for i in range(6)], "grip_pos", "grip_target"]
            data_f32 = np.zeros((len(tt), len(cols)), dtype=np.float32)
            data_f32[:, cols.index("q_cmd_0")] = np.linspace(0.0, 0.2, len(tt), dtype=np.float32)
            np.savez_compressed(
                str(ep / "trace.npz"),
                t=tt, data=data_f32, cols=np.asarray(cols), marks=np.asarray(["[]"]), rate_hz=np.asarray([500.0]),
            )
            (ep / "manifest.json").write_text(json.dumps({
                "episode_id": ep.name,
                "ok": True,
                "demo_frame_count": n,
                "extra_meta": {
                    "task_text": "pick up the pen and place it into the pen holder",
                    "episode_scope": "full_pick_place",
                },
            }), encoding="utf-8")
            rep = check_episode(ep)
            self.assertTrue(rep["passed"], rep)
            self.assertEqual(rep["metrics"]["grasp_close_events"], 1)
            self.assertEqual(rep["metrics"]["grasp_open_events"], 1)

            rep_seg = check_episode(ep, frame_range=(0, 65))
            self.assertTrue(rep_seg["passed"], rep_seg)
            self.assertEqual(rep_seg["metrics"]["frame_range"], [0, 65])
            self.assertEqual(rep_seg["metrics"]["grasp_close_events"], 1)
            self.assertEqual(rep_seg["metrics"]["grasp_open_events"], 1)


class TeleopClutchCollectAndNotesTests(unittest.TestCase):
    """20261209-01 T6: V-key clutch flow + episode notes traceability."""

    def _sess(self, tc=None):
        tc = tc or parse_teleop_config({"enabled": True, "record_fps": 30.0})
        ik = teleop_collect._FakeIK()
        br = TeleopSafetyBridge(
            tc, JointMapCalibration(_map_payload()),
            joint_lo=ik.lo, joint_hi=ik.hi, fk_tcp_fn=ik.fk_tcp)
        br.arm(np.zeros(6))
        rec = teleop_collect._FakeRecorder()
        stream = teleop_collect._FakeStream()
        sess = TeleopCollectSession(
            bridge=br, recorder=rec, stream=stream,
            grasp_driver=teleop_collect._FakeGripper(), ik=ik, teleop_cfg=tc)
        return sess, br, rec, stream

    def test_clutch_key_sequence_notes_offsets_and_handoff_flag(self):
        sess, br, rec, stream = self._sess()
        q0 = np.zeros(6)
        img = np.zeros((8, 8, 3), np.uint8)

        # 1) V in ALIGNING -> alignment-free relative engage re-anchors offset.
        l_off = [12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0]
        o = sess.execute_sample(l_off, q0, now=1.000)
        self.assertEqual("ALIGNING", o.state)
        ok_v, tag_v = br.engage_relative()
        self.assertTrue(ok_v, tag_v)
        self.assertEqual("ACTIVE", br.state)
        self.assertTrue(br.clutch_offset_active)
        sess.sync_clutch_state(False, None, br.clutch_offset_rad, now=1.002)

        # 2) S -> episode + recording; motion frames land on the record grid.
        sess.start_episode()
        sess.begin_recording()
        n_pre = len(rec.frames)
        t = 1.10
        for i in range(8):
            t += 0.04
            sess.execute_sample([12.0 + i, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0], q0, now=t)
            sess.handle_camera_frame(img, now=t, t_cam_mono=t)
        n_moving = len(rec.frames)
        self.assertGreater(n_moving, n_pre)

        # 3) V -> CLUTCH_BRAKE (keeps recording) -> settle -> CLUTCH_HOLD (cuts).
        ok_v, tag_v = sess.python_clutch_press(now=t)
        self.assertEqual((True, "clutch_brake"), (ok_v, tag_v))
        self.assertTrue(br.clutch_braking)
        self.assertTrue(stream.cuts, "brake must cut the stream")
        t += 0.04
        o = sess.execute_sample([60.0, 30.0, 0.0, 0.0, 0.0, 0.0, 45.0], q0, now=t)
        self.assertTrue(o.recording_allowed, "brake segment must keep recording")
        self.assertTrue(sess.handle_camera_frame(img, now=t, t_cam_mono=t))
        self.assertTrue(sess.python_clutch_tick(now=t + 0.02))
        self.assertTrue(br.clutch_engaged)
        pause_start = float(br.clutch_pause_start_t)

        # HOLD: wild leader motion records nothing (recording_allowed False).
        n_hold = len(rec.frames)
        for i in range(4):
            t += 0.04
            o = sess.execute_sample(
                [80.0 * math.sin(i), -40.0, 0.0, 0.0, 0.0, 0.0, 50.0], q0, now=t)
            self.assertEqual("clutch_hold", o.reason)
            self.assertFalse(o.recording_allowed)
            self.assertFalse(sess.handle_camera_frame(img, now=t, t_cam_mono=t))
        self.assertEqual(n_hold, len(rec.frames))

        # 4) V -> release: offset re-anchored 1:1 (leader back near hold pose).
        t += 0.04
        sess.execute_sample([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0], q0, now=t)
        ok_v, tag_v = br.set_clutch(False)
        self.assertEqual((True, "clutch_resume"), (ok_v, tag_v))
        sess.sync_clutch_state(False, None, br.clutch_offset_rad, now=t)
        self.assertFalse(br.clutch_engaged)
        self.assertTrue(br.clutch_offset_active)
        t += 0.04
        o = sess.execute_sample([14.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0], q0, now=t)
        self.assertTrue(o.recording_allowed)
        self.assertTrue(sess.handle_camera_frame(img, now=t, t_cam_mono=t))

        # 5) handoff fallback flag + Y -> notes land in recorder.end_episode.
        sess.note_handoff_fallback(True, reason="handoff_target_unavailable")
        sess.finish_episode(ok=True)
        self.assertTrue(rec.ctrl)
        eid, kind, kw = rec.ctrl[-1]
        self.assertEqual("end", kind)
        notes = kw["notes"]
        pauses = notes["clutch_pauses"]
        self.assertEqual(1, len(pauses))
        self.assertAlmostEqual(pause_start, float(pauses[0]["pause_start_mono"]), places=6)
        self.assertGreater(float(pauses[0]["pause_end_mono"]), float(pauses[0]["pause_start_mono"]))
        events = notes["clutch_events"]
        self.assertEqual(1, len(events))
        off = np.asarray(events[0]["offset_rad"], dtype=np.float64)
        self.assertEqual((6,), off.shape)
        np.testing.assert_allclose(off, br.clutch_offset_rad, atol=1e-12)
        self.assertTrue(notes["handoff_fallback_to_ready"])
        self.assertEqual("handoff_target_unavailable", notes["handoff_fallback_reason"])

    def test_clutch_tick_failsafe_and_release_reject(self):
        sess, br, rec, stream = self._sess()
        q0 = np.zeros(6)

        class _MovingStream(teleop_collect._FakeStream):
            def eval_state_at(self, t):
                return (np.zeros(6), np.full(6, 0.5), np.zeros(6), 0)

        sess.stream = _MovingStream()
        l_off = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0]
        sess.execute_sample(l_off, q0, now=1.0)
        ok_v, _ = br.engage_relative()
        self.assertTrue(ok_v)
        sess.start_episode()
        sess.begin_recording()
        sess.execute_sample(l_off, q0, now=1.02)
        ok_v, _ = sess.python_clutch_press(now=1.04)
        self.assertTrue(ok_v)
        # Non-settled stream: tick refuses to latch until the 1.2 s failsafe.
        self.assertFalse(sess.python_clutch_tick(now=1.20))
        self.assertFalse(br.clutch_engaged)
        self.assertTrue(sess.python_clutch_tick(now=1.04 + 1.3))
        self.assertTrue(br.clutch_engaged)

        # Release far beyond the per-axis cap is rejected and stays in HOLD.
        sess.execute_sample([10.0, 0.0, 0.0, 0.0, 0.0, 200.0, 30.0], q0, now=3.0)
        ok_v, tag_v = br.set_clutch(False)
        self.assertFalse(ok_v)
        self.assertTrue(tag_v.startswith("offset_over_cap:"))
        self.assertTrue(br.clutch_engaged)

    def test_handoff_fallback_before_start_episode_survives_notes(self):
        """Audit 20261209 fix: the handoff note is written BEFORE start_episode
        in the real loop (teleop_collect.py), so start_episode must not reset
        it — and at_start relative takeover must land in clutch_events."""
        sess, br, rec, stream = self._sess()
        q0 = np.zeros(6)
        sess.note_handoff_fallback(True, reason="handoff_target_unavailable")
        # ALIGNING relative takeover: engage_relative goes straight to ACTIVE
        # (clutch_engaged stays False) — sync must still record the offset
        # event + relative_engaged_at_start via at_start=True.
        l_off = [12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0]
        sess.execute_sample(l_off, q0, now=1.0)
        ok_v, _ = br.engage_relative()
        self.assertTrue(ok_v)
        sess.sync_clutch_state(
            bool(br.clutch_engaged), getattr(br, "clutch_pause_start_t", None),
            br.clutch_offset_rad, now=1.002, at_start=True)
        sess.start_episode()
        sess.begin_recording()
        # Engage while... verify recording-gate: a clutch hold while NOT
        # recording must not open a pause hole (was previously unconditional).
        sess2, br2, rec2, _ = self._sess()
        sess2.execute_sample(l_off, q0, now=1.0)
        br2.arm(q0)
        sess2.sync_clutch_state(True, 1.0, np.zeros(6), now=1.1)
        self.assertEqual([], sess2._clutch_pauses)
        sess.finish_episode(ok=True)
        eid, kind, kw = rec.ctrl[-1]
        self.assertEqual("end", kind)
        notes = kw["notes"]
        self.assertTrue(notes["handoff_fallback_to_ready"])
        self.assertEqual("handoff_target_unavailable", notes["handoff_fallback_reason"])
        self.assertTrue(notes["relative_engaged_at_start"])
        self.assertEqual(0, notes["clutch_count"])
        evs = notes["clutch_events"]
        self.assertEqual(1, len(evs))
        self.assertTrue(evs[0]["at_start"])
        off = np.asarray(evs[0]["offset_rad"], dtype=np.float64)
        self.assertEqual((6,), off.shape)

    def test_invalid_clutch_max_offset_deg_fails_closed(self):
        for bad in ([95.0] * 5, [95.0] * 7, [-1.0] * 6, [999.0] * 6,
                    [95.0, 65.0, "x", 95.0, 95.0, 95.0], 12.0):
            with self.assertRaises(ValueError, msg=f"clutch_max_offset_deg={bad!r}"):
                parse_teleop_config({"clutch_max_offset_deg": bad})


if __name__ == "__main__":
    unittest.main()
