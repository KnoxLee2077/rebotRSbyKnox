"""Offline acceptance matrix for taskbook 20261204-01 Rev.1."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
for p in (str(REPO), str(DEVARM), str(DEVARM / "utils")):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.smolvla_client import (  # noqa: E402
    CameraFreezeMonitor, SmolVlaClient, TemporalActionEnsembler,
    compute_border_fingerprint, compute_max_step_joint_rad, is_border_stale,
    parse_smolvla_hybrid_config,
)
from utils.smolvla_hybrid_flow import (  # noqa: E402
    SmolVlaSafetyShield, build_vla_horizon_trajectory, eval_stream_state_or_current,
    plan_cpp_recovery_rehandoff,
)
from drivers.robot.grasp_driver import GraspDriver  # noqa: E402
from scripts.analysis.smolvla_ablation_report import compare_groups, load_records  # noqa: E402
import tools.smolvla_live as smolvla_live  # noqa: E402


def bare_gripper():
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
    d._hard_stop_angle = 0.0
    d._tau_max = 1.5
    d._last_gripper_state = None
    d._grip_cmd_pos = None
    d._grip_locked = None
    d._gripper_state_fresh = True
    d._teleop_hold_err_rad = 0.15
    d._teleop_move_tau_limit_nm = 1.5
    d._teleop_hold_tau_limit_nm = 0.8
    d._teleop_kp = 4.0
    d._teleop_kd = 0.2
    d._teleop_open_stall_ticks = 3
    d._teleop_open_stall_count = 0
    d._teleop_target_frozen = False
    d._hold_anchor_pos = None
    d._hold_anchor_target = None
    d._hold_started_mono = None
    d._holding_slipped = False
    d._slip_candidate_count = 0
    d._slip_candidate_since_mono = None
    d._empty_grasp_count = 0
    d._last_gripper_temp_c = (None, None)
    d._ensure_running = lambda: None
    d._estop_check = lambda: None
    d._gripper_ready_check = lambda: None
    d.sent = []
    d._send_gripper_mit = lambda pos, vel=0.0, kp=0.0, kd=0.0, tau=0.0: d.sent.append((pos, vel, kp, kd, tau))
    d._meas = [0.0, 0.0, 0.0]
    d._read_gripper_state_cached = lambda: (d._meas[0], d._meas[1], d._meas[2])
    return d


class ConfigAndAstTests(unittest.TestCase):
    def test_default_disabled_and_validation(self):
        raw_all = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text())
        self.assertIs(raw_all["smolvla_hybrid"]["enabled"], False)
        cfg = parse_smolvla_hybrid_config(raw_all["smolvla_hybrid"])
        self.assertEqual(cfg.horizon_steps, 8)
        bad = dict(raw_all["smolvla_hybrid"], server_url="http://192.168.1.10:8778")
        with self.assertRaises(ValueError):
            parse_smolvla_hybrid_config(bad)
        with self.assertRaises(ValueError):
            parse_smolvla_hybrid_config({"timeout_s": float("nan")})
        with self.assertRaises(ValueError):
            parse_smolvla_hybrid_config({"enabled": "yes"})

    def test_physical_step_cap(self):
        cap = compute_max_step_joint_rad([0.9, 0.9, 0.9, 1.5, 1.5, 1.5], 0.45, 30.0, 1.15)
        np.testing.assert_allclose(cap[:3], [0.0155, 0.0155, 0.0155], atol=2e-4)
        np.testing.assert_allclose(cap[3:], [0.025875] * 3, atol=2e-5)
        self.assertLessEqual(float(cap.max()), 0.026)

    def test_rebot_side_never_imports_torch_or_lerobot(self):
        for p in (REPO / "tools" / "smolvla_live.py", DEVARM / "utils" / "smolvla_client.py", DEVARM / "utils" / "smolvla_hybrid_flow.py"):
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            banned = []
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    banned += [a.name for a in n.names if a.name.split(".")[0] in ("torch", "lerobot", "transformers")]
                elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in ("torch", "lerobot", "transformers"):
                    banned.append(n.module)
            self.assertEqual([], banned, str(p))


class TrajectoryAndShieldTests(unittest.TestCase):
    def test_continuous_horizon_and_whole_chunk_reject(self):
        actions = np.zeros((8, 7))
        actions[:, 0] = np.linspace(0.002, 0.016, 8)
        actions[:, 6] = np.linspace(1.0, 0.6, 8)
        Q, V, A = build_vla_horizon_trajectory(actions, np.zeros(6), np.full(6, 0.004), np.zeros(6), control_hz=30.0)
        self.assertEqual((25, 6), Q.shape)
        np.testing.assert_allclose(Q[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(V[0], 0.004, atol=1e-12)
        self.assertGreater(float(np.max(np.abs(V[2:-2]))), 1e-5)
        np.testing.assert_allclose(V[-1], 0.0, atol=1e-10)
        np.testing.assert_allclose(A[-1], 0.0, atol=1e-8)
        cfg = parse_smolvla_hybrid_config({})
        shield = SmolVlaSafetyShield(cfg, max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5], joint_lo=[-3] * 6, joint_hi=[3] * 6)
        good = shield.validate_chunk(Q, V, A, actions7=actions, q_start=np.zeros(6), gripper_seq=actions[:, 6])
        self.assertTrue(good.accepted, good)
        poison = actions.copy(); poison[2, 0] += 0.20
        bad = shield.validate_chunk(Q, V, A, actions7=poison, q_start=np.zeros(6))
        self.assertFalse(bad.accepted)
        self.assertEqual("step_vel_exceeded", bad.reason)
        self.assertEqual(1, shield.consecutive_rejects)
        # Rejection reports the poisoned action but does not mutate it.
        self.assertGreater(poison[2, 0], 0.19)

    def test_eval_stream_handoff_and_recovery_plan(self):
        stream = SimpleNamespace(eval_state_at=lambda t: (np.ones(6), np.full(6, 0.1), np.full(6, 0.01), 3))
        q, qd, qdd = eval_stream_state_or_current(stream, 1.0, np.zeros(6))
        np.testing.assert_allclose(q, 1.0)
        np.testing.assert_allclose(qd, 0.1)
        rep = plan_cpp_recovery_rehandoff(
            "empty_grasp", 1, current_q=np.zeros(6), retreat_q_fn=lambda q: q + 0.1,
            redetect_fn=lambda: {"x": 1.0}, handoff_q_fn=lambda det: np.full(6, 0.2),
            corridor_check_fn=lambda a, b: True,
        )
        self.assertTrue(rep.redetect_ok)
        self.assertEqual("ok", rep.detail)
        rep2 = plan_cpp_recovery_rehandoff(
            "target_lost", 1, current_q=np.zeros(6), retreat_q_fn=lambda q: q,
            redetect_fn=lambda: None, handoff_q_fn=lambda det: q,
        )
        self.assertEqual("target_not_redetected", rep2.detail)


class GripperExtensionTests(unittest.TestCase):
    def test_freeze_empty_grasp_and_legacy_holding_unsupported(self):
        d = bare_gripper()
        target = d.set_gripper_teleop_angle_async(0.0)
        self.assertEqual(0.0, target)
        frozen = d.freeze_teleop_gripper_target(True)
        self.assertEqual(0.0, frozen)
        self.assertIsNone(d.set_gripper_teleop_angle_async(0.5))
        d.freeze_teleop_gripper_target(False)
        self.assertIsNotNone(d.set_gripper_teleop_angle_async(0.0))
        d._meas[:] = [0.03, 0.0, 0.0]
        d._last_gripper_state = tuple(d._meas)
        r1 = d.check_teleop_empty_grasp(empty_margin_rad=0.12)
        r2 = d.check_teleop_empty_grasp(empty_margin_rad=0.12)
        r3 = d.check_teleop_empty_grasp(empty_margin_rad=0.12)
        self.assertFalse(r1["empty_grasp"])
        self.assertTrue(r3["empty_grasp"])
        d._state = d._STATE_HOLDING
        leg = d.check_holding_slip()
        self.assertFalse(leg["supported"])
        self.assertEqual("legacy_holding_low_travel_unsupported", leg["reason"])

    def test_dynamic_slip_and_temperature_priority(self):
        d = bare_gripper()
        d.set_gripper_teleop_angle_async(0.0)
        # Blocked at 0.30 rad: anchor-target stroke 0.30 -> dynamic cap 0.18.
        d._meas[:] = [0.30, 0.0, 0.0]
        d._last_gripper_state = tuple(d._meas)
        self.assertTrue(d.is_teleop_holding())
        self.assertAlmostEqual(0.18, d.check_holding_slip()["eff_drop_rad"], places=6)
        # Dropping to 0.10 rad is a 0.20 rad closing travel, persisting for
        # >=3 fresh frames and >=40 ms.
        t0 = time.monotonic
        now = [t0()]
        orig = time.monotonic
        try:
            time.monotonic = lambda: now[0]
            d._update_teleop_slip_locked(tuple(d._meas))
            for dt in (0.0, 0.02, 0.041):
                now[0] += dt
                d._meas[:] = [0.10, 0.0, 0.0]
                d._last_gripper_state = tuple(d._meas)
                d._update_teleop_slip_locked(tuple(d._meas))
            self.assertTrue(d.check_holding_slip()["slipped"])
        finally:
            time.monotonic = orig
        # Hardware temperature dominates; no duration fallback needed.
        d._last_gripper_temp_c = (73.0, 60.0)
        th = d.get_holding_thermal_status()
        self.assertEqual("critical", th["level"])
        self.assertEqual("t_mos", th["source"])
        d._last_gripper_temp_c = (None, None)
        d._meas[:] = [0.30, 0.0, 0.0]
        d._last_gripper_state = tuple(d._meas)
        d._hold_started_mono = time.monotonic() - 50.0
        th2 = d.get_holding_thermal_status()
        self.assertEqual("duration_fallback", th2["source"])
        self.assertEqual("critical", th2["level"])


class ClientAndAblationTests(unittest.TestCase):
    def test_ensemble_horizon_freeze_border_and_ablation(self):
        arr = np.tile(np.arange(7, dtype=float) * 0.001, (8, 1))
        ens = TemporalActionEnsembler(decay_m=0.35)
        ens.add_chunk(0, arr)
        h = ens.query_horizon(0, 8)
        self.assertEqual((8, 7), h.shape)
        self.assertGreater(float(h[-1, 0]), float(h[0, 0]) - 0.001)
        mon = CameraFreezeMonitor(max_repeat_frames=2, max_ts_stall_s=999.0)
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        self.assertFalse(mon.update(img, 1.0, now_mono=1.0)["frozen"])
        self.assertFalse(mon.update(img, 2.0, now_mono=1.1)["frozen"])
        self.assertTrue(mon.update(img, 3.0, now_mono=1.2)["frozen"])
        fp = compute_border_fingerprint(img)
        stale, dist = is_border_stale(fp, fp, 18.0)
        self.assertFalse(stale)
        base = [{"cell_id": "c", "trial_idx": i, "success": False, "settled_ok": True} for i in range(8)]
        cand = [{"cell_id": "c", "trial_idx": i, "success": i < 4, "settled_ok": True} for i in range(8)]
        rep = compare_groups(base, cand)
        self.assertEqual("underpowered_descriptive_only", rep["statistical_power"])
        self.assertEqual("INDISTINGUISHABLE", rep["verdict"])

    def test_live_cli_mutex_exit2(self):
        py = "/home/knox/miniforge3/envs/rebot/bin/python"
        for argv in (["--live", "--no-estop"], ["--live", "--allow-base-smoke"]):
            proc = subprocess.run([py, str(REPO / "tools" / "smolvla_live.py"), *argv],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
            self.assertEqual(2, proc.returncode)
            self.assertIn("forbidden", proc.stderr)

    def test_shield_rs_topdown_tilt_max_drop_table_z_and_cpp_6arg(self):
        cfg = parse_smolvla_hybrid_config({"table_z_m": 0.05, "floor_extra_margin_m": 0.04, "camera_min_z_m": 0.08})
        actions = np.zeros((4, 7))
        actions[:, 0] = np.linspace(0.001, 0.004, 4)
        Q, V, A = build_vla_horizon_trajectory(actions, np.zeros(6), np.zeros(6), np.zeros(6), control_hz=30.0)
        # ReBot-Arm RS top-down: approach axis tool_x = R[:, 0] points straight down [0, 0, -1],
        # while R[:, 2] is horizontal [1, 0, 0].
        T_top = np.eye(4)
        T_top[:3, :3] = np.array([
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ])
        T_top[2, 3] = 0.14  # table_z(0.05) + max(0.005, 0.036) + 0.04 = 0.126 -> valid if max(), fails if +=
        T_he = np.eye(4)
        T_he[2, 3] = 0.0  # cam at tcp_z=0.14 -> cam_z=0.14 >= table_z(0.05) + 0.08 = 0.13
        calls = []

        class _CppStub:
            def check_points_batch(self, Qa, finger_pts, housing_pts, links, T_he_arg, plane):
                calls.append((Qa.shape, finger_pts, housing_pts, links, plane[0]))
                return np.full((len(Qa), 3), 0.05, dtype=np.float64)

        class _ArmStub:
            def __init__(self):
                self._cm = None
                self.ensured = False

            def _ensure_collision_model(self):
                self.ensured = True
                self._cm = object()

            def _collision_check_q(self, q, scene=None, block_mode="none"):
                return []

        arm = _ArmStub()
        shield = SmolVlaSafetyShield(
            cfg, max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5], joint_lo=[-3] * 6, joint_hi=[3] * 6,
            fk_tcp_fn=lambda q: T_top, T_hand_eye=T_he, cpp_planner=_CppStub(), arm_planner=arm,
            finger_pts=np.zeros((2, 3)), housing_pts=np.zeros((2, 3)),
        )
        v = shield.validate_chunk(Q, V, A, actions7=actions, q_start=np.zeros(6), check_corridor=False)
        self.assertTrue(v.accepted, v)
        self.assertTrue(arm.ensured)
        self.assertEqual(1, len(calls))
        # Verify camera_min_z_m includes table_z_m (0.12 < 0.05 + 0.08 = 0.13)
        T_cam_low = T_top.copy(); T_cam_low[2, 3] = 0.12
        T_he_up = np.eye(4); T_he_up[2, 3] = 0.0
        shield_lowcam = SmolVlaSafetyShield(
            cfg, max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5], joint_lo=[-3] * 6, joint_hi=[3] * 6,
            fk_tcp_fn=lambda q: (lambda m: m)(np.where(True, T_top, T_top)),
            T_hand_eye=np.diag([1.0, 1.0, 1.0, 1.0]),
        )
        # Put camera 0.02 m below TCP -> cam_z = 0.12 < 0.05 + 0.08
        shield_lowcam.T_hand_eye = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.02], [0, 0, 0, 1]], dtype=float)
        # Since R[:, 2] = [1,0,0], shift along local x (downward in base because tool_x = -Z_base)
        shield_lowcam.T_hand_eye = np.array([[1, 0, 0, 0.02], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        vcam = shield_lowcam.validate_chunk(Q, V, A, actions7=actions, q_start=np.zeros(6), check_corridor=False)
        self.assertFalse(vcam.accepted)
        self.assertEqual("camera_height", vcam.reason)

    def test_gripper_tick_auto_latches_open_resets_and_seq_dedups(self):
        d = bare_gripper()
        seq = [0]
        d._gripper_state_seq = 0
        d._empty_grasp_last_seq = -1
        d._slip_last_seq = -1

        def next_meas(pos):
            d._meas[:] = [pos, 0.0, 0.0]
            d._last_gripper_state = tuple(d._meas)
            seq[0] += 1
            d._gripper_state_seq = seq[0]
            return d._last_gripper_state

        d._read_gripper_state_cached = lambda: tuple(d._meas)
        d.set_gripper_teleop_angle_async(0.0)
        # Run gripper_tick ONLY (never calling is_teleop_holding() first):
        # anchor must latch automatically inside gripper_tick.
        next_meas(0.30)
        d.gripper_tick(0.01)
        self.assertIsNotNone(d._hold_anchor_pos)
        # Same seq polled repeatedly by check_teleop_empty_grasp must NOT advance count.
        d._meas[:] = [0.02, 0.0, 0.0]
        d._last_gripper_state = tuple(d._meas)
        seq[0] += 1
        d._gripper_state_seq = seq[0]
        for _ in range(5):
            res_same = d.check_teleop_empty_grasp(empty_margin_rad=0.12)
        self.assertEqual(1, res_same["count"])
        self.assertFalse(res_same["empty_grasp"])
        # open_gripper resets freeze and slip state.
        d._teleop_target_frozen = True
        d._holding_slipped = True
        d._set_position_target = lambda tgt: None
        d.open_gripper(wait=False, allow_release_teleop_holding=True)
        self.assertFalse(d._teleop_target_frozen)
        self.assertFalse(d._holding_slipped)

    def test_bgr_rgb_jpeg_roundtrip_and_npz_replay_and_ablation_manifest(self):
        import base64, cv2
        sys.path.insert(0, str(REPO / "tools"))
        import smolvla_server as srv
        scfg = parse_smolvla_hybrid_config({"wrist_size": [32, 24], "wrist_crop_mode": "center"})
        # Pure red in BGR is (0, 0, 255); server must decode to RGB (255, 0, 0).
        bgr_red = np.zeros((24, 32, 3), dtype=np.uint8)
        bgr_red[:, :] = (0, 0, 255)
        b64 = SmolVlaClient._encode_preprocessed(bgr_red, size=(32, 24), crop_mode="center", roi_norm=None)
        rgb_dec = srv.SmolVlaService._decode_jpeg_b64(b64, name="test")
        self.assertGreater(float(rgb_dec[:, :, 0].mean()), 220.0)
        self.assertLess(float(rgb_dec[:, :, 2].mean()), 35.0)

        # Real demo_trajectory.npz + demo_frames replay path via run_replay.
        msrv, url = smolvla_live._start_mock_server()
        try:
            with tempfile.TemporaryDirectory() as td:
                ep = Path(td) / "ep_real_fmt"
                (ep / "demo_frames").mkdir(parents=True)
                img = np.zeros((240, 320, 3), dtype=np.uint8)
                wfiles = []
                for i in range(3):
                    rel = f"demo_frames/wrist_{i:04d}.jpg"
                    cv2.imwrite(str(ep / rel), img + i * 5)
                    wfiles.append(rel)
                np.savez(
                    ep / "demo_trajectory.npz",
                    t_mono=np.array([1.0, 1.033, 1.066]),
                    q_meas=np.zeros((3, 6)),
                    grip_pos=np.array([1.0, 0.9, 0.8]),
                    phase=np.array(["teach", "replay_fwd", "return_ready"]),
                    wrist_files=np.array(wfiles),
                )
                (ep / "manifest.json").write_text(json.dumps({"task_mode": "place_teach", "target_class": "block"}), encoding="utf-8")
                rcfg = parse_smolvla_hybrid_config({"server_url": url, "horizon_steps": 8, "replan_steps": 4})
                rep = smolvla_live.run_replay(ep, SmolVlaClient(rcfg), rcfg, max_steps=3)
                self.assertTrue(rep["ok"], rep)
                self.assertEqual("place_teach", rep["episode_kind"])
                self.assertEqual(3, rep["frames_replayed"])
                self.assertGreaterEqual(rep["shield_accepted"], 1)

                # Ablation manifest.json + trace.npz directory loading + T4 fault precision.
                gdir = Path(td) / "G4_full_recovery" / "ep_0"
                gdir.mkdir(parents=True)
                (gdir / "manifest.json").write_text(json.dumps({
                    "group": "G4_full_recovery", "cell_id": "G1", "trial_idx": 0,
                    "ok": False, "settled_ok": True,
                    "injected_fault": "camera_freeze", "abort_fault": "camera_freeze",
                }), encoding="utf-8")
                np.savez(gdir / "trace.npz", t_mono=np.array([0.0, 0.002]), q_meas=np.zeros((2, 6)),
                         tau_meas=np.zeros((2, 6)), grip_pos=np.array([1.0, 1.0]))
                loaded = load_records(Path(td) / "G4_full_recovery")
                self.assertEqual(1, len(loaded))
                self.assertEqual(2, len(loaded[0]["trace_rows"]))
                comp = compare_groups(loaded, loaded)
                self.assertEqual(1, comp["t4_faults"]["candidate"]["aborted_ok"])
                self.assertEqual(1.0, comp["t4_faults"]["candidate"]["fault_abort_precision"])
        finally:
            msrv.shutdown()
            msrv.server_close()


if __name__ == "__main__":
    unittest.main()
