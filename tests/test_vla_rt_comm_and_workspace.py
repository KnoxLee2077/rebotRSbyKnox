"""Pure offline acceptance suite for taskbook 20261207-02 Rev.1 (T1~T8)."""
from __future__ import annotations

import ast
import base64
import hashlib
import http.server
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
TOOLS_DIR = REPO / "tools"
for _p in (str(REPO), str(DEVARM), str(DEVARM / "utils"), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.analysis.export_lerobot_dataset import discover_episodes  # noqa: E402
from scripts.analysis.generate_placement_plan import generate_plan  # noqa: E402
from utils.ik_geometry import extract_required_gripper_geom  # noqa: E402
from utils.smolvla_client import (  # noqa: E402
    SmolVlaClient,
    TemporalActionEnsembler,
    compute_grid_aligned_shift,
    parse_smolvla_hybrid_config,
)
from utils.smolvla_hybrid_flow import (  # noqa: E402
    SmolVlaLiveOrchestrator,
    SmolVlaSafetyShield,
)
import tools.eval_vla_offline as eval_vla_offline  # noqa: E402
import tools.init_vla_workspace as init_vla_workspace  # noqa: E402
import tools.smolvla_live as smolvla_live  # noqa: E402
import tools.teleop_collect as teleop_collect  # noqa: E402


def _dummy_runtime(*, swap_applied: int = 2, swap_missed: int = 0) -> SimpleNamespace:
    T_cam2base = np.array([
        [1.0, 0.0, 0.0, 0.35],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.40],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    class _Stream:
        def __init__(self):
            self.active = False
            self.loads = []
            self.load_t0s = []
            self.swaps = []
            self.cuts = []
            self.gen = 1
            self._applied = int(swap_applied)
            self._missed = int(swap_missed)

        def eval_state_at(self, _t):
            return (np.zeros(6), np.zeros(6), np.zeros(6), self.gen)

        def cancel_pending(self):
            pass

        def schedule_swap(self, Q, V, A, dt, t_swap, exp_gen, tol):
            self.swaps.append((Q.copy(), float(t_swap)))
            self._applied += 1
            self.gen += 1
            return self.gen

        def load(self, Q, dt, t0=0.0, V=None, A=None):
            self.loads.append(Q.copy())
            self.load_t0s.append(float(t0))
            self.gen += 1
            return self.gen

        def cut(self, t, s):
            self.cuts.append((float(t), float(s)))
            self.active = False

        def swap_stats(self):
            return (int(self._applied), int(self._missed))

    class _Gripper:
        def __init__(self):
            self.calls = 0
            self.frozen = False
            self.target = 5.0
            self._trace = SimpleNamespace(dump=lambda *a, **k: None)

        def is_teleop_holding(self):
            return False

        def set_gripper_teleop_angle_async(self, ang, **_k):
            self.calls += 1
            self.target = float(ang)

        def freeze_teleop_gripper_target(self, frozen=True):
            self.frozen = bool(frozen)
            return self.target

        def open_gripper(self, wait=False):
            pass

        def get_gripper_snapshot(self):
            return {"pos": 4.8, "target_pos": self.target, "state": "teleop_impedance"}

        def check_teleop_empty_grasp(self, empty_margin_rad=0.12):
            return {"empty_grasp": False}

        def get_holding_thermal_status(self, **_k):
            return {"level": "ok"}

    class _Pl:
        def solve_ik_checked(self, T, s, m):
            return np.array([0.0, 0.1, -0.1, 0.0, 0.0, 0.0]), "ok"

        def margin_deg(self, q):
            return 20.0

        def task_sv_min(self, q):
            return 0.25

        def plan_phase_sync_ptp(self, T, qa, qs, c):
            return {"ok": True, "Q": np.zeros((5, 6)), "V": np.zeros((5, 6)), "A": np.zeros((5, 6)), "duration_s": 0.02}

        def plan_blended_lift_return(self, T, qa, qs, c):
            return {"ok": True, "Q": np.zeros((5, 6)), "V": np.zeros((5, 6)), "A": np.zeros((5, 6)), "duration_s": 0.02}

    def _top_fk(_q):
        T_f = np.eye(4)
        T_f[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        T_f[:3, 3] = [0.35, 0.0, 0.25]
        return T_f

    depth = np.full((240, 320), 400, dtype=np.uint16)
    depth[100:140, 140:180] = 350
    K = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]])

    class _Cam:
        def __init__(self):
            self.K = K
            self.i = 0

        def peek_latest(self):
            self.i += 1
            img = np.full((240, 320, 3), (self.i * 13) % 240, np.uint8)
            meta = {"t_mono_exposure": float(self.i - 1) * (4.0 / 30.0), "tap_seq": self.i}
            return img, depth, meta, self.i

    return SimpleNamespace(
        camera=_Cam(),
        T_he=np.eye(4),
        _max_jvel=[0.9] * 6,
        _ready_cfg={"q_rad": [0.0] * 6},
        _hw={"move_ready": lambda *a, **k: None},
        estop=SimpleNamespace(latched=False),
        controller=SimpleNamespace(_smooth_stream=_Stream()),
        grasp_driver=_Gripper(),
        ik=SimpleNamespace(
            lo=np.full(6, -2.9), hi=np.full(6, 2.9),
            fk_tcp=_top_fk, _planner=_Pl(), finger_pts=None, housing_pts=None,
        ),
        _read_cached_q=lambda: np.zeros(6),
        _wait_stream_cut=lambda *a, **k: None,
    )


class VpaRtCommAndWorkspaceTests(unittest.TestCase):
    def test_01_http_keepalive_default_off_reuse_and_reconnect(self) -> None:
        scfg_default = parse_smolvla_hybrid_config({})
        self.assertFalse(SmolVlaClient(scfg_default).use_keepalive)

        accept_count = {"n": 0}
        req_count = {"n": 0}

        class _CountingServer(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

            def get_request(self):
                conn, addr = super().get_request()
                accept_count["n"] += 1
                return conn, addr

        class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *a):
                return

            def do_POST(self):
                req_count["n"] += 1
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length)
                if req_count["n"] == 3:
                    # Force an abrupt server disconnect to test transparent reconnect.
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                    return
                body = json.dumps({
                    "ok": True,
                    "actions": [[0.0] * 7 for _ in range(16)],
                    "action_dim": 7,
                    "latency_ms": 1.1,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = _CountingServer(("127.0.0.1", 0), _KeepAliveHandler)
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        try:
            host, port = srv.server_address[:2]
            scfg = parse_smolvla_hybrid_config({"server_url": f"http://{host}:{port}"})
            client = SmolVlaClient(scfg, use_keepalive=True)
            img = np.zeros((240, 320, 3), dtype=np.uint8)
            try:
                for _ in range(2):
                    out = client.predict_chunk(img, [0.0] * 7, return_wire_meta=True)
                    self.assertIn("wire_wrist_jpeg_bytes", out)
                    self.assertEqual(
                        hashlib.sha256(out["wire_wrist_jpeg_bytes"]).hexdigest(),
                        out["wire_wrist_jpeg_sha256"],
                    )
                self.assertEqual(accept_count["n"], 1, "keep-alive must reuse 1 TCP connection")
                # Request 3 drops mid-flight, transparent reconnect succeeds on accept #2.
                for _ in range(3):
                    client.predict_chunk(img, [0.0] * 7)
                self.assertEqual(accept_count["n"], 2)
            finally:
                client.close()

            # Custom opener always bypasses keepalive socket and remains compatible.
            seen_urls = []

            class _FakeOpener:
                def open(self, req, timeout=1.0):
                    seen_urls.append(req.full_url if hasattr(req, "full_url") else str(req))
                    return _FakeResp()

            class _FakeResp:
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def read(self):
                    return json.dumps({"ok": True, "actions": [[0.0] * 7]}).encode("utf-8")

            c_open = SmolVlaClient(scfg, opener=_FakeOpener(), use_keepalive=True)
            self.assertFalse(c_open.use_keepalive)
            c_open.predict_chunk(img, [0.0] * 7)
            self.assertEqual(len(seen_urls), 1)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)

    def test_02_grid_aligned_shift_over_cap_reject_deadline_and_perf_guard(self) -> None:
        # Same-scale rounding: t_exp=0.050s (s_obs=round(1.5)=2), t_swap=0.145s (grid=round(4.35)=4) -> k_shift=2
        sh = compute_grid_aligned_shift(
            0.050, 0.145, 0.0,
            control_hz=30.0, chunk_len=16, horizon_steps=8, max_shift_steps=4,
        )
        self.assertTrue(sh["ok"])
        self.assertEqual((sh["s_obs"], sh["grid_idx"], sh["k_shift"]), (2, 4, 2))

        # Monotonic prev_grid_idx fallback rule.
        sh_mono = compute_grid_aligned_shift(
            0.0, 0.01, 0.0,
            control_hz=30.0, chunk_len=16, horizon_steps=8, prev_grid_idx=5,
        )
        self.assertEqual(sh_mono["grid_idx"], 6)

        # lag=5 steps on chunk_size=16, horizon=8 (shift_cap=4) must reject whole chunk, NEVER clamp!
        sh_bad = compute_grid_aligned_shift(
            0.0, 5.0 / 30.0, 0.0,
            control_hz=30.0, chunk_len=16, horizon_steps=8, max_shift_steps=4,
        )
        self.assertFalse(sh_bad["ok"])
        self.assertEqual(sh_bad["reason"], "latency_shift_exceeded")
        self.assertEqual(sh_bad["k_shift"], 5)

        # 8-step stub compatibility degrades cleanly unless strict_shift_cap=True.
        sh_compat = compute_grid_aligned_shift(
            0.0, 0.10, 0.0, control_hz=30.0, chunk_len=8, horizon_steps=8,
        )
        self.assertTrue(sh_compat["ok"] and sh_compat["k_shift"] == 0 and sh_compat["compat_no_slack"])

        # Orchestrator deadline sleep (95ms -> 38.3ms; 180ms -> 0ms), perf_fn call count guard, & async chunk log.
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "chunk_trace.jsonl"
            rt = _dummy_runtime(swap_applied=4, swap_missed=0)
            scfg = parse_smolvla_hybrid_config({"horizon_steps": 8, "replan_steps": 4, "max_consecutive_rejects": 3, "max_retries": 0})
            shield = SmolVlaSafetyShield(
                scfg, max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5], joint_lo=[-2.9] * 6, joint_hi=[2.9] * 6,
            )
            sleeps = []
            orig_peek = rt.camera.peek_latest

            # Stage-0 calls perf_fn twice (stream.load + _stream_wait_done); Stage-1 calls perf_fn
            # exactly 3 times per cycle (start, t_swap, end), never once per timing_ms probe.
            cycle_t0s = [0.0, 4.0 / 30.0, 4.0 / 30.0 + 0.136]
            cycle_works = [0.095, 0.136, 0.210]
            c_idx = {"total_calls": 0}

            def _det_peek():
                s1_idx = max(0, c_idx["total_calls"] - 2)
                k = min(len(cycle_t0s) - 1, s1_idx // 3)
                img, dep, _m, seq = orig_peek()
                return img, dep, {"t_mono_exposure": cycle_t0s[k], "tap_seq": seq}, seq

            rt.camera.peek_latest = _det_peek

            class _DetClient:
                def predict_chunk(self, wrist_bgr, state7, global_bgr=None, task="", reset_queue=False, return_wire_meta=False):
                    s1_idx = max(0, c_idx["total_calls"] - 2)
                    k = min(len(cycle_t0s) - 1, s1_idx // 3)
                    rows = np.zeros((16, 7), dtype=np.float64)
                    # Make cycle 1 rejected by safety shield (large step jump) to test logging of shield-rejected cycles!
                    if k == 1:
                        rows[:, 0] = 0.50
                    rows[:, 6] = 4.8
                    raw_b = SmolVlaClient._encode_preprocessed_bytes(
                        wrist_bgr, size=scfg.wrist_size, crop_mode=scfg.wrist_crop_mode, roi_norm=scfg.wrist_roi,
                    )
                    return {
                        "ok": True,
                        "actions": rows.tolist(),
                        "actions_array": rows,
                        "latency_ms": 12.3,
                        "wire_wrist_jpeg_bytes": raw_b,
                        "wire_wrist_jpeg_sha256": hashlib.sha256(raw_b).hexdigest(),
                    }

            def _det_perf():
                c_idx["total_calls"] += 1
                if c_idx["total_calls"] <= 2:
                    return 0.0
                s1 = c_idx["total_calls"] - 3
                k = min(len(cycle_t0s) - 1, s1 // 3)
                ph = s1 % 3
                if ph == 0:
                    return cycle_t0s[k]
                return cycle_t0s[k] + cycle_works[k]

            order_events = []

            def _rec_sleep(s):
                order_events.append("sleep")
                sleeps.append(float(s))

            orch = SmolVlaLiveOrchestrator(
                runtime=rt,
                client=_DetClient(),
                scfg=scfg,
                shield=shield,
                max_vla_steps=3,
                swap_lead_s=0.012,
                clock_fn=lambda: 1.0 + max(0, c_idx["total_calls"]) * 0.05,
                perf_fn=_det_perf,
                sleep_fn=_rec_sleep,
                chunk_log_path=log_path,
            )
            orch.target_locator_fn = lambda _rt: {"x": 0.35, "y": 0.0, "z_top": 0.04, "table_z_m": 0.0}
            orig_enqueue = orch._chunk_logger.enqueue

            def _tracked_enqueue(*a, **kw):
                order_events.append("enqueue")
                return orig_enqueue(*a, **kw)

            orch._chunk_logger.enqueue = _tracked_enqueue

            rep = orch.run_episode()
            orch.close(timeout_s=3.0)

            self.assertEqual(
                order_events,
                ["enqueue", "sleep", "enqueue", "sleep", "enqueue", "sleep"],
                "async chunk enqueue must occur before deadline sleep on every cycle",
            )
            self.assertEqual(c_idx["total_calls"] - 2, 9, "each cycle must only call perf_fn 3 times (start, t_swap, end)")
            self.assertAlmostEqual(sleeps[0], 4.0 / 30.0 - 0.095, places=4)
            self.assertAlmostEqual(sleeps[1], 0.0, places=6, msg="overrun 136ms cycle must sleep 0")
            self.assertAlmostEqual(sleeps[2], 0.0, places=6, msg="overrun 210ms cycle must sleep 0")
            self.assertEqual(rep["chunks_accepted"], 1)
            self.assertEqual(rep["chunks_rejected"], 2)
            self.assertEqual(rep["latency_shift_rejects"], 1)
            self.assertEqual((rep["swap_applied"], rep["swap_missed"]), (1, 0))
            self.assertGreater(rep["timing_p50_ms"]["log_enqueue_ms"], 0.0)
            self.assertEqual(rep["chunk_log_errors"], 0)
            self.assertTrue(log_path.is_file())

            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 3, "all 3 cycles (accepted, shield-rejected, latency-rejected) must be logged")
            self.assertGreater(rows[0]["timing_ms"]["log_enqueue_ms"], 0.0)
            self.assertTrue(rows[0]["shield_accepted"])
            self.assertFalse(rows[1]["shield_accepted"])
            self.assertIn(rows[1]["shield_reason"], ("velocity_limit_exceeded", "step_vel_exceeded"))
            self.assertFalse(rows[2]["shield_accepted"])
            self.assertEqual(rows[2]["shield_reason"], "latency_shift_exceeded")
            expected_timing_keys = {
                "frame_ms", "infer_client_ms", "infer_server_ms", "traj_ms",
                "shield_ms", "swap_ms", "log_enqueue_ms", "cycle_work_ms",
                "sleep_ms", "cycle_total_ms",
            }
            for r in rows:
                self.assertEqual(set(r["timing_ms"].keys()), expected_timing_keys)
                jpg_p = log_path.parent / r["wrist_jpeg_relpath"]
                self.assertTrue(jpg_p.is_file())
                self.assertEqual(hashlib.sha256(jpg_p.read_bytes()).hexdigest(), r["wrist_jpeg_sha256"])

            # Verify TemporalActionEnsembler.horizon_divergence_rad
            ens = TemporalActionEnsembler(decay_m=0.35)
            c0 = np.zeros((16, 7), dtype=np.float64)
            c1 = np.zeros((16, 7), dtype=np.float64)
            c1[:, 0] = 0.05
            ens.add_chunk(0, c0)
            ens.add_chunk(4, c1)
            div = ens.horizon_divergence_rad(4, 8)
            self.assertIsNotNone(div)
            self.assertAlmostEqual(float(div), 0.05, places=6)

            # Verify _AsyncChunkLogger swallows write errors without crashing control loop.
            from utils.smolvla_hybrid_flow import _AsyncChunkLogger
            bad_logger = _AsyncChunkLogger(Path(td) / "err_trace.jsonl")
            bad_logger.frames_dir.chmod(0o555)
            try:
                ok_enq = bad_logger.enqueue({"episode": 0, "cycle": 0, "raw_actions": [[0.0] * 7]}, wrist_jpeg_bytes=b"\xff\xd8\xff\xd9")
                self.assertTrue(ok_enq)
                bad_logger.flush(timeout_s=2.0)
                bad_logger.close(timeout_s=2.0)
            finally:
                bad_logger.frames_dir.chmod(0o755)

    def test_03_gripper_geom_fail_closed_and_cli_gates(self) -> None:
        cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        geom = extract_required_gripper_geom(cfg)
        self.assertAlmostEqual(geom["fingertip_beyond_tcp_m"], 0.029)
        self.assertAlmostEqual(geom["finger_half_span_m"], 0.045)
        self.assertAlmostEqual(geom["finger_len_m"], 0.088)
        self.assertAlmostEqual(geom["finger_half_thickness_m"], 0.008)

        bad_missing = json.loads(json.dumps(cfg))
        del bad_missing["grasp_pipeline"]["grasp"]["fingertip_beyond_tcp_m"]
        with self.assertRaises(ValueError):
            extract_required_gripper_geom(bad_missing)

        bad_bool = json.loads(json.dumps(cfg))
        bad_bool["grasp_pipeline"]["grasp"]["finger_half_span_m"] = True
        with self.assertRaises(ValueError):
            extract_required_gripper_geom(bad_bool)

        with tempfile.TemporaryDirectory() as td:
            bad_yaml = Path(td) / "bad.yaml"
            bad_yaml.write_text(yaml.safe_dump(bad_missing), encoding="utf-8")
            self.assertEqual(teleop_collect.main(["--live", "--config", str(bad_yaml)]), 2)
            self.assertEqual(smolvla_live.main(["--live", "--config", str(bad_yaml)]), 2)

            # Out-of-range --empty-grasp-margin-rad fails closed exit 2.
            self.assertEqual(smolvla_live.main(["--live", "--empty-grasp-margin-rad", "0.95"]), 2)
            # Valid --empty-grasp-margin-rad overrides in memory cleanly.
            raw = dict(cfg.get("smolvla_hybrid") or {})
            raw["empty_grasp_margin_rad"] = 0.19
            self.assertAlmostEqual(parse_smolvla_hybrid_config(raw).empty_grasp_margin_rad, 0.19)

            # --workspace-dir < 8.0 GB fails closed exit 2 in both entries.
            ws = Path(td) / "ws"
            ws.mkdir()
            with mock.patch.object(teleop_collect, "free_space_gb", return_value=5.5):
                self.assertEqual(teleop_collect.main(["--sim-only", "--workspace-dir", str(ws)]), 2)
            with mock.patch.object(smolvla_live, "free_space_gb", return_value=5.5):
                with self.assertRaises(smolvla_live.StartupGateError):
                    args_ws = smolvla_live.build_parser().parse_args(["--live", "--workspace-dir", str(ws)])
                    smolvla_live.apply_workspace_dir(json.loads(json.dumps(cfg)), args_ws)

            # Valid --workspace-dir overrides dataset_log + default eval_logs output paths.
            cfg_copy = json.loads(json.dumps(cfg))
            args_ok = smolvla_live.build_parser().parse_args(["--live", "--workspace-dir", str(ws)])
            with mock.patch.object(smolvla_live, "free_space_gb", return_value=20.0):
                smolvla_live.apply_workspace_dir(cfg_copy, args_ok)
            self.assertEqual(Path(cfg_copy["dataset_log"]["root_dir"]), (ws / "episodes_hot").resolve())
            self.assertIsNone(cfg_copy["dataset_log"]["require_mount_root"])
            self.assertTrue(str(args_ok.chunk_log).startswith(str((ws / "eval_logs").resolve())))
            self.assertTrue(str(args_ok.output_json).startswith(str((ws / "eval_logs").resolve())))

    def test_04_two_round_plan_val_in_dist_and_train_whitelist(self) -> None:
        plan = generate_plan(in_dist_per_train_cell=1, schedule_order="two_round")
        self.assertEqual(plan["counts"], {"train": 63, "val_holdout": 10, "total": 80, "recovery": 10, "val_in_dist": 7})
        r1 = [e for e in plan["episodes"] if e["round"] == 1]
        r2 = [e for e in plan["episodes"] if e["round"] == 2]
        self.assertEqual(len(r1), 45)
        self.assertEqual(len(r2), 35)
        self.assertEqual({e["placement_slot"] for e in r1}, {f"G{i}" for i in range(1, 10)})
        self.assertEqual(sum(1 for e in r1 if e["split_tag"] == "val_in_dist"), 7)
        self.assertEqual(sum(1 for e in r1 if e["split_tag"] == "val_holdout"), 10)
        self.assertEqual(sum(1 for e in r1 if e["is_recovery_demo"]), 5)
        self.assertEqual({e["recovery_offset_dir"] for e in r1 if e["is_recovery_demo"]}, {"left", "right", "front", "back"})

        # discover_episodes supports val_in_dist cleanly.
        with tempfile.TemporaryDirectory() as td:
            for sp in ("train", "val_in_dist", "val_holdout"):
                ep = Path(td) / f"ep_{sp}"
                ep.mkdir()
                np.savez(ep / "demo_trajectory.npz", t_mono=np.array([0.0, 0.1]))
                (ep / "manifest.json").write_text(json.dumps({
                    "ok": True, "demo_frame_count": 5, "extra_meta": {"split_tag": sp},
                }), encoding="utf-8")
            self.assertEqual(len(discover_episodes(td, split="val_in_dist")), 1)
            self.assertEqual(Path(discover_episodes(td, split="val_in_dist")[0]).name, "ep_val_in_dist")

        # train_smolvla whitelist & self-contained tar & ACT FP32 & hold mock via rebot-vla subprocess.
        vla_py = "/home/knox/miniforge3/envs/rebot-vla/bin/python"
        if Path(vla_py).is_file():
            code = """
import json, sys, tarfile, tempfile
from pathlib import Path
sys.path.insert(0, '/mnt/rebot/rebotRS/tools')
import train_smolvla as ts
import smolvla_server as ss
import colab_smolvla_kit as ck

with tempfile.TemporaryDirectory() as td:
    ds = Path(td) / 'ds'
    ds.mkdir()
    base_sum = {'action_semantics': 'next_grid_q_cmd_at_t_plus_1_over_fps', 'split_filter': 'train'}
    for bad in ('all', 'val_in_dist', 'val_holdout'):
        (ds / 'export_summary.json').write_text(json.dumps({**base_sum, 'split_filter': bad}))
        try:
            ts.load_export_summary(ds)
            raise AssertionError(f'must reject {bad}')
        except ValueError:
            pass
    cmd = ts.build_train_command(
        dataset_dir=ds, output_dir=Path(td)/'out', profile='local_act',
        include_global=False, repo_id='local/x', policy_type='act', chunk_size=16,
        act_scratch_backbone=True,
    )
    j = ' '.join(cmd)
    assert '--policy.type=act' in cmd and '--policy.chunk_size=16' in cmd
    assert '--policy.pretrained_backbone_weights=null' in cmd
    assert 'empty_cameras' not in j and 'scheduler_decay_steps' not in j
    svc = ss.SmolVlaService('mock', mock_policy=True, mock_mode='hold', mock_chunk_size=16)
    import cv2, base64, numpy as np
    ok, enc = cv2.imencode('.jpg', np.zeros((240, 320, 3), np.uint8))
    assert ok
    st = [0.2, -0.1, 0.3, 0.0, 0.4, -0.2, 4.1]
    res = svc.predict_chunk({'wrist_jpeg_b64': base64.b64encode(enc.tobytes()).decode('ascii'), 'state': st, 'task': 'hold'})
    assert len(res['actions']) == 16 and all(np.allclose(r, st, atol=1e-6) for r in res['actions'])

    # Self-contained tar includes _rebot_tools/{train_smolvla,smolvla_server}.py with sha256.
    (ds / 'meta').mkdir()
    (ds / 'meta' / 'info.json').write_text(json.dumps({
        'codebase_version': 'v3.0', 'fps': 30,
        'features': {'observation.state': {'shape': [7]}, 'action': {'shape': [7]}},
    }))
    (ds / 'export_summary.json').write_text(json.dumps({
        **base_sum, 'codebase_version': 'v3.0', 'episodes_exported': 1, 'frames_after_noop': 10,
    }))
    tar_p = Path(td) / 'bundle.tar'
    ck.pack_dataset(ds, tar_p)
    with tarfile.open(tar_p, 'r') as tf:
        names = tf.getnames()
        assert '_rebot_tools/train_smolvla.py' in names and '_rebot_tools/smolvla_server.py' in names
        bm = json.loads(tf.extractfile('colab_bundle_manifest.json').read().decode('utf-8'))
        assert len(bm['rebot_tools']) == 2
print('VLA_PY_CROSS_CHECK_OK')
"""
            proc = subprocess.run([vla_py, "-c", code], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("VLA_PY_CROSS_CHECK_OK", proc.stdout)

        # Verify ACT FP32 autocast guard in tools/smolvla_server.py source.
        srv_src = (TOOLS_DIR / "smolvla_server.py").read_text(encoding="utf-8")
        self.assertIn('self.policy_type == "smolvla" and self.device.startswith("cuda")', srv_src)

    def test_05_eval_vla_offline_ast_and_selftest_and_doc_sync(self) -> None:
        # AST check: control-side tools never import torch/lerobot/transformers.
        for p in (
            TOOLS_DIR / "eval_vla_offline.py",
            TOOLS_DIR / "init_vla_workspace.py",
            TOOLS_DIR / "smolvla_live.py",
            TOOLS_DIR / "teleop_collect.py",
        ):
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            bad = []
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    bad.extend(a.name for a in n.names if a.name.split(".")[0] in ("torch", "lerobot", "transformers"))
                elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in ("torch", "lerobot", "transformers"):
                    bad.append(n.module)
            self.assertEqual([], bad, str(p))

        self.assertEqual(eval_vla_offline.main(["--selftest"]), 0)
        self.assertEqual(init_vla_workspace.main(["--selftest"]), 0)

        # Doc vs default.yaml consistency gate.
        cfg = yaml.safe_load((DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        ms = ((cfg.get("robot") or {}).get("motion_smoothing") or {})
        reobs = (((cfg.get("grasp_pipeline") or {}).get("grasp") or {}).get("reobserve") or {})
        self.assertEqual(ms.get("planner_backend"), "cpp")
        self.assertEqual(ms.get("rt_backend"), "python")
        self.assertTrue(bool(reobs.get("direct_outbound_phase_sync")))
        self.assertTrue(bool(reobs.get("direct_return_blended_arc")))

        cpp_readme = (DEVARM / "cpp_core" / "README.md").read_text(encoding="utf-8")
        arch_md = (REPO / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
        vla_ws_md = (REPO / "docs" / "VLA_WORKSPACE.md").read_text(encoding="utf-8")
        for doc in (cpp_readme, arch_md):
            self.assertIn("planner_backend", doc)
            self.assertIn("direct_outbound_phase_sync", doc)
            self.assertIn("direct_return_blended_arc", doc)
            self.assertNotIn("robot.motion_smoothing.planner_backend: python", doc)
            self.assertNotIn("direct_outbound_phase_sync` / `direct_return_blended_arc` 均 `false`", doc)
        self.assertIn("chkdsk", vla_ws_md)
        self.assertIn("eval_vla_offline.py", vla_ws_md)

    def test_06_audit_fixes_poison_pop_load_t0_swap_delta_and_timeout(self) -> None:
        import time

        # #1a Unit check: pop_chunk discards rejected chunk without touching valid chunks.
        ens = TemporalActionEnsembler(decay_m=0.35)
        c_ok = np.full((16, 7), 0.008, dtype=np.float64)
        c_bad = np.full((16, 7), 0.50, dtype=np.float64)
        ens.add_chunk(0, c_ok)
        ens.add_chunk(4, c_bad)
        self.assertTrue(ens.pop_chunk(4))
        self.assertFalse(ens.pop_chunk(999))
        fused = ens.query_step(4)
        self.assertAlmostEqual(float(fused[0]), 0.008, places=6)

        # #1b Orchestrator check: cycle 1 shield-rejected poison chunk is popped and does NOT poison cycle 2.
        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "poison_pop.jsonl"
            rt = _dummy_runtime()
            scfg = parse_smolvla_hybrid_config({"horizon_steps": 8, "replan_steps": 4, "max_consecutive_rejects": 3, "max_retries": 0})
            shield = SmolVlaSafetyShield(
                scfg, max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5], joint_lo=[-2.9] * 6, joint_hi=[2.9] * 6,
            )
            cyc_t = [0.0, 4.0 / 30.0, 0.16]
            perf_seq = [0.0, 0.04, 0.04, 0.1333, 0.16, 0.16, 0.22, 0.24, 0.24]
            calls = {"n": 0}
            orig_peek = rt.camera.peek_latest

            def _p_peek():
                k = min(2, max(0, calls["n"] - 2) // 3)
                img, dep, _m, seq = orig_peek()
                return img, dep, {"t_mono_exposure": cyc_t[k], "tap_seq": seq}, seq

            rt.camera.peek_latest = _p_peek

            class _PoisonClient:
                def predict_chunk(self, wrist_bgr, state7, **_kw):
                    k = min(2, max(0, calls["n"] - 2) // 3)
                    rows = np.zeros((16, 7), dtype=np.float64)
                    rows[:, 0] = 0.50 if k == 1 else 0.008
                    rows[:, 6] = 4.8
                    return {"ok": True, "actions": rows.tolist(), "actions_array": rows, "latency_ms": 5.0}

            def _p_perf():
                calls["n"] += 1
                if calls["n"] <= 2:
                    return 0.0
                return perf_seq[min(len(perf_seq) - 1, calls["n"] - 3)]

            orch = SmolVlaLiveOrchestrator(
                runtime=rt, client=_PoisonClient(), scfg=scfg, shield=shield,
                max_vla_steps=3, swap_lead_s=0.012,
                clock_fn=lambda: 1.0 + calls["n"] * 0.02,
                perf_fn=_p_perf, sleep_fn=lambda _s: None, chunk_log_path=log_p,
            )
            orch.target_locator_fn = lambda _rt: {"x": 0.35, "y": 0.0, "z_top": 0.04, "table_z_m": 0.0}
            rep = orch.run_episode()
            orch.close(timeout_s=2.0)

            self.assertEqual((rep["chunks_accepted"], rep["chunks_rejected"]), (2, 1))
            rows = [json.loads(ln) for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual([r["shield_accepted"] for r in rows], [True, False, True])
            c2_j0 = np.asarray(rows[2]["exec_horizon"], dtype=np.float64)[:, 0]
            self.assertLess(float(np.max(np.abs(c2_j0 - 0.008))), 1e-4, f"poison chunk contaminated cycle 2: {c2_j0}")

        # #2 Fallback stream.load t0 compensates for traj_ms + shield_ms without extra perf_fn calls.
        rt2 = _dummy_runtime()
        s2 = rt2.controller._smooth_stream
        scfg2 = parse_smolvla_hybrid_config({"horizon_steps": 8, "replan_steps": 4, "max_retries": 0})
        shield2 = SmolVlaSafetyShield(
            scfg2, max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5], joint_lo=[-2.9] * 6, joint_hi=[2.9] * 6,
        )
        orig_eval = s2.eval_state_at
        s2.eval_state_at = lambda t: None if len(s2.loads) >= 1 else orig_eval(t)
        orig_val = shield2.validate_chunk

        def _slow_validate(*a, **kw):
            time.sleep(0.016)
            return orig_val(*a, **kw)

        shield2.validate_chunk = _slow_validate

        class _CleanClient:
            def predict_chunk(self, *_a, **_kw):
                rows = np.zeros((16, 7), dtype=np.float64)
                rows[:, 6] = 4.8
                return {"ok": True, "actions": rows.tolist(), "actions_array": rows, "latency_ms": 4.0}

        orch2 = SmolVlaLiveOrchestrator(
            runtime=rt2, client=_CleanClient(), scfg=scfg2, shield=shield2,
            max_vla_steps=1, swap_lead_s=0.018,
            clock_fn=lambda: 1.0, perf_fn=lambda: 0.100, sleep_fn=lambda _s: None,
        )
        orch2.target_locator_fn = lambda _rt: {"x": 0.35, "y": 0.0, "z_top": 0.04, "table_z_m": 0.0}
        orch2.run_episode()
        self.assertGreaterEqual(len(s2.load_t0s), 2)
        # Constant perf_fn=0.100 -> t_swap=0.118 -> base t_swap-swap_lead_s=0.100; +16ms shield +2ms margin >= 0.116.
        self.assertGreaterEqual(s2.load_t0s[-1], 0.115)

        # #4 Episode-scoped swap_applied / swap_missed delta across multiple episodes.
        rt4 = _dummy_runtime(swap_applied=10, swap_missed=3)
        s4 = rt4.controller._smooth_stream
        orig_peek4 = rt4.camera.peek_latest
        rt4.camera.peek_latest = lambda: (lambda res: (res[0], res[1], {"t_mono_exposure": 0.0, "tap_seq": res[3]}, res[3]))(orig_peek4())
        orig_sched = s4.schedule_swap

        def _sched_ep1(Q, V, A, dt, t_swap, exp_gen, tol):
            if s4._missed < 5:
                s4._missed += 2
            return orig_sched(Q, V, A, dt, t_swap, exp_gen, tol)

        s4.schedule_swap = _sched_ep1
        orch4 = SmolVlaLiveOrchestrator(
            runtime=rt4, client=_CleanClient(), scfg=scfg2, shield=shield2,
            max_vla_steps=1, swap_lead_s=0.012,
            clock_fn=lambda: 1.0, perf_fn=lambda: 0.0, sleep_fn=lambda _s: None,
        )
        shield2.validate_chunk = orig_val
        orch4.target_locator_fn = lambda _rt: {"x": 0.35, "y": 0.0, "z_top": 0.04, "table_z_m": 0.0}
        ep1 = orch4.run_episode()
        ep2 = orch4.run_episode()
        self.assertEqual((ep1["swap_applied"], ep1["swap_missed"]), (1, 2))
        self.assertEqual((ep2["swap_applied"], ep2["swap_missed"]), (1, 0))

        # #5 Keepalive TimeoutError fails fast with zero transparent retry.
        unblock = threading.Event()
        hits = {"n": 0}

        class _SlowHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    _ = self.rfile.read(length)
                hits["n"] += 1
                unblock.wait(timeout=1.5)
                try:
                    body = json.dumps({"ok": True, "actions": [[0.0] * 7]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass

        class _ReuseSlowSrv(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        srv = _ReuseSlowSrv(("127.0.0.1", 0), _SlowHandler)
        port = int(srv.server_address[1])
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        try:
            scfg_to = parse_smolvla_hybrid_config({
                "server_url": f"http://127.0.0.1:{port}",
                "timeout_s": 0.06,
                "max_retries": 0,
            })
            c_to = SmolVlaClient(scfg_to, use_keepalive=True)
            img = np.zeros((48, 64, 3), dtype=np.uint8)
            try:
                with self.assertRaises(TimeoutError):
                    c_to.predict_chunk(img, [0.0] * 7)
                self.assertEqual(hits["n"], 1, "TimeoutError under keepalive must not trigger a transparent retry")
            finally:
                c_to.close()
        finally:
            unblock.set()
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
