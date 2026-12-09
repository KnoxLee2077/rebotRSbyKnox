"""Offline unit & regression tests for 20261202-02 streaming capture & LeRobot v3.0 export.

Zero real camera, CAN motor, mount point, GPU, or network dependency.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[1]
_DEVARM = _REPO / "reference" / "reBot-DevArm-Grasp"
if str(_DEVARM) not in sys.path:
    sys.path.insert(0, str(_DEVARM))

from drivers.camera.base import CameraFrameError  # noqa: E402
from drivers.robot.grasp_driver import GraspDriver  # noqa: E402
import scripts.analysis.export_lerobot_dataset as exporter  # noqa: E402
import scripts.main as main_mod  # noqa: E402
from utils import live_loop, live_ui, place_flow, vlm_flow  # noqa: E402
from utils.dataset_recorder import (  # noqa: E402
    DatasetLogConfig,
    DatasetRecorder,
    EpisodeStreamSampler,
    ThreadedWristCamTap,
    parse_dataset_log_config,
    read_global_cam_bgr,
    read_gripper_telemetry,
)
from utils.place_teach_flow import teach_and_replay_place_key_t  # noqa: E402


def _make_cfg(root: Path, **overrides) -> DatasetLogConfig:
    raw = {
        "enabled": True,
        "root_dir": str(root),
        "require_mount_root": None,
        "min_free_gb": 0.5,
        "queue_maxsize": overrides.pop("queue_maxsize", 8),
        "flush_timeout_s": 3.0,
        **overrides,
    }
    return parse_dataset_log_config(raw)


class _DummyTrace:
    def __init__(self) -> None:
        self.enabled = True
        self.dumped_since: list[float] = []

    def dump(self, path: Path, *, since_t_mono: float | None = None) -> Path:
        self.dumped_since.append(float(since_t_mono or 0.0))
        t = np.linspace(10.0, 11.0, 21, dtype=np.float64)
        cols = [
            "gen", "cb_ms",
            *[f"q_cmd_{i}" for i in range(6)],
            *[f"qd_cmd_{i}" for i in range(6)],
            *[f"q_meas_{i}" for i in range(6)],
            *[f"v_meas_{i}" for i in range(6)],
            *[f"tau_meas_{i}" for i in range(6)],
            "tau_ff_extra_0", "grip_pos", "grip_target", "grip_state",
        ]
        data = np.zeros((len(t), len(cols)), dtype=np.float64)
        np.savez_compressed(
            str(path),
            t=t,
            data=data,
            cols=np.asarray(cols),
            marks=np.asarray(["[]"]),
            rate_hz=np.asarray([500.0]),
        )
        return Path(path)


class StreamConfigAndCliTests(unittest.TestCase):
    def test_default_yaml_defaults_and_cli_mutex(self) -> None:
        raw_default = yaml.safe_load((_DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        dcfg = parse_dataset_log_config(raw_default.get("dataset_log"))
        self.assertFalse(dcfg.enabled)
        self.assertEqual(0.0, dcfg.stream_fps)
        self.assertFalse(dcfg.stream_save_depth)
        self.assertEqual(85, dcfg.stream_jpeg_quality)

        # Fail-closed exit 2 when --dataset-stream / --dataset-stream-fps lack --dataset-log.
        for argv in (["--dataset-stream"], ["--dataset-stream-fps", "15"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        main_mod.parse_args(argv)
                self.assertEqual(2, cm.exception.code)

        # --dataset-log cannot combine with --dry-run even with --dataset-stream.
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                main_mod.parse_args(["--dataset-log", "--dataset-stream", "--dry-run"])
        self.assertEqual(2, cm.exception.code)

        args_stream = main_mod.parse_args(["--dataset-log", "--dataset-stream", "--no-estop"])
        self.assertTrue(args_stream.dataset_log)
        self.assertTrue(args_stream.dataset_stream)
        self.assertIsNone(args_stream.dataset_stream_fps)

        args_fps = main_mod.parse_args(["--dataset-log", "--dataset-stream-fps", "20"])
        self.assertTrue(args_fps.dataset_log)
        self.assertTrue(args_fps.dataset_stream)
        self.assertEqual(20.0, args_fps.dataset_stream_fps)

    def test_parse_dataset_log_config_stream_validation(self) -> None:
        dcfg = parse_dataset_log_config({}, cli_enabled=True, cli_stream=True)
        self.assertEqual(15.0, dcfg.stream_fps)

        dcfg_fps = parse_dataset_log_config({"stream_fps": 10.0}, cli_enabled=True, cli_stream=True)
        self.assertEqual(10.0, dcfg_fps.stream_fps)

        for bad_fps in (True, -1.0, float("nan"), float("inf"), 61.0, "15"):
            with self.subTest(bad_fps=bad_fps):
                with self.assertRaises(ValueError):
                    parse_dataset_log_config({"stream_fps": bad_fps})

        for bad_cli_fps in (0.0, -5.0, 60.5, True, float("nan")):
            with self.subTest(bad_cli_fps=bad_cli_fps):
                with self.assertRaises(ValueError):
                    parse_dataset_log_config({}, cli_enabled=True, cli_stream_fps=bad_cli_fps)

        for bad_jq in (49, 101, True, 85.0):
            with self.subTest(bad_jq=bad_jq):
                with self.assertRaises(ValueError):
                    parse_dataset_log_config({"stream_jpeg_quality": bad_jq})

        with self.assertRaises(ValueError):
            parse_dataset_log_config({"stream_save_depth": "yes"})

    def test_prepare_live_startup_wraps_cam_only_when_streaming(self) -> None:
        raw_default = yaml.safe_load((_DEVARM / "config" / "default.yaml").read_text(encoding="utf-8"))
        raw_default["dataset_log"]["require_mount_root"] = None

        class _StubCam:
            def __init__(self) -> None:
                self._pipeline = None
                self.K = np.eye(3)
                self.D = np.zeros(5)

            def set_align_mode(self, *_a, **_k):
                return None

            def set_frame_sync(self, *_a, **_k):
                return None

            def set_depth_filters(self, *_a, **_k):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            def _make_fake_ops(cam_obj):
                return SimpleNamespace(
                    project_root=_DEVARM,
                    parse_teach_joints=lambda _s: [False] * 6,
                    load_config=lambda _p: yaml.safe_load(yaml.safe_dump(raw_default)),
                    set_cpp_vision_enabled=lambda _v: None,
                    vision_cpp=lambda: None,
                    parse_j1lead_config=lambda _g: None,
                    set_j1lead_config=lambda _c: None,
                    parse_side_reobserve_cfg=lambda _r, _m: {"side_mode": "reobserve"},
                    ensure_rebot_sdk_in_syspath=lambda _r: None,
                    check_workspace_startup=lambda _c: None,
                    make_camera=lambda _c: cam_obj,
                )

            buf = io.StringIO()
            raw_cam_plain = _StubCam()
            with contextlib.redirect_stdout(buf):
                res_plain = live_ui.prepare_live_startup(
                    main_mod.parse_args(["--dataset-log", "--dataset-dir", tmp, "--legacy"]),
                    ops=_make_fake_ops(raw_cam_plain),
                    validate_side_gates_fn=lambda _a, _c: 0,
                )
            self.assertIsNotNone(res_plain)
            try:
                self.assertIs(res_plain["cam"], raw_cam_plain)
                self.assertFalse(isinstance(res_plain["cam"], ThreadedWristCamTap))
            finally:
                res_plain["dataset_recorder"].close(1.0)

            raw_cam_stream = _StubCam()
            with contextlib.redirect_stdout(buf):
                res_stream = live_ui.prepare_live_startup(
                    main_mod.parse_args(["--dataset-log", "--dataset-dir", tmp, "--dataset-stream", "--legacy"]),
                    ops=_make_fake_ops(raw_cam_stream),
                    validate_side_gates_fn=lambda _a, _c: 0,
                )
            self.assertIsNotNone(res_stream)
            try:
                self.assertIsInstance(res_stream["cam"], ThreadedWristCamTap)
                self.assertEqual(15.0, res_stream["dataset_log_cfg"].stream_fps)
                self.assertIsNone(res_stream["cam"]._thread)
            finally:
                res_stream["dataset_recorder"].close(1.0)


class ThreadedWristCamTapTests(unittest.TestCase):
    def test_lifecycle_single_producer_meta_sync_and_close_order(self) -> None:
        events: list[str] = []

        class _FakeCam:
            def __init__(self) -> None:
                self.K = np.eye(3, dtype=np.float64)
                self.D = np.zeros(5, dtype=np.float64)
                self.device_name = "Orbbec-Stub"
                self._pipeline = None
                self.last_frame_meta: dict[str, object] = {}
                self.align_calls: list[str] = []
                self.filter_calls: list[bool] = []
                self._count = 0
                self._lock = threading.Lock()
                self._in_call = 0
                self.max_concurrent = 0
                self.caller_tids: set[int] = set()

            def set_align_mode(self, mode: str) -> None:
                self.align_calls.append(mode)

            def set_depth_filters(self, enabled: bool) -> None:
                self.filter_calls.append(bool(enabled))

            def detect_aruco(self, tag: str) -> str:
                return f"aruco:{tag}"

            def open(self) -> None:
                events.append("cam.open")
                self._pipeline = object()

            def get_latest_frame(self, max_drain: int = 16, stale_wait_s: float = 0.002):
                del max_drain, stale_wait_s
                tid = threading.get_ident()
                with self._lock:
                    self._in_call += 1
                    self.max_concurrent = max(self.max_concurrent, self._in_call)
                    self.caller_tids.add(tid)
                try:
                    time.sleep(0.004)
                    with self._lock:
                        self._count += 1
                        seq = self._count
                    self.last_frame_meta = {
                        "seq": seq,
                        "t_mono_arrival": time.monotonic(),
                        "color_shape": (24, 32, 3),
                        "depth_shape": (24, 32),
                    }
                    color = np.full((24, 32, 3), seq % 250, dtype=np.uint8)
                    color[0, 0, 0] = seq % 250
                    depth = np.full((24, 32), 400 + seq, dtype=np.uint16)
                    return color, depth
                finally:
                    with self._lock:
                        self._in_call -= 1

            def close(self) -> None:
                events.append("cam.close")

        raw_cam = _FakeCam()
        tap = ThreadedWristCamTap(raw_cam, poll_timeout_s=0.5)
        tap.set_align_mode("hw")
        tap.set_depth_filters(True)
        self.assertEqual(["hw"], raw_cam.align_calls)
        self.assertEqual([True], raw_cam.filter_calls)
        self.assertIsNone(tap._thread)
        self.assertEqual("Orbbec-Stub", tap.device_name)
        self.assertEqual("aruco:id7", tap.detect_aruco("id7"))

        tap_seen: list[int] = []

        def _tap_cb(color, _depth, meta, _t_mono) -> None:
            tap_seen.append(int(meta["seq"]))
            if len(tap_seen) == 1:
                raise RuntimeError("boom in tap callback")
            self.assertEqual(int(meta["seq"]) % 250, int(color[0, 0, 0]))

        tap.set_tap(_tap_cb)
        tap.open()
        self.assertIsNotNone(tap._thread)
        with contextlib.redirect_stdout(io.StringIO()):
            tap.warm_up(3)
        self.assertIn("color_shape", tap.last_frame_meta)

        prev_seq = int(tap.last_frame_meta["seq"])
        for _ in range(5):
            c, d = tap.get_latest_frame()
            self.assertIsNotNone(c)
            self.assertIsNotNone(d)
            cur_seq = int(tap.last_frame_meta["seq"])
            self.assertGreater(cur_seq, prev_seq)
            self.assertEqual(cur_seq % 250, int(c[0, 0, 0]))
            prev_seq = cur_seq

        worker_thread = tap._thread
        tap.close()
        events.append("after.tap.close")
        self.assertFalse(worker_thread.is_alive())
        self.assertEqual(["cam.open", "cam.close", "after.tap.close"], events)
        self.assertEqual(1, raw_cam.max_concurrent)
        self.assertEqual(1, len(raw_cam.caller_tids))
        self.assertGreaterEqual(len(tap_seen), 5)

    def test_fatal_camera_frame_error_propagates(self) -> None:
        class _FailCam:
            last_frame_meta: dict[str, object] = {}

            def get_latest_frame(self):
                raise CameraFrameError("60 consecutive frame read failures")

            def close(self):
                return None

        tap = ThreadedWristCamTap(_FailCam(), poll_timeout_s=0.5)
        try:
            with self.assertRaises(CameraFrameError):
                tap.get_frame()
            with self.assertRaises(CameraFrameError):
                tap.get_latest_frame()
        finally:
            tap.close()


class StreamSamplerAndLoopTests(unittest.TestCase):
    def test_grasp_driver_read_only_snapshot_and_no_fake_zero(self) -> None:
        drv = object.__new__(GraspDriver)
        drv._state_lock = threading.Lock()
        drv._last_gripper_state = None
        drv._target_pos = 5.0
        drv._state = "idle"
        drv._gripper_state_fresh = False

        self.assertIsNone(drv.get_gripper_position())
        snap0 = drv.get_gripper_snapshot()
        self.assertIsNone(snap0["pos"])
        self.assertEqual(5.0, snap0["target_pos"])
        self.assertEqual("idle", snap0["state"])
        self.assertFalse(snap0["fresh"])

        drv._last_gripper_state = (1.72, -0.05, 0.41)
        drv._state = "holding"
        drv._gripper_state_fresh = True
        self.assertAlmostEqual(1.72, drv.get_gripper_position(), places=6)
        snap1 = drv.get_gripper_snapshot()
        self.assertAlmostEqual(1.72, snap1["pos"], places=6)
        self.assertAlmostEqual(-0.05, snap1["vel"], places=6)
        self.assertAlmostEqual(0.41, snap1["torq"], places=6)
        self.assertEqual("holding", snap1["state"])
        self.assertTrue(snap1["fresh"])

    def test_sampler_throttle_backpressure_and_live_loop_rt_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            # 1) Backpressure: _demo_q (min 128 slots) drops excess cleanly without blocking.
            rec_bp = DatasetRecorder(_make_cfg(root, queue_maxsize=2, stream_fps=60.0), project_root=Path(tmp))
            ep_bp = rec_bp.begin_episode(task_mode="grasp")
            orig_write = rec_bp._write_demo_frame
            gate = threading.Event()
            in_write = threading.Event()

            def _slow_write(frame):
                in_write.set()
                gate.wait(timeout=1.0)
                orig_write(frame)

            rec_bp._write_demo_frame = _slow_write  # type: ignore[method-assign]
            sampler_bp = EpisodeStreamSampler(
                rec_bp,
                ep_bp,
                fps=60.0,
                read_robot_fn=lambda _t: {"q_meas": np.zeros(6), "grip_pos": 5.0},
            )
            img = np.zeros((16, 16, 3), dtype=np.uint8)
            sampler_bp.on_frame(img, None, {"t_mono_arrival": 10.0}, 10.0)
            self.assertTrue(in_write.wait(timeout=1.0))
            t0 = time.monotonic()
            for i in range(1, 150):
                sampler_bp.on_frame(img, None, {"t_mono_arrival": 10.0 + i * 0.02}, 10.0 + i * 0.02)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.25)
            self.assertGreater(sampler_bp.dropped_frames, 0)
            gate.set()
            rec_bp.end_episode(ep_bp, ok=True)
            self.assertTrue(rec_bp.close(3.0)["completed"])

        # 2) Throttle check + live_loop round with RtLoopCore.lookup_q_meas & SetpointStream fallback.
        with tempfile.TemporaryDirectory() as tmp2:
            tmp_p = Path(tmp2)
            rec = DatasetRecorder(
                _make_cfg(tmp_p / "episodes", queue_maxsize=16, stream_fps=15.0),
                project_root=tmp_p,
                runtime_config={},
            )
            ep_t = rec.begin_episode(task_mode="grasp")
            samp_t = EpisodeStreamSampler(
                rec,
                ep_t,
                fps=15.0,
                read_robot_fn=lambda _t: {"q_meas": np.zeros(6), "grip_pos": 5.0},
            )
            img = np.full((16, 16, 3), 50, dtype=np.uint8)
            for ts in (1.0, 1.02, 1.04, 1.07, 1.14):
                samp_t.on_frame(img, None, {"t_mono_arrival": ts}, ts)
            self.assertEqual(3, samp_t.pushed_frames)
            self.assertEqual(2, samp_t.skipped_throttle)
            rec.end_episode(ep_t, ok=True)

            class _FakeStreamCam:
                last_frame_meta: dict[str, object] = {}

                def open(self):
                    return None

                def get_latest_frame(self):
                    time.sleep(0.01)
                    self.last_frame_meta = {"t_mono_arrival": time.monotonic()}
                    return np.full((24, 32, 3), 90, dtype=np.uint8), np.full((24, 32), 300, dtype=np.uint16)

                def close(self):
                    return None

            tap = ThreadedWristCamTap(_FakeStreamCam())
            tap.open()

            class _FakeRtCore:
                def lookup_q_meas(self, t_mono: float) -> np.ndarray:
                    del t_mono
                    return np.array([0.1, 0.2, 0.3, -0.4, 0.5, 0.6], dtype=np.float64)

            class _FakeStream:
                def eval_state_at(self, _t: float):
                    return np.array([0.11, 0.21, 0.31, -0.39, 0.51, 0.61]), np.zeros(6), np.zeros(6), 1

            trace_stub = _DummyTrace()
            fake_drv = SimpleNamespace(
                _rt_core=_FakeRtCore(),
                _trace=trace_stub,
                get_gripper_snapshot=lambda: {
                    "pos": 1.9, "vel": 0.0, "torq": 0.3,
                    "target_pos": 1.8, "state": "holding", "fresh": True,
                },
            )
            fake_ctrl = SimpleNamespace(
                _smooth_stream=_FakeStream(),
                _q_target=np.zeros(6),
            )
            fake_global = SimpleNamespace(
                cam=SimpleNamespace(latest=lambda max_age_s=0.5: (np.full((24, 32, 3), 120, dtype=np.uint8), time.monotonic(), None))
            )
            fake_ops = SimpleNamespace(
                project_root=tmp_p,
                read_arm_joint_positions=lambda _c: np.zeros(6),
            )
            ui_ka = SimpleNamespace(stage="visual_servo")

            def _fake_impl(**kwargs):
                self.assertIn("dataset_ctx", kwargs)
                time.sleep(0.18)
                ui_ka.stage = "close_gripper"
                time.sleep(0.12)
                return {"status": "holding", "class_name": "red block"}

            try:
                with mock.patch.object(vlm_flow, "_run_single_grasp_round_impl", side_effect=_fake_impl):
                    res = live_loop.run_single_grasp_round(
                        state=SimpleNamespace(), ops=fake_ops, vlm_ctrl=SimpleNamespace(),
                        args=SimpleNamespace(dry_run=False, side=True), rt_params=None,
                        cfg={}, ready_cfg={}, yolo_opts={}, j1lead_cfg=None, side_reobs_cfg={},
                        side_env=None, place_state=None, global_cam_session=fake_global,
                        att_failed_keys=None, controller=fake_ctrl, grasp_driver=fake_drv,
                        cam=tap, model=None, K=np.eye(3), T_hand_eye=np.eye(4),
                        estop=None, teach_mask=[False] * 6, window_name="w", display_scale=0.5,
                        predict_live=None, resolved_rt_backend="cpp", resolved_planner_backend="cpp",
                        chat_server=None, live_worker=None, scene_3d_worker=None,
                        ui_ka=ui_ka, dataset_recorder=rec,
                    )
                self.assertEqual("holding", res["status"])

                # Also verify Python SetpointStream .eval() fallback when eval_state_at is absent.
                py_ctrl = SimpleNamespace(
                    _smooth_stream=SimpleNamespace(eval=lambda _t: (np.array([0.21, 0.22, 0.23, 0.24, 0.25, 0.26]), np.zeros(6), False, 0.5)),
                    _q_target=np.zeros(6),
                )
                with mock.patch.object(vlm_flow, "_run_single_grasp_round_impl", side_effect=_fake_impl):
                    res_py = live_loop.run_single_grasp_round(
                        state=SimpleNamespace(), ops=fake_ops, vlm_ctrl=SimpleNamespace(),
                        args=SimpleNamespace(dry_run=False, side=False), rt_params=None,
                        cfg={}, ready_cfg={}, yolo_opts={}, j1lead_cfg=None, side_reobs_cfg={},
                        side_env=None, place_state=None, global_cam_session=fake_global,
                        att_failed_keys=None, controller=py_ctrl, grasp_driver=fake_drv,
                        cam=tap, model=None, K=np.eye(3), T_hand_eye=np.eye(4),
                        estop=None, teach_mask=[False] * 6, window_name="w", display_scale=0.5,
                        predict_live=None, resolved_rt_backend="python", resolved_planner_backend="cpp",
                        chat_server=None, live_worker=None, scene_3d_worker=None,
                        ui_ka=ui_ka, dataset_recorder=rec,
                    )
                self.assertEqual("holding", res_py["status"])
            finally:
                try:
                    tap.close()
                finally:
                    self.assertTrue(rec.close(3.0)["completed"])

            manifests = sorted((tmp_p / "episodes").glob("*/ep_*/manifest.json"))
            self.assertEqual(3, len(manifests))
            ep_dir = next(
                m.parent
                for m in manifests
                if (json.loads(m.read_text(encoding="utf-8")).get("extra_meta") or {}).get("side") is True
            )
            ep_py = next(
                m.parent
                for m in manifests
                if (json.loads(m.read_text(encoding="utf-8")).get("extra_meta") or {}).get("side") is False
            )
            m = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(int(m["demo_frame_count"]), 2)
            self.assertEqual("trace.npz", m["trace_file"])
            self.assertGreaterEqual(int(m["notes"]["stream_pushed"]), 2)
            self.assertEqual(0, int(m["notes"]["stream_errors"]))
            self.assertGreaterEqual(len(trace_stub.dumped_since), 1)

            traj = np.load(ep_dir / "demo_trajectory.npz", allow_pickle=True)
            for key in ("q_meas", "q_cmd", "grip_pos", "grip_target", "grip_state", "t_cam_mono", "t_q_mono", "dt_cam_q_ms"):
                self.assertIn(key, traj)
            self.assertTrue(np.allclose(traj["q_meas"][0, :6], [0.1, 0.2, 0.3, -0.4, 0.5, 0.6], atol=1e-9))
            self.assertTrue(np.allclose(traj["q_cmd"][0, :6], [0.11, 0.21, 0.31, -0.39, 0.51, 0.61], atol=1e-9))
            self.assertTrue(np.allclose(traj["dt_cam_q_ms"], 0.0, atol=1e-9))
            self.assertEqual("holding", str(traj["grip_state"][0]))
            self.assertTrue(any(str(p) == "visual_servo" for p in traj["phase"]))
            self.assertTrue(any(str(p) == "close_gripper" for p in traj["phase"]))
            self.assertTrue((ep_dir / str(traj["global_files"][0])).is_file())

            traj_py = np.load(ep_py / "demo_trajectory.npz", allow_pickle=True)
            self.assertTrue(np.allclose(traj_py["q_cmd"][0, :6], [0.21, 0.22, 0.23, 0.24, 0.25, 0.26], atol=1e-9))


class PlaceTeachStreamRegressionTests(unittest.TestCase):
    def test_place_teach_records_global_cam_latest_gripper_snapshot_and_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            rec = DatasetRecorder(
                _make_cfg(tmp_p / "episodes"),
                project_root=tmp_p,
                runtime_config={},
            )
            q_pose = [np.array([0.0, 0.8, 1.2, -1.0, 0.0, 0.0], dtype=np.float64)]
            path_q = [
                np.array([0.0, 0.8, 1.2, -1.0, 0.0, 0.0], dtype=np.float64),
                np.array([0.2, 0.95, 1.35, -1.1, 0.05, 0.0], dtype=np.float64),
                np.array([0.45, 1.15, 1.50, -1.25, 0.1, -0.1], dtype=np.float64),
            ]
            tick = {"k": 0}

            def _wait_key(_ms: int) -> int:
                i = tick["k"]
                tick["k"] += 1
                if i < len(path_q):
                    q_pose[0] = path_q[i].copy()
                    return 255
                return 13

            fake_cv2 = SimpleNamespace(
                FONT_HERSHEY_SIMPLEX=0, INTER_AREA=0,
                putText=lambda *_a, **_k: None,
                resize=lambda img, *_a, **_k: img,
                imshow=lambda *_a, **_k: None,
                waitKey=_wait_key,
            )
            trace_stub = _DummyTrace()
            drv = SimpleNamespace(
                _trace=trace_stub,
                get_tcp_pose=lambda: np.eye(4, dtype=np.float64),
                get_gripper_position=lambda: 1.85,
                get_gripper_snapshot=lambda: {
                    "pos": 1.85, "vel": 0.0, "torq": 0.25,
                    "target_pos": 1.80, "state": "holding", "fresh": True,
                },
                open_gripper=lambda *_a, **_k: True,
                release_gripper=lambda *_a, **_k: True,
            )
            ctrl = SimpleNamespace(
                _n=6,
                _q_target=path_q[0].copy(),
                _smooth_stream=None,
                get_joint_positions=lambda: q_pose[0].copy(),
            )
            cam = SimpleNamespace(
                get_latest_frame=lambda: (
                    np.full((48, 64, 3), 100, dtype=np.uint8),
                    np.full((48, 64), 300, dtype=np.uint16),
                )
            )
            global_cam_session = SimpleNamespace(
                cam=SimpleNamespace(
                    latest=lambda max_age_s=0.5: (np.full((48, 64, 3), 77, dtype=np.uint8), time.monotonic(), None)
                )
            )
            ops = SimpleNamespace(
                cv2=fake_cv2,
                estop_ctx=lambda _s: contextlib.nullcontext(),
                move_ready_g=lambda *_a, **_k: None,
                stiffen_j1_and_update_ready=lambda *_a, **_k: (None, True),
                mount_free_j1=lambda *_a, **_k: (None, None, 0.0),
                read_arm_joint_positions=lambda _c: q_pose[0].copy(),
                run_path=lambda _c, _d, Q, _w, _s, _l: None,
                wait_settle=lambda _s: None,
            )

            res = teach_and_replay_place_key_t(
                wrist_cam=cam, controller=ctrl, grasp_driver=drv,
                cfg={"estop": {"monitor": {}}, "robot": {"motion_smoothing": {}}},
                ready_cfg={"q": path_q[0]}, grasp_cfg={"table_z_m": 0.0, "max_joint_vel": 0.9},
                need_ready=False, j1_soft_active=False, j1_teach_session=None,
                q_ready_orig=None, ready_override_data=None,
                global_cam_session=global_cam_session,
                target_class="yellow block", dataset_recorder=rec,
                project_root=tmp_p, ops=ops, K=np.eye(3), T_hand_eye=np.eye(4),
                log=lambda _s: None,
            )
            self.assertTrue(res["saved"])
            self.assertTrue(rec.close(3.0)["completed"])
            ep_dir = next((tmp_p / "episodes").glob("*/ep_*/manifest.json")).parent
            manifest = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual("trace.npz", manifest["trace_file"])
            traj = np.load(ep_dir / "demo_trajectory.npz", allow_pickle=True)
            self.assertTrue(any(str(g).startswith("demo_frames/global_") for g in traj["global_files"]))
            self.assertTrue(np.all(np.isfinite(traj["grip_pos"])))
            self.assertTrue(np.allclose(traj["grip_target"], 1.80, atol=1e-9))
            self.assertEqual("holding", str(traj["grip_state"][0]))
            self.assertIsNotNone(read_global_cam_bgr(global_cam_session))
            self.assertEqual(1.85, read_gripper_telemetry(drv)[0])


class LeRobotExporterCoreTests(unittest.TestCase):
    def test_selftest_and_rebot_fail_closed_export(self) -> None:
        self.assertEqual(0, exporter.run_selftest())
        proc = subprocess.run(
            [sys.executable, str(_DEVARM / "scripts" / "analysis" / "export_lerobot_dataset.py"), "--selftest"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(0, proc.returncode, proc.stderr)
        self.assertIn("SELFTEST PASS", proc.stdout)

        self.assertEqual((320, 240), exporter.parse_image_size("320x240"))
        self.assertEqual((256, 256), exporter.parse_image_size("256"))
        with self.assertRaises(ValueError):
            exporter.parse_image_size("0x10")

        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    exporter.export_dataset(tmp, Path(tmp) / "out")
            self.assertEqual(2, cm.exception.code)


    def test_uniform_grid_gap_policy_warn_longest_run_and_skip_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info = exporter._make_synthetic_episode(root, "ep_gap", base_t=400.0)
            npz_path = info["ep_dir"] / "demo_trajectory.npz"
            with np.load(str(npz_path), allow_pickle=True) as z:
                payload = {k: z[k] for k in z.files}
            n = len(payload["t_cam_mono"])
            # Uniform 30 Hz samples with grid slots 4..7 missing: exactly the
            # 2600->8 silent-cropping failure mode this policy must expose.
            slots = np.array([0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18][:n], dtype=np.float64)
            if len(slots) < n:
                slots = np.concatenate([slots, slots[-1] + 1 + np.arange(n - len(slots))])
            t = 400.0 + slots / 30.0
            payload["t_mono"] = t
            payload["t_cam_mono"] = t
            payload["t_q_mono"] = t
            np.savez_compressed(str(npz_path), **payload)

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                longest = exporter.align_episode_frames(
                    info["ep_dir"], target_fps=30.0, resample_mode="uniform", gap_policy="longest_run",
                )
            self.assertIn("grid_gap", stderr.getvalue())
            self.assertGreater(longest["frames_after_noop"], 0)
            self.assertEqual("", str(longest.get("skip_reason") or ""))

            skipped = exporter.align_episode_frames(
                info["ep_dir"], target_fps=30.0, resample_mode="uniform",
                gap_policy="skip_episode", max_gap_drop_ratio=0.02,
            )
            self.assertEqual(0, int(skipped["frames_after_noop"]))
            self.assertEqual("grid_gap", str(skipped.get("skip_reason")))
            rep = skipped["gap_report"]
            self.assertTrue(bool(rep["skipped"]))
            self.assertGreaterEqual(int(rep["dropped_frames"]), 3)
            self.assertGreater(float(rep["drop_ratio"]), 0.02)

            with self.assertRaises(ValueError):
                exporter.align_episode_frames(info["ep_dir"], target_fps=30.0, resample_mode="uniform", gap_policy="bad")
            with self.assertRaises(ValueError):
                exporter.align_episode_frames(info["ep_dir"], target_fps=30.0, resample_mode="uniform", max_gap_drop_ratio=1.5)

    def test_teleop_dataset_gate_selftest(self):
        proc = subprocess.run(
            [sys.executable, str(_DEVARM / "scripts" / "checks" / "teleop_dataset_gate_offline_check.py"), "--selftest"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(0, proc.returncode, proc.stderr)
        self.assertIn("SELFTEST PASS", proc.stdout)

    def test_segments_slicing_non_destructive_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            info = exporter._make_synthetic_episode(root, "ep_seg")
            ep_dir = info["ep_dir"]
            npz_path = ep_dir / "demo_trajectory.npz"
            with np.load(str(npz_path), allow_pickle=True) as z:
                payload = {k: z[k] for k in z.files}
            n = len(payload["t_mono"])
            t = 100.0 + np.arange(n, dtype=np.float64) / 30.0
            payload["t_mono"] = t
            payload["t_cam_mono"] = t
            payload["t_q_mono"] = t
            payload["q_meas"] = np.zeros((n, 6), dtype=np.float64)
            payload["q_cmd"] = np.zeros((n, 6), dtype=np.float64)
            payload["grip_pos"] = np.full(n, 4.0, dtype=np.float64)
            payload["grip_target"] = np.full(n, 4.0, dtype=np.float64)
            np.savez_compressed(str(npz_path), **payload)

            m_path = ep_dir / "manifest.json"
            m = json.loads(m_path.read_text(encoding="utf-8"))
            m["ok"] = False
            m["extra_meta"] = {
                "task_text": "round trip task",
                "split_tag": "train",
                "segments": [
                    {
                        "segment_id": "seg0",
                        "start_f": 2,
                        "end_f": 10,
                        "task_text": "single way slice",
                        "ok": True,
                    },
                    {
                        "segment_id": "seg1",
                        "start_f": 10,
                        "end_f": 14,
                        "task_text": "ignored return slice",
                        "ok": False,
                    },
                ],
            }
            m_path.write_text(json.dumps(m), encoding="utf-8")

            raw_before = npz_path.read_bytes()
            ep_dirs = exporter.discover_episodes(root, only_ok=True)
            self.assertEqual([ep_dir], ep_dirs)

            specs = exporter.expand_episode_specs(ep_dirs, only_ok=True)
            self.assertEqual(1, len(specs))
            self.assertEqual((2, 10), specs[0]["frame_range"])
            self.assertEqual("single way slice", specs[0]["task_override"])
            self.assertEqual("ep_seg#seg0", specs[0]["episode_id_override"])

            al = exporter.align_episode_frames(
                specs[0]["ep_dir"],
                target_fps=30.0,
                resample_mode="uniform",
                trim_static_ends=False,
                frame_range=specs[0]["frame_range"],
                task_override=specs[0]["task_override"],
                episode_id_override=specs[0]["episode_id_override"],
            )
            self.assertEqual("ep_seg#seg0", al["episode_id"])
            self.assertEqual("single way slice", al["task"])
            self.assertEqual(8, int(al["frames_raw"]))
            self.assertEqual(8, int(al["frames_after_noop"]))
            self.assertEqual(raw_before, npz_path.read_bytes())

            with self.assertRaises(ValueError):
                exporter.align_episode_frames(ep_dir, target_fps=30.0, frame_range=(10, 10))
            with self.assertRaises(ValueError):
                exporter.align_episode_frames(ep_dir, target_fps=30.0, frame_range=(0, n + 5))

    @staticmethod
    def _make_clutch_episode(
        root: Path,
        name: str,
        *,
        slip_rad: float = 0.0,
        drop_idx: tuple[int, int] = (),
        with_notes: bool = True,
        handoff_fallback: bool = False,
        period_s: float = 1.0 / 30.0,
    ) -> Path:
        """Synthetic teleop episode with a 1.8 s record-time clutch-hold hole.

        500 Hz trace profile: segment 1 decelerates ~1.4 rad/s into the frozen
        hold pose (cosine-blend, acc < 5.5 rad/s^2), stays flat through the
        pause, then resumes on segment 2. Demo frames exist only outside the
        pause window, exactly like a real V-key episode.
        """
        from scripts.checks.teleop_dataset_gate_offline_check import check_episode  # noqa: F401

        ep_dir = root / "20261209" / name
        (ep_dir / "demo_frames").mkdir(parents=True, exist_ok=True)
        base_t = 500.0
        n1, n2 = 45, 45
        t1 = base_t + np.arange(n1, dtype=np.float64) * period_s
        p_start = float(t1[-1] + 0.5 * period_s)
        p_end = p_start + 1.8
        t2 = p_end + 0.5 * period_s + np.arange(n2, dtype=np.float64) * period_s
        drop = set(range(drop_idx[0], drop_idx[1])) if drop_idx else set()
        keep = [i for i in range(n1 + n2) if i not in drop]
        t_all = np.concatenate([t1, t2])[keep]

        def prof(tv: float) -> float:
            if tv <= t1[0]:
                return 0.0
            if tv <= p_start:
                u = min(1.0, (tv - t1[0]) / (p_start - t1[0]))
                return 0.5 * (1.0 - math.cos(math.pi * u))           # 0 -> 1 (1.4 rad/s peak on J6)
            if tv <= p_end:
                return 1.0                                          # CLUTCH_HOLD: frozen
            if tv <= t2[-1]:
                u = min(1.0, (tv - p_end) / (t2[-1] - p_end))
                return 1.0 + 0.4 * 0.5 * (1.0 - math.cos(math.pi * u))
            return 1.4

        # 500 Hz trace covering the whole episode incl. the hold (RT keeps
        # running while recording is paused).
        t_tr = np.arange(base_t - 0.02, t2[-1] + 0.02 + 1e-9, 0.002, dtype=np.float64)
        cols = [
            "gen", "cb_ms",
            *[f"q_cmd_{i}" for i in range(6)],
            *[f"qd_cmd_{i}" for i in range(6)],
            *[f"q_meas_{i}" for i in range(6)],
            *[f"v_meas_{i}" for i in range(6)],
            *[f"tau_meas_{i}" for i in range(6)],
            "tau_ff_extra_0", "grip_pos", "grip_target", "grip_state",
        ]
        data = np.zeros((len(t_tr), len(cols)), dtype=np.float64)
        ci = {c: i for i, c in enumerate(cols)}
        for j in range(6):
            s_j = 1.337 * (j + 1) / 6.0     # J6 peaks at ~1.4 rad/s
            off_j = 0.03 * (j + 1)
            for k, tv in enumerate(t_tr):
                post = float(tv >= p_end)
                data[k, ci[f"q_meas_{j}"]] = off_j + s_j * prof(tv) + slip_rad * post
                data[k, ci[f"q_cmd_{j}"]] = off_j + s_j * prof(tv) + 0.002 + slip_rad * post
        data[:, ci["grip_pos"]] = 5.0 - 3.2 * np.clip((t_tr - p_end - 0.15) / 0.6, 0.0, 1.0)
        data[:, ci["grip_target"]] = np.where(t_tr >= p_end, 1.8, 5.0)
        np.savez_compressed(
            str(ep_dir / "trace.npz"), t=t_tr, data=data, cols=np.asarray(cols),
            marks=np.asarray(["[]"]), rate_hz=np.asarray([500.0]),
        )

        n = len(t_all)
        q_meas = np.zeros((n, 6))
        q_cmd = np.zeros((n, 6))
        for i, tv in enumerate(t_all):
            post = float(tv >= p_end)
            for j in range(6):
                s_j = 1.337 * (j + 1) / 6.0
                q_meas[i, j] = 0.03 * (j + 1) + s_j * prof(tv) + slip_rad * post
                q_cmd[i, j] = q_meas[i, j] + 0.002 + 0.0002 * i
        # Measured gripper slews (cannot teleport like a commanded target):
        # still across the seam, closes 0.15 s after resume (same 0.6 s slew
        # as the 500 Hz trace column above).
        grip_pos = (5.0 - 3.2 * np.clip((t_all - p_end - 0.15) / 0.6, 0.0, 1.0)).astype(np.float64)
        w_files = []
        for i in range(n):
            rel = f"demo_frames/wrist_{i:04d}.jpg"
            cv2.imwrite(str(ep_dir / rel), np.full((64, 64, 3), 30 + i, np.uint8))
            w_files.append(rel)
        np.savez_compressed(
            str(ep_dir / "demo_trajectory.npz"),
            t_mono=t_all, t_cam_mono=t_all, t_q_mono=t_all,
            dt_cam_q_ms=np.zeros(n),
            q_meas=q_meas, q_cmd=q_cmd, qd_meas=np.zeros((n, 6)),
            tcp_mat4=np.repeat(np.eye(4)[None], n, axis=0),
            T_cam2base=np.repeat(np.eye(4)[None], n, axis=0),
            grip_pos=grip_pos, grip_target=grip_pos.copy(),
            grip_state=np.asarray(["teleop_active"] * n),
            leader_raw=np.zeros((n, 7)),
            phase=np.asarray(["teleop_active"] * n),
            wrist_files=np.asarray(w_files),
            depth_files=np.asarray([""] * n),
            global_files=np.asarray([""] * n),
        )
        manifest: dict[str, Any] = {
            "schema_version": "1.0",
            "episode_id": name,
            "task_mode": "teleop",
            "ok": True,
            "demo_trajectory_file": "demo_trajectory.npz",
            "demo_frame_count": n,
            "extra_meta": {
                "task_text": "pick up the pen and place it into the pen holder",
                "episode_scope": "handoff_grasp",
            },
        }
        if with_notes:
            manifest["notes"] = {
                "clutch_pauses": [{
                    "pause_start_mono": p_start,
                    "pause_end_mono": p_end,
                    "dur_s": 1.8,
                }],
                "clutch_events": [{
                    "resume_mono": p_end,
                    "offset_rad": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                }],
                "handoff_fallback_to_ready": bool(handoff_fallback),
            }
        (ep_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return ep_dir

    def test_export_and_t10_gate_clutch_stitch_and_continuous_timestamps(self):
        from scripts.checks.teleop_dataset_gate_offline_check import check_episode

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = self._make_clutch_episode(root, "ep_clutch")

            al = exporter.align_episode_frames(
                ep, target_fps=30.0, resample_mode="uniform",
                gap_policy="skip_episode", max_gap_drop_ratio=0.02,
            )
            rep = al["gap_report"]
            self.assertEqual("", str(al.get("skip_reason") or ""))
            self.assertFalse(bool(rep["skipped"]))
            self.assertEqual(0, int(rep["dropped_frames"]))
            self.assertEqual(2, int(rep["clutch_segments_stitched"]))
            self.assertGreater(int(al["frames_after_noop"]), 0)
            dts = np.diff(al["timestamps_mono"])
            self.assertGreater(len(dts), 0)
            np.testing.assert_allclose(dts, 1.0 / 30.0, atol=1e-9)
            self.assertLess(float(rep.get("clutch_slip_rad", 0.0)), 0.03)

            rep10 = check_episode(ep)
            self.assertTrue(rep10["passed"], rep10["failed_checks"])
            self.assertEqual(2, int(rep10["metrics"]["clutch_segments"]))
            self.assertLess(float(rep10["metrics"]["clutch_slip_rad"]), 0.03)

            # Negative A: 0.15 rad unrecorded slip across the hold boundary
            # must fail-closed on both the exporter (clutch_slip) and the gate.
            ep_slip = self._make_clutch_episode(root, "ep_clutch_slip", slip_rad=0.15)
            al_s = exporter.align_episode_frames(
                ep_slip, target_fps=30.0, resample_mode="uniform",
                gap_policy="skip_episode", max_gap_drop_ratio=0.02,
            )
            self.assertEqual("clutch_slip", str(al_s["skip_reason"]))
            self.assertTrue(bool(al_s["gap_report"]["skipped"]))
            rep10_s = check_episode(ep_slip)
            self.assertFalse(rep10_s["passed"])
            self.assertIn("clutch_still", rep10_s["failed_checks"])

            # Negative B: 5 real dropped frames inside a segment still skip.
            ep_gap = self._make_clutch_episode(root, "ep_clutch_gap", drop_idx=(5, 10))
            al_g = exporter.align_episode_frames(
                ep_gap, target_fps=30.0, resample_mode="uniform",
                gap_policy="skip_episode", max_gap_drop_ratio=0.02,
            )
            self.assertEqual("grid_gap", str(al_g["skip_reason"]))
            self.assertEqual(5, int(al_g["gap_report"]["dropped_frames"]))
            rep10_g = check_episode(ep_gap)
            self.assertFalse(rep10_g["passed"])
            self.assertIn("no_grid_gap", rep10_g["failed_checks"])

            # Regression: identical episode without clutch_pauses notes falls
            # back to the legacy single-grid longest-run semantics.
            ep_no = self._make_clutch_episode(root, "ep_clutch_nono", with_notes=False)
            al_n = exporter.align_episode_frames(
                ep_no, target_fps=30.0, resample_mode="uniform",
                gap_policy="longest_run", max_gap_drop_ratio=0.02,
            )
            rep_n = al_n["gap_report"]
            self.assertIsNone(rep_n.get("clutch_segments_stitched"))
            self.assertGreater(int(rep_n["dropped_frames"]), 0)
            self.assertGreater(int(rep_n["runs_count"]), 1)
            dts_n = np.diff(al_n["timestamps_mono"])
            np.testing.assert_allclose(dts_n, 1.0 / 30.0, atol=1e-9)
            self.assertLess(int(al_n["frames_after_noop"]), int(al["frames_after_noop"]))

            # --skip-handoff-fallback excludes flagged episodes end-to-end.
            root2 = root / "hfb"
            ep_flag = self._make_clutch_episode(
                root2, "ep_clutch_hfb", handoff_fallback=True)
            self.assertTrue(exporter._episode_handoff_fallback(ep_flag))
            self.assertFalse(exporter._episode_handoff_fallback(ep))
            self._make_clutch_episode(root2, "ep_clutch_ok")

            class _FakeDs:
                created = []
                frames = 0

                @classmethod
                def create(cls, **kw):
                    cls.created.append(kw)
                    Path(kw["root"]).mkdir(parents=True, exist_ok=True)
                    return cls()

                def add_frame(self, frame):
                    _FakeDs.frames += 1

                def save_episode(self, **kw):
                    pass

                def finalize(self):
                    pass

            with mock.patch.object(
                exporter, "_import_lerobot_dataset",
                return_value=(_FakeDs, "0.0-test"),
            ):
                summ = exporter.export_dataset(
                    root2, root2 / "lerobot_out", fps=30.0, no_video=True,
                    overwrite=True, skip_handoff_fallback=True,
                )
            self.assertEqual(1, int(summ["episodes_skipped_handoff_fallback"]))
            self.assertEqual(1, int(summ["episodes_exported"]))


if __name__ == "__main__":
    unittest.main()
