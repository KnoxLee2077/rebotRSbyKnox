"""Offline tests for Verification 1 & 2 (camera align_mode/meta, ContinuousObsRecorder,
and continuous_obs_report latency recovery + ±1.5 mm gate).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
if str(DEVARM) not in sys.path:
    sys.path.insert(0, str(DEVARM))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO))

from drivers.camera import make_camera  # noqa: E402
from drivers.camera.orbbec_gemini2 import OrbbecGemini2  # noqa: E402
from utils import base_frame_grasp as bfg  # noqa: E402
from utils.continuous_obs import ContinuousObsRecorder, measure_object_obs  # noqa: E402
from utils.live_ui import inspect_opened_camera  # noqa: E402
from scripts.analysis import continuous_obs_report as obs_rep  # noqa: E402


def _make_fake_pyorbbecsdk(
    *, hw_d2c_supported: bool = True, device_name: str | None = None,
) -> types.ModuleType:
    mod = types.ModuleType("pyorbbecsdk")

    class _Fmt:
        MJPG = "MJPG"
        RGB = "RGB"
        Y16 = "Y16"
        YUYV = "YUYV"

    class _Sensor:
        COLOR_SENSOR = 1
        DEPTH_SENSOR = 2

    class _Align:
        HW_MODE = 1
        SW_MODE = 2

    class _Log:
        FATAL = 4

    class _Profile:
        def __init__(self, w: int, h: int, fmt: str, fps: int) -> None:
            self._w, self._h, self._fmt, self._fps = w, h, fmt, fps

        def get_width(self) -> int:
            return self._w

        def get_height(self) -> int:
            return self._h

        def get_fps(self) -> int:
            return self._fps

        def get_format(self) -> str:
            return self._fmt

        def as_video_stream_profile(self) -> "_Profile":
            return self

    class _PList:
        def __init__(self, profiles: list[_Profile]) -> None:
            self._profiles = profiles

        def get_count(self) -> int:
            return len(self._profiles)

        def get_stream_profile_by_index(self, i: int) -> _Profile:
            return self._profiles[i]

        def get_video_stream_profile(self, w: int, h: int, fmt: str, fps: int) -> _Profile:
            for p in self._profiles:
                if (p._w, p._h, p._fmt, p._fps) == (w, h, fmt, fps):
                    return p
            raise RuntimeError("not found")

        def get_default_video_stream_profile(self) -> _Profile:
            if not self._profiles:
                raise RuntimeError("empty")
            return self._profiles[0]

    class _Frame:
        def __init__(self, w: int, h: int, fmt: str, data: np.ndarray, *, ts_us: int, sys_us: int) -> None:
            self._w, self._h, self._fmt, self._data = w, h, fmt, data
            self._ts_us, self._sys_us = ts_us, sys_us

        def get_width(self) -> int:
            return self._w

        def get_height(self) -> int:
            return self._h

        def get_format(self) -> str:
            return self._fmt

        def get_data(self) -> np.ndarray:
            return self._data

        def get_depth_scale(self) -> float:
            return 1.0

        def get_timestamp_us(self) -> int:
            return self._ts_us

        def get_system_timestamp_us(self) -> int:
            return self._sys_us

        def get_global_timestamp_us(self) -> int:
            return self._ts_us + 100

    class _Frameset:
        def __init__(self, w: int, h: int) -> None:
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            depth = np.full((h, w), 350, dtype=np.uint16)
            ts = 1234567
            sys_us = int(time.time() * 1e6) - 32000
            self._cf = _Frame(w, h, _Fmt.RGB, rgb.reshape(-1), ts_us=ts, sys_us=sys_us)
            self._df = _Frame(w, h, _Fmt.Y16, depth.tobytes(), ts_us=ts - 500, sys_us=sys_us - 500)

        def get_color_frame(self) -> _Frame:
            return self._cf

        def get_depth_frame(self) -> _Frame:
            return self._df

    class _Aggregate:
        FULL_FRAME_REQUIRE = 2

    class _Config:
        def __init__(self) -> None:
            self.align_mode = None
            self.aggregate_mode = None
            self.streams: list[_Profile] = []

        def enable_stream(self, p: _Profile) -> None:
            self.streams.append(p)

        def set_align_mode(self, m: Any) -> None:
            self.align_mode = m

        def set_frame_aggregate_output_mode(self, m: Any) -> None:
            self.aggregate_mode = m

    class _Intr:
        fx = 600.0
        fy = 600.0
        cx = 424.0
        cy = 240.0

    class _CamParam:
        rgb_intrinsic = _Intr()

    class _Pipeline:
        last_instance = None

        def __init__(self) -> None:
            _Pipeline.last_instance = self
            self.sync_enabled = False
            self.started_cfg = None
            self.w, self.h, self.fps = 848, 480, 60

        def get_stream_profile_list(self, sensor: Any) -> _PList:
            if sensor == _Sensor.COLOR_SENSOR:
                return _PList([
                    _Profile(1280, 720, _Fmt.RGB, 30),
                    _Profile(848, 480, _Fmt.RGB, 60),
                ])
            return _PList([
                _Profile(1280, 720, _Fmt.Y16, 30),
                _Profile(848, 480, _Fmt.Y16, 60),
            ])

        def get_d2c_depth_profile_list(self, cp: _Profile, mode: Any) -> _PList:
            if mode == _Align.HW_MODE and not hw_d2c_supported:
                return _PList([])
            return _PList([_Profile(cp.get_width(), cp.get_height(), _Fmt.Y16, cp.get_fps())])

        def enable_frame_sync(self) -> None:
            self.sync_enabled = True

        def start(self, cfg: _Config) -> None:
            self.started_cfg = cfg
            if cfg.streams:
                self.w = cfg.streams[0].get_width()
                self.h = cfg.streams[0].get_height()

        def stop(self) -> None:
            pass

        def wait_for_frames(self, _timeout_ms: int) -> _Frameset:
            return _Frameset(self.w, self.h)

        def get_camera_param(self) -> _CamParam:
            return _CamParam()

        def get_device(self) -> types.SimpleNamespace:
            if device_name is None:
                raise RuntimeError("device metadata unavailable")
            return types.SimpleNamespace(
                get_device_info=lambda: types.SimpleNamespace(get_name=lambda: device_name),
            )

    class _Context:
        def set_logger_severity(self, _sev: Any) -> None:
            pass

    mod.Pipeline = _Pipeline
    mod.Config = _Config
    mod.OBSensorType = _Sensor
    mod.OBFormat = _Fmt
    mod.OBAlignMode = _Align
    mod.OBFrameAggregateOutputMode = _Aggregate
    mod.OBLogSeverity = _Log
    mod.Context = _Context
    return mod


class TestOrbbecAlignAndMeta(unittest.TestCase):
    def test_invalid_align_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            OrbbecGemini2(align_mode="bogus")

    def test_default_sw_mode_and_last_frame_meta(self) -> None:
        fake_sdk = _make_fake_pyorbbecsdk(hw_d2c_supported=True)
        with mock.patch.dict(sys.modules, {"pyorbbecsdk": fake_sdk}):
            cam = OrbbecGemini2(1280, 720, 30)
            cam.open()
            self.assertIsNone(cam.device_name)
            self.assertEqual(cam.active_align_mode, "sw")
            self.assertFalse(fake_sdk.Pipeline.last_instance.sync_enabled)
            color, depth = cam.get_frame()
            self.assertEqual(color.shape, (720, 1280, 3))
            self.assertEqual(depth.shape, (720, 1280))
            meta = cam.last_frame_meta
            self.assertIsNotNone(meta)
            self.assertEqual(meta["align_mode"], "sw")
            self.assertEqual(meta["color_ts_us"], 1234567)
            self.assertEqual(meta["depth_ts_us"], 1234067)
            self.assertIsNotNone(meta["t_mono_arrival"])
            self.assertIsNotNone(meta["color_sys_ts_us"])
            cam.close()
            self.assertIsNone(cam.last_frame_meta)

    def test_sdk_device_name_and_active_intrinsics(self) -> None:
        fake_sdk = _make_fake_pyorbbecsdk(device_name="Gemini 305")
        cam_cfg = {"type": "orbbec_gemini2", "color_width": 848, "color_height": 480, "fps": 60}
        cfg = {"camera": cam_cfg}
        args = types.SimpleNamespace(cam_align=None, cam_res=None, cam_sync=False, observe_log=False)
        expected_K = np.array([[600., 0., 424.], [0., 600., 240.], [0., 0., 1.]])
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            calib = project / "config" / "calibration" / "orbbec_gemini2"
            calib.mkdir(parents=True)
            np.savez(calib / "intrinsics.npz", camera_matrix=np.eye(3), dist_coeffs=[42., 0., 0., 0., 0.])
            with (
                mock.patch.dict(sys.modules, {"pyorbbecsdk": fake_sdk}),
                mock.patch("drivers.camera.__file__", str(project / "drivers/camera/__init__.py")),
            ):
                cam = make_camera(cfg)
                self.assertIsNone(cam.device_name)
                with mock.patch("builtins.print") as log, cam:
                    self.assertEqual(cam.device_name, "Gemini 305")
                    np.testing.assert_array_equal(cam.K, expected_K)
                    np.testing.assert_array_equal(cam.D, np.zeros((1, 5)))
                    np.testing.assert_array_equal(
                        inspect_opened_camera(cam, cam_cfg, cfg, args), expected_K.astype(np.float32),
                    )
                    log.assert_any_call("[Gemini 305] Invalid k1=42.00; using zero distortion")
                    log.assert_any_call("[Camera] SDK device: Gemini 305")
                self.assertIsNone(cam.device_name)

    def test_hw_mode_fail_closed_and_auto_fallback_and_sync(self) -> None:
        fake_no_hw = _make_fake_pyorbbecsdk(hw_d2c_supported=False)
        with mock.patch.dict(sys.modules, {"pyorbbecsdk": fake_no_hw}):
            cam_hw = OrbbecGemini2(1280, 720, 30, align_mode="hw")
            with self.assertRaises(RuntimeError):
                cam_hw.open()

            cam_auto = OrbbecGemini2(1280, 720, 30, align_mode="auto", frame_sync=True)
            cam_auto.open()
            self.assertEqual(cam_auto.active_align_mode, "sw")
            self.assertTrue(fake_no_hw.Pipeline.last_instance.sync_enabled)
            cam_auto.close()

        fake_hw = _make_fake_pyorbbecsdk(hw_d2c_supported=True)
        with mock.patch.dict(sys.modules, {"pyorbbecsdk": fake_hw}):
            cam_ok = OrbbecGemini2(848, 480, 60, align_mode="hw", frame_sync=True)
            cam_ok.open()
            self.assertEqual(cam_ok.active_align_mode, "hw")
            self.assertEqual(cam_ok.actual_color_profile, (848, 480, 60, "RGB"))
            self.assertEqual(cam_ok.actual_depth_profile, (848, 480, 60, "Y16"))
            self.assertEqual(fake_hw.Pipeline.last_instance.started_cfg.aggregate_mode, fake_hw.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
            cam_ok.close()

    def test_get_latest_frame_drains_backlog(self) -> None:
        fake_sdk = _make_fake_pyorbbecsdk(hw_d2c_supported=True)
        calls = {"n": 0}
        orig_wait = fake_sdk.Pipeline.wait_for_frames

        def _fake_wait(self_p, timeout_ms: int):
            calls["n"] += 1
            if timeout_ms == 1 and calls["n"] > 3:
                return None
            return orig_wait(self_p, timeout_ms)

        with mock.patch.object(fake_sdk.Pipeline, "wait_for_frames", _fake_wait):
            with mock.patch.dict(sys.modules, {"pyorbbecsdk": fake_sdk}):
                cam = OrbbecGemini2(848, 480, 60, align_mode="hw")
                cam.open()
                c, d = cam.get_latest_frame()
                self.assertIsNotNone(c)
                self.assertIsNotNone(d)
                self.assertGreater(cam.last_frame_meta["drained_stale"], 0)
                cam.close()

    def test_sdk_distortion_opt_in_and_safe_fallback(self) -> None:
        # 20261130-02 T3/T7: 默认 sdk_distortion=False 不读 SDK 畸变（现役
        # D=0 外参兼容）；opt-in 后取 (1,8) rational；MagicMock/全零/越界
        # 一律安全回退到 file/zero 路径，不影响 Invalid k1 契约。
        class _Dist:
            def __init__(self, **kw: float) -> None:
                for name in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"):
                    setattr(self, name, float(kw.get(name, 0.0)))

        rational = _Dist(k1=0.12, k2=-0.03, p1=0.001, p2=-0.001, k3=0.004,
                         k4=0.001, k5=-0.002, k6=0.0005)

        def _with_dist(dist_obj):
            fake = _make_fake_pyorbbecsdk()
            orig = fake.Pipeline.get_camera_param

            def _gcp(self_p):
                p = orig(self_p)
                p.rgb_distortion = dist_obj
                return p
            fake.Pipeline.get_camera_param = _gcp
            return fake

        # 1) 默认关闭：SDK 畸变存在也不读，仍走 zero 路径
        fake = _with_dist(rational)
        with mock.patch.dict(sys.modules, {"pyorbbecsdk": fake}):
            cam = OrbbecGemini2(848, 480, 60)
            cam.open()
            np.testing.assert_array_equal(cam.D, np.zeros((1, 5)))
            self.assertEqual(cam._distortion_source, "zero")
            cam.close()

        # 2) opt-in：拿到 SDK (1,8) rational 畸变
        fake = _with_dist(rational)
        with mock.patch.dict(sys.modules, {"pyorbbecsdk": fake}):
            cam = OrbbecGemini2(848, 480, 60)
            cam.set_sdk_distortion(True)
            cam.open()
            self.assertEqual(cam.D.shape, (1, 8))
            np.testing.assert_allclose(
                cam.D, [[0.12, -0.03, 0.001, -0.001, 0.004, 0.001, -0.002, 0.0005]])
            self.assertEqual(cam._distortion_source, "sdk")
            cam.close()

        # 3) ctor opt-in 等价路径
        fake = _with_dist(rational)
        with mock.patch.dict(sys.modules, {"pyorbbecsdk": fake}):
            cam = OrbbecGemini2(848, 480, 60, sdk_distortion=True)
            cam.open()
            self.assertEqual(cam.D.shape, (1, 8))
            self.assertEqual(cam._distortion_source, "sdk")
            cam.close()

        # 4) MagicMock / 全零 / 越界 -> 安全回退 zero
        for bad in (mock.MagicMock(), _Dist(), _Dist(k1=42.0)):
            fake = _with_dist(bad)
            with mock.patch.dict(sys.modules, {"pyorbbecsdk": fake}):
                cam = OrbbecGemini2(848, 480, 60, sdk_distortion=True)
                cam.open()
                np.testing.assert_array_equal(cam.D, np.zeros((1, 5)))
                self.assertEqual(cam._distortion_source, "zero")
                cam.close()


class _BoxStub:
    def __init__(self, xyxy: tuple[float, float, float, float], cls_id: int, conf: float) -> None:
        self.xyxy = np.array([list(xyxy)], dtype=np.float32)
        self.cls = np.array([cls_id], dtype=np.int64)
        self.conf = np.array([conf], dtype=np.float32)

    def cpu(self) -> "_BoxStub":
        return self

    def numpy(self) -> np.ndarray:
        return self.xyxy


class _FakeResult:
    def __init__(self, mask: np.ndarray, bbox: tuple[float, float, float, float], name: str = "block") -> None:
        self.names = {0: name}
        self.obb = None
        box = _BoxStub(bbox, 0, 0.93)
        self.boxes = [box]
        self.orig_shape = mask.shape

        class _TensorWrap:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def cpu(self) -> "_TensorWrap":
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

        class _Masks:
            def __init__(self, arr: np.ndarray) -> None:
                self.data = [_TensorWrap(arr.astype(np.float32))]

        self.masks = _Masks(mask)


class TestContinuousObsRecorder(unittest.TestCase):
    def test_measure_object_obs_parity_and_no_global_mutation(self) -> None:
        self.assertFalse(bfg._USE_CPP_VISION)
        h, w = 240, 320
        K = np.array([[400.0, 0.0, 160.0], [0.0, 400.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        depth = np.zeros((h, w), dtype=np.uint16)
        mask = np.zeros((h, w), dtype=np.uint8)
        depth[90:150, 120:200] = 320
        mask[90:150, 120:200] = 1
        T_cb = np.eye(4, dtype=np.float64)
        T_cb[:3, 3] = [0.25, -0.05, 0.40]

        obs_cpp = measure_object_obs(depth, mask, K, T_cb, use_cpp_cloud=True)
        obs_py = measure_object_obs(depth, mask, K, T_cb, use_cpp_cloud=False)
        self.assertIsNotNone(obs_cpp)
        self.assertIsNotNone(obs_py)
        np.testing.assert_allclose(obs_cpp["p_top_cam"], obs_py["p_top_cam"], atol=1e-9)
        np.testing.assert_allclose(obs_cpp["p_top_base_live"], obs_py["p_top_base_live"], atol=1e-9)
        self.assertFalse(bfg._USE_CPP_VISION)

    def test_paused_guarantees_zero_cam_or_predict_race_and_json_roundtrip(self) -> None:
        h, w = 120, 160
        K = np.array([[300.0, 0.0, 80.0], [0.0, 300.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[35:85, 55:105] = 1
        depth = np.full((h, w), 300, dtype=np.uint16)
        color = np.zeros((h, w, 3), dtype=np.uint8)

        state = {"in_cam": 0, "max_cam": 0, "in_pred": 0, "max_pred": 0, "lock": threading.Lock()}

        class _RaceCam:
            def __init__(self) -> None:
                self.last_frame_meta = None

            def get_frame(self):
                with state["lock"]:
                    state["in_cam"] += 1
                    state["max_cam"] = max(state["max_cam"], state["in_cam"])
                try:
                    time.sleep(0.004)
                    now_m = time.monotonic()
                    self.last_frame_meta = {
                        "t_mono_before": now_m - 0.004,
                        "t_mono_arrival": now_m,
                        "t_mono_decoded": now_m,
                        "t_wall_arrival": time.time(),
                        "color_ts_us": 1000,
                        "color_sys_ts_us": int(time.time() * 1e6),
                        "color_global_ts_us": None,
                        "depth_ts_us": 1000,
                        "depth_sys_ts_us": int(time.time() * 1e6),
                        "align_mode": "hw",
                    }
                    return color.copy(), depth.copy()
                finally:
                    with state["lock"]:
                        state["in_cam"] -= 1

        def _predict(img: np.ndarray):
            with state["lock"]:
                state["in_pred"] += 1
                state["max_pred"] = max(state["max_pred"], state["in_pred"])
            try:
                time.sleep(0.003)
                return [_FakeResult(mask, (55, 35, 105, 85), "block")]
            finally:
                with state["lock"]:
                    state["in_pred"] -= 1

        cam = _RaceCam()
        rec = ContinuousObsRecorder(
            cam=cam,
            predict_fn=_predict,
            get_q_fn=lambda: np.zeros(6, dtype=np.float64),
            fk_cam2base_fn=lambda _q: np.eye(4, dtype=np.float64),
            get_stage_fn=lambda: "to_pregrasp",
        )
        rec.start_session(
            target_class="block",
            seed_base_xyz=[0.0, 0.0, 0.3],
            K=K,
            T_hand_eye=np.eye(4),
        )
        time.sleep(0.08)
        for idx in range(3):
            with rec.paused(f"sync_{idx}"):
                cam.get_frame()
                _predict(color)
            time.sleep(0.03)

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "obs.json"
            rec.stop()
            summary = rec.stop_and_save(out_p, trace_path="Log/trace/test_normal.npz")
            self.assertEqual(state["max_cam"], 1)
            self.assertEqual(state["max_pred"], 1)
            self.assertGreater(summary["n_frames"], 5)
            self.assertEqual(summary["errors"], 0)
            saved = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(saved["trace_path"], "Log/trace/test_normal.npz")
            self.assertEqual(len(saved["pause_windows"]), 3)


class TestContinuousObsReport(unittest.TestCase):
    @staticmethod
    def _synth_data(noise_sigma_m: float, delay_s: float = 0.068):
        rng = np.random.default_rng(7)
        T_he = np.eye(4, dtype=np.float64)
        T_he[:3, 3] = [0.04, -0.02, -0.05]

        def fk(q: np.ndarray) -> np.ndarray:
            j1, j2, j3 = float(q[0]), float(q[1]), float(q[2])
            c1, s1 = math.cos(j1), math.sin(j1)
            r = 0.25 + 0.16 * math.cos(j2) + 0.14 * math.cos(j2 + j3)
            z = 0.40 - 0.16 * math.sin(j2) - 0.14 * math.sin(j2 + j3)
            T_ee = np.array([
                [c1, -s1, 0.0, r * c1],
                [s1,  c1, 0.0, r * s1],
                [0.0, 0.0, 1.0, z],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
            return T_ee @ T_he

        n_ticks = 1200
        t0 = 500.0
        t_tr = t0 + np.arange(n_ticks, dtype=np.float64) * 0.002
        s = np.clip((t_tr - (t0 + 0.2)) / 1.0, 0.0, 1.0)
        mj = 10 * s**3 - 15 * s**4 + 6 * s**5
        q_meas = np.zeros((n_ticks, 6), dtype=np.float64)
        q_meas[:, 0] = -1.0 + 0.65 * mj
        q_meas[:, 1] = 0.15 + 0.4 * mj
        q_meas[:, 2] = -0.25 + 0.3 * mj
        q_meas[300, :] = np.nan

        p_obj = np.array([0.46, -0.04, 0.05], dtype=np.float64)
        frames = []
        for k in range(60):
            ta = t0 + 0.15 + k / 30.0
            te = ta - delay_s
            idx = int(np.clip(round((te - t0) / 0.002), 0, n_ticks - 1))
            if np.any(np.isnan(q_meas[idx])):
                idx += 1
            T_cb = fk(q_meas[idx])
            obj_now = p_obj if ta <= t_tr[900] else (p_obj + np.array([0.0, 0.0, 0.05]))
            p_cam = T_cb[:3, :3].T @ (obj_now - T_cb[:3, 3]) + rng.normal(0.0, noise_sigma_m, 3)
            frames.append({
                "seq": k,
                "detected": True,
                "t_mono_arrival": ta,
                "t_wall_arrival": 1700000000.0 + (ta - t0),
                "color_sys_ts_us": int((1700000000.0 + (ta - t0 - delay_s)) * 1e6),
                "p_top_cam": p_cam.tolist(),
                "p_med_cam": p_cam.tolist(),
                "z_cam_m": float(p_cam[2]),
                "n_pts": 500,
            })
        trace = {
            "t": t_tr,
            "q_meas": q_meas,
            "marks": [{"tick": 900, "t_mono": t_tr[900], "label": "grasp_close"}],
        }
        obs = {"seed_base_xyz": p_obj.tolist(), "frames": frames}
        return obs, trace, fk

    def test_pass_and_fail_gate(self) -> None:
        obs_ok, tr_ok, fk = self._synth_data(noise_sigma_m=0.00035, delay_s=0.068)
        rep_ok = obs_rep.evaluate_alignment(obs_ok, tr_ok, fk, gate_mm=1.5)
        self.assertEqual(rep_ok["stability_status"], "PASS")
        self.assertEqual(rep_ok["rt_loop_status"], "PASS")
        self.assertLessEqual(abs(rep_ok["swept_opt"]["delta_t_star_ms"] - 68.0), 2.0)
        self.assertGreater(rep_ok["raw_arrival"]["moving"]["max_std_mm"], 10.0)
        self.assertLess(rep_ok["swept_opt"]["moving"]["max_std_mm"], 1.0)

        obs_bad, tr_bad, _ = self._synth_data(noise_sigma_m=0.0035, delay_s=0.068)
        rep_bad = obs_rep.evaluate_alignment(obs_bad, tr_bad, fk, gate_mm=1.5)
        self.assertEqual(rep_bad["stability_status"], "FAIL")

    def test_selftests_and_main_cli_parse(self) -> None:
        for rel in (
            "scripts/calib/gemini305_hw_probe.py",
            "scripts/analysis/continuous_obs_report.py",
        ):
            cp = subprocess.run(
                [sys.executable, str(DEVARM / rel), "--selftest"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cp.returncode, 0, f"{rel} --selftest failed: {cp.stderr}\n{cp.stdout}")
            self.assertIn("PASS", cp.stdout)

        from scripts import main as main_mod
        # 20261128-01: --legacy restores the old bare-invocation baseline
        with mock.patch.object(sys, "argv", ["main.py", "--legacy"]):
            a_def = main_mod.parse_args()
            self.assertFalse(a_def.observe_log)
            self.assertIsNone(a_def.cam_align)
            self.assertIsNone(a_def.cam_res)
            self.assertFalse(a_def.cam_sync)
            self.assertFalse(a_def.side)
        # fused default keeps --log decoupled from --observe-log
        with mock.patch.object(sys, "argv", ["main.py"]):
            a_fused = main_mod.parse_args()
            self.assertFalse(a_fused.observe_log)
            self.assertTrue(a_fused.side)
            self.assertEqual(a_fused.side_preset, "auto")

        with mock.patch.object(
            sys, "argv",
            ["main.py", "--observe-log", "--cam-align", "hw", "--cam-res", "848x480@60", "--cam-sync"],
        ):
            a_on = main_mod.parse_args()
            self.assertTrue(a_on.observe_log)
            self.assertEqual(a_on.cam_align, "hw")
            self.assertEqual(a_on.cam_res, "848x480@60")
            self.assertTrue(a_on.cam_sync)

    def test_scale_servo_px_for_camera_and_stale_mark_cutoff_and_sdk_sweep(self) -> None:
        from scripts import main as main_mod

        vs_1280 = {
            "finger_gap_px": [[505.0, 525.0], [842.0, 532.0]],
            "max_reassoc_px": 250.0,
            "wrap_margin_px": 4.0,
        }
        K_848 = np.array([[407.8253, 0.0, 424.1703], [0.0, 408.0997, 239.7732], [0.0, 0.0, 1.0]])
        self.assertIsNone(main_mod._scale_servo_px_for_camera(vs_1280, K_848, color_w=1280, color_h=720))
        scaled = main_mod._scale_servo_px_for_camera(vs_1280, K_848, color_w=848, color_h=480)
        self.assertIsNotNone(scaled)
        self.assertAlmostEqual(scaled["new_u_mid"], 446.33, delta=0.25)
        self.assertAlmostEqual(vs_1280["max_reassoc_px"], 166.7, delta=1.0)

        # Stale close_gripper mark before session start must be skipped
        trace_stale = {
            "t": np.linspace(100.0, 110.0, 100),
            "marks": [
                {"tick": 5, "t_mono": 100.5, "label": "close_gripper"},
                {"tick": 80, "t_mono": 108.0, "label": "close_gripper"},
            ],
        }
        t_cut, lbl = obs_rep.find_pre_close_cutoff_t(trace_stale, min_t_mono=103.0)
        self.assertAlmostEqual(t_cut, 108.0, places=4)
        self.assertEqual(lbl, "close_gripper")

        # Variable FIFO queue lag (10..150 ms) + constant 40 ms sensor lag:
        # swept_sdk must recover delta_sensor* = 40 +- 2 ms cleanly.
        obs_base, tr_base, fk = self._synth_data(noise_sigma_m=0.0003, delay_s=0.040)
        rng = np.random.default_rng(99)
        for f in obs_base["frames"]:
            q_lag_s = float(rng.uniform(0.010, 0.150))
            t_sys_mono = f["t_mono_arrival"]
            f["t_mono_arrival"] = t_sys_mono + q_lag_s
            f["t_wall_arrival"] = 1700000000.0 + (f["t_mono_arrival"] - 500.0)
            f["color_sys_ts_us"] = int((1700000000.0 + (t_sys_mono - 500.0)) * 1e6)
        rep_q = obs_rep.evaluate_alignment(obs_base, tr_base, fk, gate_mm=1.5)
        self.assertTrue(rep_q["swept_sdk"]["available"])
        self.assertLessEqual(abs(rep_q["swept_sdk"]["delta_sensor_star_ms"] - 40.0), 2.5)
        self.assertLess(rep_q["swept_sdk"]["moving"]["max_std_mm"], 1.0)
        self.assertEqual(rep_q["stability_status"], "PASS")


if __name__ == "__main__":
    unittest.main()
