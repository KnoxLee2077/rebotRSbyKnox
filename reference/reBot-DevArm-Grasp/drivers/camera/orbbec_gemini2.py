"""Orbbec RGB-D driver used by the wrist-mounted Gemini 305 on this rig.

OrbbecGemini2 is the legacy class name.
  open() / close(): manage the pyorbbecsdk pipeline.
  get_frame(): return aligned BGR and depth-mm frames.
  K: color intrinsics from the active SDK stream.
  D: local distortion coefficients, with a zero fallback.
"""
from __future__ import annotations

import math
import os
import time
import numpy as np
import cv2
from pathlib import Path
from typing import Any, Optional, Tuple

from .base import CameraDriver, CameraFrameError

_VALID_ALIGN_MODES = ("sw", "hw", "auto")

# 20261129-02: Orbbec SDK native C++ depth post-processing chain, ported from
# backup/pre-purge-20261107:scripts/rs_cam_view.py (FILTER_NAMES L36,
# _depth_filters L74-L84, per-frame process L344-L348). Default OFF: callers
# must opt in via depth_filters=True or set_depth_filters(True).
DEFAULT_DEPTH_FILTER_NAMES = ("SpatialAdvancedFilter", "TemporalFilter", "HoleFillingFilter")


def _frame_ts(frame: Any, attr: str) -> Optional[int]:
    fn = getattr(frame, attr, None)
    if fn is None:
        return None
    try:
        return int(fn())
    except Exception:
        return None


def _profile_summary(profile: Any) -> Optional[tuple[int, int, int, str]]:
    if profile is None:
        return None
    try:
        vp = profile.as_video_stream_profile() if hasattr(profile, "as_video_stream_profile") else profile
        fmt = vp.get_format()
        fmt_name = getattr(fmt, "name", str(fmt))
        return (int(vp.get_width()), int(vp.get_height()), int(vp.get_fps()), str(fmt_name))
    except Exception:
        return None


class OrbbecGemini2(CameraDriver):
    """Orbbec SDK RGB-D driver (legacy class name kept for compatibility)."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        calib_dir: Optional[str] = None,
        align_mode: str = "sw",
        frame_sync: bool = False,
        depth_filters: bool = False,
        sdk_distortion: bool = False,
    ) -> None:
        self._w = width
        self._h = height
        self._fps = fps
        self._calib_dir = Path(calib_dir) if calib_dir else None

        self._align_mode: str = "sw"
        self.set_align_mode(align_mode)
        self._frame_sync: bool = bool(frame_sync)
        # 20261130-02 T3 / 2026-12-01 baseline: 默认关（仅 --sdk-distortion 显式开启）。
        # 2026-12-01 现役 hand_eye.npz 已在 --sdk-distortion 下重标定为
        # ARUCO+DEPTH_PLANE_J5_ZERO；运行时仍以显式 sdk_distortion 开关门控 D 来源。
        self._sdk_distortion: bool = bool(sdk_distortion)
        self._distortion_source: str = "zero"  # "sdk" | "file" | "zero"
        self._depth_filters_enabled: bool = bool(depth_filters)
        self._depth_filter_names: tuple = tuple(DEFAULT_DEPTH_FILTER_NAMES)
        self._depth_filters: list = []
        self._depth_filters_active: list = []
        self._active_align_mode: str = self._align_mode
        self._actual_color_profile: Optional[tuple[int, int, int, str]] = None
        self._actual_depth_profile: Optional[tuple[int, int, int, str]] = None
        self._device_name: Optional[str] = None
        self.last_frame_meta: Optional[dict[str, Any]] = None

        self._pipeline = None
        self._depth_scale_mm: float = 1.0
        self._K: Optional[np.ndarray] = None
        self._D: Optional[np.ndarray] = None
        self._aruco = None
        self._reset_frame_failures()

    def set_align_mode(self, mode: str) -> None:
        """Select D2C alignment mode before open(): 'sw' (default), 'hw', or 'auto'."""
        if not isinstance(mode, str):
            raise ValueError(f"align_mode must be one of {_VALID_ALIGN_MODES}, got {mode!r}")
        norm = mode.strip().lower()
        if norm not in _VALID_ALIGN_MODES:
            raise ValueError(f"align_mode must be one of {_VALID_ALIGN_MODES}, got {mode!r}")
        self._align_mode = norm

    def set_frame_sync(self, enabled: bool) -> None:
        """Enable or disable SDK color/depth frame synchronization before open()."""
        self._frame_sync = bool(enabled)

    def set_sdk_distortion(self, enabled: bool) -> None:
        """Opt-in the SDK factory 8-param rational distortion before open().

        Default OFF keeps the existing intrinsics.npz / zero-distortion path
        (current hand_eye.npz was calibrated under D=0)."""
        self._sdk_distortion = bool(enabled)

    @staticmethod
    def _extract_sdk_distortion(cam_param: Any) -> Optional[np.ndarray]:
        """OBCameraParam.rgb_distortion -> OpenCV D row, or None when unusable.

        Strict real-number validation keeps MagicMock / bool / non-finite
        values out; all-zero -> None; 8-param rational requires sane bounds.
        """
        dist = getattr(cam_param, "rgb_distortion", None)
        if dist is None:
            return None
        vals: list[float] = []
        for name in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"):
            v = getattr(dist, name, None)
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                return None
            fv = float(v)
            if not math.isfinite(fv):
                return None
            vals.append(fv)
        k1, k2, p1, p2, k3, k4, k5, k6 = vals
        if all(v == 0.0 for v in vals):
            return None
        if any(v != 0.0 for v in (k4, k5, k6)):
            if max(abs(v) for v in (k1, k2, k3, k4, k5, k6)) <= 200.0 and max(abs(p1), abs(p2)) <= 1.0:
                return np.array([[k1, k2, p1, p2, k3, k4, k5, k6]], dtype=np.float64)
            return None
        if abs(k1) <= 5.0:
            return np.array([[k1, k2, p1, p2, k3]], dtype=np.float64)
        return None

    def set_depth_filters(
        self,
        enabled: bool,
        names: Optional[Any] = None,
    ) -> list:
        """Opt-in/out the Orbbec SDK native depth filter chain.

        Safe to call before ``open()`` (stored and applied on start) or after
        the pipeline is running (lazy hot-toggle on the live depth sensor).
        Returns the list of currently mounted filter names; unsupported or
        failing filters are skipped silently so the raw depth stream keeps
        flowing.
        """
        self._depth_filters_enabled = bool(enabled)
        if names is not None:
            if isinstance(names, str):
                names = (names,)
            self._depth_filter_names = tuple(str(n) for n in names)
        if not self._depth_filters_enabled:
            for flt in list(self._depth_filters):
                try:
                    flt.enable(False)
                except Exception:
                    pass
            self._depth_filters_active = []
            return []
        if self._pipeline is not None and not self._depth_filters:
            self._init_depth_filters()
        elif self._depth_filters:
            filters_snap = list(self._depth_filters)
            active_names: list[str] = []
            for flt in filters_snap:
                try:
                    flt.enable(True)
                    active_names.append(str(flt.get_name()))
                except Exception:
                    pass
            if active_names:
                self._depth_filters_active = active_names
        return list(self._depth_filters_active)

    def _init_depth_filters(self) -> list:
        """Mount recommended SDK depth filters in ``_depth_filter_names`` order."""
        if self._pipeline is None:
            self._depth_filters = []
            self._depth_filters_active = []
            return []
        try:
            from pyorbbecsdk import OBSensorType
            sensor = self._pipeline.get_device().get_sensor(OBSensorType.DEPTH_SENSOR)
            recommended = sensor.get_recommended_filters()
        except Exception:
            self._depth_filters = []
            self._depth_filters_active = []
            return []
        order = {n: i for i, n in enumerate(self._depth_filter_names)}
        chosen = []
        for flt in recommended or []:
            try:
                name = str(flt.get_name())
            except Exception:
                continue
            if name in order:
                chosen.append((order[name], flt, name))
        chosen.sort(key=lambda item: item[0])
        new_filters: list = []
        new_active: list[str] = []
        for _ord, flt, name in chosen:
            try:
                flt.enable(True)
                new_filters.append(flt)
                new_active.append(name)
            except Exception:
                continue
        self._depth_filters = new_filters
        self._depth_filters_active = new_active
        return list(new_active)

    @property
    def depth_filters_active(self) -> list[str]:
        return list(self._depth_filters_active) if self._depth_filters_enabled else []

    @property
    def active_align_mode(self) -> str:
        return self._active_align_mode

    @property
    def actual_color_profile(self) -> Optional[tuple[int, int, int, str]]:
        return self._actual_color_profile

    @property
    def actual_depth_profile(self) -> Optional[tuple[int, int, int, str]]:
        return self._actual_depth_profile

    @property
    def device_name(self) -> Optional[str]:
        """Name reported by the current SDK device, if available."""
        return self._device_name

    # Lifecycle

    def _select_color_profile(self, OBSensorType: Any, OBFormat: Any) -> Any:
        plist = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        cp = None
        for fmt in (OBFormat.MJPG, OBFormat.RGB, getattr(OBFormat, "YUYV", OBFormat.RGB)):
            try:
                cp = plist.get_video_stream_profile(self._w, self._h, fmt, self._fps)
                break
            except Exception:
                pass
        if cp is None:
            cp = plist.get_default_video_stream_profile()
        return cp

    def _select_sw_depth_profile(self, OBSensorType: Any, OBFormat: Any) -> Any:
        dplist = self._pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        try:
            return dplist.get_video_stream_profile(self._w, self._h, OBFormat.Y16, self._fps)
        except Exception:
            return dplist.get_default_video_stream_profile()

    def _select_hw_d2c_depth_profile(self, cp: Any, OBFormat: Any, OBAlignMode: Any) -> Any:
        get_d2c = getattr(self._pipeline, "get_d2c_depth_profile_list", None)
        if get_d2c is None:
            return None
        try:
            d2c_list = get_d2c(cp, OBAlignMode.HW_MODE)
        except Exception:
            return None
        if d2c_list is None:
            return None

        try:
            return d2c_list.get_video_stream_profile(self._w, self._h, OBFormat.Y16, self._fps)
        except Exception:
            pass

        candidates: list[tuple[tuple[int, int, int], Any]] = []
        try:
            cnt = int(d2c_list.get_count())
        except Exception:
            cnt = 0
        for i in range(cnt):
            try:
                sp = d2c_list.get_stream_profile_by_index(i)
                vp = sp.as_video_stream_profile() if hasattr(sp, "as_video_stream_profile") else sp
                fmt = vp.get_format()
                is_y16 = int(fmt == OBFormat.Y16)
                fps_match = int(int(vp.get_fps()) == int(self._fps))
                area = int(vp.get_width()) * int(vp.get_height())
                candidates.append(((is_y16, fps_match, area), vp))
            except Exception:
                continue
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            return candidates[0][1]

        try:
            return d2c_list.get_default_video_stream_profile()
        except Exception:
            return None

    def open(self) -> None:
        """Open the camera pipeline."""
        self._device_name = None
        # Import first so native load errors stay visible.
        try:
            from pyorbbecsdk import (
                Pipeline, Config,
                OBSensorType, OBFormat, OBAlignMode,
                Context,
            )
            try:
                from pyorbbecsdk import OBFrameAggregateOutputMode
            except Exception:
                OBFrameAggregateOutputMode = None
        except ImportError as e:
            raise RuntimeError(f"pyorbbecsdk is not installed: {e}") from e

        self.last_frame_meta = None
        self._actual_color_profile = None
        self._actual_depth_profile = None

        # Silence noisy native logs during SDK initialization.
        devnull = os.open(os.devnull, os.O_WRONLY)
        saved = os.dup(2)
        os.dup2(devnull, 2)
        os.close(devnull)

        try:
            try:
                from pyorbbecsdk import OBLogSeverity
                Context().set_logger_severity(OBLogSeverity.FATAL)
            except Exception:
                pass

            try:
                self._pipeline = Pipeline()
            except Exception as e:
                raise RuntimeError(
                    f"Orbbec camera not found: {e}\n"
                    "  Check USB connection and udev permissions.\n"
                    "  Permission quick fix: sudo chmod a+rw /dev/bus/usb/*/*"
                ) from e

            cp = self._select_color_profile(OBSensorType, OBFormat)
            dp = None
            target_align = self._align_mode

            def _build_cfg(color_p: Any, depth_p: Any, align_enum: Any) -> Any:
                c = Config()
                c.enable_stream(color_p)
                c.enable_stream(depth_p)
                c.set_align_mode(align_enum)
                if OBFrameAggregateOutputMode is not None and hasattr(c, "set_frame_aggregate_output_mode"):
                    try:
                        c.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
                    except Exception:
                        pass
                return c

            if target_align in ("hw", "auto"):
                dp_hw = self._select_hw_d2c_depth_profile(cp, OBFormat, OBAlignMode)
                if dp_hw is not None:
                    dp = dp_hw
                    cfg = _build_cfg(cp, dp, OBAlignMode.HW_MODE)
                    self._active_align_mode = "hw"
                elif target_align == "hw":
                    raise RuntimeError(
                        f"Orbbec HW_MODE D2C is not supported for color profile "
                        f"{self._w}x{self._h}@{self._fps}"
                    )
                else:
                    dp = self._select_sw_depth_profile(OBSensorType, OBFormat)
                    cfg = _build_cfg(cp, dp, OBAlignMode.SW_MODE)
                    self._active_align_mode = "sw"
            else:
                # Legacy default ("sw"): Gemini 305 does not support HW D2C at 1280x720.
                dp = self._select_sw_depth_profile(OBSensorType, OBFormat)
                cfg = _build_cfg(cp, dp, OBAlignMode.SW_MODE)
                self._active_align_mode = "sw"

            if self._frame_sync and hasattr(self._pipeline, "enable_frame_sync"):
                try:
                    self._pipeline.enable_frame_sync()
                except Exception:
                    pass

            try:
                self._pipeline.start(cfg)
            except Exception as exc:
                if self._active_align_mode == "hw" and target_align == "auto":
                    dp = self._select_sw_depth_profile(OBSensorType, OBFormat)
                    cfg = _build_cfg(cp, dp, OBAlignMode.SW_MODE)
                    self._active_align_mode = "sw"
                    self._pipeline.start(cfg)
                elif self._active_align_mode == "hw":
                    raise RuntimeError(f"Orbbec HW_MODE pipeline start failed: {exc}") from exc
                else:
                    raise

            self._actual_color_profile = _profile_summary(cp)
            self._actual_depth_profile = _profile_summary(dp)
            self._reset_frame_failures()

            # Intrinsics from SDK
            cam_param = self._pipeline.get_camera_param()
            intr = cam_param.rgb_intrinsic
            self._K = np.array([
                [intr.fx, 0,       intr.cx],
                [0,       intr.fy, intr.cy],
                [0,       0,       1      ],
            ], dtype=np.float64)

            try:
                name = self._pipeline.get_device().get_device_info().get_name()
                if isinstance(name, str):
                    self._device_name = name.strip() or None
            except Exception:
                # Optional SDK metadata must not prevent camera startup.
                pass

            # Distortion: SDK factory coefficients only when explicitly opted
            # in; otherwise the unchanged intrinsics.npz / zero path.
            self._D = None
            if self._sdk_distortion:
                try:
                    self._D = self._extract_sdk_distortion(cam_param)
                except Exception:
                    self._D = None
            if self._D is not None:
                self._distortion_source = "sdk"
            else:
                self._D = self._load_distortion()
                self._distortion_source = "file" if np.count_nonzero(self._D) else "zero"

            if self._depth_filters_enabled:
                self._init_depth_filters()

        finally:
            os.dup2(saved, 2)
            os.close(saved)

    def close(self) -> None:
        self._device_name = None
        self.last_frame_meta = None
        self._depth_filters = []
        self._depth_filters_active = []
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None

    # Frames

    def _decode_frameset(
        self,
        frames: Any,
        *,
        OBFormat: Any,
        t_mono_before: float,
        t_mono_arrival: float,
        t_wall_arrival: float,
        drained_stale: int = 0,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        color_bgr = None
        cf = frames.get_color_frame()
        if cf is not None:
            w, h = cf.get_width(), cf.get_height()
            raw = np.asanyarray(cf.get_data(), dtype=np.uint8)
            fmt = cf.get_format()
            yuyv_fmt = getattr(OBFormat, "YUYV", None)
            try:
                if fmt == OBFormat.MJPG:
                    color_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                elif fmt == OBFormat.RGB:
                    color_bgr = cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
                elif yuyv_fmt is not None and fmt == yuyv_fmt:
                    color_bgr = cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUYV)
                else:
                    color_bgr = raw.reshape(h, w, 3)
            except Exception:
                pass

        depth_mm = None
        df = frames.get_depth_frame()
        filters = list(self._depth_filters) if self._depth_filters_enabled else []
        if df is not None and filters:
            for flt in filters:
                try:
                    out = flt.process(df)
                except Exception:
                    break  # fail-safe: keep last good frame, never stall stream
                if out is not None:
                    try:
                        df = out.as_depth_frame()
                    except Exception:
                        break
        if df is not None:
            dw, dh = df.get_width(), df.get_height()
            depth_raw = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(dh, dw)
            depth_scale = self._depth_scale_mm
            try:
                depth_scale = float(df.get_depth_scale())
                self._depth_scale_mm = depth_scale
            except Exception:
                pass
            depth_mm = np.clip(
                np.rint(depth_raw.astype(np.float32) * depth_scale),
                0,
                np.iinfo(np.uint16).max,
            ).astype(np.uint16)

        t_mono_decoded = time.monotonic()
        self.last_frame_meta = {
            "t_mono_before": t_mono_before,
            "t_mono_arrival": t_mono_arrival,
            "t_mono_decoded": t_mono_decoded,
            "t_wall_arrival": t_wall_arrival,
            "drained_stale": int(drained_stale),
            "color_ts_us": _frame_ts(cf, "get_timestamp_us") if cf is not None else None,
            "color_sys_ts_us": _frame_ts(cf, "get_system_timestamp_us") if cf is not None else None,
            "color_global_ts_us": _frame_ts(cf, "get_global_timestamp_us") if cf is not None else None,
            "depth_ts_us": _frame_ts(df, "get_timestamp_us") if df is not None else None,
            "depth_sys_ts_us": _frame_ts(df, "get_system_timestamp_us") if df is not None else None,
            "depth_global_ts_us": _frame_ts(df, "get_global_timestamp_us") if df is not None else None,
            "align_mode": self._active_align_mode,
            "frame_sync": self._frame_sync,
            "color_shape": None if color_bgr is None else [int(color_bgr.shape[0]), int(color_bgr.shape[1])],
            "depth_shape": None if depth_mm is None else [int(depth_mm.shape[0]), int(depth_mm.shape[1])],
            "depth_scale_mm": float(self._depth_scale_mm),
            "depth_filters_enabled": bool(self._depth_filters_enabled),
            "depth_filters_active": list(self._depth_filters_active),
        }

        if color_bgr is None or depth_mm is None:
            self._record_frame_failure("missing color or depth frame")
        else:
            self._reset_frame_failures()
        return color_bgr, depth_mm

    def get_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self._pipeline is None:
            return None, None
        try:
            from pyorbbecsdk import OBFormat
            t_mono_before = time.monotonic()
            frames = self._pipeline.wait_for_frames(500)
            if frames is None:
                self.last_frame_meta = None
                self._record_frame_failure("wait_for_frames timeout")
                return None, None

            t_mono_arrival = time.monotonic()
            t_wall_arrival = time.time()
            return self._decode_frameset(
                frames,
                OBFormat=OBFormat,
                t_mono_before=t_mono_before,
                t_mono_arrival=t_mono_arrival,
                t_wall_arrival=t_wall_arrival,
                drained_stale=0,
            )
        except CameraFrameError:
            raise
        except Exception as exc:
            self.last_frame_meta = None
            self._record_frame_failure(str(exc))
            return None, None

    def get_latest_frame(
        self,
        max_drain: int = 16,
        stale_wait_s: float = 0.002,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Grab the newest synchronized frameset, draining queued FIFO backlog if any."""
        if self._pipeline is None:
            return None, None
        try:
            from pyorbbecsdk import OBFormat
            t_mono_before = time.monotonic()
            frames = self._pipeline.wait_for_frames(500)
            if frames is None:
                self.last_frame_meta = None
                self._record_frame_failure("wait_for_frames timeout")
                return None, None

            t_mono_arrival = time.monotonic()
            t_wall_arrival = time.time()
            drained_stale = 0
            if (t_mono_arrival - t_mono_before) < float(stale_wait_s):
                for _ in range(max(0, int(max_drain))):
                    nxt = self._pipeline.wait_for_frames(1)
                    if nxt is None:
                        break
                    if nxt.get_color_frame() is not None and nxt.get_depth_frame() is not None:
                        frames = nxt
                        t_mono_arrival = time.monotonic()
                        t_wall_arrival = time.time()
                        drained_stale += 1

            return self._decode_frameset(
                frames,
                OBFormat=OBFormat,
                t_mono_before=t_mono_before,
                t_mono_arrival=t_mono_arrival,
                t_wall_arrival=t_wall_arrival,
                drained_stale=drained_stale,
            )
        except CameraFrameError:
            raise
        except Exception as exc:
            self.last_frame_meta = None
            self._record_frame_failure(str(exc))
            return None, None

    # Intrinsics

    @property
    def K(self) -> np.ndarray:
        if self._K is None:
            raise RuntimeError("Camera is not open")
        return self._K

    @property
    def D(self) -> np.ndarray:
        if self._D is None:
            raise RuntimeError("Camera is not open")
        return self._D

    # Internals

    def _load_distortion(self) -> np.ndarray:
        """Load distortion; fall back to zeros for invalid calibration."""
        if self._calib_dir is not None:
            npz_path = self._calib_dir / "intrinsics.npz"
            if npz_path.exists():
                try:
                    data = np.load(str(npz_path))
                    D = data["dist_coeffs"].flatten()
                    if abs(D[0]) > 5.0:
                        print(f"[{self._device_name or 'Orbbec'}] Invalid k1={D[0]:.2f}; using zero distortion")
                        return np.zeros((1, 5), dtype=np.float64)
                    return D.reshape(1, -1)
                except Exception:
                    pass
        return np.zeros((1, 5), dtype=np.float64)
