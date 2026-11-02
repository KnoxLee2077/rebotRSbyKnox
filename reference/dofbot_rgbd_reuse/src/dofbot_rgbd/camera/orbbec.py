"""Orbbec camera backend (targets pyorbbecsdk **v1**, the API documented in
the vendor examples found on the Jetson — historical SDK 1.10.18, DaBai DCW2).

IMPORTANT (taskbook section 2/5): the exact API is decided by the REAL device
environment. This file imports pyorbbecsdk lazily and is written defensively
against the v1 API; it must be validated on the Jetson during deployment and
any fix applied HERE first, then re-synced. It intentionally does NOT blindly
use the pyorbbecsdk2 API.

Unit convention: pyorbbecsdk v1's depth scale is "raw * scale = millimeters".
depth_m = raw * scale / 1000 unless config.camera.depth_scale_unit == "m".
The scale value is logged and recorded; section 14.4 verification confirms it
against a tape measure.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from dofbot_rgbd.camera.base import CameraBackend, CameraOpenError
from dofbot_rgbd.config import CameraConfig
from dofbot_rgbd.models import CameraIntrinsics, RgbdFrame

logger = logging.getLogger(__name__)

SDK_PACKAGE = "pyorbbecsdk"


def sdk_available() -> str | None:
    """Version string of the installed pyorbbecsdk, or None. Does not fail."""
    try:
        import pyorbbecsdk as ob  # noqa: F401

        for getter in ("get_version", "get_sdk_version"):
            fn = getattr(ob, getter, None)
            if callable(fn):
                try:
                    return str(fn())
                except Exception:  # noqa: BLE001 - probe must never crash
                    pass
        return getattr(ob, "__version__", "unknown")
    except ImportError:
        return None


def mask_serial(serial: str) -> str:
    """Partially masked serial for logs and reports."""
    if not serial:
        return "(none)"
    if len(serial) <= 6:
        return "***"
    return f"{serial[:4]}...{serial[-2:]}"


def _format_name(fmt: Any) -> str:
    if fmt is None:
        return "?"
    name = getattr(fmt, "name", None)
    if name:
        return str(name).replace("OB_FORMAT_", "")
    return str(fmt).replace("OB_FORMAT_", "")


def _resolve_format(ob: Any, name: str) -> Any:
    """Config string ('MJPG') -> OBFormat enum member (v1)."""
    fmt = getattr(ob.OBFormat, name, None)
    if fmt is None:
        fmt = getattr(ob.OBFormat, "OB_FORMAT_" + name, None)
    if fmt is None:
        raise CameraOpenError(
            f"unknown pixel format '{name}' in config; supported names are "
            "format members of OBFormat (e.g. MJPG, RGB, YUYV, Y16)"
        )
    return fmt


class OrbbecCameraBackend(CameraBackend):
    name = "orbbec"

    def __init__(self, config: CameraConfig):
        self._cfg = config
        self._ob = None
        self._pipeline = None
        self._align_filter = None
        self._color_profile = None
        self._depth_profile = None
        self._profile_reason = ""
        self._depth_scale: float | None = None
        self._intrinsics: CameraIntrinsics | None = None
        self._align_mode_used = "none"
        self._frame_sync_enabled = False
        self._device_info: dict[str, Any] = {}
        self._opened = False

    # ------------------------------------------------------------- open

    def open(self) -> None:
        try:
            import pyorbbecsdk as ob
        except ImportError as e:
            raise CameraOpenError(
                f"{SDK_PACKAGE} is not importable ({e}). On the Jetson install the vendor "
                "SDK or run inside the virtualenv that has it (see scripts/jetson_setup.sh). "
                "Locally you can use the replay backend with --input."
            ) from None
        self._ob = ob
        try:
            self._context = ob.Context()
        except Exception as e:  # noqa: BLE001
            raise CameraOpenError(f"failed to create Orbbec context: {e}") from None

        try:
            device_list = self._context.query_devices()
            devices = self._list_devices(device_list)
        except Exception as e:  # noqa: BLE001
            raise CameraOpenError(
                f"failed to enumerate Orbbec devices: {e}. Check the USB cable, USB3/USB2 "
                "bandwidth and udev permissions (scripts/jetson_preflight.sh checks these)."
            ) from None
        if not devices:
            raise CameraOpenError(
                "no Orbbec camera found. Check: camera powered via USB, cable bandwidth "
                "(USB 3 recommended), /dev/bus/usb permissions, and `lsusb` for the vendor id."
            )
        device = self._select_device(devices)
        self._device_info = self._read_device_info(device)

        try:
            self._pipeline = ob.Pipeline(device)
        except Exception as e:  # noqa: BLE001
            raise CameraOpenError(f"failed to create Orbbec pipeline: {e}") from None

        cfg = ob.Config()
        self._color_profile, self._depth_profile, self._profile_reason = self._choose_profiles(
            cfg, self._pipeline
        )
        if self._cfg.frame_sync:
            try:
                self._pipeline.enable_frame_sync()
                self._frame_sync_enabled = True
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "frame sync not supported by this device (%s); relying on timestamp "
                    "validation instead",
                    e,
                )
        try:
            self._pipeline.start(cfg)
        except Exception as e:  # noqa: BLE001
            raise CameraOpenError(
                f"failed to start Orbbec pipeline with the selected profiles: {e}. "
                "Run `probe` to list supported profiles and adjust configs/default.yaml."
            ) from None

        self._setup_align_filter()
        self._intrinsics = self._read_intrinsics()
        self._opened = True
        logger.info(
            "orbbec: opened device %s (%s), color=%s depth=%s, align=%s, frame_sync=%s",
            mask_serial(self._device_info.get("serial", "")),
            self._device_info.get("name", "?"),
            self._describe_profile(self._color_profile),
            self._describe_profile(self._depth_profile),
            self._align_mode_used,
            self._frame_sync_enabled,
        )

    def close(self) -> None:
        self._opened = False
        pipeline = self._pipeline
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:  # noqa: BLE001
                pass
        self._pipeline = None

    # ------------------------------------------------------- device helpers

    def _list_devices(self, device_list: Any) -> list[Any]:
        count_fn = getattr(device_list, "get_count", None)
        if callable(count_fn):
            n = int(count_fn())
            getter = getattr(device_list, "get_device_by_index", None)
            if callable(getter):
                return [getter(i) for i in range(n)]
        if isinstance(device_list, (list, tuple)):
            return list(device_list)
        return [device_list]

    def _select_device(self, devices: list[Any]) -> Any:
        if self._cfg.serial:
            for d in devices:
                serial = self._read_serial(d)
                if serial == self._cfg.serial:
                    return d
            raise CameraOpenError(
                f"camera with serial '{self._cfg.serial}' not found. "
                "Run `probe` to list detected serials."
            )
        if len(devices) > 1:
            serials = [self._read_serial(d) for d in devices]
            raise CameraOpenError(
                f"{len(devices)} Orbbec cameras found; set camera.serial in "
                f"configs/default.yaml to one of: {serials}"
            )
        return devices[0]

    @staticmethod
    def _read_serial(device: Any) -> str:
        try:
            info = device.get_device_info()
            return str(info.get_serial_number())
        except Exception:  # noqa: BLE001
            return ""

    def _read_device_info(self, device: Any) -> dict[str, Any]:
        info: dict[str, Any] = {}
        try:
            di = device.get_device_info()
            for getter, key in (
                ("get_name", "name"),
                ("get_serial_number", "serial"),
                ("get_pid", "pid"),
                ("get_vid", "vid"),
                ("get_usb_type", "usb_type"),
                ("get_firmware_version", "firmware_version"),
            ):
                fn = getattr(di, getter, None)
                if callable(fn):
                    try:
                        info[key] = str(fn())
                    except Exception:  # noqa: BLE001
                        pass
        except Exception as e:  # noqa: BLE001
            logger.warning("could not read device info: %s", e)
        return info

    # ------------------------------------------------------- profiles

    def _list_profiles(self, pipeline: Any, sensor_type: Any) -> list[Any]:
        try:
            profile_list = pipeline.get_stream_profile_list(sensor_type)
        except Exception as e:  # noqa: BLE001
            raise CameraOpenError(f"cannot enumerate sensor profiles: {e}") from None
        profiles = []
        count_fn = getattr(profile_list, "get_count", None)
        if callable(count_fn):
            n = int(count_fn())
            getter = getattr(profile_list, "get_video_stream_profile", None)
            if callable(getter):
                profiles = [getter(i) for i in range(n)]
        elif isinstance(profile_list, (list, tuple)):
            profiles = list(profile_list)
        return profiles

    @staticmethod
    def _describe_profile(p: Any) -> str:
        if p is None:
            return "?"
        try:
            return (
                f"{p.get_width()}x{p.get_height()} "
                f"{_format_name(p.get_format())} @ {p.get_fps()} fps"
            )
        except Exception:  # noqa: BLE001
            return str(p)

    @staticmethod
    def _profile_matches(p: Any, want: dict[str, Any], fmt: Any) -> bool:
        try:
            return (
                p.get_width() == want.get("width")
                and p.get_height() == want.get("height")
                and p.get_format() == fmt
                and p.get_fps() == want.get("fps")
            )
        except Exception:  # noqa: BLE001
            return False

    def _choose_profiles(self, cfg: Any, pipeline: Any) -> tuple[Any, Any, str]:
        color_profiles = self._list_profiles(pipeline, self._ob.OBSensorType.COLOR_SENSOR)
        depth_profiles = self._list_profiles(pipeline, self._ob.OBSensorType.DEPTH_SENSOR)
        if not color_profiles or not depth_profiles:
            raise CameraOpenError(
                "device reports no color or depth profiles; the camera may need a "
                "different USB mode or driver. Check `probe` output on the device."
            )

        reasons: list[str] = []

        def pick(profiles: list[Any], want: dict[str, Any], label: str) -> Any:
            try:
                fmt = _resolve_format(self._ob, str(want["format"]))
            except CameraOpenError:
                fmt = None
            if fmt is not None:
                for p in profiles:
                    if self._profile_matches(p, want, fmt):
                        reasons.append(f"{label}: exact config match")
                        return p
            # fallback 1: same resolution+format, any fps
            if fmt is not None:
                for p in profiles:
                    try:
                        if (
                            p.get_width() == want["width"]
                            and p.get_height() == want["height"]
                            and p.get_format() == fmt
                        ):
                            reasons.append(f"{label}: config match except fps ({p.get_fps()})")
                            return p
                    except Exception:  # noqa: BLE001
                        pass
            # fallback 2: device default (first profile)
            reasons.append(
                f"{label}: requested {want} unsupported; using device default "
                f"{self._describe_profile(profiles[0])}"
            )
            return profiles[0]

        color = pick(color_profiles, self._cfg.color, "color")
        depth = pick(depth_profiles, self._cfg.depth, "depth")
        try:
            cfg.enable_stream(color)
            cfg.enable_stream(depth)
        except Exception as e:  # noqa: BLE001
            raise CameraOpenError(f"failed to enable streams: {e}") from None
        return color, depth, "; ".join(reasons)

    # ------------------------------------------------------- alignment

    def _setup_align_filter(self) -> None:
        AlignFilter = getattr(self._ob, "AlignFilter", None)
        if AlignFilter is None:
            raise CameraOpenError(
                "this pyorbbecsdk version has no AlignFilter (D2C alignment unavailable). "
                "Depth-to-color alignment is required by this pipeline."
            )
        mode_enum = getattr(self._ob, "OBAlignMode", None)
        if mode_enum is None:
            raise CameraOpenError("OBAlignMode missing in this pyorbbecsdk version.")
        sw = getattr(mode_enum, "SW_MODE", None)
        hw = getattr(mode_enum, "HW_MODE", None)
        want = self._cfg.alignment
        if want == "hardware":
            if hw is None:
                raise CameraOpenError(
                    "camera.alignment='hardware' but this SDK has no HW_MODE; set 'software'."
                )
            try:
                self._align_filter = AlignFilter(hw)
                self._align_mode_used = "hardware"
                return
            except Exception as e:  # noqa: BLE001
                raise CameraOpenError(
                    f"hardware D2C alignment requested but unavailable: {e}. "
                    "Set camera.alignment='software' or 'auto'."
                ) from None
        # software or auto
        if want == "auto" and hw is not None:
            try:
                self._align_filter = AlignFilter(hw)
                self._align_mode_used = "hardware"
                return
            except Exception as e:  # noqa: BLE001
                logger.warning("hardware D2C failed (%s), falling back to software", e)
        if sw is None:
            raise CameraOpenError("this SDK has no SW_MODE for D2C alignment.")
        self._align_filter = AlignFilter(sw)
        self._align_mode_used = "software"

    # ------------------------------------------------------- intrinsics

    def _read_intrinsics(self) -> CameraIntrinsics | None:
        try:
            camera_param = self._pipeline.get_camera_param()
        except Exception as e:  # noqa: BLE001
            logger.warning("could not read camera intrinsics: %s", e)
            return None
        rgb = getattr(camera_param, "rgb_intrinsic", None)
        if rgb is None:
            logger.warning("camera params have no rgb_intrinsic; deprojection will be refused")
            return None

        def get(v: Any, names: tuple[str, ...]) -> Any:
            for n in names:
                if isinstance(v, dict) and n in v:
                    return v[n]
                val = getattr(v, n, None)
                if val is not None:
                    return val
            return None

        fx, fy = get(rgb, ("fx",)), get(rgb, ("fy",))
        cx, cy = get(rgb, ("cx",)), get(rgb, ("cy",))
        try:
            width = self._color_profile.get_width()
            height = self._color_profile.get_height()
        except Exception:  # noqa: BLE001
            width, height = 0, 0
        if None in (fx, fy, cx, cy):
            logger.warning("rgb_intrinsic fields unreadable; deprojection will be refused")
            return None
        return CameraIntrinsics(
            width=int(width),
            height=int(height),
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            distortion_model="unknown",
            distortion_coeffs=(),
            stream="color_aligned",  # color geometry == aligned geometry
        )

    # ------------------------------------------------------- depth scale

    def _read_depth_scale(self, depth_frame: Any | None = None) -> float | None:
        if self._cfg.depth_scale > 0:
            return float(self._cfg.depth_scale)
        for src in (self._pipeline, depth_frame):
            if src is None:
                continue
            fn = getattr(src, "get_depth_scale", None)
            if callable(fn):
                try:
                    scale = float(fn())
                    if scale > 0:
                        return scale
                except Exception:  # noqa: BLE001
                    pass
        return None

    # ------------------------------------------------------- frames

    def _decode_color(self, color_frame: Any) -> np.ndarray:
        data = color_frame.get_data()
        w, h = color_frame.get_width(), color_frame.get_height()
        fmt = _format_name(color_frame.get_format())
        buf = np.frombuffer(data, dtype=np.uint8)
        if fmt == "MJPG":
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                raise CameraOpenError("failed to decode MJPG color frame")
            return img
        if fmt in ("RGB", "RGB888"):
            return buf.reshape(h, w, 3)[:, :, ::-1].copy()  # RGB -> BGR
        if fmt == "YUYV":
            img = buf.reshape(h, w, 2)
            return cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUYV)
        raise CameraOpenError(
            f"unsupported color format {fmt}; use MJPG/RGB/YUYV in configs/default.yaml"
        )

    def get_frame(self) -> RgbdFrame | None:
        if not self._opened:
            raise CameraOpenError("orbbec backend not opened")
        frames = None
        for attempt in range(max(1, self._cfg.max_frame_retries)):
            try:
                frames = self._pipeline.wait_for_frames(self._cfg.frame_timeout_ms)
            except Exception as e:  # noqa: BLE001
                logger.warning("wait_for_frames failed (attempt %d): %s", attempt + 1, e)
                frames = None
            if frames is not None:
                break
        if frames is None:
            return None  # timeout -> pipeline reports camera_timeout

        try:
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame is None or depth_frame is None:
                return None
            aligned = self._align_filter.process(frames)
            aligned_depth = aligned.get_depth_frame()
            if aligned_depth is None:
                logger.warning("align filter produced no aligned depth frame")
                return None
        except Exception as e:  # noqa: BLE001
            logger.warning("frame processing failed: %s", e)
            return None

        if self._depth_scale is None:
            self._depth_scale = self._read_depth_scale(aligned_depth)
            if self._depth_scale is None:
                raise CameraOpenError(
                    "depth scale unavailable from SDK (and camera.depth_scale is 0). "
                    "Set camera.depth_scale in configs/default.yaml to the vendor value "
                    "and verify against a tape measure (§14.4)."
                )
            logger.info(
                "depth_scale = %f (%s per raw unit)", self._depth_scale, self._cfg.depth_scale_unit
            )

        color_bgr = self._decode_color(color_frame)
        raw = np.frombuffer(aligned_depth.get_data(), dtype=np.uint16).reshape(
            aligned_depth.get_height(), aligned_depth.get_width()
        )
        unit = self._cfg.depth_scale_unit
        if unit == "mm":
            depth_m = (raw.astype(np.float32) * self._depth_scale) / 1000.0
        else:  # "m"
            depth_m = raw.astype(np.float32) * self._depth_scale

        color_ts = float(color_frame.get_timestamp())
        depth_ts = float(aligned_depth.get_timestamp())
        self._frame_counter = getattr(self, "_frame_counter", 0) + 1
        return RgbdFrame(
            color_bgr=color_bgr,
            depth=depth_m,
            color_timestamp_ms=color_ts,
            depth_timestamp_ms=depth_ts,
            frame_number=self._frame_counter,
            intrinsics=self._intrinsics,
            is_depth_aligned_to_color=True,
            alignment_verified=self._cfg.alignment_verified,
            alignment_method=self._align_mode_used,
            depth_scale=float(self._depth_scale),
        )

    def get_intrinsics(self) -> CameraIntrinsics | None:
        return self._intrinsics

    # ------------------------------------------------------- probe

    def probe_info(self) -> dict:
        try:
            color_profiles = [
                self._describe_profile(p)
                for p in self._list_profiles(self._pipeline, self._ob.OBSensorType.COLOR_SENSOR)
            ]
            depth_profiles = [
                self._describe_profile(p)
                for p in self._list_profiles(self._pipeline, self._ob.OBSensorType.DEPTH_SENSOR)
            ]
        except Exception as e:  # noqa: BLE001
            color_profiles, depth_profiles = [], [f"error listing profiles: {e}"]
        return {
            "backend": self.name,
            "sdk_package": SDK_PACKAGE,
            "sdk_version": sdk_available(),
            "device": {
                **self._device_info,
                "serial_masked": mask_serial(self._device_info.get("serial", "")),
            },
            "color_profiles": color_profiles,
            "depth_profiles": depth_profiles,
            "selected_color_profile": self._describe_profile(self._color_profile),
            "selected_depth_profile": self._describe_profile(self._depth_profile),
            "profile_selection_reason": self._profile_reason,
            "frame_sync": {"configured": self._cfg.frame_sync, "enabled": self._frame_sync_enabled},
            "alignment": {
                "configured": self._cfg.alignment,
                "used": self._align_mode_used,
                "verified": self._cfg.alignment_verified,
            },
            "depth_scale": self._depth_scale,
            "depth_scale_unit": self._cfg.depth_scale_unit,
            "depth_unit_after_conversion": "meters",
            "intrinsics": self._intrinsics.as_dict() if self._intrinsics else None,
        }
