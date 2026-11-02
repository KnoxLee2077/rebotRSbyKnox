"""YAML configuration loading and validation.

Every error message names the offending field, the received value and the
allowed range (taskbook section 9). Configuration is validated at startup
for every command that uses it.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Raised when the configuration file is invalid."""


def _fmt(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False)


@dataclass
class CameraConfig:
    serial: str = ""
    color: dict[str, Any] = field(
        default_factory=lambda: {"width": 640, "height": 480, "format": "MJPG", "fps": 30}
    )
    depth: dict[str, Any] = field(
        default_factory=lambda: {"width": 640, "height": 400, "format": "Y16", "fps": 15}
    )
    alignment: str = "software"  # hardware | software | auto
    frame_sync: bool = False
    frame_timeout_ms: int = 1000
    max_frame_retries: int = 3
    max_sync_delta_ms: float = 80.0
    max_consecutive_failures: int = 10
    depth_scale: float = 0.0  # 0 = read from SDK
    depth_scale_unit: str = "mm"  # mm | m
    alignment_verified: bool = False


@dataclass
class DetectionConfig:
    hsv_red_ranges: list[dict[str, list[int]]] = field(
        default_factory=lambda: [
            {"low": [0, 90, 60], "high": [10, 255, 255]},
            {"low": [170, 90, 60], "high": [180, 255, 255]},
        ]
    )
    gaussian_blur_ksize: int = 5
    morph_open_ksize: int = 5
    morph_close_ksize: int = 7
    morph_iterations: int = 1
    min_area_px: int = 300
    max_area_px: int = 0  # 0 = disabled
    min_fill_ratio: float = 0.3
    aspect_ratio: tuple[float, float] = (0.2, 5.0)
    center_band: tuple[float, float] = (0.35, 0.65)

    def hsv_ranges_np(self) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
        return [(tuple(r["low"]), tuple(r["high"])) for r in self.hsv_red_ranges]


@dataclass
class DepthConfig:
    min_m: float = 0.2
    max_m: float = 2.5
    mask_erode_iterations: int = 2
    min_samples: int = 20
    mad_scale: float = 2.5
    fallback_window_fraction: float = 0.3
    max_fallback_attempts: int = 2
    smoothing_window: int = 5
    max_stale_frames: int = 15


@dataclass
class RuntimeConfig:
    log_level: str = "INFO"
    log_every_n_frames: int = 1
    status_log_interval_s: float = 2.0
    snapshot_dir: str = "artifacts/snapshots"


@dataclass
class OutputConfig:
    frame: str = "camera_optical"
    units: str = "meters"


@dataclass
class Config:
    camera: CameraConfig
    detection: DetectionConfig
    depth: DepthConfig
    runtime: RuntimeConfig
    output: OutputConfig
    source_path: str = ""
    _raw: dict[str, Any] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ load

    @classmethod
    def from_dict(cls, data: dict[str, Any], source_path: str = "") -> Config:
        if not isinstance(data, dict):
            raise ConfigError(f"config root: must be a mapping, got {type(data).__name__}")
        problems = cls.validate(data)
        if problems:
            raise ConfigError(
                "config validation failed:\n" + "\n".join(f"  - {p}" for p in problems)
            )
        camera = CameraConfig(**data.get("camera", {}))
        detection = DetectionConfig(**data.get("detection", {}))
        depth = DepthConfig(**data.get("depth", {}))
        runtime = RuntimeConfig(**data.get("runtime", {}))
        output = OutputConfig(**data.get("output", {}))
        # normalize: tuples for ranges
        detection.aspect_ratio = tuple(detection.aspect_ratio)
        detection.center_band = tuple(detection.center_band)
        detection.hsv_red_ranges = [
            {"low": [int(v) for v in r["low"]], "high": [int(v) for v in r["high"]]}
            for r in detection.hsv_red_ranges
        ]
        return cls(
            camera=camera,
            detection=detection,
            depth=depth,
            runtime=runtime,
            output=output,
            source_path=source_path,
            _raw=data,
        )

    @classmethod
    def from_yaml(cls, path: str) -> Config:
        try:
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
        except FileNotFoundError:
            raise ConfigError(f"config file not found: {path}") from None
        except yaml.YAMLError as e:
            raise ConfigError(f"config file is not valid YAML ({path}): {e}") from None
        if data is None:
            data = {}
        return cls.from_dict(data, source_path=path)

    # ------------------------------------------------------------- validation

    @classmethod
    def validate(cls, data: dict[str, Any]) -> list[str]:
        problems: list[str] = []

        def check(section: str | None, key: str, cond: bool, allowed: str, value: Any) -> None:
            if not cond:
                field = f"{section}.{key}" if section else key
                problems.append(f"field '{field}': got {_fmt(value)}, must be {allowed}")

        camera = data.get("camera", {}) if isinstance(data.get("camera", {}), dict) else {}
        if not isinstance(data.get("camera", {}), dict):
            problems.append(f"field 'camera': got {_fmt(data.get('camera'))}, must be a mapping")
            camera = {}

        def profile_ok(p: Any) -> bool:
            if not isinstance(p, dict):
                return False
            w, h = p.get("width"), p.get("height")
            fps = p.get("fps")
            fmt = p.get("format")
            return (
                isinstance(w, int)
                and isinstance(h, int)
                and 1 <= w <= 10000
                and 1 <= h <= 10000
                and isinstance(fps, int)
                and 1 <= fps <= 240
                and isinstance(fmt, str)
                and len(fmt) > 0
            )

        for key in ("color", "depth"):
            p = camera.get(key, {})
            check("camera", key, profile_ok(p), "mapping {width, height, format, fps}", p)
        check(
            "camera",
            "serial",
            isinstance(camera.get("serial", ""), str),
            "a string",
            camera.get("serial"),
        )
        check(
            "camera",
            "alignment",
            camera.get("alignment", "software") in ("hardware", "software", "auto"),
            "one of 'hardware' | 'software' | 'auto'",
            camera.get("alignment"),
        )
        check(
            "camera",
            "frame_sync",
            isinstance(camera.get("frame_sync", False), bool),
            "a bool",
            camera.get("frame_sync"),
        )
        for key, lo, hi in (
            ("frame_timeout_ms", 10, 60000),
            ("max_frame_retries", 0, 100),
            ("max_consecutive_failures", 1, 100000),
        ):
            v = camera.get(
                key,
                {"frame_timeout_ms": 1000, "max_frame_retries": 3, "max_consecutive_failures": 10}[
                    key
                ],
            )
            check("camera", key, isinstance(v, int) and lo <= v <= hi, f"int in [{lo}, {hi}]", v)
        msd = camera.get("max_sync_delta_ms", 80.0)
        check(
            "camera",
            "max_sync_delta_ms",
            isinstance(msd, (int, float)) and msd >= 0,
            "number >= 0",
            msd,
        )
        ds = camera.get("depth_scale", 0.0)
        check(
            "camera",
            "depth_scale",
            isinstance(ds, (int, float)) and ds >= 0,
            "number >= 0 (0 = read from SDK)",
            ds,
        )
        dsu = camera.get("depth_scale_unit", "mm")
        check("camera", "depth_scale_unit", dsu in ("mm", "m"), "one of 'mm' | 'm'", dsu)
        check(
            "camera",
            "alignment_verified",
            isinstance(camera.get("alignment_verified", False), bool),
            "a bool",
            camera.get("alignment_verified"),
        )

        # --- detection
        det = data.get("detection", {}) if isinstance(data.get("detection", {}), dict) else {}
        if not isinstance(data.get("detection", {}), dict):
            problems.append(
                f"field 'detection': got {_fmt(data.get('detection'))}, must be a mapping"
            )
            det = {}
        ranges = det.get("hsv_red_ranges", [])
        if not isinstance(ranges, list) or len(ranges) == 0:
            problems.append(
                f"field 'detection.hsv_red_ranges': got {_fmt(ranges)}, "
                    f"must be a non-empty list of {{low:[H,S,V], high:[H,S,V]}}"
            )
            ranges = []

        def hsv_range_ok(r: Any) -> bool:
            if not isinstance(r, dict):
                return False
            low, high = r.get("low"), r.get("high")
            if not (
                isinstance(low, list) and isinstance(high, list) and len(low) == len(high) == 3
            ):
                return False
            if not all(isinstance(x, int) for x in low + high):
                return False
            h_l, s_l, v_l = low
            h_h, s_h, v_h = high
            return 0 <= h_l <= h_h <= 180 and 0 <= s_l <= s_h <= 255 and 0 <= v_l <= v_h <= 255

        for i, r in enumerate(ranges):
            check(
                "detection",
                f"hsv_red_ranges[{i}]",
                hsv_range_ok(r),
                "{low:[H,S,V], high:[H,S,V]} with H in [0,180], S/V in [0,255], low<=high",
                r,
            )
        for key in ("gaussian_blur_ksize", "morph_open_ksize", "morph_close_ksize"):
            v = det.get(key, 0)
            check(
                "detection",
                key,
                isinstance(v, int) and (v == 0 or (v >= 3 and v % 2 == 1)),
                "0 (disabled) or an odd int >= 3",
                v,
            )
        mi = det.get("morph_iterations", 1)
        check("detection", "morph_iterations", isinstance(mi, int) and mi >= 1, "int >= 1", mi)
        mina = det.get("min_area_px", 300)
        check("detection", "min_area_px", isinstance(mina, int) and mina >= 1, "int >= 1", mina)
        maxa = det.get("max_area_px", 0)
        check(
            "detection",
            "max_area_px",
            isinstance(maxa, int)
            and (maxa == 0 or maxa >= mina if isinstance(mina, int) else maxa >= 1),
            "0 (disabled) or int >= min_area_px",
            maxa,
        )
        fill = det.get("min_fill_ratio", 0.3)
        check(
            "detection",
            "min_fill_ratio",
            isinstance(fill, (int, float)) and 0 <= fill <= 1,
            "number in [0, 1]",
            fill,
        )
        ar = det.get("aspect_ratio", [0.2, 5.0])
        check(
            "detection",
            "aspect_ratio",
            isinstance(ar, (list, tuple)) and len(ar) == 2 and 0 < ar[0] <= ar[1],
            "[lo, hi] with 0 < lo <= hi",
            ar,
        )
        cb = det.get("center_band", [0.35, 0.65])
        check(
            "detection",
            "center_band",
            isinstance(cb, (list, tuple)) and len(cb) == 2 and 0 <= cb[0] <= cb[1] <= 1,
            "[lo, hi] with 0 <= lo <= hi <= 1 (fraction of image width)",
            cb,
        )

        # --- depth
        dep = data.get("depth", {}) if isinstance(data.get("depth", {}), dict) else {}
        if not isinstance(data.get("depth", {}), dict):
            problems.append(f"field 'depth': got {_fmt(data.get('depth'))}, must be a mapping")
            dep = {}
        mn, mx = dep.get("min_m", 0.2), dep.get("max_m", 2.5)
        check(
            "depth", "min_m", isinstance(mn, (int, float)) and mn >= 0, "number >= 0 (meters)", mn
        )
        check(
            "depth",
            "max_m",
            isinstance(mx, (int, float)) and mx > (mn if isinstance(mn, (int, float)) else 0),
            "number > min_m (meters)",
            mx,
        )
        mei = dep.get("mask_erode_iterations", 2)
        check("depth", "mask_erode_iterations", isinstance(mei, int) and mei >= 0, "int >= 0", mei)
        mns = dep.get("min_samples", 20)
        check("depth", "min_samples", isinstance(mns, int) and mns >= 1, "int >= 1", mns)
        ms = dep.get("mad_scale", 2.5)
        check("depth", "mad_scale", isinstance(ms, (int, float)) and ms >= 0, "number >= 0", ms)
        fwf = dep.get("fallback_window_fraction", 0.3)
        check(
            "depth",
            "fallback_window_fraction",
            isinstance(fwf, (int, float)) and 0 < fwf <= 1,
            "number in (0, 1]",
            fwf,
        )
        mfa = dep.get("max_fallback_attempts", 2)
        check("depth", "max_fallback_attempts", isinstance(mfa, int) and mfa >= 0, "int >= 0", mfa)
        sw = dep.get("smoothing_window", 5)
        check("depth", "smoothing_window", isinstance(sw, int) and sw >= 1, "int >= 1", sw)
        msf = dep.get("max_stale_frames", 15)
        check("depth", "max_stale_frames", isinstance(msf, int) and msf >= 1, "int >= 1", msf)

        # --- runtime / output
        rt = data.get("runtime", {}) if isinstance(data.get("runtime", {}), dict) else {}
        check(
            "runtime",
            "log_level",
            rt.get("log_level", "INFO") in ("DEBUG", "INFO", "WARNING", "ERROR"),
            "one of DEBUG|INFO|WARNING|ERROR",
            rt.get("log_level"),
        )
        ln = rt.get("log_every_n_frames", 1)
        check("runtime", "log_every_n_frames", isinstance(ln, int) and ln >= 1, "int >= 1", ln)
        sli = rt.get("status_log_interval_s", 2.0)
        check(
            "runtime",
            "status_log_interval_s",
            isinstance(sli, (int, float)) and sli > 0,
            "number > 0 (seconds)",
            sli,
        )
        check(
            "runtime",
            "snapshot_dir",
            isinstance(rt.get("snapshot_dir", "artifacts/snapshots"), str),
            "a string path",
            rt.get("snapshot_dir"),
        )
        out = data.get("output", {}) if isinstance(data.get("output", {}), dict) else {}
        check(
            "output",
            "frame",
            out.get("frame", "camera_optical") == "camera_optical",
            "'camera_optical' (only frame supported)",
            out.get("frame"),
        )
        check(
            "output",
            "units",
            out.get("units", "meters") == "meters",
            "'meters' (only unit supported)",
            out.get("units"),
        )
        return problems

    # ---------------------------------------------------------------- misc

    def snapshot_dict(self) -> dict[str, Any]:
        """Rebuild the config dict from the typed fields (modification-aware),
        for recordings / JSONL meta lines."""
        import dataclasses

        def section(obj) -> dict:
            out = {}
            for f in dataclasses.fields(obj):
                v = getattr(obj, f.name)
                out[f.name] = list(v) if isinstance(v, tuple) else v
            return out

        return {
            "schema_version": 1,
            "camera": section(self.camera),
            "detection": section(self.detection),
            "depth": section(self.depth),
            "runtime": section(self.runtime),
            "output": section(self.output),
        }

    def config_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.snapshot_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:12]
