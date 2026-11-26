#!/usr/bin/env python3
"""Verification 1: Orbbec Gemini 305 HW D2C & frame latency probe (no motors).

Enumerates Color profiles vs HW_MODE / SW_MODE D2C depth compatibility,
measures effective FPS, Color-vs-Depth sync skew, host pipeline latency,
buffer-drain backlog depth, and (optionally) YOLOE FP16 + C++ cloud speed.

    python scripts/calib/gemini305_hw_probe.py
    python scripts/calib/gemini305_hw_probe.py --with-yolo --compare-sync
    python scripts/calib/gemini305_hw_probe.py --modes 1280x720@30:sw 848x480@60:hw
    python scripts/calib/gemini305_hw_probe.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

_MODE_RE = re.compile(r"^\s*(\d+)x(\d+)@(\d+)\s*:\s*(sw|hw|auto)\s*$", re.IGNORECASE)


def parse_mode_spec(spec: str) -> tuple[int, int, int, str]:
    """Parse ``WxH@FPS:align`` (e.g. ``848x480@60:hw``)."""
    m = _MODE_RE.match(str(spec))
    if not m:
        raise ValueError(
            f"Invalid mode spec {spec!r}; expected WxH@FPS:align (align in sw|hw|auto)"
        )
    w, h, fps, align = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4).lower()
    if w <= 0 or h <= 0 or fps <= 0:
        raise ValueError(f"Mode dimensions and fps must be > 0, got {spec!r}")
    return w, h, fps, align


def infer_sys_clock_domain(
    t_wall_s: float,
    t_mono_s: float,
    sys_ts_us: Optional[int],
) -> tuple[str, Optional[float]]:
    """Infer SDK system timestamp clock domain and compute host lag in ms.

    Returns ``(domain, lag_ms)`` where ``domain`` is ``"realtime"``,
    ``"monotonic"``, or ``"unknown"``.
    """
    if sys_ts_us is None:
        return "unknown", None
    ts_s = float(sys_ts_us) * 1e-6
    diff_wall = float(t_wall_s) - ts_s
    diff_mono = float(t_mono_s) - ts_s
    if -1.0 <= diff_wall <= 10.0:
        return "realtime", diff_wall * 1000.0
    if -1.0 <= diff_mono <= 10.0:
        return "monotonic", diff_mono * 1000.0
    return "unknown", None


def _stats_dict(vals: list[float]) -> Optional[dict[str, float]]:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
    }


def _iter_profile_list(plist: Any) -> list[Any]:
    out: list[Any] = []
    if plist is None:
        return out
    try:
        cnt = int(plist.get_count())
    except Exception:
        cnt = 0
    for i in range(cnt):
        try:
            sp = plist.get_stream_profile_by_index(i)
            vp = sp.as_video_stream_profile() if hasattr(sp, "as_video_stream_profile") else sp
            out.append(vp)
        except Exception:
            continue
    return out


def _fmt_name(fmt: Any) -> str:
    return str(getattr(fmt, "name", fmt)).split(".")[-1]


def enumerate_d2c_profiles(
    pipeline: Any,
    OBSensorType: Any,
    OBAlignMode: Any,
    *,
    min_fps: int = 15,
) -> list[dict[str, Any]]:
    """Enumerate unique Color video profiles and their HW/SW D2C depth options."""
    plist = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    seen: set[tuple[int, int, int, str]] = set()
    rows: list[dict[str, Any]] = []

    for cp in _iter_profile_list(plist):
        try:
            w = int(cp.get_width())
            h = int(cp.get_height())
            fps = int(cp.get_fps())
            fmt = _fmt_name(cp.get_format())
        except Exception:
            continue
        if fps < int(min_fps):
            continue
        key = (w, h, fps, fmt)
        if key in seen:
            continue
        seen.add(key)

        hw_depths: list[str] = []
        sw_depths: list[str] = []
        for mode_enum, dst in ((OBAlignMode.HW_MODE, hw_depths), (OBAlignMode.SW_MODE, sw_depths)):
            try:
                dlist = pipeline.get_d2c_depth_profile_list(cp, mode_enum)
            except Exception:
                dlist = None
            seen_d: set[str] = set()
            for dp in _iter_profile_list(dlist):
                try:
                    tag = f"{int(dp.get_width())}x{int(dp.get_height())}@{int(dp.get_fps())}:{_fmt_name(dp.get_format())}"
                except Exception:
                    continue
                if tag not in seen_d:
                    seen_d.add(tag)
                    dst.append(tag)

        rows.append({
            "width": w,
            "height": h,
            "fps": fps,
            "format": fmt,
            "hw_d2c": len(hw_depths) > 0,
            "hw_depth_profiles": hw_depths,
            "sw_d2c": len(sw_depths) > 0,
            "sw_depth_profiles": sw_depths,
        })

    rows.sort(key=lambda r: (r["hw_d2c"], r["width"] * r["height"], r["fps"], r["format"]), reverse=True)
    return rows


def summarize_frame_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize frame metadata timing and timestamp consistency metrics."""
    n_frames = len(records)
    valid_recs = [r for r in records if r.get("valid", True)]
    t_arr = [float(r["t_mono_arrival"]) for r in valid_recs if r.get("t_mono_arrival") is not None]
    dt_ms = [(t_arr[i] - t_arr[i - 1]) * 1000.0 for i in range(1, len(t_arr))]
    eff_fps = 0.0
    if len(t_arr) >= 2 and (t_arr[-1] - t_arr[0]) > 1e-6:
        eff_fps = float(len(t_arr) - 1) / float(t_arr[-1] - t_arr[0])

    wait_ms: list[float] = []
    decode_ms: list[float] = []
    host_lag_ms: list[float] = []
    cd_hw_skew_ms: list[float] = []
    cd_global_skew_ms: list[float] = []
    domain_counts: dict[str, int] = {}
    center_pcts: list[float] = []

    for r in valid_recs:
        tb, ta, td = r.get("t_mono_before"), r.get("t_mono_arrival"), r.get("t_mono_decoded")
        tw = r.get("t_wall_arrival")
        if tb is not None and ta is not None:
            wait_ms.append((float(ta) - float(tb)) * 1000.0)
        if ta is not None and td is not None:
            decode_ms.append((float(td) - float(ta)) * 1000.0)
        if tw is not None and ta is not None and r.get("color_sys_ts_us") is not None:
            dom, lag = infer_sys_clock_domain(float(tw), float(ta), r.get("color_sys_ts_us"))
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
            if lag is not None:
                host_lag_ms.append(lag)
        ct, dt_us = r.get("color_ts_us"), r.get("depth_ts_us")
        if ct is not None and dt_us is not None:
            cd_hw_skew_ms.append((float(ct) - float(dt_us)) / 1000.0)
        cg, dg = r.get("color_global_ts_us"), r.get("depth_global_ts_us")
        if cg is not None and dg is not None and cg > 0 and dg > 0:
            cd_global_skew_ms.append((float(cg) - float(dg)) / 1000.0)
        if r.get("depth_valid_center_pct") is not None:
            center_pcts.append(float(r["depth_valid_center_pct"]))

    dom = max(domain_counts.items(), key=lambda kv: kv[1])[0] if domain_counts else "unknown"
    skew_abs = [abs(x) for x in cd_hw_skew_ms]
    return {
        "n_frames": n_frames,
        "n_valid": len(valid_recs),
        "effective_fps": round(eff_fps, 2),
        "dt_arrival_ms": _stats_dict(dt_ms),
        "wait_ms": _stats_dict(wait_ms),
        "decode_ms": _stats_dict(decode_ms),
        "clock_domain": dom,
        "host_lag_ms": _stats_dict(host_lag_ms),
        "cd_hw_skew_ms": _stats_dict(cd_hw_skew_ms),
        "cd_hw_skew_max_abs_ms": round(float(max(skew_abs)), 3) if skew_abs else None,
        "cd_global_skew_ms": _stats_dict(cd_global_skew_ms),
        "depth_valid_center_pct": round(float(np.mean(center_pcts)), 2) if center_pcts else None,
    }


def _center_depth_valid_pct(depth_mm: Optional[np.ndarray]) -> Optional[float]:
    if depth_mm is None or depth_mm.ndim != 2:
        return None
    h, w = depth_mm.shape
    y0, y1 = int(h * 0.25), int(h * 0.75)
    x0, x1 = int(w * 0.25), int(w * 0.75)
    roi = depth_mm[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    return float(np.count_nonzero(roi > 0) * 100.0 / roi.size)


def _select_auto_modes(rows: list[dict[str, Any]]) -> list[tuple[int, int, int, str]]:
    modes: list[tuple[int, int, int, str]] = [(1280, 720, 30, "sw")]
    preferred_dims = [(1280, 800), (1280, 720), (848, 480), (640, 480)]
    hw_rows = [r for r in rows if r["hw_d2c"]]
    added: set[tuple[int, int, int]] = set()
    for pw, ph in preferred_dims:
        matching = [r for r in hw_rows if r["width"] == pw and r["height"] == ph]
        if not matching:
            continue
        matching.sort(
            key=lambda r: (r["fps"], 1 if r["format"] == "MJPG" else 0),
            reverse=True,
        )
        top = matching[0]
        k = (top["width"], top["height"], top["fps"])
        if k not in added:
            added.add(k)
            modes.append((top["width"], top["height"], top["fps"], "hw"))
    if len(modes) == 1 and hw_rows:
        top = hw_rows[0]
        modes.append((top["width"], top["height"], top["fps"], "hw"))
    return modes[:5]


def _benchmark_mode(
    w: int,
    h: int,
    fps: int,
    align: str,
    frame_sync: bool,
    *,
    warmup: int,
    n_frames: int,
    yolo_ctx: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    from drivers.camera.orbbec_gemini2 import OrbbecGemini2

    cam = OrbbecGemini2(w, h, fps, align_mode=align, frame_sync=frame_sync)
    label = f"{w}x{h}@{fps}:{align}(sync={int(frame_sync)})"
    records: list[dict[str, Any]] = []
    drain_records: list[dict[str, Any]] = []
    yolo_bench: Optional[dict[str, Any]] = None

    try:
        cam.open()
        for _ in range(warmup):
            cam.get_frame()

        color_shape = None
        depth_shape = None
        for _ in range(n_frames):
            c, d = cam.get_frame()
            meta = dict(cam.last_frame_meta or {})
            if color_shape is None and c is not None:
                color_shape = [int(c.shape[0]), int(c.shape[1])]
            if depth_shape is None and d is not None:
                depth_shape = [int(d.shape[0]), int(d.shape[1])]
            meta["valid"] = c is not None and d is not None
            meta["depth_valid_center_pct"] = _center_depth_valid_pct(d)
            records.append(meta)

        # Backlog test: sleep 200 ms without polling, then drain 6 frames back-to-back.
        time.sleep(0.20)
        for idx in range(6):
            c, d = cam.get_frame()
            meta = dict(cam.last_frame_meta or {})
            wait_s = None
            if meta.get("t_mono_arrival") is not None and meta.get("t_mono_before") is not None:
                wait_s = (float(meta["t_mono_arrival"]) - float(meta["t_mono_before"])) * 1000.0
            lag_s = None
            if meta.get("t_wall_arrival") is not None and meta.get("color_sys_ts_us") is not None:
                _, lag_s = infer_sys_clock_domain(
                    float(meta["t_wall_arrival"]),
                    float(meta["t_mono_arrival"]),
                    meta.get("color_sys_ts_us"),
                )
            drain_records.append({
                "idx": idx,
                "valid": c is not None and d is not None,
                "wait_ms": None if wait_s is None else round(wait_s, 2),
                "host_lag_ms": None if lag_s is None else round(lag_s, 2),
            })

        if yolo_ctx is not None:
            yolo_bench = _run_yolo_cloud_bench(cam, yolo_ctx, n_iters=min(30, max(10, n_frames // 2)))

        summary = summarize_frame_records(records)
        stale_queued = sum(1 for dr in drain_records if dr["wait_ms"] is not None and dr["wait_ms"] < 5.0)
        return {
            "label": label,
            "requested": {"width": w, "height": h, "fps": fps, "align": align, "frame_sync": frame_sync},
            "ok": True,
            "active_align_mode": cam.active_align_mode,
            "actual_color_profile": cam.actual_color_profile,
            "actual_depth_profile": cam.actual_depth_profile,
            "color_shape": color_shape,
            "depth_shape": depth_shape,
            "shape_match": bool(color_shape is not None and depth_shape is not None and color_shape == depth_shape),
            "summary": summary,
            "drain_backlog": {
                "stale_fast_frames_lt5ms": stale_queued,
                "frames": drain_records,
            },
            "yolo_cloud_bench": yolo_bench,
        }
    except Exception as exc:
        return {
            "label": label,
            "requested": {"width": w, "height": h, "fps": fps, "align": align, "frame_sync": frame_sync},
            "ok": False,
            "error": str(exc),
        }
    finally:
        cam.close()


def _init_yolo_ctx() -> dict[str, Any]:
    from utils.camera_utils import load_config
    from utils.yolo_utils import load_yolo

    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    model, yolo_opts = load_yolo(cfg, project_root=PROJECT_ROOT)
    device = str(yolo_opts.get("device", "cpu"))
    try:
        import torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
    except Exception:
        device = "cpu"
    yolo_opts["device"] = device

    cpp_mod = None
    try:
        from cpp_core import _rebot_cpp_core as mod
        if hasattr(mod, "mask_cloud_base"):
            cpp_mod = mod
    except Exception:
        cpp_mod = None

    dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
    _predict_fp16(model, dummy, yolo_opts)
    return {"model": model, "opts": yolo_opts, "cpp_mod": cpp_mod}


def _predict_fp16(model: Any, img: np.ndarray, opts: dict[str, Any]) -> list[Any]:
    device = str(opts.get("device", "cpu"))
    conf = float(opts.get("conf", 0.25))
    iou = float(opts.get("iou", 0.45))
    if device.startswith("cuda"):
        try:
            import torch
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return model.predict(img, verbose=False, device=device, conf=conf, iou=iou)
        except Exception:
            pass
    return model.predict(img, verbose=False, device=device, conf=conf, iou=iou)


def _run_yolo_cloud_bench(cam: Any, ctx: dict[str, Any], n_iters: int = 25) -> dict[str, Any]:
    from utils.base_frame_grasp import mask_cloud_base
    from utils.ordinary_grasp import _instance_mask

    K = cam.K.astype(np.float64)
    T_id = np.eye(4, dtype=np.float64)
    cpp_mod = ctx.get("cpp_mod")
    grab_ms: list[float] = []
    infer_ms: list[float] = []
    cloud_ms: list[float] = []
    total_ms: list[float] = []

    for _ in range(n_iters):
        t0 = time.perf_counter()
        c, d = cam.get_frame()
        t1 = time.perf_counter()
        if c is None or d is None:
            continue
        res = _predict_fp16(ctx["model"], c, ctx["opts"])
        t2 = time.perf_counter()
        mask = None
        if res:
            try:
                mask = _instance_mask(res[0], 0, d.shape)
            except Exception:
                mask = None
        if mask is not None and int(np.count_nonzero(mask)) >= 30:
            if cpp_mod is not None:
                cpp_mod.mask_cloud_base(
                    np.asarray(d, dtype=np.float32),
                    (mask > 0).astype(np.uint8),
                    K, T_id, 3, 30, 3.0, 0.02,
                )
            else:
                mask_cloud_base(d, mask, K, T_id)
        t3 = time.perf_counter()
        grab_ms.append((t1 - t0) * 1000.0)
        infer_ms.append((t2 - t1) * 1000.0)
        cloud_ms.append((t3 - t2) * 1000.0)
        total_ms.append((t3 - t0) * 1000.0)

    med_tot = float(np.median(total_ms)) if total_ms else 0.0
    return {
        "n": len(total_ms),
        "cpp_cloud": cpp_mod is not None,
        "grab_p50_ms": round(float(np.median(grab_ms)), 2) if grab_ms else None,
        "yolo_p50_ms": round(float(np.median(infer_ms)), 2) if infer_ms else None,
        "cloud_p50_ms": round(float(np.median(cloud_ms)), 2) if cloud_ms else None,
        "total_p50_ms": round(med_tot, 2) if total_ms else None,
        "est_max_hz": round(1000.0 / med_tot, 1) if med_tot > 0 else None,
    }


def _run_selftest() -> int:
    class _Fmt:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Prof:
        def __init__(self, w: int, h: int, fps: int, fmt: str) -> None:
            self._w, self._h, self._fps, self._fmt = w, h, fps, _Fmt(fmt)

        def get_width(self) -> int:
            return self._w

        def get_height(self) -> int:
            return self._h

        def get_fps(self) -> int:
            return self._fps

        def get_format(self) -> Any:
            return self._fmt

        def as_video_stream_profile(self) -> Any:
            return self

    class _PList:
        def __init__(self, items: list[Any]) -> None:
            self._items = items

        def get_count(self) -> int:
            return len(self._items)

        def get_stream_profile_by_index(self, idx: int) -> Any:
            return self._items[idx]

    class _Sensor:
        COLOR_SENSOR = 1
        DEPTH_SENSOR = 2

    class _Align:
        HW_MODE = 1
        SW_MODE = 2

    class _Pipe:
        def get_stream_profile_list(self, _sensor: Any) -> _PList:
            return _PList([
                _Prof(1280, 720, 30, "MJPG"),
                _Prof(848, 480, 60, "MJPG"),
                _Prof(640, 480, 5, "MJPG"),
            ])

        def get_d2c_depth_profile_list(self, cp: Any, mode: Any) -> _PList:
            if cp.get_width() == 1280 and cp.get_height() == 720 and mode == _Align.HW_MODE:
                return _PList([])
            return _PList([_Prof(cp.get_width(), cp.get_height(), cp.get_fps(), "Y16")])

    assert parse_mode_spec("848x480@60:hw") == (848, 480, 60, "hw")
    rows = enumerate_d2c_profiles(_Pipe(), _Sensor, _Align)
    assert len(rows) == 2, f"expected 2 rows (fps<15 filtered), got {rows}"
    by_size = {(r["width"], r["height"]): r for r in rows}
    assert by_size[(848, 480)]["hw_d2c"] is True
    assert by_size[(1280, 720)]["hw_d2c"] is False
    assert by_size[(1280, 720)]["sw_d2c"] is True

    dom_rt, lag_rt = infer_sys_clock_domain(1700000000.050, 500.050, 1700000000000000)
    assert dom_rt == "realtime" and abs(lag_rt - 50.0) < 1e-3
    dom_mn, lag_mn = infer_sys_clock_domain(1700000000.050, 500.042, 500000000)
    assert dom_mn == "monotonic" and abs(lag_mn - 42.0) < 1e-3
    dom_un, lag_un = infer_sys_clock_domain(1700000000.0, 500.0, 123)
    assert dom_un == "unknown" and lag_un is None

    recs = []
    for k in range(10):
        ta = 100.0 + k * (1.0 / 60.0)
        tw = 1700000000.0 + k * (1.0 / 60.0)
        recs.append({
            "t_mono_before": ta - 0.008,
            "t_mono_arrival": ta,
            "t_mono_decoded": ta + 0.001,
            "t_wall_arrival": tw,
            "color_sys_ts_us": int((tw - 0.045) * 1e6),
            "color_ts_us": 1000000 + k * 16666,
            "depth_ts_us": 1000000 + k * 16666 - 1200,
            "color_global_ts_us": None,
            "depth_global_ts_us": None,
            "valid": True,
            "depth_valid_center_pct": 92.5,
        })
    s = summarize_frame_records(recs)
    assert abs(s["effective_fps"] - 60.0) < 0.2
    assert s["clock_domain"] == "realtime"
    assert abs(s["host_lag_ms"]["p50"] - 45.0) < 0.2
    assert abs(s["cd_hw_skew_ms"]["p50"] - 1.2) < 1e-3
    assert abs(s["depth_valid_center_pct"] - 92.5) < 1e-6

    print("[SELFTEST] PASS gemini305_hw_probe")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verification 1: Gemini 305 HW D2C & latency probe")
    parser.add_argument("--modes", nargs="*", default=None, help="Explicit WxH@FPS:align list (e.g. 1280x720@30:sw 848x480@60:hw)")
    parser.add_argument("--warmup", type=int, default=15, help="Warmup frames per mode (default: 15)")
    parser.add_argument("--frames", type=int, default=90, help="Measured frames per mode (default: 90)")
    parser.add_argument("--compare-sync", action="store_true", help="Benchmark both frame_sync=False and frame_sync=True")
    parser.add_argument("--with-yolo", action="store_true", help="Benchmark live YOLOE FP16 + C++ mask_cloud_base end-to-end cost")
    parser.add_argument("--json", default=None, help="Save full JSON report to path")
    parser.add_argument("--selftest", action="store_true", help="Run offline synthetic self-test")
    args = parser.parse_args(argv)

    if args.selftest:
        return _run_selftest()

    try:
        from pyorbbecsdk import Context, OBAlignMode, OBSensorType, Pipeline
    except ImportError as exc:
        print(f"[ERROR] pyorbbecsdk unavailable: {exc}")
        return 2

    devices_info: list[dict[str, Any]] = []
    ctx = Context()
    dlist = ctx.query_devices()
    n_dev = int(dlist.get_count()) if hasattr(dlist, "get_count") else 0
    if n_dev == 0:
        print("[ERROR] No Orbbec camera found.")
        return 2
    for idx in range(n_dev):
        try:
            dev = dlist.get_device_by_index(idx)
            info = dev.get_device_info()
            devices_info.append({
                "index": idx,
                "name": str(info.get_name()),
                "serial": str(info.get_serial_number()),
                "firmware": str(info.get_firmware_version()),
                "connection": str(info.get_connection_type()) if hasattr(info, "get_connection_type") else "unknown",
            })
        except Exception as exc:
            devices_info.append({"index": idx, "error": str(exc)})

    print("=== Connected Orbbec Device ===")
    for d in devices_info:
        print(f"  [{d.get('index')}] name={d.get('name')} fw={d.get('firmware')} conn={d.get('connection')} sn={d.get('serial')}")

    probe_pipe = Pipeline()
    try:
        rows = enumerate_d2c_profiles(probe_pipe, OBSensorType, OBAlignMode)
    finally:
        try:
            probe_pipe.stop()
        except Exception:
            pass
        del probe_pipe

    print("\n=== Color Profiles vs D2C Support ===")
    print(f"{'Color Profile':22s} | {'HW_D2C':6s} | {'SW_D2C':6s} | HW Depth Options")
    print("-" * 80)
    for r in rows:
        cp_str = f"{r['width']}x{r['height']}@{r['fps']}:{r['format']}"
        hw_opt = ", ".join(r["hw_depth_profiles"][:3]) if r["hw_depth_profiles"] else "-"
        print(f"{cp_str:22s} | {'YES' if r['hw_d2c'] else 'no':6s} | {'YES' if r['sw_d2c'] else 'no':6s} | {hw_opt}")

    modes = [parse_mode_spec(m) for m in args.modes] if args.modes else _select_auto_modes(rows)
    sync_values = (False, True) if args.compare_sync else (False,)
    yolo_ctx = _init_yolo_ctx() if args.with_yolo else None

    results: list[dict[str, Any]] = []
    print("\n=== Mode Benchmarks ===")
    for (w, h, fps, align) in modes:
        for sync_flag in sync_values:
            res = _benchmark_mode(
                w, h, fps, align, sync_flag,
                warmup=max(1, int(args.warmup)),
                n_frames=max(10, int(args.frames)),
                yolo_ctx=yolo_ctx,
            )
            results.append(res)
            if not res["ok"]:
                print(f"  {res['label']:28s} | FAILED: {res['error']}")
                continue
            s = res["summary"]
            lag = s["host_lag_ms"]
            skew = s["cd_hw_skew_ms"]
            lag_str = f"{lag['p50']:.1f}/{lag['p95']:.1f}ms ({s['clock_domain']})" if lag else f"n/a ({s['clock_domain']})"
            skew_str = f"{skew['p50']:+.2f}/max|{s['cd_hw_skew_max_abs_ms']:.2f}|ms" if skew else "n/a"
            dec_str = f"{s['decode_ms']['p50']:.1f}ms" if s["decode_ms"] else "n/a"
            backlog = res["drain_backlog"]["stale_fast_frames_lt5ms"]
            cs = res.get("color_shape")
            ds = res.get("depth_shape")
            shp_str = (
                f"{cs[1]}x{cs[0]}=={ds[1]}x{ds[0]}"
                if (cs and ds and res.get("shape_match"))
                else f"MISMATCH({cs}!={ds})"
            )
            line = (
                f"  {res['label']:28s} | fps={s['effective_fps']:5.1f} | {shp_str} | "
                f"lag={lag_str} | skew={skew_str} | dec={dec_str} | "
                f"depth_roi={s['depth_valid_center_pct']}% | backlog(<5ms)={backlog}/6"
            )
            yb = res.get("yolo_cloud_bench")
            if yb:
                line += f" | yolo+cloud={yb['total_p50_ms']}ms ({yb['est_max_hz']}Hz)"
            print(line)

    hw_ok = [
        r for r in results
        if r.get("ok") and r.get("active_align_mode") == "hw"
        and r.get("shape_match", True) and r["summary"]["effective_fps"] >= 20.0
    ]
    print("\n=== Recommendation for Verification 2 ===")
    if hw_ok:
        hw_ok.sort(key=lambda r: (r["summary"]["effective_fps"], r["requested"]["width"] * r["requested"]["height"]), reverse=True)
        best = hw_ok[0]
        req = best["requested"]
        print(
            f"  Recommended: --cam-res {req['width']}x{req['height']}@{req['fps']} "
            f"--cam-align hw{' --cam-sync' if req['frame_sync'] else ''} "
            f"(eff_fps={best['summary']['effective_fps']}, shape={best.get('color_shape')}, active={best['active_align_mode']})"
        )
    else:
        print("  No HW_MODE profile succeeded in benchmark; compare SW_MODE lag/backlog above.")

    report = {"devices": devices_info, "profiles": rows, "benchmarks": results}
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[Saved] {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
