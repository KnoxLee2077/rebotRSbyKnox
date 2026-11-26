"""L3 read-only continuous observation recorder during arm motion.

Runs YOLOE + top-surface point-cloud extraction at live camera rate during
grasp execution, logging per-frame camera/base 3D measurements and exact
CLOCK_MONOTONIC / SDK hardware timestamps WITHOUT sending any robot commands
or mutating ``base_frame_grasp._USE_CPP_VISION``.

Concurrency guarantee: a shared lock ensures the camera pipeline and YOLO
model never run concurrently with synchronous snapshots inside hooks such as
visual servo, reobserve, or at-grasp logging.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Optional

import cv2
import numpy as np

try:
    from .common_utils import class_name as _cls_name, detection_count
    from .ordinary_grasp import (
        _depth_mask,
        _detection_meta,
        _instance_mask,
        _rect_points,
    )
    from .base_frame_grasp import mask_cloud_base as _py_mask_cloud_base
except ImportError:
    from common_utils import class_name as _cls_name, detection_count
    from ordinary_grasp import (
        _depth_mask,
        _detection_meta,
        _instance_mask,
        _rect_points,
    )
    from base_frame_grasp import mask_cloud_base as _py_mask_cloud_base


_CPP_CLOUD_FN: Optional[Any] = None
_CPP_CLOUD_CHECKED = False


def _get_cpp_mask_cloud_fn() -> Optional[Any]:
    """Lazily resolve ``_rebot_cpp_core.mask_cloud_base`` without touching global switches."""
    global _CPP_CLOUD_FN, _CPP_CLOUD_CHECKED
    if not _CPP_CLOUD_CHECKED:
        _CPP_CLOUD_CHECKED = True
        try:
            from cpp_core import _rebot_cpp_core as mod
            if hasattr(mod, "mask_cloud_base"):
                _CPP_CLOUD_FN = mod.mask_cloud_base
        except Exception:
            _CPP_CLOUD_FN = None
    return _CPP_CLOUD_FN


def _project_point_uv(
    p_base: Optional[np.ndarray],
    T_cam2base: Optional[np.ndarray],
    K: np.ndarray,
) -> Optional[tuple[float, float]]:
    if p_base is None or T_cam2base is None:
        return None
    p_b = np.asarray(p_base, dtype=np.float64).reshape(3)
    T_cb = np.asarray(T_cam2base, dtype=np.float64)
    p_c = T_cb[:3, :3].T @ (p_b - T_cb[:3, 3])
    z = float(p_c[2])
    if not np.isfinite(z) or z <= 0.02:
        return None
    u = float(K[0, 0]) * float(p_c[0]) / z + float(K[0, 2])
    v = float(K[1, 1]) * float(p_c[1]) / z + float(K[1, 2])
    return (u, v)


def _extract_target_detection(
    results: list[Any],
    image_shape: tuple[int, int],
    *,
    target_class: Optional[str],
    pred_uv: Optional[tuple[float, float]] = None,
    prev_uv: Optional[tuple[float, float]] = None,
    max_px_jump: float = 280.0,
) -> Optional[dict[str, Any]]:
    """Select the tracked target detection & instance mask from YOLO outputs."""
    cands: list[dict[str, Any]] = []
    target_norm = target_class.strip().lower() if target_class else None

    for result in results or ():
        n = detection_count(result)
        names = getattr(result, "names", {})
        for idx in range(n):
            try:
                cls, conf, bbox = _detection_meta(result, idx)
            except Exception:
                continue
            if target_norm is not None:
                cls_norm = str(cls).strip().lower()
                if cls_norm != target_norm and str(_cls_name(names, idx)).strip().lower() != target_norm:
                    if cls_norm != target_norm:
                        continue
            x1, y1, x2, y2 = bbox
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            raw_mask = _instance_mask(result, idx, image_shape)
            rect_pts = _rect_points(result, idx, image_shape, bbox, mask=raw_mask)
            if len(rect_pts) == 4:
                cx = float(np.mean(rect_pts[:, 0]))
                cy = float(np.mean(rect_pts[:, 1]))
            mask = _depth_mask(result, idx, image_shape, rect_pts, mask=raw_mask)
            cands.append({
                "class_name": str(cls),
                "conf": float(conf),
                "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "center_px": [float(cx), float(cy)],
                "mask": mask,
            })

    if not cands:
        return None

    anchor = pred_uv if pred_uv is not None else prev_uv
    if anchor is not None:
        ax, ay = float(anchor[0]), float(anchor[1])
        within = []
        for c in cands:
            dist = float(np.hypot(c["center_px"][0] - ax, c["center_px"][1] - ay))
            if dist <= float(max_px_jump):
                within.append((dist, -c["conf"], c))
        if within:
            within.sort(key=lambda item: (item[0], item[1]))
            chosen = within[0][2]
            chosen["anchor_dist_px"] = round(float(within[0][0]), 2)
            return chosen

    cands.sort(key=lambda c: c["conf"], reverse=True)
    chosen = cands[0]
    chosen["anchor_dist_px"] = None
    return chosen


def measure_object_obs(
    depth_mm: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_cam2base_live: Optional[np.ndarray],
    *,
    erode_px: int = 3,
    min_points: int = 30,
    band_m: float = 0.008,
    top_quantile: float = 0.90,
    use_cpp_cloud: bool = True,
) -> Optional[dict[str, Any]]:
    """Extract base-frame top-surface point & camera-frame 3D observation.

    Uses ``T_cam2base_live`` for MAD Z-trimming and top-quantile footprint
    measurement (identical geometry to ``base_frame_grasp.measure_top_surface_base``),
    then inversely transforms both the top-surface center and robust cloud
    median back to the camera frame so offline replay can re-project under arbitrary
    timestamp offsets ``delta_t``.
    """
    if depth_mm is None or mask is None or K is None:
        return None
    T_cb = np.eye(4, dtype=np.float64) if T_cam2base_live is None else np.asarray(T_cam2base_live, dtype=np.float64)
    K_f64 = np.asarray(K, dtype=np.float64)
    m_u8 = (np.asarray(mask) > 0).astype(np.uint8)

    cpp_fn = _get_cpp_mask_cloud_fn() if use_cpp_cloud else None
    backend = "python"
    if cpp_fn is not None:
        pts_raw = cpp_fn(
            np.asarray(depth_mm, dtype=np.float32),
            m_u8,
            K_f64,
            T_cb,
            int(erode_px),
            int(min_points),
            3.0,
            0.02,
        )
        pts_base = None if pts_raw is None else np.asarray(pts_raw, dtype=np.float64)
        backend = "cpp"
    else:
        pts_base = _py_mask_cloud_base(
            depth_mm,
            m_u8,
            K_f64,
            T_cb,
            erode_px=erode_px,
            min_points=min_points,
        )

    if pts_base is None or len(pts_base) < 5:
        return None

    zb = pts_base[:, 2]
    z_top = float(np.quantile(zb, top_quantile))
    top_sel = np.abs(zb - z_top) <= float(band_m) / 2.0
    if int(top_sel.sum()) < 5:
        return None
    top_xy = pts_base[top_sel][:, :2].astype(np.float32)
    if int(top_sel.sum()) >= 8:
        (x, y), _, _ = cv2.minAreaRect(top_xy.reshape(-1, 1, 2))
    else:
        x, y = np.median(top_xy, axis=0).tolist()

    p_top_base = np.array([float(x), float(y), z_top], dtype=np.float64)
    R_cb = T_cb[:3, :3]
    t_cb = T_cb[:3, 3]
    p_top_cam = R_cb.T @ (p_top_base - t_cb)
    pts_cam = (pts_base - t_cb) @ R_cb
    p_med_cam = np.median(pts_cam, axis=0)

    return {
        "p_top_cam": [float(v) for v in p_top_cam],
        "p_med_cam": [float(v) for v in p_med_cam],
        "p_top_base_live": [float(v) for v in p_top_base] if T_cam2base_live is not None else None,
        "z_cam_m": float(p_med_cam[2]),
        "n_pts": int(len(pts_base)),
        "n_top": int(top_sel.sum()),
        "backend": backend,
    }


class ContinuousObsRecorder:
    """Dedicated daemon worker logging read-only 3D detections during motion."""

    def __init__(
        self,
        *,
        cam: Any,
        predict_fn: Callable[[np.ndarray], list[Any]],
        get_q_fn: Callable[[], Optional[np.ndarray]],
        fk_cam2base_fn: Callable[[np.ndarray], np.ndarray],
        get_stage_fn: Optional[Callable[[], str]] = None,
        use_cpp_cloud: bool = True,
        erode_px: int = 3,
        min_points: int = 30,
        top_band_m: float = 0.008,
    ) -> None:
        self._cam = cam
        self._predict_fn = predict_fn
        self._get_q_fn = get_q_fn
        self._fk_cam2base_fn = fk_cam2base_fn
        self._get_stage_fn = get_stage_fn
        self._use_cpp_cloud = bool(use_cpp_cloud)
        self._erode_px = int(erode_px)
        self._min_points = int(min_points)
        self._top_band_m = float(top_band_m)

        self._step_lock = threading.Lock()
        self._data_lock = threading.Lock()
        self._active_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._records: list[dict[str, Any]] = []
        self._pause_windows: list[dict[str, Any]] = []
        self._session_meta: dict[str, Any] = {}
        self._target_class: Optional[str] = None
        self._seed_base_xyz: Optional[np.ndarray] = None
        self._K: Optional[np.ndarray] = None
        self._prev_uv: Optional[tuple[float, float]] = None

        self._dropped_frames = 0
        self._error_count = 0
        self._first_error: Optional[str] = None
        self._t_start_mono: Optional[float] = None
        self._t_end_mono: Optional[float] = None
        self._saved = False

    def start_session(
        self,
        *,
        target_class: str,
        seed_base_xyz: Optional[Any],
        K: np.ndarray,
        T_hand_eye: np.ndarray,
        hand_eye_comp_m: Optional[dict[str, Any]] = None,
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        """Reset buffers and start the continuous observation worker thread."""
        self.stop()
        with self._data_lock:
            self._records = []
            self._pause_windows = []
            self._target_class = str(target_class)
            self._seed_base_xyz = (
                None if seed_base_xyz is None
                else np.asarray(seed_base_xyz, dtype=np.float64).reshape(3)
            )
            self._K = np.asarray(K, dtype=np.float64).reshape(3, 3)
            self._prev_uv = None
            self._dropped_frames = 0
            self._error_count = 0
            self._first_error = None
            self._t_start_mono = time.monotonic()
            self._t_end_mono = None
            self._saved = False
            self._session_meta = {
                "schema_version": 1,
                "target_class": self._target_class,
                "seed_base_xyz": None if self._seed_base_xyz is None else [float(v) for v in self._seed_base_xyz],
                "K": self._K.tolist(),
                "T_hand_eye": np.asarray(T_hand_eye, dtype=np.float64).tolist(),
                "hand_eye_comp_m": dict(hand_eye_comp_m or {}),
                "extra": dict(extra_meta or {}),
            }
        self._stop_evt.clear()
        self._active_evt.set()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="ContinuousObsRecorder",
            daemon=True,
        )
        self._thread.start()

    @contextmanager
    def paused(self, reason: str = "") -> Iterator[None]:
        """Pause background capture/YOLO cleanly while sync hooks use the camera."""
        t0 = time.monotonic()
        if self._thread is None or not self._thread.is_alive():
            yield
            return
        was_active = self._active_evt.is_set()
        self._active_evt.clear()
        with self._step_lock:
            t_acquired = time.monotonic()
            try:
                yield
            finally:
                t_end = time.monotonic()
                with self._data_lock:
                    self._pause_windows.append({
                        "reason": str(reason),
                        "t_request_mono": t0,
                        "t_start_mono": t_acquired,
                        "t_end_mono": t_end,
                    })
                if was_active and not self._stop_evt.is_set():
                    self._active_evt.set()

    def stop(self) -> None:
        """Stop the worker thread cleanly (safe to call repeatedly)."""
        self._active_evt.clear()
        self._stop_evt.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        if self._t_end_mono is None and self._t_start_mono is not None:
            self._t_end_mono = time.monotonic()

    def stop_and_save(
        self,
        out_path: Path | str,
        *,
        trace_path: Optional[str] = None,
        extra_meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Stop worker (if still running) and persist ``obs_log.json``."""
        self.stop()
        out_p = Path(out_path)
        with self._data_lock:
            records = list(self._records)
            pauses = list(self._pause_windows)
            meta = dict(self._session_meta)
            dropped = int(self._dropped_frames)
            err_cnt = int(self._error_count)
            first_err = self._first_error
            t0 = self._t_start_mono
            t1 = self._t_end_mono or time.monotonic()

        n_frames = len(records)
        det_recs = [r for r in records if r.get("detected")]
        infer_vals = [float(r["infer_ms"]) for r in records if r.get("infer_ms") is not None]
        cloud_vals = [float(r["cloud_ms"]) for r in det_recs if r.get("cloud_ms") is not None]
        dur = max(1e-6, float(t1 - t0)) if t0 is not None else 1.0
        summary = {
            "n_frames": n_frames,
            "n_detected": len(det_recs),
            "n_dropped": dropped,
            "duration_s": round(dur, 3),
            "avg_hz": round(n_frames / dur, 2),
            "infer_ms_med": round(float(np.median(infer_vals)), 2) if infer_vals else None,
            "cloud_ms_med": round(float(np.median(cloud_vals)), 2) if cloud_vals else None,
            "errors": err_cnt,
            "first_error": first_err,
        }
        payload = {
            **meta,
            "trace_path": trace_path,
            "pause_windows": pauses,
            "summary": summary,
            "extra_after": dict(extra_meta or {}),
            "frames": records,
        }
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self._saved = True
        return {"path": str(out_p), **summary}

    def _run_loop(self) -> None:
        while not self._stop_evt.is_set():
            if not self._active_evt.wait(timeout=0.01):
                continue
            with self._step_lock:
                if not self._active_evt.is_set() or self._stop_evt.is_set():
                    continue
                try:
                    self._step_once()
                except Exception as exc:  # pragma: no cover - defensive guard
                    with self._data_lock:
                        self._error_count += 1
                        if self._first_error is None:
                            self._first_error = str(exc)

    def _step_once(self) -> None:
        grab = getattr(self._cam, "get_latest_frame", None)
        color_bgr, depth_mm = grab() if grab is not None else self._cam.get_frame()
        meta = dict(getattr(self._cam, "last_frame_meta", None) or {})
        t_arrival_fallback = time.monotonic()
        t_wall_fallback = time.time()

        if not self._active_evt.is_set() or self._stop_evt.is_set():
            return

        if color_bgr is None or depth_mm is None:
            with self._data_lock:
                self._dropped_frames += 1
            return

        q_raw = self._get_q_fn()
        q_live: Optional[np.ndarray] = None
        if q_raw is not None:
            q_arr = np.asarray(q_raw, dtype=np.float64).reshape(-1)
            if q_arr.size >= 6 and np.all(np.isfinite(q_arr[:6])):
                q_live = q_arr[:6]

        T_cb_live = self._fk_cam2base_fn(q_live) if q_live is not None else None
        stage = self._get_stage_fn() if self._get_stage_fn is not None else "unknown"
        pred_uv = _project_point_uv(self._seed_base_xyz, T_cb_live, self._K)

        t0 = time.perf_counter()
        results = self._predict_fn(color_bgr)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        det = _extract_target_detection(
            results,
            depth_mm.shape[:2],
            target_class=self._target_class,
            pred_uv=pred_uv,
            prev_uv=self._prev_uv,
        )

        cloud_ms: Optional[float] = None
        obs3d: Optional[dict[str, Any]] = None
        if det is not None:
            self._prev_uv = (det["center_px"][0], det["center_px"][1])
            tc = time.perf_counter()
            obs3d = measure_object_obs(
                depth_mm,
                det["mask"],
                self._K,
                T_cb_live,
                erode_px=self._erode_px,
                min_points=self._min_points,
                band_m=self._top_band_m,
                use_cpp_cloud=self._use_cpp_cloud,
            )
            cloud_ms = (time.perf_counter() - tc) * 1000.0

        rec: dict[str, Any] = {
            "seq": len(self._records),
            "stage": str(stage),
            "t_mono_before": meta.get("t_mono_before"),
            "t_mono_arrival": meta.get("t_mono_arrival", t_arrival_fallback),
            "t_mono_decoded": meta.get("t_mono_decoded"),
            "t_wall_arrival": meta.get("t_wall_arrival", t_wall_fallback),
            "color_ts_us": meta.get("color_ts_us"),
            "color_sys_ts_us": meta.get("color_sys_ts_us"),
            "color_global_ts_us": meta.get("color_global_ts_us"),
            "depth_ts_us": meta.get("depth_ts_us"),
            "depth_sys_ts_us": meta.get("depth_sys_ts_us"),
            "align_mode": meta.get("align_mode"),
            "drained_stale": int(meta.get("drained_stale", 0)),
            "q_live": None if q_live is None else [round(float(v), 6) for v in q_live],
            "detected": obs3d is not None,
            "class_name": None if det is None else det["class_name"],
            "conf": None if det is None else round(float(det["conf"]), 4),
            "bbox_xyxy": None if det is None else det["bbox_xyxy"],
            "center_px": None if det is None else [round(float(v), 2) for v in det["center_px"]],
            "anchor_dist_px": None if det is None else det.get("anchor_dist_px"),
            "infer_ms": round(infer_ms, 2),
            "cloud_ms": None if cloud_ms is None else round(cloud_ms, 2),
            "p_top_cam": None if obs3d is None else obs3d["p_top_cam"],
            "p_med_cam": None if obs3d is None else obs3d["p_med_cam"],
            "p_top_base_live": None if obs3d is None else obs3d["p_top_base_live"],
            "z_cam_m": None if obs3d is None else round(float(obs3d["z_cam_m"]), 5),
            "n_pts": None if obs3d is None else obs3d["n_pts"],
            "n_top": None if obs3d is None else obs3d["n_top"],
            "cloud_backend": None if obs3d is None else obs3d["backend"],
        }
        with self._data_lock:
            self._records.append(rec)
