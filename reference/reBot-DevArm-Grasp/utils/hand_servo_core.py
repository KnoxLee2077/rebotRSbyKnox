"""L3 pure-vision eye-in-hand hand servo geometry/state/planning (20261202-03)."""
from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import math
import socket
import time
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

import cv2
import numpy as np

try:
    from .camera_utils import compose_cam_to_base_transform, hand_eye_compensation_matrix
    from .dataset_recorder import estimate_cam_exposure_mono
    from .scene_3d_ref import backproject_pixels
    from .base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m
except ImportError:  # pragma: no cover
    from camera_utils import compose_cam_to_base_transform, hand_eye_compensation_matrix
    from dataset_recorder import estimate_cam_exposure_mono
    from scene_3d_ref import backproject_pixels
    from base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m

HAND_GRIPPER_MAX_OPEN_M = 0.086
PALM_IDS = (0, 5, 9, 13, 17)
HAND_EDGES = (
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17),
)


def _num(raw: dict[str, Any], key: str, default: float, lo: float, hi: float, where: str) -> float:
    v = raw.get(key, default)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{where}.{key} must be a finite number in [{lo}, {hi}], got {v!r}")
    f = float(v)
    if not math.isfinite(f) or not (lo <= f <= hi):
        raise ValueError(f"{where}.{key} must be a finite number in [{lo}, {hi}], got {v!r}")
    return f


def _int(raw: dict[str, Any], key: str, default: int, lo: int, hi: int, where: str) -> int:
    v = raw.get(key, default)
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"{where}.{key} must be an integer in [{lo}, {hi}], got {v!r}")
    i = int(v)
    if not (lo <= i <= hi):
        raise ValueError(f"{where}.{key} must be an integer in [{lo}, {hi}], got {v!r}")
    return i


def _bool(raw: dict[str, Any], key: str, default: bool, where: str) -> bool:
    v = raw.get(key, default)
    if not isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{where}.{key} must be a bool, got {v!r}")
    return bool(v)


def _str(raw: dict[str, Any], key: str, default: str, where: str) -> str:
    v = raw.get(key, default)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{where}.{key} must be a non-empty string, got {v!r}")
    return v.strip()


@dataclass(frozen=True)
class HandServoConfig:
    enabled: bool = False
    ui_host: str = "127.0.0.1"
    ui_port: int = 8768
    landmark_url: str = "http://127.0.0.1:8769"
    model_path: str = "/mnt/rebot/vla_cache/mediapipe/hand_landmarker.task"
    cam_keep_distance_m: float = 0.34
    min_tip_hand_dist_m: float = 0.18
    look_pitch_deg: float = 38.0
    enable_roll_follow: bool = False
    max_roll_deg: float = 60.0
    j1_deadzone_deg: float = 1.2
    j1_min_active_vel_rad_s: float = 0.45
    max_tcp_vel_m_s: float = 0.30
    vel_scale: float = 0.65
    min_sv: float = 0.025
    joint_margin_deg: float = 8.0
    workspace_r_min_m: float = 0.12
    workspace_r_max_m: float = 0.58
    workspace_z_max_m: float = 0.72
    floor_extra_margin_m: float = 0.04
    camera_min_z_m: float = 0.08
    table_z_m: float = 0.0
    clamp_hysteresis_m: float = 0.015
    lost_timeout_s: float = 0.35
    reacquire_frames: int = 2
    reacquire_stable_m: float = 0.12
    reacquire_vel_scale: float = 0.60
    reacquire_ramp_s: float = 0.15
    max_target_jump_m: float = 0.25
    deadzone_pos_m: float = 0.006
    deadzone_grip_m: float = 0.002
    retarget_hz: float = 30.0
    swap_lead_s: float = 0.018
    min_chunk_duration_s: float = 0.24
    chunk_horizon_s: float = 0.30
    vel_lead_s: float = 0.0
    vel_lead_max_m: float = 0.06
    extra_cam_latency_ms: float = 0.0
    sim_cam_pose: Any = "ready"


def parse_hand_servo_config(raw: Any) -> HandServoConfig:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"hand_servo must be a mapping, got {type(raw).__name__}")
    w = "hand_servo"
    out = HandServoConfig(
        enabled=_bool(raw, "enabled", False, w),
        ui_host=_str(raw, "ui_host", "127.0.0.1", w),
        ui_port=_int(raw, "ui_port", 8768, 1024, 65535, w),
        landmark_url=_str(raw, "landmark_url", "http://127.0.0.1:8769", w),
        model_path=_str(raw, "model_path", HandServoConfig.model_path, w),
        cam_keep_distance_m=_num(raw, "cam_keep_distance_m", 0.34, 0.28, 0.55, w),
        min_tip_hand_dist_m=_num(raw, "min_tip_hand_dist_m", 0.18, 0.18, 0.40, w),
        look_pitch_deg=_num(raw, "look_pitch_deg", 38.0, 15.0, 65.0, w),
        enable_roll_follow=_bool(raw, "enable_roll_follow", False, w),
        max_roll_deg=_num(raw, "max_roll_deg", 60.0, 5.0, 90.0, w),
        j1_deadzone_deg=_num(raw, "j1_deadzone_deg", 1.2, 0.0, 8.0, w),
        j1_min_active_vel_rad_s=_num(raw, "j1_min_active_vel_rad_s", 0.45, 0.10, 1.20, w),
        max_tcp_vel_m_s=_num(raw, "max_tcp_vel_m_s", 0.30, 0.03, 0.35, w),
        vel_scale=_num(raw, "vel_scale", 0.65, 0.10, 0.90, w),
        min_sv=_num(raw, "min_sv", 0.025, 0.005, 0.20, w),
        joint_margin_deg=_num(raw, "joint_margin_deg", 8.0, 2.0, 30.0, w),
        workspace_r_min_m=_num(raw, "workspace_r_min_m", 0.12, 0.05, 0.40, w),
        workspace_r_max_m=_num(raw, "workspace_r_max_m", 0.58, 0.25, 0.80, w),
        workspace_z_max_m=_num(raw, "workspace_z_max_m", 0.72, 0.10, 0.80, w),
        floor_extra_margin_m=_num(raw, "floor_extra_margin_m", 0.04, 0.0, 0.15, w),
        camera_min_z_m=_num(raw, "camera_min_z_m", 0.08, 0.03, 0.20, w),
        table_z_m=_num(raw, "table_z_m", 0.0, -0.20, 0.20, w),
        clamp_hysteresis_m=_num(raw, "clamp_hysteresis_m", 0.015, 0.0, 0.05, w),
        lost_timeout_s=_num(raw, "lost_timeout_s", 0.35, 0.05, 2.0, w),
        reacquire_frames=_int(raw, "reacquire_frames", 2, 1, 30, w),
        reacquire_stable_m=_num(raw, "reacquire_stable_m", 0.12, 0.005, 0.25, w),
        reacquire_vel_scale=_num(raw, "reacquire_vel_scale", 0.60, 0.05, 1.0, w),
        reacquire_ramp_s=_num(raw, "reacquire_ramp_s", 0.15, 0.0, 3.0, w),
        max_target_jump_m=_num(raw, "max_target_jump_m", 0.25, 0.02, 0.50, w),
        deadzone_pos_m=_num(raw, "deadzone_pos_m", 0.006, 0.0, 0.03, w),
        deadzone_grip_m=_num(raw, "deadzone_grip_m", 0.002, 0.0, 0.02, w),
        retarget_hz=_num(raw, "retarget_hz", 30.0, 5.0, 60.0, w),
        swap_lead_s=_num(raw, "swap_lead_s", 0.018, 0.0, 0.10, w),
        min_chunk_duration_s=_num(raw, "min_chunk_duration_s", 0.24, 0.08, 1.0, w),
        chunk_horizon_s=_num(raw, "chunk_horizon_s", 0.30, 0.10, 1.0, w),
        vel_lead_s=_num(raw, "vel_lead_s", 0.0, 0.0, 0.35, w),
        vel_lead_max_m=_num(raw, "vel_lead_max_m", 0.06, 0.0, 0.12, w),
        extra_cam_latency_ms=_num(raw, "extra_cam_latency_ms", 0.0, 0.0, 100.0, w),
        sim_cam_pose=raw.get("sim_cam_pose", "ready"),
    )
    if out.ui_host not in ("127.0.0.1", "localhost"):
        raise ValueError("hand_servo.ui_host must be loopback")
    u = urlparse(out.landmark_url)
    if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("hand_servo.landmark_url must be an http loopback URL")
    if out.workspace_r_max_m <= out.workspace_r_min_m:
        raise ValueError("hand_servo.workspace_r_max_m must exceed workspace_r_min_m")
    sp = out.sim_cam_pose
    if isinstance(sp, str):
        if sp not in ("ready", "home"):
            raise ValueError("hand_servo.sim_cam_pose must be 'ready', 'home', or 6 finite rad values")
    else:
        try:
            arr = np.asarray(sp, dtype=np.float64).reshape(-1)
        except Exception as exc:
            raise ValueError("hand_servo.sim_cam_pose must be 'ready', 'home', or 6 finite rad values") from exc
        if arr.shape[0] != 6 or not np.all(np.isfinite(arr)):
            raise ValueError("hand_servo.sim_cam_pose must be 'ready', 'home', or 6 finite rad values")
        object.__setattr__(out, "sim_cam_pose", [float(v) for v in arr])
    return out


# estimate_cam_exposure_mono is owned by L2 utils.dataset_recorder and
# re-exported here for backwards compatibility with the hand-servo API.
class LoopbackHandDetector:
    """Persistent loopback HTTP client for tools/hand_landmark_server.py."""

    def __init__(self, url: str = "http://127.0.0.1:8769", timeout_s: float = 0.12, jpeg_quality: int = 82) -> None:
        u = urlparse(str(url))
        if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost") or u.port is None:
            raise ValueError(f"loopback landmark url invalid: {url!r}")
        self.url = str(url).rstrip("/")
        self.host = u.hostname or "127.0.0.1"
        self.port = int(u.port)
        self.timeout_s = float(timeout_s)
        self.jpeg_quality = int(jpeg_quality)
        self._conn: Optional[http.client.HTTPConnection] = None

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        if self._conn.sock is None:
            self._conn.connect()
            try:
                self._conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def _request(self, method: str, path: str, body: bytes = b"", ctype: str = "") -> tuple[int, bytes]:
        try:
            c = self._connection()
            headers = {"Content-Type": ctype} if ctype else {}
            c.request(method, path, body=body, headers=headers)
            r = c.getresponse()
            data = r.read()
            return int(r.status), data
        except Exception:
            self.close()
            raise

    def health(self) -> dict[str, Any]:
        status, data = self._request("GET", "/health")
        if status != 200:
            raise RuntimeError(f"hand landmark health HTTP {status}")
        obj = json.loads(data.decode("utf-8"))
        if not isinstance(obj, dict) or not obj.get("ok"):
            raise RuntimeError(f"hand landmark server unhealthy: {obj!r}")
        return obj

    def detect(self, color_bgr: np.ndarray, meta: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        img = color_bgr
        if img.shape[1] > 480:
            img = cv2.resize(img, (424, 240), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, min(self.jpeg_quality, 75)])
        if not ok:
            raise ValueError("JPEG encode failed")
        status, data = self._request("POST", "/detect", enc.tobytes(), "image/jpeg")
        if status != 200:
            raise RuntimeError(f"hand landmark detect HTTP {status}: {data[:160]!r}")
        obj = json.loads(data.decode("utf-8"))
        if not isinstance(obj, dict):
            raise RuntimeError("hand landmark detect returned non-object JSON")
        return obj


class SyntheticHandDetector:
    """Deterministic offline detector used by --selftest and unit tests."""

    def __init__(self, center: tuple[float, float] = (0.50, 0.48), detected: bool = True, open_ratio: float = 1.0) -> None:
        self.center = (float(center[0]), float(center[1]))
        self.detected = bool(detected)
        self.open_ratio = float(np.clip(open_ratio, 0.0, 1.0))
        self.frames = 0

    def detect(self, color_bgr: np.ndarray, meta: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        self.frames += 1
        if not self.detected:
            return {"detected": False, "landmarks_norm": [], "handedness": "", "score": 0.0, "infer_ms": 0.0}
        cx, cy = self.center
        s = 0.075
        pts = np.array([
            [cx, cy+1.15*s, 0.0], [cx-0.45*s, cy+0.65*s, 0.0], [cx-0.75*s, cy+0.25*s, 0.0],
            [cx-0.95*s, cy-0.05*s, 0.0], [cx-1.05*s, cy-0.30*s, 0.0],
            [cx-0.45*s, cy+0.05*s, 0.0], [cx-0.55*s, cy-0.45*s, 0.0], [cx-0.58*s, cy-0.75*s, 0.0], [cx-0.60*s, cy-0.95*s, 0.0],
            [cx, cy, 0.0], [cx, cy-0.55*s, 0.0], [cx, cy-0.90*s, 0.0], [cx, cy-1.10*s, 0.0],
            [cx+0.45*s, cy+0.05*s, 0.0], [cx+0.55*s, cy-0.45*s, 0.0], [cx+0.58*s, cy-0.75*s, 0.0], [cx+0.60*s, cy-0.95*s, 0.0],
            [cx+0.82*s, cy+0.16*s, 0.0], [cx+0.92*s, cy-0.20*s, 0.0], [cx+0.96*s, cy-0.48*s, 0.0], [cx+0.98*s, cy-0.70*s, 0.0],
        ], dtype=np.float64)
        pinch = 0.30 + 0.85 * self.open_ratio
        pts[4, 0] = pts[8, 0] - pinch * s
        pts[4, 1] = pts[8, 1] + 0.08 * s
        return {"detected": True, "landmarks_norm": pts.tolist(), "handedness": "Right", "score": 0.99, "infer_ms": 0.0}


class OneEuroFilter:
    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 5.0,
        d_cutoff: float = 1.0,
        max_innovation_m: Optional[float] = None,
    ) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = float(min_cutoff), float(beta), float(d_cutoff)
        self.max_innovation_m: Optional[float] = None if max_innovation_m is None else float(max_innovation_m)
        self.x: Optional[np.ndarray] = None
        self.dx: Optional[np.ndarray] = None
        self.t: Optional[float] = None
        self._outlier_streak: int = 0
        self._last_outlier_x: Optional[np.ndarray] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(float(cutoff), 1e-6))
        return 1.0 / (1.0 + tau / max(float(dt), 1e-6))

    def filter(self, value: Sequence[float], t: float) -> np.ndarray:
        x = np.asarray(value, dtype=np.float64).reshape(-1)
        if self.x is None or self.t is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), float(t)
            self._outlier_streak = 0
            self._last_outlier_x = None
            return self.x.copy()
        dt_raw = float(t) - self.t
        if self.max_innovation_m is not None:
            if 0.0 < dt_raw < 0.25:
                res = float(np.linalg.norm(x - self.x))
                gate = max(self.max_innovation_m, 0.8 * dt_raw)
                if res > gate:
                    if (
                        self._outlier_streak >= 1
                        and self._last_outlier_x is not None
                        and float(np.linalg.norm(x - self._last_outlier_x)) <= max(self.max_innovation_m, 0.08)
                    ):
                        # 2 consecutive frames agree on the new location -> cleanly snap.
                        self.x, self.dx, self.t = x.copy(), np.zeros_like(x), float(t)
                        self._outlier_streak = 0
                        self._last_outlier_x = None
                        return self.x.copy()
                    self._outlier_streak += 1
                    self._last_outlier_x = x.copy()
                    if self._outlier_streak >= 3:
                        self.x, self.dx, self.t = x.copy(), np.zeros_like(x), float(t)
                        self._outlier_streak = 0
                        self._last_outlier_x = None
                    return self.x.copy()
                self._outlier_streak = 0
                self._last_outlier_x = None
            elif dt_raw >= 0.25:
                self._outlier_streak = 0
                self._last_outlier_x = None
        dt = max(dt_raw, 1e-3)
        self.t = float(t)
        ad = self._alpha(self.d_cutoff, dt)
        dx = (x - self.x) / dt
        self.dx = self.dx + ad * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = np.asarray([self._alpha(float(c), dt) for c in cutoff])
        self.x = self.x + a * (x - self.x)
        return self.x.copy()

    def reset(self) -> None:
        self.x = self.dx = self.t = None
        self._outlier_streak = 0
        self._last_outlier_x = None


def _median_depth_mm(depth_mm: np.ndarray, u: float, v: float, radius: int = 3) -> Optional[float]:
    h, w = depth_mm.shape[:2]
    x, y = int(round(float(u))), int(round(float(v)))
    if x < 0 or y < 0 or x >= w or y >= h:
        return None
    x0, x1 = max(0, x-radius), min(w, x+radius+1)
    y0, y1 = max(0, y-radius), min(h, y+radius+1)
    z = np.asarray(depth_mm[y0:y1, x0:x1], dtype=np.float64).reshape(-1)
    z = z[np.isfinite(z) & (z >= 110.0) & (z <= 1050.0)]
    if z.size < 3:
        return None
    return float(np.median(z))


def hand_open_ratio_from_landmarks(lm: np.ndarray, *, aspect_h_over_w: float = 1.0) -> float:
    p = np.asarray(lm, dtype=np.float64).reshape(21, 3).copy()
    p[:, 1] *= float(aspect_h_over_w)
    d3 = lambda a, b: float(np.linalg.norm(p[a, :3] - p[b, :3]))
    scale = max(d3(0, 9), 0.9 * d3(5, 17), 1e-6)
    pinch = d3(4, 8) / scale
    pinch_open = float(np.clip((pinch - 0.32) / (0.95 - 0.32), 0.0, 1.0))
    ext = float(np.mean([d3(0, tip) / max(d3(0, mcp), 1e-6) for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17))]))
    fist_open = float(np.clip((ext - 1.15) / (1.80 - 1.15), 0.0, 1.0))
    raw = float(np.clip(min(pinch_open, fist_open), 0.0, 1.0))
    return float(np.clip((raw - 0.22) / (0.72 - 0.22), 0.0, 1.0))


class SingleHandLock:
    """Exclusive spatial+handedness lock preventing two-hand ping-ponging."""

    def __init__(self) -> None:
        self._locked_uv: Optional[np.ndarray] = None
        self._locked_p_base: Optional[np.ndarray] = None
        self._locked_handedness: str = ""
        self._last_seen_t: Optional[float] = None

    def reset(self) -> None:
        self._locked_uv = None
        self._locked_p_base = None
        self._locked_handedness = ""
        self._last_seen_t = None

    def select(
        self,
        candidates: list[dict[str, Any]],
        now: float,
        lost_timeout_s: float = 0.35,
    ) -> Optional[dict[str, Any]]:
        now = float(now)
        locked = (
            self._locked_p_base is not None
            and self._locked_uv is not None
            and self._last_seen_t is not None
            and (now - self._last_seen_t) <= float(lost_timeout_s)
        )
        if locked:
            best = None
            best_cost = float("inf")
            for c in candidates:
                d3d = float(np.linalg.norm(c["p_raw"] - self._locked_p_base))
                d2d = float(np.linalg.norm(c["uv_norm"] - self._locked_uv))
                if (d3d <= 0.20 and d2d <= 0.26) or (d2d <= 0.16 and d3d <= 0.30):
                    cost = d3d + 0.35 * d2d
                    if self._locked_handedness and c.get("handedness") == self._locked_handedness:
                        cost -= 0.03
                    if cost < best_cost:
                        best_cost = cost
                        best = c
            if best is None:
                return None
            self._locked_uv = np.asarray(best["uv_norm"], dtype=np.float64).copy()
            self._locked_p_base = np.asarray(best["p_raw"], dtype=np.float64).copy()
            if best.get("handedness"):
                self._locked_handedness = str(best["handedness"])
            self._last_seen_t = now
            return best
        if not candidates:
            self.reset()
            return None
        chosen = min(
            candidates,
            key=lambda c: float(c["depth_m"]) + 0.12 * math.hypot(float(c["uv_norm"][0]) - 0.5, float(c["uv_norm"][1]) - 0.5),
        )
        self._locked_uv = np.asarray(chosen["uv_norm"], dtype=np.float64).copy()
        self._locked_p_base = np.asarray(chosen["p_raw"], dtype=np.float64).copy()
        self._locked_handedness = str(chosen.get("handedness", ""))
        self._last_seen_t = now
        return chosen


def _palm_depth_and_centroid(lm: np.ndarray, depth_mm: np.ndarray) -> Optional[tuple[float, np.ndarray, int]]:
    h, w = np.asarray(depth_mm).shape[:2]
    poly_uv = np.asarray(lm[list(PALM_IDS), :2], dtype=np.float64) * np.array([w - 1.0, h - 1.0])
    c_uv = np.mean(poly_uv, axis=0)
    inner = c_uv + 0.85 * (poly_uv - c_uv)
    x0 = max(0, int(math.floor(float(np.min(inner[:, 0])))))
    x1 = min(w, int(math.ceil(float(np.max(inner[:, 0])))) + 1)
    y0 = max(0, int(math.floor(float(np.min(inner[:, 1])))))
    y1 = min(h, int(math.ceil(float(np.max(inner[:, 1])))) + 1)
    if x1 > x0 and y1 > y0:
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        pts_i = np.round(inner - np.array([x0, y0], dtype=np.float64)).astype(np.int32)
        cv2.fillConvexPoly(mask, pts_i, 1)
        roi = np.asarray(depth_mm[y0:y1, x0:x1], dtype=np.float64)[mask > 0]
        z_roi = roi[np.isfinite(roi) & (roi >= 110.0) & (roi <= 1050.0)]
        if z_roi.size >= 12:
            q20 = float(np.percentile(z_roi, 20))
            keep = (z_roi >= q20 - 12.0) & (z_roi <= q20 + 40.0)
            z_use = z_roi[keep] if int(np.sum(keep)) >= 6 else z_roi
            return float(np.median(z_use)), c_uv, int(z_use.size)
    palm_xy = np.vstack([
        lm[list(PALM_IDS), :2],
        0.5 * (lm[0:1, :2] + lm[9:10, :2]),
        np.mean(lm[list(PALM_IDS), :2], axis=0, keepdims=True),
    ])
    uv = palm_xy * np.array([w - 1.0, h - 1.0])
    zs = []
    for u, v in uv:
        z = _median_depth_mm(depth_mm, u, v)
        if z is not None:
            zs.append(z)
    if len(zs) < 2:
        return None
    z_arr = np.asarray(zs, dtype=np.float64)
    q25 = float(np.percentile(z_arr, 25))
    keep = (z_arr >= q25 - 15.0) & (z_arr <= q25 + 65.0)
    if int(np.sum(keep)) < 2:
        keep = np.ones_like(z_arr, dtype=bool)
    return float(np.median(z_arr[keep])), c_uv, int(np.sum(keep))


def extract_hand_3d_features(
    detection: dict[str, Any],
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    t_mono: Optional[float] = None,
    pos_filter: Optional[OneEuroFilter] = None,
    open_filter: Optional[OneEuroFilter] = None,
    hand_lock: Optional[SingleHandLock] = None,
    lost_timeout_s: float = 0.35,
    table_z_m: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    if not detection:
        return None
    raw_hands = detection.get("hands")
    if isinstance(raw_hands, list) and len(raw_hands) > 0:
        hand_list = raw_hands
    elif detection.get("detected"):
        hand_list = [detection]
    else:
        return None
    depth_arr = np.asarray(depth_mm)
    h, w = depth_arr.shape[:2]
    K_arr = np.asarray(K, dtype=np.float64)
    T_arr = np.asarray(T_cam2base, dtype=np.float64)
    candidates: list[dict[str, Any]] = []
    for item in hand_list:
        if not isinstance(item, dict):
            continue
        lm = np.asarray(item.get("landmarks_norm"), dtype=np.float64)
        if lm.shape != (21, 3) or not np.all(np.isfinite(lm)):
            continue
        res = _palm_depth_and_centroid(lm, depth_arr)
        if res is None:
            continue
        z_med, c_uv, n_depth = res
        p_raw = backproject_pixels(
            np.asarray([c_uv[1]]), np.asarray([c_uv[0]]), np.asarray([z_med * 1e-3]),
            K_arr, T_arr,
        )[0]
        if table_z_m is not None and float(p_raw[2]) < float(table_z_m) + 0.02:
            continue
        candidates.append({
            "lm": lm,
            "p_raw": p_raw,
            "uv": c_uv,
            "uv_norm": np.mean(lm[list(PALM_IDS), :2], axis=0),
            "depth_m": z_med * 1e-3,
            "n_depth": n_depth,
            "handedness": str(item.get("handedness", "")),
        })
    tt = time.perf_counter() if t_mono is None else float(t_mono)
    if hand_lock is not None:
        chosen = hand_lock.select(candidates, tt, lost_timeout_s=float(lost_timeout_s))
    else:
        chosen = candidates[0] if candidates else None
    if chosen is None:
        return None
    lm = chosen["lm"]
    p_base = chosen["p_raw"]
    c_uv = chosen["uv"]
    ratio = hand_open_ratio_from_landmarks(lm, aspect_h_over_w=float(h) / max(float(w), 1.0))
    if pos_filter is not None:
        p_base = pos_filter.filter(p_base, tt)
    if open_filter is not None:
        ratio = float(open_filter.filter([ratio], tt)[0])
    open_m = float(np.clip(ratio, 0.0, 1.0) * HAND_GRIPPER_MAX_OPEN_M)
    dx = float(lm[17, 0] - lm[5, 0])
    dy = float(lm[17, 1] - lm[5, 1])
    palm_roll_rad = math.atan2(dy, max(abs(dx), 1e-4))
    return {
        "p_hand_base": np.asarray(p_base, dtype=np.float64),
        "grip_open_m": open_m,
        "open_ratio": float(np.clip(ratio, 0.0, 1.0)),
        "palm_roll_rad": float(palm_roll_rad),
        "landmarks_norm": lm.copy(),
        "depth_m": float(chosen["depth_m"]),
        "uv": [float(c_uv[0]), float(c_uv[1])],
        "n_depth": int(chosen["n_depth"]),
        "handedness": str(chosen.get("handedness", "")),
        "num_hands_detected": int(detection.get("num_hands_detected", len(hand_list))),
    }


def rotz_matrix(angle: float) -> np.ndarray:
    c, s = math.cos(float(angle)), math.sin(float(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def camera_goal_from_hand(p_hand_base: Sequence[float], distance_m: float, pitch_deg: float, roll_rad: float = 0.0) -> np.ndarray:
    p = np.asarray(p_hand_base, dtype=np.float64).reshape(3)
    yaw = math.atan2(float(p[1]), float(p[0]))
    pitch = math.radians(float(pitch_deg))
    zc = np.array([math.cos(pitch)*math.cos(yaw), math.cos(pitch)*math.sin(yaw), -math.sin(pitch)], dtype=np.float64)
    zc /= np.linalg.norm(zc)
    xc = np.array([math.sin(yaw), -math.cos(yaw), 0.0], dtype=np.float64)
    if abs(float(roll_rad)) > 1e-12:
        xc = rotz_matrix(0.0) @ xc  # keep shape explicit; actual roll applied below around zc
        cr, sr = math.cos(float(roll_rad)), math.sin(float(roll_rad))
        y0 = np.cross(zc, xc)
        xc = cr * xc + sr * y0
    xc /= max(np.linalg.norm(xc), 1e-12)
    yc = np.cross(zc, xc)
    yc /= max(np.linalg.norm(yc), 1e-12)
    xc = np.cross(yc, zc)
    R = np.column_stack([xc, yc, zc])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p - zc * float(distance_m)
    return T


@dataclass
class ServoTarget:
    state: str
    T_tcp_goal: Optional[np.ndarray] = None
    T_cam_goal: Optional[np.ndarray] = None
    p_hand_base: Optional[np.ndarray] = None
    grip_open_m: float = 0.0
    reason: str = ""
    reacquiring: bool = False
    boundary: str = ""


class EyeInHandTargetMapper:
    """Camera-optical-axis target mapper with CLAMPED/LOST/reacquire safety."""

    def __init__(self, cfg: HandServoConfig, T_hand_eye: np.ndarray, full_cfg: Optional[dict[str, Any]] = None,
                 table_z_fn: Any = None) -> None:
        self.cfg = cfg
        self.T_he = np.asarray(T_hand_eye, dtype=np.float64).reshape(4, 4)
        self.T_comp = hand_eye_compensation_matrix(full_cfg or {})
        self.table_z_fn = table_z_fn or (lambda x, y: 0.0)
        gcfg = ((full_cfg or {}).get("grasp_pipeline") or {}).get("grasp") or {}
        self.fingertip_beyond_tcp_m = float(gcfg.get("fingertip_beyond_tcp_m", 0.0) or 0.0)
        att_fht = (gcfg.get("attitude_select") or {}).get("finger_half_thickness_m")
        ik_fht = (gcfg.get("ik_candidates") or {}).get("finger_half_thickness_m")
        self.finger_half_thickness_m = float(
            att_fht if att_fht is not None else (ik_fht if ik_fht is not None else 0.008)
        )
        self.state = "PAUSED"
        self.last_seen_t: Optional[float] = None
        self.last_safe_T_tcp: Optional[np.ndarray] = None
        self.last_safe_T_cam: Optional[np.ndarray] = None
        self.last_target_p: Optional[np.ndarray] = None
        self.reacq: list[tuple[float, np.ndarray]] = []
        self._reacquire_once = False
        self._reacquire_until = -1.0
        self._jump_streak = 0
        self._settled = False
        self._still_frames = 0
        self._settle_anchor: Optional[np.ndarray] = None
        self.boundary = ""

    def update_cfg(self, cfg: HandServoConfig) -> None:
        self.cfg = cfg
        self.last_target_p = None
        self._jump_streak = 0
        self._settled = False
        self._still_frames = 0
        self._settle_anchor = None

    def pause(self, *, allow_from_estop: bool = False) -> None:
        if self.state != "ESTOP" or allow_from_estop:
            self.state = "PAUSED"
            self._jump_streak = 0
            self._settled = False
            self._still_frames = 0
            self._settle_anchor = None

    def resume(self, *, allow_from_estop: bool = False) -> None:
        if self.state == "PAUSED" or (allow_from_estop and self.state == "ESTOP"):
            self.state = "LOST"
            self.reacq.clear()
            self._reacquire_until = -1.0
            self.last_target_p = None
            self._jump_streak = 0
            self._settled = False
            self._still_frames = 0
            self._settle_anchor = None

    def estop(self) -> None:
        self.state = "ESTOP"
        self._settled = False
        self._still_frames = 0
        self._settle_anchor = None

    def _effective_roll(self, roll_rad: float) -> float:
        if not self.cfg.enable_roll_follow:
            return 0.0
        mr = math.radians(float(self.cfg.max_roll_deg))
        return float(np.clip(float(roll_rad), -mr, mr))

    def _features_to_pose(
        self, p_hand: np.ndarray, roll_rad: float = 0.0, *, pitch_deg: Optional[float] = None
    ) -> tuple[np.ndarray, np.ndarray, float]:
        dist = float(self.cfg.cam_keep_distance_m)
        pdeg = float(self.cfg.look_pitch_deg if pitch_deg is None else pitch_deg)
        eroll = self._effective_roll(roll_rad)
        T_cam = camera_goal_from_hand(p_hand, dist, pdeg, eroll)
        T_tcp = np.linalg.inv(self.T_comp) @ T_cam @ np.linalg.inv(self.T_he)
        short = float(self.cfg.min_tip_hand_dist_m) - float(np.linalg.norm(T_tcp[:3, 3] - p_hand))
        for _ in range(10):
            if short <= 0.0:
                break
            dist += short + 0.006
            T_cam = camera_goal_from_hand(p_hand, dist, pdeg, eroll)
            T_tcp = np.linalg.inv(self.T_comp) @ T_cam @ np.linalg.inv(self.T_he)
            short = float(self.cfg.min_tip_hand_dist_m) - float(np.linalg.norm(T_tcp[:3, 3] - p_hand))
        return T_cam, T_tcp, dist

    def _project_pose_to_workspace(
        self, p_hand: np.ndarray, T_cam: np.ndarray, T_tcp: np.ndarray,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], list[str]]:
        """Softly project TCP target onto the collision-safe workspace cylinder instead of freezing all axes."""
        c = self.cfg
        p = np.asarray(p_hand, dtype=np.float64).reshape(3)
        if math.hypot(float(p[0]), float(p[1])) < float(c.workspace_r_min_m):
            return None, None, ["r_min"]
        pt = T_tcp[:3, 3].copy()
        R = T_tcp[:3, :3]
        drop = max(
            float(fingertip_floor_drop_m(
                R,
                fingertip_beyond_tcp_m=self.fingertip_beyond_tcp_m,
                finger_half_thickness_m=self.finger_half_thickness_m,
            )),
            float(palm_housing_floor_drop_m(R)),
        )
        yaw = math.atan2(float(p[1]), float(p[0]))
        r_signed = float(pt[0] * math.cos(yaw) + pt[1] * math.sin(yaw))
        r_clamped = float(np.clip(r_signed, float(c.workspace_r_min_m), float(c.workspace_r_max_m)))
        # Compute local table height under clamped radial point
        xy_c = (r_clamped * math.cos(yaw), r_clamped * math.sin(yaw))
        tz = float(self.table_z_fn(xy_c[0], xy_c[1]))
        z_floor_tcp = tz + drop + float(c.floor_extra_margin_m)
        cam_dz = float((R @ self.T_he[:3, 3])[2])
        z_floor_cam = tz + float(c.camera_min_z_m) - cam_dz
        z_lo = max(z_floor_tcp, z_floor_cam)
        z_hi = float(c.workspace_z_max_m)
        if z_lo > z_hi:
            return None, None, ["z_floor"]
        z_clamped = float(np.clip(float(pt[2]), z_lo, z_hi))
        pt_new = np.array([xy_c[0], xy_c[1], z_clamped], dtype=np.float64)
        # Keep fingertip safety bubble: if projected TCP came too close to hand, lean back/up politely.
        if float(np.linalg.norm(pt_new - p)) < float(c.min_tip_hand_dist_m):
            r_try = float(c.workspace_r_min_m)
            z_try = float(np.clip(max(z_clamped, float(p[2]) + 0.14), z_lo, z_hi))
            pt_try = np.array([r_try * math.cos(yaw), r_try * math.sin(yaw), z_try], dtype=np.float64)
            if float(np.linalg.norm(pt_try - p)) >= float(c.min_tip_hand_dist_m):
                pt_new = pt_try
            else:
                return None, None, ["too_close"]
        T_tcp_out = np.asarray(T_tcp, dtype=np.float64).copy()
        T_tcp_out[:3, 3] = pt_new
        T_cam_out = self.T_comp @ T_tcp_out @ self.T_he
        return T_cam_out, T_tcp_out, []

    def candidate_poses_for_hand(self, p_hand: np.ndarray, roll_rad: float = 0.0) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Yield valid (T_cam, T_tcp, pitch_deg) candidates around look_pitch_deg."""
        p = np.asarray(p_hand, dtype=np.float64).reshape(3)
        base_pitch = float(self.cfg.look_pitch_deg)
        seen: set[int] = set()
        out: list[tuple[np.ndarray, np.ndarray, float]] = []
        for off in (0.0, 8.0, -8.0, 16.0, -16.0):
            pdeg = float(np.clip(base_pitch + off, 20.0, 62.0))
            key = int(round(pdeg * 10.0))
            if key in seen:
                continue
            seen.add(key)
            T_cam, T_tcp, _ = self._features_to_pose(p, roll_rad, pitch_deg=pdeg)
            T_cam_p, T_tcp_p, bad = self._project_pose_to_workspace(p, T_cam, T_tcp)
            if not bad and T_cam_p is not None and T_tcp_p is not None:
                out.append((T_cam_p, T_tcp_p, pdeg))
        return out

    def _violations(self, T_cam: np.ndarray, T_tcp: np.ndarray, margin: float = 0.0) -> list[str]:
        c = self.cfg
        p = T_tcp[:3, 3]
        r = float(math.hypot(p[0], p[1]))
        out = []
        if r < c.workspace_r_min_m + margin:
            out.append("r_min")
        if r > c.workspace_r_max_m - margin:
            out.append("r_max")
        if p[2] > c.workspace_z_max_m - margin:
            out.append("z_max")
        R = T_tcp[:3, :3]
        drop = max(
            float(fingertip_floor_drop_m(
                R,
                fingertip_beyond_tcp_m=self.fingertip_beyond_tcp_m,
                finger_half_thickness_m=self.finger_half_thickness_m,
            )),
            float(palm_housing_floor_drop_m(R)),
        )
        z_floor = float(self.table_z_fn(float(p[0]), float(p[1]))) + drop + float(c.floor_extra_margin_m)
        if p[2] < z_floor + margin:
            out.append("z_floor")
        camz = float(T_cam[2, 3])
        cam_floor = float(self.table_z_fn(float(T_cam[0, 3]), float(T_cam[1, 3]))) + float(c.camera_min_z_m)
        if camz < cam_floor + margin:
            out.append("camera_floor")
        return out

    def update(self, *, now: float, detected: bool, p_hand_base: Optional[np.ndarray] = None,
               grip_open_m: float = 0.0, q_current: Optional[np.ndarray] = None,
               T_tcp_current: Optional[np.ndarray] = None, roll_rad: float = 0.0) -> ServoTarget:
        now = float(now)
        if self.state == "ESTOP":
            return ServoTarget("ESTOP", reason="estop")
        if self.state == "PAUSED":
            return ServoTarget("PAUSED", reason="paused")
        if detected and p_hand_base is not None:
            p = np.asarray(p_hand_base, dtype=np.float64).reshape(3)
            tz_here = float(self.table_z_fn(float(p[0]), float(p[1]))) if np.all(np.isfinite(p)) else 0.0
            sane = bool(
                np.all(np.isfinite(p))
                and math.hypot(float(p[0]), float(p[1])) <= 0.95
                and float(p[2]) >= tz_here - 0.05
            )
            if sane:
                self.last_seen_t = now
                if self.state == "LOST" or (not self.reacq and self.state not in ("TRACKING", "CLAMPED")):
                    if self.reacq and float(np.linalg.norm(p - self.reacq[-1][1])) >= float(self.cfg.reacquire_stable_m):
                        self.reacq.clear()
                    self.reacq.append((now, p.copy()))
                    need = int(self.cfg.reacquire_frames)
                    if len(self.reacq) > need:
                        self.reacq.pop(0)
                    if len(self.reacq) >= need:
                        diffs = [float(np.linalg.norm(self.reacq[i+1][1] - self.reacq[i][1])) for i in range(len(self.reacq)-1)]
                        if need == 1 or (diffs and max(diffs) < float(self.cfg.reacquire_stable_m)):
                            self.state = "TRACKING"
                            self._reacquire_once = True
                            self._reacquire_until = now + float(self.cfg.reacquire_ramp_s)
                            self.reacq.clear()
                    if self.state != "TRACKING":
                        return ServoTarget("LOST", reason="reacquiring", grip_open_m=float(grip_open_m))
                elif self.state == "TRACKING":
                    self.reacq.clear()
                if self.last_target_p is not None:
                    jump = float(np.linalg.norm(p - self.last_target_p))
                    if jump > float(self.cfg.max_target_jump_m):
                        self._jump_streak += 1
                        if self._jump_streak == 1 and self.last_safe_T_tcp is not None:
                            # Hold steady for 1 depth-outlier frame instead of kicking to LOST.
                            return ServoTarget(
                                self.state, self.last_safe_T_tcp, self.last_safe_T_cam, self.last_target_p,
                                float(grip_open_m), "jump_glitch", False, self.boundary,
                            )
                        self._jump_streak = 0
                    else:
                        self._jump_streak = 0
                else:
                    self._jump_streak = 0
                reacquiring = bool(self._reacquire_once or (now <= self._reacquire_until))
                if (
                    self.state == "TRACKING"
                    and self.last_target_p is not None
                    and self.last_safe_T_tcp is not None
                    and self.last_safe_T_cam is not None
                ):
                    dist_p = float(np.linalg.norm(p - self.last_target_p))
                    wake_r = max(float(self.cfg.deadzone_pos_m) * 2.5, 0.015)
                    settle_r = max(float(self.cfg.deadzone_pos_m) * 1.5, 0.010)
                    if self._settled:
                        if dist_p < wake_r:
                            self._reacquire_once = False
                            return ServoTarget(
                                "TRACKING", self.last_safe_T_tcp, self.last_safe_T_cam, p,
                                float(grip_open_m), "deadzone", reacquiring, "",
                            )
                        self._settled = False
                        self._still_frames = 0
                        self._settle_anchor = p.copy()
                    else:
                        if self._settle_anchor is None or float(np.linalg.norm(p - self._settle_anchor)) >= settle_r:
                            self._settle_anchor = p.copy()
                            self._still_frames = 0
                        else:
                            self._still_frames += 1
                            if self._still_frames >= 8:
                                self._settled = True
                        if dist_p < float(self.cfg.deadzone_pos_m) or self._settled:
                            self._reacquire_once = False
                            return ServoTarget(
                                "TRACKING", self.last_safe_T_tcp, self.last_safe_T_cam, p,
                                float(grip_open_m), "deadzone", reacquiring, "",
                            )
                T_cam_raw, T_tcp_raw, _dist = self._features_to_pose(p, roll_rad)
                T_cam, T_tcp, bad = self._project_pose_to_workspace(p, T_cam_raw, T_tcp_raw)
                if bad or T_cam is None or T_tcp is None:
                    if self.state != "CLAMPED":
                        self.state = "CLAMPED"
                    self.boundary = "+".join(bad or ["too_close"])
                    return ServoTarget("CLAMPED", self.last_safe_T_tcp, self.last_safe_T_cam, p,
                                       float(grip_open_m), "boundary", False, self.boundary)
                self.state = "TRACKING"
                self.boundary = ""
                self.last_safe_T_tcp = T_tcp.copy()
                self.last_safe_T_cam = T_cam.copy()
                self.last_target_p = p.copy()
                self._reacquire_once = False
                return ServoTarget("TRACKING", T_tcp, T_cam, p, float(grip_open_m), "", reacquiring, "")
        if self.last_seen_t is None or now - self.last_seen_t > float(self.cfg.lost_timeout_s):
            self.state = "LOST"
            self.reacq.clear()
            self.last_target_p = None
            self._jump_streak = 0
            self._settled = False
            self._still_frames = 0
            self._settle_anchor = None
            return ServoTarget("LOST", self.last_safe_T_tcp, self.last_safe_T_cam, reason="lost_timeout",
                               grip_open_m=float(grip_open_m))
        st = self.state if self.state in ("TRACKING", "CLAMPED") else "LOST"
        return ServoTarget(st, self.last_safe_T_tcp, self.last_safe_T_cam, self.last_target_p,
                           float(grip_open_m), "no_detection", False, self.boundary)


def apply_j1_deadzone(q_goal: np.ndarray, q_current: np.ndarray, cfg: HandServoConfig) -> np.ndarray:
    qg = np.asarray(q_goal, dtype=np.float64).copy()
    qc = np.asarray(q_current, dtype=np.float64).reshape(-1)
    if qg.shape[0] >= 1 and qc.shape[0] >= 1 and abs(float(qg[0] - qc[0])) < math.radians(float(cfg.j1_deadzone_deg)):
        qg[0] = qc[0]
    return qg


def _quintic_coeffs(q0: float, qd0: float, qdd0: float, q1: float, T: float) -> np.ndarray:
    a0, a1, a2 = float(q0), float(qd0), 0.5*float(qdd0)
    T2, T3, T4, T5 = T*T, T**3, T**4, T**5
    b0 = float(q1) - (a0 + a1*T + a2*T2)
    b1 = -a1 - 2.0*a2*T
    b2 = -2.0*a2
    M = np.array([[T3, T4, T5], [3*T2, 4*T3, 5*T4], [6*T, 12*T2, 20*T3]], dtype=np.float64)
    a345 = np.linalg.solve(M, np.array([b0, b1, b2], dtype=np.float64))
    return np.array([a0, a1, a2, a345[0], a345[1], a345[2]], dtype=np.float64)


def plan_hand_servo_quintic_chunk(
    q0: Sequence[float], qd0: Sequence[float], qdd0: Sequence[float], q_goal: Sequence[float],
    *,
    dt: float = 0.01,
    max_joint_vel: Optional[Sequence[float]] = None,
    max_joint_acc: float = 4.0,
    max_joint_acc_vec: Optional[Sequence[float]] = None,
    max_tcp_vel_m_s: float = 0.25,
    fk_fn: Any = None,
    min_duration_s: float = 0.12,
    horizon_s: float = 0.30,
    vel_scale: float = 1.0,
    j1_min_active_vel_rad_s: float = 0.0,
    joint_lo: Optional[Sequence[float]] = None,
    joint_hi: Optional[Sequence[float]] = None,
    allow_cruise_init: bool = False,
) -> dict[str, Any]:
    q0a = np.asarray(q0, dtype=np.float64).reshape(-1)
    qda = np.asarray(qd0, dtype=np.float64).reshape(-1)
    qdda = np.asarray(qdd0, dtype=np.float64).reshape(-1)
    q1a = np.asarray(q_goal, dtype=np.float64).reshape(-1)
    n = q0a.shape[0]
    if not (qda.shape[0] == qdda.shape[0] == q1a.shape[0] == n) or not np.all(np.isfinite(np.concatenate([q0a, qda, qdda, q1a]))):
        raise ValueError("quintic chunk inputs must be finite equal-length vectors")
    vmax = np.asarray(max_joint_vel if max_joint_vel is not None else [0.9] * n, dtype=np.float64).reshape(-1)[:n]
    if vmax.shape[0] != n or np.any(vmax <= 0):
        raise ValueError("max_joint_vel must be positive length-n")
    vmax = vmax * float(np.clip(vel_scale, 0.05, 1.0))
    if max_joint_acc_vec is not None:
        acc_caps = np.asarray(max_joint_acc_vec, dtype=np.float64).reshape(-1)[:n]
    else:
        acc_caps = np.full(n, float(max_joint_acc), dtype=np.float64)
    acc_caps = np.maximum(acc_caps, 1e-3)
    dq = q1a - q0a
    dur = float(min_duration_s)
    if allow_cruise_init:
        dur = max(dur, float(np.max(np.abs(dq) / vmax)) if n else dur)
    else:
        dur = max(dur, float(np.max(1.875 * np.abs(dq) / vmax)) if n else dur)
        dur = max(dur, float(np.max(np.sqrt(6.0 * np.abs(dq) / acc_caps))) if n else dur)
    tcp_dist = None
    if fk_fn is not None and max_tcp_vel_m_s > 0.0:
        p0 = np.asarray(fk_fn(q0a), dtype=np.float64)[:3, 3]
        p1 = np.asarray(fk_fn(q1a), dtype=np.float64)[:3, 3]
        tcp_dist = float(np.linalg.norm(p1 - p0))
        tcp_k = 1.0 if allow_cruise_init else 1.875
        dur = max(dur, tcp_k * tcp_dist / float(max_tcp_vel_m_s))
    if not allow_cruise_init:
        dur = max(dur, min(float(horizon_s), 0.10))

    Q = V = A = np.zeros((2, n), dtype=np.float64)
    max_iters = 12 if allow_cruise_init else 8
    for _attempt in range(max_iters):
        nrows = max(2, int(math.ceil(dur / float(dt))) + 1)
        dur_eff = float(nrows - 1) * float(dt)
        ts = np.linspace(0.0, dur_eff, nrows)
        Q = np.zeros((nrows, n), dtype=np.float64)
        V = np.zeros_like(Q)
        A = np.zeros_like(Q)
        # Anti-stick J1 shaping: if J1 would crawl below j1_min_active_vel_rad_s
        # because another axis stretched dur_eff, finish J1 earlier at its own
        # safe speed cap and hold q1a[0] afterward — never shrinking other axes.
        t_j1 = dur_eff
        if (
            n >= 1
            and abs(float(dq[0])) > 1e-6
            and j1_min_active_vel_rad_s > 0.0
            and abs(float(qda[0])) < 0.05
            and abs(float(qdda[0])) < 0.5
        ):
            j1_safe = max(
                float(min_duration_s),
                1.875 * abs(float(dq[0])) / float(vmax[0]),
                math.sqrt(6.0 * abs(float(dq[0])) / float(acc_caps[0])),
            )
            j1_target_dur = 1.875 * abs(float(dq[0])) / float(j1_min_active_vel_rad_s)
            cand_j1 = max(j1_safe, j1_target_dur)
            if cand_j1 < dur_eff - float(dt):
                t_j1 = cand_j1
        for j in range(n):
            tj = t_j1 if j == 0 else dur_eff
            c = _quintic_coeffs(q0a[j], qda[j], qdda[j], q1a[j], tj)
            mask = ts <= tj
            tm = ts[mask]
            Q[mask, j] = c[0] + c[1] * tm + c[2] * tm**2 + c[3] * tm**3 + c[4] * tm**4 + c[5] * tm**5
            V[mask, j] = c[1] + 2.0 * c[2] * tm + 3.0 * c[3] * tm**2 + 4.0 * c[4] * tm**3 + 5.0 * c[5] * tm**4
            A[mask, j] = 2.0 * c[2] + 6.0 * c[3] * tm + 12.0 * c[4] * tm**2 + 20.0 * c[5] * tm**3
            if not np.all(mask):
                Q[~mask, j] = q1a[j]
                V[~mask, j] = 0.0
                A[~mask, j] = 0.0
        Q[-1] = q1a
        V[0] = qda
        V[-1] = 0.0
        A[0] = qdda
        A[-1] = 0.0
        v_ratio = float(np.max(np.abs(V) / vmax[None, :]))
        a_ratio = float(np.max(np.abs(A) / acc_caps[None, :]))
        if (v_ratio <= 1.02 and a_ratio <= 1.15) or dur_eff >= 4.0:
            dur = dur_eff
            break
        grow = max(1.20, v_ratio * 1.05, math.sqrt(max(a_ratio, 1.0)) * 1.05) if allow_cruise_init else max(1.20, v_ratio * 1.05)
        dur = min(4.0, dur_eff * grow)
    else:
        dur = float(Q.shape[0] - 1) * float(dt)

    ok = bool(np.all(np.isfinite(Q)) and np.all(np.isfinite(V)) and np.all(np.isfinite(A)))
    if ok and joint_lo is not None and joint_hi is not None:
        lo_a = np.asarray(joint_lo, dtype=np.float64).reshape(-1)[:n]
        hi_a = np.asarray(joint_hi, dtype=np.float64).reshape(-1)[:n]
        if lo_a.shape[0] == n and hi_a.shape[0] == n:
            ok = bool(np.all(Q >= lo_a[None, :] - 1e-6) and np.all(Q <= hi_a[None, :] + 1e-6))
    return {"ok": ok, "Q": Q, "V": V, "A": A, "dt": float(dt), "duration_s": float(dur), "tcp_dist_m": tcp_dist}


def plan_teleop_cruise_brake_chunk(
    q0: Sequence[float],
    qd0: Sequence[float],
    qdd0: Sequence[float],
    q_goal: Sequence[float],
    *,
    qd_goal: Optional[Sequence[float]] = None,
    dt: float = 0.01,
    max_joint_vel: Optional[Sequence[float]] = None,
    max_joint_acc: float = 5.5,
    max_joint_acc_vec: Optional[Sequence[float]] = None,
    max_tcp_vel_m_s: float = 0.0,
    fk_fn: Any = None,
    vel_scale: float = 1.0,
    cruise_s: float = 0.03,
    look_s: float = 0.04,
    joint_lo: Optional[Sequence[float]] = None,
    joint_hi: Optional[Sequence[float]] = None,
) -> dict[str, Any]:
    """Two-stage C2 quintic teleop chunk: short live cruise + verified brake tail.

    Stage A (``cruise_s``, default 30 ms) tracks ``(q_goal, qd_goal)`` smoothly
    without braking to zero every 20 ms tick, while Stage B (~120..250 ms)
    appends a full C2 deceleration tail to ``V[-1] = 0, A[-1] = 0`` so any
    disconnect, freeze, or wall encounter decelerates safely along a
    pre-validated path.
    """
    q0a = np.asarray(q0, dtype=np.float64).reshape(-1)
    qda = np.asarray(qd0, dtype=np.float64).reshape(-1)
    qdda = np.asarray(qdd0, dtype=np.float64).reshape(-1)
    q1a = np.asarray(q_goal, dtype=np.float64).reshape(-1)
    n = q0a.shape[0]
    if not (qda.shape[0] == qdda.shape[0] == q1a.shape[0] == n) or not np.all(
        np.isfinite(np.concatenate([q0a, qda, qdda, q1a]))
    ):
        raise ValueError("teleop cruise-brake inputs must be finite equal-length vectors")
    vmax = np.asarray(max_joint_vel if max_joint_vel is not None else [1.5] * n, dtype=np.float64).reshape(-1)[:n]
    if vmax.shape[0] != n or np.any(vmax <= 0.0):
        raise ValueError("max_joint_vel must be positive length-n")
    vmax = vmax * float(np.clip(vel_scale, 0.05, 1.0))
    if max_joint_acc_vec is not None:
        amax = np.asarray(max_joint_acc_vec, dtype=np.float64).reshape(-1)[:n]
    else:
        amax = np.full(n, float(max_joint_acc), dtype=np.float64)
    amax = np.maximum(amax, 1e-3)

    lo_a = None if joint_lo is None else np.asarray(joint_lo, dtype=np.float64).reshape(-1)[:n]
    hi_a = None if joint_hi is None else np.asarray(joint_hi, dtype=np.float64).reshape(-1)[:n]

    dt_f = max(0.002, float(dt))
    dq = q1a - q0a
    if qd_goal is not None:
        v_ff = np.clip(0.70 * np.asarray(qd_goal, dtype=np.float64).reshape(-1)[:n], -vmax, vmax)
    else:
        v_ff = np.zeros(n, dtype=np.float64)

    a_brake = 0.65 * amax
    v_brake_env = np.sqrt(2.0 * a_brake * np.abs(dq))
    v_catch = np.sign(dq) * np.minimum(np.abs(dq) / max(float(look_s), dt_f), v_brake_env)
    # Taper velocity feedforward inside braking range so the trajectory stops
    # cleanly at q_goal without overshooting or penetrating virtual walls.
    v_des = np.clip(v_ff + v_catch, -vmax, vmax)
    v_cap = np.minimum(vmax, v_brake_env)
    v_des = np.where((v_des * dq) >= 0.0, np.sign(dq) * np.minimum(np.abs(v_des), v_cap), v_catch)

    def _eval_quintic(c: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qq = c[0] + c[1] * ts + c[2] * ts**2 + c[3] * ts**3 + c[4] * ts**4 + c[5] * ts**5
        vv = c[1] + 2.0 * c[2] * ts + 3.0 * c[3] * ts**2 + 4.0 * c[4] * ts**3 + 5.0 * c[5] * ts**4
        aa = 2.0 * c[2] + 6.0 * c[3] * ts + 12.0 * c[4] * ts**2 + 20.0 * c[5] * ts**3
        return qq, vv, aa

    tcp_dist = None
    tA_target = max(float(cruise_s), dt_f)
    QA = np.zeros((2, n), dtype=np.float64)
    VA = np.zeros_like(QA)
    AA = np.zeros_like(QA)
    q_mid = q0a.copy()
    v_mid = np.zeros(n, dtype=np.float64)

    # Stage A uses the exact analytic acceleration envelope of the degenerate
    # quintic.  This replaces the former linear 0.90*amax*tA rule, which missed
    # both the 1.5x quintic peak factor and nonzero incoming acceleration.
    for _attempt_a in range(8):
        nA = max(2, int(round(tA_target / dt_f)) + 1)
        tA = float(nA - 1) * dt_f
        a_lim = 0.98 * amax
        a_eff = np.maximum(a_lim, np.abs(qdda) + 1e-9)
        c_hi = (2.0 * a_eff - qdda + 2.0 * np.sqrt(a_eff * np.maximum(a_eff - qdda, 0.0))) / 6.0
        c_lo = -(2.0 * a_eff + qdda + 2.0 * np.sqrt(a_eff * np.maximum(a_eff + qdda, 0.0))) / 6.0
        v_lo_a = qda + (0.5 * qdda + c_lo) * tA
        v_hi_a = qda + (0.5 * qdda + c_hi) * tA
        v_mid = np.clip(v_des, v_lo_a, v_hi_a)
        v_mid = np.clip(v_mid, -vmax, vmax)
        q_mid = q0a + 0.5 * (qda + v_mid) * tA + (1.0 / 12.0) * qdda * (tA * tA)

        tcp_dist = None
        if fk_fn is not None and float(max_tcp_vel_m_s) > 0.0:
            p0 = np.asarray(fk_fn(q0a), dtype=np.float64)[:3, 3]
            pm = np.asarray(fk_fn(q_mid), dtype=np.float64)[:3, 3]
            tcp_dist = float(np.linalg.norm(pm - p0))
            tcp_vel = tcp_dist / max(tA, 1e-6)
            if tcp_vel > float(max_tcp_vel_m_s) * 1.05:
                sc = float(max_tcp_vel_m_s) / tcp_vel
                v_mid = np.clip(qda + sc * (v_mid - qda), v_lo_a, v_hi_a)
                v_mid = np.clip(v_mid, -vmax, vmax)
                q_mid = q0a + 0.5 * (qda + v_mid) * tA + (1.0 / 12.0) * qdda * (tA * tA)
        if lo_a is not None and hi_a is not None:
            q_mid = np.clip(q_mid, lo_a + 1e-4, hi_a - 1e-4)

        same_a = ((q1a - q0a) * (q_mid - q0a)) > 0.0
        over_a = same_a & (np.abs(q_mid - q0a) > np.abs(dq))
        tsA = np.linspace(0.0, tA, nA)
        QA = np.zeros((nA, n), dtype=np.float64)
        VA = np.zeros_like(QA)
        AA = np.zeros_like(QA)
        T2, T3, T4, T5 = tA * tA, tA ** 3, tA ** 4, tA ** 5
        M = np.array([[T3, T4, T5], [3.0 * T2, 4.0 * T3, 5.0 * T4], [6.0 * tA, 12.0 * T2, 20.0 * T3]], dtype=np.float64)
        for j in range(n):
            adopt_goal_stop = False
            if bool(over_a[j]):
                c_try = _quintic_coeffs(float(q0a[j]), float(qda[j]), float(qdda[j]), float(q1a[j]), tA)
                _qt, vt, at = _eval_quintic(c_try, tsA)
                if (
                    np.all(np.isfinite(at))
                    and np.all(np.isfinite(vt))
                    and float(np.max(np.abs(at))) <= 1.02 * float(amax[j])
                    and float(np.max(np.abs(vt))) <= 1.05 * float(vmax[j])
                ):
                    adopt_goal_stop = True
            if adopt_goal_stop:
                q_mid[j] = q1a[j]
                v_mid[j] = 0.0
                QA[:, j], VA[:, j], AA[:, j] = _eval_quintic(c_try, tsA)
                continue
            a0, a1, a2 = float(q0a[j]), float(qda[j]), 0.5 * float(qdda[j])
            b0 = float(q_mid[j]) - (a0 + a1 * tA + a2 * T2)
            b1 = float(v_mid[j]) - (a1 + 2.0 * a2 * tA)
            b2 = -2.0 * a2
            a3, a4, a5 = np.linalg.solve(M, np.array([b0, b1, b2], dtype=np.float64))
            cA = np.array([a0, a1, a2, a3, a4, a5], dtype=np.float64)
            QA[:, j], VA[:, j], AA[:, j] = _eval_quintic(cA, tsA)

        vrA = float(np.max(np.abs(VA) / vmax[None, :])) if n else 0.0
        arA = float(np.max(np.abs(AA) / amax[None, :])) if n else 0.0
        if (arA <= 1.05 and vrA <= 1.08) or tA >= 0.16:
            break
        grow_cands = [1.25]
        if math.isfinite(arA):
            grow_cands.append(math.sqrt(max(arA, 1.0)) * 1.05)
        if math.isfinite(vrA):
            grow_cands.append(vrA * 1.05)
        tA_target = min(0.16, tA * max(grow_cands))

    def _bounded_q_stop(t_b: float, ts_b: np.ndarray) -> np.ndarray:
        qs_raw = q_mid + 0.5 * v_mid * t_b
        qs = qs_raw.copy()
        if lo_a is not None and hi_a is not None:
            qs = np.clip(qs, lo_a + 1e-4, hi_a - 1e-4)
        rem = q1a - q_mid
        same_b = (rem * (qs_raw - q_mid)) >= 0.0
        over_b = same_b & (np.abs(qs_raw - q_mid) > np.abs(rem))
        for j in range(n):
            if not bool(over_b[j]):
                continue
            c_try = _quintic_coeffs(float(q_mid[j]), float(v_mid[j]), 0.0, float(q1a[j]), float(t_b))
            _qb, vb, ab = _eval_quintic(c_try, ts_b)
            if (
                np.all(np.isfinite(ab))
                and np.all(np.isfinite(vb))
                and float(np.max(np.abs(ab))) <= 1.02 * float(amax[j])
                and float(np.max(np.abs(vb))) <= 1.05 * float(vmax[j])
            ):
                qs[j] = q1a[j]
        return qs

    t_brake = max(0.12, float(np.max(1.875 * np.abs(v_mid) / amax)) if n else 0.12)
    QB = np.zeros((2, n), dtype=np.float64)
    VB = np.zeros_like(QB)
    AB = np.zeros_like(QB)
    q_stop = q_mid.copy()
    for _attempt_b in range(10):
        nB = max(2, int(math.ceil(t_brake / dt_f)) + 1)
        tB = float(nB - 1) * dt_f
        tsB = np.linspace(0.0, tB, nB)
        q_stop = _bounded_q_stop(tB, tsB)
        QB = np.zeros((nB, n), dtype=np.float64)
        VB = np.zeros_like(QB)
        AB = np.zeros_like(QB)
        for j in range(n):
            c = _quintic_coeffs(float(q_mid[j]), float(v_mid[j]), 0.0, float(q_stop[j]), tB)
            QB[:, j], VB[:, j], AB[:, j] = _eval_quintic(c, tsB)
        vr = float(np.max(np.abs(VB) / vmax[None, :])) if n else 0.0
        ar = float(np.max(np.abs(AB) / amax[None, :])) if n else 0.0
        if (vr <= 1.08 and ar <= 1.05) or tB >= 1.5:
            break
        grow_cands_b = [1.20]
        if math.isfinite(vr):
            grow_cands_b.append(vr * 1.05)
        if math.isfinite(ar):
            grow_cands_b.append(math.sqrt(max(ar, 1.0)) * 1.05)
        t_brake = min(1.5, tB * max(grow_cands_b))

    Q = np.vstack([QA, QB[1:]])
    V = np.vstack([VA, VB[1:]])
    A = np.vstack([AA, AB[1:]])
    Q[-1] = q_stop
    V[0] = qda
    V[-1] = 0.0
    A[0] = qdda
    A[-1] = 0.0
    acc_ratio_max = float(np.max(np.abs(A) / amax[None, :])) if n else 0.0
    vel_ratio_max = float(np.max(np.abs(V) / vmax[None, :])) if n else 0.0
    ok = bool(np.all(np.isfinite(Q)) and np.all(np.isfinite(V)) and np.all(np.isfinite(A)))
    if ok and lo_a is not None and hi_a is not None:
        ok = bool(np.all(Q >= lo_a[None, :] - 1e-6) and np.all(Q <= hi_a[None, :] + 1e-6))
    dur_total = float(Q.shape[0] - 1) * dt_f
    return {
        "ok": ok,
        "Q": Q,
        "V": V,
        "A": A,
        "dt": dt_f,
        "duration_s": dur_total,
        "stage_a_duration_s": float(tA),
        "tcp_dist_m": tcp_dist,
        "acc_ratio_max": acc_ratio_max,
        "vel_ratio_max": vel_ratio_max,
    }
