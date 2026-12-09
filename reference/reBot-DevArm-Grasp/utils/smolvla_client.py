"""L3 SmolVLA loopback client, contract gates and temporal action ensemble.

This module deliberately depends only on stdlib + NumPy + cv2 plus the L2
image preprocessing owner.  It must never import torch/transformers/lerobot:
those live in the isolated rebot-vla microservice process.
"""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import http.client
import json
import math
import socket
import threading
import time
from typing import Any, Optional, Sequence
from urllib.parse import urlparse
import urllib.error
import urllib.request

import cv2
import numpy as np

try:
    from .dataset_recorder import preprocess_vla_image
except ImportError:  # pragma: no cover
    from dataset_recorder import preprocess_vla_image

ACTION_SEMANTICS = "next_grid_q_cmd_at_t_plus_1_over_fps"


def _num(raw: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    v = raw.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"smolvla_hybrid.{key} must be finite in [{lo}, {hi}], got {v!r}")
    out = float(v)
    if not lo <= out <= hi:
        raise ValueError(f"smolvla_hybrid.{key} must be finite in [{lo}, {hi}], got {v!r}")
    return out


def _positive_int_pair(raw: Any, key: str) -> tuple[int, int]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"smolvla_hybrid.{key} must be [width,height]")
    try:
        w, h = int(raw[0]), int(raw[1])
    except Exception as exc:
        raise ValueError(f"smolvla_hybrid.{key} must be integers") from exc
    if isinstance(raw[0], bool) or isinstance(raw[1], bool) or w <= 0 or h <= 0:
        raise ValueError(f"smolvla_hybrid.{key} must be positive integers")
    return (w, h)


def _roi(raw: Any, key: str) -> Optional[tuple[float, float, float, float]]:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"smolvla_hybrid.{key} must be null or [x0,y0,x1,y1]")
    vals = tuple(float(v) for v in raw)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"smolvla_hybrid.{key} must be finite")
    x0, y0, x1, y1 = vals
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"smolvla_hybrid.{key} outside normalized unit box")
    return vals


@dataclasses.dataclass(frozen=True)
class SmolVlaHybridConfig:
    enabled: bool = False
    episode_scope: str = "handoff_grasp"
    gripper_mode: str = "impedance"
    action_mode: str = "abs_joint"
    server_url: str = "http://127.0.0.1:8778"
    timeout_s: float = 0.60
    control_hz: float = 30.0
    horizon_steps: int = 8
    replan_steps: int = 4
    ensemble_decay_m: float = 0.35
    vel_scale: float = 0.45
    step_vel_tol_factor: float = 1.15
    max_step_grip_rad: float = 0.35
    max_consecutive_rejects: int = 3
    handoff_height_m: float = 0.12
    retreat_obs_dist_m: float = 0.30
    max_retries: int = 2
    slip_drop_rad_cap: float = 0.25
    slip_rel_ratio: float = 0.60
    slip_min_rad: float = 0.06
    empty_grasp_margin_rad: float = 0.12
    thermal_mos_warn_c: float = 60.0
    thermal_mos_critical_c: float = 72.0
    thermal_fallback_warn_s: float = 20.0
    thermal_fallback_critical_s: float = 45.0
    freeze_max_repeat_frames: int = 6
    freeze_max_ts_stall_s: float = 0.35
    border_stale_mode: str = "warn_only"
    border_stale_threshold: float = 18.0
    vision_monitor_hz: float = 0.0
    vision_timeout_s: float = 0.20
    wrist_size: tuple[int, int] = (320, 240)
    wrist_crop_mode: str = "center"
    wrist_roi: Optional[tuple[float, float, float, float]] = None
    global_size: tuple[int, int] = (320, 240)
    global_crop_mode: str = "roi"
    global_roi: Optional[tuple[float, float, float, float]] = (0.15, 0.20, 0.85, 0.90)
    table_z_m: float = 0.0
    floor_extra_margin_m: float = 0.04
    camera_min_z_m: float = 0.08
    max_tilt_deg: float = 75.0
    joint_margin_deg: float = 5.0
    self_collision_check_hz: float = 10.0
    enable_3d_shield: bool = False
    corridor_unknown_policy: str = "allow_target_halo_shadow"
    corridor_voxel_size_m: float = 0.015
    corridor_max_occ_voxels: int = 0
    corridor_max_unknown_voxels: int = 0
    corridor_target_halo_radius_m: float = 0.06
    target_exempt_pad_m: float = 0.015
    target_exempt_box_m: tuple[float, float, float] = (0.09, 0.09, 0.12)

    @property
    def wrist_preprocess(self) -> dict[str, Any]:
        return {"size": list(self.wrist_size), "crop_mode": self.wrist_crop_mode,
                "roi_norm": None if self.wrist_roi is None else list(self.wrist_roi)}

    @property
    def global_preprocess(self) -> dict[str, Any]:
        return {"size": list(self.global_size), "crop_mode": self.global_crop_mode,
                "roi_norm": None if self.global_roi is None else list(self.global_roi)}


def parse_smolvla_hybrid_config(raw: Optional[dict[str, Any]]) -> SmolVlaHybridConfig:
    r = dict(raw or {})
    if not isinstance(r, dict):
        raise ValueError(f"smolvla_hybrid must be a mapping, got {type(raw).__name__}")
    enabled = r.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"smolvla_hybrid.enabled must be bool, got {enabled!r}")
    scope = str(r.get("episode_scope", "handoff_grasp"))
    if scope not in ("handoff_grasp", "full_episode"):
        raise ValueError(f"smolvla_hybrid.episode_scope invalid: {scope!r}")
    gripper_mode = str(r.get("gripper_mode", "impedance"))
    if gripper_mode not in ("impedance", "binary_grasp"):
        raise ValueError(f"smolvla_hybrid.gripper_mode invalid: {gripper_mode!r}")
    action_mode = str(r.get("action_mode", "abs_joint"))
    if action_mode not in ("abs_joint", "delta_joint"):
        raise ValueError(f"smolvla_hybrid.action_mode invalid: {action_mode!r}")
    url = str(r.get("server_url", "http://127.0.0.1:8778")).strip()
    u = urlparse(url)
    if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost") or u.port is None:
        raise ValueError(f"smolvla_hybrid.server_url must be loopback http://127.0.0.1:<port>, got {url!r}")
    crop_w = str(r.get("wrist_crop_mode", "center"))
    crop_g = str(r.get("global_crop_mode", "roi"))
    if crop_w not in ("roi", "center", "stretch") or crop_g not in ("roi", "center", "stretch"):
        raise ValueError("smolvla_hybrid crop_mode must be roi|center|stretch")
    border_mode = str(r.get("border_stale_mode", "warn_only"))
    if border_mode not in ("off", "warn_only", "enforce"):
        raise ValueError(f"smolvla_hybrid.border_stale_mode invalid: {border_mode!r}")
    horizon = r.get("horizon_steps", 8)
    replan = r.get("replan_steps", 4)
    max_rej = r.get("max_consecutive_rejects", 3)
    retries = r.get("max_retries", 2)
    freeze_frames = r.get("freeze_max_repeat_frames", 6)
    for name, val, lo, hi in (
        ("horizon_steps", horizon, 1, 50), ("replan_steps", replan, 1, 50),
        ("max_consecutive_rejects", max_rej, 1, 20), ("max_retries", retries, 0, 8),
        ("freeze_max_repeat_frames", freeze_frames, 1, 120),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
            raise ValueError(f"smolvla_hybrid.{name} must be int in [{lo},{hi}], got {val!r}")
    if int(replan) > int(horizon):
        raise ValueError("smolvla_hybrid.replan_steps must be <= horizon_steps")
    vmhz = _num(r, "vision_monitor_hz", 0.0, 0.0, 2.0)
    e3s = r.get("enable_3d_shield", False)
    if not isinstance(e3s, bool):
        raise ValueError(f"smolvla_hybrid.enable_3d_shield must be bool, got {e3s!r}")
    cup = str(r.get("corridor_unknown_policy", "allow_target_halo_shadow"))
    if cup not in ("block_all", "allow_target_halo_shadow", "occ_only"):
        raise ValueError(f"smolvla_hybrid.corridor_unknown_policy invalid: {cup!r}")
    cvox = r.get("corridor_voxel_size_m", 0.015)
    if (isinstance(cvox, bool) or not isinstance(cvox, (int, float))
            or not math.isfinite(float(cvox)) or not (0.002 < float(cvox) <= 0.10)):
        raise ValueError(
            f"smolvla_hybrid.corridor_voxel_size_m must be finite in (0.002, 0.10], got {cvox!r}")
    cmo = r.get("corridor_max_occ_voxels", 0)
    cmu = r.get("corridor_max_unknown_voxels", 0)
    for name, val in (("corridor_max_occ_voxels", cmo), ("corridor_max_unknown_voxels", cmu)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"smolvla_hybrid.{name} must be int >= 0, got {val!r}")
    teb_raw = r.get("target_exempt_box_m", [0.09, 0.09, 0.12])
    if not isinstance(teb_raw, (list, tuple)) or len(teb_raw) != 3:
        raise ValueError(f"smolvla_hybrid.target_exempt_box_m must be [sx,sy,sz], got {teb_raw!r}")
    try:
        teb = tuple(float(v) for v in teb_raw)
    except Exception as exc:
        raise ValueError(f"smolvla_hybrid.target_exempt_box_m must be numeric, got {teb_raw!r}") from exc
    if not all(math.isfinite(v) and v > 0.0 for v in teb):
        raise ValueError(f"smolvla_hybrid.target_exempt_box_m must be positive finite, got {teb_raw!r}")
    return SmolVlaHybridConfig(
        enabled=enabled, episode_scope=scope, gripper_mode=gripper_mode, action_mode=action_mode,
        server_url=url.rstrip("/"), timeout_s=_num(r, "timeout_s", 0.60, 0.05, 3.0),
        control_hz=_num(r, "control_hz", 30.0, 5.0, 60.0),
        horizon_steps=int(horizon), replan_steps=int(replan),
        ensemble_decay_m=_num(r, "ensemble_decay_m", 0.35, 0.0, 3.0),
        vel_scale=_num(r, "vel_scale", 0.45, 0.05, 1.0),
        step_vel_tol_factor=_num(r, "step_vel_tol_factor", 1.15, 1.0, 2.0),
        max_step_grip_rad=_num(r, "max_step_grip_rad", 0.35, 0.01, 1.5),
        max_consecutive_rejects=int(max_rej),
        handoff_height_m=_num(r, "handoff_height_m", 0.12, 0.04, 0.30),
        retreat_obs_dist_m=_num(r, "retreat_obs_dist_m", 0.30, 0.15, 0.80),
        max_retries=int(retries),
        slip_drop_rad_cap=_num(r, "slip_drop_rad_cap", 0.25, 0.02, 1.0),
        slip_rel_ratio=_num(r, "slip_rel_ratio", 0.60, 0.10, 1.0),
        slip_min_rad=_num(r, "slip_min_rad", 0.06, 0.0, 0.5),
        empty_grasp_margin_rad=_num(r, "empty_grasp_margin_rad", 0.12, 0.01, 0.8),
        thermal_mos_warn_c=_num(r, "thermal_mos_warn_c", 60.0, 35.0, 100.0),
        thermal_mos_critical_c=_num(r, "thermal_mos_critical_c", 72.0, 45.0, 120.0),
        thermal_fallback_warn_s=_num(r, "thermal_fallback_warn_s", 20.0, 1.0, 300.0),
        thermal_fallback_critical_s=_num(r, "thermal_fallback_critical_s", 45.0, 2.0, 600.0),
        freeze_max_repeat_frames=int(freeze_frames),
        freeze_max_ts_stall_s=_num(r, "freeze_max_ts_stall_s", 0.35, 0.02, 5.0),
        border_stale_mode=border_mode,
        border_stale_threshold=_num(r, "border_stale_threshold", 18.0, 0.1, 255.0),
        vision_monitor_hz=vmhz,
        vision_timeout_s=_num(r, "vision_timeout_s", 0.20, 0.02, 2.0),
        wrist_size=_positive_int_pair(r.get("wrist_size", [320, 240]), "wrist_size"),
        wrist_crop_mode=crop_w, wrist_roi=_roi(r.get("wrist_roi"), "wrist_roi"),
        global_size=_positive_int_pair(r.get("global_size", [320, 240]), "global_size"),
        global_crop_mode=crop_g, global_roi=_roi(r.get("global_roi", [0.15, 0.20, 0.85, 0.90]), "global_roi"),
        table_z_m=_num(r, "table_z_m", 0.0, -0.20, 0.20),
        floor_extra_margin_m=_num(r, "floor_extra_margin_m", 0.04, 0.0, 0.15),
        camera_min_z_m=_num(r, "camera_min_z_m", 0.08, 0.03, 0.20),
        max_tilt_deg=_num(r, "max_tilt_deg", 75.0, 20.0, 89.0),
        joint_margin_deg=_num(r, "joint_margin_deg", 5.0, 0.0, 20.0),
        self_collision_check_hz=_num(r, "self_collision_check_hz", 10.0, 1.0, 60.0),
        enable_3d_shield=e3s,
        corridor_unknown_policy=cup,
        corridor_voxel_size_m=cvox,
        corridor_max_occ_voxels=int(cmo),
        corridor_max_unknown_voxels=int(cmu),
        corridor_target_halo_radius_m=_num(r, "corridor_target_halo_radius_m", 0.06, 0.0, 1.0),
        target_exempt_pad_m=_num(r, "target_exempt_pad_m", 0.015, 0.0, 0.10),
        target_exempt_box_m=teb,
    )


def compute_max_step_joint_rad(
    max_joint_vel: Sequence[float],
    vel_scale: float,
    control_hz: float,
    tol_factor: float = 1.15,
) -> np.ndarray:
    mjv = np.asarray(max_joint_vel, dtype=np.float64).reshape(-1)
    if mjv.shape != (6,) or not np.all(np.isfinite(mjv)) or np.any(mjv <= 0.0):
        raise ValueError("max_joint_vel must be positive finite length-6")
    vals = (float(vel_scale), float(control_hz), float(tol_factor))
    if any(not math.isfinite(v) or v <= 0.0 for v in vals):
        raise ValueError("vel_scale/control_hz/tol_factor must be positive finite")
    return np.minimum(mjv * float(vel_scale) / float(control_hz) * float(tol_factor),
                      mjv / float(control_hz))


def _json_request(opener: Any, url: str, payload: Optional[dict[str, Any]], timeout_s: float) -> dict[str, Any]:
    if payload is None:
        with opener.open(url, timeout=float(timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    data = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with opener.open(req, timeout=float(timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from smolvla server: {detail}") from exc


class SmolVlaClient:
    """Loopback HTTP client; proxy use is explicitly disabled."""

    def __init__(self, cfg: SmolVlaHybridConfig, *, opener: Any = None, use_keepalive: bool = False) -> None:
        self.cfg = cfg
        self._custom_opener = opener is not None
        self.opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.use_keepalive = bool(use_keepalive) and not self._custom_opener
        u = urlparse(self.cfg.server_url)
        self._host = str(u.hostname or "127.0.0.1")
        self._port = int(u.port or 80)
        self._conn_lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        self.last_health: Optional[dict[str, Any]] = None

    def close(self) -> None:
        with self._conn_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _ensure_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=float(self.cfg.timeout_s))
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            self._conn = conn
        return self._conn

    def _request_json(self, path: str, payload: Optional[dict[str, Any]]) -> dict[str, Any]:
        if not self.use_keepalive:
            return _json_request(self.opener, self.cfg.server_url + path, payload, self.cfg.timeout_s)
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
        method = "GET" if body is None else "POST"
        headers = {"Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        with self._conn_lock:
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                try:
                    conn = self._ensure_conn()
                    conn.request(method, path, body=body, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    conn_hdr = str(resp.getheader("Connection") or "").strip().lower()
                    should_close = bool(getattr(resp, "will_close", False) or conn_hdr == "close")
                    if should_close:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    if resp.status >= 400:
                        detail = raw.decode("utf-8", errors="replace")[:500]
                        raise RuntimeError(f"HTTP {resp.status} from smolvla server: {detail}")
                    return json.loads(raw.decode("utf-8"))
                except TimeoutError:
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    raise
                except (
                    http.client.RemoteDisconnected,
                    http.client.CannotSendRequest,
                    http.client.BadStatusLine,
                    BrokenPipeError,
                    ConnectionResetError,
                    OSError,
                ) as exc:
                    last_exc = exc
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
                    if attempt == 1:
                        raise RuntimeError(f"keepalive request failed after reconnect: {exc}") from exc
            raise RuntimeError(f"keepalive request failed: {last_exc}")

    def health(self) -> dict[str, Any]:
        out = self._request_json("/health", None)
        if not isinstance(out, dict) or not out.get("ok"):
            raise RuntimeError(f"smolvla /health failed: {out!r}")
        self.last_health = out
        return out

    @staticmethod
    def _shape_of(features: Any, key: str) -> Optional[int]:
        try:
            return int(dict(features or {}).get(key, {}).get("shape", [None])[0])
        except Exception:
            return None

    def verify_contract(self, cfg: Optional[SmolVlaHybridConfig] = None, *, allow_base_smoke: bool = False) -> dict[str, Any]:
        c = cfg or self.cfg
        h = self.health()
        if not allow_base_smoke:
            if int(h.get("state_dim", -1)) != 7 or int(h.get("action_dim", -1)) != 7:
                raise ValueError(f"smolvla contract must be 7D state/action, got {h.get('state_dim')}/{h.get('action_dim')}")
        if str(h.get("action_semantics") or "") != ACTION_SEMANTICS:
            raise ValueError(f"smolvla action_semantics mismatch: {h.get('action_semantics')!r}")
        # The server contract records the preprocessing the checkpoint was
        # trained with.  Older/mock services may omit it; when present it must
        # match the runtime crop/ROI/size contract exactly.
        contract = h.get("contract") if isinstance(h.get("contract"), dict) else {}
        for key, actual in (("wrist_preprocess", c.wrist_preprocess), ("global_preprocess", c.global_preprocess)):
            expected = contract.get(key)
            if expected is not None and json.dumps(expected, sort_keys=True) != json.dumps(actual, sort_keys=True):
                raise ValueError(f"smolvla {key} mismatch: server={expected!r} client={actual!r}")
        return h

    @staticmethod
    def _encode_preprocessed_bytes(
        img_bgr: np.ndarray,
        *,
        size: tuple[int, int],
        crop_mode: str,
        roi_norm: Optional[tuple[float, float, float, float]],
    ) -> bytes:
        # Output BGR uint8 from shared crop/resize pipeline so cv2.imencode writes
        # standard BGR->YCbCr JPEG matching the server's cv2.imdecode + BGR2RGB.
        bgr = preprocess_vla_image(
            img_bgr, target_wh=size, crop_mode=crop_mode, roi_norm=roi_norm, output_rgb=False,
        )
        ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("cv2 JPEG encode failed")
        return enc.tobytes()

    @classmethod
    def _encode_preprocessed(
        cls,
        img_bgr: np.ndarray,
        *,
        size: tuple[int, int],
        crop_mode: str,
        roi_norm: Optional[tuple[float, float, float, float]],
    ) -> str:
        return base64.b64encode(
            cls._encode_preprocessed_bytes(img_bgr, size=size, crop_mode=crop_mode, roi_norm=roi_norm)
        ).decode("ascii")

    def _submit_predict_payload(
        self,
        wrist_bytes: bytes,
        state: Sequence[float],
        *,
        global_bytes: Optional[bytes] = None,
        task: str = "grasp object",
        reset_queue: bool = False,
        expected_dim: int = 7,
        return_wire_meta: bool = False,
    ) -> dict[str, Any]:
        dim = int(expected_dim)
        if dim not in (6, 7):
            raise ValueError(f"expected_dim must be 6 or 7, got {expected_dim!r}")
        if not isinstance(wrist_bytes, (bytes, bytearray, memoryview)) or len(wrist_bytes) == 0:
            raise ValueError("wrist_bytes must be non-empty JPEG bytes")
        w_raw = bytes(wrist_bytes)
        st = np.asarray(state, dtype=np.float64).reshape(-1)
        if st.shape != (dim,) or not np.all(np.isfinite(st)):
            raise ValueError(f"state must be finite length-{dim}, got shape {st.shape}")
        payload: dict[str, Any] = {
            "wrist_jpeg_b64": base64.b64encode(w_raw).decode("ascii"),
            "state": [float(v) for v in st],
            "task": str(task),
            "reset_queue": bool(reset_queue),
        }
        g_raw: Optional[bytes] = None
        if global_bytes is not None:
            g_raw = bytes(global_bytes)
            payload["global_jpeg_b64"] = base64.b64encode(g_raw).decode("ascii")
        out = self._request_json("/predict_chunk", payload)
        if not isinstance(out, dict) or not out.get("ok"):
            raise RuntimeError(f"smolvla /predict_chunk failed: {out!r}")
        arr = np.asarray(out.get("actions"), dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != dim or len(arr) == 0 or not np.all(np.isfinite(arr)):
            raise RuntimeError(f"smolvla returned invalid action chunk shape={arr.shape}")
        out["actions_array"] = arr
        if return_wire_meta:
            out["wire_wrist_jpeg_bytes"] = w_raw
            out["wire_wrist_jpeg_sha256"] = hashlib.sha256(w_raw).hexdigest()
            if g_raw is not None:
                out["wire_global_jpeg_bytes"] = g_raw
                out["wire_global_jpeg_sha256"] = hashlib.sha256(g_raw).hexdigest()
        return out

    def predict_chunk(
        self,
        wrist_bgr: np.ndarray,
        state: Sequence[float],
        *,
        global_bgr: Optional[np.ndarray] = None,
        task: str = "grasp object",
        reset_queue: bool = False,
        expected_dim: int = 7,
        return_wire_meta: bool = False,
    ) -> dict[str, Any]:
        wrist_bytes = self._encode_preprocessed_bytes(
            wrist_bgr, size=self.cfg.wrist_size, crop_mode=self.cfg.wrist_crop_mode, roi_norm=self.cfg.wrist_roi,
        )
        global_bytes = (
            self._encode_preprocessed_bytes(
                global_bgr, size=self.cfg.global_size, crop_mode=self.cfg.global_crop_mode, roi_norm=self.cfg.global_roi,
            )
            if global_bgr is not None
            else None
        )
        return self._submit_predict_payload(
            wrist_bytes,
            state,
            global_bytes=global_bytes,
            task=task,
            reset_queue=reset_queue,
            expected_dim=expected_dim,
            return_wire_meta=return_wire_meta,
        )

    def predict_chunk_raw_jpeg(
        self,
        wrist_jpeg_bytes: bytes,
        state: Sequence[float],
        *,
        global_jpeg_bytes: Optional[bytes] = None,
        task: str = "grasp object",
        reset_queue: bool = False,
        expected_dim: int = 7,
        return_wire_meta: bool = False,
    ) -> dict[str, Any]:
        """Replay pre-encoded exact wire JPEG bytes without re-compression."""
        return self._submit_predict_payload(
            wrist_jpeg_bytes,
            state,
            global_bytes=global_jpeg_bytes,
            task=task,
            reset_queue=reset_queue,
            expected_dim=expected_dim,
            return_wire_meta=return_wire_meta,
        )


def compute_grid_aligned_shift(
    t_exp_mono: float,
    t_swap_mono: float,
    t_grid0_mono: float,
    *,
    control_hz: float,
    chunk_len: int,
    horizon_steps: int,
    prev_grid_idx: Optional[int] = None,
    max_shift_steps: int = 4,
    strict_shift_cap: Optional[bool] = None,
) -> dict[str, Any]:
    """Compute same-scale rounded grid index and latency shift (reject over-cap instead of silent truncation)."""
    hz = float(control_hz)
    if not math.isfinite(hz) or hz <= 0.0:
        raise ValueError(f"control_hz must be positive finite, got {control_hz!r}")
    for nm, val in (("t_exp_mono", t_exp_mono), ("t_swap_mono", t_swap_mono), ("t_grid0_mono", t_grid0_mono)):
        if not math.isfinite(float(val)):
            raise ValueError(f"{nm} must be finite, got {val!r}")
    c_len = int(chunk_len)
    h_steps = int(horizon_steps)
    m_shift = int(max_shift_steps)
    if c_len <= 0 or h_steps <= 0 or m_shift < 0:
        raise ValueError("chunk_len/horizon_steps must be > 0 and max_shift_steps >= 0")

    grid_idx = int(round((float(t_swap_mono) - float(t_grid0_mono)) * hz))
    if prev_grid_idx is not None and grid_idx <= int(prev_grid_idx):
        grid_idx = int(prev_grid_idx) + 1
    s_obs = int(round((float(t_exp_mono) - float(t_grid0_mono)) * hz))
    raw_shift = max(0, grid_idx - s_obs)
    avail_cap = max(0, c_len - h_steps)

    if avail_cap > 0 or strict_shift_cap is True:
        shift_cap = min(m_shift, avail_cap)
        if raw_shift > shift_cap:
            return {
                "ok": False,
                "reason": "latency_shift_exceeded",
                "grid_idx": grid_idx,
                "s_obs": s_obs,
                "k_shift": raw_shift,
                "shift_cap": shift_cap,
                "avail_cap": avail_cap,
            }
        return {
            "ok": True,
            "reason": "ok",
            "grid_idx": grid_idx,
            "s_obs": s_obs,
            "k_shift": raw_shift,
            "shift_cap": shift_cap,
            "avail_cap": avail_cap,
        }
    return {
        "ok": True,
        "reason": "ok",
        "grid_idx": grid_idx,
        "s_obs": s_obs,
        "k_shift": 0,
        "k_shift_raw": raw_shift,
        "shift_cap": 0,
        "avail_cap": 0,
        "compat_no_slack": True,
    }


class TemporalActionEnsembler:
    """Exponentially weighted overlapping action chunks.

    A chunk produced at control step k stores predictions for absolute future
    grid steps k+1, k+2, ... .  For each target step, newer/smaller-offset
    predictions receive weight exp(-m*offset).  No clipping is performed here;
    unsafe amplitudes are rejected as a whole by the safety shield.
    """

    def __init__(self, decay_m: float = 0.35, action_dim: int = 7) -> None:
        if not math.isfinite(float(decay_m)) or float(decay_m) < 0.0:
            raise ValueError("decay_m must be finite >= 0")
        self.decay_m = float(decay_m)
        self.action_dim = int(action_dim)
        self._chunks: list[tuple[int, np.ndarray]] = []

    def reset(self) -> None:
        self._chunks.clear()

    def add_chunk(self, start_step_idx: int, actions: Sequence[Sequence[float]]) -> None:
        arr = np.asarray(actions, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.action_dim or len(arr) == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"actions must be finite (N,{self.action_dim})")
        k = int(start_step_idx)
        self._chunks = [(s, a) for s, a in self._chunks if s != k]
        self._chunks.append((k, arr.copy()))
        self._chunks.sort(key=lambda x: x[0])

    def pop_chunk(self, start_step_idx: int) -> bool:
        """Remove a previously added chunk (e.g., if rejected by the safety shield)."""
        k = int(start_step_idx)
        before = len(self._chunks)
        self._chunks = [(s, a) for s, a in self._chunks if s != k]
        return len(self._chunks) < before

    def predictions_for(self, target_step_idx: int) -> list[tuple[np.ndarray, float]]:
        out: list[tuple[np.ndarray, float]] = []
        t = int(target_step_idx)
        for start, arr in self._chunks:
            off = t - start - 1
            if 0 <= off < len(arr):
                out.append((arr[off], math.exp(-self.decay_m * float(off))))
        return out

    def query_step(self, step_idx: int) -> np.ndarray:
        preds = self.predictions_for(step_idx)
        if not preds:
            raise KeyError(f"no action prediction for step {step_idx}")
        num = np.zeros(self.action_dim, dtype=np.float64)
        den = 0.0
        for row, w in preds:
            num += row * w
            den += w
        return num / max(den, 1e-12)

    def query_horizon(self, start_step_idx: int, horizon_steps: int) -> np.ndarray:
        h = int(horizon_steps)
        if h <= 0:
            raise ValueError("horizon_steps must be positive")
        rows = [self.query_step(int(start_step_idx) + k) for k in range(1, h + 1)]
        return np.stack(rows).astype(np.float64, copy=False)

    def horizon_divergence_rad(self, start_step_idx: int, horizon_steps: int) -> Optional[float]:
        """Read-only max inter-chunk arm spread (rad) across overlapping horizon steps."""
        h = int(horizon_steps)
        if h <= 0:
            return None
        max_div: Optional[float] = None
        for k in range(1, h + 1):
            preds = self.predictions_for(int(start_step_idx) + k)
            if len(preds) < 2:
                continue
            rows = np.stack([np.asarray(p[0], dtype=np.float64)[:6] for p in preds], axis=0)
            div = float(np.max(np.max(rows, axis=0) - np.min(rows, axis=0)))
            if max_div is None or div > max_div:
                max_div = div
        return max_div


class CameraFreezeMonitor:
    """T4 camera-freeze gate: detects both timestamp stalls and re-stamped frozen frames."""

    def __init__(self, max_repeat_frames: int = 6, max_ts_stall_s: float = 0.35) -> None:
        self.max_repeat_frames = int(max_repeat_frames)
        self.max_ts_stall_s = float(max_ts_stall_s)
        self._last_hash: Optional[str] = None
        self._repeat = 0
        self._last_ts: Optional[float] = None
        self._ts_started: Optional[float] = None

    @staticmethod
    def content_hash(img_bgr: np.ndarray) -> str:
        small = cv2.resize(np.asarray(img_bgr), (32, 24), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return hashlib.blake2s(gray.tobytes(), digest_size=12).hexdigest()

    def reset(self) -> None:
        self._last_hash = None
        self._repeat = 0
        self._last_ts = None
        self._ts_started = None

    def update(self, img_bgr: np.ndarray, exposure_ts_mono: Optional[float], *, now_mono: Optional[float] = None) -> dict[str, Any]:
        now = time.monotonic() if now_mono is None else float(now_mono)
        h = self.content_hash(img_bgr)
        if h == self._last_hash:
            self._repeat += 1
        else:
            self._last_hash = h
            self._repeat = 1
        ts = None if exposure_ts_mono is None or not math.isfinite(float(exposure_ts_mono)) else float(exposure_ts_mono)
        if ts is None:
            ts_stall = 0.0
        elif self._last_ts is None or ts != self._last_ts:
            self._last_ts = ts
            self._ts_started = now
            ts_stall = 0.0
        else:
            ts_stall = max(0.0, now - float(self._ts_started or now))
        frozen = self._repeat > self.max_repeat_frames or ts_stall > self.max_ts_stall_s
        return {
            "frozen": bool(frozen),
            "repeat_frames": int(self._repeat),
            "ts_stall_s": float(ts_stall),
            "fault": "camera_freeze" if frozen else "",
        }


def compute_border_fingerprint(img_bgr: np.ndarray, border_frac: float = 0.08) -> np.ndarray:
    arr = np.asarray(img_bgr)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise ValueError("img_bgr must be HxWx3")
    if not math.isfinite(float(border_frac)) or not (0.01 <= float(border_frac) <= 0.30):
        raise ValueError("border_frac must be in [0.01,0.30]")
    h, w = arr.shape[:2]
    bw = max(1, int(round(w * float(border_frac))))
    bh = max(1, int(round(h * float(border_frac))))
    strips = (arr[:bh, :, :], arr[-bh:, :, :], arr[:, :bw, :], arr[:, -bw:, :])
    feats: list[float] = []
    for s in strips:
        f = s.astype(np.float32) / 255.0
        feats.extend([float(f.mean()), float(f.std()), float(np.percentile(f, 10)), float(np.percentile(f, 90))])
    # Spatial brightness moments make illumination-only jitter smaller than a
    # target silhouette crossing the border.
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    edges = cv2.Canny((gray * 255).astype(np.uint8), 60, 140).astype(np.float32) / 255.0
    for strip in (edges[:bh, :], edges[-bh:, :], edges[:, :bw], edges[:, -bw:]):
        feats.extend([float(strip.mean()), float(strip.std())])
    return np.asarray(feats, dtype=np.float64)


def is_border_stale(fp_ref: Sequence[float], fp_cur: Sequence[float], threshold: float = 18.0) -> tuple[bool, float]:
    a = np.asarray(fp_ref, dtype=np.float64).reshape(-1)
    b = np.asarray(fp_cur, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or len(a) == 0 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("border fingerprints must be finite equal-shape vectors")
    # Scale to roughly-greyscale DN units; the default 18 is deliberately a
    # warn-only placeholder until camera exposure/WB lock calibration.
    dist = float(np.linalg.norm((a - b) * 255.0) / math.sqrt(len(a)))
    return bool(dist >= float(threshold)), dist
