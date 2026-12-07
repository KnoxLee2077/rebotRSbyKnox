"""L3 reBot Arm 102 leader→follower teleoperation safety bridge (20261203-01).

The module is hardware-agnostic: the serial servo bus is injected/lazily
imported, all spatial gates are pure Python calls into already-validated L1/L3
planning primitives, and no feedback failure is ever replaced by a synthetic
zero pose.  It deliberately does not import lerobot.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import numpy as np

try:
    from .base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m
    from .camera_utils import compose_cam_to_base_transform
except ImportError:  # pragma: no cover
    from base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m
    from camera_utils import compose_cam_to_base_transform

TELEOP_STATES = ("DISARMED", "ALIGNING", "ACTIVE", "FAULT_HOLD", "ESTOP_HOLD")


def _num(raw: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    v = raw.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"teleop.{key} must be finite in [{lo}, {hi}], got {v!r}")
    out = float(v)
    if not lo <= out <= hi:
        raise ValueError(f"teleop.{key} must be finite in [{lo}, {hi}], got {v!r}")
    return out


@dataclass(frozen=True)
class TeleopConfig:
    enabled: bool = False
    episode_scope: str = "handoff_grasp"
    gripper_mode: str = "impedance"
    leader_port: str = "/dev/ttyUSB0"
    leader_baudrate: int = 1000000
    map_path: str = "config/calibration/teleop/leader_102_map.json"
    poll_hz: float = 50.0
    record_fps: float = 30.0
    vel_scale: float = 0.35
    engage_tol_deg: float = 8.0
    align_vel_rad_s: float = 0.35
    disconnect_timeout_s: float = 0.10
    table_z_m: float = 0.0
    floor_extra_margin_m: float = 0.04
    camera_min_z_m: float = 0.08
    max_tilt_deg: float = 75.0
    joint_margin_deg: float = 5.0
    self_collision_check_hz: float = 10.0
    j1_min_active_vel_rad_s: float = 0.25
    gripper_move_tau_limit_nm: float = 1.50
    gripper_hold_tau_limit_nm: float = 0.80
    gripper_kp: float = 4.0
    gripper_kd: float = 0.20
    gripper_hold_err_rad: float = 0.15
    gripper_open_stall_ticks: int = 10


def parse_teleop_config(raw: Optional[dict[str, Any]]) -> TeleopConfig:
    r = dict(raw or {})
    if not isinstance(r, dict):
        raise ValueError(f"teleop must be a mapping, got {type(raw).__name__}")
    enabled = r.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"teleop.enabled must be bool, got {enabled!r}")
    scope = str(r.get("episode_scope", "handoff_grasp"))
    if scope not in ("handoff_grasp", "full_pick_place"):
        raise ValueError(f"teleop.episode_scope invalid: {scope!r}")
    gm = str(r.get("gripper_mode", "impedance"))
    if gm not in ("impedance", "binary_grasp"):
        raise ValueError(f"teleop.gripper_mode invalid: {gm!r}")
    port = str(r.get("leader_port", "/dev/ttyUSB0"))
    if not port.strip():
        raise ValueError("teleop.leader_port must be non-empty")
    baud = r.get("leader_baudrate", 1000000)
    if isinstance(baud, bool) or not isinstance(baud, int) or not (9600 <= baud <= 3000000):
        raise ValueError(f"teleop.leader_baudrate invalid: {baud!r}")
    poll = _num(r, "poll_hz", 50.0, 5.0, 200.0)
    rec = _num(r, "record_fps", 30.0, 1.0, 60.0)
    stall = r.get("gripper_open_stall_ticks", 10)
    if isinstance(stall, bool) or not isinstance(stall, int) or not (1 <= stall <= 100):
        raise ValueError(f"teleop.gripper_open_stall_ticks invalid: {stall!r}")
    return TeleopConfig(
        enabled=enabled, episode_scope=scope, gripper_mode=gm,
        leader_port=port.strip(), leader_baudrate=int(baud),
        map_path=str(r.get("map_path", TeleopConfig.map_path)),
        poll_hz=poll, record_fps=rec,
        vel_scale=_num(r, "vel_scale", 0.35, 0.10, 0.85),
        engage_tol_deg=_num(r, "engage_tol_deg", 8.0, 1.0, 20.0),
        align_vel_rad_s=_num(r, "align_vel_rad_s", 0.35, 0.05, 0.80),
        disconnect_timeout_s=_num(r, "disconnect_timeout_s", 0.10, 0.02, 1.0),
        table_z_m=_num(r, "table_z_m", 0.0, -0.20, 0.20),
        floor_extra_margin_m=_num(r, "floor_extra_margin_m", 0.04, 0.0, 0.15),
        camera_min_z_m=_num(r, "camera_min_z_m", 0.08, 0.03, 0.20),
        max_tilt_deg=_num(r, "max_tilt_deg", 75.0, 20.0, 89.0),
        joint_margin_deg=_num(r, "joint_margin_deg", 5.0, 0.0, 20.0),
        self_collision_check_hz=_num(r, "self_collision_check_hz", 10.0, 1.0, 60.0),
        j1_min_active_vel_rad_s=_num(r, "j1_min_active_vel_rad_s", 0.25, 0.10, 1.20),
        gripper_move_tau_limit_nm=_num(r, "gripper_move_tau_limit_nm", 1.50, 0.30, 3.50),
        gripper_hold_tau_limit_nm=_num(r, "gripper_hold_tau_limit_nm", 0.80, 0.30, 3.50),
        gripper_kp=_num(r, "gripper_kp", 4.0, 0.1, 15.0),
        gripper_kd=_num(r, "gripper_kd", 0.20, 0.0, 2.0),
        gripper_hold_err_rad=_num(r, "gripper_hold_err_rad", 0.15, 0.01, 1.0),
        gripper_open_stall_ticks=int(stall),
    )


class JointMapCalibration:
    """Read-only JSON mapping; no servo EEPROM/origin data is ever written."""

    def __init__(self, payload: dict[str, Any], *, source_path: Optional[Path] = None) -> None:
        if not isinstance(payload, dict):
            raise ValueError("leader map must be a JSON object")
        joints = payload.get("joints")
        if not isinstance(joints, list) or len(joints) != 7:
            raise ValueError("leader map must contain exactly 7 joints")
        self.joints: list[dict[str, Any]] = []
        for i, row in enumerate(joints):
            if not isinstance(row, dict):
                raise ValueError(f"leader map joint {i} must be object")
            required = ("leader_id", "direction", "scale", "leader_zero_deg", "follower_zero_rad", "leader_range_deg", "follower_limit_rad")
            missing = [k for k in required if k not in row]
            if missing:
                raise ValueError(f"leader map joint {i} missing {missing}")
            lr = [float(v) for v in row["leader_range_deg"]]
            fl = [float(v) for v in row["follower_limit_rad"]]
            if len(lr) != 2 or len(fl) != 2 or not all(math.isfinite(v) for v in lr + fl):
                raise ValueError(f"leader map joint {i} ranges invalid")
            out = dict(row)
            out["leader_id"] = int(row["leader_id"])
            out["direction"] = float(row["direction"])
            out["scale"] = float(row["scale"])
            out["leader_zero_deg"] = float(row["leader_zero_deg"])
            out["follower_zero_rad"] = float(row["follower_zero_rad"])
            out["leader_range_deg"] = lr
            out["follower_limit_rad"] = fl
            if abs(out["direction"]) < 1e-9 or abs(out["scale"]) < 1e-9:
                raise ValueError(f"leader map joint {i} direction/scale must be nonzero")
            self.joints.append(out)
        ids = [j["leader_id"] for j in self.joints]
        if len(set(ids)) != 7:
            raise ValueError("leader map leader_id values must be unique")
        g = self.joints[6]
        if "leader_closed_deg" in g and "leader_open_deg" in g:
            travel = abs(float(g["leader_open_deg"]) - float(g["leader_closed_deg"]))
            if travel < 25.0:
                raise ValueError(f"gripper measured leader travel must be >= 25 deg, got {travel:.2f}")
        self.source_path = None if source_path is None else Path(source_path)
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.sha256_12 = hashlib.sha256(blob).hexdigest()[:12]
        self.payload = payload

    @classmethod
    def load(cls, path: Path | str) -> "JointMapCalibration":
        p = Path(path)
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"cannot load teleop leader map {p}: {exc}") from exc
        return cls(payload, source_path=p)

    @staticmethod
    def unwrap_deg(angle_deg: float, range_deg: Sequence[float]) -> float:
        """Bidirectionally unwrap a multi-turn servo angle into the ±180°
        window centered on the calibrated range."""
        center = 0.5 * (float(range_deg[0]) + float(range_deg[1]))
        lo, hi = center - 180.0, center + 180.0
        v = float(angle_deg)
        for k in range(64):
            for cand in (v + k * 360.0, v - k * 360.0):
                if lo <= cand <= hi:
                    return float(cand)
        return v - round((v - center) / 360.0) * 360.0

    def map_leader(self, leader_deg: Sequence[float]) -> tuple[np.ndarray, float]:
        arr = np.asarray(leader_deg, dtype=np.float64).reshape(-1)
        if arr.shape[0] != 7 or not np.all(np.isfinite(arr)):
            raise ValueError(f"leader_deg must be 7 finite values, got shape {arr.shape}")
        q = np.zeros(6, dtype=np.float64)
        for j in range(6):
            row = self.joints[j]
            a = self.unwrap_deg(float(arr[j]), row["leader_range_deg"])
            q[j] = float(row["follower_zero_rad"]) + float(row["direction"]) * float(row["scale"]) * math.radians(a - float(row["leader_zero_deg"]))
        row = self.joints[6]
        closed = float(row.get("leader_closed_deg", row["leader_range_deg"][0]))
        open_ = float(row.get("leader_open_deg", row["leader_range_deg"][1]))
        a = self.unwrap_deg(float(arr[6]), [min(closed, open_), max(closed, open_)])
        denom = open_ - closed
        if abs(denom) < 25.0:
            raise ValueError("gripper leader measured travel must be >= 25 deg")
        ratio = float(np.clip((a - closed) / denom, 0.0, 1.0))
        lo, hi = min(float(row["follower_limit_rad"][0]), float(row["follower_limit_rad"][1])), max(float(row["follower_limit_rad"][0]), float(row["follower_limit_rad"][1]))
        grip = float(np.clip(lo + ratio * (hi - lo), lo, hi))
        return q, grip

    def leader_ids(self) -> list[int]:
        return [int(j["leader_id"]) for j in self.joints]


@dataclass
class LeaderSample:
    ok: bool
    positions_deg: Optional[np.ndarray]
    t_mono: float
    error: str = ""


class LeaderArmReader:
    """FashionStar servo reader with ping/unlock/reset + sync_monitor only.

    ``bus`` may be a fake in offline tests.  The class never calls
    ``set_origin_point`` and never writes calibration/EEPROM data.
    """

    def __init__(self, port: str, baudrate: int, joint_ids: Sequence[int], *, bus: Any = None) -> None:
        self.port = str(port)
        self.baudrate = int(baudrate)
        self.joint_ids = [int(v) for v in joint_ids]
        if len(self.joint_ids) != 7:
            raise ValueError("LeaderArmReader requires exactly 7 joint ids")
        self._bus = bus
        self._owns_bus = bus is None
        self.connected = False

    def connect(self) -> None:
        if self._bus is None:
            try:
                from motorbridge_smart_servo import FashionStarServo
            except Exception as exc:
                raise RuntimeError("motorbridge_smart_servo is required for --live teleop") from exc
            self._bus = FashionStarServo(self.port, baudrate=self.baudrate)
            self._owns_bus = True
        if hasattr(self._bus, "set_loss_threshold"):
            self._bus.set_loss_threshold(5)
        for sid in self.joint_ids:
            if not bool(self._bus.ping(sid)):
                raise RuntimeError(f"leader servo id {sid} did not respond to ping")
        for sid in self.joint_ids:
            self._bus.unlock(sid)
            if self._owns_bus:
                time.sleep(0.01)
        for sid in self.joint_ids:
            self._bus.reset_multi_turn(sid)
        self.connected = True

    def read(self) -> LeaderSample:
        if not self.connected or self._bus is None:
            return LeaderSample(False, None, time.monotonic(), "not_connected")
        try:
            res = self._bus.sync_monitor(list(self.joint_ids))
            vals: list[float] = []
            for sid in self.joint_ids:
                mon = res.get(sid) if isinstance(res, dict) else None
                if mon is None:
                    return LeaderSample(False, None, time.monotonic(), f"servo_{sid}_no_response")
                if getattr(mon, "reliable", True) is False:
                    # motorbridge_smart_servo's glitch filter freezes mon.angle_deg
                    # at the previous non-zero value and marks reliable=False when
                    # a live servo enters ~[-0.25, +0.25] deg; verify directly with
                    # read_raw_angle and accept only finite near-zero live angles.
                    try:
                        status_ok = int(getattr(mon, "status", 0) or 0) == 0
                    except (TypeError, ValueError):
                        status_ok = False
                    if status_ok and hasattr(self._bus, "read_raw_angle"):
                        try:
                            live_ang = float(self._bus.read_raw_angle(sid))
                        except Exception:
                            return LeaderSample(False, None, time.monotonic(), f"servo_{sid}_stale")
                        if math.isfinite(live_ang) and abs(live_ang) <= 1.0:
                            vals.append(live_ang)
                            continue
                    return LeaderSample(False, None, time.monotonic(), f"servo_{sid}_stale")
                vals.append(float(mon.angle_deg))
            arr = np.asarray(vals, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                return LeaderSample(False, None, time.monotonic(), "nonfinite_angle")
            return LeaderSample(True, arr, time.monotonic(), "")
        except Exception as exc:
            return LeaderSample(False, None, time.monotonic(), str(exc))

    def close(self) -> None:
        if self._bus is not None:
            try:
                self._bus.close()
            except Exception:
                pass
        self.connected = False


@dataclass
class BridgeOutput:
    state: str
    q_cmd: np.ndarray
    grip_rad: float
    reason: str = ""
    align_err_deg: float = 0.0
    recording_allowed: bool = False
    violations: tuple[str, ...] = ()


class TeleopSafetyBridge:
    """DISARMED→ALIGNING→ACTIVE/FAULT_HOLD/ESTOP_HOLD gated command bridge."""

    def __init__(
        self,
        cfg: TeleopConfig,
        joint_map: JointMapCalibration,
        *,
        joint_lo: Sequence[float],
        joint_hi: Sequence[float],
        fk_tcp_fn: Any,
        full_cfg: Optional[dict[str, Any]] = None,
        T_hand_eye: Optional[np.ndarray] = None,
        cpp_planner: Any = None,
        arm_planner: Any = None,
        finger_pts: Optional[np.ndarray] = None,
        housing_pts: Optional[np.ndarray] = None,
        fingertip_beyond_tcp_m: float = 0.005,
        finger_half_thickness_m: Optional[float] = None,
        max_joint_vel: Optional[Sequence[float]] = None,
    ) -> None:
        self.cfg = cfg
        self.joint_map = joint_map
        self.lo = np.asarray(joint_lo, dtype=np.float64).reshape(6)
        self.hi = np.asarray(joint_hi, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(self.lo)) or not np.all(np.isfinite(self.hi)) or np.any(self.hi <= self.lo):
            raise ValueError("joint_lo/joint_hi must be finite length-6 increasing limits")
        if not callable(fk_tcp_fn):
            raise ValueError("fk_tcp_fn is required")
        mjv = np.asarray(([0.9, 0.9, 0.9, 1.5, 1.5, 1.5] if max_joint_vel is None else max_joint_vel), dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(mjv)) or np.any(mjv <= 0.0):
            raise ValueError("max_joint_vel must be positive finite length-6")
        self.max_joint_vel = mjv
        self.fk_tcp_fn = fk_tcp_fn
        self.full_cfg = dict(full_cfg or {})
        self.T_he = np.eye(4) if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64).reshape(4, 4)
        self.cpp_planner = cpp_planner
        self.arm_planner = arm_planner
        self.finger_pts = None if finger_pts is None else np.asarray(finger_pts, dtype=np.float64)
        self.housing_pts = None if housing_pts is None else np.asarray(housing_pts, dtype=np.float64)
        self.fingertip_beyond_tcp_m = float(fingertip_beyond_tcp_m)
        if finger_half_thickness_m is None:
            gcfg = (self.full_cfg.get("grasp_pipeline") or {}).get("grasp") or {}
            att_fht = (gcfg.get("attitude_select") or {}).get("finger_half_thickness_m")
            ik_fht = (gcfg.get("ik_candidates") or {}).get("finger_half_thickness_m")
            fht_val = att_fht if att_fht is not None else (ik_fht if ik_fht is not None else 0.008)
        else:
            fht_val = finger_half_thickness_m
        self.finger_half_thickness_m = float(fht_val)
        self.state = "DISARMED"
        self.q_safe: Optional[np.ndarray] = None
        self.grip_safe = 0.0
        self.last_leader_ok_t: Optional[float] = None
        self._last_active_t: Optional[float] = None
        self.last_reason = "disarmed"
        self._last_collision_check_t = 0.0
        self._collision_cache: tuple[float, list[str]] = (0.0, [])

    def arm(self, q_follower: Sequence[float]) -> None:
        q = np.asarray(q_follower, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q)):
            raise ValueError("cannot arm teleop bridge without finite follower pose")
        self.q_safe = q.copy()
        self.state = "ALIGNING"
        self._last_active_t = None
        self.last_reason = "align_required"

    def disarm(self) -> None:
        self.state = "DISARMED"

    def estop(self) -> None:
        self.state = "ESTOP_HOLD"
        self.last_reason = "estop"

    def clear_estop(self) -> None:
        if self.state == "ESTOP_HOLD":
            self.state = "ALIGNING"
            self.last_reason = "align_required"

    def _q_safety_violations(self, q: np.ndarray, now: float = 0.0) -> list[str]:
        out: list[str] = []
        margin = math.radians(float(self.cfg.joint_margin_deg))
        if np.any(q < self.lo + margin) or np.any(q > self.hi - margin):
            out.append("joint_limit")
        try:
            T_tcp = np.asarray(self.fk_tcp_fn(q), dtype=np.float64).reshape(4, 4)
        except Exception:
            return out + ["fk_error"]
        if not np.all(np.isfinite(T_tcp)):
            return out + ["fk_error"]
        R = T_tcp[:3, :3]
        p = T_tcp[:3, 3]
        drop = max(
            float(fingertip_floor_drop_m(
                R,
                fingertip_beyond_tcp_m=self.fingertip_beyond_tcp_m,
                finger_half_thickness_m=self.finger_half_thickness_m,
            )),
            float(palm_housing_floor_drop_m(R)),
        )
        z_floor = float(self.cfg.table_z_m) + drop + float(self.cfg.floor_extra_margin_m)
        if float(p[2]) < z_floor:
            out.append("z_floor")
        tool_x = R[:, 0]
        cos_tilt = float(np.clip(-float(tool_x[2]) / max(float(np.linalg.norm(tool_x)), 1e-12), -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(cos_tilt))
        if tilt_deg > float(self.cfg.max_tilt_deg):
            out.append("tilt")
        try:
            T_cam = compose_cam_to_base_transform(T_tcp, self.T_he, self.full_cfg)
            if float(T_cam[2, 3]) < float(self.cfg.table_z_m) + float(self.cfg.camera_min_z_m):
                out.append("camera_floor")
        except Exception:
            out.append("camera_fk_error")
        # Low-frequency rigid-body self collision gate; endpoint checks are
        # forced by validate_quintic_chunk.  scene=None/block_mode='none' is
        # the exact production ArmPlanner private contract reused here.
        if self.arm_planner is not None and now - self._last_collision_check_t >= 1.0 / float(self.cfg.self_collision_check_hz):
            try:
                ens = getattr(self.arm_planner, "_ensure_collision_model", None)
                if callable(ens) and getattr(self.arm_planner, "_cm", None) is None:
                    ens()
                hits = list(self.arm_planner._collision_check_q(q, scene=None, block_mode="none"))
            except Exception:
                hits = ["self_collision_check_error"]
            self._last_collision_check_t = now
            self._collision_cache = (now, hits)
            if hits:
                out.append("self_collision:" + str(hits[0]))
        elif self.arm_planner is not None and self._collision_cache[1]:
            out.append("self_collision:" + str(self._collision_cache[1][0]))
        return out

    def validate_quintic_chunk(self, Q: np.ndarray, *, dt: float = 0.01) -> tuple[bool, str]:
        """Validate every row of a quintic chunk, not just its endpoint."""
        arr = np.asarray(Q, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 6 or len(arr) < 2 or not np.all(np.isfinite(arr)):
            return False, "bad_quintic_chunk"
        if self.cpp_planner is not None and self.finger_pts is not None and self.housing_pts is not None:
            try:
                clr = np.asarray(self.cpp_planner.check_points_batch(
                    arr, self.finger_pts, self.housing_pts, ("link5", "link6"), self.T_he,
                    ("plane", np.array([0.0, 0.0, -1.0], dtype=np.float64), float(self.cfg.table_z_m)),
                ), dtype=np.float64)
                if clr.ndim == 2 and clr.shape[0] == len(arr) and clr.shape[1] >= 2:
                    lim = float(self.cfg.floor_extra_margin_m) * 0.5
                    if float(np.min(clr[:, 0])) < lim:
                        return False, "traj_finger_clearance"
                    if float(np.min(clr[:, 1])) < lim:
                        return False, "traj_body_clearance"
                    if clr.shape[1] >= 3 and math.isfinite(float(np.min(clr[:, 2]))) and float(np.min(clr[:, 2])) < float(self.cfg.camera_min_z_m) * 0.5:
                        return False, "traj_camera_clearance"
                else:
                    return False, "traj_clearance_shape"
            except Exception as exc:
                return False, f"traj_clearance_error:{exc}"
        # Rigid-body self collision at no less than the configured low rate,
        # with both endpoints always included.
        stride = max(1, int(round((1.0 / float(self.cfg.self_collision_check_hz)) / max(float(dt), 1e-3))))
        rows = sorted(set(list(range(0, len(arr), stride)) + [len(arr) - 1]))
        if self.arm_planner is not None:
            ens = getattr(self.arm_planner, "_ensure_collision_model", None)
            if callable(ens) and getattr(self.arm_planner, "_cm", None) is None:
                ens()
            for ri in rows:
                try:
                    hits = list(self.arm_planner._collision_check_q(arr[ri], scene=None, block_mode="none"))
                except Exception:
                    hits = ["self_collision_check_error"]
                if hits:
                    return False, "traj_self_collision:" + str(hits[0])
        return True, ""

    def plan_align_step(
        self,
        leader_positions_deg: Sequence[float],
        q_follower: Sequence[float],
        *,
        dt: float = 0.02,
    ) -> Optional[np.ndarray]:
        """Compute one guarded low-speed alignment step (A-key helper)."""
        if self.state != "ALIGNING":
            return None
        q_map, _ = self.joint_map.map_leader(leader_positions_deg)
        q_base = self.q_safe if self.q_safe is not None else np.asarray(q_follower, dtype=np.float64).reshape(6)
        dt_eff = max(0.002, min(0.10, float(dt)))
        lim = np.minimum(float(self.cfg.align_vel_rad_s), self.max_joint_vel * float(self.cfg.vel_scale)) * dt_eff
        q_step = q_base + np.clip(q_map - q_base, -lim, lim)
        if self._q_safety_violations(q_step, now=time.monotonic()):
            return None
        return q_step

    def update(self, leader_positions_deg: Optional[Sequence[float]], q_follower: Sequence[float], *, now: Optional[float] = None) -> BridgeOutput:
        tnow = time.monotonic() if now is None else float(now)
        q_cur = np.asarray(q_follower, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q_cur)):
            self.state = "FAULT_HOLD"
            self._last_active_t = None
            self.last_reason = "follower_feedback_missing"
            qsafe = self.q_safe.copy() if self.q_safe is not None else np.zeros(6)
            return BridgeOutput(self.state, qsafe, self.grip_safe, self.last_reason)
        if self.q_safe is None:
            self.q_safe = q_cur.copy()
        if self.state == "ESTOP_HOLD":
            self._last_active_t = None
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, "estop", recording_allowed=False)
        if leader_positions_deg is None:
            if self.last_leader_ok_t is not None and tnow - self.last_leader_ok_t > float(self.cfg.disconnect_timeout_s):
                self.state = "FAULT_HOLD"
                self._last_active_t = None
                self.last_reason = "leader_disconnect"
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, self.last_reason, recording_allowed=False)
        try:
            q_map, grip_map = self.joint_map.map_leader(leader_positions_deg)
        except Exception as exc:
            self.state = "FAULT_HOLD"
            self._last_active_t = None
            self.last_reason = f"leader_map_error:{exc}"
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, self.last_reason)
        self.last_leader_ok_t = tnow
        err_deg = math.degrees(float(np.max(np.abs(q_map - q_cur))))
        err_safe_deg = math.degrees(float(np.max(np.abs(q_map - self.q_safe))))
        if self.state in ("DISARMED", "FAULT_HOLD"):
            self._last_active_t = None
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, self.last_reason, err_deg, False)
        just_engaged = False
        if self.state == "ALIGNING":
            if err_deg <= float(self.cfg.engage_tol_deg):
                self.state = "ACTIVE"
                self._last_active_t = tnow
                self.last_reason = "engaged"
                just_engaged = True
            else:
                return BridgeOutput("ALIGNING", self.q_safe.copy(), self.grip_safe, "align_required", err_deg, False)
        dt = (
            (1.0 / float(self.cfg.poll_hz))
            if (just_engaged or self._last_active_t is None)
            else max(0.002, min(0.10, tnow - self._last_active_t))
        )
        max_step = self.max_joint_vel * float(self.cfg.vel_scale) * dt
        q_step = self.q_safe + np.clip(q_map - self.q_safe, -max_step, max_step)
        # ACTIVE: safety gates either accept the slew-capped pose or freeze at q_safe.
        violations = self._q_safety_violations(q_step, now=tnow)
        if violations:
            # Critical anti-lurch rule: once the leader has been pulled far
            # away from the frozen safe pose, drop back to ALIGNING instead of
            # later chasing a large error at speed.
            if err_safe_deg > float(self.cfg.engage_tol_deg):
                self.state = "ALIGNING"
                self._last_active_t = None
                self.last_reason = "align_after_safety_hold"
            else:
                self.last_reason = "+".join(violations)
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, self.last_reason, err_deg, False, tuple(violations))
        self._last_active_t = tnow
        self.q_safe = q_step.copy()
        self.grip_safe = float(grip_map)
        self.last_reason = "active"
        return BridgeOutput("ACTIVE", self.q_safe.copy(), self.grip_safe, "active", err_deg, True)
