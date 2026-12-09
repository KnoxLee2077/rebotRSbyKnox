"""L3 reBot Arm 102 leader→follower teleoperation safety bridge (20261203-01).

The module is hardware-agnostic: the serial servo bus is injected/lazily
imported, all spatial gates are pure Python calls into already-validated L1/L3
planning primitives, and no feedback failure is ever replaced by a synthetic
zero pose.  It deliberately does not import lerobot.
"""
from __future__ import annotations

import copy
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
    from .hand_servo_core import OneEuroFilter
except ImportError:  # pragma: no cover
    from base_frame_grasp import fingertip_floor_drop_m, palm_housing_floor_drop_m
    from camera_utils import compose_cam_to_base_transform
    from hand_servo_core import OneEuroFilter

TELEOP_STATES = ("DISARMED", "ALIGNING", "ACTIVE", "FAULT_HOLD", "ESTOP_HOLD")
FASHIONSTAR_STOP_MODE_UNLOCK = 0x10
FASHIONSTAR_STOP_MODE_DAMPING = 0x12
FASHIONSTAR_STATUS_EXECUTING_BIT = 0x01
MAX_LEADER_DAMPING_MW = 5000


def normalize_leader_damping_mw(raw: Any) -> tuple[int, ...]:
    """Normalize FashionStar leader damping power (mW) into a 7-tuple [J1..J6, gripper]."""
    if raw is None:
        return (0, 0, 0, 0, 0, 0, 0)
    if isinstance(raw, bool):
        raise ValueError(f"teleop.leader_damping_power_mw cannot be bool, got {raw!r}")
    if isinstance(raw, int):
        v = int(raw)
        if not (0 <= v <= MAX_LEADER_DAMPING_MW):
            raise ValueError(
                f"teleop.leader_damping_power_mw must be in [0, {MAX_LEADER_DAMPING_MW}], got {raw!r}"
            )
        return (v, v, v, v, v, v, 0)
    if isinstance(raw, (list, tuple)):
        if len(raw) not in (6, 7):
            raise ValueError(
                f"teleop.leader_damping_power_mw list must have length 6 or 7, got {len(raw)}"
            )
        vals: list[int] = []
        for idx, item in enumerate(raw):
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(
                    f"teleop.leader_damping_power_mw[{idx}] must be int, got {item!r}"
                )
            iv = int(item)
            if not (0 <= iv <= MAX_LEADER_DAMPING_MW):
                raise ValueError(
                    f"teleop.leader_damping_power_mw[{idx}] must be in [0, {MAX_LEADER_DAMPING_MW}], got {item!r}"
                )
            vals.append(iv)
        if len(vals) == 6:
            vals.append(0)
        return tuple(vals)
    raise ValueError(f"teleop.leader_damping_power_mw invalid: {raw!r}")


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
    max_joint_vel: Optional[tuple[float, ...]] = None
    cruise_brake_mode: bool = False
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
    gripper_leader_open_ratio: float = 1.0
    gripper_open_max_rad: Optional[float] = None
    leader_damping_power_mw: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0)
    leader_filter_alpha: float = 1.0
    leader_deadzone_deg: float = 0.0
    soft_deadzone_enabled: bool = True
    leader_one_euro_min_cutoff: float = 0.0
    leader_one_euro_beta: float = 0.0
    chunk_min_duration_s: float = 0.08
    wall_slide_mode: bool = False
    max_lead_deg: float = 0.0
    max_tcp_vel_m_s: float = 0.0
    max_joint_acc_arm: float = 0.0
    max_joint_acc_wrist: float = 0.0
    hover_lock_arm_deg: float = 0.0
    hover_lock_wrist_deg: float = 0.0
    hover_lock_hold_s: float = 0.25
    pinch_hold_s: float = 0.0
    pinch_trigger_deg_s: float = 15.0
    pinch_release_ramp_s: float = 0.10
    precision_scale: float = 0.40
    # 20261209-01 T2: per-axis joint-space clutch offset caps (deg). J2/J3 get
    # tighter caps than the other axes (real URDF low side-grasp needs
    # ~-61deg/+83deg, so a flat small cap would false-reject).
    clutch_max_offset_deg: tuple[float, ...] = (95.0, 65.0, 65.0, 95.0, 95.0, 95.0)
    ready_pose_j1_deg: Optional[float] = None


def build_teleop_ready_pose(
    base_ready_pose: Optional[dict[str, Any]],
    ready_pose_j1_deg: Optional[float],
) -> dict[str, Any]:
    """Return a teleop-only copy of robot.ready_pose rotated in XY/yaw to ready_pose_j1_deg."""
    out = dict(base_ready_pose or {})
    if ready_pose_j1_deg is None:
        return out
    if isinstance(ready_pose_j1_deg, bool) or not math.isfinite(float(ready_pose_j1_deg)):
        raise ValueError(f"teleop.ready_pose_j1_deg must be finite in [-165, 165], got {ready_pose_j1_deg!r}")
    j1_deg = float(ready_pose_j1_deg)
    if not (-165.0 <= j1_deg <= 165.0):
        raise ValueError(f"teleop.ready_pose_j1_deg must be in [-165, 165], got {ready_pose_j1_deg!r}")
    x0 = float(out.get("x", 0.271892))
    y0 = float(out.get("y", -0.126785))
    radius = math.hypot(x0, y0)
    if radius < 1e-6:
        radius = 0.30
        az0 = 0.0
    else:
        az0 = math.atan2(y0, x0)
    az_new = -math.radians(j1_deg)
    yaw0 = float(out.get("yaw", az0))
    rel_yaw = 0.0 if abs(yaw0 - az0) < 1e-4 else (yaw0 - az0)
    out["x"] = float(round(radius * math.cos(az_new), 6))
    out["y"] = float(round(radius * math.sin(az_new), 6))
    out["yaw"] = float(round(az_new + rel_yaw, 10))
    return out


def with_teleop_ready_pose(
    cfg: dict[str, Any],
    tc: Optional[TeleopConfig] = None,
) -> dict[str, Any]:
    """Apply teleop-only ready_pose_j1_deg on a deep copy without mutating global robot.ready_pose."""
    if tc is None:
        tc = parse_teleop_config((cfg.get("teleop") or {}) if isinstance(cfg, dict) else {})
    if tc.ready_pose_j1_deg is None:
        return cfg
    out = copy.deepcopy(cfg)
    rob = out.setdefault("robot", {})
    rob["ready_pose"] = build_teleop_ready_pose(rob.get("ready_pose"), tc.ready_pose_j1_deg)
    return out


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
    wall_slide = r.get("wall_slide_mode", False)
    if not isinstance(wall_slide, bool):
        raise ValueError(f"teleop.wall_slide_mode must be bool, got {wall_slide!r}")
    cruise_brake = r.get("cruise_brake_mode", False)
    if not isinstance(cruise_brake, bool):
        raise ValueError(f"teleop.cruise_brake_mode must be bool, got {cruise_brake!r}")
    soft_deadzone = r.get("soft_deadzone_enabled", True)
    if not isinstance(soft_deadzone, bool):
        raise ValueError(f"teleop.soft_deadzone_enabled must be bool, got {soft_deadzone!r}")
    mjv_raw = r.get("max_joint_vel", None)
    mjv_parsed: Optional[tuple[float, ...]] = None
    if mjv_raw is not None:
        if not isinstance(mjv_raw, (list, tuple)) or len(mjv_raw) != 6:
            raise ValueError(f"teleop.max_joint_vel must be null or length-6 list, got {mjv_raw!r}")
        mjv_list: list[float] = []
        for idx, item in enumerate(mjv_raw):
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise ValueError(f"teleop.max_joint_vel[{idx}] invalid: {item!r}")
            fv = float(item)
            if not (0.20 <= fv <= 2.50):
                raise ValueError(f"teleop.max_joint_vel[{idx}] must be in [0.20, 2.50], got {item!r}")
            mjv_list.append(fv)
        mjv_parsed = tuple(mjv_list)
    g_max_raw = r.get("gripper_open_max_rad", None)
    g_max: Optional[float] = None
    if g_max_raw is not None:
        g_max = _num(r, "gripper_open_max_rad", 4.75, 0.5, 5.3)
    rp_j1_raw = r.get("ready_pose_j1_deg", None)
    rp_j1: Optional[float] = None
    if rp_j1_raw is not None:
        rp_j1 = _num(r, "ready_pose_j1_deg", 86.3, -165.0, 165.0)
    cmo_raw = r.get("clutch_max_offset_deg", None)
    cmo = (95.0, 65.0, 65.0, 95.0, 95.0, 95.0)
    if cmo_raw is not None:
        if not isinstance(cmo_raw, (list, tuple)) or len(cmo_raw) != 6:
            raise ValueError(f"teleop.clutch_max_offset_deg must be a length-6 list, got {cmo_raw!r}")
        cmo_list: list[float] = []
        for idx, item in enumerate(cmo_raw):
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise ValueError(f"teleop.clutch_max_offset_deg[{idx}] invalid: {item!r}")
            fv = float(item)
            if not (5.0 <= fv <= 180.0):
                raise ValueError(f"teleop.clutch_max_offset_deg[{idx}] must be in [5.0, 180.0], got {item!r}")
            cmo_list.append(fv)
        cmo = tuple(cmo_list)
    return TeleopConfig(
        enabled=enabled, episode_scope=scope, gripper_mode=gm,
        leader_port=port.strip(), leader_baudrate=int(baud),
        map_path=str(r.get("map_path", TeleopConfig.map_path)),
        poll_hz=poll, record_fps=rec,
        vel_scale=_num(r, "vel_scale", 0.35, 0.10, 1.0),
        max_joint_vel=mjv_parsed,
        cruise_brake_mode=cruise_brake,
        engage_tol_deg=_num(r, "engage_tol_deg", 8.0, 1.0, 20.0),
        align_vel_rad_s=_num(r, "align_vel_rad_s", 0.35, 0.05, 0.80),
        disconnect_timeout_s=_num(r, "disconnect_timeout_s", 0.10, 0.02, 1.0),
        table_z_m=_num(r, "table_z_m", 0.0, -0.20, 0.20),
        floor_extra_margin_m=_num(r, "floor_extra_margin_m", 0.04, 0.0, 0.15),
        camera_min_z_m=_num(r, "camera_min_z_m", 0.08, 0.03, 0.20),
        max_tilt_deg=_num(r, "max_tilt_deg", 75.0, 20.0, 175.0),
        joint_margin_deg=_num(r, "joint_margin_deg", 5.0, 0.0, 20.0),
        self_collision_check_hz=_num(r, "self_collision_check_hz", 10.0, 1.0, 60.0),
        j1_min_active_vel_rad_s=_num(r, "j1_min_active_vel_rad_s", 0.25, 0.10, 1.20),
        gripper_move_tau_limit_nm=_num(r, "gripper_move_tau_limit_nm", 1.50, 0.30, 3.50),
        gripper_hold_tau_limit_nm=_num(r, "gripper_hold_tau_limit_nm", 0.80, 0.30, 3.50),
        gripper_kp=_num(r, "gripper_kp", 4.0, 0.1, 15.0),
        gripper_kd=_num(r, "gripper_kd", 0.20, 0.0, 2.0),
        gripper_hold_err_rad=_num(r, "gripper_hold_err_rad", 0.15, 0.01, 1.0),
        gripper_open_stall_ticks=int(stall),
        gripper_leader_open_ratio=_num(r, "gripper_leader_open_ratio", 1.0, 0.35, 1.0),
        gripper_open_max_rad=g_max,
        leader_damping_power_mw=normalize_leader_damping_mw(r.get("leader_damping_power_mw", 0)),
        leader_filter_alpha=_num(r, "leader_filter_alpha", 1.0, 0.05, 1.0),
        leader_deadzone_deg=_num(r, "leader_deadzone_deg", 0.0, 0.0, 5.0),
        soft_deadzone_enabled=soft_deadzone,
        leader_one_euro_min_cutoff=_num(r, "leader_one_euro_min_cutoff", 0.0, 0.0, 20.0),
        leader_one_euro_beta=_num(r, "leader_one_euro_beta", 0.0, 0.0, 20.0),
        chunk_min_duration_s=_num(r, "chunk_min_duration_s", 0.08, 0.04, 0.50),
        wall_slide_mode=wall_slide,
        max_lead_deg=_num(r, "max_lead_deg", 0.0, 0.0, 25.0),
        max_tcp_vel_m_s=_num(r, "max_tcp_vel_m_s", 0.0, 0.0, 1.50),
        max_joint_acc_arm=_num(r, "max_joint_acc_arm", 0.0, 0.0, 6.0),
        max_joint_acc_wrist=_num(r, "max_joint_acc_wrist", 0.0, 0.0, 8.0),
        hover_lock_arm_deg=_num(r, "hover_lock_arm_deg", 0.0, 0.0, 5.0),
        hover_lock_wrist_deg=_num(r, "hover_lock_wrist_deg", 0.0, 0.0, 5.0),
        hover_lock_hold_s=_num(r, "hover_lock_hold_s", 0.25, 0.05, 2.0),
        pinch_hold_s=_num(r, "pinch_hold_s", 0.0, 0.0, 1.0),
        pinch_trigger_deg_s=_num(r, "pinch_trigger_deg_s", 15.0, 2.0, 60.0),
        pinch_release_ramp_s=_num(r, "pinch_release_ramp_s", 0.10, 0.0, 0.50),
        precision_scale=_num(r, "precision_scale", 0.40, 0.10, 1.0),
        clutch_max_offset_deg=cmo,
        ready_pose_j1_deg=rp_j1,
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

    @staticmethod
    def unwrap_continuous_deg(angle_deg: float, ref_deg: float) -> float:
        """Unwrap ``angle_deg`` onto the 360° branch closest to ``ref_deg``."""
        return float(ref_deg) + ((float(angle_deg) - float(ref_deg) + 180.0) % 360.0 - 180.0)

    def unwrap_center_deg(
        self,
        joint_idx: int,
        lo_rad: Optional[float] = None,
        hi_rad: Optional[float] = None,
    ) -> float:
        """Leader-side unwrap center matching the follower URDF midpoint.

        For asymmetric joints such as J2/J3 (URDF [0, 180] deg), centering the
        ±180° branch cut on the follower midpoint (+90° for J2, -90° for J3)
        keeps [-270°, +90°] / [-90°, +270°] branch-cut-free so bending past
        ±180° clamps cleanly at the upper limit instead of wrapping 360°.
        """
        row = self.joints[int(joint_idx)]
        if (
            lo_rad is not None
            and hi_rad is not None
            and math.isfinite(float(lo_rad))
            and math.isfinite(float(hi_rad))
            and float(hi_rad) > float(lo_rad)
        ):
            mid_rad = 0.5 * (float(lo_rad) + float(hi_rad))
            denom = float(row["direction"]) * float(row["scale"])
            return float(row["leader_zero_deg"]) + math.degrees((mid_rad - float(row["follower_zero_rad"])) / denom)
        return 0.5 * (float(row["leader_range_deg"][0]) + float(row["leader_range_deg"][1]))

    def map_leader(
        self,
        leader_deg: Sequence[float],
        *,
        prev_leader_deg: Optional[Sequence[float]] = None,
        joint_lo: Optional[Sequence[float]] = None,
        joint_hi: Optional[Sequence[float]] = None,
        return_unwrapped: bool = False,
        gripper_open_ratio: float = 1.0,
        gripper_max_rad: Optional[float] = None,
    ) -> Any:
        arr = np.asarray(leader_deg, dtype=np.float64).reshape(-1)
        if arr.shape[0] != 7 or not np.all(np.isfinite(arr)):
            raise ValueError(f"leader_deg must be 7 finite values, got shape {arr.shape}")
        prev = None
        if prev_leader_deg is not None:
            prev = np.asarray(prev_leader_deg, dtype=np.float64).reshape(-1)
            if prev.shape[0] < 6 or not np.all(np.isfinite(prev[:6])):
                prev = None
        q = np.zeros(6, dtype=np.float64)
        unwrapped = np.zeros(6, dtype=np.float64)
        for j in range(6):
            row = self.joints[j]
            if prev is not None:
                a = self.unwrap_continuous_deg(float(arr[j]), float(prev[j]))
            elif joint_lo is not None and joint_hi is not None:
                center = self.unwrap_center_deg(j, float(joint_lo[j]), float(joint_hi[j]))
                a = self.unwrap_continuous_deg(float(arr[j]), center)
            else:
                a = self.unwrap_deg(float(arr[j]), row["leader_range_deg"])
            unwrapped[j] = a
            q[j] = float(row["follower_zero_rad"]) + float(row["direction"]) * float(row["scale"]) * math.radians(a - float(row["leader_zero_deg"]))
        row = self.joints[6]
        closed = float(row.get("leader_closed_deg", row["leader_range_deg"][0]))
        open_ = float(row.get("leader_open_deg", row["leader_range_deg"][1]))
        a = self.unwrap_deg(float(arr[6]), [min(closed, open_), max(closed, open_)])
        denom = open_ - closed
        if abs(denom) < 25.0:
            raise ValueError("gripper leader measured travel must be >= 25 deg")
        eff_open_ratio = float(gripper_open_ratio)
        if not math.isfinite(eff_open_ratio) or not (0.35 <= eff_open_ratio <= 1.0):
            raise ValueError(f"gripper_open_ratio must be finite in [0.35, 1.0], got {gripper_open_ratio!r}")
        ratio = float(np.clip((a - closed) / (denom * eff_open_ratio), 0.0, 1.0))
        lo, hi = min(float(row["follower_limit_rad"][0]), float(row["follower_limit_rad"][1])), max(float(row["follower_limit_rad"][0]), float(row["follower_limit_rad"][1]))
        if gripper_max_rad is not None:
            gmax = float(gripper_max_rad)
            if not math.isfinite(gmax) or gmax <= lo:
                raise ValueError(f"gripper_max_rad must be finite > {lo}, got {gripper_max_rad!r}")
            hi = min(hi, gmax)
        grip = float(np.clip(lo + ratio * (hi - lo), lo, hi))
        if return_unwrapped:
            return q, grip, unwrapped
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

    def __init__(
        self,
        port: str,
        baudrate: int,
        joint_ids: Sequence[int],
        *,
        bus: Any = None,
        damping_power_mw: Any = 0,
    ) -> None:
        self.port = str(port)
        self.baudrate = int(baudrate)
        self.joint_ids = [int(v) for v in joint_ids]
        if len(self.joint_ids) != 7:
            raise ValueError("LeaderArmReader requires exactly 7 joint ids")
        self.damping_power_mw = normalize_leader_damping_mw(damping_power_mw)
        self._bus = bus
        self._owns_bus = bus is None
        self.connected = False

    def apply_damping(self, damping_power_mw: Any = None) -> tuple[int, ...]:
        if damping_power_mw is not None:
            self.damping_power_mw = normalize_leader_damping_mw(damping_power_mw)
        if self._bus is None:
            raise RuntimeError("leader servo bus is not initialized")
        if any(p > 0 for p in self.damping_power_mw):
            if not callable(getattr(self._bus, "set_stop_mode", None)):
                raise RuntimeError("leader servo bus does not support set_stop_mode for damping")
        for sid, p in zip(self.joint_ids, self.damping_power_mw):
            if p > 0:
                # FashionStar 0x12 uses power in mW; power==0 falls back to max
                # internal limit in firmware, so only positive powers use 0x12.
                self._bus.set_stop_mode(sid, FASHIONSTAR_STOP_MODE_DAMPING, int(p))
            else:
                self._bus.unlock(sid)
            if self._owns_bus:
                time.sleep(0.01)
        return self.damping_power_mw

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
        if any(p > 0 for p in self.damping_power_mw):
            self.apply_damping()
        self.connected = True

    def read(self) -> LeaderSample:
        if not self.connected or self._bus is None:
            return LeaderSample(False, None, time.monotonic(), "not_connected")
        try:
            res = self._bus.sync_monitor(list(self.joint_ids))
            vals: list[float] = []
            for idx, sid in enumerate(self.joint_ids):
                mon = res.get(sid) if isinstance(res, dict) else None
                if mon is None:
                    return LeaderSample(False, None, time.monotonic(), f"servo_{sid}_no_response")
                if getattr(mon, "reliable", True) is False:
                    # motorbridge_smart_servo's glitch filter freezes mon.angle_deg
                    # at the previous non-zero value and marks reliable=False when
                    # a live servo enters ~[-0.25, +0.25] deg; verify directly with
                    # read_raw_angle and accept only finite near-zero live angles.
                    # FashionStar 0x12 damping keeps status BIT0 (0x01 = executing)
                    # active during normal operation; fault flags remain BIT1..BIT7.
                    try:
                        st = int(getattr(mon, "status", 0) or 0)
                        damped = self.damping_power_mw[idx] > 0
                        status_ok = ((st & ~FASHIONSTAR_STATUS_EXECUTING_BIT) == 0) if damped else (st == 0)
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
            if self.connected and any(p > 0 for p in self.damping_power_mw):
                for sid in self.joint_ids:
                    try:
                        self._bus.unlock(sid)
                    except Exception:
                        pass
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
        if cfg.max_joint_vel is not None:
            mjv = np.asarray(cfg.max_joint_vel, dtype=np.float64).reshape(6)
        else:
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
        cbox = (self.full_cfg.get("scene_3d") or {}).get("camera_box_tcp") or {}
        raw_size = cbox.get("size_m", (0.045, 0.098, 0.042))
        raw_off = cbox.get("center_offset_from_cam_m", (-0.008, 0.0, 0.004))
        size_arr = np.asarray(raw_size, dtype=np.float64).reshape(-1)
        off_arr = np.asarray(raw_off, dtype=np.float64).reshape(-1)
        if size_arr.size != 3 or not np.all(np.isfinite(size_arr)) or np.any(size_arr <= 0.0):
            raise ValueError(f"scene_3d.camera_box_tcp.size_m must be 3 positive finite numbers, got {raw_size!r}")
        if off_arr.size != 3 or not np.all(np.isfinite(off_arr)):
            raise ValueError(f"scene_3d.camera_box_tcp.center_offset_from_cam_m must be 3 finite numbers, got {raw_off!r}")
        self._cam_box_offset = off_arr.copy()
        hx, hy, hz = 0.5 * size_arr
        self._cam_box_local_corners = np.array([
            [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
            [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
        ], dtype=np.float64)
        self.state = "DISARMED"
        self.q_safe: Optional[np.ndarray] = None
        self._q_filt: Optional[np.ndarray] = None
        self._one_euro: Optional[OneEuroFilter] = (
            OneEuroFilter(
                min_cutoff=float(cfg.leader_one_euro_min_cutoff),
                beta=float(cfg.leader_one_euro_beta),
                d_cutoff=1.0,
            )
            if float(cfg.leader_one_euro_min_cutoff) > 0.0
            else None
        )
        self._prev_unwrapped_deg: Optional[np.ndarray] = None
        self._axis_moving: np.ndarray = np.zeros(6, dtype=bool)
        self._axis_still_since: np.ndarray = np.zeros(6, dtype=np.float64)
        self._prev_grip_map: Optional[float] = None
        self._prev_grip_raw_deg: Optional[float] = None
        self._pinch_hold_until: float = 0.0
        self.precision_mode: bool = False
        self._prec_leader_anchor: Optional[np.ndarray] = None
        self._prec_follower_anchor: Optional[np.ndarray] = None
        self._last_q_map: Optional[np.ndarray] = None
        self.last_qd_target: np.ndarray = np.zeros(6, dtype=np.float64)
        self._prev_q_target: Optional[np.ndarray] = None
        self.grip_safe = 0.0
        # 20261209-01 T2: joint-space clutch mirror of the C++ TeleopCore state.
        # clutch_braking stays False here — the Python backend performs the
        # soft-brake externally via the stream cut in TeleopCollectSession.
        self.clutch_braking = False
        self.clutch_engaged = False
        self.clutch_offset_active = False
        self.clutch_offset_rad = np.zeros(6, dtype=np.float64)
        self.clutch_pause_start_t: Optional[float] = None
        self._clutch_cap_rad = np.radians(
            np.asarray(cfg.clutch_max_offset_deg, dtype=np.float64).reshape(6)
        )
        self.last_leader_ok_t: Optional[float] = None
        self._last_active_t: Optional[float] = None
        self.last_reason = "disarmed"
        self._last_collision_check_t = 0.0
        self._collision_cache: tuple[float, list[str], Optional[np.ndarray]] = (0.0, [], None)

    def map_leader_continuous(
        self,
        leader_positions_deg: Sequence[float],
        *,
        update_state: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Map leader angles with URDF-centered continuous unwrapping (no ±180° flip)."""
        q_map, grip_map, unwrapped = self.joint_map.map_leader(
            leader_positions_deg,
            prev_leader_deg=self._prev_unwrapped_deg,
            joint_lo=self.lo,
            joint_hi=self.hi,
            return_unwrapped=True,
            gripper_open_ratio=float(self.cfg.gripper_leader_open_ratio),
            gripper_max_rad=self.cfg.gripper_open_max_rad,
        )
        if update_state:
            self._prev_unwrapped_deg = unwrapped
        return q_map, grip_map

    def _reset_filters(self) -> None:
        self._q_filt = None
        if self._one_euro is not None:
            self._one_euro.reset()
        self._axis_moving[:] = False
        self._axis_still_since[:] = 0.0
        self._prev_grip_map = None
        self._prev_grip_raw_deg = None
        self._pinch_hold_until = 0.0
        self.precision_mode = False
        self._prec_leader_anchor = None
        self._prec_follower_anchor = None
        self.last_qd_target[:] = 0.0
        self._prev_q_target = None

    def _reset_clutch(self) -> None:
        self.clutch_braking = False
        self.clutch_engaged = False
        self.clutch_offset_active = False
        self.clutch_offset_rad[:] = 0.0
        self.clutch_pause_start_t = None

    def offset_within_cap(self, off: Sequence[float]) -> bool:
        arr = np.asarray(off, dtype=np.float64).reshape(6)
        return bool(np.all(np.abs(arr) <= self._clutch_cap_rad + 1e-9))

    def set_clutch(self, engaged: bool, *, now: Optional[float] = None) -> tuple[bool, str]:
        """Clutch key (V): brake-and-freeze follower tracking in ACTIVE, or
        release back to 1:1 relative following with a re-anchored offset."""
        if engaged:
            if self.state == "ACTIVE" and not self.clutch_engaged and not self.clutch_braking:
                # CLUTCH_BRAKE: keep recording through the brake curve; the
                # session stream cut decelerates and clutch_mark_settled latches.
                self.clutch_braking = True
                return True, "clutch_brake"
            return False, "not_active"
        if self.clutch_braking or self.clutch_engaged:
            if self.q_safe is None or self._last_q_map is None:
                return False, "leader_map_missing"
            cand = self.q_safe - self._last_q_map
            if not self.offset_within_cap(cand):
                over = ", ".join(
                    f"J{j + 1}={math.degrees(float(cand[j])):+.1f}deg"
                    for j in range(6)
                    if abs(float(cand[j])) > float(self._clutch_cap_rad[j])
                )
                return False, f"offset_over_cap:{over}"
            self.clutch_offset_rad = cand.astype(np.float64, copy=True)
            self.clutch_offset_active = True
            self.clutch_pause_start_t = None
            self.clutch_braking = False
            self.clutch_engaged = False
            if self.precision_mode:
                self._prec_leader_anchor = self.q_safe.copy()
                self._prec_follower_anchor = self.q_safe.copy()
            if self._one_euro is not None:
                self._one_euro.reset()
            self._prev_q_target = None
            self.last_qd_target[:] = 0.0
            self._axis_moving[:] = False
            self._axis_still_since[:] = 0.0
            self._last_active_t = None
            return True, "clutch_resume"
        return False, "not_engaged"

    def clutch_mark_settled(self, *, now: Optional[float] = None) -> bool:
        """CLUTCH_BRAKE → CLUTCH_HOLD once the stream reports a full stop."""
        if self.clutch_braking and self.state == "ACTIVE":
            self.clutch_braking = False
            self.clutch_engaged = True
            self.clutch_pause_start_t = time.monotonic() if now is None else float(now)
            return True
        return False

    def toggle_clutch(self, *, now: Optional[float] = None) -> tuple[bool, str]:
        return self.set_clutch(not (self.clutch_engaged or self.clutch_braking), now=now)

    def engage_relative(self) -> tuple[bool, str]:
        """Relative takeover from ALIGNING (V while not engaged): skip the
        absolute >=tol re-align, clamped by per-axis offset caps."""
        if self.state != "ALIGNING":
            return False, "not_aligning"
        if self.q_safe is None or self._last_q_map is None:
            return False, "leader_map_missing"
        viols = self._q_safety_violations(self.q_safe, now=time.monotonic())
        hard = [v for v in viols if v in ("fk_error", "camera_fk_error", "joint_limit") or v.startswith("self_collision")]
        if hard:
            return False, f"hard_violation:{hard[0]}"
        cand = self.q_safe - self._last_q_map
        if not self.offset_within_cap(cand):
            over = ", ".join(
                f"J{j + 1}={math.degrees(float(cand[j])):+.1f}deg"
                for j in range(6)
                if abs(float(cand[j])) > float(self._clutch_cap_rad[j])
            )
            return False, f"offset_over_cap:{over}"
        self.clutch_offset_rad = cand.astype(np.float64, copy=True)
        self.clutch_offset_active = True
        self.clutch_pause_start_t = None
        self._reset_filters()
        self.state = "ACTIVE"
        self._last_active_t = None
        self.last_reason = "engaged_relative"
        return True, "engaged_relative"

    def toggle_precision_mode(self, enable: Optional[bool] = None) -> bool:
        """Toggle C-key relative motion scaling (e.g., 0.40x fine positioning)."""
        target = (not self.precision_mode) if enable is None else bool(enable)
        if target:
            if self.state != "ACTIVE" or self.q_safe is None or self._last_q_map is None:
                self.precision_mode = False
                return False
            self.precision_mode = True
            self._prec_leader_anchor = self._last_q_map.copy() + self.clutch_offset_rad
            self._prec_follower_anchor = self.q_safe.copy()
            self._axis_moving[:] = False
            self._axis_still_since[:] = 0.0
            if self._one_euro is not None:
                self._one_euro.reset()
            return True
        self.precision_mode = False
        self._prec_leader_anchor = None
        self._prec_follower_anchor = None
        self.last_qd_target[:] = 0.0
        self._prev_q_target = None
        if self._one_euro is not None:
            self._one_euro.reset()
        return False

    def arm(self, q_follower: Sequence[float]) -> None:
        q = np.asarray(q_follower, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q)):
            raise ValueError("cannot arm teleop bridge without finite follower pose")
        self.q_safe = q.copy()
        self._reset_filters()
        self._reset_clutch()
        self.state = "ALIGNING"
        self._last_active_t = None
        self.last_reason = "align_required"

    def disarm(self) -> None:
        self.state = "DISARMED"
        self._reset_filters()
        self._reset_clutch()
        self._prev_unwrapped_deg = None

    def estop(self) -> None:
        self.state = "ESTOP_HOLD"
        self._reset_filters()
        self._reset_clutch()
        self._prev_unwrapped_deg = None
        self.last_reason = "estop"

    def clear_estop(self) -> None:
        if self.state == "ESTOP_HOLD":
            self.state = "ALIGNING"
            self._reset_filters()
            self._reset_clutch()
            self._prev_unwrapped_deg = None
            self.last_reason = "align_required"

    def _camera_box_corners_z(self, T_tcp: np.ndarray) -> np.ndarray:
        R = T_tcp[:3, :3]
        center_tcp = self.T_he[:3, 3] + self._cam_box_offset
        c_w_z = float(R[2, :] @ center_tcp + T_tcp[2, 3])
        return self._cam_box_local_corners @ R[2, :] + c_w_z

    def _eval_safety(self, q: np.ndarray, *, now: float = 0.0) -> tuple[list[str], float, float]:
        out: list[str] = []
        margin = math.radians(float(self.cfg.joint_margin_deg))
        if np.any(q < self.lo + margin) or np.any(q > self.hi - margin):
            out.append("joint_limit")
        try:
            T_tcp = np.asarray(self.fk_tcp_fn(q), dtype=np.float64).reshape(4, 4)
        except Exception:
            return out + ["fk_error"], -1.0, float("nan")
        if not np.all(np.isfinite(T_tcp)):
            return out + ["fk_error"], -1.0, float("nan")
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
        tip_z = float(p[2]) - z_floor
        if float(p[2]) < z_floor:
            out.append("z_floor")
        tool_x = R[:, 0]
        cos_tilt = float(np.clip(-float(tool_x[2]) / max(float(np.linalg.norm(tool_x)), 1e-12), -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(cos_tilt))
        if tilt_deg > float(self.cfg.max_tilt_deg):
            out.append("tilt")
        c3 = -1.0
        try:
            T_cam = compose_cam_to_base_transform(T_tcp, self.T_he, self.full_cfg)
            c3 = float(T_cam[2, 3]) - (float(self.cfg.table_z_m) + float(self.cfg.camera_min_z_m))
            if float(T_cam[2, 3]) < float(self.cfg.table_z_m) + float(self.cfg.camera_min_z_m):
                out.append("camera_floor")
        except Exception:
            out.append("camera_fk_error")
        cam_box_min_z = float(np.min(self._camera_box_corners_z(T_tcp)))
        floor_lim = float(self.cfg.table_z_m) + float(self.cfg.floor_extra_margin_m)
        if cam_box_min_z < floor_lim:
            out.append("camera_box_floor")
        # Low-frequency rigid-body self collision gate; endpoint checks are
        # forced by validate_quintic_chunk.  scene=None/block_mode='none' is
        # the exact production ArmPlanner private contract reused here.
        if self.arm_planner is not None:
            period_c = 1.0 / float(self.cfg.self_collision_check_hz)
            moved_out = bool(
                self._collision_cache[1]
                and self._collision_cache[2] is not None
                and float(np.max(np.abs(q - self._collision_cache[2]))) > math.radians(0.5)
            )
            if (now - self._last_collision_check_t >= period_c) or moved_out:
                try:
                    ens = getattr(self.arm_planner, "_ensure_collision_model", None)
                    if callable(ens) and getattr(self.arm_planner, "_cm", None) is None:
                        ens()
                    hits = list(self.arm_planner._collision_check_q(q, scene=None, block_mode="none"))
                except Exception:
                    hits = ["self_collision_check_error"]
                self._last_collision_check_t = now
                self._collision_cache = (now, hits, np.asarray(q, dtype=np.float64).copy())
                if hits:
                    out.append("self_collision:" + str(hits[0]))
            elif self._collision_cache[1]:
                out.append("self_collision:" + str(self._collision_cache[1][0]))
        min_clear = min(tip_z, cam_box_min_z - floor_lim, c3)
        return out, float(min_clear), float(tilt_deg)

    def _q_safety_violations(self, q: np.ndarray, now: float = 0.0) -> list[str]:
        return self._eval_safety(q, now=now)[0]

    @staticmethod
    def _soft_escape_allowed(viols: list[str], clear_before: float, clear_after: float,
                             tilt_before: float, tilt_after: float, min_delta: float = 1e-6) -> bool:
        soft_floor = ("z_floor", "camera_floor", "camera_box_floor")
        has_floor = any(v in soft_floor for v in viols)
        has_tilt = "tilt" in viols
        if not (has_floor or has_tilt):
            return False
        if any(v not in (*soft_floor, "tilt") for v in viols):
            return False
        if has_floor and (not math.isfinite(clear_before) or not math.isfinite(clear_after) or clear_after <= clear_before + min_delta):
            return False
        if has_tilt and (not math.isfinite(tilt_before) or not math.isfinite(tilt_after) or tilt_after >= tilt_before - 1e-9):
            return False
        return True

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
        lim_box = float(self.cfg.table_z_m) + 0.5 * float(self.cfg.floor_extra_margin_m)
        try:
            z_samples = [
                float(np.min(self._camera_box_corners_z(
                    np.asarray(self.fk_tcp_fn(arr[ri]), dtype=np.float64).reshape(4, 4)
                )))
                for ri in rows
            ]
        except Exception as exc:
            return False, f"traj_camera_box_error:{exc}"
        z0, z_end = z_samples[0], z_samples[-1]
        if z0 >= lim_box:
            if min(z_samples) < lim_box:
                return False, "traj_camera_box_clearance"
        else:
            if min(z_samples) < z0 - 0.002 or z_end < z0 - 0.0005:
                return False, "traj_camera_box_clearance"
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
        q_map, _ = self.map_leader_continuous(leader_positions_deg, update_state=False)
        if bool(self.cfg.wall_slide_mode):
            margin = math.radians(float(self.cfg.joint_margin_deg))
            q_map = np.clip(q_map, self.lo + margin, self.hi - margin)
        q_base = self.q_safe if self.q_safe is not None else np.asarray(q_follower, dtype=np.float64).reshape(6)
        dt_eff = max(0.002, min(0.10, float(dt)))
        lim = np.minimum(float(self.cfg.align_vel_rad_s), self.max_joint_vel * float(self.cfg.vel_scale)) * dt_eff
        q_step = q_base + np.clip(q_map - q_base, -lim, lim)
        if self._q_safety_violations(q_step, now=time.monotonic()):
            return None
        return q_step

    def _project_safe_step(self, q_base: np.ndarray, q_step: np.ndarray, *, now: float) -> np.ndarray:
        """Project a blocked step onto the nearest safe pose along virtual walls."""
        step_v0, step_clear, step_tilt = self._eval_safety(q_step, now=now)
        if not step_v0:
            return q_step
        base_v, base_clear, base_tilt = self._eval_safety(q_base, now=now)
        soft_bits = ("z_floor", "camera_floor", "camera_box_floor", "tilt")
        if any(v in soft_bits for v in base_v) and self._soft_escape_allowed(
            step_v0, base_clear, step_clear, base_tilt, step_tilt, 1e-6,
        ):
            return q_step
        if "fk_error" in base_v or "camera_fk_error" in base_v:
            return q_base
        dq = q_step - q_base
        lo_s, hi_s = 0.0, 1.0
        q_best = q_base.copy()
        for _ in range(5):
            mid = 0.5 * (lo_s + hi_s)
            cand = q_base + mid * dq
            if not self._q_safety_violations(cand, now=now):
                q_best = cand
                lo_s = mid
            else:
                hi_s = mid
        p_base = np.asarray(self.fk_tcp_fn(q_base), dtype=np.float64)[:3, 3]
        p_step = np.asarray(self.fk_tcp_fn(q_step), dtype=np.float64)[:3, 3]
        dp_want = p_step - p_base
        xy_want = math.hypot(float(dp_want[0]), float(dp_want[1]))
        p_best = np.asarray(self.fk_tcp_fn(q_best), dtype=np.float64)[:3, 3]
        _, _, best_tilt = self._eval_safety(q_best, now=now)
        low_active = any(v in soft_bits for v in base_v)
        for j in (0, 5, 4, 3, 2, 1):
            if abs(float(q_step[j] - q_best[j])) < 1e-9:
                continue
            cand = q_best.copy()
            cand[j] = q_step[j]
            cand_v, _, cand_tilt = self._eval_safety(cand, now=now)
            if cand_v:
                continue
            p_cand = np.asarray(self.fk_tcp_fn(cand), dtype=np.float64)[:3, 3]
            dp_j = p_cand - p_best
            tilt_escape = (
                ("tilt" in base_v or "tilt" in step_v0)
                and math.isfinite(cand_tilt)
                and math.isfinite(best_tilt)
                and cand_tilt <= best_tilt + 1e-3
            )
            if not low_active and not tilt_escape and float(dp_want[2]) <= 0.0 and float(dp_j[2]) > 0.002:
                continue
            if (
                not tilt_escape
                and xy_want > 1e-4
                and float(dp_j[0] * dp_want[0] + dp_j[1] * dp_want[1]) < -0.002 * xy_want - 1e-5
            ):
                continue
            q_best = cand
            p_best = p_cand
            best_tilt = cand_tilt
        return q_best

    def update(self, leader_positions_deg: Optional[Sequence[float]], q_follower: Sequence[float], *, now: Optional[float] = None) -> BridgeOutput:
        tnow = time.monotonic() if now is None else float(now)
        q_cur = np.asarray(q_follower, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q_cur)):
            self.state = "FAULT_HOLD"
            self._q_filt = None
            self._last_active_t = None
            self._reset_clutch()
            self.last_reason = "follower_feedback_missing"
            qsafe = self.q_safe.copy() if self.q_safe is not None else np.zeros(6)
            return BridgeOutput(self.state, qsafe, self.grip_safe, self.last_reason)
        if self.q_safe is None:
            self.q_safe = q_cur.copy()
        if self.state == "ESTOP_HOLD":
            self._q_filt = None
            self._last_active_t = None
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, "estop", recording_allowed=False)
        if leader_positions_deg is None:
            if self.last_leader_ok_t is not None and tnow - self.last_leader_ok_t > float(self.cfg.disconnect_timeout_s):
                self.state = "FAULT_HOLD"
                self._q_filt = None
                self._prev_unwrapped_deg = None
                self._last_active_t = None
                self._reset_clutch()
                self.last_reason = "leader_disconnect"
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, self.last_reason, recording_allowed=False)
        try:
            q_map, grip_map = self.map_leader_continuous(leader_positions_deg, update_state=True)
        except Exception as exc:
            self.state = "FAULT_HOLD"
            self._q_filt = None
            self._prev_unwrapped_deg = None
            self._last_active_t = None
            self._reset_clutch()
            self.last_reason = f"leader_map_error:{exc}"
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, self.last_reason)
        self.last_leader_ok_t = tnow
        self._last_q_map = q_map.copy()
        # 20261209-01 T2: stored clutch offset re-anchors the 1:1 coupling
        # (zero until the first clutch release / relative engage).
        q_clutched = q_map + self.clutch_offset_rad
        q_map_scaled = q_clutched
        if (
            self.precision_mode
            and self.state == "ACTIVE"
            and self._prec_leader_anchor is not None
            and self._prec_follower_anchor is not None
        ):
            sc = float(self.cfg.precision_scale)
            q_map_scaled = self._prec_follower_anchor + sc * (q_clutched - self._prec_leader_anchor)
        q_map_eff = q_map_scaled
        if bool(self.cfg.wall_slide_mode):
            margin = math.radians(float(self.cfg.joint_margin_deg))
            q_map_eff = np.clip(q_map_scaled, self.lo + margin, self.hi - margin)
        err_deg = math.degrees(float(np.max(np.abs(q_map_eff - q_cur))))
        err_safe_deg = math.degrees(float(np.max(np.abs(q_map_eff - self.q_safe))))
        if self.state in ("DISARMED", "FAULT_HOLD"):
            self._reset_filters()
            self._last_active_t = None
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, self.last_reason, err_deg, False)
        # CLUTCH_BRAKE/CLUTCH_HOLD: follower frozen; the map above keeps
        # tracking so a release can re-anchor with zero jump. The brake curve
        # itself keeps recording (stitchable); HOLD pauses recording. Grip
        # stays locked at grip_safe (held-object safety while hands are off).
        if (self.clutch_engaged or self.clutch_braking) and self.state == "ACTIVE":
            return BridgeOutput(
                "ACTIVE", self.q_safe.copy(), self.grip_safe,
                "clutch_hold" if self.clutch_engaged else "clutch_brake",
                err_deg, bool(self.clutch_braking),
            )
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
        q_target = q_map_scaled.copy()
        clamped_walls: list[str] = []
        if bool(self.cfg.wall_slide_mode):
            if np.any(np.abs(q_map_eff - q_target) > 1e-9):
                clamped_walls.append("joint_limit")
                q_target = q_map_eff.copy()
        # Denoise: One-Euro adaptive filter + hysteresis hover lock (or soft
        # deadzone), or legacy deadzone + fixed EMA when One-Euro is off.
        use_hover_lock = (
            float(self.cfg.hover_lock_arm_deg) > 0.0
            or float(self.cfg.hover_lock_wrist_deg) > 0.0
        )
        if self._one_euro is not None:
            if just_engaged or self._one_euro.x is None:
                self._one_euro.reset()
                self._one_euro.filter(self.q_safe, tnow - dt)
            q_target = self._one_euro.filter(q_target, tnow)
            if use_hover_lock and self.q_safe is not None:
                lo_deg = min(float(self.cfg.leader_deadzone_deg), 0.25) if float(self.cfg.leader_deadzone_deg) > 0.0 else 0.20
                lo_rad = math.radians(lo_deg)
                hold_s = float(self.cfg.hover_lock_hold_s)
                for j in range(6):
                    hi_deg = float(self.cfg.hover_lock_arm_deg if j < 3 else self.cfg.hover_lock_wrist_deg)
                    hi_rad = max(lo_rad, math.radians(hi_deg))
                    err_j = float(q_target[j] - self.q_safe[j])
                    aerr = abs(err_j)
                    if not self._axis_moving[j]:
                        if aerr <= hi_rad:
                            q_target[j] = self.q_safe[j]
                        else:
                            self._axis_moving[j] = True
                            self._axis_still_since[j] = tnow
                            q_target[j] = self.q_safe[j] + math.copysign(aerr - hi_rad, err_j)
                    else:
                        if aerr <= lo_rad:
                            q_target[j] = self.q_safe[j]
                            if self._axis_still_since[j] <= 0.0:
                                self._axis_still_since[j] = tnow
                            elif tnow - float(self._axis_still_since[j]) >= hold_s:
                                self._axis_moving[j] = False
                        else:
                            self._axis_still_since[j] = tnow
                            q_target[j] = self.q_safe[j] + math.copysign(aerr - lo_rad, err_j)
            elif float(self.cfg.leader_deadzone_deg) > 0.0 and self.q_safe is not None:
                dz = math.radians(float(self.cfg.leader_deadzone_deg))
                diff = q_target - self.q_safe
                adiff = np.abs(diff)
                q_target = np.where(adiff <= dz, self.q_safe, self.q_safe + np.sign(diff) * (adiff - dz))
        else:
            if float(self.cfg.leader_deadzone_deg) > 0.0 and self.q_safe is not None:
                dz = math.radians(float(self.cfg.leader_deadzone_deg))
                if bool(self.cfg.soft_deadzone_enabled):
                    diff = q_target - self.q_safe
                    adiff = np.abs(diff)
                    q_target = np.where(adiff <= dz, self.q_safe, self.q_safe + np.sign(diff) * (adiff - dz))
                else:
                    q_target = np.where(np.abs(q_target - self.q_safe) < dz, self.q_safe, q_target)
            if float(self.cfg.leader_filter_alpha) < 1.0:
                if self._q_filt is None or just_engaged:
                    self._q_filt = self.q_safe.copy()
                a = float(self.cfg.leader_filter_alpha)
                self._q_filt = a * q_target + (1.0 - a) * self._q_filt
                q_target = self._q_filt.copy()
        # Pinch-hold wrist stabilization: suppress small J4..J6 wrist tremor
        # induced by squeezing/releasing the gripper trigger (continuous soft
        # threshold so intentional >4 deg wrist moves ramp without a step jump).
        if float(self.cfg.pinch_hold_s) > 0.0:
            grow = self.joint_map.joints[6]
            g_closed = float(grow.get("leader_closed_deg", grow["leader_range_deg"][0]))
            g_open = float(grow.get("leader_open_deg", grow["leader_range_deg"][1]))
            grip_raw_deg = self.joint_map.unwrap_deg(
                float(leader_positions_deg[6]), [min(g_closed, g_open), max(g_closed, g_open)]
            )
            ramp_s = float(self.cfg.pinch_release_ramp_s)
            if not just_engaged and self._prev_grip_raw_deg is not None:
                if abs(grip_raw_deg - self._prev_grip_raw_deg) / max(dt, 1e-3) > float(self.cfg.pinch_trigger_deg_s):
                    self._pinch_hold_until = max(
                        self._pinch_hold_until,
                        tnow + float(self.cfg.pinch_hold_s) + ramp_s,
                    )
            self._prev_grip_raw_deg = float(grip_raw_deg)
            self._prev_grip_map = float(grip_map)
            if tnow <= self._pinch_hold_until and self.q_safe is not None:
                if ramp_s > 0.0:
                    rem = max(0.0, self._pinch_hold_until - tnow)
                    scale = min(1.0, rem / ramp_s)
                else:
                    scale = 1.0
                pinch_guard = math.radians(4.0) * scale
                for j in (3, 4, 5):
                    diff_j = float(q_target[j] - self.q_safe[j])
                    adiff_j = abs(diff_j)
                    if adiff_j <= pinch_guard:
                        q_target[j] = self.q_safe[j]
                    else:
                        q_target[j] = self.q_safe[j] + math.copysign(adiff_j - pinch_guard, diff_j)
        # Light gripper trigger tremor deadzone when leader denoising is active.
        grip_eff = float(grip_map)
        if float(self.cfg.leader_deadzone_deg) > 0.0 and not just_engaged:
            if abs(grip_eff - float(self.grip_safe)) < 0.04:
                grip_eff = float(self.grip_safe)
        vmax_eff = self.max_joint_vel * float(self.cfg.vel_scale)
        if self._one_euro is not None and self._one_euro.dx is not None and not just_engaged:
            qd_est = np.clip(np.asarray(self._one_euro.dx, dtype=np.float64).reshape(6), -vmax_eff, vmax_eff)
        elif self._prev_q_target is not None and not just_engaged:
            qd_est = np.clip((q_target - self._prev_q_target) / max(dt, 1e-3), -vmax_eff, vmax_eff)
        else:
            qd_est = np.zeros(6, dtype=np.float64)
        self._prev_q_target = q_target.copy()
        self.last_qd_target = qd_est
        max_step = vmax_eff * dt
        q_base = self.q_safe.copy()
        if float(self.cfg.max_lead_deg) > 0.0:
            # Shed opposite-sign phantom lead immediately on direction reversal
            # (quintic chunk preserves C2 smoothness from the live stream state).
            lead = q_base - q_cur
            want = q_target - q_cur
            reversing = (lead * want) < 0.0
            if np.any(reversing):
                q_base = np.where(reversing, q_cur, q_base)
                if self._q_filt is not None:
                    self._q_filt = np.where(reversing, q_cur, self._q_filt)
        if bool(self.cfg.cruise_brake_mode):
            # In cruise+brake mode the chunk planner enforces exact vmax/amax
            # and appends a verified brake-to-zero tail, so q_step carries the
            # real safety-gated target (bounded by max_lead_deg around q_cur)
            # instead of choking it to a single 20 ms micro-step.
            q_step = q_target.copy()
        else:
            q_step = q_base + np.clip(q_target - q_base, -max_step, max_step)
        if float(self.cfg.max_lead_deg) > 0.0:
            q_anchor = q_base.copy()
            lead_scale = 1.0
            for j in range(6):
                cap_j = max(math.radians(float(self.cfg.max_lead_deg)), float(vmax_eff[j]) * 0.16)
                lo_j = float(q_cur[j]) - cap_j
                hi_j = float(q_cur[j]) + cap_j
                if q_anchor[j] < lo_j:
                    q_anchor[j] = lo_j
                elif q_anchor[j] > hi_j:
                    q_anchor[j] = hi_j
                d_j = float(q_step[j] - q_anchor[j])
                if d_j > 1e-12 and float(q_step[j]) > hi_j:
                    if hi_j - float(q_anchor[j]) > 1e-6:
                        lead_scale = min(lead_scale, (hi_j - float(q_anchor[j])) / d_j)
                    else:
                        q_step[j] = hi_j
                elif d_j < -1e-12 and float(q_step[j]) < lo_j:
                    if float(q_anchor[j]) - lo_j > 1e-6:
                        lead_scale = min(lead_scale, (float(q_anchor[j]) - lo_j) / (-d_j))
                    else:
                        q_step[j] = lo_j
            if lead_scale < 1.0:
                lead_scale = max(0.0, min(1.0, lead_scale))
                q_step = q_anchor + lead_scale * (q_step - q_anchor)
        # ACTIVE: safety gates either accept the slew-capped pose, slide along
        # virtual walls (wall_slide_mode=True), or freeze/realign (legacy).
        violations = self._q_safety_violations(q_step, now=tnow)
        if violations:
            if bool(self.cfg.wall_slide_mode):
                hard_block = any(v == "fk_error" or v.startswith("self_collision") for v in violations)
                if hard_block:
                    self.last_qd_target = np.zeros(6, dtype=np.float64)
                    self.last_reason = "+".join(violations)
                    return BridgeOutput("ACTIVE", self.q_safe.copy(), self.grip_safe, self.last_reason, err_deg, False, tuple(violations))
                proj_base = q_base if not self._q_safety_violations(q_base, now=tnow) else self.q_safe
                q_proj = self._project_safe_step(proj_base, q_step, now=tnow)
                self.last_qd_target = np.clip((q_proj - proj_base) / max(dt, 1e-3), -vmax_eff, vmax_eff)
                self._last_active_t = tnow
                self.q_safe = q_proj.copy()
                if self._q_filt is not None:
                    self._q_filt = q_proj.copy()
                self.grip_safe = grip_eff
                all_walls = tuple(dict.fromkeys(clamped_walls + violations))
                self.last_reason = "wall_slide:" + "+".join(all_walls)
                return BridgeOutput("ACTIVE", self.q_safe.copy(), self.grip_safe, self.last_reason, err_deg, True, all_walls)
            # Critical anti-lurch rule (legacy mode): once the leader has been
            # pulled far away from the frozen safe pose, drop back to ALIGNING.
            if err_safe_deg > float(self.cfg.engage_tol_deg):
                self.state = "ALIGNING"
                self._reset_filters()
                self._last_active_t = None
                self.last_reason = "align_after_safety_hold"
            else:
                self.last_reason = "+".join(violations)
            return BridgeOutput(self.state, self.q_safe.copy(), self.grip_safe, self.last_reason, err_deg, False, tuple(violations))
        self._last_active_t = tnow
        self.q_safe = q_step.copy()
        self.grip_safe = grip_eff
        if clamped_walls:
            self.last_reason = "wall_slide:" + "+".join(clamped_walls)
            return BridgeOutput("ACTIVE", self.q_safe.copy(), self.grip_safe, self.last_reason, err_deg, True, tuple(clamped_walls))
        self.last_reason = "active"
        return BridgeOutput("ACTIVE", self.q_safe.copy(), self.grip_safe, "active", err_deg, True)
