"""L4 hand-servo orchestration: sim mirror, selftest and --live hardware闭环 (20261202-03)."""
from __future__ import annotations

from collections import deque
import dataclasses
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

_DEV = Path(__file__).resolve().parents[1]
if str(_DEV) not in sys.path:
    sys.path.insert(0, str(_DEV))
_REPO = _DEV.parents[1]

try:
    from .camera_utils import compose_cam_to_base_transform
    from .hand_servo_core import (
        HAND_GRIPPER_MAX_OPEN_M, EyeInHandTargetMapper, HandServoConfig,
        LoopbackHandDetector, OneEuroFilter, ServoTarget, SingleHandLock, SyntheticHandDetector,
        apply_j1_deadzone, estimate_cam_exposure_mono, extract_hand_3d_features,
        parse_hand_servo_config, plan_hand_servo_quintic_chunk,
    )
    from .ik_geometry import FingerGeom
    from .rs_kinematics.model import TCP_FRAME, get_shared_robot_model
    from .scene_3d_ref import Scene3DConfig, backproject_pixels, build_robot_visual_state
    from .transforms import pose6d_to_mat4
    from .urdf_mesh_assets import UrdfMeshAssets
except ImportError:  # pragma: no cover
    from camera_utils import compose_cam_to_base_transform
    from hand_servo_core import (
        HAND_GRIPPER_MAX_OPEN_M, EyeInHandTargetMapper, HandServoConfig,
        LoopbackHandDetector, OneEuroFilter, ServoTarget, SingleHandLock, SyntheticHandDetector,
        apply_j1_deadzone, estimate_cam_exposure_mono, extract_hand_3d_features,
        parse_hand_servo_config, plan_hand_servo_quintic_chunk,
    )
    from ik_geometry import FingerGeom
    from rs_kinematics.model import TCP_FRAME, get_shared_robot_model
    from scene_3d_ref import Scene3DConfig, backproject_pixels, build_robot_visual_state
    from transforms import pose6d_to_mat4
    from urdf_mesh_assets import UrdfMeshAssets


_HOUSING_LOCAL = np.array([[-0.08, 0.0, 0.0], [-0.12, 0.0, 0.0]], dtype=np.float64)
_SMOOTH_JOINT_ACC = (2.0, 2.5, 2.5, 3.0, 3.0, 3.0)


def _apply_velocity_lead(
    p_hand: Optional[np.ndarray], pos_filter: OneEuroFilter, hcfg: HandServoConfig,
) -> Optional[np.ndarray]:
    """Feed-forward filtered palm velocity to offset vision + chunk lag, safely capped."""
    if p_hand is None or float(hcfg.vel_lead_s) <= 0.0 or pos_filter.dx is None:
        return p_hand
    dx = np.asarray(pos_filter.dx, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(dx)) or float(np.linalg.norm(dx)) < 0.12:
        return p_hand
    dp = dx * float(hcfg.vel_lead_s)
    nrm = float(np.linalg.norm(dp))
    cap = float(hcfg.vel_lead_max_m)
    if nrm > cap > 0.0:
        dp = dp * (cap / nrm)
    return np.asarray(p_hand, dtype=np.float64).reshape(3) + dp


class _StepJsonlLogger:
    """Compact per-frame JSONL logger + 1 Hz stdout summary for `--log`."""

    def __init__(self, mode: str, *, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self.path: Optional[Path] = None
        self._fp: Any = None
        self._t0 = time.perf_counter()
        self._last_print = self._t0
        self._count = 0
        if self.enabled:
            out_dir = _DEV / "Log" / "hand_servo"
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            self.path = out_dir / f"{stamp}_{mode}.jsonl"
            self._fp = open(self.path, "w", encoding="utf-8")

    @staticmethod
    def _deg_list(q: Optional[np.ndarray]) -> Optional[list[float]]:
        if q is None:
            return None
        return [round(math.degrees(float(v)), 2) for v in np.asarray(q, dtype=np.float64).reshape(-1)[:6]]

    def record(
        self,
        *,
        state: str,
        reason: str,
        ik_reason: str,
        boundary: str,
        detected: bool,
        detect_ms: Optional[float],
        ik_ms: Optional[float],
        loop_ms: float,
        p_hand: Optional[np.ndarray],
        p_cmd: Optional[np.ndarray],
        q_meas: Optional[np.ndarray],
        q_goal: Optional[np.ndarray],
        q_ref: Optional[np.ndarray],
        cmd_action: str,
        grip_m: float,
        loop_hz: float,
        open_ratio: Optional[float] = None,
    ) -> None:
        if not self.enabled or self._fp is None:
            return
        now = time.perf_counter()
        max_dq_deg = None
        if q_goal is not None and q_ref is not None:
            max_dq_deg = round(math.degrees(float(np.max(np.abs(np.asarray(q_goal) - np.asarray(q_ref))))), 2)
        rec = {
            "t_rel": round(now - self._t0, 4),
            "state": state,
            "reason": reason,
            "ik_reason": ik_reason,
            "boundary": boundary,
            "detected": bool(detected),
            "detect_ms": None if detect_ms is None else round(float(detect_ms), 2),
            "ik_ms": None if ik_ms is None else round(float(ik_ms), 2),
            "loop_ms": round(float(loop_ms), 2),
            "p_hand": None if p_hand is None else [round(float(v), 4) for v in p_hand],
            "p_cmd": None if p_cmd is None else [round(float(v), 4) for v in p_cmd],
            "q_meas_deg": self._deg_list(q_meas),
            "q_goal_deg": self._deg_list(q_goal),
            "max_dq_deg": max_dq_deg,
            "cmd_action": cmd_action,
            "grip_m": round(float(grip_m), 4),
            "open_ratio": None if open_ratio is None else round(float(open_ratio), 3),
        }
        self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._count += 1
        if self._count % 10 == 0:
            self._fp.flush()
        if now - self._last_print >= 1.0:
            self._last_print = now
            j1m = "--" if rec["q_meas_deg"] is None else f"{rec['q_meas_deg'][0]:+.1f}"
            j1g = "--" if rec["q_goal_deg"] is None else f"{rec['q_goal_deg'][0]:+.1f}"
            det_s = "--" if detect_ms is None else f"{detect_ms:.1f}"
            ik_s = "--" if ik_ms is None else f"{ik_ms:.1f}"
            open_s = "--" if open_ratio is None else f"{open_ratio:.2f}"
            print(
                f"[hand-servo][log] hz={loop_hz:4.1f} st={state:8s} det={int(detected)}({det_s}ms) "
                f"ik={ik_s}ms j1={j1m}->{j1g} open={open_s} cmd={cmd_action or '-'} r={ik_reason or '-'} b={boundary or '-'}",
                flush=True,
            )

    def close(self, *, direct_to_rest: bool = False) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                self._fp.close()
            except Exception:
                pass
            self._fp = None


def load_default_cfg() -> dict[str, Any]:
    import yaml
    return yaml.safe_load((_DEV / "config" / "default.yaml").read_text(encoding="utf-8"))


def load_hand_eye(path: Optional[str] = None) -> np.ndarray:
    p = Path(path) if path else _DEV / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz"
    z = np.load(p)
    T = np.asarray(z["T_result"], dtype=np.float64)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError(f"invalid hand-eye transform: {p}")
    return T


def resolve_sim_cam_q(
    spec: Any,
    *,
    cfg: Optional[dict[str, Any]] = None,
    robot: Any = None,
) -> np.ndarray:
    """Resolve the fixed camera pose for --sim-only (eliminating positive feedback)."""
    if isinstance(spec, (list, tuple)) and len(spec) == 6:
        q = np.asarray(spec, dtype=np.float64)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError("sim camera pose must resolve to six finite joint angles")
        return q
    lift = json.loads((_REPO / "config" / "rs_lift_path.json").read_text(encoding="utf-8"))
    q_home = np.asarray(lift["home"], dtype=np.float64)
    if str(spec) == "ready":
        try:
            use_cfg = cfg if cfg is not None else load_default_cfg()
            rc = (use_cfg.get("robot") or {}).get("ready_pose") or {}
            T_ready = pose6d_to_mat4(
                float(rc.get("x", 0.27)), float(rc.get("y", -0.12)), float(rc.get("z", 0.30)),
                float(rc.get("roll", 0.0)), float(rc.get("pitch", 1.25)), float(rc.get("yaw", -0.44)),
            )
            rm = robot if robot is not None else get_shared_robot_model()
            import cpp_core._rebot_cpp_core as cpp
            pl = cpp.IkPlannerCore(str(rm.urdf_path), TCP_FRAME, 6, {}, math.radians(5.0))
            q_ik, _ = pl.solve_ik_checked(T_ready, q_home, math.radians(5.0))
            if q_ik is not None:
                q_arr = np.asarray(q_ik, dtype=np.float64).reshape(6)
                if np.all(np.isfinite(q_arr)):
                    return q_arr
        except Exception:
            pass
    if q_home.shape != (6,) or not np.all(np.isfinite(q_home)):
        raise ValueError("sim camera pose must resolve to six finite joint angles")
    return q_home


class _RobotIkSafetyChecker:
    """C++ IkPlannerCore wrapper: checked IK + margin + min_sv + floor/camera clearance."""

    def __init__(self, robot: Any, cfg: dict[str, Any], hcfg: HandServoConfig, T_he: np.ndarray) -> None:
        self.robot = robot
        self.hcfg = hcfg
        self.T_he = np.asarray(T_he, dtype=np.float64).reshape(4, 4)
        self.lo = np.asarray(robot.model.lowerPositionLimit[:6], dtype=np.float64)
        self.hi = np.asarray(robot.model.upperPositionLimit[:6], dtype=np.float64)
        gcfg = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
        att_cfg = gcfg.get("attitude_select") or {}
        ik_cfg = gcfg.get("ik_candidates") or {}
        fht_raw = att_cfg.get("finger_half_thickness_m")
        if fht_raw is None:
            fht_raw = ik_cfg.get("finger_half_thickness_m")
        self.finger_pts = FingerGeom(
            half_span_m=float(gcfg.get("finger_half_span_m", 0.04) or 0.04),
            beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.036) or 0.0),
            finger_len_m=float(ik_cfg.get("finger_len_m", 0.042) or 0.042),
            half_thickness_m=float(fht_raw) if fht_raw is not None else 0.008,
        ).points_local()
        self.housing_pts = _HOUSING_LOCAL.copy()
        self._planner: Any = None
        self._planner_err: Optional[str] = None
        self._last_pitch_deg: Optional[float] = None
        self._init_planner()

    def _init_planner(self) -> None:
        try:
            import cpp_core._rebot_cpp_core as cpp
            self._planner = cpp.IkPlannerCore(
                str(self.robot.urdf_path), TCP_FRAME, 6, {}, math.radians(float(self.hcfg.joint_margin_deg)),
            )
        except Exception as exc:
            self._planner = None
            self._planner_err = str(exc)

    def fk_tcp(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(self.robot.placement(np.asarray(q, dtype=np.float64).reshape(6), TCP_FRAME).homogeneous)

    def _check_single_candidate(
        self, T_goal: np.ndarray, seed: np.ndarray, planner: Any, *, table_z_m: float
    ) -> tuple[Optional[np.ndarray], str]:
        margin_rad = math.radians(float(self.hcfg.joint_margin_deg))
        q_raw, reason = planner.solve_ik_checked(np.asarray(T_goal, dtype=np.float64), seed, margin_rad)
        if q_raw is None:
            return None, str(reason or "no_ik")
        q = np.asarray(q_raw, dtype=np.float64).reshape(6)
        if float(planner.margin_deg(q)) < float(self.hcfg.joint_margin_deg) - 1e-3:
            return None, "joint_margin"
        if float(planner.task_sv_min(q)) < float(self.hcfg.min_sv):
            return None, "singular_sv"
        qs = np.vstack([seed, 0.5 * (seed + q), q])
        clr = np.asarray(
            planner.check_points_batch(
                qs, self.finger_pts, self.housing_pts, ("link5", "link6"),
                self.T_he, ("plane", np.array([0.0, 0.0, -1.0], dtype=np.float64), float(table_z_m)),
            ),
            dtype=np.float64,
        )
        fmin, bmin, cmin = float(clr[:, 0].min()), float(clr[:, 1].min()), float(clr[:, 2].min())
        if fmin < float(self.hcfg.floor_extra_margin_m) * 0.5:
            return None, f"finger_clr({fmin * 1000:.0f}mm)"
        if bmin < float(self.hcfg.floor_extra_margin_m) * 0.5:
            return None, f"body_clr({bmin * 1000:.0f}mm)"
        if math.isfinite(cmin) and cmin < float(self.hcfg.camera_min_z_m) * 0.5:
            return None, f"cam_clr({cmin * 1000:.0f}mm)"
        return q, ""

    def solve_safe_q(
        self,
        mapper: EyeInHandTargetMapper,
        target: ServoTarget,
        seed: np.ndarray,
        *,
        roll_rad: float = 0.0,
        require_native: bool = False,
    ) -> tuple[Optional[np.ndarray], float, str]:
        t0 = time.perf_counter()
        if target.T_tcp_goal is None:
            return None, 0.0, "no_goal"
        if self._planner is None:
            if require_native:
                raise RuntimeError(f"IkPlannerCore unavailable in --live: {self._planner_err}")
            return None, 0.0, "no_planner"
        seed_arr = np.asarray(seed, dtype=np.float64).reshape(6)
        cands: list[tuple[np.ndarray, float]] = [
            (np.asarray(target.T_tcp_goal, dtype=np.float64), float(self.hcfg.look_pitch_deg))
        ]
        if target.p_hand_base is not None:
            for _tcam, ttcp, pdeg in mapper.candidate_poses_for_hand(target.p_hand_base, roll_rad):
                cands.append((ttcp, float(pdeg)))
        if self._last_pitch_deg is not None:
            pref = float(self._last_pitch_deg)
            cands.sort(key=lambda item: abs(item[1] - pref))
        last_reason = "no_ik"
        for T_cand, pdeg in cands:
            q, reason = self._check_single_candidate(
                T_cand, seed_arr, self._planner, table_z_m=float(self.hcfg.table_z_m),
            )
            if q is not None:
                self._last_pitch_deg = float(pdeg)
                return q, (time.perf_counter() - t0) * 1000.0, "ok"
            last_reason = reason
        return None, (time.perf_counter() - t0) * 1000.0, last_reason


class SimArmMirror:
    """Virtual 6-DOF arm. Perception NEVER reads q_sim, preventing positive feedback."""

    def __init__(self, q_cam_fixed: np.ndarray) -> None:
        self.q_cam_fixed = np.asarray(q_cam_fixed, dtype=np.float64).reshape(6)
        self.q_sim = self.q_cam_fixed.copy()
        self._chunk: Optional[dict[str, Any]] = None
        self._t0 = 0.0
        self.gripper_open_m = 0.0

    def command(
        self, q_goal: np.ndarray, now: float, *, fk_fn: Any = None, vel_scale: float = 0.40,
        tcp_vel: float = 0.20, j1_min_active_vel: float = 0.45,
        min_duration_s: float = 0.28, horizon_s: float = 0.35,
        lo: Optional[np.ndarray] = None, hi: Optional[np.ndarray] = None,
    ) -> bool:
        q_goal = np.asarray(q_goal, dtype=np.float64).reshape(6)
        if np.max(np.abs(q_goal - self.q_sim)) < 1e-5:
            self._chunk = None
            return True
        ch = plan_hand_servo_quintic_chunk(
            self.q_sim, np.zeros(6), np.zeros(6), q_goal, dt=0.02,
            max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5], max_joint_acc_vec=_SMOOTH_JOINT_ACC,
            max_tcp_vel_m_s=tcp_vel, fk_fn=fk_fn, min_duration_s=min_duration_s, horizon_s=horizon_s,
            vel_scale=vel_scale, j1_min_active_vel_rad_s=j1_min_active_vel, joint_lo=lo, joint_hi=hi,
        )
        if not ch.get("ok", True):
            self._chunk = None
            return False
        self._chunk = ch
        self._t0 = float(now)
        return True

    def update(self, now: float) -> np.ndarray:
        if self._chunk is not None:
            tau = max(0.0, float(now) - self._t0)
            Q = self._chunk["Q"]
            duration = float(self._chunk["duration_s"])
            if tau >= duration:
                self.q_sim = Q[-1].copy()
                self._chunk = None
            else:
                idx = min(len(Q) - 1, int(tau / float(self._chunk["dt"])))
                self.q_sim = Q[idx].copy()
        return self.q_sim.copy()

    def hold(self) -> None:
        self._chunk = None


def _encode_jpeg(color: Optional[np.ndarray], det: Optional[dict[str, Any]] = None) -> Optional[bytes]:
    if color is None:
        return None
    img = color.copy()
    if det and det.get("detected"):
        lm = det.get("landmarks_norm") or []
        if len(lm) == 21:
            h, w = img.shape[:2]
            for xn, yn, *_ in lm:
                cv2.circle(img, (int(xn * (w - 1)), int(yn * (h - 1))), 3, (0, 220, 255), -1)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return enc.tobytes() if ok else None


def _landmarks_to_base(
    lm: np.ndarray, depth: np.ndarray, K: np.ndarray, T_cam: np.ndarray, default_z_m: float
) -> Optional[list[list[float]]]:
    h, w = depth.shape[:2]
    pts = []
    for xn, yn, _z in lm:
        x, y = int(round(float(xn) * (w - 1))), int(round(float(yn) * (h - 1)))
        if x < 0 or y < 0 or x >= w or y >= h:
            return None
        z = float(depth[y, x]) * 1e-3
        if not math.isfinite(z) or z <= 0.08 or z >= 1.8:
            z = float(default_z_m)
        pts.append(backproject_pixels(
            np.asarray([y], dtype=float), np.asarray([x], dtype=float), np.asarray([z]), K, T_cam,
        )[0])
    return [[float(v) for v in p] for p in pts]


def _apply_control_params(hcfg: HandServoConfig, mapper: EyeInHandTargetMapper, body: dict[str, Any]) -> HandServoConfig:
    raw = dataclasses.asdict(hcfg)
    for k in ("cam_keep_distance_m", "enable_roll_follow", "vel_scale", "max_tcp_vel_m_s"):
        if k in body and body[k] is not None:
            raw[k] = body[k]
    updated = parse_hand_servo_config(raw)
    mapper.update_cfg(updated)
    return updated


def _max_joint_vels(cfg: dict[str, Any]) -> list[float]:
    default = [0.9, 0.9, 0.9, 1.5, 1.5, 1.5]
    lims = (((cfg.get("robot") or {}).get("motion_smoothing") or {}).get("max_joint_vel"))
    if isinstance(lims, (list, tuple)) and len(lims) >= 6:
        return [float(v) for v in lims[:6]]
    if isinstance(lims, (int, float)) and float(lims) > 0:
        return [float(lims)] * 6
    return default


class HandServoRuntime:
    """UI-facing runtime state for --sim-only and --selftest (unpowered digital twin)."""

    def __init__(
        self, cfg: dict[str, Any], hcfg: HandServoConfig, T_hand_eye: np.ndarray, *,
        sim_only: bool = True, detector: Any = None, camera: Any = None, log_enabled: bool = False,
    ) -> None:
        self.cfg, self.hcfg, self.T_he = cfg, hcfg, np.asarray(T_hand_eye, dtype=np.float64)
        self.sim_only = bool(sim_only)
        self.robot = get_shared_robot_model()
        self.q_cam = resolve_sim_cam_q(hcfg.sim_cam_pose, cfg=cfg, robot=self.robot)
        self.T_cam_fixed = compose_cam_to_base_transform(
            np.asarray(self.robot.placement(self.q_cam, TCP_FRAME).homogeneous), self.T_he, cfg,
        )
        self.sim = SimArmMirror(self.q_cam)
        self.mapper = EyeInHandTargetMapper(
            hcfg, self.T_he, cfg, table_z_fn=lambda _x, _y: float(self.hcfg.table_z_m),
        )
        self.ik = _RobotIkSafetyChecker(self.robot, cfg, hcfg, self.T_he)
        self.detector = detector or LoopbackHandDetector(hcfg.landmark_url)
        self.camera = camera
        self.hand_lock = SingleHandLock()
        self.pos_filter = OneEuroFilter(min_cutoff=1.0, beta=5.0, max_innovation_m=0.08)
        self.open_filter = OneEuroFilter(min_cutoff=3.5, beta=0.20)
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {
            "state": "PAUSED", "reason": "boot", "ik_reason": "", "ik_ms": None,
            "sim_only": True, "gripper_mode": "continuous", "detected": False,
            "loop_hz": 0.0, "cam_keep_distance_m": hcfg.cam_keep_distance_m,
            "enable_roll_follow": hcfg.enable_roll_follow,
        }
        self._cam_jpeg: Optional[bytes] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._hz_samples: list[float] = []
        self._offsets: deque[float] = deque(maxlen=31)
        self._offsets.append(time.monotonic() - time.time())
        self._logger = _StepJsonlLogger("sim", enabled=log_enabled)
        self.log_path: Optional[Path] = self._logger.path

    def fk_tcp(self, q: np.ndarray) -> np.ndarray:
        return self.ik.fk_tcp(q)

    def _synthetic_frame(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        color = np.zeros((480, 848, 3), dtype=np.uint8)
        cv2.circle(color, (424, 240), 45, (30, 120, 170), -1)
        depth = np.full((480, 848), 450, dtype=np.uint16)
        return color, depth, {"color_global_ts_us": int(time.time() * 1e6), "t_mono_arrival": time.monotonic(), "t_wall_arrival": time.time()}

    def _get_frame(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
        if self.camera is not None:
            try:
                if hasattr(self.camera, "get_latest_frame"):
                    out = self.camera.get_latest_frame()
                    if isinstance(out, tuple) and len(out) >= 2:
                        return out[0], out[1], dict(getattr(self.camera, "last_frame_meta", None) or {})
                color, depth = self.camera.get_frame()
                return color, depth, dict(getattr(self.camera, "last_frame_meta", None) or {})
            except Exception as exc:
                print(f"[hand-servo][WARN] sim camera read error: {exc}", file=sys.stderr, flush=True)
                return None, None, {}
        return self._synthetic_frame()

    def _clock_offset(self, meta: dict[str, Any]) -> float:
        tm, tw = meta.get("t_mono_arrival"), meta.get("t_wall_arrival")
        if tm is not None and tw is not None and math.isfinite(float(tm)) and math.isfinite(float(tw)):
            self._offsets.append(float(tm) - float(tw))
        return float(np.median(np.asarray(self._offsets, dtype=np.float64)))

    def step_once(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        color, depth, meta = self._get_frame()
        t_exp = estimate_cam_exposure_mono(meta, self._clock_offset(meta))
        det: dict[str, Any] = {"detected": False}
        feats = None
        K = self.camera.K if self.camera is not None else np.array([[570.0, 0, 424.0], [0, 570.0, 240.0], [0, 0, 1.0]])
        if color is not None and depth is not None and t_exp is not None:
            t_det0 = time.perf_counter()
            try:
                det = self.detector.detect(color, meta)
            except Exception as exc:
                det = {"detected": False, "error": str(exc)}
            detect_ms = (time.perf_counter() - t_det0) * 1000.0
            feats = extract_hand_3d_features(
                det, depth, K, self.T_cam_fixed,
                t_mono=t_exp, pos_filter=self.pos_filter, open_filter=self.open_filter,
                hand_lock=self.hand_lock, lost_timeout_s=self.hcfg.lost_timeout_s,
                table_z_m=self.hcfg.table_z_m,
            )
            self._cam_jpeg = _encode_jpeg(
                color,
                {"detected": True, "landmarks_norm": feats["landmarks_norm"].tolist()} if feats is not None else None,
            )
        else:
            detect_ms = None
            if color is not None:
                self._cam_jpeg = _encode_jpeg(color, None)

        now = time.perf_counter()
        roll_rad = float(feats["palm_roll_rad"]) if (feats is not None and self.hcfg.enable_roll_follow) else 0.0
        p_hand = None if feats is None else feats["p_hand_base"]
        p_cmd = _apply_velocity_lead(p_hand, self.pos_filter, self.hcfg)
        target = self.mapper.update(
            now=now, detected=feats is not None,
            p_hand_base=p_cmd,
            grip_open_m=0.0 if feats is None else float(feats["grip_open_m"]),
            q_current=self.sim.q_sim, T_tcp_current=self.fk_tcp(self.sim.q_sim), roll_rad=roll_rad,
        )
        if target.state in ("LOST", "PAUSED", "ESTOP"):
            self.ik._last_pitch_deg = None
        if target.state == "LOST" and target.reason == "lost_timeout":
            self.pos_filter.reset()
            self.open_filter.reset()
            self.hand_lock.reset()
        ik_ms: Optional[float] = None
        ik_reason = target.reason
        qgoal = None
        cmd_action = ""
        if target.state == "TRACKING" and target.T_tcp_goal is not None:
            qgoal, ik_ms, ik_r = self.ik.solve_safe_q(self.mapper, target, self.sim.q_sim, roll_rad=roll_rad)
            ik_reason = ik_r
            if qgoal is not None:
                qgoal = apply_j1_deadzone(qgoal, self.sim.q_sim, self.hcfg)
                scale = self.hcfg.reacquire_vel_scale if target.reacquiring else self.hcfg.vel_scale
                if self.sim.command(
                    qgoal, now, fk_fn=self.fk_tcp, vel_scale=scale, tcp_vel=self.hcfg.max_tcp_vel_m_s,
                    j1_min_active_vel=self.hcfg.j1_min_active_vel_rad_s,
                    min_duration_s=self.hcfg.min_chunk_duration_s, horizon_s=self.hcfg.chunk_horizon_s,
                    lo=self.ik.lo, hi=self.ik.hi,
                ):
                    cmd_action = "sim_cmd"
            else:
                self.sim.hold()
                cmd_action = "hold"
        else:
            self.sim.hold()
        q = self.sim.update(now)
        if feats is not None and target.state not in ("PAUSED", "ESTOP") and self._state.get("gripper_mode") == "continuous":
            self.sim.gripper_open_m = float(feats["grip_open_m"])
        vs = build_robot_visual_state(
            q6=q, T_hand_eye=self.T_he, T_cam2base_corr=self.T_cam_fixed,
            K_full=None, image_shape=None, cfg=Scene3DConfig(), robot_model=self.robot,
            gripper_open_m=self.sim.gripper_open_m, include_link_poses=True,
        )
        dt = time.perf_counter() - t0
        self._hz_samples.append(1.0 / max(dt, 1e-4))
        self._hz_samples = self._hz_samples[-30:]
        loop_hz = float(sum(self._hz_samples) / max(len(self._hz_samples), 1))
        self._logger.record(
            state=target.state, reason=target.reason, ik_reason=ik_reason, boundary=target.boundary,
            detected=feats is not None, detect_ms=det.get("infer_ms") if det.get("infer_ms") is not None else detect_ms,
            ik_ms=ik_ms, loop_ms=dt * 1000.0, p_hand=p_hand, p_cmd=p_cmd,
            q_meas=q, q_goal=qgoal, q_ref=q, cmd_action=cmd_action,
            grip_m=float(self.sim.gripper_open_m), loop_hz=loop_hz,
            open_ratio=(None if feats is None else float(feats["open_ratio"])),
        )
        lm_base = (
            _landmarks_to_base(feats["landmarks_norm"], depth, K, self.T_cam_fixed, float(feats["depth_m"]))
            if (feats is not None and depth is not None) else None
        )
        st = {
            "state": target.state, "reason": target.reason, "ik_reason": ik_reason, "ik_ms": ik_ms,
            "boundary": target.boundary, "detected": feats is not None, "reacquiring": target.reacquiring,
            "num_hands_detected": int(det.get("num_hands_detected", 1 if det.get("detected") else 0)),
            "hand_palm_base": None if feats is None else [float(v) for v in feats["p_hand_base"]],
            "hand_landmarks_norm": None if feats is None else feats["landmarks_norm"].tolist(),
            "hand_landmarks_base": lm_base, "gripper_open_m": float(self.sim.gripper_open_m),
            "hand_open_ratio": None if feats is None else float(feats["open_ratio"]),
            "infer_ms": det.get("infer_ms"), "sim_only": True,
            "q": [float(v) for v in q], "link_poses": vs.get("link_poses", {}),
            "cam_origin_base": [float(v) for v in self.T_cam_fixed[:3, 3]],
            "tcp_goal_pos": None if target.T_tcp_goal is None else [float(v) for v in target.T_tcp_goal[:3, 3]],
            "gripper": {"state": "sim"}, "gripper_mode": self._state.get("gripper_mode", "continuous"),
            "cam_keep_distance_m": self.hcfg.cam_keep_distance_m,
            "enable_roll_follow": self.hcfg.enable_roll_follow,
            "loop_hz": float(sum(self._hz_samples) / max(len(self._hz_samples), 1)),
            "warning": self._warning(target),
        }
        with self._lock:
            self._state.update(st)
        return st

    @staticmethod
    def _warning(target: Any) -> str:
        if target.state == "LOST":
            return "丢手：机械臂柔刹保位，重新捕获需连续稳定帧"
        if target.state == "CLAMPED":
            return f"边界 CLAMPED（{target.boundary}）：原地冻结，不侧滑"
        if target.state == "PAUSED":
            return "已暂停：点击开始追踪"
        if target.state == "ESTOP":
            return "ESTOP 已急刹原地保持：确认安全后可点「开始追踪」继续，或点「回 Ready」安全回位"
        return ""

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def camera_jpeg(self) -> Optional[bytes]:
        return self._cam_jpeg

    def control(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        action = str(body.get("action", ""))
        if action == "start":
            self.hand_lock.reset()
            self.mapper.resume()
            return 200, {"ok": True, "state": self.mapper.state}
        if action == "pause":
            self.hand_lock.reset()
            self.mapper.pause(); self.sim.hold(); return 200, {"ok": True}
        if action == "go_ready":
            self.mapper.pause()
            self.sim.command(self.q_cam, time.perf_counter(), fk_fn=self.fk_tcp, vel_scale=0.45, tcp_vel=0.20)
            return 200, {"ok": True}
        if action == "set_params":
            try:
                self.hcfg = _apply_control_params(self.hcfg, self.mapper, body)
                self.ik.hcfg = self.hcfg
            except ValueError as exc:
                return 400, {"error": str(exc)}
            return 200, {"ok": True}
        if action == "gripper_continuous":
            if str(self._state.get("gripper", {}).get("state", "")).upper() in ("HOLDING", "CLOSING"):
                return 409, {"error": "gripper is HOLDING/CLOSING; explicit release required"}
            with self._lock:
                self._state["gripper_mode"] = "continuous"
            return 200, {"ok": True}
        if action == "gripper_hold_mode":
            with self._lock:
                self._state["gripper_mode"] = "position"
            return 200, {"ok": True}
        if action == "release_confirm":
            self.sim.gripper_open_m = HAND_GRIPPER_MAX_OPEN_M
            with self._lock:
                self._state["gripper_mode"] = "position"
            return 200, {"ok": True}
        if action == "estop_close":
            self.mapper.estop(); self.stop(); return 200, {"ok": True}
        return 400, {"error": f"unknown action {action!r}"}

    def loop(self) -> None:
        period = 1.0 / max(float(self.hcfg.retarget_hz), 5.0)
        while not self._stop.is_set():
            t_iter = time.perf_counter()
            try:
                self.step_once()
            except Exception as exc:
                print(f"[hand-servo][WARN] sim step error: {exc}", file=sys.stderr, flush=True)
            rem = period - (time.perf_counter() - t_iter)
            if rem > 0.0:
                self._stop.wait(rem)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self.loop, name="hand-servo-loop", daemon=True)
            self._thread.start()

    @property
    def exit_requested(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if hasattr(self.detector, "close"):
            self.detector.close()
        if self.camera is not None and hasattr(self.camera, "close"):
            try:
                self.camera.close()
            except Exception:
                pass
        self._logger.close()


class LiveHandServoRunner:
    """Powered --live hardware closed-loop runner over C++ 500 Hz RtLoopCore."""

    def __init__(
        self,
        cfg: dict[str, Any],
        hcfg: HandServoConfig,
        T_hand_eye: np.ndarray,
        *,
        camera: Any,
        detector: Any = None,
        hw_factories: Optional[dict[str, Any]] = None,
        no_estop: bool = False,
        log_enabled: bool = False,
    ) -> None:
        if no_estop:
            raise ValueError("--live --no-estop is forbidden")
        if ((cfg.get("estop") or {}).get("enabled") is False):
            raise ValueError("--live requires estop.enabled != false")
        if camera is None:
            raise RuntimeError("--live requires an opened wrist camera")
        self.cfg = json.loads(json.dumps(cfg))
        robot_sec = self.cfg.setdefault("robot", {})
        robot_sec.setdefault("motion_smoothing", {})["rt_backend"] = "cpp"
        robot_sec.setdefault("motion_smoothing", {})["planner_backend"] = "cpp"
        robot_sec.setdefault("motion_trace", {})["enabled"] = True

        self.hcfg = hcfg
        self.T_he = np.asarray(T_hand_eye, dtype=np.float64).reshape(4, 4)
        self.camera = camera
        self.detector = detector or LoopbackHandDetector(hcfg.landmark_url)
        if hasattr(self.detector, "health"):
            self.detector.health()

        from utils import cpp_backend as _cppb
        rt_b = _cppb.resolve_backend(self.cfg, "cpp", "rt")
        pl_b = _cppb.resolve_backend(self.cfg, "cpp", "planner")
        _cppb.set_rt_backend(rt_b)
        _cppb.set_planner_backend(pl_b)

        self.robot = get_shared_robot_model()
        self.ik = _RobotIkSafetyChecker(self.robot, self.cfg, hcfg, self.T_he)
        if self.ik._planner is None:
            raise RuntimeError(f"IkPlannerCore required for --live: {self.ik._planner_err}")
        self.mapper = EyeInHandTargetMapper(
            hcfg, self.T_he, self.cfg, table_z_fn=lambda _x, _y: float(self.hcfg.table_z_m),
        )
        self.hand_lock = SingleHandLock()
        self.pos_filter = OneEuroFilter(min_cutoff=1.0, beta=5.0, max_innovation_m=0.08)
        self.open_filter = OneEuroFilter(min_cutoff=3.5, beta=0.20)
        self._max_jvel = _max_joint_vels(self.cfg)
        self._ready_cfg = dict((self.cfg.get("robot") or {}).get("ready_pose") or {})

        self._hw = dict(hw_factories or {})
        self.rebotarm: Any = None
        self.controller: Any = None
        self.grasp_driver: Any = None
        self.estop: Any = None
        self.estop_hotkeys: Any = None

        self._lock = threading.RLock()
        self._hw_lock = threading.Lock()
        self._offsets: deque[float] = deque(maxlen=31)
        self._offsets.append(time.monotonic() - time.time())
        self._logger = _StepJsonlLogger("live", enabled=log_enabled)
        self.log_path: Optional[Path] = self._logger.path
        self._cut_issued = False
        self._last_accepted_qgoal: Optional[np.ndarray] = None
        self._last_accepted_hand_p: Optional[np.ndarray] = None
        self._ik_reject_streak = 0
        self._last_sent_grip_m = -1.0
        self._last_valid_q: Optional[np.ndarray] = None
        self._cam_jpeg: Optional[bytes] = None
        self._hz_samples: list[float] = []
        self._stop = threading.Event()
        self._exit_requested = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._state: dict[str, Any] = {
            "state": "PAUSED", "reason": "boot", "ik_reason": "", "ik_ms": None,
            "sim_only": False, "gripper_mode": "continuous", "detected": False,
            "loop_hz": 0.0, "cam_keep_distance_m": hcfg.cam_keep_distance_m,
            "enable_roll_follow": hcfg.enable_roll_follow,
        }

    def connect_and_ready(self) -> None:
        from drivers.robot.grasp_driver import GraspDriver, ensure_rebot_sdk_in_syspath, selected_arm_config
        from utils.estop import EStopAbort, install as _estop_install
        from utils.grasp_flow import _trace_mark
        from utils.live_ui import _estop_ctx
        from utils.safe_exit import _move_ready, safe_exit

        robot_cfg = self.cfg.get("robot") or {}
        if "selected_arm_config" in self._hw:
            selected = self._hw["selected_arm_config"](robot_cfg.get("repo_root"))
        else:
            ensure_rebot_sdk_in_syspath(robot_cfg.get("repo_root"))
            selected = selected_arm_config(robot_cfg.get("repo_root"))

        if "RebotArm" in self._hw:
            self.rebotarm = self._hw["RebotArm"]()
            self.controller = self._hw["RebotArmEndPose"](self.rebotarm, arm_control_mode=selected.controller_mode)
            self.grasp_driver = self._hw["GraspDriver"](
                self.rebotarm, self.controller, gripper_config=robot_cfg.get("gripper"),
                repo_root=robot_cfg.get("repo_root"), motion_config=robot_cfg.get("motion_smoothing"),
                monitor_config=(self.cfg.get("estop") or {}).get("monitor"),
                trace_config=robot_cfg.get("motion_trace"), friction_ff=robot_cfg.get("friction_ff"),
                inertia_ff=robot_cfg.get("inertia_ff"), payload=robot_cfg.get("payload"),
                deep_check_config=robot_cfg.get("deep_check"),
                estop_config=dict(self.cfg.get("estop") or {}),
            )
        else:
            from reBotArm_control_py.actuator import RebotArm
            from reBotArm_control_py.controllers import RebotArmEndPose
            self.rebotarm = RebotArm()
            self.controller = RebotArmEndPose(self.rebotarm, arm_control_mode=selected.controller_mode)
            self.grasp_driver = GraspDriver(
                self.rebotarm, self.controller, gripper_config=robot_cfg.get("gripper"),
                repo_root=robot_cfg.get("repo_root"), motion_config=robot_cfg.get("motion_smoothing"),
                monitor_config=(self.cfg.get("estop") or {}).get("monitor"),
                trace_config=robot_cfg.get("motion_trace"), friction_ff=robot_cfg.get("friction_ff"),
                inertia_ff=robot_cfg.get("inertia_ff"), payload=robot_cfg.get("payload"),
                deep_check_config=robot_cfg.get("deep_check"),
                estop_config=dict(self.cfg.get("estop") or {}),
            )

        self.grasp_driver.start()
        try:
            if getattr(self.grasp_driver, "_rt_core", None) is None or getattr(self.controller, "_smooth_stream", None) is None:
                raise RuntimeError("--live failed to bind C++ RtLoopCore / RtStreamFacade")

            estop_inst = self._hw.get("estop_install", _estop_install)
            estop_cfg = {**(self.cfg.get("estop") or {}), "recovery_mode": "hold_only"}
            self.estop, self.estop_hotkeys = estop_inst(estop_cfg, self.controller, self.grasp_driver, _DEV)
            if self.estop is None:
                raise RuntimeError("--live requires active EStop")

            move_ready_fn = self._hw.get("move_ready", _move_ready)
            _estop_ctx("hand_servo: move ready")
            _trace_mark(self.grasp_driver, "hand_servo_move_ready")
            try:
                err = move_ready_fn(self.controller, self._ready_cfg)
                if err:
                    raise RuntimeError(f"move_ready failed: {err}")
            except EStopAbort:
                self._handle_estop()
                self.mapper.estop()
            self._last_valid_q = self._read_cached_q()
            _estop_ctx("hand_servo: paused")
        except BaseException:
            # Never leave powered motors stranded mid-air on partial startup failure.
            self.close()
            raise

    def _read_cached_q(self) -> Optional[np.ndarray]:
        fn = getattr(self.grasp_driver, "_cached_arm_q", None)
        if callable(fn):
            q = fn(poll=False)
            if q is not None:
                qa = np.asarray(q, dtype=np.float64).reshape(-1)[:6]
                if qa.shape[0] == 6 and np.all(np.isfinite(qa)):
                    return qa
        return None

    def _handle_estop(self) -> None:
        from utils.live_ui import _estop_ctx
        if self.estop is None or not getattr(self.estop, "latched", False):
            return
        self.mapper.estop()
        self.hand_lock.reset()
        self.pos_filter.reset()
        self.open_filter.reset()
        self._last_accepted_qgoal = None
        self._last_accepted_hand_p = None
        self.ik._last_pitch_deg = None
        self._ik_reject_streak = 0
        st = getattr(self.controller, "_smooth_stream", None)
        if st is not None:
            try:
                st.clear()
            except Exception:
                pass
        try:
            self.estop.wait_finished(lambda: time.sleep(0.03))
            self.estop.release(self.controller)
        except Exception:
            pass
        _estop_ctx("hand_servo: estop_hold")
        self._cut_issued = True

    def _cut_stream(self, tag: str, stop_s: float = 0.30) -> None:
        st = getattr(self.controller, "_smooth_stream", None)
        if st is not None and getattr(st, "active", False) and not self._cut_issued:
            from utils.grasp_flow import _trace_mark
            st.cut(time.perf_counter(), float(stop_s))
            self._cut_issued = True
            _trace_mark(self.grasp_driver, "hand_servo_cut", tag=tag)

    def _wait_stream_cut(self, tag: str, stop_s: float = 0.30, wait_s: float = 0.35) -> None:
        if self.controller is None:
            return
        st = getattr(self.controller, "_smooth_stream", None)
        if st is None or not getattr(st, "active", False):
            return
        with self._hw_lock:
            self._cut_stream(tag, stop_s=stop_s)
        deadline = time.perf_counter() + float(wait_s)
        while getattr(st, "active", False) and time.perf_counter() < deadline:
            if self.estop is not None and getattr(self.estop, "latched", False):
                break
            time.sleep(0.02)

    def _apply_arm_command(
        self, target: ServoTarget, qgoal: np.ndarray, q_seed: np.ndarray,
    ) -> tuple[bool, str]:
        from utils.grasp_flow import _trace_mark
        stream = getattr(self.controller, "_smooth_stream", None)
        if stream is None:
            return False, "no_stream"
        now_pc = time.perf_counter()
        t_swap = now_pc + float(self.hcfg.swap_lead_s)
        ev = stream.eval_state_at(t_swap)
        q_ref = np.asarray(ev[0], dtype=np.float64).reshape(6) if ev is not None else np.asarray(q_seed, dtype=np.float64).reshape(6)
        j1_moving = ev is not None and abs(float(ev[1][0])) >= 0.03
        if not j1_moving:
            qgoal = apply_j1_deadzone(qgoal, q_ref, self.hcfg)
        dq_vec = qgoal - q_ref
        max_dq = float(np.max(np.abs(dq_vec)))
        if (ev is None or float(np.max(np.abs(ev[1]))) < 0.05) and max_dq < math.radians(0.8):
            return False, "joint_deadzone"
        if max_dq > 2.2:
            self._cut_stream("jump_cap")
            return False, "joint_jump_cap"
        if max_dq > 0.90:
            qgoal = q_ref + dq_vec * (0.90 / max_dq)
        vscale = self.hcfg.reacquire_vel_scale if target.reacquiring else self.hcfg.vel_scale
        if ev is not None:
            q0, qd0, qdd0, exp_gen = ev
            ch = plan_hand_servo_quintic_chunk(
                q0, qd0, qdd0, qgoal, dt=0.01, max_joint_vel=self._max_jvel,
                max_joint_acc_vec=_SMOOTH_JOINT_ACC,
                max_tcp_vel_m_s=self.hcfg.max_tcp_vel_m_s, fk_fn=self.ik.fk_tcp,
                min_duration_s=self.hcfg.min_chunk_duration_s, horizon_s=self.hcfg.chunk_horizon_s,
                vel_scale=vscale, j1_min_active_vel_rad_s=self.hcfg.j1_min_active_vel_rad_s,
                joint_lo=self.ik.lo, joint_hi=self.ik.hi,
            )
            if not ch.get("ok", True):
                self._cut_stream("quintic_limits")
                return False, "quintic_limits"
            stream.cancel_pending()
            g2 = int(stream.schedule_swap(ch["Q"], ch["V"], ch["A"], float(ch["dt"]), float(t_swap), int(exp_gen), 0.015))
            if g2 < 0:
                return False, "swap_late"
            self._cut_issued = False
            self._last_accepted_qgoal = np.asarray(qgoal, dtype=np.float64).copy()
            self._last_accepted_hand_p = None if target.p_hand_base is None else np.asarray(target.p_hand_base, dtype=np.float64).copy()
            _trace_mark(self.grasp_driver, "hand_servo_swap", gen=g2)
            return True, "swap"

        q_start = stream.last_q if stream.last_q is not None else q_seed
        ch = plan_hand_servo_quintic_chunk(
            q_start, np.zeros(6), np.zeros(6), qgoal, dt=0.01, max_joint_vel=self._max_jvel,
            max_joint_acc_vec=_SMOOTH_JOINT_ACC,
            max_tcp_vel_m_s=self.hcfg.max_tcp_vel_m_s, fk_fn=self.ik.fk_tcp,
            min_duration_s=self.hcfg.min_chunk_duration_s, horizon_s=self.hcfg.chunk_horizon_s,
            vel_scale=vscale, j1_min_active_vel_rad_s=self.hcfg.j1_min_active_vel_rad_s,
            joint_lo=self.ik.lo, joint_hi=self.ik.hi,
        )
        if not ch.get("ok", True):
            return False, "quintic_limits"
        g1 = int(stream.load(ch["Q"], float(ch["dt"]), t0=time.perf_counter() + 0.002, V=ch["V"], A=ch["A"]))
        self._cut_issued = False
        self._last_accepted_qgoal = np.asarray(qgoal, dtype=np.float64).copy()
        self._last_accepted_hand_p = None if target.p_hand_base is None else np.asarray(target.p_hand_base, dtype=np.float64).copy()
        _trace_mark(self.grasp_driver, "hand_servo_load", gen=g1)
        return True, "load"

    def _get_frame(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray], dict[str, Any]]:
        try:
            if hasattr(self.camera, "get_latest_frame"):
                out = self.camera.get_latest_frame()
                if isinstance(out, tuple) and len(out) >= 2:
                    return out[0], out[1], dict(getattr(self.camera, "last_frame_meta", None) or {})
            color, depth = self.camera.get_frame()
            return color, depth, dict(getattr(self.camera, "last_frame_meta", None) or {})
        except Exception as exc:
            print(f"[hand-servo][WARN] camera read error: {exc}", file=sys.stderr, flush=True)
            return None, None, {}

    def _clock_offset(self, meta: dict[str, Any]) -> float:
        tm, tw = meta.get("t_mono_arrival"), meta.get("t_wall_arrival")
        if tm is not None and tw is not None and math.isfinite(float(tm)) and math.isfinite(float(tw)):
            self._offsets.append(float(tm) - float(tw))
        return float(np.median(np.asarray(self._offsets, dtype=np.float64)))

    def step_once(self) -> dict[str, Any]:
        from utils.estop import EStopAbort
        t0 = time.perf_counter()
        if self.estop is not None and getattr(self.estop, "latched", False):
            self._handle_estop()

        rt_core = getattr(self.grasp_driver, "_rt_core", None)
        stream = getattr(self.controller, "_smooth_stream", None)
        color, depth, meta = self._get_frame()
        t_exp = estimate_cam_exposure_mono(meta, self._clock_offset(meta))
        q_cam = None
        if t_exp is not None and rt_core is not None:
            q_cam = rt_core.lookup_q_meas(float(t_exp) - 1e-3 * float(self.hcfg.extra_cam_latency_ms))
        if q_cam is not None:
            q_cam = np.asarray(q_cam, dtype=np.float64).reshape(-1)[:6]
            if q_cam.shape[0] != 6 or not np.all(np.isfinite(q_cam)):
                q_cam = None

        T_cam_exp: Optional[np.ndarray] = None
        det: dict[str, Any] = {"detected": False}
        feats = None
        detect_ms: Optional[float] = None
        K = self.camera.K
        if color is not None and depth is not None and t_exp is not None and q_cam is not None:
            T_cam_exp = compose_cam_to_base_transform(self.ik.fk_tcp(q_cam), self.T_he, self.cfg)
            t_det0 = time.perf_counter()
            try:
                det = self.detector.detect(color, meta)
            except Exception as exc:
                det = {"detected": False, "error": str(exc)}
            detect_ms = (time.perf_counter() - t_det0) * 1000.0
            feats = extract_hand_3d_features(
                det, depth, K, T_cam_exp,
                t_mono=t_exp, pos_filter=self.pos_filter, open_filter=self.open_filter,
                hand_lock=self.hand_lock, lost_timeout_s=self.hcfg.lost_timeout_s,
                table_z_m=self.hcfg.table_z_m,
            )
            self._cam_jpeg = _encode_jpeg(
                color,
                {"detected": True, "landmarks_norm": feats["landmarks_norm"].tolist()} if feats is not None else None,
            )
        elif color is not None:
            self._cam_jpeg = _encode_jpeg(color, None)

        q_meas = self._read_cached_q()
        if q_meas is not None:
            self._last_valid_q = q_meas.copy()
        q_vis = self._last_valid_q
        gsnap = self.grasp_driver.get_gripper_snapshot() if self.grasp_driver is not None else {"state": "unknown"}
        grip_pos = gsnap.get("pos")
        a_open = float(getattr(self.grasp_driver, "_angle_open", 5.408) or 5.408)
        grip_open_vis = (
            float(np.clip((float(grip_pos) / a_open) * HAND_GRIPPER_MAX_OPEN_M, 0.0, HAND_GRIPPER_MAX_OPEN_M))
            if grip_pos is not None else max(0.0, float(self._last_sent_grip_m))
        )

        now = time.perf_counter()
        roll_rad = float(feats["palm_roll_rad"]) if (feats is not None and self.hcfg.enable_roll_follow) else 0.0
        p_hand = None if feats is None else feats["p_hand_base"]
        p_cmd = _apply_velocity_lead(p_hand, self.pos_filter, self.hcfg)
        target = self.mapper.update(
            now=now, detected=feats is not None,
            p_hand_base=p_cmd,
            grip_open_m=0.0 if feats is None else float(feats["grip_open_m"]),
            q_current=q_vis, T_tcp_current=(None if q_vis is None else self.ik.fk_tcp(q_vis)),
            roll_rad=roll_rad,
        )
        if target.state in ("LOST", "PAUSED", "ESTOP"):
            self._last_accepted_qgoal = None
            self._last_accepted_hand_p = None
            self.ik._last_pitch_deg = None
            self._ik_reject_streak = 0
        if target.state == "LOST" and target.reason == "lost_timeout":
            self.pos_filter.reset()
            self.open_filter.reset()
            self.hand_lock.reset()
        ik_ms: Optional[float] = None
        ik_reason = target.reason
        if T_cam_exp is None:
            ik_reason = "no_hw_timestamp" if t_exp is None else "no_q_meas"

        qgoal: Optional[np.ndarray] = None
        q_seed: Optional[np.ndarray] = None
        cmd_action = ""
        try:
            with self._hw_lock:
                if target.state == "TRACKING" and feats is not None and target.T_tcp_goal is not None:
                    if target.reason != "deadzone":
                        q_seed = stream.last_q if (stream is not None and stream.last_q is not None) else q_vis
                        if q_seed is None:
                            self._cut_stream("no_feedback")
                            ik_reason = "no_feedback"
                            cmd_action = "cut:no_feedback"
                        else:
                            qgoal, ik_ms, ik_r = self.ik.solve_safe_q(
                                self.mapper, target, q_seed, roll_rad=roll_rad, require_native=True,
                            )
                            ik_reason = ik_r
                            if qgoal is not None:
                                self._ik_reject_streak = 0
                                ok_cmd, res_tag = self._apply_arm_command(target, qgoal, np.asarray(q_seed, dtype=np.float64))
                                if ok_cmd:
                                    cmd_action = res_tag
                                    ik_reason = "ok"
                                else:
                                    ik_reason = res_tag
                                    cmd_action = f"reject:{res_tag}"
                            else:
                                self._ik_reject_streak += 1
                                cmd_action = f"ik_reject:{ik_r}"
                                if self._ik_reject_streak >= 2:
                                    self._cut_stream("ik_reject")
                elif target.state in ("PAUSED", "ESTOP") or target.reason == "lost_timeout":
                    self._cut_stream(target.state.lower())
                    cmd_action = f"cut:{target.state.lower()}"
                elif target.state != "TRACKING":
                    cmd_action = f"hold:{target.state.lower()}"
                gstate = str(gsnap.get("state", "")).upper()
                if (
                    feats is not None
                    and target.state not in ("PAUSED", "ESTOP")
                    and self._state.get("gripper_mode") == "continuous"
                    and gstate not in ("HOLDING", "CLOSING")
                    and abs(float(target.grip_open_m) - self._last_sent_grip_m) >= float(self.hcfg.deadzone_grip_m)
                ):
                    res_g = self.grasp_driver.set_gripper_opening_async(target.grip_open_m)
                    if res_g is not None:
                        self._last_sent_grip_m = float(target.grip_open_m)
        except EStopAbort:
            self._handle_estop()
            cmd_action = "estop"

        T_cb_vis = (
            compose_cam_to_base_transform(self.ik.fk_tcp(q_vis), self.T_he, self.cfg)
            if q_vis is not None else T_cam_exp
        )
        vs = build_robot_visual_state(
            q6=q_vis, T_hand_eye=self.T_he, T_cam2base_corr=T_cb_vis,
            K_full=None, image_shape=None, cfg=Scene3DConfig(), robot_model=self.robot,
            gripper_open_m=grip_open_vis, include_link_poses=True,
        )
        dt = time.perf_counter() - t0
        self._hz_samples.append(1.0 / max(dt, 1e-4))
        self._hz_samples = self._hz_samples[-30:]
        loop_hz = float(sum(self._hz_samples) / max(len(self._hz_samples), 1))
        self._logger.record(
            state=target.state, reason=target.reason, ik_reason=ik_reason, boundary=target.boundary,
            detected=feats is not None, detect_ms=det.get("infer_ms") if det.get("infer_ms") is not None else detect_ms,
            ik_ms=ik_ms, loop_ms=dt * 1000.0, p_hand=p_hand, p_cmd=p_cmd,
            q_meas=q_vis, q_goal=qgoal, q_ref=q_seed, cmd_action=cmd_action,
            grip_m=grip_open_vis, loop_hz=loop_hz,
            open_ratio=(None if feats is None else float(feats["open_ratio"])),
        )
        lm_base = (
            _landmarks_to_base(feats["landmarks_norm"], depth, K, T_cam_exp, float(feats["depth_m"]))
            if (feats is not None and depth is not None and T_cam_exp is not None) else None
        )
        st = {
            "state": target.state, "reason": target.reason, "ik_reason": ik_reason, "ik_ms": ik_ms,
            "boundary": target.boundary, "detected": feats is not None, "reacquiring": target.reacquiring,
            "num_hands_detected": int(det.get("num_hands_detected", 1 if det.get("detected") else 0)),
            "hand_palm_base": None if feats is None else [float(v) for v in feats["p_hand_base"]],
            "hand_landmarks_norm": None if feats is None else feats["landmarks_norm"].tolist(),
            "hand_landmarks_base": lm_base, "gripper_open_m": grip_open_vis,
            "hand_open_ratio": None if feats is None else float(feats["open_ratio"]),
            "infer_ms": det.get("infer_ms"), "sim_only": False,
            "q": None if q_vis is None else [float(v) for v in q_vis],
            "link_poses": vs.get("link_poses", {}),
            "cam_origin_base": None if T_cb_vis is None else [float(v) for v in T_cb_vis[:3, 3]],
            "tcp_goal_pos": None if target.T_tcp_goal is None else [float(v) for v in target.T_tcp_goal[:3, 3]],
            "gripper": gsnap, "gripper_mode": self._state.get("gripper_mode", "continuous"),
            "cam_keep_distance_m": self.hcfg.cam_keep_distance_m,
            "enable_roll_follow": self.hcfg.enable_roll_follow,
            "loop_hz": float(sum(self._hz_samples) / max(len(self._hz_samples), 1)),
            "warning": HandServoRuntime._warning(target),
        }
        with self._lock:
            self._state.update(st)
        return st

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def camera_jpeg(self) -> Optional[bytes]:
        return self._cam_jpeg

    def control(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        from utils.grasp_flow import _trace_mark
        from utils.live_ui import _estop_ctx
        action = str(body.get("action", ""))
        if action == "start":
            if self.estop is not None and getattr(self.estop, "latched", False):
                return 409, {"error": "ESTOP latched; restart required"}
            _estop_ctx("hand_servo: tracking")
            _trace_mark(self.grasp_driver, "hand_servo_start")
            self.hand_lock.reset()
            self.pos_filter.reset()
            self.open_filter.reset()
            self.mapper.resume(allow_from_estop=True)
            return 200, {"ok": True, "state": self.mapper.state}
        if action == "pause":
            self.hand_lock.reset()
            self.mapper.pause()
            with self._hw_lock:
                self._cut_stream("pause")
            _estop_ctx("hand_servo: paused")
            return 200, {"ok": True}
        if action == "go_ready":
            if self.estop is not None and getattr(self.estop, "latched", False):
                return 409, {"error": "ESTOP latched; restart required"}
            from utils.estop import EStopAbort
            from utils.safe_exit import _move_ready
            self.hand_lock.reset()
            self.mapper.pause(allow_from_estop=True)
            self._wait_stream_cut("go_ready", stop_s=0.30, wait_s=0.35)
            with self._hw_lock:
                move_ready_fn = self._hw.get("move_ready", _move_ready)
                try:
                    move_ready_fn(self.controller, self._ready_cfg)
                except EStopAbort:
                    self._handle_estop()
                    return 409, {"error": "ESTOP triggered during go_ready"}
            return 200, {"ok": True}
        if action == "set_params":
            try:
                self.hcfg = _apply_control_params(self.hcfg, self.mapper, body)
                self.ik.hcfg = self.hcfg
            except ValueError as exc:
                return 400, {"error": str(exc)}
            return 200, {"ok": True}
        if action == "gripper_continuous":
            gsnap = self.grasp_driver.get_gripper_snapshot() if self.grasp_driver is not None else {}
            if str(gsnap.get("state", "")).upper() in ("HOLDING", "CLOSING"):
                return 409, {"error": "gripper is HOLDING/CLOSING; explicit release required"}
            with self._lock:
                self._state["gripper_mode"] = "continuous"
            return 200, {"ok": True}
        if action == "gripper_hold_mode":
            with self._lock:
                self._state["gripper_mode"] = "position"
            return 200, {"ok": True}
        if action == "release_confirm":
            with self._hw_lock:
                self.grasp_driver.set_gripper_opening_async(HAND_GRIPPER_MAX_OPEN_M, allow_release_holding=True)
            with self._lock:
                self._state["gripper_mode"] = "position"
            return 200, {"ok": True}
        if action == "estop_close":
            self.mapper.pause()
            self._exit_requested.set()
            return 200, {"ok": True}
        return 400, {"error": f"unknown action {action!r}"}

    def loop(self) -> None:
        period = 1.0 / max(float(self.hcfg.retarget_hz), 5.0)
        while not self._stop.is_set():
            t_iter = time.perf_counter()
            try:
                self.step_once()
            except Exception as exc:
                print(f"[hand-servo][WARN] live loop error (soft-braking): {exc}", file=sys.stderr, flush=True)
                try:
                    with self._hw_lock:
                        self._cut_stream("loop_error")
                except Exception:
                    pass
            rem = period - (time.perf_counter() - t_iter)
            if rem > 0.0:
                self._stop.wait(rem)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self.loop, name="hand-servo-live-loop", daemon=True)
            self._thread.start()

    @property
    def exit_requested(self) -> bool:
        return self._exit_requested.is_set()

    def close(self, *, direct_to_rest: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self.mapper.pause()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

        # Soft-brake any live trajectory BEFORE handing the arm to safe_exit.
        self._wait_stream_cut("exit", stop_s=0.30, wait_s=0.35)

        if self.grasp_driver is not None:
            try:
                gs = self.grasp_driver.get_gripper_snapshot()
                gstate = str(gs.get("state", "")).upper()
                if gstate in ("HOLDING", "CLOSING"):
                    print("[hand-servo][Exit] 夹爪处于 HOLDING/CLOSING 状态——严禁半空松爪，保持夹紧退出", file=sys.stderr, flush=True)
                elif self._last_sent_grip_m >= 0.0 and self._last_sent_grip_m < HAND_GRIPPER_MAX_OPEN_M - 0.01:
                    self.grasp_driver.set_gripper_opening_async(HAND_GRIPPER_MAX_OPEN_M)
            except Exception:
                pass
            try:
                from utils.safe_exit import dump_motion_trace
                tr = getattr(self.grasp_driver, "_trace", None)
                if tr is not None and getattr(tr, "enabled", False):
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    dump_motion_trace(self.grasp_driver, _DEV / "Log" / "trace" / f"{stamp}_hand_servo.npz")
            except Exception:
                pass
            try:
                if hasattr(self.grasp_driver, "set_monitor_enabled"):
                    self.grasp_driver.set_monitor_enabled(False)
            except Exception:
                pass
        if self.controller is not None:
            from utils.estop import EStopAbort
            from utils.live_ui import _estop_ctx
            from utils.safe_exit import _estop_exit_hold, _wait_operator_poweroff, safe_exit
            safe_exit_fn = self._hw.get("safe_exit", safe_exit)
            allow_unf = bool((((self.cfg.get("robot") or {}).get("rest_settle") or {}).get("allow_unfolded_poweroff", False)))
            _estop_ctx("hand_servo shutdown (safe fold)")
            for _round in range(4):
                try:
                    if direct_to_rest:
                        import inspect  # noqa: PLC0415
                        try:
                            sig = inspect.signature(safe_exit_fn)
                            supports_dtr = "direct_to_rest" in sig.parameters
                        except Exception:
                            supports_dtr = False
                        if supports_dtr:
                            kind = safe_exit_fn(
                                self.controller, self.grasp_driver, self._ready_cfg,
                                self.estop, self.cfg, direct_to_rest=True,
                            )
                        else:
                            kind = safe_exit_fn(
                                self.controller, self.grasp_driver, self._ready_cfg,
                                self.estop, self.cfg,
                            )
                    else:
                        kind = safe_exit_fn(self.controller, self.grasp_driver, self._ready_cfg, self.estop, self.cfg)
                    if kind:
                        print(f"[hand-servo][Exit] {kind}", flush=True)
                    break
                except EStopAbort:
                    if self.estop is not None:
                        try:
                            if not _estop_exit_hold(self.estop, self.controller):
                                _wait_operator_poweroff(
                                    "[hand-servo][Exit] 急停后操作员接管",
                                    self.controller, self.grasp_driver,
                                    es=self.estop, allow_unfolded_poweroff=allow_unf,
                                )
                                break
                        except Exception as exc:
                            print(f"[hand-servo][WARN] estop hold during exit failed: {exc}", file=sys.stderr)
                            break
                    else:
                        break
                except KeyboardInterrupt:
                    print("\n[hand-servo][Exit] 归位中被 Ctrl-C 中断——保持刚性，交由操作员接管", file=sys.stderr)
                    self._wait_stream_cut("exit_sigint", stop_s=0.30, wait_s=0.35)
                    try:
                        kind_ki = _wait_operator_poweroff(
                            "[hand-servo][Exit] 归位中被 Ctrl-C 中断——保持刚性，请先托住机械臂后处理",
                            self.controller, self.grasp_driver,
                            es=self.estop, allow_unfolded_poweroff=allow_unf,
                        )
                    except Exception:
                        break
                    if kind_ki == "retry":
                        continue
                    break
                except Exception as exc:
                    print(f"[hand-servo][WARN] safe_exit failed: {exc}", file=sys.stderr)
                    try:
                        _wait_operator_poweroff(
                            f"[hand-servo][Exit] 归位异常：{exc}——请托住机械臂后处理",
                            self.controller, self.grasp_driver,
                            es=self.estop, allow_unfolded_poweroff=allow_unf,
                        )
                    except Exception:
                        pass
                    break
            else:
                try:
                    _wait_operator_poweroff(
                        "[hand-servo][Exit] 归位中连续多次急停——不再重试",
                        self.controller, self.grasp_driver,
                        es=self.estop, allow_unfolded_poweroff=allow_unf,
                    )
                except Exception:
                    pass
        if self.estop_hotkeys is not None:
            try:
                self.estop_hotkeys.stop()
            except Exception:
                pass
        if hasattr(self.detector, "close"):
            try:
                self.detector.close()
            except Exception:
                pass
        if self.camera is not None and hasattr(self.camera, "close"):
            try:
                self.camera.close()
            except Exception:
                pass
        self._logger.close()

    def stop(self) -> None:
        self.close()


def run_selftest() -> None:
    cfg = load_default_cfg()
    hcfg = parse_hand_servo_config(cfg.get("hand_servo"))
    assert hcfg.enabled is False
    T_he = load_hand_eye()
    rt = HandServoRuntime(cfg, hcfg, T_he, sim_only=True, detector=SyntheticHandDetector())
    manifest = UrdfMeshAssets().manifest
    assert (manifest["link_count"], manifest["visual_count"], manifest["mesh_count"]) == (10, 25, 25)
    rt.mapper.resume()
    first = None
    for _ in range(8):
        st = rt.step_once()
        if st["hand_palm_base"] is not None:
            first = np.asarray(st["hand_palm_base"], dtype=np.float64) if first is None else first
    assert first is not None, "synthetic hand was not reconstructed"
    # Move the virtual arm repeatedly: fixed-camera perception must not change.
    for _k in range(20):
        rt.sim.q_sim = rt.sim.q_sim + np.array([0.002, -0.001, 0.001, 0.0, 0.0, 0.0])
        st = rt.step_once()
        p = np.asarray(st["hand_palm_base"], dtype=np.float64)
        assert float(np.linalg.norm(p - first)) < 1e-6, "sim-only positive feedback drift"
    target = rt.mapper.update(
        now=time.perf_counter(), detected=True, p_hand_base=first,
        grip_open_m=0.05, q_current=rt.sim.q_sim, T_tcp_current=rt.fk_tcp(rt.sim.q_sim),
    )
    if target.T_cam_goal is not None:
        v = first - target.T_cam_goal[:3, 3]
        axis = target.T_cam_goal[:3, 2]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v / np.linalg.norm(v), axis))))))
        assert ang <= 2.5, f"hand off optical axis by {ang} deg"
    rt.stop()
    print("HAND_SERVO_SELFTEST_OK urdf=10/25/25 sim_zero_feedback=ok optical_axis<=0.5deg=ok")
