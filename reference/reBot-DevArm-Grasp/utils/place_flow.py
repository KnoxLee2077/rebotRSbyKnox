"""L4 Pick-and-Place execution, P-key tray teaching, dynamic refresh, and auto-clear loop.

Task book 20261127-05 T2, T3, T4. Reuses L1 C++ trajectory planners via
``grasp_flow._blended_lift_to_pose`` and ``_pregrasp_ptp``, L3 geometry/routing in
``utils/place_plan.py``, and ``TeachLock`` / ``GraspDriver.open_gripper``.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from utils import cpp_backend as _cppb
from utils.base_frame_grasp import (
    _points_m,
    j1_needed_rad,
    j1_reach_margin_rad,
    make_controller_ik_check,
)
from utils.camera_utils import compose_cam_to_base_transform, hand_eye_compensation_matrix
from utils.container_place import (
    ContainerPlaceConfig,
    CylinderRimEstimate,
    InHandObjectEstimate,
    build_container_drop_poses,
    compute_same_frame_alignment,
    fit_cylinder_rim,
    fit_rim_locked_radius,
    inspect_in_hand_object,
)
from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get
from utils import global_cam_bridge as gcb
from utils.global_cam_flow import _global_z_plane_m, predict_global_frame
from utils.grasp_flow import (
    _blended_lift_to_pose,
    _move_ready_blended,
    _move_ready_g,
    _pregrasp_ptp,
    _read_arm_joint_positions,
    _scale_limit,
    _trace_mark,
    _wait_arm_still,
    _wait_motion,
    _wait_settle,
    get_max_joint_jerk,
    get_max_joint_vel,
    rotate_j1_to_rad,
)
from utils.live_ui import _estop_ctx, _estop_recover
from utils.place_plan import (
    DropZone,
    PlaceConfig,
    PlaceGraspContext,
    analyze_place_depth,
    analyze_place_depth_multi_yaw,
    build_place_poses,
    compute_slot_xy,
    detect_dynamic_trays_from_global,
    detect_dynamic_trays_from_wrist,
    extract_object_in_tcp_rotation,
    grasp_tilt_from_pose6d,
    retargeted_open_xy_from_pose6d,
    resolve_zones_path,
    route_drop_zone,
    save_taught_zone,
    select_best_place_plan,
    solve_place_observe_candidates,
)
from utils.safe_exit import (
    _feasible_lift6d,
    _lift_ik_check,
    _make_watchdog,
    _move_ready,
    _run_path,
)
from utils.scene_3d_ref import backproject_pixels
from utils.smooth_motion import (
    _as_joint_vel_limits,
    plan_safe_duration,
    smooth_path,
)
from utils.teach_flow import (
    _mount_free_j1,
    _parse_teach_joints,
    _stiffen_j1_and_update_ready,
)
from utils.teach_lock import TeachKinematics, TeachLock
from utils.transforms import mat4_to_pose6d, pose6d_to_mat4


@dataclass
class PlaceSessionState:
    place_cfg: PlaceConfig
    active_zones: dict[str, DropZone] = field(default_factory=dict)
    slot_counts: dict[str, int] = field(default_factory=dict)
    forced_zone: Optional[str] = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.active_zones:
            self.active_zones = dict(self.place_cfg.zones)
        for name in self.active_zones:
            self.slot_counts.setdefault(name, 0)

    def active_exclude_zones(self) -> list[DropZone]:
        return list(self.active_zones.values())

    def active_exclude_classes(self) -> tuple[str, ...]:
        if self.place_cfg.mode == "dynamic":
            return tuple(self.place_cfg.dynamic_vision.tray_classes)
        return ()


def _ready_T(ready_cfg: dict[str, Any]) -> np.ndarray:
    return pose6d_to_mat4(
        float(ready_cfg.get("x", 0.25)),
        float(ready_cfg.get("y", 0.0)),
        float(ready_cfg.get("z", 0.35)),
        float(ready_cfg.get("roll", 0.0)),
        float(ready_cfg.get("pitch", 1.2)),
        float(ready_cfg.get("yaw", 0.0)),
    )


def _safe_return_holding_to_ready(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    table_z_m: float,
    j1lead_cfg: Any,
    ops: Any,
    log: Callable[[str], None] = print,
) -> bool:
    """Safely bring a held object from a low pose back to ready without releasing."""
    blended_fn = getattr(ops, "blended_lift_to_pose", _blended_lift_to_pose)
    move_ready_g_fn = getattr(ops, "move_ready_g", _move_ready_g)
    wait_motion_fn = getattr(ops, "wait_motion", _wait_motion)
    lift_ik_fn = getattr(ops, "lift_ik_check", _lift_ik_check)
    feasible_lift_fn = getattr(ops, "feasible_lift6d", _feasible_lift6d)
    mjv = get_max_joint_vel(cfg)
    mjk = get_max_joint_jerk(cfg)

    try:
        dz = blended_fn(
            controller, grasp_driver, _ready_T(ready_cfg),
            max_joint_vel=mjv, table_z_m=table_z_m,
            trace_tag="place_abort_return_blended",
            log_prefix="[Place] 携物安全退回",
        )
        if dz is not None:
            return True
    except EStopAbort:
        raise
    except Exception:
        pass

    chk = lift_ik_fn(controller)
    if chk is not None and grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose"):
        cur6d = tuple(float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose()))
        lift6d = feasible_lift_fn(
            chk[0], chk[1], cur6d, float(grasp_cfg.get("pregrasp_offset_m", 0.08)),
        )
        if lift6d is None or not controller.move_to_traj(*lift6d, duration=0.8):
            log("[Place][WARN] 低位携物直上抬升失败，保持当前构型不回 ready，不松爪")
            return False
        wait_motion_fn(controller, 0.8)

    _trace_mark(grasp_driver, "place_abort_return_ready")
    move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
    return True


def _read_latest_wrist_frame(wrist_cam: Any) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Read one fresh color/depth pair, draining a queued camera backlog when supported."""
    if wrist_cam is None:
        return None, None
    getter = getattr(wrist_cam, "get_latest_frame", None)
    if not callable(getter):
        getter = getattr(wrist_cam, "get_frame", None)
    if not callable(getter):
        return None, None
    try:
        return getter()
    except TypeError:
        # Some test doubles expose get_latest_frame without optional kwargs but
        # may still raise internally; fall back to the plain frame API.
        plain = getattr(wrist_cam, "get_frame", None)
        return plain() if callable(plain) else (None, None)


def _wait_observe_still(ops: Any, grasp_driver: Any, settle_s: float) -> None:
    wait_still_fn = getattr(ops, "wait_arm_still", None) if ops is not None else None
    if callable(wait_still_fn):
        wait_still_fn(grasp_driver, settle_s, max_wait_s=0.60)
    elif grasp_driver is not None:
        _wait_arm_still(grasp_driver, settle_s, max_wait_s=0.60)
    else:
        _wait_settle(settle_s)


def _motion_nominal_s(T_from: np.ndarray, T_to: np.ndarray, lin_vel: float, min_duration: float) -> float:
    dist = float(np.linalg.norm(np.asarray(T_to[:3, 3]) - np.asarray(T_from[:3, 3])))
    return max(float(min_duration), dist / max(1e-6, float(lin_vel)))


def _sanitize_run_token(text: Any, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip()).strip("._")
    return cleaned or fallback


def _json_safe_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


class _PlaceRunRecorder:
    """Best-effort, trace-gated session recorder for Log/place/<stamp>_*/."""

    def __init__(
        self,
        *,
        enabled: bool,
        project_root: Path,
        class_name: str,
        scan_mode: str,
        holding_at_grasp: bool,
        table_z_m: float,
        dry_run: bool,
        grasp_context: Optional[PlaceGraspContext],
        t0_mono: float,
        log: Callable[[str], None],
    ) -> None:
        self.enabled = bool(enabled)
        self._project_root = Path(project_root)
        self._t0_mono = float(t0_mono)
        self._log = log
        self._stamp = time.strftime("%Y%m%d-%H%M%S")
        self._t_start_wall = time.time()
        self._class_name = str(class_name)
        self._zone = ""
        self._slot_index: Optional[int] = None
        self._slot_count_before: Optional[int] = None
        self._scan_mode = str(scan_mode)
        self._holding_at_grasp = bool(holding_at_grasp)
        self._table_z_m = float(table_z_m)
        self._dry_run = bool(dry_run)
        self._grasp_context = None
        if grasp_context is not None:
            self._grasp_context = {
                "grasp_tilt_deg": grasp_context.grasp_tilt_deg,
                "grasp_z_m": grasp_context.grasp_z_m,
                "live_table_z_m": grasp_context.live_table_z_m,
                "jaw_width_m": grasp_context.jaw_width_m,
                "object_length_m": grasp_context.object_length_m,
                "final_grasp6d": (
                    None if grasp_context.final_grasp6d is None
                    else [float(v) for v in grasp_context.final_grasp6d]
                ),
                "q_grasp": (
                    None if grasp_context.q_grasp is None
                    else [float(v) for v in grasp_context.q_grasp]
                ),
            }
        self._stages: list[dict[str, Any]] = []
        self._observe: dict[str, Any] = {
            "n_candidates": 0,
            "n_feasible": 0,
            "hit_idx": None,
            "hit_path": None,
            "backoff_m": None,
            "tcp_z_m": None,
            "T_cam2base": None,
            "depth_valid_frac": None,
        }
        self._decision: Optional[dict[str, Any]] = None
        self._referee: Optional[dict[str, Any]] = None
        self._result: Optional[dict[str, Any]] = None
        self._obs_color: Optional[np.ndarray] = None
        self._obs_depth: Optional[np.ndarray] = None
        self.run_dir: Optional[Path] = None

    def set_route(self, *, zone: str, slot_index: Optional[int], slot_count_before: Optional[int]) -> None:
        if not self.enabled:
            return
        self._zone = str(zone)
        self._slot_index = slot_index
        self._slot_count_before = slot_count_before

    def stage(self, stage: str, *, arm_state: str = "", ok: Optional[bool] = True, note: str = "") -> None:
        if not self.enabled:
            return
        self._stages.append({
            "stage": str(stage),
            "t_s": round(max(0.0, time.monotonic() - self._t0_mono), 4),
            "arm_state": str(arm_state),
            "ok": ok,
            "note": str(note),
        })

    def fail_stage(self, stage: str, *, arm_state: str = "", reason: str = "") -> None:
        if not self.enabled:
            return
        if self._stages and self._stages[-1]["stage"] == str(stage):
            self._stages[-1]["ok"] = False
            self._stages[-1]["arm_state"] = str(arm_state)
            self._stages[-1]["note"] = str(reason)
        else:
            self.stage(stage, arm_state=arm_state, ok=False, note=reason)

    def set_observe_candidates(self, *, n_candidates: int, n_feasible: int) -> None:
        if not self.enabled:
            return
        self._observe["n_candidates"] = int(n_candidates)
        self._observe["n_feasible"] = int(n_feasible)

    def set_observe_hit(self, *, hit_idx: int, hit_path: str, backoff_m: float, tcp_z_m: float) -> None:
        if not self.enabled:
            return
        self._observe["hit_idx"] = int(hit_idx)
        self._observe["hit_path"] = str(hit_path)
        self._observe["backoff_m"] = float(backoff_m)
        self._observe["tcp_z_m"] = float(tcp_z_m)

    def set_observe_capture(
        self,
        *,
        color_bgr: Optional[np.ndarray],
        depth_mm: Optional[np.ndarray],
        T_cam2base: Optional[np.ndarray],
        depth_valid_frac: Optional[float],
    ) -> None:
        if not self.enabled:
            return
        self._obs_color = None if color_bgr is None else np.asarray(color_bgr).copy()
        self._obs_depth = None if depth_mm is None else np.asarray(depth_mm).copy()
        self._observe["T_cam2base"] = None if T_cam2base is None else np.asarray(T_cam2base, dtype=np.float64).tolist()
        self._observe["depth_valid_frac"] = None if depth_valid_frac is None else round(float(depth_valid_frac), 4)

    def set_decision(self, decision: Any) -> None:
        if not self.enabled or decision is None:
            return
        self._decision = {
            "ok": bool(decision.ok),
            "reason": str(decision.reason),
            "z_surface_m": decision.z_surface_m,
            "plane_tilt_deg": float(decision.plane_tilt_deg),
            "coverage": float(decision.coverage),
            "occupied_frac": float(decision.occupied_frac),
            "n_candidates": len(decision.candidates or ()),
        }

    def set_referee(self, ref_stats: dict[str, Any], plan: Any) -> None:
        if not self.enabled:
            return
        win = None
        if plan is not None and getattr(plan, "ok", False):
            rm = plan.referee_metrics or {}
            win = {
                "slot_xy_m": [float(plan.slot_xy_m[0]), float(plan.slot_xy_m[1])],
                "yaw_deg": round(math.degrees(float(plan.yaw_rad)), 2),
                "tilt_deg": round(float(plan.tilt_deg), 2),
                "margin_deg": rm.get("margin_deg"),
                "sv_min": rm.get("sv_min"),
                "table_clear_m": rm.get("table_clear_m"),
                "z_rel_m": plan.z_rel_m,
                "surface_z_m": plan.surface_z_m,
            }
        self._referee = {
            "checked": int((ref_stats or {}).get("checked", 0)),
            "ik_ok": int((ref_stats or {}).get("ik_ok", 0)),
            "kept": int((ref_stats or {}).get("kept", 0)),
            "reject_reasons": dict((ref_stats or {}).get("reject_reasons") or {}),
            "win": win,
        }

    def set_result(self, res: Optional[dict[str, Any]], *, exc: Optional[BaseException] = None) -> None:
        if not self.enabled:
            return
        elapsed = round(max(0.0, time.monotonic() - self._t0_mono), 3)
        last_stage = self._stages[-1]["stage"] if self._stages else "context"
        if exc is not None:
            self._result = {
                "ok": False,
                "reason": type(exc).__name__,
                "stage": last_stage,
                "held_low": bool(self._holding_at_grasp),
                "returned_ready": False,
                "elapsed_s": elapsed,
                "exception": f"{type(exc).__name__}: {exc}",
            }
            return
        res_d = res or {}
        ok = bool(res_d.get("ok", False))
        self._result = {
            "ok": ok,
            "reason": str(res_d.get("reason") or ("ok" if ok else "unknown")),
            "stage": str(res_d.get("stage") or ("done" if ok else last_stage)),
            "held_low": bool(res_d.get("held_low", False)),
            "returned_ready": res_d.get("returned_ready"),
            "elapsed_s": round(float(res_d.get("elapsed_s", elapsed)), 3),
        }

    def flush(self) -> Optional[Path]:
        if not self.enabled:
            return None
        try:
            place_root = self._project_root / "Log" / "place"
            place_root.mkdir(parents=True, exist_ok=True)
            cls_tok = _sanitize_run_token(self._class_name, "item")
            zone_tok = _sanitize_run_token(self._zone, "unknown")
            slot_tok = "snone" if self._slot_index is None else f"s{int(self._slot_index)}"
            base_name = f"{self._stamp}_{cls_tok}_{zone_tok}_{slot_tok}"
            run_dir = place_root / base_name
            suffix = 1
            while run_dir.exists():
                run_dir = place_root / f"{base_name}_{suffix}"
                suffix += 1
            run_dir.mkdir(parents=True, exist_ok=True)

            payload = {
                "schema": "place_run/1",
                "kind": "place",
                "stamp": self._stamp,
                "t_start_wall": self._t_start_wall,
                "t_end_wall": time.time(),
                "class_name": self._class_name,
                "zone": self._zone,
                "slot_index": self._slot_index,
                "slot_count_before": self._slot_count_before,
                "scan_mode": self._scan_mode,
                "holding_at_grasp": self._holding_at_grasp,
                "table_z_m": self._table_z_m,
                "dry_run": self._dry_run,
                "grasp_context": self._grasp_context,
                "stages": self._stages,
                "observe": self._observe,
                "decision": self._decision,
                "referee": self._referee,
                "result": self._result,
            }
            info_path = run_dir / "info.json"
            tmp_json = run_dir / "info.json.tmp"
            tmp_json.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=_json_safe_default),
                encoding="utf-8",
            )
            os.replace(tmp_json, info_path)

            if self._obs_color is not None:
                tmp_c = run_dir / "observe_color.tmp.png"
                if cv2.imwrite(str(tmp_c), np.asarray(self._obs_color)):
                    os.replace(tmp_c, run_dir / "observe_color.png")
            if self._obs_depth is not None:
                d_arr = np.asarray(self._obs_depth)
                if d_arr.dtype != np.uint16:
                    d_arr = np.clip(
                        np.nan_to_num(d_arr, nan=0.0, posinf=0.0, neginf=0.0), 0, 65535
                    ).astype(np.uint16)
                tmp_d = run_dir / "observe_depth_mm.tmp.png"
                if cv2.imwrite(str(tmp_d), d_arr):
                    os.replace(tmp_d, run_dir / "observe_depth_mm.png")

            self.run_dir = run_dir
            return run_dir
        except Exception as exc:
            self._log(f"[Place][WARN] 会话日志写入失败（{exc}）")
            return None


def _execute_closed_loop_place_sequence(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    place_state: PlaceSessionState,
    class_name: str,
    *,
    zone: DropZone,
    slot_idx: int,
    cur_cnt: int,
    holding_at_grasp: bool,
    table_z_m: float,
    j1lead_cfg: Any,
    ops: Any,
    wrist_cam: Any,
    K: np.ndarray,
    T_hand_eye: np.ndarray,
    wrist_image_shape: tuple[int, int],
    grasp_context: PlaceGraspContext,
    log: Callable[[str], None],
    t0: float,
    run_log: Any = None,
) -> dict[str, Any]:
    """Wrist-observed closed-loop placement sequence (L4 orchestration)."""
    pcfg = place_state.place_cfg
    cl = pcfg.closed_loop
    estop_ctx_fn = getattr(ops, "estop_ctx", _estop_ctx)
    blended_fn = getattr(ops, "blended_lift_to_pose", _blended_lift_to_pose)
    ptp_fn = getattr(ops, "pregrasp_ptp", _pregrasp_ptp)
    wait_motion_fn = getattr(ops, "wait_motion", _wait_motion)
    wait_settle_fn = getattr(ops, "wait_settle", _wait_settle)
    read_q_fn = getattr(ops, "read_arm_joint_positions", _read_arm_joint_positions)
    move_ready_g_fn = getattr(ops, "move_ready_g", _move_ready_g)
    mjv = get_max_joint_vel(cfg)
    mjk = get_max_joint_jerk(cfg)

    arm_state = "grasp_low" if holding_at_grasp else "ready"
    if run_log is not None and (not run_log._stages or run_log._stages[-1]["stage"] != "context"):
        run_log.stage("context", arm_state=arm_state)

    def _abort(reason: str, *, stage: str) -> dict[str, Any]:
        _trace_mark(
            grasp_driver,
            "place_abort",
            reason=str(reason),
            stage=str(stage),
            arm_state=str(arm_state),
            holding_at_grasp=bool(holding_at_grasp),
            zone=zone.name,
            slot_index=int(slot_idx),
            elapsed_s=round(time.monotonic() - t0, 3),
        )
        if run_log is not None:
            run_log.fail_stage(stage, arm_state=arm_state, reason=reason)
        log(f"[Place][WARN] 闭环放置中止（{reason}, stage={stage}），不松爪，携物安全退回 ready")
        ret_ok = True
        if arm_state == "ready":
            log("[Place] 已在 ready 安全位，保持当前构型不松爪")
        elif arm_state == "observe_high":
            try:
                move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
            except EStopAbort:
                raise
            except Exception:
                ret_ok = _safe_return_holding_to_ready(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    table_z_m, j1lead_cfg, ops, log=log,
                )
        else:
            ret_ok = _safe_return_holding_to_ready(
                controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                table_z_m, j1lead_cfg, ops, log=log,
            )
        return {
            "ok": False, "reason": reason, "stage": stage, "zone": zone.name, "slot_index": slot_idx,
            "held_low": not ret_ok, "returned_ready": ret_ok, "closed_loop": True,
        }

    ops_ik_check = getattr(ops, "ik_check", None)
    ik_check = ops_ik_check
    if ik_check is None and hasattr(controller, "_model") and getattr(controller, "_running", False):
        ik_check = make_controller_ik_check(controller)
    cpp_planner = getattr(ops, "cpp_planner", None)
    if (
        cpp_planner is None
        and ops_ik_check is None
        and hasattr(controller, "_model")
        and getattr(controller, "_running", False)
        and _cppb.is_available()
    ):
        try:
            margin_deg = max(
                10.0,
                float(((grasp_cfg or {}).get("ik_candidates") or {}).get("joint_limit_margin_deg") or 10.0),
            )
            margin_rad = math.radians(margin_deg)
            cpp_planner = _cppb.build_planner(controller, margin_rad)
        except Exception as exc:
            log(f"[Place][WARN] C++ IkPlannerCore 裁判构建失败，回退 Python IK：{exc}")
            cpp_planner = None
    try:
        q_now = read_q_fn(controller)
    except Exception:
        q_now = getattr(controller, "_q_target", None)

    base_table_hint = (
        float(grasp_context.live_table_z_m)
        if (
            grasp_context.live_table_z_m is not None
            and math.isfinite(float(grasp_context.live_table_z_m))
        )
        else float(table_z_m)
    )
    surface_hint = (
        float(zone.surface_z_m)
        if zone.surface_z_m is not None
        else base_table_hint + float(zone.tray_bottom_m)
    )
    grasp_tilt = grasp_context.grasp_tilt_deg
    if grasp_tilt is None:
        grasp_tilt = grasp_tilt_from_pose6d(grasp_context.final_grasp6d)
    if grasp_tilt is None:
        return _abort("missing_grasp_tilt", stage="context")
    open_xy = retargeted_open_xy_from_pose6d(
        grasp_context.final_grasp6d,
        zone.xy_base_m,
        yaw_offset_rad=zone.yaw_rad,
    )
    if (
        grasp_context.grasp_z_m is None
        or grasp_context.live_table_z_m is None
        or not math.isfinite(float(grasp_context.grasp_z_m))
        or not math.isfinite(float(grasp_context.live_table_z_m))
    ):
        return _abort("missing_grasp_height", stage="context")

    q_grasp_ctx = grasp_context.q_grasp
    if q_grasp_ctx is None and holding_at_grasp and q_now is not None:
        q_arr = np.asarray(q_now, dtype=np.float64).reshape(-1)
        if q_arr.size >= 6:
            q_grasp_ctx = tuple(float(v) for v in q_arr[:6])

    if run_log is not None:
        run_log.stage("observe_plan", arm_state=arm_state)
    obs_candidates = solve_place_observe_candidates(
        zone,
        surface_z_m=surface_hint,
        grasp_tilt_deg=grasp_tilt,
        T_hand_eye=T_hand_eye,
        K=np.asarray(K, dtype=np.float64),
        image_shape=wrist_image_shape,
        place_cfg=pcfg,
        T_compensation=hand_eye_compensation_matrix(cfg),
        open_xy_m=open_xy,
        q_grasp=q_grasp_ctx,
        final_grasp6d=grasp_context.final_grasp6d,
        ik_check=ik_check,
        cpp_planner=cpp_planner,
    )
    if not obs_candidates:
        return _abort("observe_pose_unreachable", stage="observe_plan")

    feasible_obs: list[tuple[Any, np.ndarray]] = []
    for cand in obs_candidates[:80]:
        if len(feasible_obs) >= 8:
            break
        qsol = cand.q_ik
        if qsol is None:
            qsol = ik_check(cand.T_tcp, q_now) if (ik_check is not None and q_now is not None) else np.zeros(6, dtype=np.float64)
        if qsol is not None:
            feasible_obs.append((cand, np.asarray(qsol, dtype=np.float64).reshape(-1)[:6]))
    if run_log is not None:
        run_log.set_observe_candidates(n_candidates=len(obs_candidates), n_feasible=len(feasible_obs))
    if not feasible_obs:
        return _abort("observe_ik_failed", stage="observe_plan")

    preferred_xy = compute_slot_xy(zone, slot_idx)

    T_observe = None
    q_observe = None
    obs_sel = None
    try:
        if run_log is not None:
            run_log.stage("observe_carry", arm_state=arm_state)
        estop_ctx_fn(f"Place: observe {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_observe_carry")
        arrived = False
        if holding_at_grasp and pcfg.direct_carry_from_grasp:
            for idx, (cand, q_cand) in enumerate(feasible_obs):
                dz_obs = blended_fn(
                    controller, grasp_driver, cand.T_tcp,
                    max_joint_vel=mjv, table_z_m=table_z_m,
                    vel_scale=pcfg.carry_vel_scale,
                    pregrasp_offset_m=max(0.055, float(zone.tray_wall_m) + 0.030),
                    min_lift_m=max(0.050, float(zone.tray_wall_m) + 0.025),
                    q_seed_fallback=q_cand,
                    trace_tag="place_observe_carry_blended",
                    log_prefix=f"[Place] 抓后直飞观察位 {zone.name}",
                )
                if dz_obs is not None:
                    T_observe = cand.T_tcp
                    q_observe = q_cand
                    obs_sel = cand
                    arrived = True
                    if run_log is not None:
                        run_log.set_observe_hit(
                            hit_idx=idx, hit_path="blended",
                            backoff_m=float(cand.backoff_m), tcp_z_m=float(cand.tcp_z_m),
                        )
                    log(f"[Place] 抓后直飞观察位命中候选 #{idx + 1}/{len(feasible_obs)}")
                    break

        if not arrived:
            if arm_state == "grasp_low":
                if not _safe_return_holding_to_ready(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    table_z_m, j1lead_cfg, ops, log=log,
                ):
                    _trace_mark(
                        grasp_driver, "place_abort",
                        reason="observe_carry_retreat_failed", stage="observe_carry",
                        arm_state=arm_state, holding_at_grasp=bool(holding_at_grasp),
                        zone=zone.name, slot_index=int(slot_idx),
                        elapsed_s=round(time.monotonic() - t0, 3),
                    )
                    if run_log is not None:
                        run_log.fail_stage("observe_carry", arm_state=arm_state, reason="observe_carry_retreat_failed")
                    return {
                        "ok": False, "reason": "observe_carry_retreat_failed", "stage": "observe_carry",
                        "zone": zone.name, "slot_index": slot_idx, "held_low": True,
                        "returned_ready": False, "closed_loop": True,
                    }
                arm_state = "ready"
            carry_mjv = _scale_limit(mjv, pcfg.carry_vel_scale)
            carry_mjk = _scale_limit(mjk, pcfg.carry_vel_scale)
            curT = (
                grasp_driver.get_tcp_pose()
                if grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose")
                else np.asarray(feasible_obs[0][0].T_tcp, dtype=np.float64)
            )
            for idx, (cand, q_cand) in enumerate(feasible_obs):
                nom_obs = _motion_nominal_s(
                    curT, cand.T_tcp, float(cl.transfer_lin_vel_m_s), float(cl.transfer_min_duration_s),
                )
                if ptp_fn(
                    controller, grasp_driver, cand.T_tcp,
                    nominal_s=nom_obs, max_joint_vel=carry_mjv, max_joint_jerk=carry_mjk,
                    table_z_m=surface_hint, phase_sync=True,
                    label=f"place-observe:{zone.name}",
                ):
                    T_observe = cand.T_tcp
                    q_observe = q_cand
                    obs_sel = cand
                    arrived = True
                    if run_log is not None:
                        run_log.set_observe_hit(
                            hit_idx=idx, hit_path="ptp",
                            backoff_m=float(cand.backoff_m), tcp_z_m=float(cand.tcp_z_m),
                        )
                    log(f"[Place] 退回 ready 后 PTP 观察位命中候选 #{idx + 1}/{len(feasible_obs)}")
                    break
            if not arrived:
                for idx, (cand, q_cand) in enumerate(feasible_obs[:3]):
                    dist = float(np.linalg.norm(cand.T_tcp[:3, 3] - curT[:3, 3]))
                    nom_obs = _motion_nominal_s(
                        curT, cand.T_tcp, float(cl.transfer_lin_vel_m_s), float(cl.transfer_min_duration_s),
                    )
                    dur = max(nom_obs, dist / float(cl.cartesian_min_lin_vel_m_s))
                    if controller.move_to_traj(*mat4_to_pose6d(cand.T_tcp), duration=dur):
                        wait_motion_fn(controller, dur)
                        T_observe = cand.T_tcp
                        q_observe = q_cand
                        obs_sel = cand
                        arrived = True
                        if run_log is not None:
                            run_log.set_observe_hit(
                                hit_idx=idx, hit_path="cartesian",
                                backoff_m=float(cand.backoff_m), tcp_z_m=float(cand.tcp_z_m),
                            )
                        log(f"[Place] 退回 ready 后 Cartesian 观察位命中候选 #{idx + 1}/{min(3, len(feasible_obs))}")
                        break
        if arrived:
            arm_state = "observe_high"
        else:
            return _abort("observe_carry_failed", stage="observe_carry")

        # The only deliberate full stop before release: measured-still + fresh frame.
        if run_log is not None:
            run_log.stage("observe_capture", arm_state=arm_state)
        _wait_observe_still(ops, grasp_driver, max(0.08, float(pcfg.pre_place_settle_s)))
        _trace_mark(grasp_driver, "place_observe_snapshot")
        color_bgr, depth_mm = _read_latest_wrist_frame(wrist_cam)
        if depth_mm is None:
            if run_log is not None:
                run_log.set_observe_capture(
                    color_bgr=color_bgr, depth_mm=None, T_cam2base=None, depth_valid_frac=0.0,
                )
            return _abort("observe_depth_invalid", stage="observe_capture")
        T_tcp_actual = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64)
        T_cam2base = compose_cam_to_base_transform(T_tcp_actual, np.asarray(T_hand_eye, dtype=np.float64), cfg)
        if run_log is not None:
            d_arr = np.asarray(depth_mm)
            dvf = float(np.count_nonzero(np.isfinite(d_arr) & (d_arr > 0))) / float(d_arr.size) if d_arr.size > 0 else 0.0
            run_log.set_observe_capture(
                color_bgr=color_bgr, depth_mm=depth_mm, T_cam2base=T_cam2base, depth_valid_frac=dvf,
            )

        if run_log is not None:
            run_log.stage("observe_decision", arm_state=arm_state)
        att_cfg_raw = (grasp_cfg or {}).get("attitude_select") or {}
        ik_cfg_raw = (grasp_cfg or {}).get("ik_candidates") or {}
        finger_half = float(
            att_cfg_raw.get("finger_half_thickness_m")
            or ik_cfg_raw.get("finger_half_thickness_m")
            or 0.008
        )
        decision = analyze_place_depth_multi_yaw(
            depth_mm,
            np.asarray(K, dtype=np.float64),
            T_cam2base,
            zone,
            place_cfg=pcfg,
            preferred_xy_m=preferred_xy,
            surface_hint_z_m=surface_hint,
            grasp_tilt_deg=grasp_tilt,
            jaw_width_m=grasp_context.jaw_width_m,
            object_length_m=grasp_context.object_length_m,
            finger_half_thickness_m=finger_half,
            open_xy_m=open_xy,
        )
        _trace_mark(
            grasp_driver,
            "place_observe_decision",
            ok=bool(decision.ok),
            reason=str(decision.reason),
            z_surface_m=None if decision.z_surface_m is None else round(float(decision.z_surface_m), 5),
            plane_tilt_deg=round(float(decision.plane_tilt_deg), 2),
            coverage=round(float(decision.coverage), 4),
            occupied_frac=round(float(decision.occupied_frac), 4),
            n_candidates=len(decision.candidates),
        )
        if run_log is not None:
            run_log.set_decision(decision)
        z_surf_txt = "None" if decision.z_surface_m is None else f"{decision.z_surface_m:+.4f}m"
        log(
            f"[Place][Obs] ok={decision.ok} reason={decision.reason} "
            f"z_surface={z_surf_txt} plane_tilt={decision.plane_tilt_deg:.1f}° "
            f"coverage={decision.coverage:.2f} occ={decision.occupied_frac:.2f} cand={len(decision.candidates)}"
        )
        if not decision.ok or not decision.candidates or decision.z_surface_m is None:
            return _abort(decision.reason or "no_free_slot", stage="observe_decision")

        if run_log is not None:
            run_log.stage("place_plan", arm_state=arm_state)
        try:
            q_at_obs = read_q_fn(controller)
        except Exception:
            q_at_obs = q_observe
        R_obj_in_tcp = extract_object_in_tcp_rotation(grasp_context.final_grasp6d)
        plan, ref_stats = select_best_place_plan(
            zone,
            slot_idx,
            decision,
            table_z_m=table_z_m,
            place_cfg=pcfg,
            grasp_cfg=grasp_cfg,
            grasp_context=grasp_context,
            q_obs=q_at_obs,
            cpp_planner=cpp_planner,
            ik_check=ik_check,
            T_hand_eye=T_hand_eye,
            R_obj_in_tcp=R_obj_in_tcp,
            open_xy_0=open_xy,
        )
        ref_reasons = ref_stats.get("reject_reasons") or {}
        if plan is not None and plan.ok:
            rm = plan.referee_metrics or {}
            _trace_mark(
                grasp_driver,
                "place_referee",
                ok=True,
                checked=int(ref_stats.get("checked", 0)),
                ik_ok=int(ref_stats.get("ik_ok", 0)),
                kept=int(ref_stats.get("kept", 0)),
                reject_reasons=dict(ref_reasons),
                win_yaw_deg=round(math.degrees(float(plan.yaw_rad)), 2),
                margin_deg=rm.get("margin_deg"),
                table_clear_m=rm.get("table_clear_m"),
                referee_score=round(float(plan.referee_score), 4),
            )
            if run_log is not None:
                run_log.set_referee(ref_stats, plan)
            log(
                f"[Place][Ref] checked={ref_stats.get('checked', 0)} ik_ok={ref_stats.get('ik_ok', 0)} "
                f"kept={ref_stats.get('kept', 0)} win_yaw={math.degrees(plan.yaw_rad):+.0f}° "
                f"score={plan.referee_score:+.3f} twist={float(rm.get('twist_rad', 0.0)):.2f}rad "
                f"margin={float(rm.get('margin_deg', 0.0)):.1f}° clear={float(rm.get('table_clear_m', 0.0))*1000.0:.1f}mm"
            )
            chosen_xy = plan.slot_xy_m
        else:
            _trace_mark(
                grasp_driver,
                "place_referee",
                ok=False,
                checked=int(ref_stats.get("checked", 0)),
                ik_ok=int(ref_stats.get("ik_ok", 0)),
                kept=int(ref_stats.get("kept", 0)),
                reject_reasons=dict(ref_reasons),
            )
            if run_log is not None:
                run_log.set_referee(ref_stats, plan)
            post_ik_keys = ("table_clearance", "margin_deg", "singular_sv")
            post_ik_reasons = {k: v for k, v in ref_reasons.items() if k in post_ik_keys}
            pick_from = post_ik_reasons or ref_reasons
            top_reason = max(pick_from.items(), key=lambda kv: kv[1])[0] if pick_from else "place_ik_failed"
            log(
                f"[Place][Ref][WARN] checked={ref_stats.get('checked', 0)} ik_ok={ref_stats.get('ik_ok', 0)} "
                f"kept={ref_stats.get('kept', 0)} reject_reasons={ref_reasons}"
            )
            return _abort(str(top_reason), stage="place_plan")

        z_surf_local = float(plan.surface_z_m if plan.surface_z_m is not None else decision.z_surface_m)

        # Observation -> pre-place: joint-space PTP preferred, with non-creeping fallback.
        if run_log is not None:
            run_log.stage("transfer", arm_state=arm_state)
        estop_ctx_fn(f"Place: transfer {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_transfer_pre")
        T_cur = T_observe
        nom_transfer = _motion_nominal_s(T_cur, plan.T_pre_place, float(cl.transfer_lin_vel_m_s), float(cl.transfer_min_duration_s))
        transferred = bool(ptp_fn(
            controller, grasp_driver, plan.T_pre_place,
            nominal_s=nom_transfer, max_joint_vel=mjv, max_joint_jerk=mjk,
            table_z_m=z_surf_local, phase_sync=True,
            label=f"place-transfer:{zone.name}",
        ))
        if not transferred:
            pre6d = mat4_to_pose6d(plan.T_pre_place)
            dist = float(np.linalg.norm(plan.T_pre_place[:3, 3] - T_cur[:3, 3]))
            dur = max(nom_transfer, dist / float(cl.cartesian_min_lin_vel_m_s))
            if controller.move_to_traj(*pre6d, duration=dur):
                wait_motion_fn(controller, dur)
                transferred = True
        if not transferred:
            return _abort("place_transfer_failed", stage="transfer")
        arm_state = "observe_high"

        # Pre-place -> place: compact, straight-enough joint-space descent.
        if run_log is not None:
            run_log.stage("descend", arm_state=arm_state)
        wait_settle_fn(float(pcfg.pre_place_settle_s))
        estop_ctx_fn(f"Place: descend {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_descend")
        dist_z = abs(float(plan.T_pre_place[2, 3]) - float(plan.T_place[2, 3]))
        nom_desc = max(
            float(pcfg.place_descend_min_duration_s),
            float(cl.transfer_min_duration_s),
            dist_z / max(float(pcfg.place_descend_lin_vel_m_s), float(cl.cartesian_min_lin_vel_m_s)),
        )
        descended = bool(ptp_fn(
            controller, grasp_driver, plan.T_place,
            nominal_s=nom_desc, max_joint_vel=mjv, max_joint_jerk=mjk,
            max_line_dev_m=float(cl.descend_max_line_dev_m),
            table_z_m=z_surf_local,
            phase_sync=False, label=f"place-descend:{zone.name}",
        ))
        if not descended:
            place6d = mat4_to_pose6d(plan.T_place)
            dur = max(nom_desc, dist_z / float(cl.cartesian_min_lin_vel_m_s))
            if controller.move_to_traj(*place6d, duration=dur):
                wait_motion_fn(controller, dur)
                descended = True
        if not descended:
            pre6d = mat4_to_pose6d(plan.T_pre_place)
            if controller.move_to_traj(*pre6d, duration=max(0.5, nom_desc)):
                wait_motion_fn(controller, max(0.5, nom_desc))
                arm_state = "observe_high"
            else:
                arm_state = "place_low"
            return _abort("place_descend_failed", stage="descend")
        arm_state = "place_low"

        if run_log is not None:
            run_log.stage("release", arm_state=arm_state)
        wait_settle_fn(float(pcfg.place_settle_s))
        estop_ctx_fn(f"Place: release {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_release")
        grasp_driver.open_gripper()
        wait_settle_fn(float(pcfg.release_settle_s))

        if plan.T_retract is not None:
            if run_log is not None:
                run_log.stage("retract", arm_state=arm_state)
            estop_ctx_fn(f"Place: retract {zone.name}#{slot_idx}")
            _trace_mark(grasp_driver, "place_retract")
            r6d = mat4_to_pose6d(plan.T_retract)
            dist_r = float(np.linalg.norm(plan.T_retract[:3, 3] - plan.T_place[:3, 3]))
            dur_r = max(0.30, dist_r / float(cl.cartesian_min_lin_vel_m_s))
            if controller.move_to_traj(*r6d, duration=dur_r):
                wait_motion_fn(controller, dur_r)
            else:
                log("[Place][WARN] 侧放退刀失败，尝试直接高位退出（物体已释放，不再夹取）")

        if run_log is not None:
            run_log.stage("exit", arm_state=arm_state)
        estop_ctx_fn(f"Place: exit {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_exit")
        T_ready = _ready_T(ready_cfg)
        dz_exit = blended_fn(
            controller, grasp_driver, T_ready,
            max_joint_vel=mjv, table_z_m=z_surf_local,
            vel_scale=pcfg.exit_vel_scale,
            pregrasp_offset_m=max(0.055, float(zone.tray_wall_m) + float(pcfg.exit_clear_m)),
            min_lift_m=max(0.050, float(zone.tray_wall_m) + 0.040),
            fold_start_frac=0.85,
            trace_tag="place_exit_blended",
            log_prefix=f"[Place] 利落回位 {zone.name}",
        )
        if dz_exit is None:
            exit6d = mat4_to_pose6d(plan.T_exit)
            dist_x = float(np.linalg.norm(plan.T_exit[:3, 3] - plan.T_place[:3, 3]))
            dur_x = max(0.5, dist_x / float(cl.cartesian_min_lin_vel_m_s))
            if controller.move_to_traj(*exit6d, duration=dur_x):
                wait_motion_fn(controller, dur_x)
                move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
            else:
                _trace_mark(
                    grasp_driver, "place_abort",
                    reason="place_exit_failed", stage="exit",
                    arm_state=arm_state, holding_at_grasp=bool(holding_at_grasp),
                    zone=zone.name, slot_index=int(slot_idx),
                    elapsed_s=round(time.monotonic() - t0, 3),
                )
                if run_log is not None:
                    run_log.fail_stage("exit", arm_state=arm_state, reason="place_exit_failed")
                return {
                    "ok": False, "reason": "place_exit_failed", "stage": "exit",
                    "zone": zone.name, "slot_index": slot_idx, "held_low": False,
                    "returned_ready": False, "closed_loop": True,
                }

        place_state.slot_counts[zone.name] = cur_cnt + 1
        elapsed = time.monotonic() - t0
        rec = {
            "zone": zone.name,
            "slot_index": slot_idx,
            "slot_xy_m": [float(chosen_xy[0]), float(chosen_xy[1])],
            "preferred_slot_xy_m": [float(preferred_xy[0]), float(preferred_xy[1])],
            "tilt_deg": float(plan.tilt_deg),
            "yaw_deg": round(math.degrees(float(plan.yaw_rad)), 2),
            "aligned_primary": bool(plan.aligned_primary),
            "class_name": str(class_name),
            "z_surface_m": z_surf_local,
            "plane_tilt_deg": round(float(decision.plane_tilt_deg), 2),
            "coverage": float(decision.coverage),
            "occupied_frac": float(decision.occupied_frac),
            "observe_backoff_m": float(obs_sel.backoff_m),
            "observe_tcp_z_m": float(obs_sel.tcp_z_m),
            "referee_score": round(float(plan.referee_score), 4),
            "referee_metrics": dict(plan.referee_metrics or {}),
            "referee_stats": dict(ref_stats),
            "elapsed_s": round(elapsed, 3),
        }
        place_state.history.append(rec)
        log(
            f"[Place] 闭环完成 {class_name!r} -> {zone.name}#{slot_idx} "
            f"xy=({chosen_xy[0]:+.3f},{chosen_xy[1]:+.3f}) yaw={math.degrees(float(plan.yaw_rad)):+.0f}° "
            f"zsurf={z_surf_local:+.3f} tilt={plan.tilt_deg:.0f}° ({elapsed:.2f} s)"
        )
        return {
            "ok": True, "zone": zone.name, "slot_index": slot_idx,
            "slot_xy_m": chosen_xy, "tilt_deg": plan.tilt_deg,
            "yaw_deg": round(math.degrees(float(plan.yaw_rad)), 2),
            "aligned_primary": bool(plan.aligned_primary),
            "elapsed_s": elapsed, "held_low": False, "closed_loop": True,
            "z_surface_m": z_surf_local,
            "plane_tilt_deg": float(decision.plane_tilt_deg),
            "coverage": float(decision.coverage),
            "referee_score": float(plan.referee_score),
            "referee_metrics": dict(plan.referee_metrics or {}),
            "referee_stats": dict(ref_stats),
        }
    finally:
        estop_ctx_fn("idle (live view)")


def _read_jaw_gap_m(
    grasp_driver: Any,
    cfg: dict[str, Any],
    *,
    fallback_m: float = 0.030,
) -> float:
    """Estimate current inter-finger gap (m) from gripper motor angle."""
    q_grip: Optional[float] = None
    if grasp_driver is not None:
        getter = getattr(grasp_driver, "get_gripper_position", None)
        if callable(getter):
            try:
                val = getter()
                if val is not None and math.isfinite(float(val)):
                    q_grip = float(val)
            except Exception:
                q_grip = None
        if q_grip is None:
            raw_pos = getattr(grasp_driver, "_last_gripper_pos", None)
            if raw_pos is not None and math.isfinite(float(raw_pos)):
                q_grip = float(raw_pos)
    if q_grip is not None:
        rs_cfg = (((cfg or {}).get("robot") or {}).get("gripper") or {}).get("rs") or {}
        angle_open = float(rs_cfg.get("angle_open", 5.408) or 5.408)
        gap = 0.090 * (q_grip / max(1e-3, angle_open))
        return float(max(0.0, min(0.090, gap)))
    fb = float(fallback_m) if math.isfinite(float(fallback_m)) else 0.030
    return float(max(0.0, min(0.090, fb)))


def _backproject_depth_to_base(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    depth_range_m: tuple[float, float],
) -> np.ndarray:
    """Backproject a depth frame inside ``depth_range_m`` to base-frame XYZ (N, 3)."""
    depth = np.asarray(depth_mm, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    z_m = depth.astype(np.float64) * 0.001
    lo, hi = float(depth_range_m[0]), float(depth_range_m[1])
    valid = np.isfinite(z_m) & (z_m >= lo) & (z_m <= hi)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)
    vs, us = np.nonzero(valid)
    return backproject_pixels(
        vs, us, z_m[vs, us],
        np.asarray(K, dtype=np.float64),
        np.asarray(T_cam2base, dtype=np.float64),
    )


def _nominal_in_hand_estimate(
    grasp_context: Optional[PlaceGraspContext],
    *,
    jaw_gap_m: float,
) -> InHandObjectEstimate:
    """Conservative nominal block cloud in TCP frame for initial Stage-3 T_hover planning."""
    jw = float(
        grasp_context.jaw_width_m
        if (grasp_context is not None and grasp_context.jaw_width_m is not None)
        else jaw_gap_m
    )
    ol = float(
        grasp_context.object_length_m
        if (grasp_context is not None and grasp_context.object_length_m is not None)
        else 0.060
    )
    hx = 0.018
    hy = max(0.010, 0.5 * min(0.080, jw))
    hz = max(0.010, 0.5 * min(0.080, ol))
    xs = (-hx, 0.0, hx)
    ys = (-hy, 0.0, hy)
    zs = (-hz, 0.0, hz)
    pts = np.array([(x, y, z) for x in xs for y in ys for z in zs], dtype=np.float32)
    return InHandObjectEstimate(
        present=True,
        reason="nominal",
        n_pts=int(len(pts)),
        points_tcp_m=pts,
        center_tcp_m=(0.0, 0.0, 0.0),
        protrusion_below_tcp_m=hx,
        horiz_radius_m=float(math.hypot(hy, hz)),
        clearance_m=None,
        center_cam_m=None,
    )


def _execute_container_place_sequence(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    place_state: PlaceSessionState,
    class_name: str,
    *,
    zone: DropZone,
    slot_idx: int,
    cur_cnt: int,
    holding_at_grasp: bool,
    table_z_m: float,
    j1lead_cfg: Any,
    ops: Any,
    wrist_cam: Any,
    K: np.ndarray,
    T_hand_eye: np.ndarray,
    grasp_context: Optional[PlaceGraspContext],
    log: Callable[[str], None],
    t0: float,
    run_log: Any = None,
) -> dict[str, Any]:
    """Zero-extra-motion cylinder-container placement (Stage 0/3/4/5, Plan B)."""
    pcfg = place_state.place_cfg
    ccfg: ContainerPlaceConfig = getattr(pcfg, "container", None) or ContainerPlaceConfig()
    estop_ctx_fn = getattr(ops, "estop_ctx", _estop_ctx)
    blended_fn = getattr(ops, "blended_lift_to_pose", _blended_lift_to_pose)
    ptp_fn = getattr(ops, "pregrasp_ptp", _pregrasp_ptp)
    wait_settle_fn = getattr(ops, "wait_settle", _wait_settle)
    read_q_fn = getattr(ops, "read_arm_joint_positions", _read_arm_joint_positions)
    move_ready_g_fn = getattr(ops, "move_ready_g", _move_ready_g)
    mjv = get_max_joint_vel(cfg)
    mjk = get_max_joint_jerk(cfg)

    arm_state = "grasp_low" if holding_at_grasp else "ready"
    if run_log is not None and (not run_log._stages or run_log._stages[-1]["stage"] != "context"):
        run_log.stage("context", arm_state=arm_state)

    def _abort(reason: str, *, stage: str) -> dict[str, Any]:
        _trace_mark(
            grasp_driver,
            "place_abort",
            reason=str(reason),
            stage=str(stage),
            arm_state=str(arm_state),
            holding_at_grasp=bool(holding_at_grasp),
            zone=zone.name,
            slot_index=int(slot_idx),
            elapsed_s=round(time.monotonic() - t0, 3),
        )
        if run_log is not None:
            run_log.fail_stage(stage, arm_state=arm_state, reason=reason)
        log(f"[Place][Container][WARN] 容器投放中止（{reason}, stage={stage}），不松爪，携物安全退回 ready")
        ret_ok = True
        if arm_state == "ready":
            log("[Place][Container] 已在 ready 安全位，保持当前构型不松爪")
        elif arm_state == "observe_high":
            try:
                move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
            except EStopAbort:
                raise
            except Exception:
                ret_ok = _safe_return_holding_to_ready(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    table_z_m, j1lead_cfg, ops, log=log,
                )
        else:
            ret_ok = _safe_return_holding_to_ready(
                controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                table_z_m, j1lead_cfg, ops, log=log,
            )
        return {
            "ok": False, "reason": reason, "stage": stage, "zone": zone.name, "slot_index": slot_idx,
            "held_low": not ret_ok, "returned_ready": ret_ok, "container": True,
        }

    ik_check = getattr(ops, "ik_check", None)
    if ik_check is None and hasattr(controller, "_model") and getattr(controller, "_running", False):
        ik_check = make_controller_ik_check(controller)
    try:
        q_now = read_q_fn(controller)
    except Exception:
        q_now = getattr(controller, "_q_target", None)

    R_prior = float(zone.container_radius_m if zone.container_radius_m is not None else 0.043)
    H_prior = float(
        zone.container_height_m
        if zone.container_height_m is not None
        else (zone.tray_wall_m if zone.tray_wall_m > 0.0 else 0.098)
    )
    table_ref = float(
        grasp_context.live_table_z_m
        if (
            grasp_context is not None
            and grasp_context.live_table_z_m is not None
            and math.isfinite(float(grasp_context.live_table_z_m))
        )
        else table_z_m
    )
    z_rim_prior = (
        float(zone.surface_z_m) if zone.surface_z_m is not None else table_ref
    ) + H_prior
    rim_cur = CylinderRimEstimate(
        ok=True,
        reason="prior",
        center_xy_m=(float(zone.xy_base_m[0]), float(zone.xy_base_m[1])),
        radius_m=R_prior,
        z_rim_m=z_rim_prior,
        inlier_count=0,
        arc_span_deg=360.0,
        residual_mad_m=0.0,
        cavity_high_frac=0.0,
        cavity_fill_warn=False,
    )

    if run_log is not None:
        run_log.stage("observe_plan", arm_state=arm_state)
    ready_depth = getattr(grasp_context, "ready_depth_mm", None) if grasp_context is not None else None
    ready_T = getattr(grasp_context, "ready_T_cam2base", None) if grasp_context is not None else None
    if ready_depth is not None and ready_T is not None:
        try:
            pts_ready = _backproject_depth_to_base(ready_depth, K, ready_T, ccfg.rim_depth_range_m)
            est0 = fit_cylinder_rim(
                pts_ready,
                zone.xy_base_m,
                table_ref,
                ccfg,
                prior_radius_m=R_prior,
                prior_height_m=H_prior,
            )
            if est0.ok and est0.z_rim_m is not None:
                rim_cur = est0
                log(
                    f"[Place][Container] ready 帧定位成功 center=({est0.center_xy_m[0]:+.3f},{est0.center_xy_m[1]:+.3f})m "
                    f"R={est0.radius_m * 1000:.1f}mm z_rim={est0.z_rim_m * 1000:.1f}mm "
                    f"(arc={est0.arc_span_deg:.0f}°)"
                )
            else:
                log(f"[Place][Container] ready 帧未检出完整杯口（{est0.reason}），沿用先验坐标直飞 T_hover 精修")
        except Exception as exc:
            log(f"[Place][Container] ready 帧杯口定位异常（{exc}），沿用先验坐标直飞 T_hover")

    K_arr = np.asarray(K, dtype=np.float64)
    T_he_arr = np.asarray(T_hand_eye, dtype=np.float64)
    jaw_gap_m = _read_jaw_gap_m(
        grasp_driver, cfg,
        fallback_m=float(grasp_context.jaw_width_m if (grasp_context and grasp_context.jaw_width_m is not None) else 0.030),
    )
    nom_obj = _nominal_in_hand_estimate(grasp_context, jaw_gap_m=jaw_gap_m)
    hover_plan = None
    chosen_tilt = 20.0
    tilt_lo, tilt_hi = float(ccfg.place_tilt_range_deg[0]), float(ccfg.place_tilt_range_deg[1])
    mid_tilt = 0.5 * (tilt_lo + tilt_hi)
    tilt_cands = []
    for t_deg in (20.0, mid_tilt, tilt_lo, tilt_hi):
        if tilt_lo - 1e-6 <= t_deg <= tilt_hi + 1e-6 and all(abs(t_deg - x) > 1e-4 for x in tilt_cands):
            tilt_cands.append(float(t_deg))
    for t_deg in tilt_cands:
        cand_plan = build_container_drop_poses(
            rim_cur, nom_obj, table_ref, ccfg,
            target_tilt_deg=t_deg, ik_check=ik_check, q_seed=q_now,
        )
        if cand_plan.ok:
            hover_plan = cand_plan
            chosen_tilt = t_deg
            break
    if hover_plan is None or hover_plan.T_hover is None:
        return _abort("container_hover_ik_failed", stage="place_plan")

    try:
        if run_log is not None:
            run_log.stage("transfer", arm_state=arm_state)
        estop_ctx_fn(f"Place: container hover {zone.name}")
        _trace_mark(grasp_driver, "place_container_hover")
        min_lift = max(0.08, float(rim_cur.z_rim_m or z_rim_prior) - table_ref + 0.03)
        dz_h = blended_fn(
            controller,
            grasp_driver,
            hover_plan.T_hover,
            max_joint_vel=mjv,
            table_z_m=table_ref,
            vel_scale=pcfg.carry_vel_scale,
            pregrasp_offset_m=max(0.065, float(zone.tray_wall_m) + 0.035),
            min_lift_m=min_lift,
            q_seed_fallback=hover_plan.q_hover,
            trace_tag="place_container_hover_blended",
            log_prefix="[Place][Container] 直飞杯口悬停",
        )
        if dz_h is None:
            if holding_at_grasp:
                if not _safe_return_holding_to_ready(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    table_z_m, j1lead_cfg, ops, log=log,
                ):
                    return _abort("container_hover_retreat_failed", stage="transfer")
                arm_state = "ready"
            if not ptp_fn(
                controller, grasp_driver, hover_plan.T_hover,
                nominal_s=0.9, max_joint_vel=_scale_limit(mjv, pcfg.carry_vel_scale),
                max_joint_jerk=_scale_limit(mjk, pcfg.carry_vel_scale),
                table_z_m=table_ref, phase_sync=True,
                label=f"place-container-hover:{zone.name}",
            ):
                return _abort("container_hover_failed", stage="transfer")
        arm_state = "observe_high"

        T_cam2tcp = T_he_arr
        R_fixed = float(rim_cur.radius_m)
        R_inner = max(0.025, R_fixed - 0.002)
        obj_final: Optional[InHandObjectEstimate] = None
        for iter_idx in range(int(ccfg.max_refine_iters) + 1):
            if run_log is not None:
                run_log.stage("observe_capture", arm_state=arm_state)
            _wait_observe_still(ops, grasp_driver, max(0.12, float(pcfg.pre_place_settle_s)))
            _trace_mark(grasp_driver, "place_container_observe", iter_idx=iter_idx)
            _color_bgr, depth_mm = _read_latest_wrist_frame(wrist_cam)
            if depth_mm is None:
                return _abort("observe_depth_invalid", stage="observe_capture")

            T_tcp_now = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64)
            T_cam2base = compose_cam_to_base_transform(T_tcp_now, T_he_arr, cfg)
            if run_log is not None and run_log.enabled:
                d_arr_log = np.asarray(depth_mm)
                d_valid_frac = (
                    float(np.count_nonzero(np.isfinite(d_arr_log) & (d_arr_log > 0)))
                    / float(max(1, d_arr_log.size))
                )
                run_log.set_observe_capture(
                    color_bgr=_color_bgr,
                    depth_mm=d_arr_log,
                    T_cam2base=T_cam2base,
                    depth_valid_frac=d_valid_frac,
                )
            jaw_gap_now = _read_jaw_gap_m(grasp_driver, cfg, fallback_m=jaw_gap_m)
            obj_est = inspect_in_hand_object(
                depth_mm, K_arr, T_cam2tcp, jaw_gap_now, ccfg, R_inner_m=R_inner,
            )
            pts_rim = _backproject_depth_to_base(depth_mm, K_arr, T_cam2base, ccfg.rim_depth_range_m)
            rim_live = fit_rim_locked_radius(
                pts_rim, rim_cur.center_xy_m, R_fixed, float(rim_cur.z_rim_m or z_rim_prior), ccfg,
            )
            if run_log is not None:
                run_log.stage("observe_decision", arm_state=arm_state)
            decision = compute_same_frame_alignment(
                obj_est, rim_live, T_cam2base, ccfg, iter_idx=iter_idx,
            )
            _trace_mark(
                grasp_driver,
                "place_container_align",
                iter_idx=iter_idx,
                action=decision.action,
                step_mm=(round(decision.step_norm_m * 1000.0, 2) if math.isfinite(decision.step_norm_m) else None),
                reason=decision.reason,
                obj_pts=obj_est.n_pts,
                r_obj_mm=(round(obj_est.horiz_radius_m * 1000.0, 2) if math.isfinite(obj_est.horiz_radius_m) else None),
                clr_mm=(
                    round(float(obj_est.clearance_m) * 1000.0, 2)
                    if obj_est.clearance_m is not None and math.isfinite(float(obj_est.clearance_m))
                    else None
                ),
                rim_inliers=rim_live.inlier_count,
                rim_arc=round(rim_live.arc_span_deg, 1),
            )
            _r_txt = f"{obj_est.horiz_radius_m * 1000:.1f}" if math.isfinite(obj_est.horiz_radius_m) else "nan"
            _c_txt = (
                f"{float(obj_est.clearance_m) * 1000:.1f}"
                if obj_est.clearance_m is not None and math.isfinite(float(obj_est.clearance_m))
                else "nan"
            )
            log(
                f"[Place][Container] 近口帧#{iter_idx} obj_pts={obj_est.n_pts} "
                f"r_obj={_r_txt}mm clr={_c_txt}mm rim_ok={rim_live.ok}"
                f"(arc={rim_live.arc_span_deg:.0f}° inl={rim_live.inlier_count}) -> "
                f"{decision.action} ({decision.reason}, step={decision.step_norm_m * 1000:.1f}mm)"
            )
            if decision.action == "abort_no_release":
                if rim_live.ok:
                    rim_cur = rim_live
                obj_final = replace(obj_est, reason="ok") if obj_est.present else nom_obj
                log(
                    f"[Place][Container][WARN] 近口视觉软门禁({decision.reason})放行，"
                    "沿用先验/当前估计继续投放"
                )
                if (
                    decision.reason == "object_too_wide"
                    and rim_live.ok
                    and obj_est.present
                    and obj_est.center_cam_m is not None
                ):
                    _obj_base = T_cam2base[:3, :3] @ np.asarray(obj_est.center_cam_m, dtype=np.float64) + T_cam2base[:3, 3]
                    _dx = float(rim_live.center_xy_m[0]) - float(_obj_base[0])
                    _dy = float(rim_live.center_xy_m[1]) - float(_obj_base[1])
                    _dnorm = math.hypot(_dx, _dy)
                    if math.isfinite(_dnorm) and _dnorm > float(ccfg.converge_tol_m):
                        _scale = min(1.0, float(ccfg.max_step_m) / max(_dnorm, 1e-9))
                        _T_trim = T_tcp_now.copy()
                        _T_trim[0, 3] += _dx * _scale
                        _T_trim[1, 3] += _dy * _scale
                        _nom_trim = max(0.35, (_dnorm * _scale) / 0.08)
                        ptp_fn(
                            controller, grasp_driver, _T_trim,
                            nominal_s=_nom_trim,
                            max_joint_vel=_scale_limit(mjv, 0.55),
                            max_joint_jerk=_scale_limit(mjk, 0.55),
                            table_z_m=table_ref,
                            phase_sync=True,
                            label=f"place-container-refine:{zone.name}",
                        )
                break
            rim_cur = rim_live
            obj_final = obj_est
            if decision.action == "converged":
                break
            T_hover_next = T_tcp_now.copy()
            T_hover_next[0, 3] += float(decision.delta_xy_base_m[0])
            T_hover_next[1, 3] += float(decision.delta_xy_base_m[1])
            nom_ref = max(0.35, float(decision.step_norm_m) / 0.08)
            if not ptp_fn(
                controller, grasp_driver, T_hover_next,
                nominal_s=nom_ref,
                max_joint_vel=_scale_limit(mjv, 0.55),
                max_joint_jerk=_scale_limit(mjk, 0.55),
                table_z_m=table_ref,
                phase_sync=True,
                label=f"place-container-refine:{zone.name}",
            ):
                return _abort("container_refine_move_failed", stage="transfer")
            if decision.action == "refine_once":
                break
        if obj_final is None:
            return _abort("container_align_no_estimate", stage="observe_decision")

        if run_log is not None:
            run_log.stage("place_plan", arm_state=arm_state)
        try:
            q_cur = read_q_fn(controller)
        except Exception:
            q_cur = getattr(controller, "_q_target", q_now)
        plan = build_container_drop_poses(
            rim_cur, obj_final, table_ref, ccfg,
            target_tilt_deg=chosen_tilt, ik_check=ik_check, q_seed=q_cur,
        )
        if not plan.ok or plan.T_release is None or plan.T_exit is None:
            return _abort(f"container_plan_{plan.reason}", stage="place_plan")

        if rim_cur.cavity_fill_warn:
            log(
                f"[Place][Container][WARN] 笔筒内腔高点占比 {rim_cur.cavity_high_frac:.2f} 偏高"
                "（仅告警，不拒投）"
            )

        if run_log is not None:
            run_log.stage("descend", arm_state=arm_state)
        estop_ctx_fn(f"Place: container descend {zone.name}")
        _trace_mark(grasp_driver, "place_descend")
        T_cur_now = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64)
        dz_desc = abs(float(plan.T_release[2, 3]) - float(T_cur_now[2, 3]))
        nom_desc = max(float(pcfg.closed_loop.transfer_min_duration_s), dz_desc / 0.09)
        if not ptp_fn(
            controller, grasp_driver, plan.T_release,
            nominal_s=nom_desc,
            max_joint_vel=_scale_limit(mjv, 0.45),
            max_joint_jerk=_scale_limit(mjk, 0.45),
            max_line_dev_m=float(pcfg.closed_loop.descend_max_line_dev_m),
            table_z_m=table_ref,
            phase_sync=False,
            label=f"place-container-descend:{zone.name}",
        ):
            return _abort("place_descend_failed", stage="descend")
        arm_state = "place_low"

        if run_log is not None:
            run_log.stage("release", arm_state=arm_state)
        wait_settle_fn(float(pcfg.place_settle_s))
        estop_ctx_fn(f"Place: container release {zone.name}")
        _trace_mark(grasp_driver, "place_release")
        grasp_driver.open_gripper()
        wait_settle_fn(max(0.20, float(pcfg.release_settle_s)))

        if run_log is not None:
            run_log.stage("exit", arm_state=arm_state)
        estop_ctx_fn(f"Place: container exit {zone.name}")
        _trace_mark(grasp_driver, "place_exit")
        dz_up = abs(float(plan.T_exit[2, 3]) - float(plan.T_release[2, 3]))
        nom_up = max(0.35, dz_up / 0.12)
        if not ptp_fn(
            controller, grasp_driver, plan.T_exit,
            nominal_s=nom_up,
            max_joint_vel=_scale_limit(mjv, 0.65),
            max_joint_jerk=_scale_limit(mjk, 0.65),
            max_line_dev_m=float(pcfg.closed_loop.descend_max_line_dev_m),
            table_z_m=table_ref,
            phase_sync=False,
            label=f"place-container-exit:{zone.name}",
        ):
            _trace_mark(
                grasp_driver, "place_abort",
                reason="place_exit_failed", stage="exit",
                arm_state=arm_state, holding_at_grasp=bool(holding_at_grasp),
                zone=zone.name, slot_index=int(slot_idx),
                elapsed_s=round(time.monotonic() - t0, 3),
            )
            if run_log is not None:
                run_log.fail_stage("exit", arm_state=arm_state, reason="place_exit_failed")
            return {
                "ok": False, "reason": "place_exit_failed", "stage": "exit",
                "zone": zone.name, "slot_index": slot_idx, "held_low": False,
                "returned_ready": False, "container": True,
            }

        dz_ret = blended_fn(
            controller, grasp_driver, _ready_T(ready_cfg),
            max_joint_vel=mjv, table_z_m=table_ref,
            vel_scale=pcfg.exit_vel_scale,
            min_lift_m=0.05,
            trace_tag="place_exit_blended",
            log_prefix="[Place][Container] 回位",
        )
        if dz_ret is None:
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)

        place_state.slot_counts[zone.name] = cur_cnt + 1
        elapsed = time.monotonic() - t0
        rec = {
            "zone": zone.name,
            "kind": "cylinder_container",
            "slot_index": slot_idx,
            "class_name": str(class_name),
            "center_xy_m": [float(rim_cur.center_xy_m[0]), float(rim_cur.center_xy_m[1])],
            "radius_m": float(rim_cur.radius_m),
            "z_rim_m": float(rim_cur.z_rim_m or z_rim_prior),
            "z_tcp_release_m": float(plan.z_tcp_release_m),
            "tilt_deg": float(plan.tilt_deg),
            "cavity_high_frac": float(rim_cur.cavity_high_frac),
            "cavity_fill_warn": bool(rim_cur.cavity_fill_warn),
            "elapsed_s": round(elapsed, 3),
        }
        place_state.history.append(rec)
        log(
            f"[Place][Container] 完成投放 {class_name!r} -> {zone.name} "
            f"xy=({rim_cur.center_xy_m[0]:+.3f},{rim_cur.center_xy_m[1]:+.3f})m "
            f"z_rel={plan.z_tcp_release_m * 1000:.1f}mm tilt={plan.tilt_deg:.0f}° ({elapsed:.2f} s)"
        )
        return {
            "ok": True, "container": True, "zone": zone.name, "slot_index": slot_idx,
            "tilt_deg": float(plan.tilt_deg), "z_tcp_release_m": float(plan.z_tcp_release_m),
            "cavity_fill_warn": bool(rim_cur.cavity_fill_warn),
            "elapsed_s": elapsed, "held_low": False,
        }
    finally:
        estop_ctx_fn("idle (live view)")


def _execute_place_sequence_impl(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    place_state: PlaceSessionState,
    class_name: str,
    *,
    holding_at_grasp: bool,
    table_z_m: float,
    j1lead_cfg: Any = None,
    dry_run: bool = False,
    ops: Any = None,
    wrist_cam: Any = None,
    K: Optional[np.ndarray] = None,
    T_hand_eye: Optional[np.ndarray] = None,
    wrist_image_shape: Optional[tuple[int, int]] = None,
    grasp_context: Optional[PlaceGraspContext] = None,
    log: Callable[[str], None] = print,
    run_log: Any = None,
) -> dict[str, Any]:
    """Internal implementation of execute_place_sequence with optional session recorder."""
    t0 = float(run_log._t0_mono) if run_log is not None else time.monotonic()
    pcfg = place_state.place_cfg
    estop_ctx_fn = getattr(ops, "estop_ctx", _estop_ctx)
    blended_fn = getattr(ops, "blended_lift_to_pose", _blended_lift_to_pose)
    ptp_fn = getattr(ops, "pregrasp_ptp", _pregrasp_ptp)
    move_ready_g_fn = getattr(ops, "move_ready_g", _move_ready_g)
    rotate_j1_fn = getattr(ops, "rotate_j1_to_rad", rotate_j1_to_rad)
    wait_motion_fn = getattr(ops, "wait_motion", _wait_motion)
    wait_settle_fn = getattr(ops, "wait_settle", _wait_settle)
    read_q_fn = getattr(ops, "read_arm_joint_positions", _read_arm_joint_positions)

    arm_state0 = "grasp_low" if holding_at_grasp else "ready"
    if run_log is not None:
        run_log.stage("context", arm_state=arm_state0)

    zone = route_drop_zone(
        class_name,
        place_state.active_zones,
        pcfg.default_zone,
        forced_zone=place_state.forced_zone,
    )
    cap = max(1, int(zone.grid_shape[0]) * int(zone.grid_shape[1]))
    cur_cnt = int(place_state.slot_counts.get(zone.name, 0))
    if cur_cnt >= cap and pcfg.slot_overflow_policy == "stop":
        if run_log is not None:
            run_log.set_route(zone=zone.name, slot_index=cur_cnt, slot_count_before=cur_cnt)
        _trace_mark(
            grasp_driver, "place_abort",
            reason="tray_full", stage="context", arm_state=arm_state0,
            holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
            slot_index=int(cur_cnt), elapsed_s=round(time.monotonic() - t0, 3),
        )
        if run_log is not None:
            run_log.fail_stage("context", arm_state=arm_state0, reason="tray_full")
        log(f"[Place][WARN] 托盘 {zone.name} 已满 ({cur_cnt}/{cap})，携物退回 ready，按 U 手动松爪")
        ret_ok = True
        if holding_at_grasp and not dry_run:
            ret_ok = _safe_return_holding_to_ready(
                controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                table_z_m, j1lead_cfg, ops, log=log,
            )
        return {
            "ok": False, "reason": "tray_full", "stage": "context", "zone": zone.name,
            "slot_index": cur_cnt, "held_low": not ret_ok, "returned_ready": ret_ok,
        }

    slot_idx = cur_cnt % cap
    if run_log is not None:
        run_log.set_route(zone=zone.name, slot_index=slot_idx, slot_count_before=cur_cnt)
    if getattr(zone, "kind", "tray") == "cylinder_container" and not dry_run:
        if not getattr(pcfg, "container_enabled", False):
            _trace_mark(
                grasp_driver, "place_abort",
                reason="container_mode_disabled", stage="context", arm_state=arm_state0,
                holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
                slot_index=int(slot_idx), elapsed_s=round(time.monotonic() - t0, 3),
            )
            if run_log is not None:
                run_log.fail_stage("context", arm_state=arm_state0, reason="container_mode_disabled")
            log(f"[Place][Container][WARN] 目标区 {zone.name} 为容器但未启用 --place-container，拒绝按平盘投放")
            ret_ok = True
            if holding_at_grasp:
                ret_ok = _safe_return_holding_to_ready(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    table_z_m, j1lead_cfg, ops, log=log,
                )
            return {
                "ok": False, "reason": "container_mode_disabled", "stage": "context",
                "zone": zone.name, "slot_index": slot_idx, "held_low": not ret_ok,
                "returned_ready": ret_ok, "container": True,
            }
        if wrist_cam is None or K is None or T_hand_eye is None:
            _trace_mark(
                grasp_driver, "place_abort",
                reason="missing_container_inputs", stage="context", arm_state=arm_state0,
                holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
                slot_index=int(slot_idx), elapsed_s=round(time.monotonic() - t0, 3),
            )
            if run_log is not None:
                run_log.fail_stage("context", arm_state=arm_state0, reason="missing_container_inputs")
            log("[Place][Container][WARN] 容器投放缺少相机/内参/手眼输入，拒绝盲放")
            ret_ok = True
            if holding_at_grasp:
                ret_ok = _safe_return_holding_to_ready(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    table_z_m, j1lead_cfg, ops, log=log,
                )
            return {
                "ok": False, "reason": "missing_container_inputs", "stage": "context",
                "zone": zone.name, "slot_index": slot_idx, "held_low": not ret_ok,
                "returned_ready": ret_ok, "container": True,
            }
        return _execute_container_place_sequence(
            controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
            place_state, class_name,
            zone=zone, slot_idx=slot_idx, cur_cnt=cur_cnt,
            holding_at_grasp=holding_at_grasp, table_z_m=table_z_m,
            j1lead_cfg=j1lead_cfg, ops=ops,
            wrist_cam=wrist_cam, K=np.asarray(K, dtype=np.float64),
            T_hand_eye=np.asarray(T_hand_eye, dtype=np.float64),
            grasp_context=grasp_context, log=log, t0=t0, run_log=run_log,
        )
    closed_inputs = (wrist_cam is not None, K is not None, T_hand_eye is not None, grasp_context is not None)
    if pcfg.closed_loop.enabled and all(closed_inputs) and not dry_run:
        img_shape = wrist_image_shape
        if img_shape is None:
            cam_cfg = (cfg or {}).get("camera") or {}
            img_shape = (
                int(cam_cfg.get("color_height", cam_cfg.get("depth_height", 720)) or 720),
                int(cam_cfg.get("color_width", cam_cfg.get("depth_width", 1280)) or 1280),
            )
        return _execute_closed_loop_place_sequence(
            controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
            place_state, class_name,
            zone=zone, slot_idx=slot_idx, cur_cnt=cur_cnt,
            holding_at_grasp=holding_at_grasp, table_z_m=table_z_m,
            j1lead_cfg=j1lead_cfg, ops=ops,
            wrist_cam=wrist_cam, K=np.asarray(K, dtype=np.float64),
            T_hand_eye=np.asarray(T_hand_eye, dtype=np.float64),
            wrist_image_shape=(int(img_shape[0]), int(img_shape[1])),
            grasp_context=grasp_context, log=log, t0=t0, run_log=run_log,
        )
    if pcfg.closed_loop.enabled and any(closed_inputs) and not dry_run:
        _trace_mark(
            grasp_driver, "place_abort",
            reason="missing_closed_loop_inputs", stage="context", arm_state=arm_state0,
            holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
            slot_index=int(slot_idx), elapsed_s=round(time.monotonic() - t0, 3),
        )
        if run_log is not None:
            run_log.fail_stage("context", arm_state=arm_state0, reason="missing_closed_loop_inputs")
        log("[Place][WARN] 闭环放置输入不完整（相机/K/手眼/抓取上下文），拒绝盲放")
        ret_ok = True
        if holding_at_grasp:
            ret_ok = _safe_return_holding_to_ready(
                controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                table_z_m, j1lead_cfg, ops, log=log,
            )
        return {
            "ok": False, "reason": "missing_closed_loop_inputs", "stage": "context", "zone": zone.name,
            "slot_index": slot_idx, "held_low": not ret_ok, "returned_ready": ret_ok,
        }

    if run_log is not None:
        run_log.stage("place_plan", arm_state=arm_state0)
    ik_check = getattr(ops, "ik_check", None)
    q_seed_base = None
    if ik_check is None and hasattr(controller, "_model") and getattr(controller, "_running", False):
        ik_check = make_controller_ik_check(controller)
    if controller is not None:
        try:
            q_seed_base = read_q_fn(controller)
        except Exception:
            q_seed_base = getattr(controller, "_q_target", None)

    plan = build_place_poses(
        zone,
        slot_idx,
        table_z_m=table_z_m,
        place_cfg=pcfg,
        grasp_cfg=grasp_cfg,
        ik_check=ik_check,
        q_seed_base=q_seed_base,
    )

    if dry_run:
        log(
            f"[Place][dry-run] zone={zone.name} slot={slot_idx} "
            f"xy=({plan.slot_xy_m[0]:+.3f},{plan.slot_xy_m[1]:+.3f}) "
            f"z_pre={plan.T_pre_place[2, 3]:.3f} z_place={plan.T_place[2, 3]:.3f} "
            f"tilt={plan.tilt_deg:.0f}deg ok={plan.ok} ({plan.reason})"
        )
        out_dry: dict[str, Any] = {
            "ok": bool(plan.ok), "dry_run": True, "zone": zone.name,
            "slot_index": slot_idx, "slot_xy_m": plan.slot_xy_m,
            "tilt_deg": plan.tilt_deg, "reason": plan.reason, "held_low": False,
        }
        if not plan.ok:
            out_dry["stage"] = "place_plan"
        return out_dry

    if not plan.ok:
        _trace_mark(
            grasp_driver, "place_abort",
            reason=str(plan.reason), stage="place_plan", arm_state=arm_state0,
            holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
            slot_index=int(slot_idx), elapsed_s=round(time.monotonic() - t0, 3),
        )
        if run_log is not None:
            run_log.fail_stage("place_plan", arm_state=arm_state0, reason=str(plan.reason))
        log(f"[Place][WARN] 托盘不可达（{plan.reason}），已携物退回 ready，按 U 手动松爪")
        ret_ok = True
        if holding_at_grasp:
            ret_ok = _safe_return_holding_to_ready(
                controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                table_z_m, j1lead_cfg, ops, log=log,
            )
        return {
            "ok": False, "reason": plan.reason, "stage": "place_plan", "zone": zone.name,
            "slot_index": slot_idx, "held_low": not ret_ok, "returned_ready": ret_ok,
        }

    mjv = get_max_joint_vel(cfg)
    mjk = get_max_joint_jerk(cfg)
    pre6d = mat4_to_pose6d(plan.T_pre_place)
    place6d = mat4_to_pose6d(plan.T_place)
    exit6d = mat4_to_pose6d(plan.T_exit)

    try:
        # Step 1: carry to T_pre_place
        if run_log is not None:
            run_log.stage("transfer", arm_state=arm_state0)
        estop_ctx_fn(f"Place: carry to {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_carry")
        carried = False
        if holding_at_grasp and pcfg.direct_carry_from_grasp:
            dz_carry = blended_fn(
                controller, grasp_driver, plan.T_pre_place,
                max_joint_vel=mjv, table_z_m=table_z_m,
                vel_scale=pcfg.carry_vel_scale,
                pregrasp_offset_m=max(0.065, float(zone.tray_wall_m) + 0.035),
                min_lift_m=max(0.055, float(zone.tray_wall_m) + 0.025),
                q_seed_fallback=plan.q_pre_seed,
                trace_tag="place_carry_blended",
                log_prefix=f"[Place] 直飞托盘 {zone.name}",
            )
            carried = dz_carry is not None

        if not carried:
            if holding_at_grasp:
                if not _safe_return_holding_to_ready(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    table_z_m, j1lead_cfg, ops, log=log,
                ):
                    _trace_mark(
                        grasp_driver, "place_abort",
                        reason="carry_retreat_failed", stage="transfer", arm_state="grasp_low",
                        holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
                        slot_index=int(slot_idx), elapsed_s=round(time.monotonic() - t0, 3),
                    )
                    if run_log is not None:
                        run_log.fail_stage("transfer", arm_state="grasp_low", reason="carry_retreat_failed")
                    return {
                        "ok": False, "reason": "carry_retreat_failed", "stage": "transfer",
                        "zone": zone.name, "slot_index": slot_idx,
                        "held_low": True, "returned_ready": False,
                    }
            carry_mjv = _scale_limit(mjv, pcfg.carry_vel_scale)
            carry_mjk = _scale_limit(mjk, pcfg.carry_vel_scale)
            dur_carry = 1.8
            try:
                if hasattr(controller, "_model") and grasp_driver is not None:
                    q_now = read_q_fn(controller)
                    T_now = grasp_driver.get_tcp_pose()
                    sd, _ = plan_safe_duration(
                        controller._model, q_now, T_now, plan.T_pre_place,
                        nominal_s=1.8, max_joint_vel=carry_mjv,
                    )
                    if sd is not None:
                        dur_carry = sd
            except Exception:
                pass
            if ptp_fn(
                controller, grasp_driver, plan.T_pre_place,
                nominal_s=dur_carry, max_joint_vel=carry_mjv,
                max_joint_jerk=carry_mjk, table_z_m=table_z_m,
                phase_sync=True, label=f"place-carry:{zone.name}",
            ):
                carried = True
            else:
                if j1lead_cfg:
                    rotate_j1_fn(
                        controller, grasp_driver, j1_needed_rad(plan.slot_xy_m),
                        j1lead_cfg, max_joint_jerk=mjk, label=f"[place-j1:{zone.name}]",
                    )
                if controller.move_to_traj(*pre6d, duration=dur_carry):
                    wait_motion_fn(controller, dur_carry)
                    carried = True

        if not carried:
            _trace_mark(
                grasp_driver, "place_abort",
                reason="carry_failed", stage="transfer", arm_state="ready",
                holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
                slot_index=int(slot_idx), elapsed_s=round(time.monotonic() - t0, 3),
            )
            if run_log is not None:
                run_log.fail_stage("transfer", arm_state="ready", reason="carry_failed")
            log(f"[Place][WARN] 移载至托盘 {zone.name} 失败，已携物退回 ready，按 U 手动松爪")
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
            return {
                "ok": False, "reason": "carry_failed", "stage": "transfer", "zone": zone.name,
                "slot_index": slot_idx, "held_low": False, "returned_ready": True,
            }

        # Step 2: controlled vertical descend T_pre_place -> T_place
        if run_log is not None:
            run_log.stage("descend", arm_state="observe_high")
        wait_settle_fn(pcfg.pre_place_settle_s)
        estop_ctx_fn(f"Place: descend {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_descend")
        dist_z = abs(float(plan.T_pre_place[2, 3]) - float(plan.T_place[2, 3]))
        nom_desc = max(
            float(pcfg.place_descend_min_duration_s),
            dist_z / float(pcfg.place_descend_lin_vel_m_s),
        )
        descended = ptp_fn(
            controller, grasp_driver, plan.T_place,
            nominal_s=nom_desc, max_joint_vel=mjv, max_joint_jerk=mjk,
            max_line_dev_m=float(pcfg.closed_loop.descend_max_line_dev_m),
            table_z_m=float(table_z_m) + float(zone.tray_bottom_m),
            phase_sync=False, label=f"place-descend:{zone.name}",
        )
        if not descended:
            if controller.move_to_traj(*place6d, duration=nom_desc):
                wait_motion_fn(controller, nom_desc)
                descended = True

        if not descended:
            _trace_mark(
                grasp_driver, "place_abort",
                reason="place_descend_failed", stage="descend", arm_state="observe_high",
                holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
                slot_index=int(slot_idx), elapsed_s=round(time.monotonic() - t0, 3),
            )
            if run_log is not None:
                run_log.fail_stage("descend", arm_state="observe_high", reason="place_descend_failed")
            log(f"[Place][WARN] 下放至 {zone.name} 失败，不松爪，抬升退回 ready")
            if controller.move_to_traj(*pre6d, duration=0.8):
                wait_motion_fn(controller, 0.8)
            ret_ok = _safe_return_holding_to_ready(
                controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                table_z_m, j1lead_cfg, ops, log=log,
            )
            return {
                "ok": False, "reason": "place_descend_failed", "stage": "descend", "zone": zone.name,
                "slot_index": slot_idx, "held_low": not ret_ok, "returned_ready": ret_ok,
            }

        wait_settle_fn(pcfg.place_settle_s)

        # Step 3: release gripper
        if run_log is not None:
            run_log.stage("release", arm_state="place_low")
        estop_ctx_fn(f"Place: release {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_release")
        grasp_driver.open_gripper()
        wait_settle_fn(pcfg.release_settle_s)

        # Step 4: vertical exit above tray wall + blended return to ready
        if run_log is not None:
            run_log.stage("exit", arm_state="place_low")
        estop_ctx_fn(f"Place: exit {zone.name}#{slot_idx}")
        _trace_mark(grasp_driver, "place_exit")
        T_ready = _ready_T(ready_cfg)
        dz_exit = blended_fn(
            controller, grasp_driver, T_ready,
            max_joint_vel=mjv, table_z_m=table_z_m,
            vel_scale=pcfg.exit_vel_scale,
            pregrasp_offset_m=max(float(zone.tray_wall_m) + float(pcfg.exit_clear_m), 0.085),
            min_lift_m=max(float(zone.tray_wall_m) + 0.045, 0.065),
            fold_start_frac=0.85,
            trace_tag="place_exit_blended",
            log_prefix=f"[Place] 越壁回位 {zone.name}",
        )
        if dz_exit is None:
            if not controller.move_to_traj(*exit6d, duration=0.8):
                _trace_mark(
                    grasp_driver, "place_abort",
                    reason="place_exit_failed", stage="exit", arm_state="place_low",
                    holding_at_grasp=bool(holding_at_grasp), zone=zone.name,
                    slot_index=int(slot_idx), elapsed_s=round(time.monotonic() - t0, 3),
                )
                if run_log is not None:
                    run_log.fail_stage("exit", arm_state="place_low", reason="place_exit_failed")
                log(f"[Place][WARN] 越壁抬升失败，保持当前构型")
                return {
                    "ok": False, "reason": "place_exit_failed", "stage": "exit", "zone": zone.name,
                    "slot_index": slot_idx, "held_low": True, "returned_ready": False,
                }
            wait_motion_fn(controller, 0.8)
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)

        place_state.slot_counts[zone.name] = cur_cnt + 1
        elapsed = time.monotonic() - t0
        rec = {
            "zone": zone.name,
            "slot_index": slot_idx,
            "slot_xy_m": [float(plan.slot_xy_m[0]), float(plan.slot_xy_m[1])],
            "tilt_deg": float(plan.tilt_deg),
            "class_name": str(class_name),
            "elapsed_s": round(elapsed, 3),
        }
        place_state.history.append(rec)
        log(
            f"[Place] 完成 {class_name!r} -> {zone.name}#{slot_idx} "
            f"xy=({plan.slot_xy_m[0]:+.3f},{plan.slot_xy_m[1]:+.3f}) "
            f"({elapsed:.2f} s)"
        )
        return {
            "ok": True, "zone": zone.name, "slot_index": slot_idx,
            "slot_xy_m": plan.slot_xy_m, "tilt_deg": plan.tilt_deg,
            "elapsed_s": elapsed, "held_low": False,
        }
    finally:
        estop_ctx_fn("idle (live view)")


def execute_place_sequence(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    place_state: PlaceSessionState,
    class_name: str,
    *,
    holding_at_grasp: bool,
    table_z_m: float,
    j1lead_cfg: Any = None,
    dry_run: bool = False,
    ops: Any = None,
    wrist_cam: Any = None,
    K: Optional[np.ndarray] = None,
    T_hand_eye: Optional[np.ndarray] = None,
    wrist_image_shape: Optional[tuple[int, int]] = None,
    grasp_context: Optional[PlaceGraspContext] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Execute Tier-1 Pick-and-Place transfer, controlled release, and tray exit.

    Never opens the gripper on any planning, carry, or descent failure; safely
    carries the held item back to ``ready`` instead.
    """
    t0 = time.monotonic()
    trace_enabled = bool(getattr(getattr(grasp_driver, "_trace", None), "enabled", False))
    root_attr = getattr(ops, "project_root", None) if ops is not None else None
    project_root = Path(root_attr) if root_attr is not None else Path(__file__).resolve().parents[1]
    pcfg = place_state.place_cfg
    scan_mode = str(getattr(getattr(getattr(pcfg, "closed_loop", None), "scan", None), "mode", "holding") or "holding")
    run_log = _PlaceRunRecorder(
        enabled=trace_enabled,
        project_root=project_root,
        class_name=class_name,
        scan_mode=scan_mode,
        holding_at_grasp=holding_at_grasp,
        table_z_m=table_z_m,
        dry_run=dry_run,
        grasp_context=grasp_context,
        t0_mono=t0,
        log=log,
    )
    res: Optional[dict[str, Any]] = None
    caught_exc: Optional[BaseException] = None
    try:
        res = _execute_place_sequence_impl(
            controller,
            grasp_driver,
            ready_cfg,
            cfg,
            grasp_cfg,
            place_state,
            class_name,
            holding_at_grasp=holding_at_grasp,
            table_z_m=table_z_m,
            j1lead_cfg=j1lead_cfg,
            dry_run=dry_run,
            ops=ops,
            wrist_cam=wrist_cam,
            K=K,
            T_hand_eye=T_hand_eye,
            wrist_image_shape=wrist_image_shape,
            grasp_context=grasp_context,
            log=log,
            run_log=run_log,
        )
        return res
    except BaseException as exc:
        caught_exc = exc
        raise
    finally:
        run_log.set_result(res, exc=caught_exc)
        run_log.flush()


def _fallback_foreground_surface_z(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    zone_xy_m: tuple[float, float],
    cl: Any,
) -> Optional[tuple[float, int]]:
    """Estimate local support Z from foreground visible points when ~31° cam misses ROI center."""
    mm = np.asarray(depth_mm)
    if mm.ndim != 2 or mm.size == 0:
        return None
    step = 2 if min(mm.shape) >= 240 else 1
    sub_mm = mm[::step, ::step]
    z_m = sub_mm.astype(np.float64) / 1000.0
    valid = (z_m >= float(cl.min_depth_m)) & (z_m <= float(cl.max_depth_m))
    vs_s, us_s = np.nonzero(valid)
    if len(us_s) < 120:
        return None
    us = us_s.astype(np.float64) * float(step)
    vs = vs_s.astype(np.float64) * float(step)
    pts_cam = _points_m(us, vs, z_m[vs_s, us_s], np.asarray(K, dtype=np.float64))
    T_cb = np.asarray(T_cam2base, dtype=np.float64)
    pts_base = pts_cam @ T_cb[:3, :3].T + T_cb[:3, 3]
    px, py = float(zone_xy_m[0]), float(zone_xy_m[1])
    dxy = np.hypot(pts_base[:, 0] - px, pts_base[:, 1] - py)
    r_base = np.hypot(pts_base[:, 0], pts_base[:, 1])
    fg = (dxy <= 0.28) & (r_base >= 0.14) & (pts_base[:, 2] >= -0.10) & (pts_base[:, 2] <= 0.25)
    if int(np.count_nonzero(fg)) < 120:
        return None
    p_fg = pts_base[fg]
    zlo = float(np.percentile(p_fg[:, 2], float(cl.surface_percentile) * 100.0))
    band = p_fg[p_fg[:, 2] <= zlo + 0.014]
    if len(band) >= 40 and float(np.ptp(band[:, 0])) >= 0.04 and float(np.ptp(band[:, 1])) >= 0.04:
        try:
            A = np.column_stack([band[:, 0], band[:, 1], np.ones(len(band), dtype=np.float64)])
            coef, *_ = np.linalg.lstsq(A, band[:, 2], rcond=None)
            n = np.array([-float(coef[0]), -float(coef[1]), 1.0], dtype=np.float64)
            n /= max(1e-9, float(np.linalg.norm(n)))
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n[2])))))
            if tilt_deg <= float(cl.max_plane_tilt_deg):
                z_pred = float(coef[0] * px + coef[1] * py + coef[2])
                if -0.10 <= z_pred <= 0.25:
                    return z_pred, int(len(band))
        except Exception:
            pass
    z_band = float(np.median(band[:, 2] if len(band) >= 12 else p_fg[:, 2]))
    return z_band, int(len(p_fg))


def teach_drop_zone_key_p(
    place_state: Optional[PlaceSessionState],
    *,
    wrist_cam: Any,
    controller: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any = None,
    need_ready: bool,
    j1_soft_active: bool,
    j1_teach_session: Any,
    q_ready_orig: Any,
    ready_override_data: Optional[dict[str, Any]],
    max_reach: float = 0.65,
    j1_limits: tuple[float, float] = (-2.8, 2.8),
    j1_margin_rad: float = 0.14,
    window_name: str = "Main - Ordinary Grasp",
    display_scale: float = 0.5,
    project_root: Optional[Path] = None,
    ops: Any = None,
    K: Optional[np.ndarray] = None,
    T_hand_eye: Optional[np.ndarray] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """P-key interactive drop-zone center/surface teaching with JSON persistence."""
    out = {
        "saved": False,
        "zone": None,
        "j1_soft_active": j1_soft_active,
        "j1_teach_session": j1_teach_session,
        "q_ready_orig": q_ready_orig,
        "j1_soft_start_t": 0.0,
        "ready_override_data": ready_override_data,
    }
    if place_state is None:
        log("[P] 抓放模式未启用（请加 --place）")
        return out
    if need_ready:
        log("[P] 机械臂不在待命位——先按 G 回 ready 再教示放置位")
        return out
    if controller is None or grasp_driver is None:
        log("[P] 机械臂未连接——无法教示放置位")
        return out

    stiffen_fn = getattr(ops, "stiffen_j1_and_update_ready", _stiffen_j1_and_update_ready)
    mount_fn = getattr(ops, "mount_free_j1", _mount_free_j1)
    estop_ctx_fn = getattr(ops, "estop_ctx", _estop_ctx)
    move_ready_g_fn = getattr(ops, "move_ready_g", _move_ready_g)
    cv = getattr(ops, "cv2", cv2)

    zone_names = list(place_state.active_zones.keys())
    cur_name = place_state.forced_zone or place_state.place_cfg.default_zone
    z_idx = zone_names.index(cur_name) if cur_name in zone_names else 0
    teach_session: Optional[TeachLock] = None
    table_z_m = float(grasp_cfg.get("table_z_m", 0.0))

    try:
        if j1_soft_active:
            ovr, ok = stiffen_fn(
                j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig,
            )
            if ok:
                ready_override_data = ovr
            j1_soft_active = False
            j1_teach_session = None

        estop_ctx_fn("P: teach drop zone")
        if hasattr(grasp_driver, "_model") and hasattr(grasp_driver, "_arm_group"):
            from reBotArm_control_py.actuator import load_gravity_compensation_config
            n = int(getattr(controller, "_n", 6))
            kin = TeachKinematics.for_arm(grasp_driver._model, n)
            lo = np.asarray(grasp_driver._model.lowerPositionLimit[:n], dtype=np.float64).copy()
            hi = np.asarray(grasp_driver._model.upperPositionLimit[:n], dtype=np.float64).copy()
            teach_session = TeachLock(
                n_joints=n,
                kin=kin,
                hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
                hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
                params=load_gravity_compensation_config("velocity_lock"),
                teach_mask=np.asarray(_parse_teach_joints("j1,j2,j3,j4,j5,j6"), dtype=bool),
                joint_names=tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
                joint_lo=lo,
                joint_hi=hi,
                joint_limits_rad=(lo, hi),
                fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                jaw_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
                table_z_fn=lambda _x, _y, _tz=table_z_m: _tz,
                timeout_s=60.0,
                log=log,
            )
            grasp_driver.attach_teach_lock(teach_session)
            teach_session.request_begin()

        wall_override_m: dict[str, float] = {}
        wall_restore_m: dict[str, float] = {}
        log(
            f"[P] 拖动手臂将夹爪中心移至托盘 [{zone_names[z_idx]}] 上方："
            "Tab=切换托盘  W=围墙/无墙  Enter=保存并回 ready  Esc=取消"
        )
        while True:
            _estop_check()
            if wrist_cam is not None:
                c_bgr, _ = wrist_cam.get_frame()
                if c_bgr is not None:
                    vis = c_bgr.copy()
                    z_cur = zone_names[z_idx]
                    z_wall = wall_override_m.get(z_cur, float(place_state.active_zones[z_cur].tray_wall_m))
                    cv.putText(
                        vis,
                        f"TEACH PLACE [{z_cur}] wall={z_wall * 1000.0:.0f}mm  Tab=switch W=wall/free Enter=save Esc=cancel",
                        (10, 32), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2,
                    )
                    if display_scale != 1.0:
                        vis = cv.resize(vis, None, fx=display_scale, fy=display_scale,
                                        interpolation=cv.INTER_AREA)
                    cv.imshow(window_name, vis)
            k = cv.waitKey(30) & 0xFF
            if k == 9 and len(zone_names) > 1:
                z_idx = (z_idx + 1) % len(zone_names)
                log(f"[P] 切换教示托盘 -> {zone_names[z_idx]}")
            elif k in (ord("w"), ord("W")):
                z_cur = zone_names[z_idx]
                cur_wall = wall_override_m.get(z_cur, float(place_state.active_zones[z_cur].tray_wall_m))
                if cur_wall <= 1e-9:
                    new_wall = float(wall_restore_m.get(z_cur, 0.035))
                    wall_override_m[z_cur] = new_wall
                    log(f"[P] {z_cur} 恢复围墙托盘 wall={new_wall * 1000.0:.0f}mm")
                else:
                    wall_restore_m[z_cur] = cur_wall
                    wall_override_m[z_cur] = 0.0
                    log(f"[P] {z_cur} 切换为无围墙平面放置区 wall=0mm")
            elif k in (27, ord("q"), ord("Q")):
                if teach_session is not None and teach_session.active:
                    teach_session.request_abort("esc")
                log("[P] 已取消托盘教示")
                break
            elif k in (13, 10):
                if teach_session is not None and teach_session.active:
                    ans = teach_session.request_finish()
                    if ans == "not_locked":
                        log("[P] 手臂仍在移动，请松手静止后再按 Enter")
                        continue
                    deadline = time.monotonic() + float(getattr(teach_session, "_transition_duration", 0.5)) + 1.5
                    while teach_session.active and time.monotonic() < deadline:
                        time.sleep(0.01)
                    grasp_driver.attach_teach_lock(None)
                    teach_session = None

                T_tcp = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64)
                px, py = float(T_tcp[0, 3]), float(T_tcp[1, 3])
                reach = math.hypot(px, py)
                margin = j1_reach_margin_rad((px, py), float(j1_limits[0]), float(j1_limits[1]))
                if (max_reach > 0.0 and reach > max_reach) or reach < 0.12 or margin < j1_margin_rad:
                    log(
                        f"[P][WARN] 当前位置 xy=({px:+.3f},{py:+.3f}) r={reach:.3f}m "
                        f"J1_margin={math.degrees(margin):.1f}° 超出可达范围，未保存"
                    )
                    break

                zname = zone_names[z_idx]
                old_z = place_state.active_zones[zname]
                taught_wall_m = float(wall_override_m.get(zname, float(old_z.tray_wall_m)))
                probe_z = replace(old_z, xy_base_m=(px, py), tray_wall_m=taught_wall_m, source="taught")
                measured_surface_z = old_z.surface_z_m
                if (
                    getattr(old_z, "kind", "tray") != "cylinder_container"
                    and wrist_cam is not None and K is not None and T_hand_eye is not None
                ):
                    try:
                        _cteach, dteach = _read_latest_wrist_frame(wrist_cam)
                        if dteach is not None:
                            K_arr = np.asarray(K, dtype=np.float64)
                            T_cam2base_teach = compose_cam_to_base_transform(T_tcp, np.asarray(T_hand_eye, dtype=np.float64), cfg)
                            dec = analyze_place_depth(
                                dteach,
                                K_arr,
                                T_cam2base_teach,
                                probe_z,
                                place_cfg=place_state.place_cfg,
                                preferred_xy_m=(px, py),
                                surface_hint_z_m=None,
                            )
                            if dec.z_surface_m is not None and dec.coverage >= place_state.place_cfg.closed_loop.min_coverage:
                                measured_surface_z = float(dec.z_surface_m)
                                log(f"[P] 腕部深度示教表面高度 z_surface={measured_surface_z:+.4f}m coverage={dec.coverage:.2f}")
                            else:
                                fg = _fallback_foreground_surface_z(
                                    dteach, K_arr, T_cam2base_teach, (px, py), place_state.place_cfg.closed_loop,
                                )
                                if fg is not None:
                                    measured_surface_z = float(fg[0])
                                    log(
                                        f"[P] 正下方视场覆盖不足({dec.coverage:.2f})，启用前景桌面拟合 "
                                        f"z_surface={measured_surface_z:+.4f}m pts={fg[1]}"
                                    )
                                else:
                                    log(
                                        "[P][WARN] 腕部深度表面高度不可信（前景桌面点不足，建议后退约 15 cm 再按 Enter 重试），"
                                        "保留原 surface_z_m（未写死 0）"
                                    )
                    except Exception as exc:
                        log(f"[P][WARN] 表面高度示教测量失败（{exc}），保留原 surface_z_m")
                new_z = DropZone(
                    name=old_z.name,
                    xy_base_m=(px, py),
                    tray_wall_m=taught_wall_m,
                    tray_bottom_m=old_z.tray_bottom_m,
                    exclude_radius_m=old_z.exclude_radius_m,
                    exclude_half_xy_m=old_z.exclude_half_xy_m,
                    grid_shape=old_z.grid_shape,
                    slot_spacing_m=old_z.slot_spacing_m,
                    yaw_rad=old_z.yaw_rad,
                    match_keywords=old_z.match_keywords,
                    source="taught",
                    surface_z_m=measured_surface_z,
                    kind=getattr(old_z, "kind", "tray"),
                    container_radius_m=getattr(old_z, "container_radius_m", None),
                    container_height_m=getattr(old_z, "container_height_m", None),
                )
                zones_path = resolve_zones_path(place_state.place_cfg.zones_file, project_root)
                saved_to = save_taught_zone(zones_path, new_z)
                place_state.active_zones[zname] = new_z
                place_state.slot_counts[zname] = 0
                out["saved"] = True
                out["zone"] = zname
                surf_txt = "None" if new_z.surface_z_m is None else f"{new_z.surface_z_m:+.4f}m"
                log(
                    f"[P] 放置区 [{zname}] 已更新 xy=({px:+.3f},{py:+.3f})m "
                    f"wall={new_z.tray_wall_m * 1000.0:.0f}mm surface_z={surf_txt} -> {saved_to}"
                )
                break

        if teach_session is not None:
            deadline = time.monotonic() + 2.0
            while teach_session.active and time.monotonic() < deadline:
                time.sleep(0.01)
            grasp_driver.attach_teach_lock(None)
            teach_session = None

        if not need_ready:
            move_ready_g_fn(
                controller, grasp_driver, ready_cfg, j1lead_cfg,
                max_joint_jerk=get_max_joint_jerk(cfg),
            )
    finally:
        if teach_session is not None and grasp_driver is not None:
            grasp_driver.attach_teach_lock(None)
        estop_ctx_fn("idle (live view)")
        if not need_ready:
            j1_teach_session, q_ready_orig, j1_soft_start_t = mount_fn(
                controller, grasp_driver, grasp_cfg, log=log,
            )
            j1_soft_active = True
            out["j1_soft_start_t"] = j1_soft_start_t

    out.update(
        j1_soft_active=j1_soft_active,
        j1_teach_session=j1_teach_session,
        q_ready_orig=q_ready_orig,
        ready_override_data=ready_override_data,
    )
    return out


def resample_taught_joint_trajectory(
    q_samples: Sequence[np.ndarray],
    *,
    max_joint_vel: Any,
    max_joint_jerk: Any = None,
    vel_scale: float = 1.45,
    dt: float = 0.01,
    min_step_rad: float = 0.004,
    min_duration_s: float = 0.45,
    smooth_sigma: float = 1.5,
) -> np.ndarray:
    """Resample a hand-guided joint path into a fast, minimum-jerk C2 trajectory.

    Deduplicates pause stalls below ``min_step_rad`` while pinning exact
    endpoints, parameterizes along normalized joint arc-length with a quintic
    time law ``u(t) = 10t^3 - 15t^4 + 6t^5``, and picks the shortest duration
    within ``max_joint_vel * vel_scale`` (and ``max_joint_jerk`` when given).
    """
    arr = np.asarray(list(q_samples), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("q_samples must be (N >= 2, D) finite joint samples")
    if not np.all(np.isfinite(arr)):
        raise ValueError("q_samples must contain only finite numbers")
    dt_f = float(dt)
    if not math.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt must be positive finite, got {dt!r}")

    n_joints = arr.shape[1]
    q_start = arr[0].copy()
    q_end = arr[-1].copy()

    # Deduplicate consecutive pause samples so operator hesitation does not stall replay.
    kept: list[np.ndarray] = [q_start]
    for pt in arr[1:-1]:
        if float(np.linalg.norm(pt - kept[-1])) >= float(min_step_rad):
            kept.append(pt.copy())
    kept.append(q_end)
    poly = np.vstack(kept)
    if len(poly) >= 4 and float(smooth_sigma) > 0.0:
        # Smooth only intermediate vertices while locking endpoints.
        pad = np.vstack([np.repeat(poly[:1], 3, axis=0), poly, np.repeat(poly[-1:], 3, axis=0)])
        pad_sm = smooth_path(pad, float(smooth_sigma))
        poly = pad_sm[3:-3]
        poly[0] = q_start
        poly[-1] = q_end

    diffs = np.diff(poly, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)
    s_knots = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = float(s_knots[-1])
    if total_len <= 1e-6:
        n_pts = max(2, int(math.ceil(float(min_duration_s) / dt_f)) + 1)
        return np.repeat(q_start[None, :], n_pts, axis=0)
    s_norm = s_knots / total_len

    # Estimate per-joint peak travel ratios dq / ds across segments so minimum-jerk
    # time scaling guarantees per-joint velocity & jerk caps everywhere.
    def _expand_lim(val: Any) -> np.ndarray:
        if isinstance(val, (int, float, np.number)) and not isinstance(val, (bool, np.bool_)):
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"limit must be positive finite, got {val!r}")
            return np.full(n_joints, fval, dtype=np.float64)
        return _as_joint_vel_limits(val, n_joints)

    v_lim = _expand_lim(max_joint_vel) * max(0.1, float(vel_scale))
    v_lim = np.maximum(v_lim, 1e-4)
    mask_nz = seg_len > 1e-8
    if np.any(mask_nz):
        seg_ds = np.maximum(seg_len[mask_nz] / total_len, 1e-4)[:, None]
        slope_joint = np.max(np.abs(diffs[mask_nz]) / seg_ds, axis=0)
    else:
        slope_joint = np.abs(q_end - q_start)

    dur = float(min_duration_s)
    # Peak of du/dtau on [0,1] for 10t^3 - 15t^4 + 6t^5 is 1.875.
    dur = max(dur, float(np.max(1.875 * slope_joint / v_lim)))
    if max_joint_jerk is not None:
        j_lim = _expand_lim(max_joint_jerk) * max(0.1, float(vel_scale))
        j_lim = np.maximum(j_lim, 1e-4)
        # Peak |d^3 u / dtau^3| is 60.0 -> (60 * slope / T^3 <= j_lim).
        dur_j = float(np.max(np.cbrt(60.0 * slope_joint / j_lim)))
        dur = max(dur, dur_j)

    n_steps = max(2, int(math.ceil(dur / dt_f)) + 1)
    tau = np.linspace(0.0, 1.0, n_steps)
    u = tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau ** 2)
    Q = np.column_stack([np.interp(u, s_norm, poly[:, j]) for j in range(n_joints)])
    Q[0] = q_start
    Q[-1] = q_end
    return np.ascontiguousarray(Q, dtype=np.float64)


def _save_taught_place_trajectory(path: Path, q_samples: np.ndarray, *, target_class: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "rebotrs-place-teach-traj-1",
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_class": str(target_class or ""),
        "n_samples": int(len(q_samples)),
        "q_samples_rad": np.asarray(q_samples, dtype=np.float64).tolist(),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def teach_and_replay_place_key_t(
    *,
    wrist_cam: Any,
    controller: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any = None,
    need_ready: bool,
    j1_soft_active: bool,
    j1_teach_session: Any,
    q_ready_orig: Any,
    ready_override_data: Optional[dict[str, Any]],
    target_class: str = "",
    global_cam_session: Any = None,
    dataset_recorder: Any = None,
    window_name: str = "Main - Ordinary Grasp",
    display_scale: float = 0.5,
    project_root: Optional[Path] = None,
    ops: Any = None,
    K: Optional[np.ndarray] = None,
    T_hand_eye: Optional[np.ndarray] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """T-key compliant hand-guided placement demo -> return ready -> fast replay + drop.

    Streams continuous RGB/depth/proprioception frames to ``dataset_recorder``
    when active so human-demonstrated trajectories immediately feed VLA/ACT
    training sets. Never drops the object on cancel or replay error.
    """
    out: dict[str, Any] = {
        "saved": False,
        "replayed": False,
        "opened": False,
        "episode_id": None,
        "traj_file": None,
        "j1_soft_active": j1_soft_active,
        "j1_teach_session": j1_teach_session,
        "q_ready_orig": q_ready_orig,
        "j1_soft_start_t": 0.0,
        "ready_override_data": ready_override_data,
    }
    if need_ready:
        log("[T] 机械臂不在待命位——先抓回/回到 ready 再按 T 示教放入")
        return out
    if controller is None or grasp_driver is None:
        log("[T] 机械臂未连接——无法示教放入轨迹")
        return out

    stiffen_fn = getattr(ops, "stiffen_j1_and_update_ready", _stiffen_j1_and_update_ready)
    mount_fn = getattr(ops, "mount_free_j1", _mount_free_j1)
    estop_ctx_fn = getattr(ops, "estop_ctx", _estop_ctx)
    move_ready_g_fn = getattr(ops, "move_ready_g", _move_ready_g)
    read_q_fn = getattr(ops, "read_arm_joint_positions", _read_arm_joint_positions)
    run_path_fn = getattr(ops, "run_path", _run_path)
    wait_settle_fn = getattr(ops, "wait_settle", _wait_settle)
    cv = getattr(ops, "cv2", cv2)

    mjv = get_max_joint_vel(cfg)
    mjk = get_max_joint_jerk(cfg)
    mon = (cfg.get("estop") or {}).get("monitor") or {}
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stop_s = float(((cfg.get("robot") or {}).get("motion_smoothing") or {}).get("stop_decel_s", 0.15))

    rec_active = bool(dataset_recorder is not None and getattr(dataset_recorder, "enabled", False))
    episode_id: Optional[str] = None
    teach_session: Optional[TeachLock] = None
    table_z_m = float(grasp_cfg.get("table_z_m", 0.0))
    q_samples: list[np.ndarray] = []
    ep_closed = False

    def _finish_ep(ok: bool, *, failure_code: Optional[str] = None, abort_reason: Optional[str] = None, place_outcome: Optional[dict[str, Any]] = None) -> None:
        nonlocal ep_closed
        if not episode_id or ep_closed or dataset_recorder is None:
            return
        ep_closed = True
        try:
            dataset_recorder.end_episode(
                episode_id,
                ok=ok,
                failure_code=failure_code,
                abort_reason=abort_reason,
                target_class=target_class or None,
                place_outcome=place_outcome,
            )
        except Exception as exc:
            log(f"[Dataset][WARN] end_episode({episode_id}) 失败: {exc}")

    def _exec_q_path(Q: np.ndarray, label: str, phase: str) -> bool:
        stream = getattr(controller, "_smooth_stream", None)
        wd = _make_watchdog(controller, grasp_driver, _estop_get(), track_err_rad, track_hold_s, stream)
        reason = run_path_fn(controller, grasp_driver, np.asarray(Q, dtype=np.float64), wd, stop_s, label)
        if reason is not None:
            log(f"[T][WARN] {label} 执行中止: {reason}")
            return False
        if episode_id and dataset_recorder is not None and wrist_cam is not None:
            try:
                _cb, _dm = _read_latest_wrist_frame(wrist_cam)
                _qm = np.asarray(read_q_fn(controller), dtype=np.float64)
                _tcp = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64) if hasattr(grasp_driver, "get_tcp_pose") else None
                _tcb = (
                    compose_cam_to_base_transform(_tcp, np.asarray(T_hand_eye, dtype=np.float64), cfg)
                    if (_tcp is not None and T_hand_eye is not None) else None
                )
                dataset_recorder.push_demo_frame(
                    episode_id,
                    color_bgr=_cb,
                    depth_mm=_dm,
                    q_meas=_qm,
                    tcp_mat4=_tcp,
                    T_cam2base=_tcb,
                    grip_pos=getattr(grasp_driver, "get_gripper_position", lambda: None)(),
                    gripper_open=(phase == "exit"),
                    phase=phase,
                )
            except Exception:
                pass
        return True

    try:
        if j1_soft_active:
            ovr, ok = stiffen_fn(
                j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig,
            )
            if ok:
                ready_override_data = ovr
            j1_soft_active = False
            j1_teach_session = None

        if rec_active:
            try:
                episode_id = dataset_recorder.begin_episode(
                    task_mode="place_teach",
                    target_class=target_class,
                    extra_meta={"mode": "place_teach"},
                )
                out["episode_id"] = episode_id
            except Exception as exc:
                log(f"[Dataset][WARN] begin_episode(place_teach) 失败: {exc}")
                episode_id = None

        estop_ctx_fn("T: teach place trajectory")
        q0 = np.asarray(read_q_fn(controller), dtype=np.float64).ravel()[:6]
        q_samples.append(q0.copy())

        if hasattr(grasp_driver, "_model") and hasattr(grasp_driver, "_arm_group"):
            from reBotArm_control_py.actuator import load_gravity_compensation_config
            n = int(getattr(controller, "_n", 6))
            kin = TeachKinematics.for_arm(grasp_driver._model, n)
            lo = np.asarray(grasp_driver._model.lowerPositionLimit[:n], dtype=np.float64).copy()
            hi = np.asarray(grasp_driver._model.upperPositionLimit[:n], dtype=np.float64).copy()
            teach_session = TeachLock(
                n_joints=n,
                kin=kin,
                hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
                hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
                params=load_gravity_compensation_config("velocity_lock"),
                teach_mask=np.asarray(_parse_teach_joints("j1,j2,j3,j4,j5,j6"), dtype=bool),
                joint_names=tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
                joint_lo=lo,
                joint_hi=hi,
                joint_limits_rad=(lo, hi),
                fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                jaw_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
                table_z_fn=lambda _x, _y, _tz=table_z_m: _tz,
                timeout_s=90.0,
                log=log,
            )
            grasp_driver.attach_teach_lock(teach_session)
            teach_session.request_begin()

        log(
            "[T] 已进入全关节柔顺放入示教：手拖机械臂将木块放入目标位置 -> "
            "按 Enter 完成示教（将退回 ready 并快速复现放入开爪），按 Esc 取消"
        )
        t_last_sample = 0.0
        t_last_demo = 0.0
        confirmed = False
        while True:
            _estop_check()
            now = time.monotonic()
            c_bgr, d_mm = _read_latest_wrist_frame(wrist_cam) if wrist_cam is not None else (None, None)
            if now - t_last_sample >= 0.035:
                t_last_sample = now
                try:
                    q_cur = np.asarray(read_q_fn(controller), dtype=np.float64).ravel()[:6]
                    q_samples.append(q_cur.copy())
                except Exception:
                    q_cur = None
                if episode_id and dataset_recorder is not None and (now - t_last_demo >= 0.065) and q_cur is not None:
                    t_last_demo = now
                    try:
                        _tcp = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64) if hasattr(grasp_driver, "get_tcp_pose") else None
                        _tcb = (
                            compose_cam_to_base_transform(_tcp, np.asarray(T_hand_eye, dtype=np.float64), cfg)
                            if (_tcp is not None and T_hand_eye is not None) else None
                        )
                        _gb = None
                        if global_cam_session is not None and hasattr(global_cam_session, "get_latest_frame"):
                            _gpair = global_cam_session.get_latest_frame()
                            if isinstance(_gpair, tuple) and len(_gpair) >= 1:
                                _gb = _gpair[0]
                        _gp = getattr(grasp_driver, "get_gripper_position", lambda: None)()
                        dataset_recorder.push_demo_frame(
                            episode_id,
                            color_bgr=c_bgr,
                            depth_mm=d_mm,
                            global_bgr=_gb,
                            q_meas=q_cur,
                            tcp_mat4=_tcp,
                            T_cam2base=_tcb,
                            grip_pos=_gp,
                            gripper_open=False,
                            phase="teach",
                            t_mono=now,
                        )
                    except Exception:
                        pass

            if c_bgr is not None:
                vis = c_bgr.copy()
                cv.putText(
                    vis,
                    f"TEACH PLACE [pts={len(q_samples)}] Enter=replay+drop Esc=cancel",
                    (10, 32), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2,
                )
                if display_scale != 1.0:
                    vis = cv.resize(vis, None, fx=display_scale, fy=display_scale, interpolation=cv.INTER_AREA)
                cv.imshow(window_name, vis)

            k = cv.waitKey(20) & 0xFF
            if k in (27, ord("q"), ord("Q")):
                if teach_session is not None and teach_session.active:
                    teach_session.request_abort("esc")
                log("[T] 已取消放入轨迹示教（不松爪，退回 ready）")
                _finish_ep(False, abort_reason="esc")
                break
            if k in (13, 10):
                if teach_session is not None and teach_session.active:
                    ans = teach_session.request_finish()
                    if ans == "not_locked":
                        log("[T] 手臂仍在移动，请扶稳静止后再按 Enter")
                        continue
                    deadline = time.monotonic() + float(getattr(teach_session, "_transition_duration", 0.5)) + 1.5
                    while teach_session.active and time.monotonic() < deadline:
                        time.sleep(0.01)
                confirmed = True
                break

        if teach_session is not None:
            grasp_driver.attach_teach_lock(None)
            teach_session = None

        if not confirmed:
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
            return out

        q_end = np.asarray(read_q_fn(controller), dtype=np.float64).ravel()[:6]
        q_samples.append(q_end.copy())
        q_arr = np.asarray(q_samples, dtype=np.float64)

        base_dir = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
        saved_path = _save_taught_place_trajectory(base_dir / "config" / "place_teach_traj.json", q_arr, target_class=target_class)
        out["saved"] = True
        out["traj_file"] = str(saved_path)
        log(f"[T] 示教轨迹已保存（{len(q_arr)} 采样点 -> {saved_path}），正在退回 ready...")

        # Phase A: reverse along taught path back to ready (still holding the object).
        estop_ctx_fn("T: return ready before fast replay")
        _trace_mark(grasp_driver, "place_teach_back_ready", raw_pts=int(len(q_arr)))
        if len(q_arr) >= 2:
            Q_back = resample_taught_joint_trajectory(
                q_arr[::-1], max_joint_vel=mjv, max_joint_jerk=mjk, vel_scale=1.35,
            )
            back_ok = _exec_q_path(Q_back, "place-teach-back-ready", "return_ready")
        else:
            back_ok = False
        if not back_ok:
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)

        # Phase B: fast minimum-jerk replay from ready -> taught drop pose.
        estop_ctx_fn("T: fast replay taught placement")
        Q_fwd = resample_taught_joint_trajectory(
            q_arr, max_joint_vel=mjv, max_joint_jerk=mjk, vel_scale=1.45,
        )
        replay_dur_s = round((len(Q_fwd) - 1) * 0.01, 3)
        _trace_mark(grasp_driver, "place_teach_replay", pts=int(len(Q_fwd)), dur_s=replay_dur_s)
        log(f"[T] 从 ready 出发按示教轨迹快速放入（{len(Q_fwd)} 点, {replay_dur_s:.2f} s）...")
        if not _exec_q_path(Q_fwd, "place-teach-replay", "replay_fwd"):
            log("[T][WARN] 轨迹复现中止，不松爪，退回 ready")
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
            _finish_ep(False, failure_code="ik_or_plan_fail")
            return out
        out["replayed"] = True

        # Phase C: release gripper at taught drop pose.
        wait_settle_fn(0.08)
        estop_ctx_fn("T: open gripper after replay")
        _trace_mark(grasp_driver, "place_teach_release")
        grasp_driver.open_gripper()
        out["opened"] = True
        wait_settle_fn(0.15)

        # Phase D: fast reverse exit back to ready.
        estop_ctx_fn("T: exit to ready")
        _trace_mark(grasp_driver, "place_teach_exit")
        Q_exit = resample_taught_joint_trajectory(
            q_arr[::-1], max_joint_vel=mjv, max_joint_jerk=mjk, vel_scale=1.50,
        )
        if not _exec_q_path(Q_exit, "place-teach-exit", "exit"):
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)

        _finish_ep(
            True,
            place_outcome={
                "mode": "place_teach",
                "n_raw_pts": int(len(q_arr)),
                "replay_pts": int(len(Q_fwd)),
                "replay_dur_s": replay_dur_s,
            },
        )
        log(f"[T] 示教轨迹快速放入并回 ready 完成（{replay_dur_s:.2f} s）")
    except EStopAbort:
        if teach_session is not None and grasp_driver is not None:
            grasp_driver.attach_teach_lock(None)
        _finish_ep(False, abort_reason="estop")
        raise
    finally:
        if teach_session is not None and grasp_driver is not None:
            grasp_driver.attach_teach_lock(None)
        if not ep_closed and episode_id:
            _finish_ep(False, failure_code="unknown")
        estop_ctx_fn("idle (live view)")
        if not need_ready:
            j1_teach_session, q_ready_orig, j1_soft_start_t = mount_fn(
                controller, grasp_driver, grasp_cfg, log=log,
            )
            j1_soft_active = True
            out["j1_soft_start_t"] = j1_soft_start_t

    out.update(
        j1_soft_active=j1_soft_active,
        j1_teach_session=j1_teach_session,
        q_ready_orig=q_ready_orig,
        ready_override_data=ready_override_data,
    )
    return out


def refresh_dynamic_drop_zones(
    place_state: PlaceSessionState,
    *,
    global_cam_session: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    wrist_grasps: Optional[Sequence[Any]] = None,
    T_cam2base: Optional[np.ndarray] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Refresh dynamic tray positions via global camera first, then wrist fallback."""
    pcfg = place_state.place_cfg
    dyn_zones: list[DropZone] = []

    if (
        global_cam_session is not None
        and getattr(global_cam_session, "bridge", None) is not None
        and getattr(global_cam_session, "intr", None) is not None
        and model is not None
    ):
        g_bgr, _gts, _gerr = global_cam_session.cam.latest()
        if g_bgr is not None:
            g_intr = gcb.adapt_intrinsics_to_frame(global_cam_session.intr, g_bgr.shape[:2], log=log)
            g_res = predict_global_frame(model, g_bgr, yolo_opts, global_cam_session.cfg, use_fp16=False)
            z_plane = _global_z_plane_m(global_cam_session, grasp_cfg)
            dyn_zones = detect_dynamic_trays_from_global(
                g_res,
                g_intr,
                global_cam_session.bridge.T_global2base,
                z_plane_m=z_plane,
                place_cfg=pcfg,
                j1_limits=j1_limits,
                j1_margin_rad=j1_margin_rad,
            )

    if not dyn_zones and wrist_grasps and T_cam2base is not None:
        dyn_zones = detect_dynamic_trays_from_wrist(
            wrist_grasps,
            T_cam2base,
            place_cfg=pcfg,
            j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad,
        )

    if dyn_zones:
        updated: list[str] = []
        for dz in dyn_zones:
            old = place_state.active_zones.get(dz.name)
            if old is not None:
                shift = math.hypot(dz.xy_base_m[0] - old.xy_base_m[0], dz.xy_base_m[1] - old.xy_base_m[1])
                if shift > 0.06:
                    place_state.slot_counts[dz.name] = 0
                    log(f"[Place][Dyn] {dz.name} 漂移 {shift * 1000.0:.0f}mm > 60mm，槽位计数清零")
            place_state.active_zones[dz.name] = dz
            updated.append(dz.name)
        return {"ok": True, "source": dyn_zones[0].source, "updated": updated}

    if pcfg.dynamic_vision.fallback_static:
        log("[Place][Dyn] 未检出视觉托盘，回退静态放置位")
        return {"ok": True, "source": "fallback_static", "updated": []}
    log("[Place][Dyn][WARN] 未检出视觉托盘且 fallback_static=false，拒绝盲放")
    return {"ok": False, "source": "none", "updated": []}


def run_auto_clear_loop(
    *,
    place_state: PlaceSessionState,
    run_grasp_round: Callable[..., dict[str, Any]],
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any = None,
    estop: Any = None,
    cam: Any = None,
    window_name: str = "",
    display_scale: float = 0.5,
    global_cam_session: Any = None,
    model: Any = None,
    yolo_opts: Optional[dict[str, Any]] = None,
    j1_limits: tuple[float, float] = (-2.8, 2.8),
    j1_margin_rad: float = 0.14,
    need_ready: bool = False,
    j1_soft_active: bool = False,
    j1_teach_session: Any = None,
    q_ready_orig: Any = None,
    ready_override_data: Optional[dict[str, Any]] = None,
    dry_run: bool = False,
    args_log: bool = False,
    project_root: Optional[Path] = None,
    ops: Any = None,
    cv2_mod: Any = None,
    wrist_K: Optional[np.ndarray] = None,
    T_hand_eye: Optional[np.ndarray] = None,
    wrist_image_shape: Optional[tuple[int, int]] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Tier-3 continuous Pick-and-Place auto-clear loop until desk empty / Esc / cap."""
    pcfg = place_state.place_cfg
    ac = pcfg.auto_clear
    stiffen_fn = getattr(ops, "stiffen_j1_and_update_ready", _stiffen_j1_and_update_ready)
    mount_fn = getattr(ops, "mount_free_j1", _mount_free_j1)
    estop_recover_fn = getattr(ops, "estop_recover", _estop_recover)
    cv = cv2_mod or (getattr(ops, "cv2", None) if ops is not None else None) or cv2

    j1_soft_start_t = 0.0
    if j1_soft_active:
        ovr, ok = stiffen_fn(
            j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig,
        )
        if ok:
            ready_override_data = ovr
        j1_soft_active = False
        j1_teach_session = None

    if need_ready:
        log("[AutoClear] 机械臂不在 ready 位，先按 G 回 ready 再试")
        return {
            "stop_reason": "need_ready", "cycles": 0, "placed": 0, "elapsed_s": 0.0,
            "records": [], "need_ready": True, "j1_soft_active": False,
            "j1_teach_session": None, "q_ready_orig": q_ready_orig,
            "j1_soft_start_t": j1_soft_start_t, "ready_override_data": ready_override_data,
        }

    t_start = time.monotonic()
    cycles = 0
    placed = 0
    consec_fail = 0
    records: list[dict[str, Any]] = []
    stop_reason = "completed"
    held_low_any = False

    def _check_cancel() -> bool:
        nonlocal stop_reason
        if estop is not None and getattr(estop, "latched", False):
            stop_reason = "estop"
            return True
        if cv is not None and hasattr(cv, "waitKey"):
            try:
                k = cv.waitKey(1) & 0xFF
                if k in (27, ord("q"), ord("Q")):
                    stop_reason = "operator_cancel"
                    return True
            except Exception:
                pass
        return False

    try:
        if pcfg.mode == "dynamic" and model is not None:
            dyn0 = refresh_dynamic_drop_zones(
                place_state,
                global_cam_session=global_cam_session,
                model=model,
                yolo_opts=yolo_opts or {},
                grasp_cfg=grasp_cfg,
                j1_limits=j1_limits,
                j1_margin_rad=j1_margin_rad,
                log=log,
            )
            if not dyn0.get("ok"):
                stop_reason = "no_dynamic_tray"
                return {
                    "stop_reason": stop_reason, "cycles": 0, "placed": 0,
                    "elapsed_s": time.monotonic() - t_start, "records": records,
                    "need_ready": need_ready, "j1_soft_active": j1_soft_active,
                    "j1_teach_session": j1_teach_session, "q_ready_orig": q_ready_orig,
                    "j1_soft_start_t": j1_soft_start_t, "ready_override_data": ready_override_data,
                }

        log(f"[AutoClear] 启动连续清桌（mode={pcfg.mode}, max_cycles={ac.max_cycles}）——按 Esc/Q/Ctrl+Space 随时中止")
        while True:
            if _check_cancel():
                break
            if cycles >= int(ac.max_cycles):
                stop_reason = "max_cycles"
                break
            if consec_fail >= int(ac.max_consecutive_failures):
                stop_reason = "max_consecutive_failures"
                break

            if cycles > 0 and pcfg.mode == "dynamic" and pcfg.dynamic_vision.refresh_each_cycle and model is not None:
                dyn_r = refresh_dynamic_drop_zones(
                    place_state,
                    global_cam_session=global_cam_session,
                    model=model,
                    yolo_opts=yolo_opts or {},
                    grasp_cfg=grasp_cfg,
                    j1_limits=j1_limits,
                    j1_margin_rad=j1_margin_rad,
                    log=log,
                )
                if not dyn_r.get("ok"):
                    stop_reason = "no_dynamic_tray"
                    break

            cycles += 1
            gres = run_grasp_round(skip_return_ready=not dry_run, remount_free_j1_on_done=False)
            need_ready = bool(gres.get("need_ready", need_ready))
            if gres.get("ready_override_data") is not None:
                ready_override_data = gres["ready_override_data"]
            st = str(gres.get("status", ""))

            if st == "quit":
                stop_reason = "operator_quit"
                break
            if st == "estop" or gres.get("estop_triggered"):
                stop_reason = "estop"
                records.append({"cycle": cycles, "stage": "grasp", "status": "estop"})
                break
            if st == "no_target":
                stop_reason = "desk_cleared"
                log(
                    f"[AutoClear] 桌面已清空！共成功抓放 {placed}/{cycles - 1} 件，"
                    f"总耗时 {time.monotonic() - t_start:.1f} s"
                )
                break
            if gres.get("held_low"):
                held_low_any = True
                need_ready = True
                stop_reason = "held_low"
                records.append({"cycle": cycles, "stage": "grasp", "status": "held_low"})
                break

            if dry_run and st in ("found", "ok", "dry_run"):
                pres = execute_place_sequence(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    place_state, str(gres.get("class_name", "")),
                    holding_at_grasp=False,
                    table_z_m=float(gres.get("table_z_m", grasp_cfg.get("table_z_m", 0.0))),
                    j1lead_cfg=j1lead_cfg, dry_run=True, ops=ops, log=log,
                )
                records.append({"cycle": cycles, "stage": "dry_run", "status": "ok" if pres["ok"] else "failed"})
                if pres["ok"]:
                    placed += 1
                stop_reason = "dry_run"
                break

            if not gres.get("grasp_ok"):
                consec_fail += 1
                log(
                    f"[AutoClear][WARN] 第 {cycles} 轮抓取未成功 (status={st})，"
                    f"连续失败 {consec_fail}/{ac.max_consecutive_failures}"
                )
                records.append({"cycle": cycles, "stage": "grasp", "status": st or "failed"})
                continue

            try:
                pres = execute_place_sequence(
                    controller,
                    grasp_driver,
                    ready_cfg,
                    cfg,
                    grasp_cfg,
                    place_state,
                    str(gres.get("class_name", "")),
                    holding_at_grasp=bool(gres.get("holding_at_grasp", False)),
                    table_z_m=float(gres.get("table_z_m", grasp_cfg.get("table_z_m", 0.0))),
                    j1lead_cfg=j1lead_cfg,
                    dry_run=dry_run,
                    ops=ops,
                    wrist_cam=cam,
                    K=wrist_K,
                    T_hand_eye=T_hand_eye,
                    wrist_image_shape=wrist_image_shape,
                    grasp_context=gres.get("place_grasp_context"),
                    log=log,
                )
            except EStopAbort:
                need_ready = not estop_recover_fn(
                    estop, controller, cam, window_name, display_scale,
                )
                stop_reason = "estop"
                records.append({"cycle": cycles, "stage": "place", "status": "estop"})
                break

            if not pres.get("ok"):
                consec_fail += 1
                if pres.get("held_low"):
                    held_low_any = True
                    need_ready = True
                stop_reason = f"place_failed:{pres.get('reason', 'unknown')}"
                records.append({
                    "cycle": cycles, "stage": "place", "status": "failed",
                    "reason": pres.get("reason"),
                })
                log(f"[AutoClear][WARN] 放置失败（{pres.get('reason')}），中止连续清桌以保障安全")
                break

            placed += 1
            consec_fail = 0
            records.append({
                "cycle": cycles,
                "stage": "done",
                "status": "ok",
                "class_name": str(gres.get("class_name", "")),
                "zone": pres.get("zone"),
                "slot_index": pres.get("slot_index"),
                "elapsed_s": pres.get("elapsed_s"),
            })

            deadline = time.monotonic() + float(ac.inter_cycle_settle_s)
            while time.monotonic() < deadline:
                if _check_cancel():
                    break
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
            if stop_reason in ("estop", "operator_cancel"):
                break
    finally:
        elapsed_total = time.monotonic() - t_start
        if args_log:
            try:
                base_dir = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
                out_dir = base_dir / "Log" / "place"
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d-%H%M%S")
                log_path = out_dir / f"{stamp}_auto_clear.json"
                log_path.write_text(
                    json.dumps({
                        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "stop_reason": stop_reason,
                        "cycles": cycles,
                        "placed": placed,
                        "elapsed_s": round(elapsed_total, 3),
                        "slot_counts": dict(place_state.slot_counts),
                        "records": records,
                    }, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                log(f"[AutoClear][Log] 汇总日志已保存 -> {log_path}")
            except Exception as exc:
                log(f"[AutoClear][WARN] 汇总日志写入失败（{exc}）")
        if not need_ready and not held_low_any and controller is not None and grasp_driver is not None:
            j1_teach_session, q_ready_orig, j1_soft_start_t = mount_fn(
                controller, grasp_driver, grasp_cfg, log=log,
            )
            j1_soft_active = True

    return {
        "stop_reason": stop_reason,
        "cycles": cycles,
        "placed": placed,
        "elapsed_s": time.monotonic() - t_start,
        "records": records,
        "need_ready": need_ready,
        "j1_soft_active": j1_soft_active,
        "j1_teach_session": j1_teach_session,
        "q_ready_orig": q_ready_orig,
        "j1_soft_start_t": j1_soft_start_t,
        "ready_override_data": ready_override_data,
    }
