"""
Ordinary visual grasping demo based on YOLO.

Keys:
  G: capture the current RGB-D frame and execute the best grasp.
  R: resume live preview.
  Q/Esc: release, home, and exit.

Usage:
    python scripts/main.py
    python scripts/main.py --dry-run
    python scripts/main.py --stop      # stop at the grasp pose with the gripper open
    python scripts/main.py --IK        # G = show the 3 taught IK candidates on the arm,
                                       # then 1/2/3 = grasp with that solution (utils/ik_session.py)
    python scripts/main.py --side      # lateral-grasp preference: attitude_select scored
                                       # + presets.prefer_side weights, in memory only

E-STOP (every mode): Ctrl+Space anywhere = freeze the arm, then retrace the
path slowly back to the ready pose and end the motion (utils/estop.py).
Ctrl+Space again during the retrace = pause / resume. Fallback: E in the
camera window, or `python scripts/calib/estop_hotkey.py --send`.
"""

from __future__ import annotations
import math

import argparse
import dataclasses
import inspect
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT_STR = str(PROJECT_ROOT)
if PROJECT_ROOT_STR not in sys.path:
    sys.path.insert(0, PROJECT_ROOT_STR)

from drivers.camera import make_camera
from drivers.robot.grasp_driver import GraspDriver, ensure_rebot_sdk_in_syspath, selected_arm_config
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose
from utils.base_frame_grasp import (
    apply_plane_correction,
    build_base_frame_grasp,
    centroid_to_base_xy,
    check_ik_templates_j1,
    check_workspace_startup,
    fit_table_plane_base,
    get_branch_tol_deg,
    get_end_margin_deg,
    j1_needed_rad,
    j1_reach_margin_rad,
    make_controller_ik_check,
    measure_local_table_z,
    measure_top_surface_base,
    observe_pose_for,
    plane_height_at,
    predict_pixel,
    reassociate_grasp,
    resolve_reach_limits,
    select_grasp_within_reach,
    side_observe_pose_for,
)
from utils.camera_utils import compose_cam_to_base_transform, load_config, load_hand_eye
from utils.continuous_obs import ContinuousObsRecorder
from utils.smooth_motion import plan_safe_duration
from utils.teach_lock import TeachKinematics, TeachLock
from utils.ordinary_grasp import GraspPose, estimate_grasps, select_best_grasp
from utils.visual_servo import (
    ServoAbort,
    ServoConfig,
    ServoConfigError,
    ServoContext,
    ServoLogger,
    Termination,
    parse_servo_config,
    run_visual_servo,
    wrap_check,
)
from utils.transforms import (
    canonicalize_parallel_gripper_tcp_rotation,
    mat4_to_pose6d,
    pose6d_to_mat4,
    rotation_matrix_to_euler_zyx,
    transform_grasp_pose_to_base,
)
from utils.grasp_retry import (
    FULL_OPEN_M,
    RetryConfig,
    RetryState,
    cap_retry_offset,
    next_action,
    parse_retry_config,
    plan_jaw_opening,
    tilt_raise_m,
)
from utils.yolo_utils import load_yolo
from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get
from utils.safe_exit import (  # noqa: E402  — original names stay on this module
    _estop_exit_hold,
    _wait_operator_poweroff,
    _feasible_lift6d,
    _lift_ik_check,
    _move_ready,
    _update_ready_cfg_for_j1,
    _wait_motion,
    _exit_clearance_planner,
    _home_leg_clearance,
    safe_exit,
)
import utils.safe_exit as _safe_exit_mod
# Tests patch main._wait_motion; _move_ready lives in safe_exit, so bind a
# call-time lookup of this module's name.
_safe_exit_mod._wait_motion_impl = lambda *a, **k: _wait_motion(*a, **k)


from utils.grasp_flow import (  # re-export: tests/ scripts patch scripts.main.*
    _cam_to_base, _ik_chain_for_plan, _retreat_to_ready, _attempt_close,
    _wait_retry_confirm, _retry_grasp, _execute_grasp, _pregrasp_ptp, _reobserve,
    _wait_arm_still,
    _reobserve_public, _fit_plane_and_correct, _read_arm_joint_positions, _render_display,
    get_max_joint_vel, get_max_joint_jerk,
    _print_best_grasp, _tracking_report, _to_jsonable,
    _move_ready_g, parse_j1lead_config, set_j1lead_config, _trace_mark,
    rotate_j1_to_rad, _j1_aim_at_ready, parse_side_reobserve_cfg,
    parse_descend_lin_vel_m_s, parse_to_pregrasp_lin_vel_m_s,
    parse_to_pregrasp_scales,
    parse_descend_min_duration_s, parse_descend_ease_out_alpha,
    parse_settle_s, parse_side_descend, parse_side_descend_scales)
import utils.global_cam_bridge as gcb  # 2026-11-23-06: global desk cam bridge
from utils.side_gates import build_side_env, side_confirm_prompt  # --side safety layer
from utils.teach_flow import (
    _parse_teach_joints, _create_free_j1_teach_lock, _mount_free_j1,
    _stiffen_teach_lock, _stiffen_j1_and_update_ready, _decompose_teach_delta,
    _teach_retreat6d, _write_stop_info, _compute_alt_modes, _pick_taught_object,
    _teach_close_grasp, _teach_carry_to_ready, _teach_release, _stop_inspection)
from utils.attitude_candidates import (  # attitude_select (scored mode)
    apply_side_preset, compute_direct_landing_backoff_m, kinematics_for,
    lift_after_grasp, parse_attitude_config,
    select_attitude_grasp, servo_allowed)


class _LiveInferWorker:
    """Capacity-1 latest-frame slot for background YOLO inference (T3).

    The UI thread hands the worker only the NEWEST frame: a submit while
    one frame is still queued replaces it, so a ~11 ms FP16 pass can never
    pile latency behind the 30 FPS capture loop — the green box updates at
    camera rate while the worker runs at most one inference ahead.

    quiesce() drains the in-flight pass then parks the thread at zero
    CPU/GPU/GIL — the hard G-motion guard (no camera decode, no YOLO, no
    GIL competition against the 500 Hz control loop). resume() re-arms it.
    """

    def __init__(self, runner: Callable[[np.ndarray, np.ndarray], tuple[list[Any], list[GraspPose]]]) -> None:
        self._runner = runner
        self._cv = threading.Condition()
        self._run_lock = threading.Lock()
        self._pending: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._latest: Optional[tuple[list[Any], list[GraspPose]]] = None
        self._paused = False
        self._closed = False
        self._th = threading.Thread(target=self._run, name="live-infer", daemon=True)
        self._th.start()

    def submit(self, color_bgr: np.ndarray, depth_mm: np.ndarray) -> None:
        with self._cv:
            if self._paused or self._closed:
                return
            self._pending = (color_bgr, depth_mm)   # replace — never queue
            self._cv.notify()

    def poll(self) -> Optional[tuple[list[Any], list[GraspPose]]]:
        with self._cv:
            out = self._latest
            self._latest = None
            return out

    def quiesce(self) -> None:
        with self._cv:
            self._paused = True
            self._pending = None
        with self._run_lock:   # wait out the in-flight pass (<=1 frame)
            pass
        with self._cv:
            self._latest = None

    def resume(self) -> None:
        with self._cv:
            self._paused = False

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._pending = None
            self._cv.notify_all()
        th = self._th
        if th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                color_bgr, depth_mm = self._pending
                self._pending = None
            try:
                with self._run_lock:
                    result = self._runner(color_bgr, depth_mm)
            except Exception as exc:
                print(f"[LiveInfer] inference failed: {exc}")
                result = None
            with self._cv:
                if result is not None and not self._paused:
                    self._latest = result


def _waitkey_pumps_real_events(wk: Any = None) -> bool:
    """True only for the real cv2.waitKey builtin or the e-stop wrapper
    around it — a scripted test double (plain function, lambda, Mock)
    must never be called from the motion pump or it would eat the queued
    keys (q_release_offline_check asserts remaining_keys)."""
    if wk is None:
        wk = cv2.waitKey
    return inspect.isbuiltin(wk) or getattr(wk, "_estop_patched", None) is True


class _MotionUIKeepalive:
    """Static-frame UI keepalive while the arm executes a G (T4).

    Same design as IKSession._poll_motion's 'static' motion_view: one
    imshow per stage change (dirty flag), then only <=12.5 Hz waitKey(1)
    event pumps — zero camera reads, zero re-renders, zero GIL load on
    the 500 Hz loop, and the E-key e-stop stays armed."""
    PUMP_PERIOD_S = 0.08

    def __init__(self, window_name: str, display_scale: float,
                 display_fn: Callable[[], Optional[np.ndarray]]) -> None:
        self._window_name = window_name
        self._display_scale = display_scale
        self._display_fn = display_fn
        self.stage: Optional[str] = None
        self.dirty = False
        self._last_pump = 0.0

    def show_scaled(self, img: Optional[np.ndarray], overlay_text: Optional[str] = None) -> None:
        if img is None:
            return
        disp = img
        if overlay_text is not None:
            disp = img.copy()
            cv2.putText(disp, overlay_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 215, 255), 2)
        if self._display_scale != 1.0:
            disp = cv2.resize(disp, None, fx=self._display_scale, fy=self._display_scale,
                              interpolation=cv2.INTER_AREA)
        cv2.imshow(self._window_name, disp)

    def stage_hook(self, seg: str) -> None:
        self.stage = seg
        self.dirty = True

    def pump_hook(self) -> None:
        if self.dirty:
            img = self._display_fn()
            if img is not None:
                self.dirty = False
                try:
                    self.show_scaled(img, f"[G: {self.stage}]")
                except Exception:
                    pass
        now = time.monotonic()
        if now - self._last_pump < self.PUMP_PERIOD_S:
            return
        self._last_pump = now
        wk = cv2.waitKey
        if not _waitkey_pumps_real_events(wk):
            return
        try:
            wk(1)
        except Exception:
            pass

    def reset(self) -> None:
        self.stage = None
        self.dirty = False
        self._last_pump = 0.0


def _estop_ctx(text: str) -> None:
    es = _estop_get()
    if es is not None and not es.latched:
        es.context = text


def _side_stdin_poll() -> Optional[str]:
    """Non-blocking stdin line for side_confirm_prompt: one line when the
    operator typed one, None otherwise, "" on EOF/error (treated as dead)."""
    import select
    import sys
    try:
        r, _w, _x = select.select([sys.stdin], [], [], 0)
        if not r:
            return None
        line = sys.stdin.readline()
        return line if line else ""
    except Exception:
        return ""


def _side_confirm_lines(asel: dict[str, Any], side_info: dict[str, Any],
                        grasp6d: tuple[float, ...]) -> list[str]:
    """§6 terminal summary for a winning non-top candidate: family/tilt/
    source/score, target joints, per-leg min table clearance, collision
    status — everything the operator needs to decide."""
    lines = [
        "[Side] ===== 横向抓取候选确认 =====",
        f"[Side] family={asel.get('family')} source={asel.get('source')} "
        f"tilt={asel.get('tilt_deg')} score={asel.get('score')}",
        f"[Side] variant={asel.get('variant_key')} "
        f"pregrasp_offset={asel.get('pregrasp_offset_used_m')}",
        f"[Side] q_grasp_deg={asel.get('q_grasp_deg')}",
    ]
    gates = side_info.get("winner_gates") or {}
    for leg, g in (gates.get("legs") or {}).items():
        def _mm(v):
            return "n/a" if v is None else f"{float(v) * 1000:.1f}mm"
        lines.append(
            f"[Side]   {leg}: 指尖≥{_mm(g.get('min_finger_m'))} "
            f"机身≥{_mm(g.get('min_body_m'))} 相机≥{_mm(g.get('min_camera_m'))}"
            f" (n={g.get('n_samples')})")
    if gates.get("lift_dz_m") is not None:
        lines.append(f"[Side] 抓后直上抬升 dz={float(gates['lift_dz_m']) * 1000:.1f}mm (已预验证)")
    lines.append(f"[Side] 碰撞状态: {side_info.get('collision_status')}")
    if side_info.get("collision_unchecked"):
        lines.append("[Side] COLLISION UNCHECKED: 相机支架未建模，仅做桌面间隙检查")
    lines.append(f"[Side] 目标 TCP: x={grasp6d[0]:.3f} y={grasp6d[1]:.3f} z={grasp6d[2]:.3f}")
    return lines


def _planning_fields(*, stamp: str, best: Any, bf_info: Optional[dict[str, Any]],
                     grasp6d: Any, pre6d: Any, approach_mode: str,
                     measure_mode: str, best_reach_m: Any, plane_fit: Any,
                     plane_corr: Any, reobserve_record: Optional[dict[str, Any]],
                     grasp_cfg: dict[str, Any], K: Any, T_hand_eye: Any,
                     T_cam2base: Any, cfg: dict[str, Any],
                     extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Shared Log/stop record fields for the planning frame — the same
    schema --stop writes, reused by --side and rejected-candidate records
    so every info.json carries the same keys."""
    rec = {
        "time": stamp,
        "class_name": best.class_name,
        "conf": best.conf,
        "center_px": best.center_px,
        "angle_deg": best.angle_deg,
        "jaw_width_m": best.jaw_width_m,
        "valid_depth_pixels": best.valid_depth_pixels,
        "position_cam_m": best.position,
        "rotation_cam": best.rotation,
        "tcp_rotation_cam": best.tcp_rotation,
        "approach_mode": approach_mode,
        "measure_mode": measure_mode,
        "reach_m": best_reach_m,
        "plane_fit": plane_fit,
        "plane_correction": plane_corr,
        "reobserve": _reobserve_public(reobserve_record),
        "base_frame_grasp": bf_info,
        "K": K,
        "T_hand_eye": T_hand_eye,
        "T_cam2base": T_cam2base,
        "raw_grasp6d": grasp6d,
        "raw_pregrasp6d": pre6d,
        "grasp_cfg": grasp_cfg,
        "hand_eye_compensation_m": cfg.get("calibration", {}).get("hand_eye_compensation_m"),
    }
    if extra:
        rec.update(extra)
    return rec


def _side_write_images(out_dir: Path, *, snap_color: Any, snap_depth: Any,
                       snap_display: Any, best: Any) -> list[str]:
    """--side --log planning-frame images — same filenames/logic as --stop.
    Returns the filenames actually written."""
    written: list[str] = []

    def _put(name: str, img: Any) -> None:
        try:
            if img is not None and cv2.imwrite(str(out_dir / name), img):
                written.append(name)
        except Exception:
            pass

    _put("snapshot.png", snap_color)
    _put("depth_mm.png", snap_depth)
    _put("annotated.jpg", snap_display)
    mask = getattr(best, "mask", None)
    _put("mask.png", None if mask is None else (mask > 0).astype(np.uint8) * 255)
    return written


def _side_exec_dict(status: str = "pending",
                    rep: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """info.json "execution" block — identical field names whether the run
    is pending, finished, aborted at confirm, or estopped mid-motion."""
    rep = rep or {}
    return {
        "ok": bool(rep.get("ok")),
        "status": rep.get("status") or status,
        "estop_triggered": bool(rep.get("estop_triggered")),
        "held_low": bool(rep.get("held_low")),
        "tracking": rep.get("tracking"),
        "q_err_deg": rep.get("q_err_deg"),
        "close_info": rep.get("close_info"),
        "post_grasp_lift_dz_m": rep.get("post_grasp_lift_dz_m"),
        "final_grasp6d": rep.get("final_grasp6d"),
        "final_pregrasp6d": rep.get("final_pregrasp6d"),
    }


def _side_record_from_stop(stop_record: dict[str, Any],
                           bf_info: Optional[dict[str, Any]], best: Any,
                           confirm_state: str, images: list[str],
                           servo_dir_rel: Optional[str],
                           execution: Optional[dict[str, Any]] = None
                           ) -> dict[str, Any]:
    """Build the --side info.json record on top of the populated
    stop_record (same schema as --stop) plus side-specific fields and the
    artifacts cross-links (Log/trace npz, Log/servo dir, image files)."""
    rec = dict(stop_record)
    rec.update({
        "mode": "side_grasp",
        "object_length_m": getattr(best, "object_length_m", None),
        "object_top_xyz_m": (bf_info or {}).get("object_top_xyz_m"),
        "side_confirm": confirm_state,
        "attitude_select": (bf_info or {}).get("attitude_select"),
        "rejected": (bf_info or {}).get("rejected"),
        "final_grasp6d": (bf_info or {}).get("grasp6d"),
        "final_pregrasp6d": (bf_info or {}).get("pregrasp6d"),
        "execution": execution if execution is not None
        else _side_exec_dict("pending"),
        # Share the live list: at_grasp.jpg is appended during execution and
        # must show up in the finalized record's artifacts.images.
        "artifacts": {"trace_path": None, "servo_dir": servo_dir_rel,
                      "images": images},
    })
    return rec


def _side_write_rejected(*, bf_info: Optional[dict[str, Any]], best: Any,
                         cfg: dict[str, Any], grasp_cfg: dict[str, Any],
                         K: Any, T_hand_eye: Any, T_cam2base: Any,
                         approach_mode: str, measure_mode: str,
                         best_reach_m: Any, plane_fit: Any, plane_corr: Any,
                         reobserve_record: Optional[dict[str, Any]],
                         snap_color: Any, snap_depth: Any, snap_display: Any,
                         args_log: bool,
                         project_root: Optional[Path] = None) -> Optional[Path]:
    """Candidate rejected before execution (attitude_select / side gates):
    still leave a coherent info.json with the planning context, the
    rejected reason and every candidate's side_gates detail."""
    root = project_root or PROJECT_ROOT
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = (root / "Log" / "stop"
                   / f"{stamp}_{str(getattr(best, 'class_name', 'obj')).replace(' ', '_')}")
        out_dir.mkdir(parents=True, exist_ok=True)
        images = (_side_write_images(out_dir, snap_color=snap_color,
                                     snap_depth=snap_depth,
                                     snap_display=snap_display, best=best)
                  if args_log else [])
        top = (bf_info or {}).get("object_top_xyz_m")
        rec = _planning_fields(
            stamp=stamp, best=best, bf_info=bf_info, grasp6d=None, pre6d=None,
            approach_mode=approach_mode, measure_mode=measure_mode,
            best_reach_m=best_reach_m, plane_fit=plane_fit,
            plane_corr=plane_corr, reobserve_record=reobserve_record,
            grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye,
            T_cam2base=T_cam2base, cfg=cfg)
        rec.update({
            "mode": "side_grasp",
            "object_length_m": getattr(best, "object_length_m", None),
            "object_top_xyz_m": top,
            "object_top_z_m": (None if top is None else float(top[2])),
            "side_confirm": "rejected",
            "attitude_select": (bf_info or {}).get("attitude_select"),
            "rejected": (bf_info or {}).get("rejected"),
            "execution": _side_exec_dict("rejected"),
            "artifacts": {"trace_path": None, "servo_dir": None,
                          "images": images},
        })
        _write_stop_info(rec, out_dir)
        print(f"[Side] info.json -> {out_dir.relative_to(root)}/info.json")
        return out_dir
    except Exception as exc:
        print(f"[Side][WARN] info.json 写入失败: {exc}")
        return None


def _side_finish_record(rec: dict[str, Any], out_dir: Path, *,
                        exec_report: Optional[dict[str, Any]],
                        trace_path: Optional[str],
                        held_low: Any = None) -> None:
    """Finalize the --side info.json after execution: fill execution from
    the exec_report sink and link the dumped 500 Hz trace npz."""
    try:
        ex = _side_exec_dict("done", exec_report)
        if held_low:
            ex["held_low"] = True
        rec["execution"] = ex
        art = rec.setdefault("artifacts", {})
        art["trace_path"] = trace_path
        _write_stop_info(rec, out_dir)
        print(f"[Side] execution={ex.get('status')} ok={ex.get('ok')} "
              f"-> {out_dir.relative_to(PROJECT_ROOT)}/info.json")
    except Exception as exc:
        print(f"[Side][WARN] info.json 回写失败: {exc}")


def _trace_dump_normal(grasp_driver: Any) -> Optional[str]:
    """Normal-mode counterpart of the IK session's motion_trace.npz: one
    dump per G flow so motion_trace_report can compare like segments.
    Returns the project-relative trace path (for info.json artifacts)."""
    tr = getattr(grasp_driver, "_trace", None)
    if tr is None or not tr.enabled:
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    p = tr.dump(PROJECT_ROOT / "Log" / "trace" / f"{stamp}_normal.npz")
    if p is None:
        return None
    tr.mark("idle")
    rel = str(p.relative_to(PROJECT_ROOT))
    print(f"[Trace] {rel}")
    return rel


def _estop_recover(es: Any, controller: Any, cam: Any, window_name: str, display_scale: float) -> bool:
    """Main-thread side of an e-stop: keep the window alive (Ctrl+Space / E
    = pause/resume the retrace) until the slow retrace has finished, then
    hand the end pose back to the normal controller. True = ended at ready."""
    last: list[Any] = [None]

    def poll() -> None:
        try:
            f, _ = cam.get_frame()
        except Exception:
            f = None
        if f is not None:
            last[0] = f
        if last[0] is not None:
            disp = last[0].copy()
            cv2.putText(disp, es.status_text(), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            if display_scale != 1.0:
                disp = cv2.resize(disp, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_AREA)
            cv2.imshow(window_name, disp)
        cv2.waitKey(30)

    print("[E-STOP] waiting for the slow retrace to finish (Ctrl+Space / E = pause/resume)")
    es.wait_finished(poll)
    rep = es.release(controller)
    end_kind = str(rep.get("end_kind", "hold"))
    if rep.get("verified") is False or rep.get("error"):
        print(f"[E-STOP] retrace NOT executed ({rep.get('error')}) — arm holds where it froze. Motion ended.")
    else:
        print(f"[E-STOP] motion ended at {end_kind}. Back to live view (gripper untouched).")
    return end_kind.startswith("ready")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ordinary short-axis grasp demo")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--dry-run", action="store_true", help="estimate only; do not move the arm")
    parser.add_argument(
        "--stop",
        action="store_true",
        help="open gripper, move to the grasp pose and hold there without closing; log FK error for inspection",
    )
    parser.add_argument(
        "--teach",
        action="store_true",
        help="enable hand-guided teach at the --stop pose (implies --stop): "
             "T softens the arm, Enter while LOCKED records the taught pose and stiffens, Esc aborts",
    )
    parser.add_argument(
        "--teach-joints",
        default="j1,j2,j3,j4,j5,j6",
        metavar="j1,...,j6",
        help="joints the operator may push during --teach (default all six); "
             "unlisted joints keep the normal hold gains",
    )
    parser.add_argument(
        "--IK",
        dest="ik",
        action="store_true",
        help="multi-IK candidate mode: G plans the taught grasp templates "
             "(grasp_pipeline.grasp.ik_candidates), demonstrates each feasible one at its "
             "raised pregrasp pose, then 1/2/3 grasps with the chosen solution. Esc aborts smoothly.",
    )
    parser.add_argument(
        "--side",
        action="store_true",
        help="lateral-grasp preference for this run: overrides "
             "grasp_pipeline.grasp.attitude_select in memory to mode=scored "
             "with the presets.prefer_side weights (yaml untouched), plus "
             "the full safety layer (startup gates, per-sample clearance, "
             "human confirm, side_fallback). Requires a measured "
             "attitude_select.finger_half_thickness_m and "
             "grasp.fingertip_beyond_tcp_m; cannot be combined with --IK/--no-estop",
    )
    parser.add_argument(
        "--side-bias",
        type=float,
        default=None,
        metavar="FLOAT",
        help="only with --side: multiplies the prefer_side tilt_pref weight "
             "(0..5, default 1.0); amplifies the lateral preference, all "
             "other weights unchanged",
    )
    parser.add_argument(
        "--side-mode",
        choices=("reobserve", "j1_aim_direct"),
        default=None,
        help="only with --side: override reobserve.side_mode for this run "
             "(yaml untouched). 'j1_aim_direct' = Phase-4 gray rollout: "
             "Ready J1-aim resnap -> select(q_aim) -> confirm -> one PTP "
             "to the landing pregrasp -> S6 calibrate -> S7 push-in. "
             "Default stays 'reobserve' until Report C gates it in.",
    )
    parser.add_argument(
        "--no-estop",
        dest="no_estop",
        action="store_true",
        help="disable the global Ctrl+Space e-stop (freeze + slow retrace to ready)",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="详细记录：500 Hz 轨迹 npz + 拍照/掩码/候选图 -> Log/",
    )
    parser.add_argument(
        "--global-cam",
        action="store_true",
        help="enable the portable global desk camera (UVC) as a wrist-blind-spot "
             "helper: B = 放纸1秒共视借桥标定当前机位; G on a wrist-empty view "
             "turns J1 toward the global target, then the wrist chain re-snaps "
             "and owns the grasp (global pixels never feed a descend move)",
    )
    parser.add_argument(
        "--global-device",
        default=None,
        metavar="PATH",
        help="override global_camera.device (default: auto-detect "
             "/dev/v4l/by-id/*Insta360*video-index0)",
    )
    parser.add_argument(
        "--planner-backend",
        choices=("python", "cpp"),
        default=None,
        help="IK planning backend for selection paths (20261124-01 T4): "
             "'cpp' uses cpp_core._rebot_cpp_core — an unavailable build is "
             "a pre-power-on error, never a silent fallback (default: "
             "robot.motion_smoothing.planner_backend or 'python')",
    )
    parser.add_argument(
        "--rt-backend",
        choices=("python", "cpp"),
        default=None,
        help="500 Hz control-loop backend (20261124-01 T7): 'cpp' runs "
             "RtLoopCore in C++; an unavailable build is a pre-power-on "
             "error, never a silent fallback (default: "
             "robot.motion_smoothing.rt_backend or 'python')",
    )
    parser.add_argument(
        "--observe-log",
        action="store_true",
        help="Read-only continuous observation logging during motion "
             "(forces motion_trace on; writes Log/obs/<stamp>_<class>_obs.json; "
             "zero change to arm control; recommend combining with --rt-backend cpp)",
    )
    parser.add_argument(
        "--cam-align",
        choices=("sw", "hw", "auto"),
        default=None,
        help="Override wrist Orbbec D2C align mode in memory (default: 'sw')",
    )
    parser.add_argument(
        "--cam-res",
        default=None,
        metavar="WxH@FPS",
        help="Override wrist camera resolution/FPS in memory (e.g. 848x480@60 or 1280x800@30)",
    )
    parser.add_argument(
        "--cam-sync",
        action="store_true",
        help="Enable wrist Orbbec SDK color/depth frame sync (enable_frame_sync)",
    )
    return parser.parse_args()


def _scale_servo_px_for_camera(
    vs_cfg: Optional[dict[str, Any]],
    K: np.ndarray,
    *,
    color_w: int,
    color_h: int,
) -> Optional[dict[str, Any]]:
    """Scale 1280x720-calibrated S6 pixel anchors in memory to another resolution via K."""
    ref_w, ref_h = 1280, 720
    if int(color_w) == ref_w and int(color_h) == ref_h:
        return None
    if not isinstance(vs_cfg, dict):
        return None

    ref_fx, ref_fy = 611.7377, 612.1493
    ref_cx, ref_cy = 640.2551, 359.6596
    K_arr = np.asarray(K, dtype=np.float64)
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
    if fx <= 1.0 or fy <= 1.0:
        return None
    sx = fx / ref_fx
    sy = fy / ref_fy

    def _map_pt(pt: Any) -> list[float]:
        return [
            round(cx + (float(pt[0]) - ref_cx) * sx, 2),
            round(cy + (float(pt[1]) - ref_cy) * sy, 2),
        ]

    old_gap = vs_cfg.get("finger_gap_px")
    old_u_mid: Optional[float] = None
    new_u_mid: Optional[float] = None
    if isinstance(old_gap, (list, tuple)) and len(old_gap) == 2:
        old_u_mid = 0.5 * (float(old_gap[0][0]) + float(old_gap[1][0]))
        new_gap = [_map_pt(old_gap[0]), _map_pt(old_gap[1])]
        vs_cfg["finger_gap_px"] = new_gap
        new_u_mid = 0.5 * (new_gap[0][0] + new_gap[1][0])

    if isinstance(vs_cfg.get("ref_px"), (list, tuple)) and len(vs_cfg["ref_px"]) == 2:
        vs_cfg["ref_px"] = _map_pt(vs_cfg["ref_px"])
    if vs_cfg.get("max_reassoc_px") is not None:
        vs_cfg["max_reassoc_px"] = round(max(40.0, float(vs_cfg["max_reassoc_px"]) * sx), 1)
    if vs_cfg.get("wrap_margin_px") is not None:
        vs_cfg["wrap_margin_px"] = round(max(1.0, float(vs_cfg["wrap_margin_px"]) * sx), 2)

    return {
        "old_u_mid": old_u_mid,
        "new_u_mid": new_u_mid,
        "sx": round(sx, 4),
        "sy": round(sy, 4),
        "finger_gap_px": vs_cfg.get("finger_gap_px"),
    }


def _release_on_q(
    grasp_driver: Any,
    *,
    estop_ctx: Callable[[str], None],
    estop: Any,
    controller: Any,
    cam: Any,
    window_name: str,
    display_scale: float,
) -> tuple[bool, Optional[bool]]:
    """Open gripper on first Q press without disabling motors (legacy helper).

    Returns ``(new_q_armed, new_need_ready_or_None)``.
    """
    if grasp_driver is None:
        print("[Q] 夹爪未连接，仅提示；再按一次 Q=结束归位")
        return True, None
    estop_ctx("Q: open gripper")
    try:
        grasp_driver.open_gripper()
        print("[Q] 夹爪已张开。G=继续抓取，再按一次 Q=结束归位")
        return True, None
    except EStopAbort:
        need_ready_val = not _estop_recover(estop, controller, cam, window_name, display_scale)
        return False, need_ready_val
    finally:
        estop_ctx("idle (live view)")


def _effective_side_observe_tilt(
    cfg_tilt_deg: Optional[float],
    reach_m: float,
    winner_family: Optional[str] = None,
) -> Optional[float]:
    """Reach-adaptive side-observe tilt (2026-11-22 --side task book T5).

    P5: a rigid 35 deg squint observe fails IK at short reach (193633 /
    193656 observe_ik_failed) while a top-down observe over a side winner
    loses the wrist-halfway benefit at far reach. Ramp the configured tilt
    in by distance: <=0.42 m straight down, >=0.52 m full tilt, linear in
    between. A top winner always observes straight down (the side pregrasp
    it predicts does not exist). ``None`` / non-positive config passes
    through unchanged so legacy configs are bit-identical.
    """
    if cfg_tilt_deg is None or float(cfg_tilt_deg) <= 0.0:
        return cfg_tilt_deg
    if winner_family == "top" or float(reach_m) <= 0.42:
        return 0.0
    if float(reach_m) < 0.52:
        return float(cfg_tilt_deg) * (float(reach_m) - 0.42) / 0.10
    return float(cfg_tilt_deg)


def main() -> int:
    args = parse_args()
    if args.ik and (args.stop or args.teach):
        print("[Error] --IK cannot be combined with --stop/--teach")
        return 2
    if args.side and args.ik:
        print("[Error] --side cannot be combined with --IK (--IK has its own flow)")
        return 2
    if args.side_bias is not None and not args.side:
        print("[Error] --side-bias only applies together with --side")
        return 2
    if args.side_mode is not None and not args.side:
        print("[Error] --side-mode only applies together with --side")
        return 2
    if args.side_bias is not None and not (0.0 <= float(args.side_bias) <= 5.0):
        print(f"[Error] --side-bias must be in [0, 5], got {args.side_bias}")
        return 2
    if args.teach:
        args.stop = True
    try:
        teach_mask = _parse_teach_joints(args.teach_joints)
    except ValueError as exc:
        print(f"[Error] {exc}")
        return 2
    cfg = load_config(PROJECT_ROOT / args.config)
    # --log (or --observe-log) overrides robot.motion_trace.enabled: detailed
    # recording (500 Hz npz) runs whenever either flag is active.
    mt = cfg.setdefault("robot", {}).setdefault("motion_trace", {})
    mt["enabled"] = bool(args.log or args.observe_log)

    # 20261124-01 T4/T7: resolve planner/rt backends BEFORE any hardware is
    # touched. "cpp" without a buildable _rebot_cpp_core exits here — §0.6
    # forbids a silent fallback. The resolved values are the process-wide
    # default make_controller_ik_check/GraspDriver consult.
    try:
        from utils import cpp_backend as _cppb
        _resolved_planner_backend = _cppb.resolve_backend(
            cfg, args.planner_backend, "planner")
        _resolved_rt_backend = _cppb.resolve_backend(
            cfg, args.rt_backend, "rt")
    except (ValueError, RuntimeError) as exc:
        print(f"[Error] {exc}")
        return 2
    _cppb.set_planner_backend(_resolved_planner_backend)
    _cppb.set_rt_backend(_resolved_rt_backend)
    if _resolved_planner_backend == "cpp" or _resolved_rt_backend == "cpp":
        print(f"[cpp] planner_backend={_resolved_planner_backend} "
              f"rt_backend={_resolved_rt_backend} "
              f"build={_cppb.build_info()}")
    if args.observe_log and _resolved_rt_backend != "cpp":
        print("[Obs][WARN] --observe-log 在 rt_backend=python 下运行可能因 GIL "
              "引起 500 Hz 环抖动；建议搭配 --rt-backend cpp")

    # --side: scored + presets.prefer_side in memory only (yaml untouched),
    # then the §2 startup gates — every failure prints the reason and exits 2
    # here, long before cam.open()/grasp_driver.start() touch hardware.
    side_bias = 1.0 if args.side_bias is None else float(args.side_bias)
    if args.side:
        grasp_cfg = (cfg.get("grasp_pipeline") or {}).get("grasp")
        try:
            apply_side_preset(grasp_cfg, bias=side_bias)
        except ValueError as exc:
            print(f"[Error] {exc}")
            return 2
        # §2 remaining gates (all before any hardware):
        if float(grasp_cfg.get("fingertip_beyond_tcp_m") or 0.0) <= 0.0:
            print("[Error] --side: grasp.fingertip_beyond_tcp_m <= 0 — "
                  "0 means 'unmeasured, fingertips assumed on the TCP'; a "
                  "lateral tilt sinks the lowest fingertip, so the real "
                  "value must be measured and filled into "
                  "config/default.yaml first")
            return 2
        if args.no_estop:
            print("[Error] --side cannot be combined with --no-estop "
                  "(lateral approach requires the e-stop)")
            return 2
        # 2026-11-22 --side S6 task book T1: with require_evdev_on_side the
        # hardware Ctrl+Space chord is the ONLY reliable lateral-approach
        # e-stop — verify a readable /dev/input keyboard node BEFORE any
        # hardware is initialised (checked before cam.open/grasp_driver).
        if (not args.dry_run
                and bool((cfg.get("estop") or {})
                         .get("require_evdev_on_side", False))):
            # 2026-11-23 Phase-2 T5: precise session diagnosis — the user
            # already in /etc/group but pre-dating the usermod gets the
            # relogin hint instead of the (wrong) usermod command.
            from utils.estop import _keyboard_event_nodes, diagnose_evdev_access
            _ev_nodes = _keyboard_event_nodes()
            _ev_ok, _ev_why = diagnose_evdev_access(_ev_nodes)
            if not _ev_ok:
                if _ev_why == "relogin_needed":
                    print("[Error] --side: estop.require_evdev_on_side is true "
                          "but current session has not refreshed group 'input' "
                          "(already in /etc/group) — log out/re-login once or "
                          "run via: sg input -c '...'")
                else:
                    print("[Error] --side: estop.require_evdev_on_side is true "
                          "but /dev/input/event* is not readable — run "
                          "'sudo usermod -aG input $USER' and re-login so "
                          "hardware Ctrl+Space is active")
                return 2
        if not bool(((cfg.get("robot") or {}).get("motion_smoothing") or {})
                    .get("enabled", True)):
            print("[Error] --side: robot.motion_smoothing.enabled is false — "
                  "the runtime tracking monitor depends on the smooth "
                  "stream; disabling smoothing disables auto-protection")
            return 2
        if not bool(((cfg.get("estop") or {}).get("monitor") or {})
                    .get("enabled", True)):
            print("[Error] --side: estop.monitor.enabled is false — "
                  "runtime tracking/limit monitoring must stay on")
            return 2
        if ((grasp_cfg.get("attitude_select") or {})
                .get("side_extra_clearance_m", None)) is None:
            print("[Side] side_extra_clearance_m=null — 使用现有 "
                  "finger/body_clearance_m 阈值；如需更大余量请量后填入 yaml")
        print(f"[Side] 横向偏好已开启 preset=prefer_side bias={side_bias:g}")

    # J1-lead (grasp_pipeline.grasp.j1_lead): enabled:true with a null
    # parameter is a startup error — null is not treated as 0. Validated
    # here, before any hardware is touched.
    try:
        j1lead_cfg = parse_j1lead_config(
            ((cfg.get("grasp_pipeline") or {}).get("grasp") or {}))
    except ValueError as exc:
        print(f"[Error] {exc}")
        return 2
    # _j1_lead's clearance/verify/monitor limits read the ACTIVE config.
    set_j1lead_config(cfg)

    # 2026-11-23 Phase-4 T1 (20261123-05 Rev.1): reobserve.side_mode contract
    # — default "reobserve"; "j1_aim_direct" only via --side-mode / explicit
    # yaml. Illegal mode/numeric refuses BEFORE any motor is powered.
    try:
        side_reobs_cfg = parse_side_reobserve_cfg(
            ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
            .get("reobserve"),
            getattr(args, "side_mode", None))
    except ValueError as exc:
        print(f"[Error] {exc}")
        return 2

    robot_cfg = cfg.get("robot", {})
    ensure_rebot_sdk_in_syspath(robot_cfg.get("repo_root"))
    try:
        check_workspace_startup(cfg)
    except Exception as exc:
        print(f"[WARN] workspace 配置检查跳过: {exc}")
    ready_cfg = robot_cfg.get(
        "ready_pose",
        {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 1.2, "yaw": 0.0, "duration": 3.0},
    )
    cam_cfg = cfg.setdefault("camera", {})
    if args.cam_res:
        import re as _re
        _m = _re.match(r"^\s*(\d+)x(\d+)@(\d+)\s*$", str(args.cam_res))
        if not _m:
            print(f"[Error] --cam-res must match WxH@FPS (e.g. 848x480@60), got {args.cam_res!r}")
            return 2
        _cw, _ch, _cfps = int(_m.group(1)), int(_m.group(2)), int(_m.group(3))
        if _cw <= 0 or _ch <= 0 or _cfps <= 0:
            print(f"[Error] --cam-res values must be > 0, got {args.cam_res!r}")
            return 2
        cam_cfg["color_width"] = _cw
        cam_cfg["color_height"] = _ch
        cam_cfg["depth_width"] = _cw
        cam_cfg["depth_height"] = _ch
        cam_cfg["fps"] = _cfps
        if (_cw, _ch) != (1280, 720) and args.side:
            print(f"[Cam] 分辨率已改为 {_cw}x{_ch}@{_cfps}，cam.open() 后将按真实内参 K "
                  "在内存中自动换算 S6 finger_gap_px")
    print(f"=== Camera: {cam_cfg.get('type')} ===")
    cam = make_camera(cfg)
    if args.cam_align is not None and hasattr(cam, "set_align_mode"):
        cam.set_align_mode(args.cam_align)
    if args.cam_sync and hasattr(cam, "set_frame_sync"):
        cam.set_frame_sync(True)

    last_results: list[Any] = []
    last_grasps: list[GraspPose] = []
    att_failed_keys: list[str] = []   # attitude_select failed-variant penalties (S3)
    frozen = False
    last_display: Optional[np.ndarray] = None
    frame_index = 0
    fps_counter = 0
    fps_timer = time.perf_counter()
    fps_value = 0.0

    window_name = "Main - Ordinary Grasp"
    # Preview only: keep full-res for detection, show a smaller window.
    display_scale = 0.5
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    print("\n[Keys]  G=grasp  U=release(松爪)  R=resume  Q/ESC=quit(回家)\n")
    if args.stop:
        print("[Mode] --stop: G moves to the grasp pose with the gripper open and waits (no close)\n")
    if args.ik:
        print("[Mode] --IK: G = plan + demonstrate the taught IK candidates, then 1/2/3 = grasp with one (Esc = smooth stop)\n")

    controller: Optional[RebotArmEndPose] = None
    rebotarm: Optional[RebotArm] = None
    grasp_driver: Optional[GraspDriver] = None
    T_hand_eye: Optional[np.ndarray] = None
    yolo_opts: dict[str, Any] = {}
    live_worker: Optional[_LiveInferWorker] = None
    _active_obs_recorder: Optional[ContinuousObsRecorder] = None
    _ui_ka: Optional[_MotionUIKeepalive] = None
    robot_ready = False
    estop: Any = None
    estop_hotkeys: Any = None
    estop_warn = ""
    need_ready = False
    # 2026-11-23-06 T4: global desk camera state (None = feature dark).
    global_cam: Optional[Any] = None
    gcam_intr: Optional[Any] = None
    gcam_bridge: Optional[Any] = None
    gcam_dir: Optional[Path] = None

    try:
        cam.open()
        cam.warm_up(15)
        K = cam.K.astype(np.float32)
        _meta0 = getattr(cam, "last_frame_meta", None) or {}
        _c_shape = _meta0.get("color_shape")
        _d_shape = _meta0.get("depth_shape")
        if _c_shape and _d_shape and list(_c_shape) != list(_d_shape):
            print(
                f"[Error] 相机 Color {_c_shape} 与 Depth {_d_shape} 输出尺寸不一致，"
                "禁止上电（避免内参 K 尺度错位）"
            )
            return 2
        _act_h, _act_w = (
            (int(_c_shape[0]), int(_c_shape[1]))
            if _c_shape else (int(cam_cfg.get("color_height", 720)), int(cam_cfg.get("color_width", 1280)))
        )
        _vs_raw = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {}).get("visual_servo")
        _scaled_vs = _scale_servo_px_for_camera(_vs_raw, K, color_w=_act_w, color_h=_act_h)
        if _scaled_vs is not None and _scaled_vs.get("new_u_mid") is not None:
            print(
                f"[Cam] 已按 {_act_w}x{_act_h} 内参 K 自动换算 S6 finger_gap_px: "
                f"u_mid {_scaled_vs['old_u_mid']:.1f} -> {_scaled_vs['new_u_mid']:.1f} px "
                f"(scale={_scaled_vs['sx']:.3f}x)"
            )
        if args.cam_align or args.cam_res or args.cam_sync or args.observe_log:
            print(
                f"[Camera] active align={getattr(cam, 'active_align_mode', 'unknown')} "
                f"color={getattr(cam, 'actual_color_profile', None)} "
                f"depth={getattr(cam, 'actual_depth_profile', None)} "
                f"sync={bool(args.cam_sync)}"
            )

        cam_type = str(cam_cfg.get("type", "")).lower()
        T_hand_eye, hand_eye_mode = load_hand_eye(PROJECT_ROOT, cam_type)
        if T_hand_eye is None or hand_eye_mode != "eye_in_hand":
            print("[WARN] Hand-eye calibration unavailable; grasp execution disabled")
            T_hand_eye = None

        # 2026-11-23-06 T4: portable global desk camera — off unless
        # --global-cam / global_camera.enabled. Latest-frame BGR slot only
        # (0 GPU, no background inference; a single on-demand model.predict
        # runs inside B/G). Every failure degrades to global_cam=None so
        # wrist-only mode stays untouched.
        gcam_cfg = dict(cfg.get("global_camera") or {})
        if args.global_cam or bool(gcam_cfg.get("enabled", False)):
            try:
                gcam_dir = PROJECT_ROOT / "config" / "calibration" / str(
                    gcam_cfg.get("calib_name", "insta360"))
                _gw = int(gcam_cfg.get("width", 1920))
                _gh = int(gcam_cfg.get("height", 1080))
                dev = args.global_device or gcam_cfg.get("device") or gcb.find_insta()
                global_cam = gcb.GlobalCamera(
                    dev, width=_gw, height=_gh, fps=int(gcam_cfg.get("fps", 30)))
                global_cam.start()
                gcam_intr = gcb.load_or_estimate_global_intrinsics(
                    gcam_dir, width=_gw, height=_gh,
                    default_hfov_deg=float(gcam_cfg.get("default_hfov_deg", 86.0)))
                gcam_bridge = gcb.load_bridge_extrinsics(gcam_dir / "bridge_extrinsics.npz")
                if gcam_bridge is None:
                    print("[GlobalCam][WARN] 尚未存在外参 bridge_extrinsics.npz —— "
                          "请将 aruco100x100.pdf 平放于前方桌面后在窗口按 B 键一键标定")
                else:
                    _c = gcam_bridge.T_global2base[:3, 3]
                    print(f"[GlobalCam] 已载入机位外参 xyz="
                          f"({_c[0]:+.3f},{_c[1]:+.3f},{_c[2]:+.3f}) m —— B 键可随时放纸重标")
                _aruco_cfg = (cfg.get("calibration") or {}).get("aruco") or {}
                cam.setup_aruco(
                    marker_length_m=float(_aruco_cfg.get("marker_length_m", 0.1)),
                    dict_id=int(_aruco_cfg.get("dict_id", 0)),
                    target_marker_id=_aruco_cfg.get("target_marker_id", 0))
            except Exception as exc:
                print(f"[GlobalCam][WARN] 初始化失败（{exc}）——回退腕部单相机模式")
                if global_cam is not None:
                    global_cam.close()
                global_cam = None
                gcam_intr = None
                gcam_bridge = None

        yolo_cfg = cfg.get("yolo", {})
        gp_cfg = cfg.get("grasp_pipeline", {})
        grasp_cfg = gp_cfg.get("grasp", {})
        # attitude_select: legacy (default) never builds a pool; scored mode
        # with missing/illegal fields raises ValueError at startup.
        att_cfg = parse_attitude_config(grasp_cfg)

        model_name = yolo_cfg.get("model_name", "yoloe-26s-seg.pt")
        pregrasp_offset_m = float(grasp_cfg.get("pregrasp_offset_m", 0.08))
        insertion_depth_m = float(grasp_cfg.get("insertion_depth_m", 0.015))
        depth_quantile = float(grasp_cfg.get("depth_quantile", 0.75))
        infer_every = max(1, int(gp_cfg.get("infer_every_live", 2)))
        startup_retry_cfg = parse_retry_config(grasp_cfg.get("retry"), grasp_cfg.get("visual_servo"))
        # descend_lin_vel_m_s: null = legacy 1.5 s nominal descend; >0 plans
        # the pregrasp->grasp leg at that TCP speed (ValueError on bad value).
        descend_lin_vel_m_s = parse_descend_lin_vel_m_s(grasp_cfg)
        # to_pregrasp_lin_vel_m_s: null = legacy 2.0 s nominal; >0 plans the
        # current->pregrasp leg at that TCP speed (ValueError on bad value).
        to_pregrasp_lin_vel_m_s = parse_to_pregrasp_lin_vel_m_s(grasp_cfg)
        to_pregrasp_scales = parse_to_pregrasp_scales(grasp_cfg)
        # descend_min_duration_s: null = no floor (legacy nominal); >0 clamps
        # the descend duration up from below (ValueError on bad value).
        descend_min_duration_s = parse_descend_min_duration_s(grasp_cfg)
        # descend_ease_out_alpha: 0 = symmetric min-jerk (legacy); (0,2]
        # re-times the descend profile — fast far out, gentle near the object.
        descend_ease_out_alpha = parse_descend_ease_out_alpha(grasp_cfg)
        # pregrasp_settle_s / descend_settle_s: 0 = the legacy 0 ms chain;
        # >0 = e-stop-aware dwell after the leg so overshoot decays first.
        pregrasp_settle_s = parse_settle_s(grasp_cfg, "pregrasp_settle_s")
        descend_settle_s = parse_settle_s(grasp_cfg, "descend_settle_s")
        # --side S7 柔刹组（默认 null = 沿用全局值）: PTP 段线速度/时长
        # 下限/末端 settle，只作用关节空间推入，不动全局 descend 语义。
        side_descend = parse_side_descend(grasp_cfg)
        side_descend_scales = parse_side_descend_scales(grasp_cfg)
        # robot.motion_limits.max_joint_vel_rad_s startup gate: null = uniform
        # exec_joint_vel fallback; positive scalar / length-6 positive array =
        # uniform / per-joint cap. Illegal values raise ValueError here —
        # before any motor is powered.
        get_max_joint_vel(cfg)
        # 2026-11-23 Phase-2 T2: same startup gate for the global
        # max_joint_jerk_rad_s3 floor (null = off; illegal -> ValueError
        # before any motor power).
        get_max_joint_jerk(cfg)
        print(
            f"[Retry] enabled={startup_retry_cfg.enabled} max_retries={startup_retry_cfg.max_retries} "
            f"cap={startup_retry_cfg.total_correction_cap_m:.3f}m ({startup_retry_cfg.cap_source}) "
            f"jaw_margin={startup_retry_cfg.jaw_margin_m} min_open={startup_retry_cfg.min_open_m}"
        )
        if startup_retry_cfg.enabled and (
            startup_retry_cfg.jaw_margin_m is None or startup_retry_cfg.min_open_m is None
        ):
            print("[Retry][INFO] jaw_margin_m/min_open_m 未实测标定，重试阶段将保持全开 0.090 m")

        print(f"=== Load YOLO: {model_name} ===")
        model, yolo_opts = load_yolo(cfg, project_root=PROJECT_ROOT)

        def _predict_live(img: np.ndarray) -> list[Any]:
            """Live-preview YOLO — FP16 autocast on CUDA (10.8 ms vs
            17.6-19.0 ms FP32, identical boxes/conf on real snapshots).
            Snapshot/reobserve/servo keep the plain FP32 model.predict
            (bit-identical); anything that is not CUDA, or an autocast
            failure, falls back to the same FP32 call."""
            device = str(yolo_opts.get("device", "cpu"))
            if device.startswith("cuda"):
                try:
                    import torch
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        return model.predict(
                            img,
                            verbose=False,
                            device=device,
                            conf=float(yolo_opts.get("conf", 0.25)),
                            iou=float(yolo_opts.get("iou", 0.45)),
                        )
                except Exception:
                    pass
            return model.predict(
                img,
                verbose=False,
                device=device,
                conf=float(yolo_opts.get("conf", 0.25)),
                iou=float(yolo_opts.get("iou", 0.45)),
            )

        def _run_live_infer(color_bgr: np.ndarray, depth_mm: np.ndarray) -> tuple[list[Any], list[GraspPose]]:
            res = _predict_live(color_bgr)
            return res, estimate_grasps(res, depth_mm, K, depth_quantile=depth_quantile)

        # YOLO CUDA guard + warmup (utils/yolo_utils.py stays untouched):
        # a configured cuda* device falls back to cpu when no usable CUDA is
        # present; a confirmed cuda device then runs ONE dummy predict here —
        # before Init robot / grasp_driver.start() powers the motors — so the
        # ~2 s CUDA kernel JIT cannot stall the 500 Hz control thread on the
        # first live inference. Everything is wrapped so mocked _FakeYolo /
        # model=None stubs in offline checks are unaffected.
        if model is not None and str(yolo_opts.get("device", "")).startswith("cuda"):
            try:
                import torch
                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                cuda_ok = False
            if not cuda_ok:
                print("[YOLO][WARN] CUDA 不可用，自动回退 device='cpu'")
                yolo_opts["device"] = "cpu"
        if model is not None and str(yolo_opts.get("device", "")).startswith("cuda") \
                and not args.dry_run:
            try:
                t_warm = time.perf_counter()
                dummy = np.zeros(
                    (int(cam_cfg.get("color_height", 720)),
                     int(cam_cfg.get("color_width", 1280)), 3),
                    dtype=np.uint8)
                model.predict(
                    dummy,
                    verbose=False,
                    device=yolo_opts["device"],
                    conf=float(yolo_opts.get("conf", 0.25)),
                    iou=float(yolo_opts.get("iou", 0.45)),
                )
                _predict_live(dummy)   # FP16 kernel JIT too — the live
                # path's first autocast cannot stall inside the 30 FPS loop
                print(f"[YOLO] CUDA 预热完成 device={yolo_opts['device']} "
                      f"({time.perf_counter() - t_warm:.2f} s)")
            except Exception as exc:
                print(f"[YOLO][WARN] CUDA 预热失败（{exc}）——首次推理可能短暂卡顿")

        print("=== Init robot ===")
        selected = selected_arm_config(robot_cfg.get("repo_root"))
        rebotarm = RebotArm()
        controller = RebotArmEndPose(rebotarm, arm_control_mode=selected.controller_mode)
        grasp_driver = GraspDriver(
            rebotarm,
            controller,
            gripper_config=robot_cfg.get("gripper"),
            repo_root=robot_cfg.get("repo_root"),
            motion_config=robot_cfg.get("motion_smoothing"),
            monitor_config=(cfg.get("estop") or {}).get("monitor"),
            trace_config=robot_cfg.get("motion_trace"),
            friction_ff=robot_cfg.get("friction_ff"),
            inertia_ff=robot_cfg.get("inertia_ff"),
            payload=robot_cfg.get("payload"),
            deep_check_config=robot_cfg.get("deep_check"),
        )
        grasp_driver.start()
        robot_ready = True
        print(f"[Robot] mode: {selected.controller_mode}")

        if not args.no_estop:
            from utils.estop import install as _estop_install
            estop, estop_hotkeys = _estop_install(cfg.get("estop"), controller, grasp_driver, PROJECT_ROOT)
            if estop is not None and not estop_hotkeys.global_ok:
                estop_warn = "E-STOP HOTKEY NOT GLOBAL: press E here (see terminal)"

        # --side safety env: clearance/collision planner + gate tunables.
        # Built once; the per-G table_z_fn / block scene are refreshed inside
        # the G flow. A missing planner fails CLOSED — every non-top
        # candidate is then rejected by the gates.
        side_env = None
        if args.side:
            try:
                _lift_ik_check_fn = make_controller_ik_check(
                    controller, min_joint_margin_rad=math.radians(5.0))
            except Exception:
                _lift_ik_check_fn = None
            side_env = build_side_env(
                controller, cfg, att_cfg=att_cfg, grasp_cfg=grasp_cfg,
                ik_cfg=grasp_cfg.get("ik_candidates") or {},
                lift_ik_check=_lift_ik_check_fn,
                abort_check=_estop_check, log=print)
            _scs = str(side_env.collision_status)
            if _scs.startswith("checked"):
                print(f"[Side] COLLISION CHECKED: 网格自碰撞+桌面+方块+相机支架 ({_scs})")
            elif _scs == "disabled":
                print("[Side] COLLISION UNCHECKED: ik_candidates.collision.enabled=false，"
                      "仅做桌面间隙检查 — 不把'没报碰撞'当成安全")
            else:
                print(f"[Side] COLLISION UNCHECKED: 相机支架未建模/碰撞模型不可用 ({_scs})，"
                      "仅做桌面间隙检查 — 不把'没报碰撞'当成安全")
            if side_env.planner is None:
                print(f"[Side][WARN] 间隙校验器不可用 ({side_env.planner_error}) — "
                      "所有非 top 候选将被拒绝")
            if side_env.extra_clearance_m is None:
                print("[Side] side_extra_clearance_m=null — 使用现有间隙阈值")
            if not args.log:
                print("[Side] 建议同时加 --log：info.json/轨迹记录对横向抓取排查必需")

        print("[Robot] Move ready")
        _estop_ctx("startup move to ready")
        try:
            _move_ready(controller, ready_cfg)
        except EStopAbort:
            need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
        _estop_ctx("idle (live view)")

        j1_teach_session: Optional[TeachLock] = None
        j1_soft_active = False
        j1_soft_start_t = 0.0
        j1_last_diag_t = 0.0
        q_ready_orig: Optional[np.ndarray] = None
        ready_override_data: Optional[dict[str, Any]] = None

        if not need_ready:
            j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                controller, grasp_driver, grasp_cfg, log=print
            )
            j1_soft_active = True

        # T3: async latest-slot inference worker (main thread only submits
        # frames + polls results — YOLO never blocks the 30 FPS loop).
        live_worker = _LiveInferWorker(_run_live_infer)
        # T4: static-frame keepalive while a G executes — same pattern as
        # IKSession._poll_motion 'static' view (dirty imshow + throttled
        # waitKey(1) pump; zero camera reads during motion).
        _ui_ka = _MotionUIKeepalive(window_name, display_scale,
                                  display_fn=lambda: last_display)
        _show_scaled = _ui_ka.show_scaled

        def _enter_motion_ui() -> None:
            """G pressed: park the infer worker (0 cam/0 YOLO/0 GIL) and
            hook safe_exit's wait loops so they keep the window alive."""
            if live_worker is not None:
                live_worker.quiesce()
            _ui_ka.reset()
            _safe_exit_mod._ui_stage_hook = _ui_ka.stage_hook
            _safe_exit_mod._ui_pump_hook = _ui_ka.pump_hook

        def _leave_motion_ui() -> None:
            """Back to live preview: unhook UI pumping, re-arm inference."""
            _safe_exit_mod._ui_pump_hook = None
            _safe_exit_mod._ui_stage_hook = None
            _ui_ka.reset()
            if live_worker is not None:
                live_worker.resume()

        while True:

            _leave_motion_ui()   # idempotent — every path back to live
            # preview unhooks UI pumping and re-arms the infer worker
            if j1_soft_active:
                now_mono = time.monotonic()
                if now_mono - j1_last_diag_t >= 1.0:
                    j1_last_diag_t = now_mono
                    q_val = None
                    qd_val = 0.0
                    st = "FOLLOW"
                    if j1_teach_session is not None:
                        st = j1_teach_session.lock_status
                        if j1_teach_session.last_q is not None:
                            q_val = j1_teach_session.last_q[0]
                        if j1_teach_session.last_qd is not None:
                            qd_val = j1_teach_session.last_qd[0]
                    if q_val is None:
                        q_curr = _read_arm_joint_positions(controller)
                        if q_curr is not None and len(q_curr) > 0:
                            q_val = q_curr[0]
                    if q_val is not None:
                        print(f"[Free-J1] J1 实测: 角度={math.degrees(q_val):+.1f}°, 速度={math.degrees(qd_val):+.1f}°/s, status={st}")

            if estop is not None and estop.latched:
                if j1_soft_active:
                    grasp_driver.attach_teach_lock(None)
                    j1_soft_active = False
                    j1_teach_session = None
                # pressed while idle (or a path that did not unwind itself)
                need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale) and need_ready
                frozen = False
                last_display = None
                _estop_ctx("idle (live view)")
                continue
            color_bgr, depth_mm = cam.get_frame()
            if color_bgr is None or depth_mm is None:
                continue

            frame_index += 1
            fps_counter += 1
            now = time.perf_counter()
            if now - fps_timer >= 1.0:
                fps_value = fps_counter / (now - fps_timer)
                fps_counter = 0
                fps_timer = now

            if not frozen:
                if not last_results:
                    # First live frame runs inference synchronously so the
                    # very first displayed frame already carries the box
                    # (also keeps the scripted key-queue tests identical:
                    # [G] then sees results instantly, same as before).
                    last_results, last_grasps = _run_live_infer(color_bgr, depth_mm)
                else:
                    done = live_worker.poll()
                    if done is not None:
                        last_results, last_grasps = done
                    if frame_index % infer_every == 0:
                        live_worker.submit(color_bgr, depth_mm)

            lock_st = j1_teach_session.lock_status if (j1_soft_active and j1_teach_session is not None) else "HOLD"
            if need_ready:
                status = f"HELD: G=回ready Q=退出归位 | Ctrl+Space=回溯 | {fps_value:.1f}fps"
            else:
                status = f"J1-FREE [{lock_st}] | G=grasp U=release Q=quit | {fps_value:.1f}fps"
            best_live = select_best_grasp(last_grasps)
            if frozen and last_display is not None:
                display = last_display.copy()
                cv2.putText(display, "[FROZEN]", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)
            else:
                T_live_cam2base = (
                    _cam_to_base(T_hand_eye, grasp_driver, cfg)
                    if (T_hand_eye is not None and grasp_driver is not None)
                    else None
                )
                j1_lo_disp = float(grasp_driver._model.lowerPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else -2.8
                j1_hi_disp = float(grasp_driver._model.upperPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else 2.8
                end_margin_deg_disp = get_end_margin_deg(cfg)
                display = _render_display(
                    color_bgr,
                    last_grasps,
                    best_live,
                    status,
                    T_cam2base=T_live_cam2base,
                    j1_limits=(j1_lo_disp, j1_hi_disp),
                    j1_margin_rad=math.radians(end_margin_deg_disp),
                )
            if estop_warn:
                cv2.putText(display, estop_warn, (10, display.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if display_scale != 1.0:
                display = cv2.resize(
                    display,
                    None,
                    fx=display_scale,
                    fy=display_scale,
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 27:
                if j1_soft_active:
                    print("[Free-J1] 用户按 Esc，中止放柔并恢复刚性")
                    new_override, ok = _stiffen_j1_and_update_ready(
                        j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig
                    )
                    if ok:
                        ready_override_data = new_override
                    j1_soft_active = False
                    j1_teach_session = None
                    continue
                break
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("u"), ord("U")):
                if grasp_driver is not None:
                    _estop_ctx("U: open gripper")
                    try:
                        grasp_driver.open_gripper()
                        print("[U] 夹爪已松开，可继续 G 抓取或 Q 回家")
                    except EStopAbort:
                        need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                    except Exception as exc:
                        print(f"[U] {exc}")
                    finally:
                        _estop_ctx("idle (live view)")
                frozen = False
                last_display = None
                continue
            if key in (ord("r"), ord("R")):
                frozen = False
                last_display = None
                continue

            if key in (ord("b"), ord("B")):
                # 2026-11-23-06 T4: 放纸一键共视借桥标定 — UI-level only,
                # the arm itself never moves (J1 is just stiffened so its
                # FK pose is exact, then released compliant again).
                if global_cam is None or gcam_intr is None or gcam_dir is None:
                    print("[B] 全局相机未启用（--global-cam 或 global_camera.enabled）")
                    continue
                if need_ready:
                    print("[B] 机械臂不在待命位——先按 G 回 ready 再标定")
                    continue
                if T_hand_eye is None or grasp_driver is None:
                    print("[B] 无 hand-eye 标定——无法计算腕部 T_marker2base")
                    continue
                try:
                    if j1_soft_active:
                        _ovr, _ok = _stiffen_j1_and_update_ready(
                            j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig)
                        if _ok:
                            ready_override_data = _ovr
                        j1_soft_active = False
                        j1_teach_session = None
                    _aruco_cfg = (cfg.get("calibration") or {}).get("aruco") or {}
                    _ml = float(_aruco_cfg.get("marker_length_m", 0.1))
                    _did = int(_aruco_cfg.get("dict_id", 0))
                    _tid = _aruco_cfg.get("target_marker_id", 0)
                    _need = int(gcam_cfg.get("bridge_frames", 8))
                    _min = int(gcam_cfg.get("bridge_min_valid", 5))
                    _samples: list[tuple[np.ndarray, np.ndarray]] = []
                    _deadline = time.monotonic() + 4.0
                    while len(_samples) < _need and time.monotonic() < _deadline:
                        _cbgr, _ = cam.get_frame()
                        _gbgr, _gts, _gerr = global_cam.latest()
                        if _cbgr is None or _gbgr is None:
                            continue
                        _pose_w = cam.detect_aruco(_cbgr)
                        _pose_g = gcb.detect_marker_global(_gbgr, gcam_intr, _ml, _did, _tid)
                        if _pose_w is None or _pose_g is None:
                            continue
                        _t_cb = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                        _samples.append((_t_cb @ _pose_w.T_marker2cam,
                                         _pose_g.T_marker2cam))
                    if len(_samples) < _min:
                        print(f"[GlobalCam] 共视帧不足 {len(_samples)}/{_min} —— "
                              "请把 aruco100x100.pdf 平放在双相机视野内重试")
                    else:
                        try:
                            _ext = gcb.solve_bridge_extrinsics(_samples)
                        except ValueError as exc:
                            print(f"[GlobalCam] 借桥解算拒绝：{exc}")
                        else:
                            gcb.save_bridge_extrinsics(
                                gcam_dir / "bridge_extrinsics.npz", _ext)
                            gcam_bridge = _ext
                            _c = _ext.T_global2base[:3, 3]
                            print(f"[GlobalCam] 借桥标定完成：相机基座 xyz="
                                  f"({_c[0]:+.3f},{_c[1]:+.3f},{_c[2]:+.3f}) m，"
                                  f"纸板桌面 Z={_ext.marker_z_base_m:.3f} m，"
                                  f"帧间抖动={_ext.spread_m * 1000:.1f} mm，"
                                  f"内参来源={gcam_intr.source} —— 已保存，请收走标定纸")
                finally:
                    if not need_ready:
                        j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                            controller, grasp_driver, grasp_cfg, log=print)
                        j1_soft_active = True
                continue

            if key in (ord("g"), ord("G")):
                _enter_motion_ui()   # T3+T4: quiesce the infer worker, then
                # hook safe_exit's waits — the window stays alive through the
                # whole synchronous G on static frames (0 cam / 0 YOLO / 0 GIL)
                new_override, ok = _stiffen_j1_and_update_ready(
                    j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig
                )
                if ok:
                    ready_override_data = new_override
                j1_soft_active = False
                j1_teach_session = None

            if key in (ord("g"), ord("G")) and need_ready:
                print("[E-STOP] the arm is not at the ready pose after the e-stop — moving to ready first; press G again")
                _estop_ctx("move to ready after e-stop")
                try:
                    _move_ready(controller, ready_cfg)
                    need_ready = False
                    j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                        controller, grasp_driver, grasp_cfg, log=print
                    )
                    j1_soft_active = True
                except EStopAbort:
                    need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                _estop_ctx("idle (live view)")
                continue

            if key in (ord("g"), ord("G")):
                print("\n[G] Capture and estimate grasp")
                snap_color, snap_depth = cam.get_frame()
                if snap_color is None or snap_depth is None:
                    print("[G] Frame capture failed")
                    continue

                snap_results = model.predict(
                    snap_color,
                    verbose=False,
                    device=yolo_opts.get("device", "cpu"),
                    conf=float(yolo_opts.get("conf", 0.25)),
                    iou=float(yolo_opts.get("iou", 0.45)),
                )
                snap_grasps = estimate_grasps(snap_results, snap_depth, K, depth_quantile=depth_quantile)
                stop_record: dict[str, Any] = {}
                # --side per-G logging state (reset every G): session dir,
                # written image names, servo dir link, the unified record
                # and the execution-report sink filled by _execute_grasp.
                side_dir: Optional[Path] = None
                side_images: list[str] = []
                servo_dir_rel: Optional[str] = None
                side_record: Optional[dict[str, Any]] = None
                exec_report: dict[str, Any] = {}
                pre_close_photo: Optional[Callable[[], None]] = None

                T_cam2base: Optional[np.ndarray] = None
                if T_hand_eye is not None:
                    T_cam2base = _cam_to_base(T_hand_eye, grasp_driver, cfg)

                # G4: reach-aware selection — reject far candidates, prefer the
                # nearer one among near-top-confidence detections.
                j1_lo = float(grasp_driver._model.lowerPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else -2.8
                j1_hi = float(grasp_driver._model.upperPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else 2.8
                j1_limits = (j1_lo, j1_hi)
                end_margin_deg = get_end_margin_deg(cfg)
                j1_margin_rad = math.radians(end_margin_deg)
                # Reach caps share one resolver (G4/R1): max_reach_m<=0
                # means the selection is unlimited, but the camera_ray
                # fallback keeps its own tighter cap (0.45 default) — the
                # old inline min(max_reach, 0.45) collapsed to 0 = unlimited
                # fallback when max_reach_m: 0.
                max_reach, fallback_max_reach = resolve_reach_limits(
                    grasp_cfg.get("max_reach_m", 0.45),
                    grasp_cfg.get("fallback_max_reach_m"),
                )
                steepest_max_tilt = float(grasp_cfg.get("steepest_max_tilt_deg", 40.0))

                best, best_reach_m, dropped_reach = select_grasp_within_reach(
                    snap_grasps,
                    T_cam2base,
                    max_reach,
                    j1_limits=j1_limits,
                    j1_margin_rad=j1_margin_rad,
                )
                if best is None and (global_cam is not None
                                     and gcam_bridge is not None
                                     and gcam_intr is not None
                                     and not need_ready):
                    # 2026-11-23-06 T4: wrist blind spot — the desk camera
                    # names a J1 look-at angle, the arm turns at safe ready
                    # height, the wrist RGB-D re-snaps and (when it now sees
                    # a target) falls into the unchanged precision chain
                    # below. Global pixels never feed a descend move.
                    _gbgr, _gts, _gerr = global_cam.latest()
                    if _gbgr is None:
                        print(f"[GlobalCam] 无有效全局帧（{_gerr or 'stale'}）——走原腕部诊断")
                    else:
                        _gres = model.predict(
                            _gbgr, verbose=False,
                            device=yolo_opts.get("device", "cpu"),
                            conf=float(yolo_opts.get("conf", 0.25)),
                            iou=float(yolo_opts.get("iou", 0.45)))
                        _z_plane = float(
                            gcam_bridge.marker_z_base_m
                            if gcam_bridge.marker_z_base_m is not None
                            else grasp_cfg.get("table_z_m", 0.0)
                        ) + float(gcam_cfg.get("target_plane_offset_m", 0.015))
                        _gtgt, _gstats = gcb.select_global_lookat_target(
                            _gres, gcam_intr, gcam_bridge.T_global2base,
                            z_plane_m=_z_plane, max_reach_m=max_reach,
                            j1_limits=j1_limits, j1_margin_rad=j1_margin_rad)
                        if _gtgt is None:
                            print(f"[GlobalCam] 全局视野无可达目标 {_gstats} —— 重挂 J1 柔顺")
                            j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                                controller, grasp_driver, grasp_cfg, log=print)
                            j1_soft_active = True
                            continue
                        print(f"[GlobalCam] 盲区发现 {_gtgt.class_name} (conf={_gtgt.conf:.2f}) "
                              f"粗坐标=({_gtgt.xy_base_m[0]:.3f}, {_gtgt.xy_base_m[1]:.3f})m "
                              f"-> 引导 J1 转向 {math.degrees(_gtgt.q1_goal_rad):+.1f}°")
                        _turned = False
                        if args.dry_run:
                            print("[GlobalCam] dry-run —— 不发运动指令")
                        else:
                            _estop_ctx("G: global look-at J1")
                            try:
                                _turned = rotate_j1_to_rad(
                                    controller, grasp_driver, _gtgt.q1_goal_rad,
                                    j1lead_cfg or {"enabled": True,
                                                   "min_delta_deg": 2.0,
                                                   "j1_vel_rad_s": 0.65},
                                    max_joint_jerk=get_max_joint_jerk(cfg),
                                    label="[global-lookat]")
                            except EStopAbort:
                                need_ready = not _estop_recover(
                                    estop, controller, cam, window_name, display_scale)
                            finally:
                                _estop_ctx("idle (live view)")
                        if need_ready:
                            continue
                        if not _turned:
                            if not args.dry_run:
                                print("[GlobalCam] J1 转向未执行/未完成")
                            j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                                controller, grasp_driver, grasp_cfg, log=print)
                            j1_soft_active = True
                            continue
                        try:
                            _wait_arm_still(grasp_driver, 0.15, max_wait_s=0.60, still_deg=0.12)
                        except EStopAbort:
                            need_ready = not _estop_recover(
                                estop, controller, cam, window_name, display_scale)
                            continue
                        try:
                            _orig = q_ready_orig
                            if _orig is None:
                                _orig = _read_arm_joint_positions(controller)
                            ready_override_data = _update_ready_cfg_for_j1(
                                _gtgt.q1_goal_rad, _orig, grasp_driver._model,
                                controller._n, ready_cfg)
                        except Exception as exc:
                            print(f"[GlobalCam][WARN] ready_cfg 更新失败（{exc}）")
                        _es = _estop_get()
                        _th = getattr(controller, "_send_thread", None)
                        if _es is not None and not (_th is not None and _th.is_alive()):
                            _es.mark_rest(controller._q_target)
                        for _ in range(2):
                            cam.get_frame()
                        snap_color, snap_depth = cam.get_frame()
                        if snap_color is None or snap_depth is None:
                            print("[GlobalCam] 转向后腕部取帧失败")
                            continue
                        snap_results = model.predict(
                            snap_color, verbose=False,
                            device=yolo_opts.get("device", "cpu"),
                            conf=float(yolo_opts.get("conf", 0.25)),
                            iou=float(yolo_opts.get("iou", 0.45)))
                        snap_grasps = estimate_grasps(
                            snap_results, snap_depth, K, depth_quantile=depth_quantile)
                        T_cam2base = (_cam_to_base(T_hand_eye, grasp_driver, cfg)
                                      if T_hand_eye is not None else None)
                        best, best_reach_m, dropped_reach = select_grasp_within_reach(
                            snap_grasps, T_cam2base, max_reach,
                            j1_limits=j1_limits, j1_margin_rad=j1_margin_rad)
                        if best is None:
                            print("[GlobalCam] 转向后腕部仍无有效抓取 —— 重挂 J1 柔顺")
                            j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                                controller, grasp_driver, grasp_cfg, log=print)
                            j1_soft_active = True
                            continue
                        # best found -> falls into the original chain below.

                if best is None:
                    if snap_grasps and T_cam2base is not None:
                        top = max(snap_grasps, key=lambda g: g.conf)
                        p_top = T_cam2base[:3, :3] @ np.asarray(top.position, dtype=np.float64) + T_cam2base[:3, 3]
                        margin = j1_reach_margin_rad((p_top[0], p_top[1]), j1_limits[0], j1_limits[1])
                        reach_xy = float(math.hypot(p_top[0], p_top[1]))
                        if margin < j1_margin_rad:
                            needed_deg = math.degrees(j1_needed_rad((p_top[0], p_top[1])))
                            print(
                                f"[G] 物体在 J1 可达范围外：需要 J1={needed_deg:.1f}°，"
                                f"限位 ±{math.degrees(abs(j1_hi)):.1f}°（余量 {end_margin_deg:.0f}°）。"
                                "请把物体移向正前方，或手推 J1 往回转"
                            )
                        elif max_reach > 0.0 and reach_xy > max_reach:
                            print(
                                f"[G] 物体超出最远抓取距离：实际距离 {reach_xy:.3f} m > max_reach_m={max_reach:.3f} m；"
                                f"当前 steepest_max_tilt_deg={steepest_max_tilt:.0f}°"
                            )
                        else:
                            msg = "[G] No valid grasp"
                            if dropped_reach:
                                msg += f" ({dropped_reach} detection(s) beyond reach / J1 limits)"
                            print(msg)
                    else:
                        print("[G] No valid grasp")
                    continue
                if dropped_reach:
                    print(f"[G] Dropped {dropped_reach} detection(s) beyond reach / J1 limits")

                _print_best_grasp(best)

                snap_display = _render_display(
                    snap_color, snap_grasps, best, "SNAPSHOT",
                    T_cam2base=T_cam2base, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                )
                frozen = True
                last_display = snap_display
                last_results = snap_results
                last_grasps = snap_grasps
                _show_scaled(snap_display)   # T4: the frozen SNAPSHOT hits the
                # window now — not 12-18 s later when the G flow returns

                if T_hand_eye is None or T_cam2base is None:
                    print("[G] Hand-eye calibration unavailable")
                    continue

                table_z_m = float(grasp_cfg.get("table_z_m", 0.04))

                # H2: per-frame table-plane correction (default off).
                plane_fit: Optional[dict[str, Any]] = None
                plane_corr: Optional[dict[str, Any]] = None
                if grasp_cfg.get("plane_correction"):
                    T_cam2base, plane_fit, plane_corr = _fit_plane_and_correct(
                        snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg
                    )
                    if plane_corr["applied"]:
                        print(f"[G] Plane correction: rot {plane_corr['rot_deg']:.2f}deg  dz {plane_corr['dz_m']*1000:+.1f}mm")
                    else:
                        print(f"[G] Plane correction skipped: {plane_corr.get('reason', '?')}")
                # Measured plane replaces the constant as the z-floor source —
                # but only in the uncorrected frame; after correction the
                # table already sits at table_z_m by construction.
                table_plane = plane_fit if (plane_fit is not None and not (plane_corr or {}).get("applied")) else None

                if args.ik:
                    # --IK: candidates are built from this snapshot only (no
                    # reobserve / pregrasp_adjust); all motion is planned and
                    # verified in utils/ik_session.py before anything moves.
                    from utils.ik_candidates import load_templates as _load_ik_templates
                    from utils.ik_session import run_ik_session

                    ik_cfg_cur = grasp_cfg.get("ik_candidates") or {}
                    ik_templates = _load_ik_templates(ik_cfg_cur)
                    branch_tol_deg = get_branch_tol_deg(cfg)
                    max_retries = int(ik_cfg_cur.get("max_retries", 1))
                    retry = {"failed": [], "of": None, "n": 0}
                    while True:
                        p_ik = T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64) + T_cam2base[:3, 3]
                        check_ik_templates_j1(ik_templates, (p_ik[0], p_ik[1]), branch_tol_deg)
                        _estop_ctx("--IK session")
                        try:
                            ik_res = run_ik_session(
                                cam=cam, controller=controller, grasp_driver=grasp_driver,
                                window_name=window_name, display_scale=display_scale,
                                best=best, snap_color=snap_color, snap_depth=snap_depth, snap_display=snap_display,
                                K=K, T_cam2base=T_cam2base, T_hand_eye=T_hand_eye,
                                table_z_m=table_z_m, table_plane=table_plane, grasp_cfg=grasp_cfg,
                                ready_cfg=ready_cfg, dry_run=args.dry_run, project_root=PROJECT_ROOT,
                                failed_variants=retry["failed"], retry_of=retry["of"],
                            )
                        except EStopAbort:
                            need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                            ik_res = {}
                            retry = {"failed": [], "of": None, "n": 0}   # e-stop clears retry state
                            frozen = False
                            last_display = None
                        _estop_ctx("idle (live view)")
                        if not ik_res.get("retry") or args.dry_run:
                            break
                        if retry["n"] >= max_retries:
                            print("[IK] empty grasp — max_retries reached; arm stays at ready")
                            break
                        # Empty grasp: the arm is already back at ready. Take a
                        # NEW snapshot + detection (same helpers as the G path),
                        # then re-plan with the failed variant penalised. The
                        # session still requires Enter/digit confirmation.
                        retry["failed"] = list(ik_res.get("failed_variants") or retry["failed"])
                        retry["of"] = ik_res.get("log_dir") or retry["of"]
                        print(f"[IK] empty grasp — retry {retry['n'] + 1}/{max_retries}: "
                              f"new snapshot, penalising {retry['failed']}")
                        snap_color, snap_depth = cam.get_frame()
                        if snap_color is None or snap_depth is None:
                            print("[IK] retry: frame capture failed — staying at ready")
                            break
                        snap_results = model.predict(
                            snap_color, verbose=False,
                            device=yolo_opts.get("device", "cpu"),
                            conf=float(yolo_opts.get("conf", 0.25)),
                            iou=float(yolo_opts.get("iou", 0.45)),
                        )
                        snap_grasps = estimate_grasps(snap_results, snap_depth, K, depth_quantile=depth_quantile)
                        if T_hand_eye is not None:
                            T_cam2base = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                        best, best_reach_m, dropped_reach = select_grasp_within_reach(
                            snap_grasps, T_cam2base, max_reach,
                            j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                        )
                        if best is None:
                            print("[IK] retry: no valid grasp in the new snapshot — staying at ready")
                            break
                        _print_best_grasp(best)
                        plane_fit = None
                        plane_corr = None
                        if grasp_cfg.get("plane_correction"):
                            T_cam2base, plane_fit, plane_corr = _fit_plane_and_correct(
                                snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg)
                            if plane_corr["applied"]:
                                print(f"[G] Plane correction: rot {plane_corr['rot_deg']:.2f}deg  dz {plane_corr['dz_m']*1000:+.1f}mm")
                        table_plane = plane_fit if (plane_fit is not None and not (plane_corr or {}).get("applied")) else None
                        snap_display = _render_display(
                            snap_color, snap_grasps, best, "RETRY",
                            T_cam2base=T_cam2base, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                        )
                        last_display = snap_display
                        _show_scaled(snap_display)
                        retry["n"] += 1
                    if ik_res.get("quit"):
                        break
                    if not need_ready:
                        j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                            controller, grasp_driver, grasp_cfg, log=print
                        )
                        j1_soft_active = True
                    continue

                approach_mode = str(grasp_cfg.get("approach_mode", "camera_ray")).strip().lower()
                measure_mode = str(grasp_cfg.get("measure_mode", "center_pixel")).strip().lower()
                if approach_mode not in ("camera_ray", "top_down", "fixed_pitch", "steepest") \
                        or measure_mode not in ("center_pixel", "top_surface"):
                    print(f"[G] Unknown approach_mode={approach_mode!r}/measure_mode={measure_mode!r}; using legacy path")
                    approach_mode, measure_mode = "camera_ray", "center_pixel"

                # G2: optional second observation from a closer camera pose
                # (base-frame paths only; falls back to the first detection).
                reobs = grasp_cfg.get("reobserve") or {}
                reobserve_record: Optional[dict[str, Any]] = None
                att_scored = (
                    att_cfg is not None and att_cfg.mode == "scored"
                    and approach_mode == "steepest"
                )
                # --side (scored+steepest): observe from behind-above along
                # the approach radial instead of straight down — wrist sits
                # halfway to the side pregrasp branch and the observe IK stays
                # solvable at far reach. Other modes keep the straight-down
                # observe_pose_for.
                _side_obs_tilt = (
                    float(reobs.get("side_observe_tilt_deg") or 0.0)
                    if att_scored else None
                )
                # 2026-11-21 --side ready 位预规划（任务书 T4）：G 按下后臂停
                # 在 ready 不动，先以 q_obs_est 种子跑完全池 select_-
                # attitude_grasp 并原地弹 [Side] 确认；拒绝/放弃=全程 0 运动。
                # 确认后以关节空间 PTP 飞向朝进刀方位偏转 50%（限 ±35°）的
                # 斜视 observe，只重验预选 Top-3 短名单（~30-50 ms 免二次确认），
                # 短名单全挂自动回退全池。side_preplan_enabled:false 回退旧时序。
                side_preplan = bool(
                    side_env is not None
                    and att_scored
                    and reobs.get("enabled")
                    and bool(reobs.get("side_preplan_enabled", True))
                    and not args.dry_run
                    and not args.stop
                    and controller is not None
                )

                def _run_attitude_select(cur_best, cur_depth, cur_T_cam2base,
                                         cur_table_plane, cur_ik_check,
                                         cur_q_seed, *, prefer_keys=None):
                    """select_attitude_grasp call site — one shared kwargs
                    block for the ready preplan, the observe short-list
                    refine and the legacy post-observe selection. Prefer
                    keys are only forwarded when given (old mock
                    signatures keep working)."""
                    if cur_table_plane is not None:
                        _tzf = lambda x, y: plane_height_at(cur_table_plane, x, y)  # noqa: E731
                    else:
                        _tzf = lambda x, y: float(table_z_m)  # noqa: E731
                    _prefer_kw = ({} if prefer_keys is None
                                  else {"prefer_variant_keys": list(prefer_keys)})
                    return select_attitude_grasp(
                        cur_best,
                        cur_depth,
                        K,
                        cur_T_cam2base,
                        table_z_fn=_tzf,
                        ik_check=cur_ik_check,
                        q_seed=cur_q_seed,
                        kin=kinematics_for(controller),
                        att_cfg=att_cfg,
                        grasp_cfg=grasp_cfg,
                        ik_cfg=grasp_cfg.get("ik_candidates") or {},
                        failed_keys=tuple(att_failed_keys[-8:]),
                        max_joint_vel=get_max_joint_vel(cfg),
                        measure_mode=measure_mode,
                        ready_pitch_rad=float(ready_cfg.get("pitch", 0.7)),
                        fixed_pitch_rad=grasp_cfg.get("fixed_pitch_rad"),
                        pregrasp_offset_m=pregrasp_offset_m,
                        insertion_depth_m=insertion_depth_m,
                        table_z_m=table_z_m,
                        min_base_z_m=float(grasp_cfg.get("min_base_z_m", -0.01)),
                        fingertip_clearance_m=float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
                        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
                        erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
                        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
                        steepest_max_tilt_deg=steepest_max_tilt,
                        steepest_step_deg=float(grasp_cfg.get("steepest_step_deg", 5.0)),
                        steepest_square_ratio=float(grasp_cfg.get("steepest_square_ratio", 1.3)),
                        steepest_max_open_m=float(grasp_cfg.get("steepest_max_open_m", 0.075)),
                        fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                        table_plane=cur_table_plane,
                        max_reach_m=max_reach,
                        side=side_env,
                        **_prefer_kw,
                    )

                def _psi_from_grasp6d(g6d):
                    """Tool-x (infeed axis) horizontal azimuth of a grasp6d —
                    the winning approach direction that biases the side
                    observe pose. MUST be R[:, 0]: jaw_sign=-1 templates
                    rotate the gripper 180° about tool-x, flipping tool_z
                    (R[:, 2]) while the infeed direction stays put — a
                    tool_z read would bias the observe azimuth by 180°."""
                    _tx = pose6d_to_mat4(*g6d)[:3, 0]
                    if math.hypot(float(_tx[0]), float(_tx[1])) <= 1e-3:
                        return None
                    return math.atan2(float(_tx[1]), float(_tx[0]))

                def _extract_prefer_keys(info, limit=3):
                    """Top-N non-top variant_keys from the selection record —
                    the short-list the post-observe refine validates first."""
                    _asel_ = (info or {}).get("attitude_select") or {}
                    _keys: list[str] = []
                    for _r in (_asel_.get("ranking") or []):
                        if str(_r.get("family") or "") == "top":
                            continue
                        _k = _r.get("variant_key")
                        if _k and str(_k) not in _keys:
                            _keys.append(str(_k))
                        if len(_keys) >= int(limit):
                            break
                    if not _keys:
                        _k = _asel_.get("variant_key")
                        if _k and str(_asel_.get("family") or "") != "top":
                            _keys.append(str(_k))
                    return _keys

                def _side_begin_record() -> None:
                    """The `elif side_env is not None and not args.dry_run`
                    session-dir block, hoisted into a helper so an
                    abort/e-stop at the ready-position confirm leaves the
                    same coherent Log/stop record."""
                    nonlocal side_dir, side_images
                    if side_dir is not None:
                        return
                    _stamp = time.strftime("%Y%m%d-%H%M%S")
                    side_dir = (PROJECT_ROOT / "Log" / "stop"
                                / f"{_stamp}_{best.class_name.replace(' ', '_')}")
                    side_dir.mkdir(parents=True, exist_ok=True)
                    if args.log:
                        side_images = _side_write_images(
                            side_dir, snap_color=snap_color,
                            snap_depth=snap_depth, snap_display=snap_display,
                            best=best)
                    stop_record.update(_planning_fields(
                        stamp=_stamp, best=best, bf_info=bf_info,
                        grasp6d=grasp6d, pre6d=pre6d,
                        approach_mode=approach_mode, measure_mode=measure_mode,
                        best_reach_m=best_reach_m, plane_fit=plane_fit,
                        plane_corr=plane_corr,
                        reobserve_record=reobserve_record, grasp_cfg=grasp_cfg,
                        K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                        cfg=cfg))
                    _attach_ready_observation(
                        side_dir, stop_record, write_imgs=bool(args.log))

                def _remount_free_j1() -> None:
                    """Re-mount the J1 TeachLock after a ready-position abort
                    or a post-retreat reject — same remount the post-grasp
                    path performs (callers only reach this at ready)."""
                    nonlocal j1_teach_session, q_ready_orig, j1_soft_start_t
                    nonlocal j1_soft_active
                    if not need_ready:
                        j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                            controller, grasp_driver, grasp_cfg, log=print
                        )
                        j1_soft_active = True

                def _run_side_prompt(_lines) -> str:
                    """side_confirm_prompt invocation shared by the
                    ready-position and post-observe confirms — same stdin
                    poll / e-stop check / OpenCV hint-render seams."""
                    def _side_render(msg: str) -> None:
                        try:
                            if last_display is not None:
                                _disp = last_display.copy()
                                cv2.putText(_disp, msg, (10, 90),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                            (0, 0, 255), 2)
                                _show_scaled(_disp)   # keep display_scale —
                                # full-res imshow jumped the window to 1280x720
                        except Exception:
                            pass

                    return side_confirm_prompt(
                        _lines,
                        line_poll=_side_stdin_poll,
                        estop_check=_estop_check,
                        render=_side_render,
                        log=print)

                tabletop_rpy: Optional[tuple[float, float, float]] = None
                bf_info: Optional[dict[str, Any]] = None
                _side_skip_confirm = False
                ik_check = None
                q_seed = None

                # 2026-11-23 Phase-3B T3: pin the READY-frame observation
                # before side_preplan's reobserve (or the legacy reobserve
                # below) can overwrite snap_color/snap_depth/T_cam2base/best
                # — the offline gate audit needs the single-frame ready data
                # on disk. ready_q_deg is the measured joints at ready; any
                # unavailability stays None instead of fabricating a pose.
                ready_snap_color = snap_color
                ready_snap_depth = snap_depth
                ready_T_cam2base = (
                    np.asarray(T_cam2base, dtype=np.float64).copy()
                    if T_cam2base is not None else None)
                ready_best = best
                ready_top_xyz_m: Optional[list[float]] = None
                ready_table_z_m: Optional[float] = None
                ready_variant_key: Optional[str] = None
                ready_overwritten = False
                ready_q_deg: Optional[list[float]] = None
                if (not args.dry_run and controller is not None
                        and getattr(controller, "_running", False)):
                    try:
                        _q_ready = _read_arm_joint_positions(controller)
                        if _q_ready is not None and len(_q_ready) > 0:
                            ready_q_deg = [
                                float(math.degrees(float(v)))
                                for v in np.asarray(
                                    _q_ready, dtype=np.float64).reshape(-1)
                            ]
                    except Exception:
                        ready_q_deg = None

                def _attach_ready_observation(
                    out_dir: Path, record_dict: dict[str, Any], *,
                    write_imgs: bool,
                ) -> None:
                    """Phase-3B T3: persist the PRE-reobserve ready-frame
                    observation (images + plan metadata) so the offline audit
                    can replay "ready single frame" against the post-reobserve
                    baseline. No-op while the ready snapshot is still the one
                    on disk (reobserve never overwrote it)."""
                    if not ready_overwritten:
                        return
                    _rb = ready_best
                    record_dict["ready_observation"] = {
                        "T_cam2base": ready_T_cam2base,
                        "q_deg": ready_q_deg,
                        "class_name": getattr(_rb, "class_name", None),
                        "conf": getattr(_rb, "conf", None),
                        "center_px": getattr(_rb, "center_px", None),
                        "angle_deg": getattr(_rb, "angle_deg", None),
                        "jaw_width_m": getattr(_rb, "jaw_width_m", None),
                        "object_length_m": getattr(_rb, "object_length_m", None),
                        "position_cam_m": getattr(_rb, "position", None),
                        "object_top_xyz_m": ready_top_xyz_m,
                        "z_floor_table_m": ready_table_z_m,
                        "preplan_variant_key": ready_variant_key,
                    }
                    if not write_imgs:
                        return
                    _written: list[str] = []

                    def _put(_name: str, _img: Any) -> None:
                        try:
                            if (_img is not None
                                    and cv2.imwrite(str(out_dir / _name), _img)):
                                _written.append(_name)
                        except Exception:
                            pass

                    _put("ready_color.png", ready_snap_color)
                    _put("ready_depth_mm.png", ready_snap_depth)
                    _rm = getattr(_rb, "mask", None)
                    _put("ready_mask.png",
                         None if _rm is None
                         else (_rm > 0).astype(np.uint8) * 255)
                    _sink = record_dict.setdefault(
                        "artifacts", {}).setdefault("images", [])
                    for _n in _written:
                        if _n not in _sink:
                            _sink.append(_n)
                    # --side: artifacts.images materialises later from the
                    # shared side_images list (_side_record_from_stop) —
                    # mirror the names there so they survive the rebuild.
                    for _n in _written:
                        if _n not in side_images:
                            side_images.append(_n)

                if (side_preplan
                        and side_reobs_cfg["side_mode"] == "j1_aim_direct"):
                    # ===== Phase-4 (20261123-05 Rev.1) 五步直飞状态机 =====
                    # Step 1 — 高空 J1 单轴对准（J2..J6 锁死在 Ready）：
                    # j1_needed_rad = -atan2(y, x)（RS 底座 J1 朝 -Z），限位
                    # 钳到 [j1_lo+margin, j1_hi-margin]；
                    # |Δ|<j1_aim_min_delta_deg 零运动免重拍。
                    obj_est0 = (T_cam2base[:3, :3]
                                @ np.asarray(best.position, dtype=np.float64)
                                + T_cam2base[:3, 3])
                    _ik_margin = math.radians(float(att_cfg.ik_margin_deg))
                    _q1_lo = float(j1_limits[0]) + float(j1_margin_rad)
                    _q1_hi = float(j1_limits[1]) - float(j1_margin_rad)
                    q1_aim = float(np.clip(
                        j1_needed_rad(
                            (float(obj_est0[0]), float(obj_est0[1]))),
                        _q1_lo, _q1_hi))
                    _estop_ctx("G: j1-aim")
                    j1_aim_rec: dict[str, Any] = {
                        "moved": False, "dq_deg": 0.0,
                        "q1_goal_deg": math.degrees(q1_aim),
                        "reason": "unrun"}
                    try:
                        j1_aim_rec = _j1_aim_at_ready(
                            controller, grasp_driver, q1_aim, j1lead_cfg,
                            min_delta_deg=float(
                                side_reobs_cfg["j1_aim_min_delta_deg"]),
                            settle_s=float(
                                side_reobs_cfg["j1_aim_settle_s"]),
                            max_joint_jerk=get_max_joint_jerk(cfg))
                    except EStopAbort:
                        need_ready = not _estop_recover(
                            estop, controller, cam,
                            window_name, display_scale)
                        frozen = False
                        last_display = None
                        _estop_ctx("idle (live view)")
                        continue
                    _estop_ctx("idle (live view)")

                    # Step 1-b — 硬顺序锁：臂只要转过，第一时间把 ready 基准
                    # 刷到新 J1（即便随后重拍/选型失败，臂也已站在新构型
                    # 上），排空 2 帧驱动缓存后再采正视新帧。
                    if j1_aim_rec.get("moved"):
                        _new_j1_deg = float(
                            j1_aim_rec.get("q1_after_deg")
                            or j1_aim_rec.get("q1_goal_deg") or 0.0)
                        try:
                            _orig = q_ready_orig
                            if _orig is None:
                                _orig = _read_arm_joint_positions(
                                    controller)
                            ready_override_data = _update_ready_cfg_for_j1(
                                float(controller._q_target[0]),
                                (_orig if _orig is not None
                                 else controller._q_target),
                                grasp_driver._model,
                                int(getattr(controller, "_n", 6)),
                                ready_cfg, log=print)
                            print(f"[Side][J1-Aim] 已在 J1={_new_j1_deg:+.1f}°"
                                  " 刷新 ready 基准")
                        except Exception as exc:
                            print(f"[Side][J1-Aim][WARN] ready_cfg "
                                  f"更新失败（{exc}）")
                        # 排空 4 帧驱动缓存（2026-11-26：配合 0.12s settle 共 ~0.29s，彻底排净 Orbbec SW_MODE ~200-250ms 旧帧）再正式重拍
                        for _ in range(4):
                            cam.get_frame()
                        _c_aim, _d_aim = cam.get_frame()
                        _aim_best = None
                        _aim_results = None
                        _aim_grasps = None
                        _T_aim = None
                        _aim_reach = None
                        if _c_aim is not None and _d_aim is not None:
                            try:
                                _aim_results = model.predict(
                                    _c_aim, verbose=False,
                                    device=yolo_opts.get(
                                        "device", "cpu"),
                                    conf=float(
                                        yolo_opts.get("conf", 0.25)),
                                    iou=float(
                                        yolo_opts.get("iou", 0.45)))
                                _aim_grasps = estimate_grasps(
                                    _aim_results, _d_aim, K,
                                    depth_quantile=depth_quantile)
                                _T_aim = (
                                    _cam_to_base(
                                        T_hand_eye, grasp_driver, cfg)
                                    if T_hand_eye is not None else None)
                                _aim_best, _aim_reach, _ = \
                                    select_grasp_within_reach(
                                        _aim_grasps, _T_aim, max_reach,
                                        j1_limits=j1_limits,
                                        j1_margin_rad=j1_margin_rad)
                            except Exception as exc:
                                print(f"[Side][J1-Aim][WARN] 重拍重检测"
                                      f"异常（{exc}）")
                                _aim_best = None
                        if _aim_best is None:
                            print(f"[Side][WARN] J1-Aim 重拍未检出目标，在"
                                  f"已刷新的新 ready 位 "
                                  f"(J1={_new_j1_deg:+.1f}°) "
                                  "原地重挂 Free-J1")
                            reobserve_record = {
                                "used": False, "mode": "j1_aim_direct",
                                "moved_to_observe": False,
                                "j1_aim": j1_aim_rec,
                                "reason": "resnap_lost"}
                            _remount_free_j1()
                            continue
                        ready_overwritten = True   # 转腰前原帧自动保留
                        best = _aim_best
                        best_reach_m = _aim_reach
                        snap_color = _c_aim
                        snap_depth = _d_aim
                        snap_grasps = _aim_grasps
                        T_cam2base = _T_aim
                        last_results = _aim_results
                        last_grasps = _aim_grasps
                        _print_best_grasp(best)
                        snap_display = _render_display(
                            snap_color, snap_grasps, best, "J1-AIM",
                            T_cam2base=T_cam2base, j1_limits=j1_limits,
                            j1_margin_rad=j1_margin_rad)
                        last_display = snap_display
                        _show_scaled(snap_display)
                        if grasp_cfg.get("plane_correction"):
                            T_cam2base, plane_fit, plane_corr = \
                                _fit_plane_and_correct(
                                    snap_depth, K, T_cam2base, snap_grasps,
                                    table_z_m, grasp_cfg)
                            table_plane = (
                                plane_fit
                                if (plane_fit is not None
                                    and not plane_corr["applied"])
                                else None)
                        print(f"[Side][J1-Aim] J1 转 "
                              f"{float(j1_aim_rec.get('dq_deg') or 0.0):+.1f}"
                              "° -> 正对重拍成功")

                    reobserve_record = {
                        "used": bool(j1_aim_rec.get("moved")),
                        "mode": "j1_aim_direct",
                        "moved_to_observe": False,
                        "j1_aim": j1_aim_rec,
                    }

                    # Step 2 — 以当前实测 q_aim 作唯一种子跑全池选型（与
                    # Step 3 真实起点 100% 同源），原地弹人工确认；无解
                    # /放弃 = 0 下探直接在已刷新的 ready 位重挂 Free-J1。
                    # 2026-11-26: 在全池选型前异步预开爪（与 ~1.7s 选型并行），
                    # 消除首把在直飞前干等 ~1.93s 开爪。
                    if grasp_driver is not None and not args.dry_run:
                        try:
                            grasp_driver.open_gripper(
                                distance_m=float(FULL_OPEN_M), wait=False)
                        except TypeError:
                            pass
                        except Exception as exc:
                            print(f"[Gripper][WARN] 预开爪跳过（{exc}），将在 pregrasp 前同步开爪")
                    ik_check, q_seed = _ik_chain_for_plan(
                        controller, ready_cfg,
                        min_joint_margin_rad=_ik_margin)
                    print("[Side][J1-Aim] 全池选型（种子=q_aim 实测构型）…")
                    grasp6d, pre6d, bf_info = _run_attitude_select(
                        best, snap_depth, T_cam2base, table_plane,
                        ik_check, q_seed)
                    if bf_info:
                        _rdy_top = bf_info.get("object_top_xyz_m")
                        if (ready_top_xyz_m is None
                                and _rdy_top is not None):
                            ready_top_xyz_m = [float(v) for v in _rdy_top]
                        _rdy_tz = bf_info.get("z_floor_table_m")
                        if (ready_table_z_m is None
                                and _rdy_tz is not None):
                            ready_table_z_m = float(_rdy_tz)
                        if ready_variant_key is None:
                            ready_variant_key = (
                                bf_info.get("attitude_select") or {}
                            ).get("variant_key")
                    if grasp6d is None:
                        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
                        _side_write_rejected(
                            bf_info=bf_info, best=best, cfg=cfg,
                            grasp_cfg=grasp_cfg, K=K,
                            T_hand_eye=T_hand_eye,
                            T_cam2base=T_cam2base,
                            approach_mode=approach_mode,
                            measure_mode=measure_mode,
                            best_reach_m=best_reach_m,
                            plane_fit=plane_fit,
                            plane_corr=plane_corr,
                            reobserve_record=reobserve_record,
                            snap_color=snap_color, snap_depth=snap_depth,
                            snap_display=snap_display, args_log=args.log)
                        _remount_free_j1()
                        continue
                    _pre_asel = bf_info.get("attitude_select") or {}
                    _side_info_pre = (_pre_asel.get("side") or {})
                    _side_decision = "skipped"
                    if _side_info_pre.get("confirm_required"):
                        if bool(getattr(att_cfg, "side_confirm", True)):
                            _lines = _side_confirm_lines(
                                _pre_asel, _side_info_pre, grasp6d)
                            try:
                                _side_decision = _run_side_prompt(_lines)
                            except EStopAbort:
                                _side_begin_record()
                                side_record = _side_record_from_stop(
                                    stop_record, bf_info, best, "estop",
                                    side_images, servo_dir_rel)
                                side_record["execution"] = _side_exec_dict(
                                    "estop")
                                try:
                                    _write_stop_info(side_record, side_dir)
                                except Exception as exc:
                                    print(f"[Side][WARN] info.json "
                                          f"写入失败: {exc}")
                                need_ready = not _estop_recover(
                                    estop, controller, cam,
                                    window_name, display_scale)
                                frozen = False
                                last_display = None
                                _estop_ctx("idle (live view)")
                                continue
                        else:
                            _side_decision = "yaml-disabled"
                    if _side_decision == "abort":
                        _side_begin_record()
                        side_record = _side_record_from_stop(
                            stop_record, bf_info, best, "abort",
                            side_images, servo_dir_rel)
                        side_record["execution"] = _side_exec_dict("abort")
                        try:
                            _write_stop_info(side_record, side_dir)
                        except Exception as exc:
                            print(f"[Side][WARN] info.json 写入失败: {exc}")
                        print("[Side] 操作员在新 ready 位放弃本次横向抓取"
                              "（0 下探，原地重挂 Free-J1）")
                        _remount_free_j1()
                        continue
                    # 原地已确认（或无确认要求/确认关闭）——免二次确认。
                    _side_skip_confirm = True
                    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
                    _asel = _pre_asel
                    print(
                        f"[G] attitude_select: family={_asel.get('family')} "
                        f"source={_asel.get('source')} "
                        f"tilt={_asel.get('tilt_deg')} "
                        f"score={_asel.get('score')}"
                    )
                    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
                elif side_preplan:
                    # ===== --side ready 位预规划四步状态机 =====
                    # Step 1 — ready 位全池预规划（机械臂全程不动）。以纯径向
                    # observe 位姿估算 q_obs_est 做选型种子（离线回放 6 组真机
                    # 数据与 observe 实测选型一致率 6/6）。
                    obj_est = (T_cam2base[:3, :3]
                               @ np.asarray(best.position, dtype=np.float64)
                               + T_cam2base[:3, 3])
                    _ik_margin = math.radians(float(att_cfg.ik_margin_deg))
                    ik_check, q_seed = _ik_chain_for_plan(
                        controller, ready_cfg, min_joint_margin_rad=_ik_margin)
                    # T5: the ready-seated candidate ranking seeds from the
                    # observe pose — scale the tilt by reach so a short
                    # reach no longer estimates a squint pose that cannot
                    # exist (winner family unknown yet -> distance only).
                    _obs_tilt_est = _effective_side_observe_tilt(
                        _side_obs_tilt, float(best_reach_m or 0.0),
                        winner_family=None)
                    _obs_dist = (
                        float(reobs.get("side_cam_dist_m")
                              or reobs.get("cam_dist_m", 0.27))
                        if (_obs_tilt_est or 0.0) > 0.0
                        else float(reobs.get("cam_dist_m", 0.27)))
                    obs6d_est = (
                        side_observe_pose_for(
                            obj_est, _obs_dist, T_hand_eye,
                            tilt_from_vertical_deg=float(_obs_tilt_est))
                        if (_obs_tilt_est or 0.0) > 0.0
                        else observe_pose_for(obj_est, _obs_dist, T_hand_eye))
                    q_preplan_seed = q_seed
                    if obs6d_est is not None and ik_check is not None:
                        _q_obs_est = ik_check(
                            pose6d_to_mat4(*obs6d_est), q_seed)
                        if _q_obs_est is not None:
                            q_preplan_seed = _q_obs_est
                    print("[Side] ready 位预规划：全池校验中（机械臂不动）…")
                    grasp6d, pre6d, bf_info = _run_attitude_select(
                        best, snap_depth, T_cam2base, table_plane,
                        ik_check, q_preplan_seed)
                    # Phase-3B T3: the ready-frame plan metadata dies with the
                    # _reobserve + post-observe refine below — capture it NOW.
                    if bf_info:
                        _rdy_top = bf_info.get("object_top_xyz_m")
                        ready_top_xyz_m = (
                            None if _rdy_top is None
                            else [float(v) for v in _rdy_top])
                        _rdy_tz = bf_info.get("z_floor_table_m")
                        ready_table_z_m = (
                            None if _rdy_tz is None else float(_rdy_tz))
                        ready_variant_key = (
                            bf_info.get("attitude_select") or {}
                        ).get("variant_key")
                    if grasp6d is None:
                        # 近端无解——臂从未离开 ready，直接落盘拒绝记录并 continue
                        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
                        _side_write_rejected(
                            bf_info=bf_info, best=best, cfg=cfg,
                            grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye,
                            T_cam2base=T_cam2base,
                            approach_mode=approach_mode,
                            measure_mode=measure_mode,
                            best_reach_m=best_reach_m, plane_fit=plane_fit,
                            plane_corr=plane_corr,
                            reobserve_record=None,
                            snap_color=snap_color, snap_depth=snap_depth,
                            snap_display=snap_display, args_log=args.log)
                        _remount_free_j1()
                        continue
                    _pre_asel = bf_info.get("attitude_select") or {}
                    _pre_vkey = _pre_asel.get("variant_key")
                    _q_grasp_pre = _pre_asel.get("q_grasp_deg") or None
                    _prefer_keys = _extract_prefer_keys(bf_info, limit=3)
                    _psi_plan = _psi_from_grasp6d(grasp6d)
                    _psi_txt = (f" 进刀方位 {math.degrees(_psi_plan):+.1f}°"
                                if _psi_plan is not None else "")
                    print(f"[Side] ready 预规划胜出 {_pre_vkey}{_psi_txt}，"
                          "待确认后再移动")

                    # Step 2 — ready 位原地人工确认（机械臂不动；放弃=0 运动）
                    _side_info_pre = (_pre_asel.get("side") or {})
                    _side_decision = "skipped"
                    if _side_info_pre.get("confirm_required"):
                        if bool(getattr(att_cfg, "side_confirm", True)):
                            _lines = _side_confirm_lines(
                                _pre_asel, _side_info_pre, grasp6d)
                            try:
                                _side_decision = _run_side_prompt(_lines)
                            except EStopAbort:
                                _side_begin_record()
                                side_record = _side_record_from_stop(
                                    stop_record, bf_info, best, "estop",
                                    side_images, servo_dir_rel)
                                side_record["execution"] = _side_exec_dict("estop")
                                try:
                                    _write_stop_info(side_record, side_dir)
                                except Exception as exc:
                                    print(f"[Side][WARN] info.json 写入失败: {exc}")
                                need_ready = not _estop_recover(
                                    estop, controller, cam,
                                    window_name, display_scale)
                                frozen = False
                                last_display = None
                                _estop_ctx("idle (live view)")
                                continue
                        else:
                            _side_decision = "yaml-disabled"
                    if _side_decision == "abort":
                        _side_begin_record()
                        side_record = _side_record_from_stop(
                            stop_record, bf_info, best, "abort",
                            side_images, servo_dir_rel)
                        side_record["execution"] = _side_exec_dict("abort")
                        try:
                            _write_stop_info(side_record, side_dir)
                        except Exception as exc:
                            print(f"[Side][WARN] info.json 写入失败: {exc}")
                        print("[Side] 操作员在 ready 位放弃本次横向抓取"
                              "（机械臂未移动）")
                        _remount_free_j1()
                        continue
                    _pre_confirmed = (_side_decision == "confirm")

                    # Step 3 — 朝进刀方位偏转的斜视 observe（关节 PTP）+ Top-3
                    # 短名单精修（~30-50 ms，免二次确认；近距漏检则沿用首帧）。
                    _estop_ctx("G: re-observe move")
                    try:
                        # 2026-11-26: ready->observe 飞行同时异步预开爪，消除首把在
                        # observe 到位后干等 ~1.93 s 开爪的停顿（_execute_grasp 仍做
                        # wait=True 到位校验）。
                        if grasp_driver is not None and not args.dry_run:
                            try:
                                _pre_open_m = float(plan_jaw_opening(
                                    float(getattr(best, "jaw_width_m", 0.0) or 0.0),
                                    startup_retry_cfg.jaw_margin_m,
                                    startup_retry_cfg.min_open_m,
                                    FULL_OPEN_M,
                                )[0])
                                grasp_driver.open_gripper(
                                    distance_m=_pre_open_m, wait=False)
                            except TypeError:
                                pass
                            except Exception as exc:
                                print(f"[Gripper][WARN] 预开爪跳过（{exc}），将在 pregrasp 前同步开爪")
                        reobserve_record = _reobserve(
                            controller, cam, model, grasp_driver, yolo_opts, K,
                            depth_quantile, obj_est, best.class_name,
                            T_hand_eye, cfg, reobs,
                            j1lead=j1lead_cfg if not args.stop else None,
                            # T5: the winning family is known now — a top
                            # winner (or short reach) observes straight down.
                            side_observe_tilt_deg=_effective_side_observe_tilt(
                                _side_obs_tilt, float(best_reach_m or 0.0),
                                winner_family=_pre_asel.get("family")),
                            side_observe_azimuth_rad=_psi_plan,
                            side_observe_azimuth_blend=float(
                                reobs.get("side_observe_azimuth_blend", 0.5)),
                            observe_joint_ptp=True,
                            max_joint_vel=get_max_joint_vel(cfg),
                            max_joint_jerk=get_max_joint_jerk(cfg))
                    except EStopAbort:
                        need_ready = not _estop_recover(
                            estop, controller, cam, window_name, display_scale)
                        frozen = False
                        last_display = None
                        _estop_ctx("idle (live view)")
                        continue
                    if reobserve_record["used"]:
                        ready_overwritten = True   # Phase-3B T3: ready 帧被覆盖
                        best = reobserve_record["best"]
                        snap_color = reobserve_record["color"]
                        snap_depth = reobserve_record["depth"]
                        snap_grasps = reobserve_record["grasps"]
                        T_cam2base = reobserve_record["T_cam2base"]
                        _print_best_grasp(best)
                        snap_display = _render_display(
                            snap_color, snap_grasps, best, "OBSERVE",
                            T_cam2base=T_cam2base, j1_limits=j1_limits,
                            j1_margin_rad=j1_margin_rad,
                        )
                        last_display = snap_display
                        _show_scaled(snap_display)   # T4: OBSERVE still-frame
                        last_results = reobserve_record["results"]
                        last_grasps = snap_grasps
                        if grasp_cfg.get("plane_correction"):
                            T_cam2base, plane_fit, plane_corr = _fit_plane_and_correct(
                                snap_depth, K, T_cam2base, snap_grasps,
                                table_z_m, grasp_cfg)
                            table_plane = plane_fit if (plane_fit is not None and not plane_corr["applied"]) else None
                        # 观察位实测种子重验：只跑预选 Top-3 短名单（侧门禁
                        # 不变），全挂自动回退全池。
                        ik_check, q_seed = _ik_chain_for_plan(
                            controller, ready_cfg,
                            min_joint_margin_rad=_ik_margin)
                        grasp6d, pre6d, bf_info = _run_attitude_select(
                            best, snap_depth, T_cam2base, table_plane,
                            ik_check, q_seed, prefer_keys=_prefer_keys)
                        _post_asel = bf_info.get("attitude_select") or {}
                        _post_asel["preplan_at_ready"] = {
                            "variant_key": _pre_vkey,
                            "psi_deg": (None if _psi_plan is None
                                        else round(math.degrees(_psi_plan), 1)),
                            "prefer_keys": list(_prefer_keys),
                        }
                        if not bf_info.get("attitude_select"):
                            bf_info["attitude_select"] = _post_asel
                    else:
                        print(f"[G] Reobserve failed ({reobserve_record.get('reason', '?')}); using first detection")
                        if reobserve_record.get("moved_to_observe"):
                            # 臂已在观察位——以实测种子重验预选候选的路径安全
                            ik_check, q_seed = _ik_chain_for_plan(
                                controller, ready_cfg,
                                min_joint_margin_rad=_ik_margin)
                            grasp6d, pre6d, bf_info = _run_attitude_select(
                                best, snap_depth, T_cam2base, table_plane,
                                ik_check, q_seed,
                                prefer_keys=([str(_pre_vkey)]
                                             if _pre_vkey else None))

                    # Step 4 — 精修判定；观察位无解/放弃不得滞留半空
                    if grasp6d is None:
                        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
                        _side_write_rejected(
                            bf_info=bf_info, best=best, cfg=cfg,
                            grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye,
                            T_cam2base=T_cam2base,
                            approach_mode=approach_mode,
                            measure_mode=measure_mode,
                            best_reach_m=best_reach_m, plane_fit=plane_fit,
                            plane_corr=plane_corr,
                            reobserve_record=reobserve_record,
                            snap_color=snap_color, snap_depth=snap_depth,
                            snap_display=snap_display, args_log=args.log)
                        if reobserve_record.get("moved_to_observe"):
                            print("[Side] 精修无解——退回 ready")
                            _trace_mark(grasp_driver, "return_ready")
                            _estop_ctx("side reject -> ready")
                            try:
                                _move_ready_g(
                                    controller, grasp_driver, ready_cfg,
                                    j1lead_cfg if not args.stop else None)
                            except EStopAbort:
                                need_ready = not _estop_recover(
                                    estop, controller, cam,
                                    window_name, display_scale)
                            _estop_ctx("idle (live view)")
                        _remount_free_j1()
                        continue
                    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
                    _asel = bf_info.get("attitude_select") or {}
                    print(
                        f"[G] attitude_select: family={_asel.get('family')} "
                        f"source={_asel.get('source')} tilt={_asel.get('tilt_deg')} "
                        f"score={_asel.get('score')}"
                    )
                    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
                    # 免二次确认：ready 位已确认且精修结果仍在同一 IK 分支
                    # （|Δq_grasp|<=25° 微调）或无需确认的候选——复用 confirm。
                    if _pre_confirmed:
                        _q_post = _asel.get("q_grasp_deg") or None
                        _dq = None
                        if (_q_grasp_pre is not None and _q_post is not None
                                and len(_q_post) == len(_q_grasp_pre)):
                            _dq = max(
                                abs(float(a) - float(b))
                                for a, b in zip(_q_post, _q_grasp_pre))
                        if _dq is None or _dq <= 25.0:
                            _side_skip_confirm = True
                        else:
                            print(f"[Side][WARN] observe 精修后关节分支变化 "
                                  f"{_dq:.1f}°>25°，请二次确认")
                else:
                    if reobs.get("enabled") and not args.dry_run and approach_mode != "camera_ray" \
                            and controller is not None:
                        obj_est = T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64) + T_cam2base[:3, 3]
                        _estop_ctx("G: re-observe move")
                        try:
                            reobserve_record = _reobserve(
                                controller, cam, model, grasp_driver, yolo_opts, K,
                                depth_quantile, obj_est, best.class_name, T_hand_eye, cfg, reobs,
                                j1lead=j1lead_cfg if not args.stop else None,
                                side_observe_tilt_deg=_side_obs_tilt,
                            )
                        except EStopAbort:
                            need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                            frozen = False
                            last_display = None
                            _estop_ctx("idle (live view)")
                            continue
                        if reobserve_record["used"]:
                            ready_overwritten = True   # Phase-3B T3
                            best = reobserve_record["best"]
                            snap_color = reobserve_record["color"]
                            snap_depth = reobserve_record["depth"]
                            snap_grasps = reobserve_record["grasps"]
                            T_cam2base = reobserve_record["T_cam2base"]
                            _print_best_grasp(best)
                            snap_display = _render_display(
                                snap_color, snap_grasps, best, "OBSERVE",
                                T_cam2base=T_cam2base, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                            )
                            last_display = snap_display
                            _show_scaled(snap_display)   # T4: OBSERVE still-frame
                            last_results = reobserve_record["results"]
                            last_grasps = snap_grasps
                            if grasp_cfg.get("plane_correction"):
                                T_cam2base, plane_fit, plane_corr = _fit_plane_and_correct(
                                    snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg
                                )
                                table_plane = plane_fit if (plane_fit is not None and not plane_corr["applied"]) else None
                        else:
                            print(f"[G] Reobserve failed ({reobserve_record.get('reason', '?')}); using first detection")

                    # G1 chain: seed = current measured joints (wherever the arm
                    # is now — ready or the re-observation pose), exactly like
                    # move_to_traj. Scored mode uses attitude_select.ik_margin_deg.
                    if approach_mode == "steepest":
                        _ik_margin = (
                            math.radians(float(att_cfg.ik_margin_deg))
                            if att_scored else math.radians(10.0)
                        )
                        ik_check, q_seed = _ik_chain_for_plan(
                            controller, ready_cfg, min_joint_margin_rad=_ik_margin)

                if approach_mode == "camera_ray" and measure_mode == "center_pixel":
                    grasp6d, pre6d = transform_grasp_pose_to_base(
                        best.position,
                        best.tcp_rotation,
                        T_cam2base,
                        pregrasp_offset_m,
                        insertion_depth_m=insertion_depth_m,
                    )
                elif att_scored and not side_preplan:
                    # attitude_select scored pool: steepest incumbent + taught
                    # templates + param_sweep, validated on the execution IK
                    # chain and ranked by the configured weights.
                    grasp6d, pre6d, bf_info = _run_attitude_select(
                        best, snap_depth, T_cam2base, table_plane,
                        ik_check, q_seed)
                    if grasp6d is None:
                        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
                        if side_env is not None and not args.stop and not args.dry_run:
                            _side_write_rejected(
                                bf_info=bf_info, best=best, cfg=cfg,
                                grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye,
                                T_cam2base=T_cam2base,
                                approach_mode=approach_mode,
                                measure_mode=measure_mode,
                                best_reach_m=best_reach_m, plane_fit=plane_fit,
                                plane_corr=plane_corr,
                                reobserve_record=reobserve_record,
                                snap_color=snap_color, snap_depth=snap_depth,
                                snap_display=snap_display, args_log=args.log)
                        # 半空滞留修复（2026-11-21）：已飞到观察位却无解时
                        # 必须先退回 ready 再挂 Free-J1——原实现直接 continue
                        # 把臂留在了 observe 位。
                        if (reobserve_record or {}).get("moved_to_observe"):
                            _trace_mark(grasp_driver, "return_ready")
                            _estop_ctx("side reject -> ready")
                            try:
                                _move_ready_g(
                                    controller, grasp_driver, ready_cfg,
                                    j1lead_cfg if not args.stop else None)
                            except EStopAbort:
                                need_ready = not _estop_recover(
                                    estop, controller, cam,
                                    window_name, display_scale)
                            _estop_ctx("idle (live view)")
                        _remount_free_j1()
                        continue
                    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
                    _asel = bf_info.get("attitude_select") or {}
                    print(
                        f"[G] attitude_select: family={_asel.get('family')} "
                        f"source={_asel.get('source')} tilt={_asel.get('tilt_deg')} "
                        f"score={_asel.get('score')}"
                    )
                    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
                elif att_scored:
                    pass   # side_preplan：选型与拒绝处理已在 ready 位四步完成
                else:
                    steepest_fallback = str(grasp_cfg.get("steepest_fallback", "camera_ray")).strip().lower()
                    grasp6d, pre6d, bf_info = build_base_frame_grasp(
                        best,
                        snap_depth,
                        K,
                        T_cam2base,
                        approach_mode=approach_mode,
                        measure_mode=measure_mode,
                        ready_pitch_rad=float(ready_cfg.get("pitch", 0.7)),
                        fixed_pitch_rad=grasp_cfg.get("fixed_pitch_rad"),
                        pregrasp_offset_m=pregrasp_offset_m,
                        insertion_depth_m=insertion_depth_m,
                        table_z_m=table_z_m,
                        min_base_z_m=float(grasp_cfg.get("min_base_z_m", -0.01)),
                        fingertip_clearance_m=float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
                        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
                        erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
                        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
                        ik_check=ik_check,
                        q_seed=q_seed,
                        steepest_max_tilt_deg=steepest_max_tilt,
                        steepest_step_deg=float(grasp_cfg.get("steepest_step_deg", 5.0)),
                        steepest_square_ratio=float(grasp_cfg.get("steepest_square_ratio", 1.3)),
                        steepest_max_open_m=float(grasp_cfg.get("steepest_max_open_m", 0.075)),
                        steepest_fallback=steepest_fallback,
                        fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                        # T2-A: floor clamp needs the finger half-thickness
                        # (ik_candidates key, same source FingerGeom uses).
                        finger_half_thickness_m=float(
                            (grasp_cfg.get("ik_candidates") or {})
                            .get("finger_half_thickness_m", 0.008)),
                        table_plane=table_plane,
                        max_reach_m=max_reach,
                        fallback_max_reach_m=fallback_max_reach,
                    )
                    if grasp6d is None:
                        # G1 reject: unreachable — never fall back to a rolled
                        # (uneven-fingertip) attitude. Report the measured
                        # distance plus both caps so the operator can tell
                        # "too far" apart from "tilt cap too low".
                        _tgt = bf_info.get("object_top_xyz_m") or (0.0, 0.0, 0.0)
                        _reach = math.hypot(float(_tgt[0]), float(_tgt[1]))
                        _msg = (
                            f"[G] {bf_info.get('rejected', 'no reachable attitude')} — "
                            f"目标距离 {_reach:.3f} m，max_reach_m={max_reach:.3f} m，"
                            f"steepest_max_tilt_deg={steepest_max_tilt:.0f}°"
                        )
                        if steepest_fallback == "camera_ray" and fallback_max_reach > 0.0 and _reach > fallback_max_reach:
                            _msg += f"；超出 camera_ray 回退范围（fallback_max_reach_m={fallback_max_reach:.3f} m），不回退"
                        print(_msg)
                        continue
                    if bf_info.get("fallback") == "camera_ray":
                        stop_record["steepest_fallback"] = {
                            "fallback": "camera_ray",
                            "reason": bf_info.get("fallback_reason") or bf_info.get("rejected"),
                        }
                        print("[G][WARN] steepest 无水平姿态可达，回退 camera_ray（两指可能不等高）")
                    elif approach_mode == "steepest":
                        print(f"[G] steepest: tilt={bf_info['tilt_deg']}deg dir={bf_info['tilt_dir']} open_axis={bf_info['open_axis']}")
                    # Base-frame path: keep its own yaw if the tabletop
                    # correction fires, so the fingers stay on the short axis.
                    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
                    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
                stop_hook = None
                if args.stop and not args.dry_run:
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    stop_dir = PROJECT_ROOT / "Log" / "stop" / f"{stamp}_{best.class_name.replace(' ', '_')}"
                    stop_dir.mkdir(parents=True, exist_ok=True)
                    if args.log:
                        cv2.imwrite(str(stop_dir / "snapshot.png"), snap_color)
                        cv2.imwrite(str(stop_dir / "depth_mm.png"), snap_depth)
                        cv2.imwrite(str(stop_dir / "annotated.jpg"), snap_display)
                        if best.mask is not None:
                            # Instance mask lets Log/stop/* replay the whole
                            # perception chain (incl. base-frame measure) offline.
                            cv2.imwrite(str(stop_dir / "mask.png"), (best.mask > 0).astype(np.uint8) * 255)
                    stop_record.update(_planning_fields(
                        stamp=stamp, best=best, bf_info=bf_info,
                        grasp6d=grasp6d, pre6d=pre6d,
                        approach_mode=approach_mode, measure_mode=measure_mode,
                        best_reach_m=best_reach_m, plane_fit=plane_fit,
                        plane_corr=plane_corr,
                        reobserve_record=reobserve_record, grasp_cfg=grasp_cfg,
                        K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                        cfg=cfg))
                    # Phase-3B T3: reobserve overwrote the ready frame —
                    # persist it (ready_*.png + ready_observation metadata)
                    # so the direct-gate audit can replay it offline.
                    _attach_ready_observation(
                        stop_dir, stop_record, write_imgs=not args.dry_run)

                    def stop_hook(g6d, p6d, _dir=stop_dir, _rec=stop_record):
                        ctx = None
                        if args.teach:
                            from reBotArm_control_py.actuator import load_gravity_compensation_config

                            if plane_fit is not None and not (plane_corr or {}).get("applied"):
                                # §2: fingertip floor prefers the measured plane
                                _pf = plane_fit
                                table_z_fn = lambda x, y: plane_height_at(_pf, x, y)
                            else:
                                table_z_fn = lambda x, y: table_z_m
                            ctx = {
                                "kin": TeachKinematics.for_arm(grasp_driver._model, controller._n),
                                "params": load_gravity_compensation_config("velocity_lock"),
                                "mask": teach_mask,
                                "joint_names": tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
                                "joint_lo": grasp_driver._model.lowerPositionLimit[: controller._n],
                                "joint_hi": grasp_driver._model.upperPositionLimit[: controller._n],
                                "fingertip_beyond_tcp_m": float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                                "jaw_half_span_m": float(grasp_cfg.get("finger_half_span_m", 0.0)),
                                "table_z_fn": table_z_fn,
                                "timeout_s": 120.0,
                                "best": best,
                                "snap_depth": snap_depth,
                                "K": K,
                                "T_cam2base": T_cam2base,
                                "grasp_cfg": grasp_cfg,
                                "ready_cfg": ready_cfg,
                                "pregrasp_offset_m": pregrasp_offset_m,
                                "insertion_depth_m": insertion_depth_m,
                                "table_z_m": table_z_m,
                                "table_plane": table_plane,
                                # vision close-grasp (Q key) inputs
                                "model": model,
                                "yolo_opts": yolo_opts,
                                "depth_quantile": depth_quantile,
                                "T_hand_eye": T_hand_eye,
                                "cfg": cfg,
                                "class_name": best.class_name,
                            }
                        return _stop_inspection(
                            cam, controller, grasp_driver, window_name, display_scale,
                            _rec, _dir, g6d, p6d, teach_ctx=ctx,
                        )
                elif side_env is not None and not args.dry_run:
                    # --side ordinary grasp: same Log/stop/<stamp>_<class>/
                    # session dir + stop_record schema as --stop, plus the
                    # --log planning images. The unified info.json is
                    # written again right before the human confirm (and
                    # finalized after execution) so abort/estop/crash all
                    # leave a coherent record.
                    _side_begin_record()

                # Wrist visual servo (replaces G3 pregrasp_adjust when enabled).
                pregrasp_adjust_hook = None
                pre_close_check = None
                retry_runner = None
                obj_top_xyz = None if bf_info is None else bf_info.get("object_top_xyz_m")
                eff_table_z_m = (
                    float(bf_info["z_floor_table_m"])
                    if (bf_info is not None and "z_floor_table_m" in bf_info)
                    else float(table_z_m)
                )
                obj_top_z = (
                    float(obj_top_xyz[2])
                    if obj_top_xyz is not None
                    else (
                        float(bf_info["object_top_xyz_m"][2])
                        if (bf_info and "object_top_xyz_m" in bf_info)
                        else None
                    )
                )
                calc_grasp_z = (
                    float(bf_info["calculated_grasp_z_m"])
                    if (bf_info and "calculated_grasp_z_m" in bf_info)
                    else float(grasp6d[2])
                )
                is_z_clamped = bool(bf_info["z_clamped"]) if (bf_info and "z_clamped" in bf_info) else False
                tip_beyond_m = float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0))
                p_best = T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64) + T_cam2base[:3, 3]
                obj_az_rad = math.atan2(p_best[1], p_best[0])
                obj_az_deg = float(math.degrees(obj_az_rad))
                j1_req_deg = float(math.degrees(j1_needed_rad((p_best[0], p_best[1]))))
                j1_mar_deg = float(math.degrees(j1_reach_margin_rad((p_best[0], p_best[1]), j1_limits[0], j1_limits[1])))
                q_arm_meas = _read_arm_joint_positions(controller)
                cur_j1_rad = float(q_arm_meas[0]) if (q_arm_meas is not None and len(q_arm_meas) > 0) else None
                cur_j1_deg = float(math.degrees(cur_j1_rad)) if cur_j1_rad is not None else None
                ro_j1_deg = float(ready_override_data["j1_deg"]) if ready_override_data else None

                stop_record.update(
                    object_top_z_m=obj_top_z,
                    calculated_grasp_z_m=calc_grasp_z,
                    z_clamped=is_z_clamped,
                    fingertip_beyond_tcp_m=tip_beyond_m,
                    obj_azimuth_deg=obj_az_deg,
                    j1_needed_deg=j1_req_deg,
                    j1_margin_deg=j1_mar_deg,
                    current_j1_deg=cur_j1_deg,
                    current_j1_rad=cur_j1_rad,
                    ready_override_j1_deg=ro_j1_deg,
                )
                if ready_override_data is not None:
                    stop_record["ready_override"] = ready_override_data
                try:
                    vs_cfg = parse_servo_config(grasp_cfg.get("visual_servo"))
                except ServoConfigError as exc:
                    print(f"[Servo][ERROR] {exc}；回退非伺服流程")
                    vs_cfg = ServoConfig()
                retry_cfg = parse_retry_config(grasp_cfg.get("retry"), vs_cfg)
                # attitude_select non-top family: servo / wrap / retry tilt
                # compensation were designed for vertical attitudes — skip them
                # (one G2 reobserve is the only extra observation) unless the
                # operator opts in via attitude_select.servo_non_top.
                _att_sel = (bf_info or {}).get("attitude_select") or {}
                att_family = str(_att_sel.get("family") or "top")
                att_non_top = bool(att_scored and not servo_allowed(att_cfg, att_family))
                # 2026-11-23 Phase-4 (j1_aim_direct): non-top winners under
                # the direct chain get the 90 mm full-open jaw (finger_gap
                # u_mid anchor) + deterministic landing backoff + the
                # TARGET_LOST retreat. Top/legacy keep every bit.
                _direct_non_top = bool(
                    side_preplan and att_non_top
                    and side_reobs_cfg["side_mode"] == "j1_aim_direct")
                # S6 oneshot: for non-top families mount ONLY the single-frame
                # measure hook — the arm stays frozen, the returned offset is
                # applied to grasp6d. The vertical pixel wrap check and the
                # tilt-comp retry stay top-only (finger_gap_px is meaningless
                # under a lateral wrist flip).
                # 2026-11-22 --side S6 task book P4: decoupled from the
                # top-level mode — a configured "iterative" must NOT switch
                # the --side S6 off; eff_vs_cfg forces oneshot for non-top.
                run_s6_servo = bool(
                    vs_cfg.enabled
                    and (not att_non_top or vs_cfg.oneshot_non_top))
                run_top_wrap_retry = bool(vs_cfg.enabled and not att_non_top)
                # S6 姿态族解耦：2D 平面修正（tool-y 横向 + 实时桌面 Z）只
                # 挂非 top 且显式开启 oneshot_non_top 的 side/oblique；
                # top / 未开 oneshot_non_top 一律原样，绝不把 plane_2d
                # 语义泄漏到竖直抓。align_move（pregrasp 物理对正）只随
                # plane_2d 一起为非 top 开启，--stop 静拍模式禁用。
                eff_vs_cfg = (
                    dataclasses.replace(
                        vs_cfg,
                        mode="oneshot",
                        oneshot_plane_2d=bool(vs_cfg.oneshot_plane_2d),
                        oneshot_align_move=bool(
                            vs_cfg.oneshot_align_move and not args.stop),
                        oneshot_retreat_on_target_lost=bool(
                            _direct_non_top),
                    )
                    if (att_non_top and vs_cfg.oneshot_non_top)
                    else dataclasses.replace(
                        vs_cfg,
                        oneshot_plane_2d=False,
                        oneshot_align_move=False,
                        oneshot_retreat_on_target_lost=False,
                    )
                )
                # B4 servo_state 提前初始化：即使 run_s6_servo 为 False
                # （servo 未启用 / 非 top 未开 oneshot_non_top），retry 与
                # 日志闭包也能安全引用；result 保持 None 即"无伺服结果"。
                servo_state: dict[str, Any] = {"result": None, "dz_tilt": 0.0}
                # 2026-11-22 --side S6 task book T3/T4: the planned jaw
                # opening is computed ONCE — it feeds both the
                # finger_gap_px full-open gate (jaw_is_full_open below) and
                # the _execute_grasp jaw_open_m kwarg further down.
                _planned_jaw_open_m = float(plan_jaw_opening(
                    float(getattr(best, "jaw_width_m", 0.0) or 0.0),
                    retry_cfg.jaw_margin_m,
                    retry_cfg.min_open_m,
                    FULL_OPEN_M,
                )[0])
                if _direct_non_top:
                    # Phase-4 T3: the direct chain forces the 90 mm full-open
                    # jaw — max single-side clearance and it activates the
                    # u_mid=673.50 px finger-gap midline anchor.
                    _planned_jaw_open_m = float(FULL_OPEN_M)

                # 2026-11-23 Phase-4 T3 (j1_aim_direct Step 3): the safe
                # landing back-off d_land — widened front-face clearance for
                # the direct high-Ready drop, probed reachably down to
                # d_cand; extra_backoff_m = d_land - d_cand is the SAME
                # scalar S6 later merges into its align move (tool_x lock
                # stays 0 on grasp6d). Zero on every legacy/non-direct run.
                _direct_land_extra_m = 0.0
                _direct_d_land_m = 0.0
                if _direct_non_top:
                    try:
                        _rect = (bf_info or {}).get("top_rect_m")
                        if (_rect and float(_rect[0]) > 0.0
                                and float(_rect[1]) > 0.0):
                            _jw_dim = float(min(_rect))
                            _ol_dim = float(max(_rect))
                        else:
                            _jw_dim = float(
                                getattr(best, "jaw_width_m", 0.0) or 0.0)
                            _ol_dim = float(
                                getattr(best, "object_length_m", 0.0) or 0.0)
                        _blk_h = None
                        _obj_top = (bf_info or {}).get("object_top_xyz_m")
                        _tz_fl = (bf_info or {}).get(
                            "z_floor_table_m", table_z_m)
                        if _obj_top is not None:
                            _blk_h = float(_obj_top[2]) - float(_tz_fl)
                        _d_cand = float(
                            _att_sel.get("pregrasp_offset_used_m")
                            or pregrasp_offset_m)
                        _T_g_dir = pose6d_to_mat4(*grasp6d)
                        _planner_dir = _exit_clearance_planner(
                            controller, cfg)

                        def _direct_reachable(d_m: float) -> bool:
                            if ik_check is None or q_seed is None:
                                return False
                            _Tp = _T_g_dir.copy()
                            _Tp[:3, 3] = (
                                _T_g_dir[:3, 3]
                                - _T_g_dir[:3, 0] * float(d_m))
                            _q_land = ik_check(_Tp, q_seed)
                            if _q_land is None:
                                return False
                            if _planner_dir is not None:
                                if _home_leg_clearance(
                                        _planner_dir,
                                        np.asarray(q_seed,
                                                   dtype=np.float64),
                                        np.asarray(_q_land,
                                                   dtype=np.float64)):
                                    return False
                            return True

                        _direct_d_land_m, _direct_land_extra_m = (
                            compute_direct_landing_backoff_m(
                                d_cand_m=_d_cand,
                                tilt_rad=math.radians(
                                    float(_att_sel.get("tilt_deg") or 0.0)),
                                heading_offset_rad=math.radians(
                                    float(_att_sel.get("heading_offset_deg")
                                          or 0.0)),
                                open_axis=str(
                                    _att_sel.get("open_axis") or ""),
                                jaw_width_m=_jw_dim,
                                object_length_m=_ol_dim,
                                block_height_m=_blk_h,
                                forward_push_m=float(
                                    (att_cfg.param_sweep or {}).get(
                                        "forward_push_m", 0.0)),
                                fingertip_beyond_tcp_m=tip_beyond_m,
                                finger_half_thickness_m=float(
                                    (grasp_cfg.get("ik_candidates") or {})
                                    .get("finger_half_thickness_m", 0.008)),
                                front_clear_m=float(
                                    side_reobs_cfg["direct_front_clear_m"]),
                                land_max_m=float(
                                    side_reobs_cfg["direct_land_max_m"]),
                                reachable_fn=_direct_reachable))
                        if _direct_land_extra_m > 1e-6:
                            print(
                                f"[Side][J1-Aim] 安全落点 d_land="
                                f"{_direct_d_land_m * 1000:.1f}mm "
                                f"(标准 {_d_cand * 1000:.1f}mm + "
                                f"垫回 {_direct_land_extra_m * 1000:.1f}mm)")
                    except Exception as exc:
                        print(f"[Side][J1-Aim][WARN] 落点计算失败"
                              f"（{exc}）——按标准 d_cand 落")
                        _direct_land_extra_m = 0.0
                        _direct_d_land_m = 0.0
                if att_non_top:
                    if run_s6_servo:
                        print(
                            f"[Attitude] family={att_family} 非竖直姿态："
                            "启用 oneshot 近距静拍修终点（跳过竖直 wrap/retry）"
                        )
                    else:
                        print(
                            f"[Attitude] family={att_family} 非竖直姿态："
                            "跳过视觉伺服 / wrap 检查 / 重试倾角补偿（仅用 G2 reobserve 一次观测）"
                        )
                # B4: set by _execute_grasp/_retry_grasp when the arm could
                # NOT get back to ready (retreat+lift both infeasible, or a
                # servo safety abort) — the arm is then held at the LOW pose
                # and J1-free compliance must NOT be mounted.
                held_low: list = []

                if run_s6_servo:
                    # --side: the one-shot frame + servo_log.json land inside
                    # the same Log/stop/<stamp>_<class>/servo dir so info.json's
                    # artifacts.servo_dir cross-link stays in one session folder.
                    servo_dir = (
                        (side_dir / "servo")
                        if side_dir is not None
                        else (
                            (stop_dir / "servo")
                            if (args.stop and not args.dry_run)
                            else (
                                PROJECT_ROOT
                                / "Log"
                                / "servo"
                                / f"{time.strftime('%Y%m%d-%H%M%S')}_{best.class_name.replace(' ', '_')}"
                                / "servo"
                            )
                        )
                    )
                    servo_dir_rel = str(servo_dir.relative_to(PROJECT_ROOT))
                    servo_logger = ServoLogger(servo_dir)
                    servo_logger.set_config(eff_vs_cfg)
                    servo_logger.set_metadata(
                        object_top_z_m=obj_top_z,
                        calculated_grasp_z_m=calc_grasp_z,
                        z_clamped=is_z_clamped,
                        fingertip_beyond_tcp_m=tip_beyond_m,
                        obj_azimuth_deg=obj_az_deg,
                        j1_needed_deg=j1_req_deg,
                        j1_margin_deg=j1_mar_deg,
                        current_j1_deg=cur_j1_deg,
                        current_j1_rad=cur_j1_rad,
                        ready_override_j1_deg=ro_j1_deg,
                    )

                    def _servo_detect(img):
                        return model.predict(
                            img,
                            verbose=False,
                            device=yolo_opts.get("device", "cpu"),
                            conf=float(yolo_opts.get("conf", 0.25)),
                            iou=float(yolo_opts.get("iou", 0.45)),
                        )

                    def _servo_feedback_ok() -> bool:
                        if grasp_driver is None or not hasattr(grasp_driver, "_arm"):
                            return False
                        q = grasp_driver._arm.get_state(request_feedback=False)[0][: grasp_driver._n]
                        q_arr = np.asarray(q, dtype=np.float64)
                        return bool(np.all(np.isfinite(q_arr)) and not np.all(np.abs(q_arr) < 1e-9))

                    def _servo_get_tcp_pose():
                        if grasp_driver is None or not hasattr(grasp_driver, "get_tcp_pose"):
                            return None
                        return grasp_driver.get_tcp_pose()

                    _last_servo_dur = [0.5]

                    def _servo_safe_move(p6d: tuple[float, ...], dur: float) -> bool:
                        safe_dur = dur
                        if hasattr(controller, "_model") and getattr(controller, "_running", False):
                            try:
                                q_seed = _read_arm_joint_positions(controller)
                                ik_check = make_controller_ik_check(controller)
                                T_start = grasp_driver.get_tcp_pose() if (grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose")) else pose6d_to_mat4(*p6d)
                                T_goal = pose6d_to_mat4(*p6d)
                                max_jvel = get_max_joint_vel(cfg)
                                calc_dur, info = plan_safe_duration(
                                    ik_check, q_seed, T_start, T_goal, nominal_s=dur, max_joint_vel=max_jvel
                                )
                                if calc_dur is None:
                                    print("[Motion][WARN] 伺服移动 safe duration IK 失败，取消本步移动")
                                    return False
                                safe_dur = calc_dur
                                if info.get("extended"):
                                    print(
                                        f"[Motion] 伺服移动延长 {info['nominal_duration_s']:.1f}→{info['duration_s']:.1f} s"
                                        f"（{info['worst_joint_name']} 预测峰值 {info['max_joint_vel_nominal']:.2f}→{info['max_joint_vel_final']:.2f} rad/s）"
                                    )
                            except Exception:
                                pass
                        _last_servo_dur[0] = safe_dur
                        return controller.move_to_traj(*p6d, duration=safe_dur)

                    def _servo_safe_wait(dur: float) -> None:
                        _wait_motion(controller, _last_servo_dur[0])

                    def _servo_side_ptp_move(p6d: tuple[float, ...], dur: float) -> bool:
                        """2026-11-22 --side S6 task book T4: non-top align leg
                        reuses the observe->pregrasp joint-PTP chain — a small
                        Cartesian re-centre routed through joints stays smooth
                        and monotone (no CLIK reversal at the ~110° J4 flip).
                        _pregrasp_ptp's internal _run_path is synchronous, so
                        wait_motion is a no-op for this move fn."""
                        try:
                            return _pregrasp_ptp(
                                controller,
                                grasp_driver,
                                pose6d_to_mat4(*p6d),
                                nominal_s=max(float(dur), 0.20),
                                max_joint_vel=get_max_joint_vel(cfg),
                                max_line_dev_m=0.006,
                                table_z_m=eff_table_z_m,
                                # 2026-11-22-06 T6: jerk floor from the
                                # measured no-ring PTP P75 (default.yaml
                                # oneshot_max_jerk_rad_s3); None = off.
                                max_joint_jerk=eff_vs_cfg.oneshot_max_jerk_rad_s3,
                                label="servo-align",
                            )
                        except EStopAbort:
                            raise
                        except Exception as exc:
                            print(
                                f"[Servo][WARN] 对正 PTP 异常（{exc}）——本步不移动"
                            )
                            return False

                    def _servo_show_frame(vis_bgr: np.ndarray, tag: str) -> None:
                        """Refresh the OpenCV window with an annotated servo
                        frame mid-motion. The scripted-keyboard gate is kept:
                        a test double waitKey must never be pumped here or it
                        would eat queued keys (same rule as _MotionUIKeepalive)."""
                        nonlocal last_display
                        try:
                            last_display = np.asarray(vis_bgr)
                            _show_scaled(last_display, f"[G: {tag}]")
                            if _waitkey_pumps_real_events(cv2.waitKey):
                                cv2.waitKey(1)
                        except Exception:
                            pass

                    def _servo_ik_precheck(cand_g6d: tuple[float, ...]) -> bool:
                        """Oneshot correction-point gate: the corrected grasp6d
                        must stay reachable on the same single-seed IK chain as
                        move_to_traj (commanded seed first, measured fallback —
                        mirrors _pregrasp_ptp). No real controller / offline
                        stub / unreadable seed -> True; the descend's own IK
                        still bounds the actual move."""
                        if not (hasattr(controller, "_model")
                                and getattr(controller, "_running", False)):
                            return True
                        try:
                            n = int(getattr(controller, "_n", 6))
                            ik_check = make_controller_ik_check(controller)
                            T_goal = pose6d_to_mat4(*cand_g6d)
                            seeds: list[np.ndarray] = []
                            try:
                                seeds.append(np.asarray(
                                    controller._q_target[:n], dtype=np.float64))
                            except Exception:
                                pass
                            try:
                                seeds.append(np.asarray(
                                    _read_arm_joint_positions(controller),
                                    dtype=np.float64))
                            except Exception:
                                pass
                            for qs in seeds:
                                if ik_check(T_goal, qs) is not None:
                                    return True
                            return not seeds
                        except Exception:
                            return True

                    def _servo_measure_table_z(depth_img, mask_img, center_xyz):
                        """S6 live-table fn: annulus median around the object
                        in base frame. T_cam2base re-read each call so a
                        refreshed hand-eye still applies."""
                        try:
                            T_cb = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                        except Exception:
                            return None
                        try:
                            return measure_local_table_z(
                                depth_img, mask_img, K, T_cb, center_xyz)
                        except Exception:
                            return None

                    servo_ctx = ServoContext(
                        get_frame=cam.get_frame,
                        detect=_servo_detect,
                        cam_to_base=lambda: _cam_to_base(T_hand_eye, grasp_driver, cfg),
                        measure_table_z_fn=_servo_measure_table_z,
                        # 2026-11-22 --side S6 task book T4: non-top explicit
                        # align moves go through the joint-PTP chain (its
                        # _run_path is synchronous so wait_motion no-ops);
                        # top/legacy keeps the Cartesian safe-move pair.
                        move=(_servo_side_ptp_move
                              if att_non_top else _servo_safe_move),
                        wait_motion=((lambda _d: None)
                                     if att_non_top else _servo_safe_wait),
                        feedback_ok=_servo_feedback_ok,
                        estop_check=_estop_check,
                        estop_present=lambda: _estop_get() is not None,
                        K=K,
                        depth_quantile=depth_quantile,
                        class_name=best.class_name,
                        get_tcp_pose=_servo_get_tcp_pose,
                        fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                        finger_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
                        table_z_m=eff_table_z_m,
                        fingertip_clearance_m=float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
                        # 2026-11-23 Phase-2 T1: fingertip/body drop envelope
                        # for the live-table floor (measured calibration —
                        # same value attitude_select/ik_candidates carry).
                        finger_half_thickness_m=float(
                            (grasp_cfg.get("attitude_select") or {}).get("finger_half_thickness_m")
                            or (grasp_cfg.get("ik_candidates") or {}).get("finger_half_thickness_m")
                            or 0.008
                        ),
                        mask_erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
                        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
                        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
                        # Oblique/side views: top_surface only — the mask's
                        # front face would drag cam_position/rgb_centroid
                        # ~12-18 mm toward the camera and eat the push-in.
                        allowed_sources=(
                            ("top_surface",) if att_non_top
                            else ("top_surface", "cam_position", "rgb_centroid")),
                        # finger_gap_px midline is calibrated at the 0.090 m
                        # full-open width — any narrower planned opening
                        # falls back to the base-frame lateral measure.
                        jaw_is_full_open=(
                            abs(_planned_jaw_open_m - FULL_OPEN_M) < 1e-4),
                        on_annotated_frame=_servo_show_frame,
                        ik_precheck=_servo_ik_precheck,
                        # 2026-11-22-06 T3: measured stillness gate —
                        # sliding-window position ptp on the cached motor
                        # snapshots (zero CAN frames), bounded by
                        # oneshot_settle_max_s / oneshot_still_deg.
                        wait_still=(
                            lambda min_s: _wait_arm_still(
                                grasp_driver,
                                min_s,
                                max_wait_s=eff_vs_cfg.oneshot_settle_max_s,
                                still_deg=eff_vs_cfg.oneshot_still_deg)
                        ),
                        # 2026-11-23 Phase-3 T1: depth-anchored jaw-midline
                        # parallax correction; None -> legacy u_mid anchor.
                        T_hand_eye=T_hand_eye,
                    )

                    if args.dry_run:
                        dry_res = run_visual_servo(
                            servo_ctx,
                            eff_vs_cfg,
                            grasp6d=grasp6d,
                            pre6d=pre6d,
                            insertion_depth_m=insertion_depth_m,
                            logger=servo_logger,
                            dry_run=True,
                            object_top_xyz=obj_top_xyz,
                        )
                        print(f"[Servo][dry-run] reason={dry_res.reason.value} offset={dry_res.offset}")
                    else:
                        _outer_grasp6d = grasp6d
                        _servo_obj_top = obj_top_xyz

                        def pregrasp_adjust_hook(
                            xg,
                            yg,
                            *,
                            zg,
                            pre6d,
                            grasp6d=_outer_grasp6d,
                            dz_tilt=0.0,
                            _obj_top=_servo_obj_top,
                        ):
                            servo_state["dz_tilt"] = float(dz_tilt)
                            res = run_visual_servo(
                                servo_ctx,
                                eff_vs_cfg,
                                grasp6d=grasp6d,
                                pre6d=pre6d,
                                insertion_depth_m=insertion_depth_m,
                                logger=servo_logger,
                                z_lift_m=float(dz_tilt),
                                object_top_xyz=_obj_top,
                                # 20261124-04 T5: direct_s6_advance=false
                                # (merge default) keeps S6 a pure 2D
                                # centre — S7 pushes the full pre6d_land
                                # distance; true = incumbent +tool_x mix.
                                advance_tool_x_m=(float(
                                    _direct_land_extra_m)
                                    if side_reobs_cfg.get(
                                        "direct_s6_advance", False)
                                    else 0.0),
                            )
                            servo_state["result"] = res
                            stop_record["visual_servo"] = servo_logger.summary_dict(res)
                            if res.reason in (
                                Termination.FEEDBACK_LOST,
                                Termination.ESTOP_INACTIVE,
                            ):
                                raise ServoAbort(res.reason)
                            # Phase-4 T4: dual-channel target loss under
                            # j1_aim_direct aborts the grasp — the caller
                            # retreats to ready (never a blind push-in).
                            if (res.reason is Termination.TARGET_LOST
                                    and eff_vs_cfg.oneshot_retreat_on_target_lost):
                                raise ServoAbort(res.reason)
                            # applied=False (e.g. plane-2d pure-Z safety
                            # lift whose IK gate failed): the offset is a
                            # log record only — never apply it.
                            if not getattr(res, "applied", True):
                                return None
                            # Oneshot dead-band / IK-fail results carry an
                            # all-zero offset — return None so downstream
                            # prints no "+0.0mm" phantom correction.
                            if res.offset is None or float(np.linalg.norm(
                                    np.asarray(res.offset, dtype=np.float64))) < 1e-9:
                                return None
                            return res.offset

                        if run_top_wrap_retry:
                            def pre_close_check(g6d, _obj_top=_servo_obj_top):
                                res = servo_state["result"]
                                if _obj_top is not None:
                                    ref = np.asarray(_obj_top, dtype=np.float64).copy()
                                    if res is not None and res.offset:
                                        for i, val in enumerate(res.offset[:3]):
                                            ref[i] += float(val)
                                    pre_close_ref = ref
                                else:
                                    pre_close_ref = None
                                wres = wrap_check(
                                    servo_ctx,
                                    eff_vs_cfg,
                                    grasp6d=g6d,
                                    insertion_depth_m=insertion_depth_m,
                                    logger=servo_logger,
                                    z_lift_m=float(servo_state["dz_tilt"]),
                                    object_top_xyz=pre_close_ref,
                                )
                                if res is not None:
                                    servo_logger.write_summary(res, wrap=wres)
                                    stop_record["visual_servo"] = servo_logger.summary_dict(
                                        res, wrap=wres
                                    )
                                elif wres is not None:
                                    stop_record["visual_servo"] = {"wrap_check": wres}
                                return wres

                        if (run_top_wrap_retry and retry_cfg.enabled
                                and not args.stop and not args.dry_run):
                            def _run_retry(
                                *,
                                trigger: str,
                                attempt1_grasp6d: tuple[float, ...],
                                attempt1_pre6d: tuple[float, ...],
                                attempt1_base_z: float,
                                attempt1_base_pre_z: float,
                                attempt1_dz_tilt: float,
                                attempt1_wrap_res: Optional[dict[str, Any]],
                                _servo_ctx=servo_ctx,
                                _vs_cfg=eff_vs_cfg,
                                _retry_cfg=retry_cfg,
                                _session_dir=servo_dir.parent,
                                _obj_top=_servo_obj_top,
                                _state=servo_state,
                                held_out=None,
                                exec_report=None,
                                pre_close_photo=None,
                            ) -> bool:
                                return _retry_grasp(
                                    trigger=trigger,
                                    attempt1_grasp6d=attempt1_grasp6d,
                                    attempt1_pre6d=attempt1_pre6d,
                                    attempt1_base_z=attempt1_base_z,
                                    attempt1_base_pre_z=attempt1_base_pre_z,
                                    attempt1_dz_tilt=attempt1_dz_tilt,
                                    attempt1_wrap_res=attempt1_wrap_res,
                                    controller=controller,
                                    grasp_driver=grasp_driver,
                                    ready_cfg=ready_cfg,
                                    retry_cfg=_retry_cfg,
                                    servo_ctx=_servo_ctx,
                                    vs_cfg=_vs_cfg,
                                    insertion_depth_m=insertion_depth_m,
                                    session_dir=_session_dir,
                                    obj_top_xyz=_obj_top,
                                    attempt1_servo_result=_state.get("result"),
                                    pregrasp_offset_m=pregrasp_offset_m,
                                    cam=cam,
                                    window_name=window_name,
                                    display_scale=display_scale,
                                    held_out=held_out,
                                    j1lead=j1lead_cfg if not args.stop else None,
                                    exec_report=exec_report,
                                    pre_close_photo=pre_close_photo,
                                    descend_lin_vel_m_s=descend_lin_vel_m_s,
                                    to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
                                    descend_min_duration_s=descend_min_duration_s,
                                    descend_ease_out_alpha=descend_ease_out_alpha,
                                    descend_settle_s=descend_settle_s,
                                )

                            retry_runner = _run_retry

                # --- --side §6 human confirm: a winning NON-TOP candidate
                # gets a terminal/OpenCV confirm BEFORE any grasp motion.
                # Everything else (top winner, fallback-top, dry-run,
                # side_confirm:false in yaml) proceeds unchanged.
                _side_info = (_att_sel or {}).get("side") or {}
                _side_decision = "confirm" if _side_skip_confirm else "skipped"
                if side_dir is not None:
                    # Write the unified record BEFORE any confirm/motion:
                    # confirm-abort, confirm-estop, crashes and rejections
                    # all leave this same info.json on disk.
                    side_record = _side_record_from_stop(
                        stop_record, bf_info, best, "pending",
                        side_images, servo_dir_rel)
                    try:
                        _write_stop_info(side_record, side_dir)
                    except Exception as exc:
                        print(f"[Side][WARN] info.json 写入失败: {exc}")
                    if args.log:
                        def pre_close_photo(_dir=side_dir, _imgs=side_images):
                            # at_grasp.jpg: scene at the grasp pose right
                            # before closing. Failure must NOT interrupt
                            # the grasp — warn and continue.
                            try:
                                frame, _depth = cam.get_frame()
                                if (frame is not None
                                        and cv2.imwrite(str(_dir / "at_grasp.jpg"), frame)):
                                    if "at_grasp.jpg" not in _imgs:
                                        _imgs.append("at_grasp.jpg")
                            except Exception as exc:
                                print(f"[Side][WARN] at_grasp.jpg 拍摄失败（不影响抓取）: {exc}")
                if (side_env is not None and _side_info.get("confirm_required")
                        and not args.dry_run and not _side_skip_confirm):
                    if bool(getattr(att_cfg, "side_confirm", True)):
                        _lines = _side_confirm_lines(_asel, _side_info, grasp6d)

                        try:
                            _side_decision = _run_side_prompt(_lines)
                        except EStopAbort:
                            if side_record is not None and side_dir is not None:
                                side_record["side_confirm"] = "estop"
                                side_record["execution"] = _side_exec_dict("estop")
                                try:
                                    _write_stop_info(side_record, side_dir)
                                except Exception as exc:
                                    print(f"[Side][WARN] info.json 写入失败: {exc}")
                            need_ready = not _estop_recover(
                                estop, controller, cam, window_name, display_scale)
                            frozen = False
                            last_display = None
                            _estop_ctx("idle (live view)")
                            continue
                    else:
                        _side_decision = "yaml-disabled"
                elif args.dry_run and _side_info.get("confirm_required"):
                    _side_decision = "dry-run"
                if side_record is not None and side_dir is not None:
                    side_record["side_confirm"] = _side_decision
                    try:
                        _write_stop_info(side_record, side_dir)
                    except Exception as exc:
                        print(f"[Side][WARN] info.json 写入失败: {exc}")
                if _side_decision == "abort":
                    # §6: any non-y input / Esc / Ctrl-C -> abandon this G,
                    # arm returns to ready, ZERO grasp motion executed.
                    if side_record is not None and side_dir is not None:
                        side_record["execution"] = _side_exec_dict("abort")
                        try:
                            _write_stop_info(side_record, side_dir)
                        except Exception as exc:
                            print(f"[Side][WARN] info.json 写入失败: {exc}")
                    print("[Side] 操作员放弃本次横向抓取 — 回到 ready，不执行抓取运动")
                    _trace_mark(grasp_driver, "return_ready")
                    _estop_ctx("side confirm abort -> ready")
                    try:
                        _move_ready_g(controller, grasp_driver, ready_cfg,
                                      j1lead_cfg if not args.stop else None)
                    except EStopAbort:
                        need_ready = not _estop_recover(
                            estop, controller, cam, window_name, display_scale)
                    _estop_ctx("idle (live view)")
                    if not need_ready:
                        j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                            controller, grasp_driver, grasp_cfg, log=print
                        )
                        j1_soft_active = True
                    continue

                _estop_ctx("G: --teach/--stop grasp" if args.stop else "G: normal grasp")
                _obs_rec: Optional[ContinuousObsRecorder] = None
                _obs_stop_hook = stop_hook
                _obs_pregrasp_adjust_hook = pregrasp_adjust_hook
                _obs_pre_close_check = pre_close_check
                _obs_retry_runner = retry_runner
                _obs_pre_close_photo = pre_close_photo
                if (
                    getattr(args, "observe_log", False)
                    and not args.dry_run
                    and T_hand_eye is not None
                    and grasp_driver is not None
                ):
                    _obs_model = getattr(grasp_driver, "_model", None)
                    _obs_ee_fid = getattr(controller, "_end_frame_id", None)
                    _obs_pin_data = (
                        _obs_model.createData()
                        if (_obs_model is not None and hasattr(_obs_model, "createData"))
                        else None
                    )
                    if _obs_pin_data is not None and _obs_ee_fid is not None:
                        import pinocchio as _pin

                        def _obs_fk_cam2base(q_arm: np.ndarray) -> np.ndarray:
                            _pad = getattr(grasp_driver, "_pad_q_for_model", None)
                            if _pad is not None:
                                _q_full = _pad(_obs_model, q_arm, int(getattr(controller, "_n", 6)))
                            else:
                                _q_full = np.zeros(_obs_model.nq, dtype=np.float64)
                                _q_full[: min(len(q_arm), _obs_model.nq)] = q_arm[: min(len(q_arm), _obs_model.nq)]
                            _pin.forwardKinematics(_obs_model, _obs_pin_data, _q_full)
                            _pin.updateFramePlacements(_obs_model, _obs_pin_data)
                            _T_ee = np.asarray(_obs_pin_data.oMf[_obs_ee_fid].homogeneous, dtype=np.float64)
                            return compose_cam_to_base_transform(_T_ee, T_hand_eye, cfg)
                    else:
                        def _obs_fk_cam2base(_q_arm: np.ndarray) -> np.ndarray:
                            return _cam_to_base(T_hand_eye, grasp_driver, cfg)

                    def _obs_get_q() -> Optional[np.ndarray]:
                        _fn = getattr(grasp_driver, "_cached_arm_q", None)
                        return _fn(poll=False) if _fn is not None else None

                    def _obs_get_stage() -> str:
                        _tr = getattr(grasp_driver, "_trace", None)
                        _ms = getattr(_tr, "_marks", None) if _tr is not None else None
                        if _ms:
                            return str(_ms[-1].get("label", "motion"))
                        return "motion"

                    _obs_rec = ContinuousObsRecorder(
                        cam=cam,
                        predict_fn=_predict_live,
                        get_q_fn=_obs_get_q,
                        fk_cam2base_fn=_obs_fk_cam2base,
                        get_stage_fn=_obs_get_stage,
                        erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
                        min_points=int(grasp_cfg.get("min_cloud_points", 30)),
                        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
                    )
                    _active_obs_recorder = _obs_rec

                    def _wrap_obs_pause(fn: Optional[Callable[..., Any]], label: str) -> Optional[Callable[..., Any]]:
                        if fn is None:
                            return None

                        def _wrapped(*a: Any, **kw: Any) -> Any:
                            with _obs_rec.paused(label):
                                return fn(*a, **kw)

                        return _wrapped

                    _obs_stop_hook = _wrap_obs_pause(stop_hook, "stop_hook")
                    _obs_pregrasp_adjust_hook = _wrap_obs_pause(pregrasp_adjust_hook, "visual_servo")
                    _obs_pre_close_check = _wrap_obs_pause(pre_close_check, "pre_close_check")
                    _obs_retry_runner = _wrap_obs_pause(retry_runner, "retry_runner")
                    _obs_pre_close_photo = _wrap_obs_pause(pre_close_photo, "pre_close_photo")

                    _seed_xyz = (bf_info or {}).get("object_top_xyz_m")
                    if _seed_xyz is None and T_cam2base is not None and getattr(best, "position", None) is not None:
                        _seed_xyz = (
                            T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
                            + T_cam2base[:3, 3]
                        ).tolist()
                    _obs_rec.start_session(
                        target_class=best.class_name,
                        seed_base_xyz=_seed_xyz,
                        K=K,
                        T_hand_eye=T_hand_eye,
                        hand_eye_comp_m=(cfg.get("calibration") or {}).get("hand_eye_compensation_m"),
                        extra_meta={
                            "rt_backend": _resolved_rt_backend,
                            "planner_backend": _resolved_planner_backend,
                            "align_mode": getattr(cam, "active_align_mode", "unknown"),
                            "color_profile": getattr(cam, "actual_color_profile", None),
                            "depth_profile": getattr(cam, "actual_depth_profile", None),
                            "frame_sync": bool(args.cam_sync),
                            "side": bool(args.side),
                            "side_mode": side_reobs_cfg.get("side_mode"),
                        },
                    )
                    print(f"[Obs] 只读持续观测已启动 target={best.class_name!r} "
                          f"(align={getattr(cam, 'active_align_mode', 'unknown')}, "
                          f"rt={_resolved_rt_backend})")
                try:
                    _grasp_ok = _execute_grasp(
                        controller,
                        grasp_driver,
                        grasp6d,
                        pre6d,
                        ready_cfg,
                        dry_run=args.dry_run,
                        table_z_m=table_z_m,
                        finger_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.0)),
                        pregrasp_offset_m=pregrasp_offset_m,
                        tabletop_rpy=tabletop_rpy,
                        stop_hook=_obs_stop_hook,
                        pregrasp_adjust_hook=_obs_pregrasp_adjust_hook,
                        pre_close_check=_obs_pre_close_check,
                        retry_runner=_obs_retry_runner,
                        max_joint_vel=get_max_joint_vel(cfg),
                        max_joint_jerk=get_max_joint_jerk(cfg),
                        held_out=held_low,
                        # ordinary G only: --stop/--teach inspection keeps the
                        # exact nominal path (args.teach forces args.stop).
                        j1lead=j1lead_cfg if not args.stop else None,
                        # reobserve 段已在观察位完成 J1 对准：本段从观察位
                        # 出发去邻近 pregrasp，若再跑单轴 J1-lead 会先把
                        # TCP 横向甩偏再拉回（20261119-154725 trace 实测
                        # ~10.5 cm 往返漂移）。臂没到观察位（observe IK
                        # 失败/未启用 reobserve）时保持原 lead 行为。
                        # 2026-11-21 --side 例外（T1-D）：侧抓 pregrasp 在
                        # 目标物侧面，J1 与观察位差 8°~27°；跳过 lead 会把
                        # 残余摊进 4.7~6.0 s 慢段、卡在粘滑死区（11-20 trace
                        # J1 卡死 18% 时间）。故 --side 下不跳过 lead。
                        pregrasp_j1lead=(not bool(
                            (reobserve_record or {}).get("moved_to_observe", False))
                            or bool(args.side)),
                        # T1-C：非 top 获胜姿态的 observe->pregrasp 段改走
                        # 关节空间 PTP（~110° J4 翻转不再强迫笛卡尔折返）。
                        # PTP 失败仍回退 move_to_traj；top 族/legacy 不变。
                        pregrasp_joint_ptp=bool(
                            att_scored and att_family in ("oblique", "side")),
                        # T3: same joint PTP for the pregrasp->grasp push-in
                        # (monotone min-jerk, no q_meas start reversal);
                        # 3 mm line-dev guard falls back to move_to_traj.
                        descend_joint_ptp=bool(
                            att_scored and att_family in ("oblique", "side")
                            and not args.stop),
                        # attitude_select non-top: rise straight up before the
                        # diagonal return-ready leg (held_out if infeasible).
                        post_grasp_lift=bool(
                            att_scored and lift_after_grasp(att_cfg, att_family)),
                        # --side logging/diagnostics only: execution report
                        # sink + pre-close photo hook (None unless --side).
                        exec_report=exec_report if side_record is not None else None,
                        pre_close_photo=_obs_pre_close_photo,
                        descend_lin_vel_m_s=descend_lin_vel_m_s,
                        to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
                        to_pregrasp_vel_scale=to_pregrasp_scales["vel_scale"],
                        to_pregrasp_jerk_scale=to_pregrasp_scales["jerk_scale"],
                        descend_min_duration_s=descend_min_duration_s,
                        descend_ease_out_alpha=descend_ease_out_alpha,
                        pregrasp_settle_s=pregrasp_settle_s,
                        descend_settle_s=descend_settle_s,
                        # --side S6/T3: 伺服实测桌面 Z 透传到关节 PTP 段
                        # 间隙扫描（None -> planner 配置面）；侧抓柔刹三件套
                        # 只在关节 PTP 推入成功时生效（_attempt_close 内部
                        # 按 _ptp_done 门控），笛卡尔回退与 top 路径不受影响。
                        live_table_z_m_fn=lambda: (
                            None
                            if servo_state["result"] is None
                            else getattr(
                                servo_state["result"], "live_table_z_m", None)),
                        # 2026-11-22 --side S6 task book T4: when the servo
                        # physically moved the pregrasp (pre_moved), the
                        # offset shifts pre6d too — the push-in vector stays
                        # pure tool_x under the joint-PTP descend.
                        pregrasp_moved_fn=lambda: bool(
                            servo_state["result"] is not None
                            and getattr(
                                servo_state["result"], "pre_moved", False)),
                        side_descend_lin_vel_m_s=side_descend["lin_vel_m_s"],
                        side_descend_min_duration_s=side_descend["min_duration_s"],
                        side_descend_settle_s=side_descend["settle_s"],
                        side_descend_vel_scale=side_descend_scales["vel_scale"],
                        side_descend_jerk_scale=side_descend_scales["jerk_scale"],
                        # T3 实际夹爪行程：候选 jaw_width_m + 标定 margin，
                        # 未标定时 plan_jaw_opening 回 FULL_OPEN_M（=旧全开）。
                        # 与伺服 jaw_is_full_open 共用 _planned_jaw_open_m。
                        jaw_open_m=_planned_jaw_open_m,
                        # Phase-4 T3/T4 (j1_aim_direct): single joint-PTP
                        # lands at pre6d_land; the deterministic advance
                        # returns it to standard pre6d; dual-channel
                        # TARGET_LOST retreats to ready instead of
                        # blind-pushing.
                        pregrasp_land_extra_m=float(_direct_land_extra_m),
                        servo_retreat_on_target_lost=bool(
                            eff_vs_cfg.oneshot_retreat_on_target_lost),
                        # 20261124-04 T5: three gray switches (all False at
                        # merge — reobserve 主链逐位不变) + land-advance
                        # probe so S7 sizes its push from the arm's real
                        # parked pose (pre6d vs pre6d_land).
                        direct_outbound_phase_sync=bool(
                            side_reobs_cfg.get(
                                "direct_outbound_phase_sync", False)),
                        direct_return_blended_arc=bool(
                            side_reobs_cfg.get(
                                "direct_return_blended_arc", False)),
                        direct_descend_line_dev_m=side_reobs_cfg.get(
                            "direct_descend_line_dev_m"),
                        pregrasp_land_advanced_fn=lambda: bool(
                            servo_state["result"] is not None
                            and getattr(
                                servo_state["result"],
                                "land_adv_done", False)),
                    )
                    if att_scored and not args.stop and not args.dry_run and not _grasp_ok:
                        _vk = str((_att_sel or {}).get("variant_key") or "")
                        if _vk and _vk not in att_failed_keys:
                            att_failed_keys.append(_vk)
                            print(f"[Attitude] 记录失败候选 {_vk}（下次 G 将按 failed_mode 惩罚）")
                except EStopAbort:
                    if _obs_rec is not None:
                        _obs_rec.stop()
                    stop_record["estop"] = None if estop is None else dict(estop.report)
                    if exec_report is not None:
                        exec_report["status"] = "estop"
                        exec_report["estop_triggered"] = True
                        exec_report["held_low"] = bool(held_low) or bool(exec_report.get("held_low"))
                    need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                    if stop_record.get("time"):
                        stop_record["estop"] = dict(estop.report)
                        try:
                            _write_stop_info(stop_record, PROJECT_ROOT / "Log" / "stop" /
                                             f"{stop_record['time']}_{str(stop_record.get('class_name', '')).replace(' ', '_')}")
                        except Exception as exc:
                            print(f"[E-STOP] could not update the stop log: {exc}")
                    frozen = False
                    last_display = None
                _estop_ctx("idle (live view)")
                trace_rel = _trace_dump_normal(grasp_driver)
                if _obs_rec is not None:
                    try:
                        _obs_stamp = time.strftime("%Y%m%d-%H%M%S")
                        _obs_cls = best.class_name.replace(" ", "_")
                        _obs_path = PROJECT_ROOT / "Log" / "obs" / f"{_obs_stamp}_{_obs_cls}_obs.json"
                        _obs_sum = _obs_rec.stop_and_save(_obs_path, trace_path=trace_rel)
                        _obs_rel = str(_obs_path.relative_to(PROJECT_ROOT))
                        print(
                            f"[Obs] {_obs_rel} (frames={_obs_sum['n_frames']}, "
                            f"det={_obs_sum['n_detected']}, avg={_obs_sum['avg_hz']} Hz, "
                            f"infer={_obs_sum['infer_ms_med']} ms, cloud={_obs_sum['cloud_ms_med']} ms)"
                        )
                        if side_record is not None:
                            side_record["obs_log"] = _obs_rel
                    except Exception as exc:
                        print(f"[Obs][WARN] 持续观测日志保存失败: {exc}")
                    _active_obs_recorder = None
                if side_record is not None and side_dir is not None:
                    # side_record is a shallow copy of stop_record taken
                    # BEFORE the servo hook ran — pull its visual_servo
                    # summary (oneshot measure + reason) into info.json.
                    if "visual_servo" in stop_record:
                        side_record["visual_servo"] = stop_record["visual_servo"]
                    _side_finish_record(
                        side_record, side_dir, exec_report=exec_report,
                        trace_path=trace_rel, held_low=held_low)
                if stop_record.get("quit"):
                    break
                if held_low:
                    # B4: retreat+lift both failed (or servo safety abort) —
                    # the arm is held at the LOW pose; mounting J1-free
                    # compliance here would sweep it across the table.
                    need_ready = True
                if not need_ready:
                    j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                        controller, grasp_driver, grasp_cfg, log=print
                    )
                    j1_soft_active = True

    finally:
        # T3/T4 teardown first: unhook UI pumping so the shutdown path below
        # behaves exactly as before, then stop the infer & obs worker threads.
        _safe_exit_mod._ui_pump_hook = None
        _safe_exit_mod._ui_stage_hook = None
        if _active_obs_recorder is not None:
            try:
                _active_obs_recorder.stop()
            except Exception:
                pass
        if live_worker is not None:
            live_worker.close()
        if (
            "j1_teach_session" in locals()
            and j1_teach_session is not None
            and (
                ("j1_soft_active" in locals() and j1_soft_active)
                or getattr(j1_teach_session, "active", False)
                or getattr(j1_teach_session, "wants_arm", False)
            )
        ):
            try:
                _stiffen_j1_and_update_ready(j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig)
            except Exception as exc:
                print(f"[Exit] J1 stiffen failed: {exc} — safe_exit will hold or retrace from current pose")
        print("\n[Exit] Release gripper and home")
        _estop_ctx("shutdown (release gripper + measured rest fold)")
        if grasp_driver is not None and hasattr(grasp_driver, "set_monitor_enabled"):
            grasp_driver.set_monitor_enabled(False)   # no auto e-stop during shutdown
        _prompted = False
        _rounds = 0
        _allow_unf = bool((((cfg or {}).get("robot") or {}).get("rest_settle") or {})
                          .get("allow_unfolded_poweroff", False))
        while True:
            _rounds += 1
            try:
                if estop is not None and estop.latched:
                    # never power the motors off under a frozen / retracing arm;
                    # Enter = continue homing, Ctrl-C = operator takes over
                    if not _estop_exit_hold(estop, controller, prompt=not _prompted):
                        kind = _wait_operator_poweroff(
                            "[Exit] 急停后操作员接管", controller, grasp_driver,
                            es=estop, allow_unfolded_poweroff=_allow_unf)
                        print(f"[Exit] {kind}")
                        break
                    _prompted = True
                if _rounds > 4:
                    kind = _wait_operator_poweroff(
                        "[Exit] 归位中连续多次急停——不再重试", controller, grasp_driver,
                        es=estop, allow_unfolded_poweroff=_allow_unf)
                    print(f"[Exit] {kind}")
                    break
                try:
                    if robot_ready and grasp_driver is not None and controller is not None and getattr(controller, "_running", False):
                        grasp_driver.release_gripper()
                except Exception as exc:
                    print(f"[Exit] {exc}")
                try:
                    if controller is not None and getattr(controller, "_running", False):
                        kind = safe_exit(controller, grasp_driver, ready_cfg, estop, cfg)
                        print(f"[Exit] {kind}")
                except Exception as exc:
                    print(f"[Exit] {exc}")
                break
            except EStopAbort:
                continue
            except KeyboardInterrupt:
                if estop is not None and estop.latched:
                    estop.force_finish("Ctrl-C during shutdown")
                    try:
                        estop.release(controller)
                    except Exception:
                        pass
                print("\n[Exit] Ctrl-C during shutdown — exiting now")
                break
        if estop_hotkeys is not None:
            estop_hotkeys.stop()
        try:
            if global_cam is not None:
                global_cam.close()
        except Exception:
            pass
        try:
            cam.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        print("Done.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)

