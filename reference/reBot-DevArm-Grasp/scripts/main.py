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

E-STOP (every mode): Ctrl+Space anywhere = freeze the arm, then retrace the
path slowly back to the ready pose and end the motion (utils/estop.py).
Ctrl+Space again during the retrace = pause / resume. Fallback: E in the
camera window, or `python scripts/estop_hotkey.py --send`.
"""

from __future__ import annotations
import math

import argparse
from dataclasses import replace as _dc_replace
import functools
import json
import sys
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
    measure_top_surface_base,
    observe_pose_for,
    plane_height_at,
    predict_pixel,
    reassociate_grasp,
    resolve_reach_limits,
    select_grasp_within_reach,
)
from utils.camera_utils import compose_cam_to_base_transform, load_config, load_hand_eye
from utils.smooth_motion import plan_safe_duration
from utils.teach_lock import TeachKinematics, TeachLock
from utils.ordinary_grasp import GraspPose, draw_grasp, estimate_grasps, select_best_grasp
from utils.visual_servo import (
    ServoAbort,
    ServoConfig,
    ServoConfigError,
    ServoContext,
    ServoLogger,
    Termination,
    measure_object_base,
    object_ref_from_grasp6d,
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
    safe_exit,
)
import utils.safe_exit as _safe_exit_mod
# Tests patch main._wait_motion; _move_ready lives in safe_exit, so bind a
# call-time lookup of this module's name.
_safe_exit_mod._wait_motion_impl = lambda *a, **k: _wait_motion(*a, **k)


def _estop_ctx(text: str) -> None:
    es = _estop_get()
    if es is not None and not es.latched:
        es.context = text


def _trace_dump_normal(grasp_driver: Any) -> None:
    """Normal-mode counterpart of the IK session's motion_trace.npz: one
    dump per G flow so motion_trace_report can compare like segments."""
    tr = getattr(grasp_driver, "_trace", None)
    if tr is None or not tr.enabled:
        return
    stamp = time.strftime("%Y%m%d-%H%M%S")
    p = tr.dump(PROJECT_ROOT / "Log" / "trace" / f"{stamp}_normal.npz")
    if p is not None:
        tr.mark("idle")
        print(f"[Trace] {p.relative_to(PROJECT_ROOT)}")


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


def _cam_to_base(T_hand_eye: np.ndarray, grasp_driver: GraspDriver, cfg: dict[str, Any]) -> np.ndarray:
    return compose_cam_to_base_transform(grasp_driver.get_tcp_pose(), T_hand_eye, cfg)


def _ik_chain_for_plan(
    controller: Optional[RebotArmEndPose],
    ready_cfg: dict[str, Any],
) -> tuple[Any, np.ndarray]:
    """(ik_check, q_seed) matching move_to_traj's single-seed chain (G1).

    With a connected arm the seed is the CURRENT measured joints — exactly
    what move_to_traj uses. Offline the same model is loaded standalone and
    the chain starts at the ready-pose IK solution.
    """
    if controller is not None and getattr(controller, "_running", False):
        q = np.asarray(controller.rebotarm.get_state(request_feedback=False)[0][: controller._n], dtype=np.float64)
        return make_controller_ik_check(controller), q

    from reBotArm_control_py.kinematics.inverse_kinematics import IKParams, pos_rot_to_se3, solve_ik
    from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame, load_robot_model

    model = load_robot_model()
    data = model.createData()
    fid = model.getFrameId(get_end_effector_frame())
    params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)

    class _NS:
        pass

    ns = _NS()
    ns._model, ns._data, ns._end_frame_id = model, data, fid
    ns._n, ns._ik_solver_params = 6, params
    T_ready = pos_rot_to_se3(
        np.array([ready_cfg.get("x", 0.25), ready_cfg.get("y", 0.0), ready_cfg.get("z", 0.35)], dtype=np.float64),
        roll=float(ready_cfg.get("roll", 0.0)),
        pitch=float(ready_cfg.get("pitch", 0.7)),
        yaw=float(ready_cfg.get("yaw", 0.0)),
    )
    r = solve_ik(model, data, fid, T_ready, np.zeros(6), params, controlled_joints=6)
    q_seed = np.asarray(r.q[:6], dtype=np.float64) if r.success else np.zeros(6)
    return make_controller_ik_check(ns), q_seed


def _retreat_to_ready(
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    ready_cfg: dict[str, Any],
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    retreat6d: Optional[tuple[float, ...]],
    pregrasp_offset_m: float,
) -> bool:
    """Back out of the grasp pose and return to ready.

    Returns True when the arm reached ready. Returns False when BOTH the
    retreat IK and the straight-up lift were infeasible and the arm is
    holding the LOW pose — callers must then NOT mount J1-free compliance
    (pushing J1 from the low pose sweeps the arm across the table); only Q
    exit or Ctrl+Space retrace may follow."""
    if retreat6d is None:
        retreat6d = pre6d
    print("[Grasp] Retreat to pregrasp")
    if controller.move_to_traj(*retreat6d, duration=1.5):
        _wait_motion(controller, 1.5)
    else:
        # Planned retreat IK failed (e.g. the taught tool-x back-out jams
        # a joint at its limit): fall back to a straight-up lift from the
        # measured TCP pose so the fingers still clear the block.
        chk = _lift_ik_check(controller)
        alt6d = None
        if chk is not None:
            cur6d = tuple(float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose()))
            alt6d = _feasible_lift6d(chk[0], chk[1], cur6d, pregrasp_offset_m)
        if alt6d is not None:
            print(f"[Grasp] retreat IK failed — straight-up lift dz=+{(alt6d[2] - cur6d[2]) * 100:.1f} cm instead")
            if controller.move_to_traj(*alt6d, duration=1.5):
                _wait_motion(controller, 1.5)
        else:
            # R3: a blind Cartesian line from the grasp pose to ready drags
            # the arm diagonally through the block and table — most likely
            # exactly where retreat already proved unreachable. Hold the
            # current configuration rigidly and let the operator decide:
            # Q exits via the measured fold path, Ctrl+Space retraces.
            print("[Grasp][WARN] 后退 IK 与直上抬升均不可行——保持当前构型，"
                  "请托住/处理后按 Enter 继续（不会自动回 ready）")
            try:
                input("[Grasp] Enter 继续（臂仍刚性保持当前位姿）：")
            except (EOFError, KeyboardInterrupt):
                pass
            if grasp_driver is not None:
                grasp_driver.rest_gripper()
            return False
    print("[Grasp] Return ready")
    _move_ready(controller, ready_cfg)
    # --stop ends with the jaw parked at rest (near-closed) — the earlier
    # version left it hanging open until the exit path released it.
    if grasp_driver is not None:
        grasp_driver.rest_gripper()
    return True


def _attempt_close(
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    grasp6d: tuple[float, ...],
    *,
    pre6d: tuple[float, ...],
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float = 0.08,
    stop_hook: Optional[Callable[[tuple[float, ...], tuple[float, ...]], Optional[tuple[float, ...]]]] = None,
    pre_close_check: Optional[Callable[..., Optional[dict[str, Any]]]] = None,
    wrap_informative: bool = False,
    max_joint_vel: float = 0.9,
    held_out: Optional[list] = None,
) -> dict[str, Any]:
    """Descend to ``grasp6d``, run ``pre_close_check``, and close the gripper (no ready return)."""
    print("[Grasp] Move to grasp")
    dur_grasp = 1.5
    if hasattr(controller, "_model") and getattr(controller, "_running", False):
        try:
            q_seed = _read_arm_joint_positions(controller)
            ik_check = make_controller_ik_check(controller)
            T_start = grasp_driver.get_tcp_pose() if (grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose")) else pose6d_to_mat4(*pre6d)
            T_goal = pose6d_to_mat4(*grasp6d)
            safe_dur, info = plan_safe_duration(ik_check, q_seed, T_start, T_goal, nominal_s=1.5, max_joint_vel=max_joint_vel)
            if safe_dur is None:
                print("[Grasp] Grasp safe duration IK check failed")
                return {"status": "ik_failed", "ok": False, "wrap_res": None, "grasp6d": grasp6d}
            dur_grasp = safe_dur
            if info.get("extended"):
                print(f"[Motion] 抓取移动延长 {info['nominal_duration_s']:.1f}→{info['duration_s']:.1f} s（{info['worst_joint_name']} 预测峰值 {info['max_joint_vel_nominal']:.2f}→{info['max_joint_vel_final']:.2f} rad/s）")
        except Exception:
            pass
    if not controller.move_to_traj(*grasp6d, duration=dur_grasp):
        print("[Grasp] Grasp IK failed")
        return {"status": "ik_failed", "ok": False, "wrap_res": None, "grasp6d": grasp6d}
    _wait_motion(controller, dur_grasp)

    wrap_res: Optional[dict[str, Any]] = None
    if pre_close_check is not None:
        if wrap_informative:
            try:
                wrap_res = pre_close_check(grasp6d, wrap_informative=True)
            except TypeError:
                wrap_res = pre_close_check(grasp6d)
        else:
            wrap_res = pre_close_check(grasp6d)
        if stop_hook is None and wrap_res is not None and not wrap_res["pass"]:
            print("[Grasp][WARN] wrap check 未通过，不闭合")
            return {"status": "wrap_check_fail", "ok": False, "wrap_res": wrap_res, "grasp6d": grasp6d}

    if stop_hook is not None:
        # --stop: hold rigidly at the grasp pose with the gripper open, let the
        # operator inspect, then back out along the approach before going ready.
        print("[Grasp] --stop: holding at grasp pose, gripper stays open")
        retreat6d = stop_hook(grasp6d, pre6d)
        ready_ok = _retreat_to_ready(
            controller,
            grasp_driver,
            ready_cfg,
            grasp6d,
            pre6d,
            retreat6d,
            pregrasp_offset_m,
        )
        if held_out is not None and not ready_ok:
            held_out.append(True)
        return {"status": "stop_hook", "ok": False, "wrap_res": wrap_res,
                "grasp6d": grasp6d, "held_low": not ready_ok}

    print("[Grasp] Closing")
    ok = bool(grasp_driver.grasp())
    print("[Grasp] Holding object" if ok else "[Grasp] Empty grasp")
    return {
        "status": "holding" if ok else "empty_grasp",
        "ok": ok,
        "wrap_res": wrap_res,
        "grasp6d": grasp6d,
    }


def _wait_retry_confirm(
    *,
    key_poll: Optional[Callable[[], int]] = None,
    estop_check: Callable[[], None] = _estop_check,
    cam: Any = None,
    window_name: str = "Main - Ordinary Grasp",
    display_scale: float = 0.5,
) -> str:
    """Wait indefinitely with motors holding until Enter/G confirm or C/Esc abort."""
    while True:
        estop_check()
        if key_poll is not None:
            raw_key = int(key_poll())
        else:
            if cam is not None:
                try:
                    frame, _ = cam.get_frame()
                except Exception:
                    frame = None
                if frame is not None:
                    disp = frame.copy()
                    cv2.putText(
                        disp,
                        "RETRY READY: Enter/G = descend & grasp | C/Esc = abort & ready",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 215, 255),
                        2,
                    )
                    if display_scale != 1.0:
                        disp = cv2.resize(
                            disp, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_AREA
                        )
                    cv2.imshow(window_name, disp)
            raw_key = int(cv2.waitKey(30))
        if raw_key < 0:
            continue
        k = raw_key & 0xFF
        if k in (13, 10, ord("g"), ord("G")):
            return "confirm"
        if k in (ord("c"), ord("C"), 27):
            return "abort"


def _retry_grasp(
    *,
    trigger: str,
    attempt1_grasp6d: tuple[float, ...],
    attempt1_pre6d: tuple[float, ...],
    attempt1_base_z: float,
    attempt1_base_pre_z: float,
    attempt1_dz_tilt: float,
    attempt1_wrap_res: Optional[dict[str, Any]],
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    ready_cfg: dict[str, Any],
    retry_cfg: RetryConfig,
    servo_ctx: ServoContext,
    vs_cfg: ServoConfig,
    insertion_depth_m: float,
    session_dir: Path,
    obj_top_xyz: Optional[Any] = None,
    attempt1_servo_result: Optional[Any] = None,
    pregrasp_offset_m: float = 0.08,
    cam: Any = None,
    window_name: str = "Main - Ordinary Grasp",
    display_scale: float = 0.5,
    key_poll: Optional[Callable[[], int]] = None,
    estop_check: Callable[[], None] = _estop_check,
    held_out: Optional[list] = None,
) -> bool:
    """Close-range grasp retry loop implementing the RetryState state machine."""
    state = RetryState(
        attempt=1,
        phase="closed_low",
        trigger=trigger,
        closes=1 if trigger == "empty_grasp" else 0,
        used_norm_m=0.0,
    )
    attempts_log: list[dict[str, Any]] = [
        {
            "attempt": 1,
            "outcome": trigger,
            "grasp6d": [float(v) for v in attempt1_grasp6d],
            "wrap_check": attempt1_wrap_res,
        }
    ]
    total_offset = np.zeros(3, dtype=np.float64)
    if attempt1_servo_result is not None and getattr(attempt1_servo_result, "offset", None):
        for i, val in enumerate(attempt1_servo_result.offset[:3]):
            total_offset[i] = float(val)

    cur_grasp6d = attempt1_grasp6d
    cur_pre6d = attempt1_pre6d
    cur_base_z = float(attempt1_base_z)
    orig_half_span = float(servo_ctx.finger_half_span_m)
    final_status = trigger
    final_holding = False
    should_move_ready = True
    attempt_num = 1
    current_entry: dict[str, Any] = {}
    pending_servo_res: Any = None
    pending_opening_m = FULL_OPEN_M
    pending_open_reason = "uncalibrated_full_open"
    pending_wrap_info = False
    pending_dz_tilt = float(attempt1_dz_tilt)
    pending_grasp6d = cur_grasp6d

    try:
        while True:
            act = next_action(state, retry_cfg)
            if act == "return_ready":
                if state.abort_reason is not None:
                    final_status = state.abort_reason
                break

            if act == "retreat_keep_gripper":
                print(
                    f"[Retry] 后退至预抓取位（保持夹爪当前状态不张开）"
                    f" xyz=({cur_pre6d[0]:+.3f},{cur_pre6d[1]:+.3f},{cur_pre6d[2]:+.3f})"
                )
                if controller.move_to_traj(*cur_pre6d, duration=1.5):
                    _wait_motion(controller, 1.5)
                    state.phase = "at_pregrasp_unopened"
                else:
                    chk = _lift_ik_check(controller)
                    alt6d = None
                    if chk is not None:
                        cur_tcp6d = tuple(float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose()))
                        alt6d = _feasible_lift6d(chk[0], chk[1], cur_tcp6d, pregrasp_offset_m)
                    if alt6d is not None and controller.move_to_traj(*alt6d, duration=1.5):
                        _wait_motion(controller, 1.5)
                    state.abort_reason = "retreat_ik_failed"
                    final_status = "retreat_ik_failed"
                    print("[Retry][WARN] 后退至预抓取位 IK 失败，终止重试并归位")
                continue

            if act == "open_full":
                attempt_num = state.attempt + 1
                current_entry = {
                    "attempt": attempt_num,
                    "servo_dir": f"attempt_{attempt_num}/servo",
                }
                print(f"[Retry] Attempt {attempt_num}: 预抓取位全开夹爪 ({FULL_OPEN_M:.3f} m)")
                grasp_driver.open_gripper(FULL_OPEN_M)
                state.phase = "open_full"
                continue

            if act == "re_servo":
                remain = float(retry_cfg.total_correction_cap_m) - state.used_norm_m
                if remain < 1e-4:
                    state.abort_reason = "cap_reached"
                    final_status = "cap_reached"
                    current_entry["outcome"] = "cap_reached"
                    attempts_log.append(current_entry)
                    print("[Retry][WARN] 重试累计修正量已达上限，终止重试并归位")
                    continue

                attempt_servo_dir = session_dir / f"attempt_{attempt_num}" / "servo"
                attempt_logger = ServoLogger(attempt_servo_dir)
                vs_attempt = _dc_replace(
                    vs_cfg,
                    cumulative_limit_m=min(float(vs_cfg.cumulative_limit_m), remain),
                )
                cur_obj_top = (
                    (np.asarray(obj_top_xyz, dtype=np.float64).reshape(3) + total_offset)
                    if obj_top_xyz is not None
                    else None
                )
                pending_servo_res = run_visual_servo(
                    servo_ctx,
                    vs_attempt,
                    grasp6d=cur_grasp6d,
                    pre6d=cur_pre6d,
                    insertion_depth_m=insertion_depth_m,
                    logger=attempt_logger,
                    z_lift_m=pending_dz_tilt,
                    object_top_xyz=cur_obj_top,
                )
                current_entry["servo_reason"] = pending_servo_res.reason.value
                current_entry["last_jaw_width_m"] = pending_servo_res.last_jaw_width_m
                current_entry["last_pick_conf"] = pending_servo_res.last_pick_conf

                if pending_servo_res.reason in (Termination.FEEDBACK_LOST, Termination.ESTOP_INACTIVE):
                    state.abort_reason = pending_servo_res.reason.value
                    final_status = pending_servo_res.reason.value
                    current_entry["outcome"] = pending_servo_res.reason.value
                    attempts_log.append(current_entry)
                    should_move_ready = False
                    print(f"[Retry][ERROR] 伺服安全中止 ({pending_servo_res.reason.value})，原地刚性保持")
                    continue

                if pending_servo_res.reason in (
                    Termination.TARGET_LOST,
                    Termination.FRAME_FAILED,
                    Termination.IK_FAILED,
                ):
                    reason_str = f"servo_{pending_servo_res.reason.value}"
                    state.abort_reason = reason_str
                    final_status = reason_str
                    current_entry["outcome"] = reason_str
                    attempts_log.append(current_entry)
                    print(f"[Retry][WARN] 重试伺服中止 ({reason_str})，退回 ready")
                    continue

                raw_off = np.zeros(3, dtype=np.float64)
                for i, val in enumerate(pending_servo_res.offset[:3]):
                    raw_off[i] = float(val)
                capped_off, new_used, was_capped = cap_retry_offset(
                    raw_off, state.used_norm_m, retry_cfg.total_correction_cap_m
                )
                if was_capped and float(np.linalg.norm(capped_off)) < 1e-4 and float(np.linalg.norm(raw_off)) > 1e-3:
                    state.abort_reason = "cap_reached"
                    final_status = "cap_reached"
                    current_entry["offset_m"] = [0.0, 0.0, 0.0]
                    current_entry["offset_capped"] = True
                    current_entry["used_norm_m"] = float(state.used_norm_m)
                    current_entry["outcome"] = "cap_reached"
                    attempts_log.append(current_entry)
                    print("[Retry][WARN] 重试累计修正量触及上限，退回 ready")
                    continue

                state.used_norm_m = new_used
                total_offset = total_offset + capped_off
                cur_base_z = cur_base_z + float(capped_off[2])
                cur_grasp6d = (
                    cur_grasp6d[0] + float(capped_off[0]),
                    cur_grasp6d[1] + float(capped_off[1]),
                    cur_base_z + pending_dz_tilt,
                    cur_grasp6d[3],
                    cur_grasp6d[4],
                    cur_grasp6d[5],
                )
                cur_pre6d = (
                    cur_pre6d[0] + float(capped_off[0]),
                    cur_pre6d[1] + float(capped_off[1]),
                    cur_pre6d[2] + float(capped_off[2]),
                    cur_pre6d[3],
                    cur_pre6d[4],
                    cur_pre6d[5],
                )
                current_entry["offset_m"] = [float(v) for v in capped_off[:3]]
                current_entry["offset_capped"] = bool(was_capped)
                current_entry["used_norm_m"] = float(state.used_norm_m)
                state.phase = "servoed"
                continue

            if act == "open_target_width":
                pending_opening_m, pending_open_reason, pending_wrap_info = plan_jaw_opening(
                    None if pending_servo_res is None else pending_servo_res.last_jaw_width_m,
                    retry_cfg.jaw_margin_m,
                    retry_cfg.min_open_m,
                    FULL_OPEN_M,
                )
                current_entry["opening_m"] = float(pending_opening_m)
                current_entry["opening_reason"] = pending_open_reason
                current_entry["wrap_informative"] = bool(pending_wrap_info)
                print(
                    f"[Retry] Attempt {attempt_num}: 调整夹爪开口 -> "
                    f"{pending_opening_m * 1000:.1f} mm ({pending_open_reason})"
                )
                if abs(pending_opening_m - FULL_OPEN_M) > 1e-6:
                    grasp_driver.open_gripper(distance_m=pending_opening_m)
                state.phase = "jaw_set"
                continue

            if act == "wait_confirm":
                _, _, _, rxg, ryg, rzg = cur_grasp6d
                y_axis = pose6d_to_mat4(0, 0, 0, rxg, ryg, rzg)[:3, 1]
                raw_dz = tilt_raise_m(pending_opening_m / 2.0, float(y_axis[2]))
                pending_dz_tilt = raw_dz if raw_dz > 1e-4 else 0.0
                pending_grasp6d = (
                    cur_grasp6d[0],
                    cur_grasp6d[1],
                    cur_base_z + pending_dz_tilt,
                    rxg,
                    ryg,
                    rzg,
                )
                current_entry["tilt_raise_m"] = float(pending_dz_tilt)
                current_entry["grasp6d"] = [float(v) for v in pending_grasp6d]

                off_vec = current_entry.get("offset_m", [0.0, 0.0, 0.0])
                conf_val = None if pending_servo_res is None else pending_servo_res.last_pick_conf
                conf_str = f"{conf_val:.3f}" if conf_val is not None else "N/A"
                print(
                    f"[Retry] 方案就绪 (attempt={attempt_num}): opening={pending_opening_m * 1000:.1f}mm "
                    f"({pending_open_reason}) offset=({off_vec[0] * 1000:+.1f},{off_vec[1] * 1000:+.1f})mm "
                    f"used={state.used_norm_m * 1000:.1f}/{retry_cfg.total_correction_cap_m * 1000:.1f}mm "
                    f"rpy=({rxg:+.3f},{ryg:+.3f},{rzg:+.3f}) tilt_z={pending_dz_tilt * 1000:.1f}mm conf={conf_str}"
                )
                print("[Retry] 原地刚性保持中 — 按 Enter 或 G 确认下探闭爪，按 C 或 Esc 放弃并回 ready")
                decision = _wait_retry_confirm(
                    key_poll=key_poll,
                    estop_check=estop_check,
                    cam=cam,
                    window_name=window_name,
                    display_scale=display_scale,
                )
                current_entry["confirm"] = decision
                if decision == "confirm":
                    state.confirmed = True
                    state.phase = "awaiting_confirm"
                else:
                    state.confirmed = False
                    state.abort_reason = "operator_abort"
                    final_status = "operator_abort"
                    current_entry["outcome"] = "operator_abort"
                    attempts_log.append(current_entry)
                    state.phase = "awaiting_confirm"
                    print("[Retry] 操作员取消重试，返回 ready")
                continue

            if act == "descend_and_close":
                state.attempt = attempt_num
                servo_ctx.finger_half_span_m = float(pending_opening_m) / 2.0

                def _attempt_pre_close(g6d: tuple[float, ...], *, wrap_informative: bool = False) -> Optional[dict[str, Any]]:
                    attempt_ref = (
                        (np.asarray(obj_top_xyz, dtype=np.float64).reshape(3) + total_offset)
                        if obj_top_xyz is not None
                        else None
                    )
                    wres = wrap_check(
                        servo_ctx,
                        vs_cfg,
                        grasp6d=g6d,
                        insertion_depth_m=insertion_depth_m,
                        logger=attempt_logger,
                        z_lift_m=float(pending_dz_tilt),
                        object_top_xyz=attempt_ref,
                        pixel_wrap_informative_only=bool(wrap_informative),
                    )
                    if pending_servo_res is not None:
                        attempt_logger.write_summary(pending_servo_res, wrap=wres)
                    return wres

                close_res = _attempt_close(
                    controller,
                    grasp_driver,
                    pending_grasp6d,
                    pre6d=cur_pre6d,
                    ready_cfg=ready_cfg,
                    pregrasp_offset_m=pregrasp_offset_m,
                    stop_hook=None,
                    pre_close_check=_attempt_pre_close,
                    wrap_informative=pending_wrap_info,
                    held_out=held_out,
                )
                outcome = str(close_res["status"])
                current_entry["wrap_check"] = close_res.get("wrap_res")
                current_entry["outcome"] = outcome
                attempts_log.append(current_entry)
                cur_grasp6d = pending_grasp6d

                if outcome == "holding":
                    final_status = "holding"
                    final_holding = True
                    break
                if outcome == "ik_failed":
                    state.abort_reason = "grasp_ik_failed"
                    final_status = "grasp_ik_failed"
                    break
                if outcome == "empty_grasp":
                    state.closes += 1
                    state.trigger = "empty_grasp"
                    state.phase = "closed_low"
                    state.confirmed = False
                    final_status = "empty_grasp"
                    continue
                if outcome == "wrap_check_fail":
                    state.trigger = "wrap_check_fail"
                    state.phase = "closed_low"
                    state.confirmed = False
                    final_status = "wrap_check_fail"
                    continue
                final_status = outcome
                break

        if should_move_ready:
            if final_status == "wrap_check_fail":
                if not _retreat_to_ready(
                    controller,
                    grasp_driver,
                    ready_cfg,
                    cur_grasp6d,
                    cur_pre6d,
                    None,
                    pregrasp_offset_m,
                ) and held_out is not None:
                    held_out.append(True)
            else:
                print("[Grasp] Return ready")
                _move_ready(controller, ready_cfg)
        elif held_out is not None:
            # servo safety abort (feedback lost / estop inactive) — the arm
            # is deliberately held wherever it is; mounting J1-free
            # compliance here would be just as wrong as at the low pose.
            held_out.append(True)
        return final_holding
    except EStopAbort:
        final_status = "estop"
        state.abort_reason = "estop"
        raise
    finally:
        servo_ctx.finger_half_span_m = orig_half_span
        try:
            session_dir.mkdir(parents=True, exist_ok=True)
            log_payload = {
                "enabled": bool(retry_cfg.enabled),
                "max_retries": int(retry_cfg.max_retries),
                "trigger": trigger,
                "total_correction_cap_m": float(retry_cfg.total_correction_cap_m),
                "cap_source": retry_cfg.cap_source,
                "jaw_margin_m": retry_cfg.jaw_margin_m,
                "min_open_m": retry_cfg.min_open_m,
                "used_norm_m": float(state.used_norm_m),
                "final_status": final_status,
                "abort_reason": state.abort_reason,
                "attempts": attempts_log,
            }
            (session_dir / "retry_log.json").write_text(
                json.dumps(log_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[Retry][WARN] 写入 retry_log.json 失败: {exc}")


def _execute_grasp(
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    ready_cfg: dict[str, Any],
    dry_run: bool,
    table_z_m: float = 0.04,
    pregrasp_offset_m: float = 0.08,
    finger_half_span_m: float = 0.0,
    tabletop_rpy: Optional[tuple[float, float, float]] = None,
    stop_hook: Optional[Callable[[tuple[float, ...], tuple[float, ...]], None]] = None,
    pregrasp_adjust_hook: Optional[Callable[..., Optional[tuple[float, ...]]]] = None,
    pre_close_check: Optional[Callable[..., Optional[dict[str, Any]]]] = None,
    retry_runner: Optional[Callable[..., bool]] = None,
    max_joint_vel: float = 0.9,
    held_out: Optional[list] = None,
) -> bool:
    xg, yg, zg, rxg, ryg, rzg = grasp6d
    xp, yp, zp, rxp, ryp, rzp = pre6d

    print(f"[Grasp] pregrasp  xyz=({xp:+.3f},{yp:+.3f},{zp:+.3f})  rpy=({rxp:+.3f},{ryp:+.3f},{rzp:+.3f})")
    print(f"[Grasp] grasp     xyz=({xg:+.3f},{yg:+.3f},{zg:+.3f})  rpy=({rxg:+.3f},{ryg:+.3f},{rzg:+.3f})")

    # Hand-eye + tool-x approach can map a table object above the hover pose
    # (last run: grasp z=+0.564 while ready z=0.3). For tabletop pick, drop
    # straight down onto table_z. Orientation: the base-frame path's own yaw
    # (tabletop_rpy) keeps the object's short axis; otherwise legacy behaviour
    # reuses the ready orientation.
    table_ceiling = float(table_z_m) + 0.10
    if zg > table_ceiling or zg > zp + 1e-6:
        if tabletop_rpy is not None:
            rx_c, ry_c, rz_c = (float(v) for v in tabletop_rpy)
            rpy_src = "base-frame grasp rpy (keeps object short-axis yaw)"
        else:
            rx_c = float(ready_cfg.get("roll", 0.0))
            ry_c = float(ready_cfg.get("pitch", 0.7))
            rz_c = float(ready_cfg.get("yaw", 0.0))
            rpy_src = "ready rpy"
        zg_new = float(table_z_m)
        zp_new = zg_new + float(pregrasp_offset_m)
        print(
            "[Grasp] Tabletop correction: target is above the table "
            f"(grasp z={zg:+.3f} m). Keeping xy=({xg:+.3f},{yg:+.3f}), "
            f"set grasp z={zg_new:+.3f}, pregrasp z={zp_new:+.3f}, "
            f"and use {rpy_src} so the arm descends instead of reaching up."
        )
        zg, zp = zg_new, zp_new
        xp, yp = xg, yg
        rxg, ryg, rzg = rx_c, ry_c, rz_c
        rxp, ryp, rzp = rx_c, ry_c, rz_c
        print(f"[Grasp] corrected pregrasp xyz=({xp:+.3f},{yp:+.3f},{zp:+.3f})  rpy=({rxp:+.3f},{ryp:+.3f},{rzp:+.3f})")
        print(f"[Grasp] corrected grasp    xyz=({xg:+.3f},{yg:+.3f},{zg:+.3f})  rpy=({rxg:+.3f},{ryg:+.3f},{rzg:+.3f})")

    base_zg = zg
    base_zp = zp
    dz_tilt = 0.0
    if finger_half_span_m > 0.0:
        # Opening direction is tool-Y. When it is not horizontal (roll on a
        # tilted tool), one fingertip sits lower by half_span * |Y_z|.
        # Raise the target by that amount so the lower finger clears the table.
        y_axis = pose6d_to_mat4(0, 0, 0, rxg, ryg, rzg)[:3, 1]
        dz = tilt_raise_m(finger_half_span_m, float(y_axis[2]))
        if dz > 1e-4:
            dz_tilt = dz
            zg += dz
            zp += dz
            print(f"[Grasp] tilt compensation: finger axis z={y_axis[2]:+.2f}, raise {dz*100:.1f} cm -> grasp z={zg:+.3f}, pregrasp z={zp:+.3f}")

    if dry_run:
        print("[Grasp] dry run; skip motion")
        return False

    print("[Grasp] Open gripper")
    grasp_driver.open_gripper()

    print("[Grasp] Move to pregrasp")
    dur_pre = 2.0
    if hasattr(controller, "_model") and getattr(controller, "_running", False):
        try:
            q_seed = _read_arm_joint_positions(controller)
            ik_check = make_controller_ik_check(controller)
            T_start = grasp_driver.get_tcp_pose() if (grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose")) else pose6d_to_mat4(xp, yp, zp, rxp, ryp, rzp)
            T_goal = pose6d_to_mat4(xp, yp, zp, rxp, ryp, rzp)
            safe_dur, info = plan_safe_duration(ik_check, q_seed, T_start, T_goal, nominal_s=2.0, max_joint_vel=max_joint_vel)
            if safe_dur is None:
                print("[Grasp] Pregrasp safe duration IK check failed")
                return False
            dur_pre = safe_dur
            if info.get("extended"):
                print(f"[Motion] 预抓取移动延长 {info['nominal_duration_s']:.1f}→{info['duration_s']:.1f} s（{info['worst_joint_name']} 预测峰值 {info['max_joint_vel_nominal']:.2f}→{info['max_joint_vel_final']:.2f} rad/s）")
        except Exception:
            pass
    if not controller.move_to_traj(xp, yp, zp, rxp, ryp, rzp, duration=dur_pre):
        print("[Grasp] Pregrasp IK failed")
        return False
    _wait_motion(controller, dur_pre)

    # G3 / wrist visual servo at the pregrasp pose.
    if pregrasp_adjust_hook is not None:
        try:
            d = pregrasp_adjust_hook(
                xg,
                yg,
                zg=zg,
                pre6d=(xp, yp, zp, rxp, ryp, rzp),
                grasp6d=(xg, yg, zg, rxg, ryg, rzg),
                dz_tilt=dz_tilt,
            )
        except EStopAbort:
            raise
        except ServoAbort as exc:
            print(f"[Grasp][ERROR] 伺服安全中止 ({exc.reason.value})，保持当前构型，不下降、不闭爪")
            return False
        except Exception as exc:
            print(f"[Grasp] pregrasp adjust failed: {exc}")
            d = None
        if d is not None:
            xg += d[0]
            yg += d[1]
            xp += d[0]
            yp += d[1]
            dz_msg = ""
            if len(d) >= 3:
                zg += d[2]
                zp += d[2]
                base_zg += d[2]
                base_zp += d[2]
                dz_msg = f" dz={d[2]*1000:+.1f}mm"
            print(f"[Grasp] pregrasp adjust applied: dx={d[0]*1000:+.1f}mm dy={d[1]*1000:+.1f}mm{dz_msg}")

    held = held_out if held_out is not None else []
    attempt_res = _attempt_close(
        controller,
        grasp_driver,
        (xg, yg, zg, rxg, ryg, rzg),
        pre6d=(xp, yp, zp, rxp, ryp, rzp),
        ready_cfg=ready_cfg,
        pregrasp_offset_m=pregrasp_offset_m,
        stop_hook=stop_hook,
        pre_close_check=pre_close_check,
        wrap_informative=False,
        max_joint_vel=max_joint_vel,
        held_out=held,
    )
    status = str(attempt_res["status"])
    if status in ("stop_hook", "ik_failed"):
        return False

    if status in ("empty_grasp", "wrap_check_fail") and retry_runner is not None and stop_hook is None:
        return bool(
            retry_runner(
                trigger=status,
                attempt1_grasp6d=(xg, yg, zg, rxg, ryg, rzg),
                attempt1_pre6d=(xp, yp, zp, rxp, ryp, rzp),
                attempt1_base_z=base_zg,
                attempt1_base_pre_z=base_zp,
                attempt1_dz_tilt=dz_tilt,
                attempt1_wrap_res=attempt_res.get("wrap_res"),
                held_out=held,
            )
        )

    if status == "wrap_check_fail":
        if not _retreat_to_ready(
            controller,
            grasp_driver,
            ready_cfg,
            (xg, yg, zg, rxg, ryg, rzg),
            (xp, yp, zp, rxp, ryp, rzp),
            None,
            pregrasp_offset_m,
        ):
            held.append(True)
        return False

    print("[Grasp] Return ready")
    _move_ready(controller, ready_cfg)
    return bool(attempt_res["ok"])


def _reobserve(
    controller: RebotArmEndPose,
    cam: Any,
    model: Any,
    grasp_driver: GraspDriver,
    yolo_opts: dict[str, Any],
    K: np.ndarray,
    depth_quantile: float,
    obj_est: np.ndarray,
    cls_name: str,
    T_hand_eye: np.ndarray,
    cfg: dict[str, Any],
    reobs: dict[str, Any],
) -> dict[str, Any]:
    """G2: move the camera to a pose whose optical axis crosses `obj_est` at
    cam_dist_m, re-detect, and re-associate by class + predicted pixel.

    Returns a record dict. record["used"] is True only when the second
    observation succeeded; on any failure the caller keeps the first
    detection (record["reason"] explains why).
    """
    obs6d = observe_pose_for(obj_est, float(reobs.get("cam_dist_m", 0.27)), T_hand_eye)
    rec: dict[str, Any] = {"observe6d": obs6d, "used": False}
    if not controller.move_to_traj(*obs6d, duration=2.0):
        rec["reason"] = "observe_ik_failed"
        return rec
    _wait_motion(controller, 2.0)
    c2, d2 = cam.get_frame()
    if c2 is None or d2 is None:
        rec["reason"] = "frame_capture_failed"
        return rec
    res2 = model.predict(
        c2,
        verbose=False,
        device=yolo_opts.get("device", "cpu"),
        conf=float(yolo_opts.get("conf", 0.25)),
        iou=float(yolo_opts.get("iou", 0.45)),
    )
    grasps2 = estimate_grasps(res2, d2, K, depth_quantile=depth_quantile)
    T2 = _cam_to_base(T_hand_eye, grasp_driver, cfg)
    pred_px = predict_pixel(obj_est, T2, K)
    pick = reassociate_grasp(
        grasps2,
        cls_name,
        pred_px,
        float(reobs.get("max_reassoc_px", 80.0)),
        any_class=True,
    )
    if pick is None:
        rec["reason"] = "assoc_lost"
        rec["predicted_px"] = pred_px
        return rec
    rec.update(
        used=True,
        best=pick,
        color=c2,
        depth=d2,
        grasps=grasps2,
        results=res2,
        T_cam2base=T2,
        reassoc_px=(math.hypot(pick.center_px[0] - pred_px[0], pick.center_px[1] - pred_px[1])
                    if pred_px is not None else None),
    )
    return rec


def _fit_plane_and_correct(
    snap_depth: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    grasps: list[GraspPose],
    table_z_m: float,
    grasp_cfg: dict[str, Any],
) -> tuple[np.ndarray, Optional[dict[str, Any]], dict[str, Any]]:
    """H2: RANSAC the table in this frame (excluding all detection masks) and
    correct T_cam2base so its normal is +Z / its height is table_z_m."""
    excl: Optional[np.ndarray] = None
    for g in grasps:
        m = getattr(g, "mask", None)
        if m is not None:
            b = np.asarray(m) > 0
            excl = b if excl is None else (excl | b)
    plane = fit_table_plane_base(
        snap_depth,
        K,
        T_cam2base,
        exclude_mask=excl,
        min_inliers=int(grasp_cfg.get("plane_correction_min_inliers", 5000)),
    )
    if plane is None:
        return T_cam2base, None, {"applied": False, "reason": "fit_failed_or_sparse"}
    T_new, corr = apply_plane_correction(
        T_cam2base,
        plane,
        table_z_m,
        max_tilt_deg=float(grasp_cfg.get("plane_correction_max_tilt_deg", 5.0)),
    )
    return T_new, plane, corr


def _render_display(
    image: np.ndarray,
    grasps: list[GraspPose],
    best: Optional[GraspPose],
    status_text: str,
    *,
    T_cam2base: Optional[np.ndarray] = None,
    j1_limits: Optional[tuple[float, float]] = None,
    j1_margin_rad: float = 0.0,
) -> np.ndarray:
    display = image.copy()
    for grasp in grasps:
        draw_grasp(display, grasp)
        if T_cam2base is not None and getattr(grasp, "is_valid", False) and hasattr(grasp, "position"):
            p = T_cam2base[:3, :3] @ np.asarray(grasp.position, dtype=np.float64) + T_cam2base[:3, 3]
            needed_rad = j1_needed_rad((p[0], p[1]))
            needed_deg = math.degrees(needed_rad)
            is_j1_out = False
            if j1_limits is not None:
                margin = j1_reach_margin_rad((p[0], p[1]), j1_limits[0], j1_limits[1])
                is_j1_out = bool(margin < j1_margin_rad)

            x1, y1, x2, y2 = grasp.bbox_xyxy
            if is_j1_out:
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 2)
                j1_text = f"J1:{needed_deg:+.1f} deg J1 OUT"
                t_color = (0, 0, 255)
            else:
                j1_text = f"J1:{needed_deg:+.1f} deg"
                t_color = (0, 255, 0)

            ty = max(15, y1 - 6)
            cv2.putText(display, j1_text, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, t_color, 1, cv2.LINE_AA)

    cv2.putText(display, status_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    if best is not None:
        x_m, y_m, z_m = best.position.tolist()
        best_text = (
            f"best={best.class_name} conf={best.conf:.2f} "
            f"xyz=({x_m:+.3f},{y_m:+.3f},{z_m:+.3f}) jaw={best.jaw_width_m * 100:.1f}cm"
        )
        cv2.putText(
            display,
            best_text,
            (10, display.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (120, 255, 140),
            2,
        )
    return display


def get_max_joint_vel(cfg: dict[str, Any]) -> float:
    """Read max joint velocity limit (rad/s) following task §3.2.
    Checks robot.motion_limits.max_joint_vel_rad_s first; if null,
    falls back to ik_candidates.motion.exec_joint_vel (default 0.9)."""
    lim = cfg.get("robot", {}).get("motion_limits", {}) or {}
    val = lim.get("max_joint_vel_rad_s")
    if val is not None:
        return float(val)
    ik_motion = cfg.get("ik_candidates", {}).get("motion", {}) or {}
    return float(ik_motion.get("exec_joint_vel", 0.9))


def _print_best_grasp(grasp: GraspPose) -> None:
    tcp_rotation = canonicalize_parallel_gripper_tcp_rotation(grasp.tcp_rotation)
    print("\n[G] Best grasp:")
    print(f"  class={grasp.class_name} conf={grasp.conf:.3f}")
    print(f"  center_px={grasp.center_px} angle_deg={grasp.angle_deg:.2f}")
    print(f"  jaw_width_m={grasp.jaw_width_m:.4f} object_length_m={grasp.object_length_m:.4f}")
    print(f"  position_xyz={grasp.position.tolist()}")
    print(f"  grasp_rpy={rotation_matrix_to_euler_zyx(grasp.rotation).tolist()}")
    print(f"  tcp_rpy={rotation_matrix_to_euler_zyx(tcp_rotation).tolist()}")


def _tracking_report(target6d: tuple[float, ...], T_actual: np.ndarray) -> dict[str, Any]:
    """Commanded grasp pose vs FK of measured joints (execution error only)."""
    from utils.transforms import pose6d_to_mat4

    T_target = pose6d_to_mat4(*target6d)
    err = np.asarray(T_actual[:3, 3]) - T_target[:3, 3]
    R_err = T_target[:3, :3].T @ np.asarray(T_actual[:3, :3])
    rot_err_deg = math.degrees(math.acos(float(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0))))
    return {
        "target_xyz_m": T_target[:3, 3].tolist(),
        "actual_xyz_m": np.asarray(T_actual[:3, 3]).tolist(),
        "err_xyz_mm": (err * 1000.0).tolist(),
        "err_norm_mm": float(np.linalg.norm(err) * 1000.0),
        "rot_err_deg": rot_err_deg,
        "reach_xy_m": float(math.hypot(target6d[0], target6d[1])),
    }


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def _parse_teach_joints(spec: str) -> list[bool]:
    """'--teach-joints j1,j2,j4' → 6-bool mask over joint1..joint6.

    Accepts 'j2', 'joint2', or '2'. Bad input raises ValueError — never
    silently falls back to all joints (task book §4).
    """
    names = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    mask = [False] * 6
    parts = [p.strip().lower() for p in str(spec).split(",") if p.strip()]
    if not parts:
        raise ValueError("--teach-joints is empty")
    for p in parts:
        if p.startswith("joint"):
            key = p
        elif p.startswith("j") and p[1:].isdigit():
            key = "joint" + p[1:]
        elif p.isdigit():
            key = "joint" + p
        else:
            key = p
        if key not in names:
            raise ValueError(f"unknown joint {p!r} in --teach-joints")
        mask[names.index(key)] = True
    return mask


def _read_arm_joint_positions(controller: Any) -> np.ndarray:
    """Read current arm joint positions (rad) from RebotArmEndPose (reuses controller.rebotarm.get_state) or offline mock."""
    n = int(getattr(controller, "_n", 6))
    rebotarm = getattr(controller, "rebotarm", None)
    if rebotarm is not None and hasattr(rebotarm, "get_state"):
        return np.asarray(rebotarm.get_state(request_feedback=False)[0][:n], dtype=np.float64).copy()
    if hasattr(controller, "get_joint_positions"):
        return np.asarray(controller.get_joint_positions(), dtype=np.float64)[:n].copy()
    arm_group = getattr(controller, "_arm_group", None)
    if arm_group is not None and hasattr(arm_group, "get_positions"):
        return np.asarray(arm_group.get_positions(request_feedback=False)[:n], dtype=np.float64).copy()
    raise AttributeError("controller has no rebotarm.get_state or get_joint_positions")


def _create_free_j1_teach_lock(
    controller: Any,
    grasp_driver: Any,
    grasp_cfg: Optional[dict[str, Any]] = None,
    *,
    timeout_s: float = 120.0,
    table_z_fn: Any = None,
    log: Callable[[str], None] = print,
) -> TeachLock:
    """Create the shared J1-only always_follow TeachLock used by --free-j1 and table_span_measure."""
    from reBotArm_control_py.actuator import load_gravity_compensation_config

    gcfg = grasp_cfg or {}
    j1_mask = _parse_teach_joints("j1")
    kin = TeachKinematics.for_arm(grasp_driver._model, controller._n)
    teach_params = load_gravity_compensation_config("velocity_lock")
    j1_limits_lo = np.asarray(grasp_driver._model.lowerPositionLimit[: controller._n], dtype=np.float64).copy()
    j1_limits_hi = np.asarray(grasp_driver._model.upperPositionLimit[: controller._n], dtype=np.float64).copy()
    deep_kw: dict[str, Any] = {}
    dc_period = (getattr(grasp_driver, "_deep_check_cfg", None) or {}).get("period_ticks")
    if dc_period is not None:
        deep_kw["deep_check_period_ticks"] = int(dc_period)
    return TeachLock(
        n_joints=controller._n,
        kin=kin,
        hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
        hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
        params=teach_params,
        teach_mask=np.asarray(j1_mask, dtype=bool),
        joint_names=tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
        joint_lo=j1_limits_lo,
        joint_hi=j1_limits_hi,
        joint_limits_rad=(j1_limits_lo, j1_limits_hi),
        fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
        jaw_half_span_m=float(gcfg.get("finger_half_span_m", 0.04)),
        table_z_fn=table_z_fn,
        timeout_s=float(timeout_s),
        always_follow=True,
        log=log,
        **deep_kw,
    )


def _mount_free_j1(
    controller: Any,
    grasp_driver: Any,
    grasp_cfg: Optional[dict[str, Any]] = None,
    log: Callable[[str], None] = print,
) -> tuple[TeachLock, np.ndarray, float]:
    """Mount J1 always_follow TeachLock at ready pose and start compliant following."""
    q_ready = _read_arm_joint_positions(controller)
    session = _create_free_j1_teach_lock(
        controller,
        grasp_driver,
        grasp_cfg,
        timeout_s=float("inf"),
        log=log,
    )
    grasp_driver.attach_teach_lock(session)
    session.request_begin()
    return session, q_ready, time.monotonic()


def _stiffen_teach_lock(session: Any, controller: Any, grasp_driver: Any) -> Optional[np.ndarray]:
    """Request stiffen on an active TeachLock, wait for handover, detach lock, and preserve q_target."""
    handover: Optional[np.ndarray] = None
    if session is not None and getattr(session, "active", False):
        if hasattr(session, "request_stiffen"):
            session.request_stiffen()
        else:
            session.request_abort("stiffen")
        deadline = time.monotonic() + float(getattr(session, "_transition_duration", 0.5)) + 1.5
        while session.active and time.monotonic() < deadline:
            time.sleep(0.01)
        handover = session.take_handover()
        grasp_driver.attach_teach_lock(None)
        if handover is not None and hasattr(controller, "_q_target"):
            controller._q_target = handover.copy()
    elif session is not None and grasp_driver is not None:
        grasp_driver.attach_teach_lock(None)
    return handover


def _stiffen_j1_and_update_ready(
    session: Any,
    controller: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    q_ready_orig: Optional[np.ndarray],
    log: Callable[[str], None] = print,
) -> tuple[Optional[dict[str, Any]], bool]:
    """Stiffen J1, detach teach lock, and update ready pose via FK."""
    _stiffen_teach_lock(session, controller, grasp_driver)

    q_meas = _read_arm_joint_positions(controller)
    j1_lo = float(grasp_driver._model.lowerPositionLimit[0])
    j1_hi = float(grasp_driver._model.upperPositionLimit[0])
    end_margin_deg = get_end_margin_deg(cfg)
    end_margin_rad = math.radians(end_margin_deg)

    near_lo = (q_meas[0] - j1_lo) < end_margin_rad
    near_hi = (j1_hi - q_meas[0]) < end_margin_rad
    if near_lo or near_hi:
        log(
            f"[Free-J1][WARN] J1 接近限位 (离限位 < {end_margin_deg:.1f}°)，"
            f"已用当前角度更新 ready，请注意工作空间范围"
        )
    # 不 return，继续 FK 更新

    orig_q = q_ready_orig if q_ready_orig is not None else q_meas
    override_data = _update_ready_cfg_for_j1(
        j1_rad=float(np.clip(q_meas[0], j1_lo, j1_hi)),
        orig_j2_j6=orig_q[1:6],
        model=grasp_driver._model,
        n_joints=controller._n,
        ready_cfg=ready_cfg,
        log=log,
    )
    return override_data, True


def _decompose_teach_delta(
    T_taught: np.ndarray,
    T_ref: np.ndarray,
    obj_xy: tuple[float, float],
    q_taught: Optional[np.ndarray] = None,
    q_ref: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """§3 delta decomposition: base xyz + radial/tangential/vertical (mm, split
    along the object's azimuth) + tilt / jaw-level / yaw diffs (deg) + joints."""
    p_d = (np.asarray(T_taught[:3, 3]) - np.asarray(T_ref[:3, 3])) * 1000.0
    az = math.atan2(float(obj_xy[1]), float(obj_xy[0]))
    ca, sa = math.cos(az), math.sin(az)

    def _angles(T: np.ndarray) -> tuple[float, float, float]:
        tx, ty = T[:3, 0], T[:3, 1]
        tilt = math.degrees(math.acos(float(np.clip(-float(tx[2]), -1.0, 1.0))))
        jaw = math.degrees(math.asin(float(np.clip(abs(float(ty[2])), -1.0, 1.0))))
        yaw = math.atan2(float(ty[1]), float(ty[0]))
        return tilt, jaw, yaw

    t1, j1, y1 = _angles(T_taught)
    t0, j0, y0 = _angles(T_ref)
    # parallel gripper: +y / -y are the same grasp → yaw diff is mod-180
    yaw_diff = math.degrees((y1 - y0 + math.pi / 2) % math.pi - math.pi / 2)
    out: dict[str, Any] = {
        "xyz_mm": p_d.tolist(),
        "radial_mm": float(p_d[0] * ca + p_d[1] * sa),
        "tangential_mm": float(-p_d[0] * sa + p_d[1] * ca),
        "vertical_mm": float(p_d[2]),
        "tilt_diff_deg": float(t1 - t0),
        "jaw_off_level_diff_deg": float(j1 - j0),
        "yaw_diff_deg": float(yaw_diff),
    }
    if q_taught is not None and q_ref is not None:
        out["joint_diff_deg"] = np.degrees(np.asarray(q_taught) - np.asarray(q_ref)).tolist()
    return out


def _teach_retreat6d(T_taught: np.ndarray, pregrasp_offset_m: float) -> tuple[float, ...]:
    """Retreat pose = taught position backed out along the TAUGHT tool-x
    by pregrasp_offset_m, orientation unchanged (task book §1)."""
    from utils.transforms import mat4_to_pose6d

    T = np.asarray(T_taught, dtype=np.float64).copy()
    T[:3, 3] = np.asarray(T_taught[:3, 3]) - np.asarray(T_taught[:3, 0]) * float(pregrasp_offset_m)
    return tuple(float(v) for v in mat4_to_pose6d(T))


def _write_stop_info(record: dict[str, Any], out_dir: Path) -> None:
    (out_dir / "info.json").write_text(
        json.dumps(_to_jsonable(record), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _compute_alt_modes(
    teach_ctx: dict[str, Any],
    q_seed: np.ndarray,
) -> dict[str, Any]:
    """§3 alt_modes: recompute camera_ray / top_down / steepest grasp6d from
    the SAME snapshot — offline only, never executed."""
    from utils.transforms import transform_grasp_pose_to_base as _t2b

    out: dict[str, Any] = {}
    best = teach_ctx["best"]
    snap_depth = teach_ctx["snap_depth"]
    K = teach_ctx["K"]
    T2 = teach_ctx["T_cam2base"]
    gcfg = teach_ctx["grasp_cfg"]
    try:
        g, _p = _t2b(
            best.position, best.tcp_rotation, T2,
            teach_ctx["pregrasp_offset_m"],
            insertion_depth_m=teach_ctx["insertion_depth_m"],
        )
        out["camera_ray"] = {"grasp6d": [float(v) for v in g]}
    except Exception as exc:
        out["camera_ray"] = {"error": str(exc)}
    for mode in ("top_down", "steepest"):
        try:
            ik_check, q0 = None, None
            if mode == "steepest":
                # private model+data → no race with the 500 Hz control loop;
                # seed = the current measured joints (same-as-move_to_traj).
                ik_check, _ready_q = _ik_chain_for_plan(None, teach_ctx["ready_cfg"])
                q0 = np.asarray(q_seed, dtype=np.float64)
            g6, _p6, info = build_base_frame_grasp(
                best, snap_depth, K, T2,
                approach_mode=mode,
                measure_mode="top_surface",
                ready_pitch_rad=float(teach_ctx["ready_cfg"].get("pitch", 0.7)),
                fixed_pitch_rad=gcfg.get("fixed_pitch_rad"),
                pregrasp_offset_m=teach_ctx["pregrasp_offset_m"],
                insertion_depth_m=teach_ctx["insertion_depth_m"],
                table_z_m=teach_ctx["table_z_m"],
                min_base_z_m=float(gcfg.get("min_base_z_m", -0.01)),
                fingertip_clearance_m=float(gcfg.get("fingertip_clearance_m", 0.005)),
                top_band_m=float(gcfg.get("top_band_m", 0.008)),
                erode_px=int(gcfg.get("mask_erode_px", 3)),
                min_cloud_points=int(gcfg.get("min_cloud_points", 30)),
                ik_check=ik_check,
                q_seed=q0,
                steepest_max_tilt_deg=float(gcfg.get("steepest_max_tilt_deg", 40.0)),
                steepest_step_deg=float(gcfg.get("steepest_step_deg", 5.0)),
                steepest_square_ratio=float(gcfg.get("steepest_square_ratio", 1.3)),
                steepest_max_open_m=float(gcfg.get("steepest_max_open_m", 0.075)),
                fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
                table_plane=teach_ctx.get("table_plane"),
            )
            out[mode] = {"grasp6d": None if g6 is None else [float(v) for v in g6],
                         "info": None if info is None else {
                             "tilt_deg": info.get("tilt_deg"),
                             "tilt_dir": info.get("tilt_dir"),
                             "open_axis": info.get("open_axis"),
                             "rejected": info.get("rejected"),
                         }}
        except Exception as exc:
            out[mode] = {"error": str(exc)}
    return out


def _pick_taught_object(grasps: list, class_name: str):
    """Same-class detection with the highest confidence; the taught object
    fills most of the wrist view at this range."""
    cands = [g for g in grasps if getattr(g, "class_name", None) == class_name]
    if not cands:
        return None
    return max(cands, key=lambda g: float(getattr(g, "conf", 0.0)))


def _teach_close_grasp(
    cam: Any,
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    grasp6d: tuple[float, ...],
    teach_ctx: dict[str, Any],
    out_dir: Path,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Vision close-grasp at the held taught pose (requested): re-detect the
    taught object on the live wrist frame, micro-center the TCP on its
    measured base xy (bounded — vision refines the teach, never overrides
    it), then close the gripper and photograph the result. Missing/failed
    detection still closes at the taught pose — the human teach is truth."""
    rec: dict[str, Any] = {}
    record["teach"]["close_grasp"] = rec
    c3, d3 = cam.get_frame()
    if c3 is None or d3 is None:
        rec["reason"] = "frame_failed"
    else:
        T_now = grasp_driver.get_tcp_pose()
        res3 = teach_ctx["model"].predict(
            c3, verbose=False,
            device=teach_ctx["yolo_opts"].get("device", "cpu"),
            conf=float(teach_ctx["yolo_opts"].get("conf", 0.25)),
            iou=float(teach_ctx["yolo_opts"].get("iou", 0.45)),
        )
        grasps3 = estimate_grasps(res3, d3, teach_ctx["K"],
                                  depth_quantile=teach_ctx["depth_quantile"])
        T3 = _cam_to_base(teach_ctx["T_hand_eye"], grasp_driver, teach_ctx["cfg"])
        pick = _pick_taught_object(grasps3, teach_ctx["class_name"])
        rec["detected"] = pick is not None
        if pick is None:
            rec["reason"] = "not_detected"
        else:
            rec["conf"] = float(getattr(pick, "conf", 0.0))
            meas = None
            if getattr(pick, "mask", None) is not None:
                meas = measure_top_surface_base(d3, pick.mask, teach_ctx["K"], T3)
            if meas is not None:
                obj_x, obj_y, src = float(meas["x"]), float(meas["y"]), "top_surface"
            else:
                # depth unreliable at this range → RGB centroid at the known
                # object-top height (same fallback as the G3 path)
                top_z = float(grasp6d[2]) + float(teach_ctx["insertion_depth_m"])
                obj_x, obj_y = centroid_to_base_xy(pick.center_px, top_z, T3, teach_ctx["K"])
                src = "rgb_centroid"
            dx, dy = obj_x - float(T_now[0, 3]), obj_y - float(T_now[1, 3])
            n = math.hypot(dx, dy)
            max_adj = float(teach_ctx.get("close_grasp_max_adjust_m", 0.025))
            clipped = n > max_adj
            if clipped:
                dx, dy = dx / n * max_adj, dy / n * max_adj
            rec.update(obj_xy=[obj_x, obj_y], dx_m=dx, dy_m=dy,
                       clipped=clipped, source=src)
            if n > 1e-3:
                p6 = mat4_to_pose6d(np.asarray(T_now, dtype=np.float64))
                adj6d = (p6[0] + dx, p6[1] + dy, p6[2], p6[3], p6[4], p6[5])
                rec["moved"] = bool(controller.move_to_traj(*adj6d, duration=0.8))
                if rec["moved"]:
                    _wait_motion(controller, 1.0)
    # measured pose right before closing — this is the "initial grasp pose"
    # the operator means: where the block was actually picked, and where the
    # place step should return to.
    rec["close_pose6d"] = [float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose())]
    ok = bool(grasp_driver.grasp(timeout=5.0))
    rec["contact"] = ok
    cg, _ = cam.get_frame()
    if cg is not None:
        cv2.imwrite(str(out_dir / "gripped.jpg"), cg)
        rec["photo"] = "gripped.jpg"
    print(f"[Teach] close-grasp: detected={rec.get('detected')} "
          f"moved={rec.get('moved')} contact={ok}")
    _write_stop_info(record, out_dir)
    return rec


def _teach_carry_to_ready(
    controller: RebotArmEndPose,
    ready_cfg: dict[str, Any],
    lift6d: tuple[float, ...],
) -> bool:
    """Carry the just-gripped block to the ready pose: lift along the close
    pose's tool-x back-out first, then go ready. The gripper is never
    touched — the block stays held. False = lift IK failed, still at the
    grasp pose (do NOT attempt the long carry)."""
    print("[Teach] lifting + carrying block to ready")
    if not controller.move_to_traj(*lift6d, duration=1.5):
        print("[Teach] lift IK failed — holding at grasp pose")
        return False
    _wait_motion(controller, 1.5)
    _move_ready(controller, ready_cfg)
    return True


def _teach_release(
    cam: Any,
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    out_dir: Path,
    record: dict[str, Any],
    place6d: tuple[float, ...],
    lift6d: Optional[tuple[float, ...]],
    carried: bool,
) -> bool:
    """Place-back step: put the block back where it was picked. When the
    carry reached ready, retrace it ready -> lift6d -> place6d first; then
    open the gripper (open_gripper, not release_gripper — no re-clamp).
    False = a move failed and the block is still held; the caller keeps
    release_wait so the operator can retry."""
    if carried:
        if not controller.move_to_traj(*lift6d, duration=3.0):
            print("[Teach] place IK failed — still holding the block; press Q/C to retry")
            return False
        _wait_motion(controller, 3.0)
        if not controller.move_to_traj(*place6d, duration=1.5):
            print("[Teach] place IK failed — still holding the block; press Q/C to retry")
            return False
        _wait_motion(controller, 1.5)
    rec: dict[str, Any] = {
        "place6d": [float(v) for v in place6d],
        "lift6d": None if lift6d is None else [float(v) for v in lift6d],
        "carried": bool(carried),
    }
    grasp_driver.open_gripper()
    rec["released"] = True
    cr, _ = cam.get_frame()
    if cr is not None:
        cv2.imwrite(str(out_dir / "released.jpg"), cr)
        rec["photo"] = "released.jpg"
    record.setdefault("teach", {})["place"] = rec
    _write_stop_info(record, out_dir)
    print(f"[Teach] placed block back at grasp pose -> {out_dir.name}/released.jpg")
    return True


def _stop_inspection(
    cam: Any,
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    window_name: str,
    display_scale: float,
    record: dict[str, Any],
    out_dir: Path,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    teach_ctx: Optional[dict[str, Any]] = None,
) -> Optional[tuple[float, ...]]:
    """Hold at the grasp pose; save diagnostics; optional teach branch.

    teach_ctx (None ⇔ --teach off) carries the TeachLock construction args
    and the snapshot data needed for delta/alt_modes recording.
    Returns the retreat pose6d (the place-back lift after a carried place,
    else the taught tool-x retreat when a teach result exists, otherwise
    None → caller keeps the planned pregrasp).
    """
    time.sleep(0.5)
    n = len(controller._q_target)
    q_cmd = np.array(controller._q_target, dtype=np.float64)
    q_meas = np.asarray(controller.rebotarm.get_state(request_feedback=False)[0][:n], dtype=np.float64)
    T_stop = grasp_driver.get_tcp_pose()
    report = _tracking_report(grasp6d, T_stop)
    record.update(
        final_grasp6d=grasp6d,
        final_pregrasp6d=pre6d,
        tracking=report,
        q_cmd_rad=q_cmd,
        q_meas_rad=q_meas,
        q_err_deg=np.degrees(q_meas - q_cmd),
        T_stop_actual=T_stop,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    wrist_color, _ = cam.get_frame()
    if wrist_color is not None:
        cv2.imwrite(str(out_dir / "at_grasp.jpg"), wrist_color)
    _write_stop_info(record, out_dir)

    e = report["err_xyz_mm"]
    print(f"[Stop] reach_xy={report['reach_xy_m']:.3f} m")
    print(f"[Stop] target xyz={tuple(round(v, 4) for v in report['target_xyz_m'])}")
    print(f"[Stop] actual xyz={tuple(round(v, 4) for v in report['actual_xyz_m'])}")
    print(f"[Stop] FK tracking err = ({e[0]:+.1f},{e[1]:+.1f},{e[2]:+.1f}) mm  |{report['err_norm_mm']:.1f}| mm  rot={report['rot_err_deg']:.2f} deg")
    print(f"[Stop] joint err deg = {np.round(np.degrees(q_meas - q_cmd), 2).tolist()}")
    print(f"[Stop] saved -> {out_dir}")

    session: Optional[TeachLock] = None
    if teach_ctx is not None:
        session = TeachLock(
            n_joints=n,
            kin=teach_ctx["kin"],
            hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
            hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
            params=teach_ctx["params"],
            teach_mask=np.asarray(teach_ctx["mask"], dtype=bool),
            joint_names=teach_ctx["joint_names"],
            joint_lo=np.asarray(teach_ctx["joint_lo"], dtype=np.float64),
            joint_hi=np.asarray(teach_ctx["joint_hi"], dtype=np.float64),
            fingertip_beyond_tcp_m=float(teach_ctx["fingertip_beyond_tcp_m"]),
            jaw_half_span_m=float(teach_ctx["jaw_half_span_m"]),
            table_z_fn=teach_ctx["table_z_fn"],
            timeout_s=float(teach_ctx.get("timeout_s", 120.0)),
            log=print,
        )
        session.ref_pos = np.asarray(T_stop[:3, 3], dtype=np.float64)
        grasp_driver.attach_teach_lock(session)
        record.setdefault("teach_aborts", [])
        print("[Stop] Enter=start teach (hold the gripper first)  C/Space = back out  Q = record + grip + carry to ready (Q again = place back + quit)  Esc = quit")
    else:
        print("[Stop] Photograph the fingers vs object now. C/Space/Enter = back out, Q/Esc = back out and quit")

    retreat6d: Optional[tuple[float, ...]] = None
    stiff_2s_at: Optional[float] = None
    release_wait = False  # after close-grasp: block held, awaiting place-back confirm
    place6d = grasp6d     # release target = where the block was picked
    lift6d: Optional[tuple[float, ...]] = None  # straight-up lift above place6d (first Q)
    carried = False       # True once the block has ridden up to the ready pose
    hint = ""
    hint_until = 0.0

    def _finalize_teach() -> None:
        """Harvest session.result into record + rewrite info.json."""
        nonlocal retreat6d
        res = session.result
        if res is None:
            return
        if session.history:
            record["teach_history"] = session.history
        record["teach"] = res
        T_t = np.asarray(res["T_taught"], dtype=np.float64)
        obj_xy = (float(grasp6d[0]), float(grasp6d[1]))
        from utils.transforms import pose6d_to_mat4
        T_plan = pose6d_to_mat4(*grasp6d)
        qt = np.asarray(res["q_taught_rad"], dtype=np.float64)
        record["delta"] = {
            "delta_vs_actual": _decompose_teach_delta(T_t, T_stop, obj_xy, qt, q_meas),
            "delta_vs_planned": _decompose_teach_delta(T_t, T_plan, obj_xy, qt, q_cmd),
        }
        record["alt_modes"] = _compute_alt_modes(teach_ctx, q_meas)
        record["retreat6d"] = _teach_retreat6d(T_t, float(teach_ctx["pregrasp_offset_m"]))
        retreat6d = record["retreat6d"]
        _write_stop_info(record, out_dir)
        d = record["delta"]["delta_vs_actual"]
        print(f"[Teach] taught saved — Δ(actual) radial={d['radial_mm']:+.1f} tang={d['tangential_mm']:+.1f} vert={d['vertical_mm']:+.1f} mm")

    try:
        while True:
            frame, _ = cam.get_frame()
            if frame is not None:
                display = frame.copy()
                lines = [
                    "STOP @ grasp pose (gripper open)  C=continue  "
                    + ("Q=save+grip+carry  Enter=teach" if teach_ctx else "Q=back out+quit"),
                    f"FK err ({e[0]:+.0f},{e[1]:+.0f},{e[2]:+.0f}) mm  reach {report['reach_xy_m']:.3f} m",
                    f"log: {out_dir.name}",
                ]
                if release_wait:
                    lines = [f"HOLDING OBJECT @ {'ready' if carried else 'grasp pose'}  Q=place+quit  C=place+continue"]
                elif session is not None and session.active:
                    lines = [
                        f"TEACH {session.state}/{session.lock_status}  Enter=freeze+record  Esc=abort",
                        f"tip_z={session.fingertip_z if session.fingertip_z is not None else float('nan'):+.3f} m"
                        + (f"  delta={np.round(session.delta_vs_ref, 1).tolist()} mm" if session.delta_vs_ref is not None else ""),
                        ("!! " + session.warn_text) if session.warn_text else "",
                    ]
                if hint and time.monotonic() < hint_until:
                    lines.append(hint)
                for i, text in enumerate(lines):
                    if not text:
                        continue
                    cv2.putText(display, text, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
                if display_scale != 1.0:
                    display = cv2.resize(display, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_AREA)
                cv2.imshow(window_name, display)
            key = cv2.waitKey(30) & 0xFF
            _estop_check()  # Ctrl+Space while holding / teaching → unwind --stop

            # ---- teach session event harvest + deferred 2 s re-read ----
            if session is not None:
                for kind, pl in session.pop_events():
                    if kind == "abort":
                        record["teach_aborts"].append(pl)
                        print(f"[Teach] aborted: {pl['reason']} — stiffening back to hold")
                    elif kind == "stiffen_done":
                        c4, _ = cam.get_frame()
                        if c4 is not None:
                            cv2.imwrite(str(out_dir / "taught.jpg"), c4)
                        _finalize_teach()
                        stiff_2s_at = time.monotonic() + 2.0
                if stiff_2s_at is not None and time.monotonic() >= stiff_2s_at:
                    stiff_2s_at = None
                    q2 = np.asarray(
                        controller.rebotarm.get_state(request_feedback=False)[0][:n],
                        dtype=np.float64,
                    )
                    session.mark_q_stiff_2s(q2)
                    _finalize_teach()

            # ---- key routing (task book §1) ----
            if session is not None and session.active:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    # window closed mid-teach: never orphan a compliant arm
                    session.request_abort("window closed")
                elif key in (13, 10):  # Enter
                    ans = session.request_finish()
                    if ans == "not_locked":
                        hint = "[Teach] FOLLOWING — release and hold still first"
                        hint_until = time.monotonic() + 1.5
                    elif ans == "inactive":
                        hint = ""
                elif key == 27:
                    session.request_abort("esc")
            else:
                # STOP state. With --teach: Enter = start teach (first press),
                # Enter again while LOCKED = freeze+record. Backing out is
                # C/Space only; without --teach Enter keeps its old meaning.
                if teach_ctx is not None and key in (13, 10) and not release_wait:
                    if not session.wants_arm and session.request_begin():
                        print("[Teach] SOFTEN → hand-guide; Enter while LOCKED freezes+records, Esc aborts")
                elif cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), ord("Q"), 27):
                    if release_wait:
                        # second Q: put the block back where it was picked,
                        # then leave. A failed place keeps release_wait so
                        # Q/C can retry — unless the window is already gone
                        # (no one left to retry), which still quits below.
                        if _teach_release(cam, controller, grasp_driver, out_dir,
                                          record, place6d, lift6d, carried):
                            if lift6d is not None:
                                retreat6d = lift6d
                        elif key in (ord("q"), ord("Q"), 27):
                            continue
                    elif session is not None and session.result is not None:
                        # Q after a successful teach = evidence capture at the
                        # held taught pose (photo + joints + IK round-trip),
                        # then vision close-grasp and a carry up to the ready
                        # pose, awaiting the place-back confirm.
                        if stiff_2s_at is not None:
                            # deferred post-stiffen re-read still pending → take
                            # it now so teach.q_stiff_2s is populated
                            q2 = np.asarray(
                                controller.rebotarm.get_state(request_feedback=False)[0][:n],
                                dtype=np.float64,
                            )
                            session.mark_q_stiff_2s(q2)
                            stiff_2s_at = None
                        cq, _ = cam.get_frame()
                        if cq is not None:
                            cv2.imwrite(str(out_dir / "taught_quit.jpg"), cq)
                        q_quit = np.asarray(
                            controller.rebotarm.get_state(request_feedback=False)[0][:n],
                            dtype=np.float64,
                        )
                        T_quit = grasp_driver.get_tcp_pose()
                        rec = {
                            "photo": "taught_quit.jpg",
                            "q_meas_rad": q_quit.tolist(),
                            "q_meas_deg": np.degrees(q_quit).tolist(),
                            "T_tcp": T_quit.tolist(),
                        }
                        try:
                            # independent model → no race with the control loop;
                            # records whether the held pose re-solves cleanly
                            ik_check, _rq = _ik_chain_for_plan(None, teach_ctx["ready_cfg"])
                            q_ik = ik_check(np.asarray(T_quit, dtype=np.float64), q_quit)
                            rec["q_ik_rad"] = None if q_ik is None else np.asarray(q_ik).tolist()
                            if q_ik is not None:
                                rec["ik_vs_meas_deg"] = np.degrees(np.asarray(q_ik) - q_quit).tolist()
                        except Exception as exc:
                            rec["ik_error"] = str(exc)
                        record["teach"]["quit_capture"] = rec
                        (out_dir / "taught_pose.json").write_text(
                            json.dumps({
                                "source": "teach", "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "q_meas_rad": rec["q_meas_rad"], "q_meas_deg": rec["q_meas_deg"],
                                "q_ik_rad": rec.get("q_ik_rad"), "T_tcp": rec["T_tcp"],
                            }, ensure_ascii=False, indent=2))
                        _write_stop_info(record, out_dir)
                        print(f"[Teach] quit capture -> {out_dir.name}/taught_quit.jpg + taught_pose.json")
                        # vision close-grasp at the held pose, then CARRY the
                        # block to ready: lift along the close pose's tool-x
                        # back-out first (gripper stays holding). Second Q / C
                        # puts it back at place6d (close_pose6d — the real
                        # "initial grasp position").
                        cg_rec = _teach_close_grasp(cam, controller, grasp_driver,
                                                    grasp6d, teach_ctx, out_dir, record)
                        cp = cg_rec.get("close_pose6d")
                        place6d = tuple(float(v) for v in cp) if cp else grasp6d
                        # straight-up (+z) lift, largest IK-feasible dz — the
                        # fixed tool-x back-out jams J4 at its limit on
                        # straight-down grasps and barely leaves the table on
                        # tilted ones. Fakes without a model keep the old
                        # tool-x formula.
                        chk = _lift_ik_check(controller)
                        if chk is not None:
                            lift6d = _feasible_lift6d(
                                chk[0], chk[1], place6d,
                                float(teach_ctx["pregrasp_offset_m"]),
                            )
                        else:
                            from utils.transforms import pose6d_to_mat4
                            lift6d = _teach_retreat6d(
                                pose6d_to_mat4(*place6d),
                                float(teach_ctx["pregrasp_offset_m"]),
                            )
                        if lift6d is None:
                            print("[Teach] no reachable straight-up lift ≥ 2 cm — holding at grasp pose")
                        else:
                            print(f"[Teach] lift dz=+{(lift6d[2] - place6d[2]) * 100:.1f} cm")
                            carried = _teach_carry_to_ready(controller, teach_ctx["ready_cfg"], lift6d)
                        release_wait = True
                        continue
                    record["quit"] = True
                    break
                elif key in (ord("c"), ord("C"), ord(" ")) or (teach_ctx is None and key in (13, 10)):
                    if release_wait:
                        if _teach_release(cam, controller, grasp_driver, out_dir,
                                          record, place6d, lift6d, carried):
                            if lift6d is not None:
                                retreat6d = lift6d
                        else:
                            continue  # place failed — stay holding, allow retry
                    break
    finally:
        # Let a just-triggered STIFFEN finish its ramp before detaching, then
        # always restore the normal controller path. Deadline covers the full
        # transition_duration (config may lengthen it, e.g. teach 3 s).
        if session is not None:
            deadline = time.monotonic() + float(session._transition_duration) + 1.5
            while session.active and time.monotonic() < deadline:
                time.sleep(0.02)
            grasp_driver.attach_teach_lock(None)

    return retreat6d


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
        "--no-estop",
        dest="no_estop",
        action="store_true",
        help="disable the global Ctrl+Space e-stop (freeze + slow retrace to ready)",
    )
    return parser.parse_args()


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


def main() -> int:
    args = parse_args()
    if args.ik and (args.stop or args.teach):
        print("[Error] --IK cannot be combined with --stop/--teach")
        return 2
    if args.teach:
        args.stop = True
    try:
        teach_mask = _parse_teach_joints(args.teach_joints)
    except ValueError as exc:
        print(f"[Error] {exc}")
        return 2
    cfg = load_config(PROJECT_ROOT / args.config)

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
    cam_cfg = cfg.get("camera", {})
    print(f"=== Camera: {cam_cfg.get('type')} ===")
    cam = make_camera(cfg)

    last_results: list[Any] = []
    last_grasps: list[GraspPose] = []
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
    robot_ready = False
    estop: Any = None
    estop_hotkeys: Any = None
    estop_warn = ""
    need_ready = False

    try:
        cam.open()
        cam.warm_up(15)
        K = cam.K.astype(np.float32)

        cam_type = str(cam_cfg.get("type", "")).lower()
        T_hand_eye, hand_eye_mode = load_hand_eye(PROJECT_ROOT, cam_type)
        if T_hand_eye is None or hand_eye_mode != "eye_in_hand":
            print("[WARN] Hand-eye calibration unavailable; grasp execution disabled")
            T_hand_eye = None

        yolo_cfg = cfg.get("yolo", {})
        gp_cfg = cfg.get("grasp_pipeline", {})
        grasp_cfg = gp_cfg.get("grasp", {})

        model_name = yolo_cfg.get("model_name", "yoloe-26s-seg.pt")
        pregrasp_offset_m = float(grasp_cfg.get("pregrasp_offset_m", 0.08))
        insertion_depth_m = float(grasp_cfg.get("insertion_depth_m", 0.015))
        depth_quantile = float(grasp_cfg.get("depth_quantile", 0.75))
        infer_every = max(1, int(gp_cfg.get("infer_every_live", 2)))
        startup_retry_cfg = parse_retry_config(grasp_cfg.get("retry"), grasp_cfg.get("visual_servo"))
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

        while True:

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

            if not frozen and (frame_index % infer_every == 0 or not last_results):
                last_results = model.predict(
                    color_bgr,
                    verbose=False,
                    device=yolo_opts.get("device", "cpu"),
                    conf=float(yolo_opts.get("conf", 0.25)),
                    iou=float(yolo_opts.get("iou", 0.45)),
                )
                last_grasps = estimate_grasps(last_results, depth_mm, K, depth_quantile=depth_quantile)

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

            if key in (ord("g"), ord("G")):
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
                if reobs.get("enabled") and not args.dry_run and approach_mode != "camera_ray" \
                        and controller is not None:
                    obj_est = T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64) + T_cam2base[:3, 3]
                    _estop_ctx("G: re-observe move")
                    try:
                        reobserve_record = _reobserve(
                            controller, cam, model, grasp_driver, yolo_opts, K,
                            depth_quantile, obj_est, best.class_name, T_hand_eye, cfg, reobs,
                        )
                    except EStopAbort:
                        need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                        frozen = False
                        last_display = None
                        _estop_ctx("idle (live view)")
                        continue
                    if reobserve_record["used"]:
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
                # move_to_traj.
                ik_check = None
                q_seed = None
                if approach_mode == "steepest":
                    ik_check, q_seed = _ik_chain_for_plan(controller, ready_cfg)

                tabletop_rpy: Optional[tuple[float, float, float]] = None
                bf_info: Optional[dict[str, Any]] = None
                if approach_mode == "camera_ray" and measure_mode == "center_pixel":
                    grasp6d, pre6d = transform_grasp_pose_to_base(
                        best.position,
                        best.tcp_rotation,
                        T_cam2base,
                        pregrasp_offset_m,
                        insertion_depth_m=insertion_depth_m,
                    )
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
                    cv2.imwrite(str(stop_dir / "snapshot.png"), snap_color)
                    cv2.imwrite(str(stop_dir / "depth_mm.png"), snap_depth)
                    cv2.imwrite(str(stop_dir / "annotated.jpg"), snap_display)
                    if best.mask is not None:
                        # Instance mask lets Log/stop/* replay the whole
                        # perception chain (incl. base-frame measure) offline.
                        cv2.imwrite(str(stop_dir / "mask.png"), (best.mask > 0).astype(np.uint8) * 255)
                    stop_record.update(
                        time=stamp,
                        class_name=best.class_name,
                        conf=best.conf,
                        center_px=best.center_px,
                        angle_deg=best.angle_deg,
                        jaw_width_m=best.jaw_width_m,
                        valid_depth_pixels=best.valid_depth_pixels,
                        position_cam_m=best.position,
                        rotation_cam=best.rotation,
                        tcp_rotation_cam=best.tcp_rotation,
                        approach_mode=approach_mode,
                        measure_mode=measure_mode,
                        reach_m=best_reach_m,
                        plane_fit=plane_fit,
                        plane_correction=plane_corr,
                        reobserve=reobserve_record,
                        base_frame_grasp=bf_info,
                        K=K,
                        T_hand_eye=T_hand_eye,
                        T_cam2base=T_cam2base,
                        raw_grasp6d=grasp6d,
                        raw_pregrasp6d=pre6d,
                        grasp_cfg=grasp_cfg,
                        hand_eye_compensation_m=cfg.get("calibration", {}).get("hand_eye_compensation_m"),
                    )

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
                pa_cfg = grasp_cfg.get("pregrasp_adjust") or {}
                try:
                    vs_cfg = parse_servo_config(grasp_cfg.get("visual_servo"))
                except ServoConfigError as exc:
                    print(f"[Servo][ERROR] {exc}；回退非伺服流程")
                    vs_cfg = ServoConfig()
                retry_cfg = parse_retry_config(grasp_cfg.get("retry"), vs_cfg)
                if vs_cfg.enabled and pa_cfg.get("enabled"):
                    print("[Servo][WARN] pregrasp_adjust 被 visual_servo 替代")

                # B4: set by _execute_grasp/_retry_grasp when the arm could
                # NOT get back to ready (retreat+lift both infeasible, or a
                # servo safety abort) — the arm is then held at the LOW pose
                # and J1-free compliance must NOT be mounted.
                held_low: list = []

                if vs_cfg.enabled:
                    servo_dir = (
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
                    servo_logger = ServoLogger(servo_dir)
                    servo_logger.set_config(vs_cfg)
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

                    servo_ctx = ServoContext(
                        get_frame=cam.get_frame,
                        detect=_servo_detect,
                        cam_to_base=lambda: _cam_to_base(T_hand_eye, grasp_driver, cfg),
                        move=_servo_safe_move,
                        wait_motion=_servo_safe_wait,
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
                        mask_erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
                        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
                        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
                    )
                    servo_state: dict[str, Any] = {"result": None, "dz_tilt": 0.0}

                    if args.dry_run:
                        dry_res = run_visual_servo(
                            servo_ctx,
                            vs_cfg,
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
                                vs_cfg,
                                grasp6d=grasp6d,
                                pre6d=pre6d,
                                insertion_depth_m=insertion_depth_m,
                                logger=servo_logger,
                                z_lift_m=float(dz_tilt),
                                object_top_xyz=_obj_top,
                            )
                            servo_state["result"] = res
                            stop_record["visual_servo"] = servo_logger.summary_dict(res)
                            if res.reason in (
                                Termination.FEEDBACK_LOST,
                                Termination.ESTOP_INACTIVE,
                            ):
                                raise ServoAbort(res.reason)
                            return res.offset or None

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
                                vs_cfg,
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

                        if retry_cfg.enabled and not args.stop and not args.dry_run:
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
                                _vs_cfg=vs_cfg,
                                _retry_cfg=retry_cfg,
                                _session_dir=servo_dir.parent,
                                _obj_top=_servo_obj_top,
                                _state=servo_state,
                                held_out=None,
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
                                )

                            retry_runner = _run_retry
                # G3: optional single-shot xy micro-adjust at the pregrasp pose.
                elif pa_cfg.get("enabled") and not args.dry_run:
                    pa_max = float(pa_cfg.get("max_adjust_m", 0.015))
                    pa_grasp6d_default = grasp6d
                    pa_obj_top = obj_top_xyz
                    pa_class = best.class_name
                    pa_max_px = float(reobs.get("max_reassoc_px", 80.0)) if isinstance(reobs, dict) else 80.0
                    pa_rec = stop_record

                    def pregrasp_adjust_hook(
                        xg,
                        yg,
                        *,
                        zg=None,
                        grasp6d=pa_grasp6d_default,
                        dz_tilt=0.0,
                        _obj_top=pa_obj_top,
                        **_,
                    ):
                        c3, d3 = cam.get_frame()
                        if c3 is None or d3 is None:
                            return None
                        g6d_eff = (
                            grasp6d
                            if len(grasp6d) == 6
                            else (xg, yg, float(zg if zg is not None else pa_grasp6d_default[2]), *pa_grasp6d_default[3:])
                        )
                        p_obj = (
                            np.asarray(_obj_top, dtype=np.float64).reshape(3)
                            if _obj_top is not None
                            else object_ref_from_grasp6d(g6d_eff, insertion_depth_m, z_lift_m=float(dz_tilt))
                        )
                        T3 = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                        m3 = measure_object_base(
                            c3,
                            d3,
                            detect=lambda img: model.predict(
                                img,
                                verbose=False,
                                device=yolo_opts.get("device", "cpu"),
                                conf=float(yolo_opts.get("conf", 0.25)),
                                iou=float(yolo_opts.get("iou", 0.45)),
                            ),
                            K=K,
                            T_cam2base=T3,
                            class_name=pa_class,
                            target_top_xyz=p_obj,
                            max_reassoc_px=pa_max_px,
                            depth_quantile=depth_quantile,
                        )
                        if m3 is None:
                            print("[G] Pregrasp adjust: object lost, no correction")
                            return None
                        dx = float(m3.xyz_base[0]) - float(p_obj[0])
                        dy = float(m3.xyz_base[1]) - float(p_obj[1])
                        n = math.hypot(dx, dy)
                        if n < 1e-4:
                            return None
                        if n > pa_max:
                            dx, dy = dx / n * pa_max, dy / n * pa_max
                        pa_rec["pregrasp_adjust"] = {
                            "dx_m": dx,
                            "dy_m": dy,
                            "clipped": n > pa_max,
                            "source": m3.source,
                        }
                        return (dx, dy)

                _estop_ctx("G: --teach/--stop grasp" if args.stop else "G: normal grasp")
                try:
                    _execute_grasp(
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
                        stop_hook=stop_hook,
                        pregrasp_adjust_hook=pregrasp_adjust_hook,
                        pre_close_check=pre_close_check,
                        retry_runner=retry_runner,
                        max_joint_vel=get_max_joint_vel(cfg),
                        held_out=held_low,
                    )
                except EStopAbort:
                    stop_record["estop"] = None if estop is None else dict(estop.report)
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
                _trace_dump_normal(grasp_driver)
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
