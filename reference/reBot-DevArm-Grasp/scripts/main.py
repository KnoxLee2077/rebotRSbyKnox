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

import argparse
import dataclasses  # noqa: F401 — re-export for downstream scripts
import inspect  # noqa: F401
import json  # noqa: F401
import math
import os  # noqa: F401
import sys
import threading  # noqa: F401
import time
from pathlib import Path
from types import SimpleNamespace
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
from utils.base_frame_grasp import (  # noqa: F401 — re-exports for tests/scripts
    _vision_cpp,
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
    set_cpp_vision_enabled,
    side_observe_pose_for,
)
from utils.camera_utils import compose_cam_to_base_transform, load_config, load_hand_eye
from utils.continuous_obs import ContinuousObsRecorder  # noqa: F401
from utils.smooth_motion import plan_safe_duration
from utils.teach_lock import TeachKinematics, TeachLock  # noqa: F401
from utils.ordinary_grasp import GraspPose, estimate_grasps, select_best_grasp
from utils.visual_servo import (  # noqa: F401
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
from utils.transforms import (  # noqa: F401
    canonicalize_parallel_gripper_tcp_rotation,
    mat4_to_pose6d,
    pose6d_to_mat4,
    rotation_matrix_to_euler_zyx,
    transform_grasp_pose_to_base,
)
from utils.grasp_retry import (  # noqa: F401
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
from utils.safe_exit import (  # noqa: E402, F401 — original names stay on this module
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

from utils.grasp_flow import (  # noqa: F401 — re-export: tests/scripts patch scripts.main.*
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
    parse_settle_s, parse_side_descend, parse_side_descend_scales,
)
import utils.global_cam_bridge as gcb  # noqa: F401 — 2026-11-23-06: global desk cam bridge
from utils.side_gates import build_side_env, side_confirm_prompt  # --side safety layer
from utils.teach_flow import (  # noqa: F401
    _parse_teach_joints, _create_free_j1_teach_lock, _mount_free_j1,
    _stiffen_teach_lock, _stiffen_j1_and_update_ready, _decompose_teach_delta,
    _teach_retreat6d, _write_stop_info, _compute_alt_modes, _pick_taught_object,
    _teach_close_grasp, _teach_carry_to_ready, _teach_release, _stop_inspection,
    prepare_stop_inspection_hook, run_ik_retry_loop,
)
from utils.attitude_candidates import (  # noqa: F401 — attitude_select (scored mode)
    apply_side_preset, compute_direct_landing_backoff_m, kinematics_for,
    lift_after_grasp, parse_attitude_config,
    select_attitude_grasp, servo_allowed,
)
from utils.live_ui import (  # noqa: F401 — T1-c UI/worker/estop/shutdown re-exports
    _LiveInferWorker,
    _MotionUIKeepalive,
    _effective_side_observe_tilt,
    _estop_ctx,
    _estop_recover,
    _release_on_q,
    _scale_servo_px_for_camera,
    _waitkey_pumps_real_events,
    inspect_opened_camera,
    log_free_j1_periodic,
    make_live_infer_fns,
    prepare_live_startup,
    print_no_valid_grasp_diag,
    render_live_preview,
    shutdown_live_session,
    warmup_yolo_cuda,
)
from utils.side_session import (  # noqa: F401 — T1-b + --side orchestration re-exports
    _planning_fields,
    _side_confirm_lines,
    _side_exec_dict,
    _side_finish_record,
    _side_record_from_stop,
    _side_stdin_poll,
    _side_write_images,
    _side_write_rejected,
    _trace_dump_normal,
    attach_ready_observation,
    begin_side_stop_record,
    build_retarget_ctx,
    build_servo_adjust_hook,
    capture_ready_observation,
    compute_direct_land_backoff,
    confirm_side_execution,
    execute_planned_grasp_stage,
    init_side_env_with_log,
    parse_grasp_runtime_params,
    prepare_grasp_execution_prep,
    run_attitude_select_for_frame,
    run_direct_aim_stage,
    run_legacy_select_stage,
    run_side_reobserve_preplan,
    start_continuous_obs_session,
    validate_side_startup_gates,
)
from utils.global_cam_flow import (  # noqa: F401 — T2 global cam orchestration
    GlobalCamSession,
    compose_dual_live_preview,
    init_global_cam_session,
    predict_global_frame,
    run_bridge_calibration_key_b,
    try_global_blindspot_resnap,
)


def _side_session_ops(show_scaled_fn: Callable[..., None]) -> SimpleNamespace:
    """Capture scripts.main module bindings at call time so monkeypatches stay active."""
    return SimpleNamespace(
        project_root=PROJECT_ROOT,
        cv2=cv2,
        load_config=load_config,
        make_camera=make_camera,
        parse_teach_joints=_parse_teach_joints,
        set_cpp_vision_enabled=set_cpp_vision_enabled,
        vision_cpp=_vision_cpp,
        parse_j1lead_config=parse_j1lead_config,
        set_j1lead_config=set_j1lead_config,
        parse_side_reobserve_cfg=parse_side_reobserve_cfg,
        ensure_rebot_sdk_in_syspath=ensure_rebot_sdk_in_syspath,
        check_workspace_startup=check_workspace_startup,
        select_attitude_grasp=select_attitude_grasp,
        kinematics_for=kinematics_for,
        estimate_grasps=estimate_grasps,
        side_confirm_prompt=side_confirm_prompt,
        side_stdin_poll=_side_stdin_poll,
        side_confirm_lines=_side_confirm_lines,
        side_write_images=_side_write_images,
        side_record_from_stop=_side_record_from_stop,
        side_exec_dict=_side_exec_dict,
        side_write_rejected=_side_write_rejected,
        side_finish_record=_side_finish_record,
        planning_fields=_planning_fields,
        write_stop_info=_write_stop_info,
        ik_chain_for_plan=_ik_chain_for_plan,
        j1_aim_at_ready=_j1_aim_at_ready,
        update_ready_cfg_for_j1=_update_ready_cfg_for_j1,
        reobserve=_reobserve,
        move_ready_g=_move_ready_g,
        cam_to_base=_cam_to_base,
        fit_plane_and_correct=_fit_plane_and_correct,
        render_display=_render_display,
        print_best_grasp=_print_best_grasp,
        read_arm_joint_positions=_read_arm_joint_positions,
        estop_recover=_estop_recover,
        estop_ctx=_estop_ctx,
        estop_check=_estop_check,
        estop_get=_estop_get,
        estop_exit_hold=_estop_exit_hold,
        wait_operator_poweroff=_wait_operator_poweroff,
        safe_exit=safe_exit,
        trace_mark=_trace_mark,
        trace_dump_normal=_trace_dump_normal,
        wait_motion=_wait_motion,
        wait_arm_still=_wait_arm_still,
        pregrasp_ptp=_pregrasp_ptp,
        retry_grasp=_retry_grasp,
        execute_grasp=_execute_grasp,
        plan_safe_duration=plan_safe_duration,
        run_visual_servo=run_visual_servo,
        wrap_check=wrap_check,
        parse_servo_config=parse_servo_config,
        servo_allowed=servo_allowed,
        lift_after_grasp=lift_after_grasp,
        compose_cam_to_base_transform=compose_cam_to_base_transform,
        transform_grasp_pose_to_base=transform_grasp_pose_to_base,
        stop_inspection=_stop_inspection,
        mount_free_j1=_mount_free_j1,
        stiffen_j1_and_update_ready=_stiffen_j1_and_update_ready,
        rotate_j1_to_rad=rotate_j1_to_rad,
        get_max_joint_jerk=get_max_joint_jerk,
        exit_clearance_planner=_exit_clearance_planner,
        home_leg_clearance=_home_leg_clearance,
        waitkey_pumps_real_events=_waitkey_pumps_real_events,
        effective_side_observe_tilt=_effective_side_observe_tilt,
        show_scaled=show_scaled_fn,
    )


def _apply_fast_preset(args: argparse.Namespace) -> argparse.Namespace:
    """Expand ``--fast`` into validated high-speed continuous-retarget flags
    without mutating config/default.yaml; explicit CLI overrides win."""
    if not getattr(args, "fast", False):
        return args
    if not args.side_mode:
        args.side_mode = "continuous_retarget"
    if not args.rt_backend:
        args.rt_backend = "cpp"
    if not args.planner_backend:
        args.planner_backend = "cpp"
    if not args.cam_res:
        args.cam_res = "848x480@60"
    if not args.cam_align:
        args.cam_align = "hw"
    args.cam_sync = True
    args.cpp_vision = True
    if getattr(args, "log", False):
        args.observe_log = True
    return args


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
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
        choices=("reobserve", "j1_aim_direct", "continuous_retarget"),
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
    parser.add_argument(
        "--cpp-vision",
        action="store_true",
        help="Enable C++ vision_cloud_core kernels in utils/base_frame_grasp.py "
             "(default off; fails closed before hardware init if extension or "
             "any vision symbol is missing; auto-enabled by --fast)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="High-speed --side preset: expands unset flags to "
             "--side-mode continuous_retarget --rt-backend cpp "
             "--planner-backend cpp --cam-res 848x480@60 --cam-align hw "
             "--cam-sync --cpp-vision (and enables --observe-log with --log)",
    )
    return _apply_fast_preset(parser.parse_args(argv))


def main() -> int:
    args = parse_args()
    _startup_ops = _side_session_ops(lambda *_a, **_k: None)
    _start = prepare_live_startup(
        args, ops=_startup_ops, validate_side_gates_fn=validate_side_startup_gates,
    )
    if _start is None:
        return 2
    cfg = _start["cfg"]
    teach_mask = _start["teach_mask"]
    _resolved_planner_backend = _start["resolved_planner_backend"]
    _resolved_rt_backend = _start["resolved_rt_backend"]
    j1lead_cfg = _start["j1lead_cfg"]
    side_reobs_cfg = _start["side_reobs_cfg"]
    robot_cfg = _start["robot_cfg"]
    ready_cfg = _start["ready_cfg"]
    cam_cfg = _start["cam_cfg"]
    cam = _start["cam"]

    last_results: list[Any] = []
    last_grasps: list[GraspPose] = []
    last_global_results: list[Any] = []
    last_g_submit_ts: float = -1.0
    att_failed_keys: list[str] = []
    frozen = False
    last_display: Optional[np.ndarray] = None
    frame_index = 0
    fps_counter = 0
    fps_timer = time.perf_counter()
    fps_value = 0.0

    window_name = "Main - Ordinary Grasp"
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
    global_cam_session: Optional[GlobalCamSession] = None
    j1_teach_session: Optional[TeachLock] = None
    j1_soft_active = False
    j1_soft_start_t = 0.0
    j1_last_diag_t = 0.0
    q_ready_orig: Optional[np.ndarray] = None
    ready_override_data: Optional[dict[str, Any]] = None

    try:
        cam.open()
        cam.warm_up(15)
        K = inspect_opened_camera(cam, cam_cfg, cfg, args)
        if K is None:
            return 2

        cam_type = str(cam_cfg.get("type", "")).lower()
        T_hand_eye, hand_eye_mode = load_hand_eye(PROJECT_ROOT, cam_type)
        if T_hand_eye is None or hand_eye_mode != "eye_in_hand":
            print("[WARN] Hand-eye calibration unavailable; grasp execution disabled")
            T_hand_eye = None

        global_cam_session = init_global_cam_session(cfg, args, cam, PROJECT_ROOT, log=print)

        _rt = parse_grasp_runtime_params(cfg)
        grasp_cfg = _rt["grasp_cfg"]
        att_cfg = _rt["att_cfg"]
        model_name = _rt["model_name"]
        pregrasp_offset_m = _rt["pregrasp_offset_m"]
        insertion_depth_m = _rt["insertion_depth_m"]
        depth_quantile = _rt["depth_quantile"]
        infer_every = _rt["infer_every"]
        startup_retry_cfg = _rt["startup_retry_cfg"]
        descend_lin_vel_m_s = _rt["descend_lin_vel_m_s"]
        to_pregrasp_lin_vel_m_s = _rt["to_pregrasp_lin_vel_m_s"]
        to_pregrasp_scales = _rt["to_pregrasp_scales"]
        descend_min_duration_s = _rt["descend_min_duration_s"]
        descend_ease_out_alpha = _rt["descend_ease_out_alpha"]
        pregrasp_settle_s = _rt["pregrasp_settle_s"]
        descend_settle_s = _rt["descend_settle_s"]
        side_descend = _rt["side_descend"]
        side_descend_scales = _rt["side_descend_scales"]

        print(f"=== Load YOLO: {model_name} ===")
        model, yolo_opts = load_yolo(cfg, project_root=PROJECT_ROOT)
        _predict_live, _run_live_infer = make_live_infer_fns(
            model, yolo_opts, K, depth_quantile,
            estimate_grasps_fn=lambda *a, **kw: estimate_grasps(*a, **kw),
        )
        warmup_yolo_cuda(model, yolo_opts, cam_cfg, _predict_live, dry_run=args.dry_run)
        if (
            global_cam_session is not None
            and model is not None
            and str(yolo_opts.get("device", "")).startswith("cuda")
            and not args.dry_run
        ):
            try:
                t_gwarm = time.perf_counter()
                gh = int(global_cam_session.cfg.get("height", global_cam_session.intr.height))
                gw = int(global_cam_session.cfg.get("width", global_cam_session.intr.width))
                g_dummy = np.zeros((gh, gw, 3), dtype=np.uint8)
                predict_global_frame(
                    model, g_dummy, yolo_opts, global_cam_session.cfg, use_fp16=True,
                )
                print(
                    f"[GlobalCam] YOLO CUDA 预热完成 "
                    f"imgsz={global_cam_session.cfg.get('infer_imgsz', 1280)} "
                    f"({time.perf_counter() - t_gwarm:.2f} s)"
                )
            except Exception as exc:
                print(f"[GlobalCam][WARN] YOLO CUDA 预热失败（{exc}）——首次全局推理可能短暂卡顿")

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

        side_env = init_side_env_with_log(
            controller, cfg, att_cfg=att_cfg, grasp_cfg=grasp_cfg,
            args_side=bool(args.side), args_log=bool(args.log),
            build_side_env_fn=build_side_env, abort_check=_estop_check,
        )

        print("[Robot] Move ready")
        _estop_ctx("startup move to ready")
        try:
            _move_ready(controller, ready_cfg)
        except EStopAbort:
            need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
        _estop_ctx("idle (live view)")

        if not need_ready:
            j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                controller, grasp_driver, grasp_cfg, log=print
            )
            j1_soft_active = True

        if global_cam_session is not None and bool(global_cam_session.cfg.get("preview_dual_view", True)):
            _g_hz = max(0.5, float(global_cam_session.cfg.get("preview_infer_hz", 4.0)))
            live_worker = _LiveInferWorker(
                _run_live_infer,
                global_runner=lambda gb, _m=model, _yo=yolo_opts, _gc=global_cam_session.cfg: predict_global_frame(
                    _m, gb, _yo, _gc, use_fp16=True,
                ),
                global_min_interval_s=1.0 / _g_hz,
            )
        else:
            live_worker = _LiveInferWorker(_run_live_infer)
        _g_j1_lo = float(grasp_driver._model.lowerPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else -2.8
        _g_j1_hi = float(grasp_driver._model.upperPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else 2.8
        _g_j1_limits = (_g_j1_lo, _g_j1_hi)
        _g_j1_margin_rad = math.radians(get_end_margin_deg(cfg))
        _g_max_reach, _ = resolve_reach_limits(
            grasp_cfg.get("max_reach_m", 0.45), grasp_cfg.get("fallback_max_reach_m"),
        )
        _ui_ka = _MotionUIKeepalive(window_name, display_scale, display_fn=lambda: last_display)
        _show_scaled = _ui_ka.show_scaled

        def _enter_motion_ui() -> None:
            nonlocal last_g_submit_ts
            last_g_submit_ts = -1.0
            if live_worker is not None:
                live_worker.quiesce()
            _ui_ka.reset()
            _safe_exit_mod._ui_stage_hook = _ui_ka.stage_hook
            _safe_exit_mod._ui_pump_hook = _ui_ka.pump_hook

        def _leave_motion_ui() -> None:
            _safe_exit_mod._ui_pump_hook = None
            _safe_exit_mod._ui_stage_hook = None
            _ui_ka.reset()
            if live_worker is not None:
                live_worker.resume()

        def _remount_free_j1(cur_need_ready: Optional[bool] = None) -> None:
            nonlocal j1_teach_session, q_ready_orig, j1_soft_start_t, j1_soft_active
            nr = need_ready if cur_need_ready is None else cur_need_ready
            if not nr:
                j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                    controller, grasp_driver, grasp_cfg, log=print
                )
                j1_soft_active = True

        while True:
            _leave_motion_ui()
            j1_last_diag_t = log_free_j1_periodic(
                j1_soft_active, j1_last_diag_t, j1_teach_session, controller,
                read_q_fn=_read_arm_joint_positions,
            )
            if estop is not None and estop.latched:
                if j1_soft_active:
                    grasp_driver.attach_teach_lock(None)
                    j1_soft_active = False
                    j1_teach_session = None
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
                    last_results, last_grasps = _run_live_infer(color_bgr, depth_mm)
                else:
                    done = live_worker.poll()
                    if done is not None:
                        last_results, last_grasps = done
                    if frame_index % infer_every == 0:
                        live_worker.submit(color_bgr, depth_mm)
                if global_cam_session is not None and bool(global_cam_session.cfg.get("preview_dual_view", True)):
                    g_done = live_worker.poll_global()
                    if g_done is not None:
                        last_global_results = g_done
                    g_bgr, g_ts, _g_err = global_cam_session.cam.latest()
                    if g_bgr is not None and g_ts != last_g_submit_ts:
                        live_worker.submit_global(g_bgr)
                        last_g_submit_ts = g_ts

            display = render_live_preview(
                color_bgr=color_bgr,
                last_grasps=last_grasps,
                best_live=select_best_grasp(last_grasps),
                frozen=frozen,
                last_display=last_display,
                need_ready=need_ready,
                j1_soft_active=j1_soft_active,
                j1_teach_session=j1_teach_session,
                fps_value=fps_value,
                T_hand_eye=T_hand_eye,
                grasp_driver=grasp_driver,
                cfg=cfg,
                estop_warn=estop_warn,
                display_scale=display_scale,
                cam_to_base_fn=_cam_to_base,
                render_display_fn=_render_display,
                cv2_mod=cv2,
            )
            if global_cam_session is not None:
                display = compose_dual_live_preview(
                    display,
                    global_cam_session,
                    last_global_results,
                    grasp_cfg=grasp_cfg,
                    max_reach=_g_max_reach,
                    j1_limits=_g_j1_limits,
                    j1_margin_rad=_g_j1_margin_rad,
                    cv2_mod=cv2,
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
                _b_res = run_bridge_calibration_key_b(
                    global_cam_session,
                    wrist_cam=cam,
                    T_hand_eye=T_hand_eye,
                    grasp_driver=grasp_driver,
                    controller=controller,
                    cfg=cfg,
                    ready_cfg=ready_cfg,
                    grasp_cfg=grasp_cfg,
                    need_ready=need_ready,
                    j1_soft_active=j1_soft_active,
                    j1_teach_session=j1_teach_session,
                    q_ready_orig=q_ready_orig,
                    ready_override_data=ready_override_data,
                    ops=_side_session_ops(_show_scaled),
                    args_log=bool(args.log),
                    log=print,
                )
                j1_soft_active = _b_res["j1_soft_active"]
                j1_teach_session = _b_res["j1_teach_session"]
                q_ready_orig = _b_res["q_ready_orig"]
                j1_soft_start_t = _b_res["j1_soft_start_t"]
                ready_override_data = _b_res["ready_override_data"]
                continue

            if key in (ord("g"), ord("G")):
                _enter_motion_ui()
                new_override, ok = _stiffen_j1_and_update_ready(
                    j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig
                )
                if ok:
                    ready_override_data = new_override
                j1_soft_active = False
                j1_teach_session = None

                if need_ready:
                    print("[E-STOP] the arm is not at the ready pose after the e-stop — moving to ready first; press G again")
                    _estop_ctx("move to ready after e-stop")
                    try:
                        _move_ready(controller, ready_cfg)
                        need_ready = False
                        _remount_free_j1(need_ready)
                    except EStopAbort:
                        need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                    _estop_ctx("idle (live view)")
                    continue

                print("\n[G] Capture and estimate grasp")
                _g_trace_start_mono = time.monotonic() - 0.5
                snap_color, snap_depth = cam.get_frame()
                if snap_color is None or snap_depth is None:
                    print("[G] Frame capture failed")
                    continue

                snap_results = model.predict(
                    snap_color, verbose=False,
                    device=yolo_opts.get("device", "cpu"),
                    conf=float(yolo_opts.get("conf", 0.25)),
                    iou=float(yolo_opts.get("iou", 0.45)),
                )
                snap_grasps = estimate_grasps(snap_results, snap_depth, K, depth_quantile=depth_quantile)
                stop_record: dict[str, Any] = {}
                side_dir: Optional[Path] = None
                side_images: list[str] = []
                servo_dir_rel: Optional[str] = None
                side_record: Optional[dict[str, Any]] = None
                exec_report: dict[str, Any] = {}

                T_cam2base: Optional[np.ndarray] = (
                    _cam_to_base(T_hand_eye, grasp_driver, cfg)
                    if T_hand_eye is not None else None
                )
                j1_lo = float(grasp_driver._model.lowerPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else -2.8
                j1_hi = float(grasp_driver._model.upperPositionLimit[0]) if (grasp_driver and hasattr(grasp_driver, "_model")) else 2.8
                j1_limits = (j1_lo, j1_hi)
                end_margin_deg = get_end_margin_deg(cfg)
                j1_margin_rad = math.radians(end_margin_deg)
                max_reach, fallback_max_reach = resolve_reach_limits(
                    grasp_cfg.get("max_reach_m", 0.45),
                    grasp_cfg.get("fallback_max_reach_m"),
                )
                steepest_max_tilt = float(grasp_cfg.get("steepest_max_tilt_deg", 40.0))

                best, best_reach_m, dropped_reach = select_grasp_within_reach(
                    snap_grasps, T_cam2base, max_reach,
                    j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                )
                _ops = _side_session_ops(_show_scaled)
                _gcam_res: Optional[dict[str, Any]] = None
                if best is None and global_cam_session is not None:
                    _gcam_res = try_global_blindspot_resnap(
                        global_cam_session,
                        wrist_cam=cam, model=model, yolo_opts=yolo_opts, K=K,
                        depth_quantile=depth_quantile, T_hand_eye=T_hand_eye,
                        cfg=cfg, grasp_cfg=grasp_cfg, ready_cfg=ready_cfg,
                        j1lead_cfg=j1lead_cfg, max_reach=max_reach,
                        j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                        controller=controller, grasp_driver=grasp_driver,
                        estop=estop, window_name=window_name,
                        display_scale=display_scale, dry_run=args.dry_run,
                        need_ready=need_ready, q_ready_orig=q_ready_orig,
                        ready_override_data=ready_override_data, ops=_ops,
                        args_log=bool(args.log), log=print,
                    )
                    need_ready = bool(_gcam_res["need_ready"])
                    ready_override_data = _gcam_res["ready_override_data"]
                    if _gcam_res["status"] == "found":
                        best = _gcam_res["best"]
                        best_reach_m = _gcam_res["best_reach_m"]
                        dropped_reach = _gcam_res["dropped_reach"]
                        snap_color = _gcam_res["snap_color"]
                        snap_depth = _gcam_res["snap_depth"]
                        snap_results = _gcam_res["snap_results"]
                        snap_grasps = _gcam_res["snap_grasps"]
                        T_cam2base = _gcam_res["T_cam2base"]
                    elif _gcam_res["status"] in (
                        "estop", "no_target", "turn_failed", "resnap_failed", "resnap_no_best",
                    ):
                        if _gcam_res["status"] == "estop":
                            frozen = False
                            last_display = None
                        if _gcam_res.get("remount_free_j1"):
                            _remount_free_j1(need_ready)
                        continue

                if best is None:
                    print_no_valid_grasp_diag(
                        snap_grasps, T_cam2base, j1_limits, j1_margin_rad,
                        end_margin_deg, max_reach, steepest_max_tilt, dropped_reach,
                    )
                    if _gcam_res is not None and _gcam_res.get("remount_free_j1"):
                        _remount_free_j1(need_ready)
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
                _show_scaled(snap_display)

                if T_hand_eye is None or T_cam2base is None:
                    print("[G] Hand-eye calibration unavailable")
                    continue

                table_z_m = float(grasp_cfg.get("table_z_m", 0.04))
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
                table_plane = plane_fit if (plane_fit is not None and not (plane_corr or {}).get("applied")) else None

                if args.ik:
                    ik_quit, need_ready, frozen, last_display = run_ik_retry_loop(
                        ops=_ops, cam=cam, controller=controller, grasp_driver=grasp_driver,
                        model=model, yolo_opts=yolo_opts, K=K, depth_quantile=depth_quantile,
                        best=best, snap_color=snap_color, snap_depth=snap_depth,
                        snap_display=snap_display, snap_grasps=snap_grasps,
                        T_cam2base=T_cam2base, T_hand_eye=T_hand_eye,
                        table_z_m=table_z_m, table_plane=table_plane,
                        grasp_cfg=grasp_cfg, ready_cfg=ready_cfg, cfg=cfg,
                        max_reach=max_reach, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                        estop=estop, window_name=window_name, display_scale=display_scale,
                        dry_run=args.dry_run, need_ready=need_ready,
                        frozen=frozen, last_display=last_display,
                    )
                    if ik_quit:
                        break
                    _remount_free_j1(need_ready)
                    continue

                approach_mode = str(grasp_cfg.get("approach_mode", "camera_ray")).strip().lower()
                measure_mode = str(grasp_cfg.get("measure_mode", "center_pixel")).strip().lower()
                if approach_mode not in ("camera_ray", "top_down", "fixed_pitch", "steepest") \
                        or measure_mode not in ("center_pixel", "top_surface"):
                    print(f"[G] Unknown approach_mode={approach_mode!r}/measure_mode={measure_mode!r}; using legacy path")
                    approach_mode, measure_mode = "camera_ray", "center_pixel"

                reobs = grasp_cfg.get("reobserve") or {}
                att_scored = att_cfg is not None and att_cfg.mode == "scored" and approach_mode == "steepest"
                _side_obs_tilt = float(reobs.get("side_observe_tilt_deg") or 0.0) if att_scored else None
                side_preplan = bool(
                    side_env is not None and att_scored and reobs.get("enabled")
                    and bool(reobs.get("side_preplan_enabled", True))
                    and not args.dry_run and not args.stop and controller is not None
                )
                ready_obs = capture_ready_observation(
                    snap_color=snap_color, snap_depth=snap_depth, T_cam2base=T_cam2base,
                    best=best, dry_run=args.dry_run, controller=controller,
                    read_q_fn=_read_arm_joint_positions,
                )
                _stage_base = dict(
                    ops=_ops, best=best, best_reach_m=best_reach_m,
                    snap_color=snap_color, snap_depth=snap_depth, snap_grasps=snap_grasps,
                    T_cam2base=T_cam2base, last_results=last_results, last_grasps=last_grasps,
                    snap_display=snap_display, last_display=last_display, frozen=frozen,
                    plane_fit=plane_fit, plane_corr=plane_corr, table_plane=table_plane,
                    ready_obs=ready_obs, side_dir=side_dir, side_images=side_images,
                    side_record=side_record, need_ready=need_ready,
                    ready_override_data=ready_override_data,
                    controller=controller, grasp_driver=grasp_driver, cam=cam, model=model,
                    yolo_opts=yolo_opts, K=K, T_hand_eye=T_hand_eye, depth_quantile=depth_quantile,
                    max_reach=max_reach, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                    att_cfg=att_cfg, grasp_cfg=grasp_cfg, att_failed_keys=att_failed_keys,
                    cfg=cfg, approach_mode=approach_mode, measure_mode=measure_mode,
                    ready_cfg=ready_cfg, pregrasp_offset_m=pregrasp_offset_m,
                    insertion_depth_m=insertion_depth_m, table_z_m=table_z_m,
                    steepest_max_tilt=steepest_max_tilt, side_env=side_env,
                    estop=estop, window_name=window_name, display_scale=display_scale,
                    dry_run=args.dry_run, args_log=bool(args.log),
                    remount_free_j1_fn=_remount_free_j1,
                )
                if side_preplan and side_reobs_cfg["side_mode"] in ("j1_aim_direct", "continuous_retarget"):
                    _st = run_direct_aim_stage(
                        **_stage_base, stop_record=stop_record, servo_dir_rel=servo_dir_rel,
                        q_ready_orig=q_ready_orig, side_reobs_cfg=side_reobs_cfg, j1lead_cfg=j1lead_cfg,
                    )
                elif side_preplan:
                    _st = run_side_reobserve_preplan(
                        **_stage_base, stop_record=stop_record, servo_dir_rel=servo_dir_rel,
                        reobs=reobs, side_obs_tilt=_side_obs_tilt,
                        startup_retry_cfg=startup_retry_cfg, j1lead_cfg=j1lead_cfg,
                        stop_flag=bool(args.stop),
                    )
                else:
                    _st = run_legacy_select_stage(
                        **_stage_base, fallback_max_reach=fallback_max_reach,
                        att_scored=att_scored, reobs=reobs, side_obs_tilt=_side_obs_tilt,
                        j1lead_cfg=j1lead_cfg, stop_flag=bool(args.stop), stop_record=stop_record,
                    )

                best, best_reach_m = _st.best, _st.best_reach_m
                snap_color, snap_depth = _st.snap_color, _st.snap_depth
                snap_grasps, T_cam2base = _st.snap_grasps, _st.T_cam2base
                last_results, last_grasps = _st.last_results, _st.last_grasps
                snap_display, last_display = _st.snap_display, _st.last_display
                frozen, plane_fit = _st.frozen, _st.plane_fit
                plane_corr, table_plane = _st.plane_corr, _st.table_plane
                reobserve_record = _st.reobserve_record
                ik_check, q_seed = _st.ik_check, _st.q_seed
                grasp6d, pre6d, bf_info = _st.grasp6d, _st.pre6d, _st.bf_info
                tabletop_rpy, _asel = _st.tabletop_rpy, _st.att_sel
                _side_skip_confirm = _st.side_skip_confirm
                side_dir, side_images = _st.side_dir, _st.side_images
                side_record = _st.side_record
                need_ready, ready_override_data = _st.need_ready, _st.ready_override_data
                if _st.outcome == "continue":
                    continue

                stop_dir, stop_hook = prepare_stop_inspection_hook(
                    ops=_ops, args_stop=bool(args.stop), args_teach=bool(args.teach),
                    args_log=bool(args.log), dry_run=bool(args.dry_run), teach_mask=teach_mask,
                    stop_record=stop_record, ready_obs=ready_obs, side_images=side_images,
                    best=best, bf_info=bf_info, grasp6d=grasp6d, pre6d=pre6d,
                    approach_mode=approach_mode, measure_mode=measure_mode,
                    best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                    reobserve_record=reobserve_record, grasp_cfg=grasp_cfg, ready_cfg=ready_cfg,
                    cfg=cfg, K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                    snap_color=snap_color, snap_depth=snap_depth, snap_display=snap_display,
                    pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
                    table_z_m=table_z_m, table_plane=table_plane, model=model,
                    yolo_opts=yolo_opts, depth_quantile=depth_quantile, cam=cam,
                    controller=controller, grasp_driver=grasp_driver,
                    window_name=window_name, display_scale=display_scale,
                )
                if not (args.stop and not args.dry_run) and side_env is not None and not args.dry_run:
                    side_dir, side_images = begin_side_stop_record(
                        side_dir=side_dir, side_images=side_images, stop_record=stop_record,
                        ready_obs=ready_obs, best=best, bf_info=bf_info,
                        grasp6d=grasp6d, pre6d=pre6d, approach_mode=approach_mode,
                        measure_mode=measure_mode, best_reach_m=best_reach_m,
                        plane_fit=plane_fit, plane_corr=plane_corr,
                        reobserve_record=reobserve_record, grasp_cfg=grasp_cfg,
                        K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                        cfg=cfg, snap_color=snap_color, snap_depth=snap_depth,
                        snap_display=snap_display, args_log=bool(args.log),
                        project_root=PROJECT_ROOT, side_write_images_fn=_side_write_images,
                        planning_fields_fn=_planning_fields, cv2_mod=cv2,
                    )

                def _set_active_obs_rec(rec: Any) -> None:
                    nonlocal _active_obs_recorder
                    _active_obs_recorder = rec

                def _set_last_disp(img: np.ndarray) -> None:
                    nonlocal last_display
                    last_display = img

                _prep = prepare_grasp_execution_prep(
                    ops=_ops, args=args, best=best, bf_info=bf_info, grasp6d=grasp6d,
                    pre6d=pre6d, ik_check=ik_check, q_seed=q_seed, att_scored=att_scored,
                    att_cfg=att_cfg, side_preplan=side_preplan, side_dir=side_dir,
                    stop_dir=stop_dir, stop_record=stop_record, table_z_m=table_z_m,
                    pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
                    K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                    depth_quantile=depth_quantile, j1_limits=j1_limits,
                    j1_margin_rad=j1_margin_rad, cfg=cfg, grasp_cfg=grasp_cfg,
                    ready_cfg=ready_cfg, j1lead_cfg=j1lead_cfg, side_reobs_cfg=side_reobs_cfg,
                    descend_lin_vel_m_s=descend_lin_vel_m_s,
                    to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
                    descend_min_duration_s=descend_min_duration_s,
                    descend_ease_out_alpha=descend_ease_out_alpha,
                    descend_settle_s=descend_settle_s, ready_override_data=ready_override_data,
                    controller=controller, grasp_driver=grasp_driver, cam=cam,
                    model=model, yolo_opts=yolo_opts, window_name=window_name,
                    display_scale=display_scale,
                )
                run_top_wrap_retry = bool(_prep["vs_cfg"].enabled and not _prep["att_non_top"])
                _sv_bundle = (
                    build_servo_adjust_hook(
                        **_prep["servo_kw"],
                        run_top_wrap_retry=run_top_wrap_retry,
                        on_display_update=_set_last_disp,
                    )
                    if _prep["run_s6_servo"] else None
                )
                _exec_res = execute_planned_grasp_stage(
                    ops=_ops, args=args, prep=_prep, sv_bundle=_sv_bundle,
                    best=best, bf_info=bf_info, grasp6d=grasp6d, pre6d=pre6d,
                    tabletop_rpy=tabletop_rpy, reobserve_record=reobserve_record,
                    att_scored=att_scored, att_cfg=att_cfg, att_failed_keys=att_failed_keys,
                    asel=_asel, side_skip_confirm=_side_skip_confirm,
                    side_env=side_env, side_dir=side_dir, side_images=side_images,
                    side_record=side_record, servo_dir_rel=servo_dir_rel,
                    stop_hook=stop_hook, stop_record=stop_record, exec_report=exec_report,
                    table_z_m=table_z_m, pregrasp_offset_m=pregrasp_offset_m,
                    K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                    cfg=cfg, grasp_cfg=grasp_cfg, ready_cfg=ready_cfg,
                    j1lead_cfg=j1lead_cfg, side_reobs_cfg=side_reobs_cfg,
                    descend_lin_vel_m_s=descend_lin_vel_m_s,
                    to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
                    to_pregrasp_scales=to_pregrasp_scales,
                    descend_min_duration_s=descend_min_duration_s,
                    descend_ease_out_alpha=descend_ease_out_alpha,
                    pregrasp_settle_s=pregrasp_settle_s, descend_settle_s=descend_settle_s,
                    side_descend=side_descend, side_descend_scales=side_descend_scales,
                    controller=controller, grasp_driver=grasp_driver, cam=cam,
                    predict_live=_predict_live, resolved_rt_backend=_resolved_rt_backend,
                    resolved_planner_backend=_resolved_planner_backend,
                    estop=estop, window_name=window_name, display_scale=display_scale,
                    need_ready=need_ready, frozen=frozen, last_display=last_display,
                    g_trace_start_mono=_g_trace_start_mono,
                    set_active_obs_recorder=_set_active_obs_rec,
                    remount_free_j1_fn=_remount_free_j1,
                )
                need_ready = _exec_res["need_ready"]
                frozen = _exec_res["frozen"]
                last_display = _exec_res["last_display"]
                if _exec_res["should_break"]:
                    break
    finally:
        shutdown_live_session(
            active_obs_recorder=_active_obs_recorder,
            live_worker=live_worker,
            j1_teach_session=j1_teach_session,
            j1_soft_active=j1_soft_active,
            controller=controller,
            grasp_driver=grasp_driver,
            cfg=cfg,
            ready_cfg=ready_cfg,
            q_ready_orig=q_ready_orig,
            robot_ready=robot_ready,
            estop=estop,
            estop_hotkeys=estop_hotkeys,
            global_cam_session=global_cam_session,
            cam=cam,
            ops=_side_session_ops(lambda *_a, **_k: None),
        )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
