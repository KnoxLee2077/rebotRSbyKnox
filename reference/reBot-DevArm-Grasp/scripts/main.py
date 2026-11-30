"""
Ordinary visual grasping demo based on YOLO.

Keys:
  G: capture the current RGB-D frame and execute the best grasp.
  R: resume live preview.
  Q/Esc: release, home, and exit.

Usage:
    python scripts/main.py          # fused default: multi-IK scored selection
                                    # (attitude_select.presets.auto, top/oblique/
                                    # side unified scoring) on the double-C++
                                    # fast chain (continuous_retarget +
                                    # rt/planner=cpp + 848x480@60 hw + cam-sync
                                    # + cpp-vision); --log no longer implies
                                    # --observe-log
    python scripts/main.py --legacy # escape hatch: old vertical baseline
                                    # semantics bit-for-bit (no auto --side/--fast)
    python scripts/main.py --dry-run
    python scripts/main.py --stop      # stop at the grasp pose with the gripper open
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
    filter_grasps_within_reach,
    grasp_reach_xy,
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
    _wait_arm_still, _blended_lift_to_pose, _wait_settle,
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
    prepare_stop_inspection_hook,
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
from utils.place_flow import (  # noqa: F401 — T2/T3/T4 pick-and-place orchestration
    PlaceSessionState,
    execute_place_sequence,
    refresh_dynamic_drop_zones,
    run_auto_clear_loop,
    teach_drop_zone_key_p,
)
from utils.place_plan import PlaceGraspContext, grasp_tilt_from_pose6d  # noqa: F401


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
        wait_settle=_wait_settle,
        wait_arm_still=_wait_arm_still,
        pregrasp_ptp=_pregrasp_ptp,
        blended_lift_to_pose=_blended_lift_to_pose,
        lift_ik_check=_lift_ik_check,
        feasible_lift6d=_feasible_lift6d,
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


def _fast_flag_expansion(args: argparse.Namespace, *, link_observe_log: bool) -> argparse.Namespace:
    """Expand high-speed flags without mutating config/default.yaml;
    explicit CLI overrides win. ``link_observe_log`` preserves the legacy
    ``--fast --log`` -> ``--observe-log`` coupling (fused mode drops it)."""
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
    if link_observe_log and getattr(args, "log", False):
        args.observe_log = True
    return args


def _apply_launch_profile(
    args: argparse.Namespace,
    *,
    parser: Optional[argparse.ArgumentParser] = None,
) -> argparse.Namespace:
    """20261128-01 fused launch profile: bare ``main.py`` runs the multi-IK
    scored selection (``attitude_select.presets.auto`` — top/oblique/side
    unified scoring) on the double-C++ fast chain. ``--legacy`` restores the
    old vertical baseline bit-for-bit (``--legacy --fast`` keeps the legacy
    ``--log`` -> ``--observe-log`` coupling and the missing-``--side``
    error)."""
    # 20261128-02 VLM advisor & Web Chat UI fail-closed CLI gates (before any power):
    _chat_port = getattr(args, "chat_port", None)
    if _chat_port is not None:
        if not getattr(args, "chat_ui", False):
            _msg = "--chat-port only applies together with --chat-ui"
            if parser is not None:
                parser.error(_msg)
            print(_msg, file=sys.stderr)
            raise SystemExit(2)
        if not (1024 <= int(_chat_port) <= 65535):
            _msg = f"--chat-port must be 1024..65535, got {_chat_port}"
            if parser is not None:
                parser.error(_msg)
            print(_msg, file=sys.stderr)
            raise SystemExit(2)
    # 20261128-05 Rev.1 --scene-3d / --scene-3d-port fail-closed CLI gates:
    _s3d_port = getattr(args, "scene_3d_port", None)
    if _s3d_port is not None:
        if not getattr(args, "scene_3d", False):
            _msg = "--scene-3d-port only applies together with --scene-3d"
            if parser is not None:
                parser.error(_msg)
            print(_msg, file=sys.stderr)
            raise SystemExit(2)
        if not (1024 <= int(_s3d_port) <= 65535):
            _msg = f"--scene-3d-port must be 1024..65535, got {_s3d_port}"
            if parser is not None:
                parser.error(_msg)
            print(_msg, file=sys.stderr)
            raise SystemExit(2)
    # 20261129-02 --scene-3d-log fail-closed gate: requires --scene-3d.
    if getattr(args, "scene_3d_log", False) and not getattr(args, "scene_3d", False):
        _msg = "--scene-3d-log only applies together with --scene-3d"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "scene_3d_rust", False) and not getattr(args, "scene_3d", False):
        _msg = "--scene-3d-rust only applies together with --scene-3d"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "place_rust", False) and not (
        getattr(args, "place", False) or getattr(args, "auto_clear", False)
    ):
        _msg = "--place-rust only applies together with --place or --auto-clear"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "chat_ui", False) and getattr(args, "scene_3d", False):
        _eff_chat_p = int(_chat_port) if _chat_port is not None else 8765
        _eff_s3d_p = int(_s3d_port) if _s3d_port is not None else 8766
        if _eff_chat_p == _eff_s3d_p:
            _msg = f"--chat-ui port ({_eff_chat_p}) collides with --scene-3d port ({_eff_s3d_p})"
            if parser is not None:
                parser.error(_msg)
            print(_msg, file=sys.stderr)
            raise SystemExit(2)
    if getattr(args, "chat_ui", False):
        args.vlm = True
    _prompt_raw = getattr(args, "prompt", None)
    if _prompt_raw is not None:
        _prompt_clean = str(_prompt_raw).strip()
        if not _prompt_clean:
            _msg = "--prompt must not be empty"
            if parser is not None:
                parser.error(_msg)
            print(_msg, file=sys.stderr)
            raise SystemExit(2)
        args.prompt = _prompt_clean
        args.vlm = True
    if getattr(args, "vlm_mode", None) is not None \
            and not getattr(args, "vlm", False):
        _msg = "--vlm-mode only applies together with --vlm"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "vlm", False) and getattr(args, "teach", False):
        _msg = "--vlm cannot be combined with --teach"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "legacy", False):
        if not getattr(args, "fast", False):
            return args
        return _fast_flag_expansion(args, link_observe_log=True)
    args.side_explicit = bool(getattr(args, "side", False))
    if getattr(args, "side_bias", None) is not None and not args.side_explicit:
        _msg = "--side-bias only applies together with explicit --side"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if not args.side:
        args.side = True
        args.side_preset = "auto"
    else:
        args.side_preset = "prefer_side"
    return _fast_flag_expansion(args, link_observe_log=False)


# Backward-compat alias: external callers of the old name get the launch
# profile (the fused default IS the new fast semantics).
_apply_fast_preset = _apply_launch_profile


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
        "--side",
        action="store_true",
        help="lateral-grasp preference for this run: overrides "
             "grasp_pipeline.grasp.attitude_select in memory to mode=scored "
             "with the presets.prefer_side weights (yaml untouched), plus "
             "the full safety layer (startup gates, per-sample clearance, "
             "human confirm, side_fallback). Requires a measured "
             "attitude_select.finger_half_thickness_m and "
             "grasp.fingertip_beyond_tcp_m; cannot be combined with --no-estop",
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
        "--legacy",
        action="store_true",
        help="escape hatch (20261128-01): restore the old vertical baseline "
             "bit-for-bit — no auto --side/presets.auto fusion, no fast-chain "
             "expansion; --legacy --fast keeps the legacy --log -> "
             "--observe-log coupling and the missing---side error",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="High-speed preset: expands unset flags to "
             "--side-mode continuous_retarget --rt-backend cpp "
             "--planner-backend cpp --cam-res 848x480@60 --cam-align hw "
             "--cam-sync --cpp-vision. Already built into the default fused "
             "launch profile (kept as a backward-compatible no-op marker); "
             "under --legacy it performs the legacy expansion including the "
             "--log -> --observe-log coupling",
    )
    parser.add_argument(
        "--place",
        action="store_true",
        help="Enable Pick-and-Place after each G grasp (routes to configured drop zone)",
    )
    parser.add_argument(
        "--place-mode",
        choices=("static", "dynamic"),
        default=None,
        help="Override pick_and_place.mode (static taught trays or dynamic visual trays)",
    )
    parser.add_argument(
        "--place-zone",
        default=None,
        help="Force all Pick-and-Place releases to the named drop zone (e.g. left_tray, right_tray)",
    )
    parser.add_argument(
        "--auto-clear",
        action="store_true",
        help="Enable Pick-and-Place and bind A key to continuous auto-clear desk loop (implies --place)",
    )
    parser.add_argument(
        "--vlm",
        action="store_true",
        help="enable the local D-drive VLM grasp-strategy advisor (Ollama "
             "qwen3-vl at vlm_advisor.base_url): emits a 6-dim strategy JSON "
             "used as a SOFT bias on the scored attitude selection only — "
             "IK/collision/floor gates keep the final veto. Cannot combine "
             "with --teach; any VLM failure falls back to pure geometry",
    )
    parser.add_argument(
        "--vlm-mode",
        choices=("fast", "deep"),
        default=None,
        help="only with --vlm: override vlm_advisor.mode for this run "
             "(fast=qwen3-vl:4b-instruct, deep=qwen3-vl:4b thinking)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        metavar="TEXT",
        help="semantic target instruction for --vlm (e.g. '抓取黄色方块'), "
             "auto-enables --vlm and expands multi-color block vocabulary in memory",
    )
    parser.add_argument(
        "--chat-ui",
        action="store_true",
        help="launch loopback Web live video + Chinese chat console "
             "(http://127.0.0.1:8765), auto-enables --vlm",
    )
    parser.add_argument(
        "--chat-port",
        type=int,
        default=None,
        metavar="PORT",
        help="only with --chat-ui: loopback HTTP port (1024..65535, default 8765)",
    )
    parser.add_argument(
        "--scene-3d",
        action="store_true",
        help="launch read-only 3D scene modeling & RViz-style loopback WebGL2 viewer (http://127.0.0.1:8766)",
    )
    parser.add_argument(
        "--scene-3d-port",
        type=int,
        default=None,
        metavar="PORT",
        help="only with --scene-3d: loopback HTTP port (1024..65535, default 8766)",
    )
    parser.add_argument(
        "--scene-3d-log",
        action="store_true",
        help="only with --scene-3d: record diagnostic session to Log/scene3d/<stamp>/ "
             "(frames.jsonl + anomaly keyframes + summary.json)",
    )
    parser.add_argument(
        "--scene-3d-rust",
        action="store_true",
        help="only with --scene-3d: enable rust_core kernels for 3D scene modeling",
    )
    parser.add_argument(
        "--place-rust",
        action="store_true",
        help="only with --place/--auto-clear: enable rust_core kernels for closed-loop placement",
    )
    return _apply_launch_profile(parser.parse_args(argv), parser=parser)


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
    place_cfg = _start.get("place_cfg")
    vlm_cfg = _start.get("vlm_cfg")
    vlm_client = _start.get("vlm_client")
    scene_3d_cfg = _start.get("scene_3d_cfg")
    place_state: Optional[PlaceSessionState] = (
        PlaceSessionState(place_cfg, forced_zone=getattr(args, "place_zone", None))
        if (place_cfg is not None and place_cfg.enabled) else None
    )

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
    if place_state is not None:
        print(
            "\n[Keys]  G=grasp+place  P=teach tray(教示放置区)  "
            "A=auto-clear(自动清桌)  U=release(松爪)  R=resume  Q/ESC=quit(回家)\n"
        )
        _fz = place_state.forced_zone or place_state.place_cfg.default_zone
        print(f"[Mode] --place: mode={place_state.place_cfg.mode} default_zone={_fz}\n")
    else:
        print("\n[Keys]  G=grasp  U=release(松爪)  R=resume  Q/ESC=quit(回家)\n")
    if args.stop:
        print("[Mode] --stop: G moves to the grasp pose with the gripper open and waits (no close)\n")

    controller: Optional[RebotArmEndPose] = None
    rebotarm: Optional[RebotArm] = None
    grasp_driver: Optional[GraspDriver] = None
    T_hand_eye: Optional[np.ndarray] = None
    yolo_opts: dict[str, Any] = {}
    live_worker: Optional[_LiveInferWorker] = None
    vlm_worker: Optional[Any] = None
    chat_server: Optional[Any] = None
    scene_3d_worker: Optional[Any] = None
    scene_3d_server: Optional[Any] = None
    nbv_hub: Optional[Any] = None
    _vlm_geom_summary: Optional[Any] = None
    _vlm_draw_hud: Optional[Any] = None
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
        _extra_tray_cls = list(place_state.active_exclude_classes()) if place_state is not None else []
        if vlm_client is not None or getattr(args, "vlm", False):
            from utils.grasp_vlm_advisor import VLM_SEMANTIC_EXTRA_CLASSES
            for _vcls in VLM_SEMANTIC_EXTRA_CLASSES:
                if _vcls not in _extra_tray_cls:
                    _extra_tray_cls.append(_vcls)
        model, yolo_opts = load_yolo(
            cfg, project_root=PROJECT_ROOT,
            **({"extra_classes": _extra_tray_cls} if _extra_tray_cls else {}),
        )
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

        if getattr(args, "chat_ui", False) and vlm_client is not None:
            from utils.vlm_chat_ui import VlmChatServer
            _ui_port = int(getattr(args, "chat_port", None) or 8765)
            try:
                chat_server = VlmChatServer(host="127.0.0.1", port=_ui_port)
                _ui_url = chat_server.start()
            except OSError as exc:
                print(f"[Error] --chat-ui 端口 {_ui_port} 启动失败: {exc}，拒绝上电")
                chat_server = None
                return 2
            chat_server.set_state(
                vocab_count=len(yolo_opts.get("custom_classes") or []),
                prompt=getattr(args, "prompt", None),
                vlm_enabled=True,
                auto_grasp=False,
                status_text="空闲就绪",
            )
            chat_server.add_message(
                "system",
                f"实时语义控制台已启动（词表 {len(yolo_opts.get('custom_classes') or [])} 类）。输入想抓的目标并发送即可。",
            )
            print(f"[ChatUI] 本地实时对话界面已启动: {_ui_url}")

        if getattr(args, "scene_3d", False) or (scene_3d_cfg is not None and scene_3d_cfg.enabled):
            from utils.scene_3d import Scene3DWorker, parse_scene_3d_config
            from utils.scene_3d_ui import Scene3DServer
            _eff_s3d = dataclasses.replace(
                scene_3d_cfg if scene_3d_cfg is not None else parse_scene_3d_config(cfg),
                enabled=True,
            )
            if getattr(args, "scene_3d_port", None) is not None:
                _eff_s3d.port = int(args.scene_3d_port)
            if chat_server is not None and int(chat_server.port) == int(_eff_s3d.port):
                print(
                    f"[Error] --scene-3d 端口 {_eff_s3d.port} 与 --chat-ui 端口冲突，拒绝上电",
                    file=sys.stderr,
                )
                return 2
            # 20261129-02: --scene-3d-log enables the diagnostic recorder; the
            # SDK filter hot-toggle callback is bound only when the camera
            # driver supports set_depth_filters (fail-safe otherwise).
            if getattr(args, "scene_3d_log", False):
                _eff_s3d.log_enabled = True
            _sdk_toggle = None
            if hasattr(cam, "set_depth_filters"):
                _sdk_toggle = lambda enabled: cam.set_depth_filters(bool(enabled))  # noqa: E731
            _init_sdk_active = list(
                getattr(cam, "depth_filters_active", None)
                or (getattr(cam, "last_frame_meta", None) or {}).get("depth_filters_active")
                or []
            )
            scene_3d_worker = Scene3DWorker(
                _eff_s3d,
                on_sdk_filter_toggle=_sdk_toggle,
                initial_sdk_filters_active=_init_sdk_active,
            )
            # 实时补看（N 键）：页面点物体 → 主循环空闲时自动移到斜上方抓第二帧 → 回原位。
            if T_hand_eye is not None and not args.dry_run:
                from utils.scene_3d_nbv_core import joint_offset_active
                from utils.scene_3d_nbv_flow import NbvHub
                if joint_offset_active(cfg):
                    print("[Scene3D][NBV] hand_eye_joint_offset_deg 非零，实时补看未启用")
                else:
                    nbv_hub = NbvHub()
            scene_3d_server = Scene3DServer(
                scene_3d_worker, host=_eff_s3d.host, port=_eff_s3d.port, nbv_controller=nbv_hub,
            )
            try:
                _s3d_url = scene_3d_server.start()
            except OSError as exc:
                print(f"[Error] --scene-3d 端口 {_eff_s3d.port} 启动失败: {exc}，拒绝上电")
                scene_3d_worker.close()
                scene_3d_worker = None
                scene_3d_server = None
                return 2
            print(f"[Scene3D] 实时 3D 建模查看器已启动: {_s3d_url}")
            _sdk_st = scene_3d_worker.sdk_filter_status()
            print(
                f"[Scene3D] SDK 深度滤波: {'启用' if _sdk_st['enabled'] else '关闭'}"
                f" 生效={_sdk_st['active'] or '无(原始深度)'}"
            )
            if getattr(args, "scene_3d_log", False):
                _lg_st = scene_3d_worker.logging_status()
                print(f"[Scene3D] 诊断录包目录: {_lg_st.get('dir') or '(创建失败见 warnings)'}")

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
        # 20261128-02: VLM advisor worker — capacity-1 background inference,
        # quiesced together with live_worker during ANY arm motion.
        vlm_target_prompt: Optional[str] = getattr(args, "prompt", None)
        vlm_locked_bbox: Optional[tuple[int, int, int, int]] = None
        vlm_locked_label: str = ""
        _vlm_som_helpers: dict[str, Any] = {}
        if vlm_client is not None and vlm_cfg is not None:
            from utils.grasp_vlm_advisor import (
                VlmAdvisorWorker,
                build_geom_summary as _vgs,
                deduplicate_grasps_nms as _vlm_nms,
                parse_terminal_semantic_cmd as _vlm_parse_cmd,
                prepare_vlm_som_jpeg as _vlm_som_jpeg,
            )
            from utils.live_ui import (
                draw_vlm_hud as _dvh,
                draw_vlm_target_overlay as _dvto,
            )
            vlm_worker = VlmAdvisorWorker(vlm_cfg, client=vlm_client)
            _vlm_geom_summary = _vgs
            _vlm_draw_hud = _dvh
            _vlm_som_helpers = {
                "nms": _vlm_nms,
                "som_jpeg": _vlm_som_jpeg,
                "parse_cmd": _vlm_parse_cmd,
                "draw_target": _dvto,
            }
            print(
                "[VLM] 语义指令已就绪：终端直接输入目标（如「抓取黄色方块」「红色」「蓝色」），"
                "输入 g/G 抓取，输入 clear 取消"
                + (f"（当前预设：「{vlm_target_prompt}」）" if vlm_target_prompt else "")
            )

        def _vlm_som_select(
            img_bgr: np.ndarray,
            cands_in: Sequence[Any],
            instruction: str,
            *,
            T_cb: Any = None,
            table_z_m: Optional[float] = None,
        ) -> tuple[Any, list[Any]]:
            deduped = _vlm_som_helpers["nms"](cands_in)
            if not deduped:
                return None, []
            som_jpeg, chosen = _vlm_som_helpers["som_jpeg"](img_bgr, deduped)
            n = len(chosen)
            summaries: list[dict[str, Any]] = []
            for idx, cg in enumerate(chosen, start=1):
                gs = _vlm_geom_for(cg, T_cb=T_cb, table_z_m=table_z_m)
                gs["pos_hint"] = f"左起第{idx}/{n}"
                summaries.append(gs)
            sel = vlm_client.select_target(som_jpeg, instruction, summaries)
            return sel, chosen

        def _hot_expand_yolo_vocab(
            new_classes: Sequence[str],
            img_bgr: np.ndarray,
            d_mm: np.ndarray,
        ) -> list[str]:
            nonlocal last_results, last_grasps
            if not new_classes or model is None:
                return []
            from utils.grasp_vlm_advisor import expand_yolo_classes as _expand_yc
            if live_worker is not None:
                live_worker.quiesce()
            try:
                added = _expand_yc(model, yolo_opts, list(new_classes))
                if added:
                    last_results, last_grasps = _run_live_infer(img_bgr, d_mm)
                    if chat_server is not None:
                        chat_server.set_state(
                            vocab_count=len(yolo_opts.get("custom_classes") or [])
                        )
            finally:
                if live_worker is not None:
                    live_worker.resume()
            return added

        def _handle_semantic_prompt(
            text: str,
            img_bgr: np.ndarray,
            d_mm: np.ndarray,
            *,
            auto_grasp: bool = False,
        ) -> bool:
            nonlocal vlm_target_prompt, vlm_locked_bbox, vlm_locked_label
            vlm_target_prompt = str(text or "").strip() or None
            vlm_locked_bbox = None
            vlm_locked_label = ""
            if vlm_target_prompt is None:
                return False
            if vlm_worker is not None and not vlm_worker.enabled:
                vlm_worker.toggle_enabled()
            _vT_pre = None
            if T_hand_eye is not None and grasp_driver is not None:
                try:
                    _vT_pre = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                except Exception:
                    _vT_pre = None
            _tbl_z = float(grasp_cfg.get("table_z_m", 0.04))
            _min_mc = float(getattr(vlm_cfg, "min_confidence", 0.60))

            _pre_cands = [g for g in last_grasps if getattr(g, "is_valid", False)]
            _pre_sel, _pre_chosen = (
                _vlm_som_select(
                    img_bgr, _pre_cands, vlm_target_prompt,
                    T_cb=_vT_pre, table_z_m=_tbl_z,
                )
                if _pre_cands else (None, [])
            )
            _matched = (
                _pre_sel is not None
                and _pre_sel.source == "vlm"
                and _pre_sel.matched_index is not None
                and _pre_sel.match_confidence >= _min_mc
            )
            if not _matched:
                suggested = (
                    list(_pre_sel.suggested_classes)
                    if (_pre_sel is not None and _pre_sel.suggested_classes)
                    else vlm_client.extract_open_vocab(vlm_target_prompt)
                )
                if suggested:
                    added = _hot_expand_yolo_vocab(suggested, img_bgr, d_mm)
                    if added:
                        _msg_voc = f"词表已热扩展 +{added}，正在重新检测…"
                        print(f"[YOLO] {_msg_voc}")
                        if chat_server is not None:
                            chat_server.add_message("system", _msg_voc)
                        _pre_cands = [g for g in last_grasps if getattr(g, "is_valid", False)]
                        if _pre_cands:
                            _pre_sel, _pre_chosen = _vlm_som_select(
                                img_bgr, _pre_cands, vlm_target_prompt,
                                T_cb=_vT_pre, table_z_m=_tbl_z,
                            )
                            _matched = (
                                _pre_sel is not None
                                and _pre_sel.source == "vlm"
                                and _pre_sel.matched_index is not None
                                and _pre_sel.match_confidence >= _min_mc
                            )

            if _matched:
                _pbest = _pre_chosen[_pre_sel.matched_index]
                vlm_locked_bbox = getattr(_pbest, "bbox_xyxy", None)
                vlm_locked_label = f"TARGET #{_pre_sel.target_id} ({_pre_sel.match_confidence:.2f})"
                _reply = (
                    f"已锁定 #{_pre_sel.target_id}/{len(_pre_chosen)} "
                    f"[{_pbest.class_name}] 匹配度={_pre_sel.match_confidence:.2f} | "
                    f"策略={_pre_sel.advice.tilt_band}/{_pre_sel.advice.open_axis_pref} | "
                    f"{_pre_sel.advice.thought}"
                )
                print(f"[VLM] 语义锁定「{vlm_target_prompt}」-> {_reply}（输入 g 或按 G 抓取）")
                if chat_server is not None:
                    chat_server.set_state(
                        prompt=vlm_target_prompt,
                        locked_label=vlm_locked_label,
                        vlm_enabled=(vlm_worker.enabled if vlm_worker is not None else True),
                    )
                    chat_server.add_message("assistant", _reply)
                _auto_gate = max(0.75, _min_mc)
                return bool(auto_grasp and _pre_sel.match_confidence >= _auto_gate)

            _pwhy = (
                (_pre_sel.reason or _pre_sel.advice.thought)
                if _pre_sel is not None else "画面未检出候选"
            )
            _miss_reply = f"未找到匹配「{vlm_target_prompt}」的目标（{_pwhy}），已保持指令并拒抓无关物体。"
            print(f"[VLM] {_miss_reply}")
            if chat_server is not None:
                chat_server.set_state(
                    prompt=vlm_target_prompt,
                    locked_label="",
                    vlm_enabled=(vlm_worker.enabled if vlm_worker is not None else True),
                )
                chat_server.add_message("assistant", _miss_reply)
            return False

        def _vlm_geom_for(grasp: Any, *, reach_m: Any = None,
                          others: Any = (), T_cb: Any = None,
                          table_z_m: Optional[float] = None) -> dict[str, Any]:
            hint = (f"{len(others)} other detection(s)"
                    if others else "isolated target")
            eff_reach = reach_m
            eff_height = None
            pos = getattr(grasp, "position", None)
            if T_cb is not None and pos is not None:
                try:
                    T = np.asarray(T_cb, dtype=np.float64)
                    p = T[:3, :3] @ np.asarray(pos, dtype=np.float64) + T[:3, 3]
                    if eff_reach is None:
                        eff_reach = math.hypot(float(p[0]), float(p[1]))
                    if table_z_m is not None and math.isfinite(float(table_z_m)):
                        dh = float(p[2]) - float(table_z_m)
                        if dh > 0.005:
                            eff_height = dh
                except Exception:
                    pass
            return _vlm_geom_summary(grasp, reach_m=eff_reach,
                                     height_m=eff_height,
                                     nearby_hint=hint)

        def _vlm_xy_base(grasp: Any, T_cb: Any) -> Optional[tuple[float, float]]:
            pos = getattr(grasp, "position", None)
            if T_cb is None or pos is None:
                return None
            try:
                T = np.asarray(T_cb, dtype=np.float64)
                p = T[:3, :3] @ np.asarray(pos, dtype=np.float64) + T[:3, 3]
                return (float(p[0]), float(p[1]))
            except Exception:
                return None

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
            if chat_server is not None:
                chat_server.set_state(busy=True, busy_reason="机械臂运动中")
            if live_worker is not None:
                live_worker.quiesce()
            if vlm_worker is not None:
                vlm_worker.quiesce()
            if scene_3d_worker is not None:
                scene_3d_worker.quiesce(clear_temporal=True)
            _ui_ka.reset()
            _safe_exit_mod._ui_stage_hook = _ui_ka.stage_hook
            _safe_exit_mod._ui_pump_hook = _ui_ka.pump_hook

        def _leave_motion_ui() -> None:
            _safe_exit_mod._ui_pump_hook = None
            _safe_exit_mod._ui_stage_hook = None
            _ui_ka.reset()
            if chat_server is not None:
                chat_server.set_state(busy=False, busy_reason="")
            if live_worker is not None:
                live_worker.resume()
            if vlm_worker is not None:
                vlm_worker.resume()
            if scene_3d_worker is not None:
                scene_3d_worker.resume()

        def _remount_free_j1(cur_need_ready: Optional[bool] = None) -> None:
            nonlocal j1_teach_session, q_ready_orig, j1_soft_start_t, j1_soft_active
            nr = need_ready if cur_need_ready is None else cur_need_ready
            if not nr:
                j1_teach_session, q_ready_orig, j1_soft_start_t = _mount_free_j1(
                    controller, grasp_driver, grasp_cfg, log=print
                )
                j1_soft_active = True

        def _run_single_grasp_round(
            *,
            skip_return_ready: bool = False,
            remount_free_j1_on_done: bool = True,
            allow_refresh_trays: bool = True,
        ) -> dict[str, Any]:
            nonlocal j1_teach_session, q_ready_orig, j1_soft_start_t, j1_soft_active
            nonlocal ready_override_data, need_ready, frozen, last_display
            nonlocal last_results, last_grasps, _active_obs_recorder

            def _round_res(status: str, **extra: Any) -> dict[str, Any]:
                out = {
                    "status": status,
                    "should_break": False,
                    "grasp_ok": False,
                    "holding_at_grasp": False,
                    "held_low": False,
                    "need_ready": need_ready,
                    "estop_triggered": False,
                    "class_name": "",
                    "table_z_m": float(grasp_cfg.get("table_z_m", 0.04)),
                    "ready_override_data": ready_override_data,
                }
                out.update(extra)
                return out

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
                    if remount_free_j1_on_done:
                        _remount_free_j1(need_ready)
                except EStopAbort:
                    need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                    _estop_ctx("idle (live view)")
                    return _round_res("estop", estop_triggered=True)
                _estop_ctx("idle (live view)")
                return _round_res("need_ready_reset")

            print("\n[G] Capture and estimate grasp")
            _g_trace_start_mono = time.monotonic() - 0.5
            snap_color, snap_depth = cam.get_frame()
            if snap_color is None or snap_depth is None:
                print("[G] Frame capture failed")
                return _round_res("capture_failed")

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

            if (
                allow_refresh_trays
                and place_state is not None
                and place_state.place_cfg.mode == "dynamic"
            ):
                _dyn = refresh_dynamic_drop_zones(
                    place_state,
                    global_cam_session=global_cam_session,
                    model=model,
                    yolo_opts=yolo_opts,
                    grasp_cfg=grasp_cfg,
                    j1_limits=j1_limits,
                    j1_margin_rad=j1_margin_rad,
                    wrist_grasps=snap_grasps,
                    T_cam2base=T_cam2base,
                    log=print,
                )
                if not _dyn.get("ok"):
                    print("[Place][Dyn] 未检出视觉托盘，中止本轮抓取")
                    if remount_free_j1_on_done:
                        _remount_free_j1(need_ready)
                    return _round_res("no_dynamic_tray")

            _excl_zones = place_state.active_exclude_zones() if place_state is not None else None
            _excl_cls = place_state.active_exclude_classes() if place_state is not None else None
            _sel_kw: dict[str, Any] = {}
            if _excl_zones:
                _sel_kw["exclude_zones"] = _excl_zones
            if _excl_cls:
                _sel_kw["exclude_classes"] = _excl_cls

            _use_vlm_som = (
                bool(vlm_target_prompt)
                and vlm_client is not None
                and vlm_cfg is not None
                and (vlm_worker is None or vlm_worker.enabled)
            )
            _som_vlm_advice = None
            _ops = _side_session_ops(_show_scaled)
            _gcam_res: Optional[dict[str, Any]] = None

            if _use_vlm_som:
                _kept_som, dropped_reach = filter_grasps_within_reach(
                    snap_grasps, T_cam2base, max_reach,
                    j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                    **_sel_kw,
                )
                if not _kept_som and global_cam_session is not None:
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
                        **_sel_kw,
                    )
                    need_ready = bool(_gcam_res["need_ready"])
                    ready_override_data = _gcam_res["ready_override_data"]
                    if _gcam_res["status"] == "found":
                        dropped_reach = _gcam_res["dropped_reach"]
                        snap_color = _gcam_res["snap_color"]
                        snap_depth = _gcam_res["snap_depth"]
                        snap_results = _gcam_res["snap_results"]
                        snap_grasps = _gcam_res["snap_grasps"]
                        T_cam2base = _gcam_res["T_cam2base"]
                        _kept_som, dropped_reach = filter_grasps_within_reach(
                            snap_grasps, T_cam2base, max_reach,
                            j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                            **_sel_kw,
                        )
                    elif _gcam_res["status"] in (
                        "estop", "no_target", "turn_failed", "resnap_failed", "resnap_no_best",
                    ):
                        if _gcam_res["status"] == "estop":
                            frozen = False
                            last_display = None
                        if remount_free_j1_on_done and _gcam_res.get("remount_free_j1"):
                            _remount_free_j1(need_ready)
                        return _round_res(
                            str(_gcam_res["status"]),
                            estop_triggered=(_gcam_res["status"] == "estop"),
                        )
                best = None
                best_reach_m = None
                if _kept_som:
                    _sel, _som_chosen = _vlm_som_select(
                        snap_color, _kept_som, str(vlm_target_prompt),
                        T_cb=T_cam2base,
                        table_z_m=float(grasp_cfg.get("table_z_m", 0.04)),
                    )
                    _min_mc = float(getattr(vlm_cfg, "min_confidence", 0.60))
                    if (_sel is not None and _sel.source == "vlm"
                            and _sel.matched_index is not None
                            and _sel.match_confidence >= _min_mc):
                        best = _som_chosen[_sel.matched_index]
                        best_reach_m = (
                            grasp_reach_xy(best, T_cam2base)
                            if T_cam2base is not None else None
                        )
                        _som_vlm_advice = _sel.advice
                        vlm_locked_bbox = getattr(best, "bbox_xyxy", None)
                        vlm_locked_label = f"TARGET #{_sel.target_id} ({_sel.match_confidence:.2f})"
                        print(
                            f"[VLM] 语义选中 #{_sel.target_id}/{len(_som_chosen)} "
                            f"cls={best.class_name!r} match={_sel.match_confidence:.2f} "
                            f"lat={_sel.advice.latency_ms:.0f}ms | {_sel.advice.thought}"
                        )
                    else:
                        _why = (_sel.reason or _sel.advice.thought) if _sel is not None else "no_candidates"
                        print(f"[VLM] 未找到匹配「{vlm_target_prompt}」的目标（{_why}），本次不抓")
                        vlm_locked_bbox = None
                        vlm_locked_label = ""
                        if remount_free_j1_on_done:
                            _remount_free_j1(need_ready)
                        return _round_res("no_target")
            else:
                best, best_reach_m, dropped_reach = select_grasp_within_reach(
                    snap_grasps, T_cam2base, max_reach,
                    j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                    **_sel_kw,
                )
            if not _use_vlm_som and best is None and global_cam_session is not None:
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
                    **_sel_kw,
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
                    if remount_free_j1_on_done and _gcam_res.get("remount_free_j1"):
                        _remount_free_j1(need_ready)
                    return _round_res(
                        str(_gcam_res["status"]),
                        estop_triggered=(_gcam_res["status"] == "estop"),
                    )

            if best is None:
                print_no_valid_grasp_diag(
                    snap_grasps, T_cam2base, j1_limits, j1_margin_rad,
                    end_margin_deg, max_reach, steepest_max_tilt, dropped_reach,
                )
                if remount_free_j1_on_done and _gcam_res is not None and _gcam_res.get("remount_free_j1"):
                    _remount_free_j1(need_ready)
                return _round_res("no_target")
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
                return _round_res("no_hand_eye")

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

            # 20261128-02: one VLM advice per G — cache hit ~0 ms, miss does a
            # single short-timeout sync infer; fallback advice is a no-op.
            vlm_advice = _som_vlm_advice
            if vlm_advice is not None:
                print(
                    f"[VLM] som advice: tilt={vlm_advice.tilt_band} "
                    f"dir={vlm_advice.approach_dir} "
                    f"part={vlm_advice.target_part} "
                    f"axis={vlm_advice.open_axis_pref} "
                    f"upright={vlm_advice.keep_upright} "
                    f"force={vlm_advice.force_level} "
                    f"conf={vlm_advice.confidence:.2f} "
                    f"lat={vlm_advice.latency_ms:.0f}ms "
                    f"src={vlm_advice.source}"
                    + (f" | {vlm_advice.thought}"
                       if vlm_advice.thought else ""))
            elif vlm_worker is not None:
                _vothers = [g for g in snap_grasps
                            if g is not best and getattr(g, "is_valid", False)]
                _vgeom = _vlm_geom_for(
                    best, reach_m=best_reach_m, others=_vothers,
                    T_cb=T_cam2base, table_z_m=table_z_m)
                _vxy = _vlm_xy_base(best, T_cam2base)
                vlm_advice = vlm_worker.get_cached(
                    xy_m=_vxy, class_name=getattr(best, "class_name", None))
                _vsrc = "cache"
                if vlm_advice is None:
                    _vsrc = "sync"
                    vlm_advice = vlm_worker.request_sync(
                        snap_color, getattr(best, "bbox_xyxy", None),
                        _vgeom, _vxy)
                if vlm_advice is not None:
                    print(
                        f"[VLM] {_vsrc} advice: tilt={vlm_advice.tilt_band} "
                        f"dir={vlm_advice.approach_dir} "
                        f"part={vlm_advice.target_part} "
                        f"axis={vlm_advice.open_axis_pref} "
                        f"upright={vlm_advice.keep_upright} "
                        f"force={vlm_advice.force_level} "
                        f"conf={vlm_advice.confidence:.2f} "
                        f"lat={vlm_advice.latency_ms:.0f}ms "
                        f"src={vlm_advice.source}"
                        + (f" | {vlm_advice.thought}"
                           if vlm_advice.thought else ""))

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
                vlm_advice=vlm_advice, vlm_cfg=vlm_cfg,
                estop=estop, window_name=window_name, display_scale=display_scale,
                dry_run=args.dry_run, args_log=bool(args.log),
                remount_free_j1_fn=(
                    _remount_free_j1 if remount_free_j1_on_done else (lambda _nr: None)
                ),
            )
            if side_preplan and side_reobs_cfg["side_mode"] in ("j1_aim_direct", "continuous_retarget"):
                _st = run_direct_aim_stage(
                    **_stage_base, stop_record=stop_record, servo_dir_rel=servo_dir_rel,
                    q_ready_orig=q_ready_orig, side_reobs_cfg=side_reobs_cfg, j1lead_cfg=j1lead_cfg,
                    **_sel_kw,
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
                return _round_res(
                    "stage_aborted",
                    class_name=str(getattr(best, "class_name", "")),
                    table_z_m=table_z_m,
                )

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
            _exec_stage_kw: dict[str, Any] = {}
            if skip_return_ready or not remount_free_j1_on_done:
                _exec_stage_kw["skip_return_ready"] = bool(skip_return_ready)
                _exec_stage_kw["remount_free_j1_on_done"] = bool(remount_free_j1_on_done)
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
                **_exec_stage_kw,
            )
            need_ready = _exec_res["need_ready"]
            frozen = _exec_res["frozen"]
            last_display = _exec_res["last_display"]
            _grasp_ok = bool(_exec_res.get("grasp_ok", False))
            if _exec_res.get("should_break"):
                _round_status = "quit"
            elif _exec_res.get("estop_triggered"):
                _round_status = "estop"
            elif _exec_res.get("aborted"):
                _round_status = "aborted"
            elif args.dry_run:
                _round_status = "dry_run"
            else:
                _round_status = "ok" if _grasp_ok else "failed"

            _c2_rt = exec_report.get("c2_retarget") if isinstance(exec_report, dict) else None
            _final_grasp6d = exec_report.get("final_grasp6d")
            if _final_grasp6d is None and isinstance(_c2_rt, dict) and _c2_rt.get("applied"):
                _final_grasp6d = _c2_rt.get("grasp6d_new")
            if _final_grasp6d is None:
                _final_grasp6d = grasp6d
            _servo_result = ((_prep.get("servo_state") or {}).get("result") if isinstance(_prep, dict) else None)
            _live_table_z = None
            if isinstance(_c2_rt, dict) and _c2_rt.get("applied"):
                _live_table_z = _c2_rt.get("live_table_z_m")
            if _live_table_z is None:
                _live_table_z = getattr(_servo_result, "live_table_z_m", None)
            if _live_table_z is None and isinstance(bf_info, dict):
                _live_table_z = bf_info.get("z_floor_table_m")
            if _live_table_z is None or not math.isfinite(float(_live_table_z)):
                _live_table_z = table_z_m
            def _positive_dim_m(val: Any) -> Optional[float]:
                try:
                    f = float(val)
                except (TypeError, ValueError):
                    return None
                return f if math.isfinite(f) and f > 1e-4 else None

            _place_ctx = PlaceGraspContext(
                final_grasp6d=tuple(float(v) for v in _final_grasp6d) if _final_grasp6d is not None else None,
                grasp_tilt_deg=grasp_tilt_from_pose6d(_final_grasp6d),
                grasp_z_m=float(_final_grasp6d[2]) if _final_grasp6d is not None else None,
                live_table_z_m=float(_live_table_z),
                jaw_width_m=_positive_dim_m(getattr(best, "jaw_width_m", None)),
                object_length_m=_positive_dim_m(getattr(best, "object_length_m", None)),
            )
            return _round_res(
                _round_status,
                should_break=bool(_exec_res.get("should_break", False)),
                grasp_ok=_grasp_ok,
                holding_at_grasp=bool(_exec_res.get("holding_at_grasp", False)),
                held_low=bool(_exec_res.get("held_low", False)),
                estop_triggered=bool(_exec_res.get("estop_triggered", False)),
                class_name=str(_exec_res.get("class_name") or getattr(best, "class_name", "")),
                table_z_m=table_z_m,
                place_grasp_context=_place_ctx,
            )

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
                # 20261128-02: feed the newest stable wrist target to the VLM
                # advisor (worker self-gates on idle stability + cache).
                if vlm_worker is not None and frame_index % 2 == 0:
                    _vb = select_best_grasp(last_grasps)
                    if (_vb is not None and getattr(_vb, "is_valid", False)
                            and getattr(_vb, "position", None) is not None):
                        _vT = None
                        if T_hand_eye is not None and grasp_driver is not None:
                            try:
                                _vT = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                            except Exception:
                                _vT = None
                        _voth = [g for g in last_grasps
                                 if g is not _vb
                                 and getattr(g, "is_valid", False)]
                        vlm_worker.submit(
                            color_bgr, getattr(_vb, "bbox_xyxy", None),
                            _vlm_geom_for(
                                _vb, others=_voth, T_cb=_vT,
                                table_z_m=float(grasp_cfg.get("table_z_m", 0.04))),
                            _vlm_xy_base(_vb, _vT))
                if scene_3d_worker is not None:
                    _s3d_q = None
                    if controller is not None:
                        try:
                            _s3d_q = _read_arm_joint_positions(controller)
                        except Exception:
                            _s3d_q = None
                    _s3d_Tcb = None
                    if T_hand_eye is not None and grasp_driver is not None:
                        try:
                            _s3d_Tcb = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                        except Exception:
                            _s3d_Tcb = None
                    scene_3d_worker.submit(
                        color_bgr, depth_mm, K, _s3d_Tcb, _s3d_q,
                        grasps=last_grasps, T_hand_eye=T_hand_eye,
                    )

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
                _pp_kw: dict[str, Any] = {}
                if place_state is not None:
                    _pp_kw = dict(
                        exclude_zones=place_state.active_exclude_zones(),
                        exclude_classes=place_state.active_exclude_classes(),
                        drop_zones=list(place_state.active_zones.values()),
                        zone_counts=place_state.slot_counts,
                    )
                display = compose_dual_live_preview(
                    display,
                    global_cam_session,
                    last_global_results,
                    grasp_cfg=grasp_cfg,
                    max_reach=_g_max_reach,
                    j1_limits=_g_j1_limits,
                    j1_margin_rad=_g_j1_margin_rad,
                    cv2_mod=cv2,
                    **_pp_kw,
                )
            if vlm_locked_bbox is not None and "draw_target" in _vlm_som_helpers:
                _vlm_som_helpers["draw_target"](
                    display, vlm_locked_bbox, vlm_locked_label or "TARGET", cv2_mod=cv2)
            if vlm_worker is not None and _vlm_draw_hud is not None:
                _hud_txt = vlm_worker.hud_text()
                if vlm_target_prompt:
                    _hud_txt = f"{_hud_txt} | [PROMPT] {vlm_locked_label or 'ready'}"
                _vlm_draw_hud(display, _hud_txt, cv2_mod=cv2)
            if chat_server is not None:
                chat_server.update_frame(display)
                chat_server.set_state(
                    prompt=vlm_target_prompt,
                    locked_label=vlm_locked_label,
                    vlm_enabled=(vlm_worker.enabled if vlm_worker is not None else True),
                )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            _term_cmd: tuple[str, str] = ("noop", "")
            _ui_trigger_grasp = False
            _ui_trigger_open = False
            if (vlm_client is not None and not frozen
                    and "parse_cmd" in _vlm_som_helpers):
                _term_line = _side_stdin_poll()
                if _term_line is not None:
                    _term_cmd = _vlm_som_helpers["parse_cmd"](_term_line)
                    if _term_cmd[0] == "clear":
                        vlm_target_prompt = None
                        vlm_locked_bbox = None
                        vlm_locked_label = ""
                        print("[VLM] 已取消语义锁定，恢复自动默认目标选择")
                        if chat_server is not None:
                            chat_server.set_state(prompt=None, locked_label="")
                            chat_server.add_message("system", "已取消语义锁定，恢复默认选择。")
                    elif _term_cmd[0] == "open_gripper":
                        _ui_trigger_open = True
                    elif _term_cmd[0] == "grasp":
                        _ui_trigger_grasp = True
                    elif _term_cmd[0] == "prompt":
                        if chat_server is not None:
                            chat_server.add_message("user", _term_cmd[1])
                        if _handle_semantic_prompt(_term_cmd[1], color_bgr, depth_mm, auto_grasp=False):
                            _ui_trigger_grasp = True
            if chat_server is not None and not frozen and not _ui_trigger_grasp:
                _wcmd = chat_server.poll_command()
                if _wcmd is not None:
                    _ctype = _wcmd.get("type")
                    if _ctype == "chat":
                        if _handle_semantic_prompt(
                            str(_wcmd.get("text") or ""),
                            color_bgr, depth_mm,
                            auto_grasp=bool(_wcmd.get("auto_grasp", False)),
                        ):
                            _ui_trigger_grasp = True
                    elif _ctype == "grasp":
                        _ui_trigger_grasp = True
                    elif _ctype == "open_gripper":
                        _ui_trigger_open = True
                    elif _ctype == "clear":
                        vlm_target_prompt = None
                        vlm_locked_bbox = None
                        vlm_locked_label = ""
                        print("[VLM] 已取消语义锁定，恢复自动默认目标选择")
                        chat_server.set_state(prompt=None, locked_label="")
                        chat_server.add_message("system", "已取消语义锁定，恢复默认选择。")
                    elif _ctype == "toggle_vlm" and vlm_worker is not None:
                        _ven = vlm_worker.toggle_enabled()
                        if not _ven:
                            vlm_locked_bbox = None
                            vlm_locked_label = ""
                        chat_server.set_state(vlm_enabled=_ven, locked_label=vlm_locked_label)
                        chat_server.add_message("system", "VLM 已启用" if _ven else "VLM 已暂停（纯几何选解）")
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
            if key in (ord("u"), ord("U")) or _ui_trigger_open:
                if grasp_driver is not None:
                    _estop_ctx("U: open gripper")
                    try:
                        grasp_driver.open_gripper()
                        print("[U] 夹爪已松开，可继续 G 抓取或 Q 回家")
                        if chat_server is not None:
                            chat_server.add_message("system", "夹爪已松开。")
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

            if key in (ord("p"), ord("P")):
                _enter_motion_ui()
                try:
                    _p_res = teach_drop_zone_key_p(
                        place_state,
                        wrist_cam=cam,
                        controller=controller,
                        grasp_driver=grasp_driver,
                        cfg=cfg,
                        ready_cfg=ready_cfg,
                        grasp_cfg=grasp_cfg,
                        j1lead_cfg=j1lead_cfg,
                        need_ready=need_ready,
                        j1_soft_active=j1_soft_active,
                        j1_teach_session=j1_teach_session,
                        q_ready_orig=q_ready_orig,
                        ready_override_data=ready_override_data,
                        max_reach=_g_max_reach,
                        j1_limits=_g_j1_limits,
                        j1_margin_rad=_g_j1_margin_rad,
                        window_name=window_name,
                        display_scale=display_scale,
                        project_root=PROJECT_ROOT,
                        ops=_side_session_ops(_show_scaled),
                        K=K,
                        T_hand_eye=T_hand_eye,
                        log=print,
                    )
                    j1_soft_active = _p_res["j1_soft_active"]
                    j1_teach_session = _p_res["j1_teach_session"]
                    q_ready_orig = _p_res["q_ready_orig"]
                    j1_soft_start_t = _p_res["j1_soft_start_t"]
                    ready_override_data = _p_res["ready_override_data"]
                except EStopAbort:
                    j1_soft_active = False
                    j1_teach_session = None
                    need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                frozen = False
                last_display = None
                continue

            if key in (ord("a"), ord("A")):
                if place_state is None:
                    print("[A] 连续清桌未启用（请加 --place 或 --auto-clear）")
                    continue
                _enter_motion_ui()
                _ac_res = run_auto_clear_loop(
                    place_state=place_state,
                    run_grasp_round=lambda **kw: _run_single_grasp_round(
                        allow_refresh_trays=(global_cam_session is None), **kw,
                    ),
                    controller=controller,
                    grasp_driver=grasp_driver,
                    ready_cfg=ready_cfg,
                    cfg=cfg,
                    grasp_cfg=grasp_cfg,
                    j1lead_cfg=j1lead_cfg,
                    estop=estop,
                    cam=cam,
                    window_name=window_name,
                    display_scale=display_scale,
                    global_cam_session=global_cam_session,
                    model=model,
                    yolo_opts=yolo_opts,
                    j1_limits=_g_j1_limits,
                    j1_margin_rad=_g_j1_margin_rad,
                    need_ready=need_ready,
                    j1_soft_active=j1_soft_active,
                    j1_teach_session=j1_teach_session,
                    q_ready_orig=q_ready_orig,
                    ready_override_data=ready_override_data,
                    dry_run=bool(args.dry_run),
                    args_log=bool(args.log),
                    project_root=PROJECT_ROOT,
                    ops=_side_session_ops(_show_scaled),
                    cv2_mod=cv2,
                    wrist_K=K,
                    T_hand_eye=T_hand_eye,
                    wrist_image_shape=(int(depth_mm.shape[0]), int(depth_mm.shape[1])),
                    log=print,
                )
                need_ready = bool(_ac_res["need_ready"])
                j1_soft_active = bool(_ac_res["j1_soft_active"])
                j1_teach_session = _ac_res["j1_teach_session"]
                q_ready_orig = _ac_res["q_ready_orig"]
                j1_soft_start_t = float(_ac_res["j1_soft_start_t"])
                ready_override_data = _ac_res["ready_override_data"]
                frozen = False
                last_display = None
                if _ac_res.get("stop_reason") == "operator_quit":
                    break
                continue

            if key in (ord("v"), ord("V")):
                if vlm_worker is None:
                    print("[VLM] 未启用（需 --vlm）")
                elif vlm_worker.toggle_enabled():
                    print("[VLM] 已启用 — 对当前目标强制重想…")
                    _vvb = select_best_grasp(last_grasps)
                    if (_vvb is not None and getattr(_vvb, "is_valid", False)
                            and getattr(_vvb, "position", None) is not None):
                        _vT = None
                        if T_hand_eye is not None and grasp_driver is not None:
                            try:
                                _vT = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                            except Exception:
                                _vT = None
                        _voth = [g for g in last_grasps
                                 if g is not _vvb
                                 and getattr(g, "is_valid", False)]
                        _vadv = vlm_worker.request_sync(
                            color_bgr, getattr(_vvb, "bbox_xyxy", None),
                            _vlm_geom_for(
                                _vvb, others=_voth, T_cb=_vT,
                                table_z_m=float(grasp_cfg.get("table_z_m", 0.04))),
                            _vlm_xy_base(_vvb, _vT))
                        print("[VLM] advice " + json.dumps(
                            _vadv.to_dict(), ensure_ascii=False))
                    else:
                        print("[VLM] 无有效目标 — 等待预览稳定后自动推理")
                else:
                    vlm_locked_bbox = None
                    vlm_locked_label = ""
                    print("[VLM] 已暂停 — 退回纯几何选解")
                continue

            _nbv_req = nbv_hub.take() if nbv_hub is not None else None
            if _nbv_req is not None:
                if controller is None or need_ready or not robot_ready:
                    nbv_hub.set("failed", "机械臂未就绪（急停后需先 G 回 ready），未运动。")
                    continue
                from utils.scene_3d_nbv_flow import (
                    make_hardware_live_factory, nbv_scene_config, first_frame_objects, run_embedded_request,
                )
                _enter_motion_ui()
                new_override, ok = _stiffen_j1_and_update_ready(
                    j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig
                )
                if ok:
                    ready_override_data = new_override
                j1_soft_active = False
                j1_teach_session = None
                _estop_ctx("N: 实时补看")
                try:
                    _nbv_cfg = nbv_scene_config(cfg)
                    _nbv_capture, _nbv_make = make_hardware_live_factory(
                        controller=controller, cam=cam, T_hand_eye=T_hand_eye, config=cfg, nbv_cfg=_nbv_cfg,
                        max_joint_vel=float(ready_cfg.get("max_joint_vel", 0.9)),
                        trace=lambda seg: _trace_mark(grasp_driver, seg),
                    )
                    if not run_embedded_request(
                        nbv_hub, _nbv_req, live_cfg=_eff_s3d, config=cfg, T_hand_eye=T_hand_eye,
                        capture=_nbv_capture, first_objects=lambda v: first_frame_objects(v, _nbv_cfg),
                        make_live=_nbv_make,
                    ):
                        need_ready = True
                except EStopAbort:
                    nbv_hub.set("failed", "急停触发：保持当前姿态，不再下发补看运动。")
                    need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                except Exception as exc:
                    nbv_hub.set("failed", f"补看异常中止（{type(exc).__name__}: {exc}），机械臂保持当前姿态。")
                    print(f"[NBV][WARN] {exc}")
                    need_ready = True
                finally:
                    _estop_ctx("idle (live view)")
                if not need_ready:
                    _remount_free_j1(need_ready)
                frozen = False
                last_display = None
                continue

            if key in (ord("g"), ord("G")) or _ui_trigger_grasp:
                vlm_locked_bbox = None
                vlm_locked_label = ""
                if place_state is None:
                    _g_res = _run_single_grasp_round(
                        skip_return_ready=False, remount_free_j1_on_done=True,
                    )
                    if chat_server is not None:
                        _gst = str(_g_res.get("status") or "?")
                        _gcls = str(_g_res.get("class_name") or "")
                        chat_server.add_message(
                            "system",
                            f"本轮抓取结束: status={_gst}" + (f" target={_gcls}" if _gcls else ""),
                        )
                        chat_server.set_state(locked_label="")
                    if _g_res.get("should_break"):
                        break
                    continue
                _g_res = _run_single_grasp_round(
                    skip_return_ready=not args.dry_run and not args.stop,
                    remount_free_j1_on_done=False,
                )
                if chat_server is not None:
                    _gst = str(_g_res.get("status") or "?")
                    _gcls = str(_g_res.get("class_name") or "")
                    chat_server.add_message(
                        "system",
                        f"本轮抓取阶段结束: status={_gst}" + (f" target={_gcls}" if _gcls else ""),
                    )
                    chat_server.set_state(locked_label="")
                if _g_res.get("should_break"):
                    break
                if (
                    (_g_res.get("grasp_ok") or (args.dry_run and _g_res.get("status") == "dry_run"))
                    and not args.stop
                    and not _g_res.get("held_low")
                ):
                    try:
                        _pres = execute_place_sequence(
                            controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                            place_state, str(_g_res.get("class_name", "")),
                            holding_at_grasp=bool(_g_res.get("holding_at_grasp", False)),
                            table_z_m=float(_g_res.get("table_z_m", grasp_cfg.get("table_z_m", 0.0))),
                            j1lead_cfg=j1lead_cfg,
                            dry_run=bool(args.dry_run),
                            ops=_side_session_ops(_show_scaled),
                            wrist_cam=cam,
                            K=K,
                            T_hand_eye=T_hand_eye,
                            wrist_image_shape=(int(depth_mm.shape[0]), int(depth_mm.shape[1])),
                            grasp_context=_g_res.get("place_grasp_context"),
                            log=print,
                        )
                        if not _pres.get("ok") and _pres.get("held_low"):
                            need_ready = True
                    except EStopAbort:
                        need_ready = not _estop_recover(estop, controller, cam, window_name, display_scale)
                if not need_ready and not _g_res.get("held_low"):
                    _remount_free_j1(need_ready)
                frozen = False
                last_display = None
                continue
    finally:
        if scene_3d_server is not None:
            try:
                scene_3d_server.close()
            except Exception:
                pass
        if scene_3d_worker is not None:
            try:
                scene_3d_worker.close()
            except Exception:
                pass
        if chat_server is not None:
            try:
                chat_server.close()
            except Exception:
                pass
        if vlm_worker is not None:
            try:
                vlm_worker.close()
            except Exception:
                pass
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
