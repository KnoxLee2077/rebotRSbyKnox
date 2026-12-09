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
    check_workspace_startup,
    fit_table_plane_base,
    get_end_margin_deg,
    j1_needed_rad,
    make_controller_ik_check,
    measure_top_surface_base,
    observe_pose_for,
    filter_grasps_within_reach,
    plane_height_at,
    predict_pixel,
    reassociate_grasp,
    select_grasp_within_reach,
    set_cpp_vision_enabled,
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
    mat4_to_pose6d,
    pose6d_to_mat4,
    rotation_matrix_to_euler_zyx,
    transform_grasp_pose_to_base,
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
    _retry_grasp, _execute_grasp, _pregrasp_ptp, _reobserve,
    _wait_arm_still, _blended_lift_to_pose, _wait_settle,
    _reobserve_public, _fit_plane_and_correct, _read_arm_joint_positions, _render_display,
    get_max_joint_vel, get_max_joint_jerk,
    _print_best_grasp, _tracking_report, _to_jsonable,
    _move_ready_g, parse_j1lead_config, set_j1lead_config, _trace_mark,
    rotate_j1_to_rad, _j1_aim_at_ready, parse_side_reobserve_cfg,
)
import utils.global_cam_bridge as gcb  # noqa: F401 — 2026-11-23-06: global desk cam bridge
from utils.side_gates import build_side_env, side_confirm_prompt  # --side safety layer
from utils.teach_flow import (  # noqa: F401
    _parse_teach_joints, _create_free_j1_teach_lock, _mount_free_j1,
    _stiffen_teach_lock, _stiffen_j1_and_update_ready,
    _teach_retreat6d, _write_stop_info, _teach_carry_to_ready, _teach_release, _stop_inspection,
)
from utils.attitude_candidates import (  # noqa: F401 — attitude_select (scored mode)
    apply_side_preset, kinematics_for,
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
    build_servo_adjust_hook,
    confirm_side_execution,
    execute_planned_grasp_stage,
    init_side_env_with_log,
    parse_grasp_runtime_params,
    run_direct_aim_stage,
    start_continuous_obs_session,
    validate_side_startup_gates,
)
from utils.global_cam_flow import (  # noqa: F401 — T2 global cam orchestration
    GlobalCamSession,
    init_global_cam_session,
    predict_global_frame,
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
from utils.live_loop import (  # noqa: F401 — D2 live event loop & UI servers
    LiveSessionState,
    close_live_ui_servers,
    run_live_event_loop,
    run_single_grasp_round,
    start_scene_3d_server,
    warmup_global_cam_yolo,
)
from utils.vlm_flow import start_chat_ui_server  # noqa: F401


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
        move_ready=_move_ready,
        move_ready_g=_move_ready_g,
        try_global_blindspot_resnap=try_global_blindspot_resnap,
        print_no_valid_grasp_diag=print_no_valid_grasp_diag,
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
    if getattr(args, "scene_3d_cpp", False) and not getattr(args, "scene_3d", False):
        _msg = "--scene-3d-cpp only applies together with --scene-3d"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "scene_3d_live_map", False) and not getattr(args, "scene_3d", False):
        _msg = "--scene-3d-live-map only applies together with --scene-3d"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "place_cpp", False) and not (
        getattr(args, "place", False) or getattr(args, "auto_clear", False)
    ):
        _msg = "--place-cpp only applies together with --place or --auto-clear"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "place_container", False):
        if getattr(args, "stop", False) or getattr(args, "teach", False) or getattr(args, "no_estop", False):
            _msg = "--place-container cannot be combined with --stop, --teach, or --no-estop"
            if parser is not None:
                parser.error(_msg)
            print(_msg, file=sys.stderr)
            raise SystemExit(2)
        if not getattr(args, "auto_clear", False):
            args.place = True
        if getattr(args, "place_zone", None) is None:
            args.place_zone = "pen_holder"
    if getattr(args, "place_teach", False):
        if (
            getattr(args, "stop", False)
            or getattr(args, "teach", False)
            or getattr(args, "dry_run", False)
            or getattr(args, "no_estop", False)
        ):
            _msg = "--place-teach cannot be combined with --stop, --teach, --dry-run, or --no-estop"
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
    # 20261201-04: dataset recording is motion-production instrumentation;
    # reject dry/inspection modes and a bare directory override before power-on.
    if getattr(args, "dataset_dir", None) is not None and not getattr(args, "dataset_log", False):
        _msg = "--dataset-dir only applies together with --dataset-log"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    if getattr(args, "dataset_stream_fps", None) is not None:
        args.dataset_stream = True
    if getattr(args, "dataset_stream", False) and not getattr(args, "dataset_log", False):
        _msg = "--dataset-stream/--dataset-stream-fps only apply together with --dataset-log"
        if parser is not None:
            parser.error(_msg)
        raise SystemExit(2)
    if getattr(args, "dataset_log", False) and (
        getattr(args, "dry_run", False) or getattr(args, "stop", False) or getattr(args, "teach", False)
    ):
        _msg = "--dataset-log cannot be combined with --dry-run, --stop or --teach"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    # 20261208-03c T2: --grasp-3d binds to attitude_select.mode=='scored'
    # (prepare_live_startup arms it in memory). Under the --legacy escape
    # hatch mode stays 'legacy' and the flag would silently no-op, so
    # refuse before any power-on — placed before the --legacy early return
    # so it fires on every branch.
    if getattr(args, "grasp_3d", False) and getattr(args, "legacy", False):
        _msg = "--grasp-3d cannot be combined with --legacy (grasp_3d requires mode=='scored')"
        if parser is not None:
            parser.error(_msg)
        print(_msg, file=sys.stderr)
        raise SystemExit(2)
    # 20261209-03 T2: --native-owned-branch arms the zero-GIL estop/teach
    # engines inside RtLoopCore — only meaningful on the cpp rt backend
    # with estop wired. Refuse conflicting combos before any power-on,
    # placed before the --legacy early return so it fires on every branch.
    if getattr(args, "native_owned_branch", None):
        _msg = None
        if getattr(args, "legacy", False):
            _msg = "--native-owned-branch cannot be combined with --legacy (legacy pins rt_backend=python)"
        elif getattr(args, "no_estop", False):
            _msg = "--native-owned-branch cannot be combined with --no-estop"
        elif getattr(args, "rt_backend", None) not in (None, "cpp"):
            _msg = "--native-owned-branch requires --rt-backend cpp"
        if _msg is not None:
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
        "--dataset-log",
        action="store_true",
        help="enable asynchronous immutable grasp-episode recording under datasets/ "
             "(20261201-04 Phase 1; incompatible with --dry-run/--stop/--teach)",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        metavar="PATH",
        help="only with --dataset-log: override dataset_log.root_dir for this run",
    )
    parser.add_argument("--dataset-stream", action="store_true", help="with --dataset-log: enable threaded dual-view stream tap")
    parser.add_argument("--dataset-stream-fps", type=float, default=None, metavar="HZ", help="with --dataset-log: override continuous stream fps (0, 60]")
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
        "--native-owned-branch",
        dest="native_owned_branch",
        action="store_true",
        default=None,
        help="20261209-03 T2: arm the zero-GIL native estop/teach engines "
             "inside RtLoopCore (estop freeze/retrace + monitor same-tick "
             "trigger + teach-lock live in the 500 Hz C++ branch; python "
             "EStop/TeachLock become thin proxies). Requires --rt-backend "
             "cpp; refused with --legacy/--no-estop; estop ramp params are "
             "passed explicitly via estop_config (default: "
             "robot.motion_smoothing.native_owned_branch or false)",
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
        "--cpp-batch-eval",
        action="store_true",
        help="20261130-03 T5: run attitude candidate validation batch in C++ "
             "IkPlannerCore (default off; requires --planner-backend cpp)",
    )
    parser.add_argument(
        "--grasp-3d",
        action="store_true",
        help="20261208-03c Phase 1: add Antipodal 6-DoF local-surface grasp "
             "candidates (L1 local_surface_3d, pure Python) into the scored "
             "attitude pool (default off; requires scored mode — mutually "
             "exclusive with --legacy)",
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
        "--scene-3d-cpp",
        action="store_true",
        help="only with --scene-3d: enable cpp_core 3D kernels for scene modeling",
    )
    parser.add_argument(
        "--scene-3d-live-map",
        action="store_true",
        help="only with --scene-3d: enable read-only multi-view Log-Odds PersistentWorldMap (default off)",
    )
    parser.add_argument(
        "--place-cpp",
        action="store_true",
        help="only with --place/--auto-clear: enable cpp_core kernels for closed-loop placement",
    )
    parser.add_argument(
        "--place-container",
        action="store_true",
        help="Enable cylinder-container (pen-holder) drop placement (implies --place, default zone pen_holder)",
    )
    parser.add_argument(
        "--place-teach",
        action="store_true",
        help="After G grasps back to ready, enable T-key compliant placement teaching -> fast trajectory replay + drop (compatible with --dataset-log)",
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
    dataset_recorder = _start.get("dataset_recorder")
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
    if getattr(args, "place_teach", False):
        print(
            "\n[Keys]  G=grasp->ready(抓回待命)  T=teach place(柔顺教放入并快速复现)  "
            "U=release(松爪)  R=resume  Q/ESC=quit(回家)\n"
        )
    elif place_state is not None:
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
        warmup_global_cam_yolo(
            global_cam_session, model, yolo_opts,
            dry_run=args.dry_run, predict_global_fn=predict_global_frame,
        )
        ok_chat, chat_server = start_chat_ui_server(args, vlm_client, yolo_opts)
        if not ok_chat:
            return 2
        ok_s3d, scene_3d_worker, scene_3d_server, nbv_hub, eff_s3d = start_scene_3d_server(
            args, cfg, scene_3d_cfg, cam, T_hand_eye, chat_server,
        )
        if not ok_s3d:
            return 2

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
            estop_config=dict(cfg.get("estop") or {}),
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

        state = LiveSessionState(need_ready=need_ready)
        if not state.need_ready:
            state.j1_teach_session, state.q_ready_orig, state.j1_soft_start_t = _mount_free_j1(
                controller, grasp_driver, grasp_cfg, log=print
            )
            state.j1_soft_active = True

        _wref: dict[str, Any] = {}
        try:
            live_worker, vlm_worker = run_live_event_loop(
                state=state,
                ops_factory=_side_session_ops,
                args=args,
                rt_params=_rt,
                cfg=cfg,
                ready_cfg=ready_cfg,
                yolo_opts=yolo_opts,
                j1lead_cfg=j1lead_cfg,
                side_reobs_cfg=side_reobs_cfg,
                side_env=side_env,
                place_state=place_state,
                global_cam_session=global_cam_session,
                att_failed_keys=att_failed_keys,
                controller=controller,
                grasp_driver=grasp_driver,
                cam=cam,
                model=model,
                K=K,
                T_hand_eye=T_hand_eye,
                estop=estop,
                estop_warn=estop_warn,
                teach_mask=teach_mask,
                window_name=window_name,
                display_scale=display_scale,
                predict_live=_predict_live,
                run_live_infer=_run_live_infer,
                resolved_rt_backend=_resolved_rt_backend,
                resolved_planner_backend=_resolved_planner_backend,
                chat_server=chat_server,
                scene_3d_worker=scene_3d_worker,
                nbv_hub=nbv_hub,
                eff_s3d=eff_s3d,
                vlm_client=vlm_client,
                vlm_cfg=vlm_cfg,
                dataset_recorder=dataset_recorder,
                robot_ready=robot_ready,
                workers_ref=_wref,
            )
        finally:
            live_worker = _wref.get("live_worker", live_worker)
            vlm_worker = _wref.get("vlm_worker", vlm_worker)
    finally:
        close_live_ui_servers(scene_3d_server, scene_3d_worker, chat_server, vlm_worker)
        _sh_state = state if "state" in locals() else LiveSessionState(need_ready=need_ready)
        shutdown_live_session(
            active_obs_recorder=_sh_state.active_obs_recorder,
            live_worker=live_worker,
            j1_teach_session=_sh_state.j1_teach_session,
            j1_soft_active=_sh_state.j1_soft_active,
            controller=controller,
            grasp_driver=grasp_driver,
            cfg=cfg,
            ready_cfg=ready_cfg,
            q_ready_orig=_sh_state.q_ready_orig,
            robot_ready=robot_ready,
            estop=estop,
            estop_hotkeys=estop_hotkeys,
            global_cam_session=global_cam_session,
            cam=cam,
            ops=_side_session_ops(lambda *_a, **_k: None),
            dataset_recorder=dataset_recorder,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
