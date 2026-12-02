"""L4 side selection stage runners & visual servo adjust hook builder (20261130-03 T8)."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

if TYPE_CHECKING:
    from utils.side_session import ReadyObservation, ServoHookBundle, SideStageResult

import cv2
import numpy as np

from utils.attitude_candidates import (
    apply_side_preset,
    compute_direct_landing_backoff_m,
    parse_attitude_config,
)
from utils.base_frame_grasp import (
    build_base_frame_grasp,
    filter_grasps_within_reach,
    fingertip_floor_drop_m,
    j1_needed_rad,
    j1_reach_margin_rad,
    make_controller_ik_check,
    measure_local_table_z,
    observe_pose_for,
    palm_housing_floor_drop_m,
    plane_height_at,
    reassociate_grasp_base_xy,
    select_grasp_within_reach,
    side_observe_pose_for,
)
from utils.estop import EStopAbort
from utils.grasp_flow import (
    _reobserve_public,
    parse_descend_ease_out_alpha,
    parse_descend_lin_vel_m_s,
    parse_descend_min_duration_s,
    parse_settle_s,
    parse_side_descend,
    parse_side_descend_scales,
    parse_to_pregrasp_lin_vel_m_s,
    parse_to_pregrasp_scales,
)
from utils.grasp_retry import FULL_OPEN_M, parse_retry_config, plan_jaw_opening
from utils.transforms import pose6d_to_mat4
from utils.visual_servo import (
    ServoAbort,
    ServoConfig,
    ServoConfigError,
    ServoContext,
    ServoLogger,
    Termination,
)


def _ss():
    import importlib, sys
    return sys.modules.get('utils.side_session') or sys.modules.get('side_session') or importlib.import_module('utils.side_session')


def run_direct_aim_stage(
    *,
    ops: Any,
    best: Any,
    best_reach_m: Any,
    snap_color: Any,
    snap_depth: Any,
    snap_grasps: Any,
    T_cam2base: Optional[np.ndarray],
    last_results: Any,
    last_grasps: Any,
    snap_display: Any,
    last_display: Any,
    frozen: bool,
    plane_fit: Any,
    plane_corr: Any,
    table_plane: Any,
    ready_obs: ReadyObservation,
    side_dir: Optional[Path],
    side_images: list[str],
    side_record: Optional[dict[str, Any]],
    stop_record: dict[str, Any],
    servo_dir_rel: Optional[str],
    need_ready: bool,
    ready_override_data: Optional[dict[str, Any]],
    q_ready_orig: Optional[np.ndarray],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    depth_quantile: float,
    max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    att_cfg: Any,
    grasp_cfg: dict[str, Any],
    att_failed_keys: list[str],
    cfg: dict[str, Any],
    approach_mode: str,
    measure_mode: str,
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    table_z_m: float,
    steepest_max_tilt: float,
    side_env: Any,
    side_reobs_cfg: dict[str, Any],
    j1lead_cfg: Any,
    estop: Any,
    window_name: str,
    display_scale: float,
    dry_run: bool,
    args_log: bool,
    remount_free_j1_fn: Callable[[bool], None],
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
    vlm_advice: Any = None,
    vlm_cfg: Any = None,
) -> SideStageResult:
    """Phase-4 direct aim stage (`j1_aim_direct` / `continuous_retarget`)."""
    obj_est0 = (
        T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
        + T_cam2base[:3, 3]
    )
    orig_target_xy = (float(obj_est0[0]), float(obj_est0[1]))
    orig_target_cls = str(getattr(best, "class_name", "") or "")
    ik_margin = math.radians(float(att_cfg.ik_margin_deg))
    q1_lo = float(j1_limits[0]) + float(j1_margin_rad)
    q1_hi = float(j1_limits[1]) - float(j1_margin_rad)
    q1_aim = float(np.clip(
        j1_needed_rad((float(obj_est0[0]), float(obj_est0[1]))),
        q1_lo, q1_hi,
    ))
    ops.estop_ctx("G: j1-aim")
    j1_aim_rec: dict[str, Any] = {
        "moved": False, "dq_deg": 0.0,
        "q1_goal_deg": math.degrees(q1_aim),
        "reason": "unrun",
    }

    def _ret(
        outcome: str,
        *,
        ik_check: Any = None,
        q_seed: Any = None,
        grasp6d: Any = None,
        pre6d: Any = None,
        bf_info: Optional[dict[str, Any]] = None,
        tabletop_rpy: Optional[tuple[float, float, float]] = None,
        att_sel: Optional[dict[str, Any]] = None,
        side_skip_confirm: bool = False,
        reobserve_record: Optional[dict[str, Any]] = None,
    ) -> _ss().SideStageResult:
        return _ss().SideStageResult(
            outcome=outcome, best=best, best_reach_m=best_reach_m,
            snap_color=snap_color, snap_depth=snap_depth,
            snap_grasps=snap_grasps, T_cam2base=T_cam2base,
            last_results=last_results, last_grasps=last_grasps,
            snap_display=snap_display, last_display=last_display,
            frozen=frozen, plane_fit=plane_fit, plane_corr=plane_corr,
            table_plane=table_plane, reobserve_record=reobserve_record,
            ik_check=ik_check, q_seed=q_seed, grasp6d=grasp6d, pre6d=pre6d,
            bf_info=bf_info, tabletop_rpy=tabletop_rpy,
            att_sel=att_sel or {}, side_skip_confirm=side_skip_confirm,
            side_dir=side_dir, side_images=side_images,
            side_record=side_record, need_ready=need_ready,
            ready_override_data=ready_override_data,
        )

    try:
        j1_aim_rec = ops.j1_aim_at_ready(
            controller, grasp_driver, q1_aim, j1lead_cfg,
            min_delta_deg=float(side_reobs_cfg["j1_aim_min_delta_deg"]),
            settle_s=float(side_reobs_cfg["j1_aim_settle_s"]),
            max_joint_jerk=_ss().get_max_joint_jerk(cfg),
        )
    except EStopAbort:
        need_ready = not ops.estop_recover(
            estop, controller, cam, window_name, display_scale,
        )
        frozen = False
        last_display = None
        ops.estop_ctx("idle (live view)")
        return _ret("continue")
    ops.estop_ctx("idle (live view)")

    if j1_aim_rec.get("moved"):
        new_j1_deg = float(
            j1_aim_rec.get("q1_after_deg")
            or j1_aim_rec.get("q1_goal_deg") or 0.0
        )
        try:
            orig = q_ready_orig
            if orig is None:
                orig = ops.read_arm_joint_positions(controller)
            ready_override_data = ops.update_ready_cfg_for_j1(
                float(controller._q_target[0]),
                (orig if orig is not None else controller._q_target),
                grasp_driver._model,
                int(getattr(controller, "_n", 6)),
                ready_cfg, log=print,
            )
            print(f"[Side][J1-Aim] 已在 J1={new_j1_deg:+.1f}° 刷新 ready 基准")
        except Exception as exc:
            print(f"[Side][J1-Aim][WARN] ready_cfg 更新失败（{exc}）")
        for _ in range(4):
            cam.get_frame()
        c_aim, d_aim = cam.get_frame()
        aim_best = None
        aim_results = None
        aim_grasps = None
        T_aim = None
        aim_reach = None
        aim_reassoc_m: Optional[float] = None
        if c_aim is not None and d_aim is not None:
            try:
                aim_results = model.predict(
                    c_aim, verbose=False,
                    device=yolo_opts.get("device", "cpu"),
                    conf=float(yolo_opts.get("conf", 0.25)),
                    iou=float(yolo_opts.get("iou", 0.45)),
                )
                aim_grasps = ops.estimate_grasps(
                    aim_results, d_aim, K, depth_quantile=depth_quantile,
                )
                T_aim = (
                    ops.cam_to_base(T_hand_eye, grasp_driver, cfg)
                    if T_hand_eye is not None else None
                )
                _excl_kw: dict[str, Any] = {}
                if exclude_zones or exclude_classes:
                    _excl_kw = {
                        "exclude_zones": exclude_zones,
                        "exclude_classes": exclude_classes,
                    }
                if T_aim is not None:
                    kept_aim, _ = filter_grasps_within_reach(
                        aim_grasps, T_aim, max_reach,
                        j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                        **_excl_kw,
                    )
                    aim_best, aim_reach, aim_reassoc_m = reassociate_grasp_base_xy(
                        kept_aim, T_aim, orig_target_xy,
                        class_name=orig_target_cls, max_dist_m=0.08,
                    )
                    if aim_best is None:
                        print(
                            f"[Side][J1-Aim][WARN] 原目标({orig_target_cls or '?'} "
                            f"xy=({orig_target_xy[0]:.3f},{orig_target_xy[1]:.3f})) "
                            "80mm 内未重关联到检测框，拒绝切换到其他物体"
                        )
                else:
                    aim_best, aim_reach, _ = select_grasp_within_reach(
                        aim_grasps, T_aim, max_reach,
                        j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                        **_excl_kw,
                    )
            except Exception as exc:
                print(f"[Side][J1-Aim][WARN] 重拍重检测异常（{exc}）")
                aim_best = None
        if aim_best is None:
            print(
                f"[Side][WARN] J1-Aim 重拍未检出目标，在已刷新的新 ready 位 "
                f"(J1={new_j1_deg:+.1f}°) 原地重挂 Free-J1"
            )
            reo_lost = {
                "used": False,
                "mode": side_reobs_cfg["side_mode"],
                "moved_to_observe": False,
                "j1_aim": j1_aim_rec,
                "reason": "resnap_lost",
            }
            remount_free_j1_fn(need_ready)
            return _ret("continue", reobserve_record=reo_lost)

        ready_obs.overwritten = True
        best = aim_best
        best_reach_m = aim_reach
        snap_color = c_aim
        snap_depth = d_aim
        snap_grasps = aim_grasps
        T_cam2base = T_aim
        last_results = aim_results
        last_grasps = aim_grasps
        ops.print_best_grasp(best)
        snap_display = ops.render_display(
            snap_color, snap_grasps, best, "J1-AIM",
            T_cam2base=T_cam2base, j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad,
        )
        last_display = snap_display
        ops.show_scaled(snap_display)
        if grasp_cfg.get("plane_correction"):
            T_cam2base, plane_fit, plane_corr = ops.fit_plane_and_correct(
                snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg,
            )
            table_plane = (
                plane_fit
                if (plane_fit is not None and not plane_corr["applied"])
                else None
            )
        _dxy_txt = (
            f" | 重关联 Δxy={aim_reassoc_m * 1000.0:.1f}mm"
            if aim_reassoc_m is not None else ""
        )
        print(
            f"[Side][J1-Aim] J1 转 {float(j1_aim_rec.get('dq_deg') or 0.0):+.1f}"
            f"° -> 正对重拍成功{_dxy_txt}"
        )

    reobserve_record = {
        "used": bool(j1_aim_rec.get("moved")),
        "mode": side_reobs_cfg["side_mode"],
        "moved_to_observe": False,
        "j1_aim": j1_aim_rec,
    }

    if grasp_driver is not None and not dry_run:
        try:
            grasp_driver.open_gripper(distance_m=float(FULL_OPEN_M), wait=False)
        except TypeError:
            pass
        except Exception as exc:
            print(f"[Gripper][WARN] 预开爪跳过（{exc}），将在 pregrasp 阶段开爪")

    ik_check, q_seed = ops.ik_chain_for_plan(
        controller, ready_cfg, min_joint_margin_rad=ik_margin,
    )
    print("[Side][J1-Aim] 全池选型（种子=q_aim 实测构型）…")
    sel_kw = _ss()._select_kw_from(
        ops=ops, controller=controller, K=K, table_z_m=table_z_m,
        att_cfg=att_cfg, grasp_cfg=grasp_cfg, att_failed_keys=att_failed_keys,
        cfg=cfg, measure_mode=measure_mode, ready_cfg=ready_cfg,
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        steepest_max_tilt=steepest_max_tilt, max_reach=max_reach, side_env=side_env,
        vlm_advice=vlm_advice, vlm_cfg=vlm_cfg,
    )
    grasp6d, pre6d, bf_info = _ss().run_attitude_select_for_frame(
        best, snap_depth, T_cam2base, table_plane, ik_check, q_seed, **sel_kw,
    )
    _ss().record_ready_bf_info(ready_obs, bf_info, fill_only=True)

    if grasp6d is None:
        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
        ops.side_write_rejected(
            project_root=ops.project_root,
            **_ss()._reject_args_kw(
                bf_info=bf_info, best=best, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
                T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                approach_mode=approach_mode, measure_mode=measure_mode,
                best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                reobserve_record=reobserve_record, snap_color=snap_color,
                snap_depth=snap_depth, snap_display=snap_display, args_log=args_log,
            ),
        )
        remount_free_j1_fn(need_ready)
        return _ret("continue", ik_check=ik_check, q_seed=q_seed, bf_info=bf_info,
                    reobserve_record=reobserve_record)

    pre_asel = bf_info.get("attitude_select") or {}
    decision, side_dir, side_images, side_record, new_need = _ss()._handle_ready_confirm(
        asel=pre_asel, bf_info=bf_info, grasp6d=grasp6d, pre6d=pre6d,
        best=best, att_cfg=att_cfg, side_dir=side_dir, side_images=side_images,
        stop_record=stop_record, servo_dir_rel=servo_dir_rel,
        ready_obs=ready_obs, reobserve_record=reobserve_record,
        approach_mode=approach_mode, measure_mode=measure_mode,
        best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
        grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        cfg=cfg, snap_color=snap_color, snap_depth=snap_depth,
        snap_display=snap_display, args_log=args_log, last_display=last_display,
        estop=estop, controller=controller, cam=cam,
        window_name=window_name, display_scale=display_scale,
        abort_msg="[Side] 操作员在新 ready 位放弃本次横向抓取（0 下探，原地重挂 Free-J1）",
        ops=ops,
    )
    if decision == "estop":
        need_ready = bool(new_need)
        frozen = False
        last_display = None
        return _ret("continue", ik_check=ik_check, q_seed=q_seed,
                    grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info,
                    reobserve_record=reobserve_record)
    if decision == "abort":
        remount_free_j1_fn(need_ready)
        return _ret("continue", ik_check=ik_check, q_seed=q_seed,
                    grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info,
                    reobserve_record=reobserve_record)

    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
    print(
        f"[G] attitude_select: family={pre_asel.get('family')} "
        f"source={pre_asel.get('source')} tilt={pre_asel.get('tilt_deg')} "
        f"score={pre_asel.get('score')}"
    )
    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
    return _ret(
        "ok",
        ik_check=ik_check,
        q_seed=q_seed,
        grasp6d=grasp6d,
        pre6d=pre6d,
        bf_info=bf_info,
        tabletop_rpy=tabletop_rpy,
        att_sel=pre_asel,
        side_skip_confirm=True,
        reobserve_record=reobserve_record,
    )


def run_side_reobserve_preplan(
    *,
    ops: Any,
    best: Any,
    best_reach_m: Any,
    snap_color: Any,
    snap_depth: Any,
    snap_grasps: Any,
    T_cam2base: Optional[np.ndarray],
    last_results: Any,
    last_grasps: Any,
    snap_display: Any,
    last_display: Any,
    frozen: bool,
    plane_fit: Any,
    plane_corr: Any,
    table_plane: Any,
    ready_obs: ReadyObservation,
    side_dir: Optional[Path],
    side_images: list[str],
    side_record: Optional[dict[str, Any]],
    stop_record: dict[str, Any],
    servo_dir_rel: Optional[str],
    need_ready: bool,
    ready_override_data: Optional[dict[str, Any]],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    depth_quantile: float,
    max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    att_cfg: Any,
    grasp_cfg: dict[str, Any],
    att_failed_keys: list[str],
    cfg: dict[str, Any],
    approach_mode: str,
    measure_mode: str,
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    table_z_m: float,
    steepest_max_tilt: float,
    side_env: Any,
    reobs: dict[str, Any],
    side_obs_tilt: Optional[float],
    startup_retry_cfg: Any,
    j1lead_cfg: Any,
    stop_flag: bool,
    estop: Any,
    window_name: str,
    display_scale: float,
    dry_run: bool,
    args_log: bool,
    remount_free_j1_fn: Callable[[bool], None],
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
    vlm_advice: Any = None,
    vlm_cfg: Any = None,
) -> SideStageResult:
    """--side ready preplan + tilted observe + top-3 refine state machine."""
    obj_est = (
        T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
        + T_cam2base[:3, 3]
    )
    ik_margin = math.radians(float(att_cfg.ik_margin_deg))
    ik_check, q_seed = ops.ik_chain_for_plan(
        controller, ready_cfg, min_joint_margin_rad=ik_margin,
    )
    obs_tilt_est = ops.effective_side_observe_tilt(
        side_obs_tilt, float(best_reach_m or 0.0), winner_family=None,
    )
    obs_dist = (
        float(reobs.get("side_cam_dist_m") or reobs.get("cam_dist_m", 0.27))
        if (obs_tilt_est or 0.0) > 0.0
        else float(reobs.get("cam_dist_m", 0.27))
    )
    obs6d_est = (
        side_observe_pose_for(
            obj_est, obs_dist, T_hand_eye,
            tilt_from_vertical_deg=float(obs_tilt_est),
        )
        if (obs_tilt_est or 0.0) > 0.0
        else observe_pose_for(obj_est, obs_dist, T_hand_eye)
    )
    q_preplan_seed = q_seed
    if obs6d_est is not None and ik_check is not None:
        q_obs_est = ik_check(pose6d_to_mat4(*obs6d_est), q_seed)
        if q_obs_est is not None:
            q_preplan_seed = q_obs_est

    sel_kw = _ss()._select_kw_from(
        ops=ops, controller=controller, K=K, table_z_m=table_z_m,
        att_cfg=att_cfg, grasp_cfg=grasp_cfg, att_failed_keys=att_failed_keys,
        cfg=cfg, measure_mode=measure_mode, ready_cfg=ready_cfg,
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        steepest_max_tilt=steepest_max_tilt, max_reach=max_reach, side_env=side_env,
        vlm_advice=vlm_advice, vlm_cfg=vlm_cfg,
    )
    reobserve_record: Optional[dict[str, Any]] = None
    side_skip_confirm = False

    def _ret(
        outcome: str,
        *,
        grasp6d: Any = None,
        pre6d: Any = None,
        bf_info: Optional[dict[str, Any]] = None,
        tabletop_rpy: Optional[tuple[float, float, float]] = None,
        att_sel: Optional[dict[str, Any]] = None,
    ) -> _ss().SideStageResult:
        return _ss().SideStageResult(
            outcome=outcome, best=best, best_reach_m=best_reach_m,
            snap_color=snap_color, snap_depth=snap_depth,
            snap_grasps=snap_grasps, T_cam2base=T_cam2base,
            last_results=last_results, last_grasps=last_grasps,
            snap_display=snap_display, last_display=last_display,
            frozen=frozen, plane_fit=plane_fit, plane_corr=plane_corr,
            table_plane=table_plane, reobserve_record=reobserve_record,
            ik_check=ik_check, q_seed=q_seed, grasp6d=grasp6d, pre6d=pre6d,
            bf_info=bf_info, tabletop_rpy=tabletop_rpy,
            att_sel=att_sel or {}, side_skip_confirm=side_skip_confirm,
            side_dir=side_dir, side_images=side_images,
            side_record=side_record, need_ready=need_ready,
            ready_override_data=ready_override_data,
        )

    print("[Side] ready 位预规划：全池校验中（机械臂不动）…")
    grasp6d, pre6d, bf_info = _ss().run_attitude_select_for_frame(
        best, snap_depth, T_cam2base, table_plane, ik_check, q_preplan_seed,
        **sel_kw,
    )
    _ss().record_ready_bf_info(ready_obs, bf_info, fill_only=False)

    if grasp6d is None:
        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
        ops.side_write_rejected(
            project_root=ops.project_root,
            **_ss()._reject_args_kw(
                bf_info=bf_info, best=best, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
                T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                approach_mode=approach_mode, measure_mode=measure_mode,
                best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                reobserve_record=None, snap_color=snap_color, snap_depth=snap_depth,
                snap_display=snap_display, args_log=args_log,
            ),
        )
        remount_free_j1_fn(need_ready)
        return _ret("continue", bf_info=bf_info)

    pre_asel = bf_info.get("attitude_select") or {}
    pre_vkey = pre_asel.get("variant_key")
    q_grasp_pre = pre_asel.get("q_grasp_deg") or None
    prefer_keys = _ss().extract_prefer_keys(bf_info, limit=3)
    psi_plan = _ss().psi_from_grasp6d(grasp6d)
    psi_txt = (
        f" 进刀方位 {math.degrees(psi_plan):+.1f}°"
        if psi_plan is not None else ""
    )
    print(f"[Side] ready 预规划胜出 {pre_vkey}{psi_txt}，待确认后再移动")

    decision, side_dir, side_images, side_record, new_need = _ss()._handle_ready_confirm(
        asel=pre_asel, bf_info=bf_info, grasp6d=grasp6d, pre6d=pre6d,
        best=best, att_cfg=att_cfg, side_dir=side_dir, side_images=side_images,
        stop_record=stop_record, servo_dir_rel=servo_dir_rel,
        ready_obs=ready_obs, reobserve_record=reobserve_record,
        approach_mode=approach_mode, measure_mode=measure_mode,
        best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
        grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        cfg=cfg, snap_color=snap_color, snap_depth=snap_depth,
        snap_display=snap_display, args_log=args_log, last_display=last_display,
        estop=estop, controller=controller, cam=cam,
        window_name=window_name, display_scale=display_scale,
        abort_msg="[Side] 操作员在 ready 位放弃本次横向抓取（机械臂未移动）",
        ops=ops,
    )
    if decision == "estop":
        need_ready = bool(new_need)
        frozen = False
        last_display = None
        return _ret("continue", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info)
    if decision == "abort":
        remount_free_j1_fn(need_ready)
        return _ret("continue", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info)
    pre_confirmed = (decision == "confirm")

    ops.estop_ctx("G: re-observe move")
    try:
        if grasp_driver is not None and not dry_run:
            try:
                pre_open_m = float(plan_jaw_opening(
                    float(getattr(best, "jaw_width_m", 0.0) or 0.0),
                    startup_retry_cfg.jaw_margin_m,
                    startup_retry_cfg.min_open_m,
                    FULL_OPEN_M,
                )[0])
                grasp_driver.open_gripper(distance_m=pre_open_m, wait=False)
            except TypeError:
                pass
            except Exception as exc:
                print(f"[Gripper][WARN] 预开爪跳过（{exc}），将在 pregrasp 阶段开爪")
        reobserve_record = ops.reobserve(
            controller, cam, model, grasp_driver, yolo_opts, K,
            depth_quantile, obj_est, best.class_name,
            T_hand_eye, cfg, reobs,
            j1lead=j1lead_cfg if not stop_flag else None,
            side_observe_tilt_deg=ops.effective_side_observe_tilt(
                side_obs_tilt, float(best_reach_m or 0.0),
                winner_family=pre_asel.get("family"),
            ),
            side_observe_azimuth_rad=psi_plan,
            side_observe_azimuth_blend=float(
                reobs.get("side_observe_azimuth_blend", 0.5)
            ),
            observe_joint_ptp=True,
            max_joint_vel=_ss().get_max_joint_vel(cfg),
            max_joint_jerk=_ss().get_max_joint_jerk(cfg),
        )
    except EStopAbort:
        need_ready = not ops.estop_recover(
            estop, controller, cam, window_name, display_scale,
        )
        frozen = False
        last_display = None
        ops.estop_ctx("idle (live view)")
        return _ret("continue", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info)

    if reobserve_record["used"]:
        ready_obs.overwritten = True
        best = reobserve_record["best"]
        snap_color = reobserve_record["color"]
        snap_depth = reobserve_record["depth"]
        snap_grasps = reobserve_record["grasps"]
        T_cam2base = reobserve_record["T_cam2base"]
        ops.print_best_grasp(best)
        snap_display = ops.render_display(
            snap_color, snap_grasps, best, "OBSERVE",
            T_cam2base=T_cam2base, j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad,
        )
        last_display = snap_display
        ops.show_scaled(snap_display)
        last_results = reobserve_record["results"]
        last_grasps = snap_grasps
        if grasp_cfg.get("plane_correction"):
            T_cam2base, plane_fit, plane_corr = ops.fit_plane_and_correct(
                snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg,
            )
            table_plane = (
                plane_fit
                if (plane_fit is not None and not plane_corr["applied"])
                else None
            )
        ik_check, q_seed = ops.ik_chain_for_plan(
            controller, ready_cfg, min_joint_margin_rad=ik_margin,
        )
        grasp6d, pre6d, bf_info = _ss().run_attitude_select_for_frame(
            best, snap_depth, T_cam2base, table_plane,
            ik_check, q_seed, prefer_keys=prefer_keys, **sel_kw,
        )
        post_asel = bf_info.get("attitude_select") or {}
        post_asel["preplan_at_ready"] = {
            "variant_key": pre_vkey,
            "psi_deg": (None if psi_plan is None else round(math.degrees(psi_plan), 1)),
            "prefer_keys": list(prefer_keys),
        }
        if not bf_info.get("attitude_select"):
            bf_info["attitude_select"] = post_asel
    else:
        print(f"[G] Reobserve failed ({reobserve_record.get('reason', '?')}); using first detection")
        if reobserve_record.get("moved_to_observe"):
            ik_check, q_seed = ops.ik_chain_for_plan(
                controller, ready_cfg, min_joint_margin_rad=ik_margin,
            )
            grasp6d, pre6d, bf_info = _ss().run_attitude_select_for_frame(
                best, snap_depth, T_cam2base, table_plane,
                ik_check, q_seed,
                prefer_keys=([str(pre_vkey)] if pre_vkey else None),
                **sel_kw,
            )

    if grasp6d is None:
        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
        ops.side_write_rejected(
            project_root=ops.project_root,
            **_ss()._reject_args_kw(
                bf_info=bf_info, best=best, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
                T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                approach_mode=approach_mode, measure_mode=measure_mode,
                best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                reobserve_record=reobserve_record, snap_color=snap_color,
                snap_depth=snap_depth, snap_display=snap_display, args_log=args_log,
            ),
        )
        if reobserve_record.get("moved_to_observe"):
            print("[Side] 精修无解——退回 ready")
            ops.trace_mark(grasp_driver, "return_ready")
            ops.estop_ctx("side reject -> ready")
            try:
                ops.move_ready_g(
                    controller, grasp_driver, ready_cfg,
                    j1lead_cfg if not stop_flag else None,
                )
            except EStopAbort:
                need_ready = not ops.estop_recover(
                    estop, controller, cam, window_name, display_scale,
                )
            ops.estop_ctx("idle (live view)")
        remount_free_j1_fn(need_ready)
        return _ret("continue", bf_info=bf_info)

    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
    asel = bf_info.get("attitude_select") or {}
    print(
        f"[G] attitude_select: family={asel.get('family')} "
        f"source={asel.get('source')} tilt={asel.get('tilt_deg')} "
        f"score={asel.get('score')}"
    )
    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
    if pre_confirmed:
        q_post = asel.get("q_grasp_deg") or None
        dq = None
        if (q_grasp_pre is not None and q_post is not None
                and len(q_post) == len(q_grasp_pre)):
            dq = max(abs(float(a) - float(b)) for a, b in zip(q_post, q_grasp_pre))
        if dq is None or dq <= 25.0:
            side_skip_confirm = True
        else:
            print(f"[Side][WARN] observe 精修后关节分支变化 {dq:.1f}°>25°，请二次确认")

    return _ret(
        "ok",
        grasp6d=grasp6d,
        pre6d=pre6d,
        bf_info=bf_info,
        tabletop_rpy=tabletop_rpy,
        att_sel=asel,
    )


def build_servo_adjust_hook(
    *,
    ops: Any,
    side_dir: Optional[Path],
    stop_dir: Optional[Path],
    args_stop: bool,
    args_dry_run: bool,
    best: Any,
    eff_vs_cfg: Any,
    obj_top_z: Optional[float],
    calc_grasp_z: float,
    is_z_clamped: bool,
    tip_beyond_m: float,
    obj_az_deg: float,
    j1_req_deg: float,
    j1_mar_deg: float,
    cur_j1_deg: Optional[float],
    cur_j1_rad: Optional[float],
    ro_j1_deg: Optional[float],
    model: Any,
    yolo_opts: dict[str, Any],
    grasp_driver: Any,
    controller: Any,
    cam: Any,
    T_hand_eye: Any,
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    K: Any,
    depth_quantile: float,
    eff_table_z_m: float,
    att_non_top: bool,
    planned_jaw_open_m: float,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    insertion_depth_m: float,
    obj_top_xyz: Any,
    servo_state: dict[str, Any],
    stop_record: dict[str, Any],
    direct_land_extra_m: float,
    side_reobs_cfg: dict[str, Any],
    run_top_wrap_retry: bool,
    retry_cfg: Any,
    pregrasp_offset_m: float,
    window_name: str,
    display_scale: float,
    j1lead_cfg: Any,
    descend_lin_vel_m_s: Any,
    to_pregrasp_lin_vel_m_s: Any,
    descend_min_duration_s: Any,
    descend_ease_out_alpha: Any,
    descend_settle_s: float,
    on_display_update: Callable[[np.ndarray], None],
) -> ServoHookBundle:
    """Construct ServoLogger, ServoContext and S6 pregrasp/wrap/retry hooks."""
    project_root = ops.project_root
    servo_dir = (
        (side_dir / "servo")
        if side_dir is not None
        else (
            (stop_dir / "servo")
            if (args_stop and not args_dry_run and stop_dir is not None)
            else (
                project_root
                / "Log"
                / "servo"
                / f"{time.strftime('%Y%m%d-%H%M%S')}_{best.class_name.replace(' ', '_')}"
                / "servo"
            )
        )
    )
    servo_dir_rel = str(servo_dir.relative_to(project_root))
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

    last_servo_dur = [0.5]

    def _servo_safe_move(p6d: tuple[float, ...], dur: float) -> bool:
        safe_dur = dur
        if hasattr(controller, "_model") and getattr(controller, "_running", False):
            try:
                q_seed = ops.read_arm_joint_positions(controller)
                ik_check = make_controller_ik_check(controller)
                T_start = (
                    grasp_driver.get_tcp_pose()
                    if (grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose"))
                    else pose6d_to_mat4(*p6d)
                )
                T_goal = pose6d_to_mat4(*p6d)
                max_jvel = _ss().get_max_joint_vel(cfg)
                calc_dur, info = ops.plan_safe_duration(
                    ik_check, q_seed, T_start, T_goal, nominal_s=dur, max_joint_vel=max_jvel,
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
        last_servo_dur[0] = safe_dur
        return controller.move_to_traj(*p6d, duration=safe_dur)

    def _servo_safe_wait(dur: float) -> None:
        ops.wait_motion(controller, last_servo_dur[0])

    def _servo_side_ptp_move(p6d: tuple[float, ...], dur: float) -> bool:
        try:
            return ops.pregrasp_ptp(
                controller,
                grasp_driver,
                pose6d_to_mat4(*p6d),
                nominal_s=max(float(dur), 0.20),
                max_joint_vel=_ss().get_max_joint_vel(cfg),
                max_line_dev_m=0.006,
                table_z_m=eff_table_z_m,
                max_joint_jerk=eff_vs_cfg.oneshot_max_jerk_rad_s3,
                label="servo-align",
            )
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[Servo][WARN] 对正 PTP 异常（{exc}）——本步不移动")
            return False

    def _servo_show_frame(vis_bgr: np.ndarray, tag: str) -> None:
        try:
            disp = np.asarray(vis_bgr)
            on_display_update(disp)
            ops.show_scaled(disp, f"[G: {tag}]")
            if ops.waitkey_pumps_real_events(ops.cv2.waitKey):
                ops.cv2.waitKey(1)
        except Exception:
            pass

    def _servo_ik_precheck(cand_g6d: tuple[float, ...]) -> bool:
        if not (hasattr(controller, "_model") and getattr(controller, "_running", False)):
            return True
        try:
            n = int(getattr(controller, "_n", 6))
            ik_check = make_controller_ik_check(controller)
            T_goal = pose6d_to_mat4(*cand_g6d)
            seeds: list[np.ndarray] = []
            try:
                seeds.append(np.asarray(controller._q_target[:n], dtype=np.float64))
            except Exception:
                pass
            try:
                seeds.append(np.asarray(ops.read_arm_joint_positions(controller), dtype=np.float64))
            except Exception:
                pass
            for qs in seeds:
                if ik_check(T_goal, qs) is not None:
                    return True
            return not seeds
        except Exception:
            return True

    def _servo_measure_table_z(depth_img, mask_img, center_xyz):
        try:
            T_cb = ops.cam_to_base(T_hand_eye, grasp_driver, cfg)
        except Exception:
            return None
        try:
            return measure_local_table_z(depth_img, mask_img, K, T_cb, center_xyz)
        except Exception:
            return None

    servo_ctx = ServoContext(
        get_frame=cam.get_frame,
        detect=_servo_detect,
        cam_to_base=lambda: ops.cam_to_base(T_hand_eye, grasp_driver, cfg),
        measure_table_z_fn=_servo_measure_table_z,
        move=(_servo_side_ptp_move if att_non_top else _servo_safe_move),
        wait_motion=((lambda _d: None) if att_non_top else _servo_safe_wait),
        feedback_ok=_servo_feedback_ok,
        estop_check=ops.estop_check,
        estop_present=lambda: ops.estop_get() is not None,
        K=K,
        depth_quantile=depth_quantile,
        class_name=best.class_name,
        get_tcp_pose=_servo_get_tcp_pose,
        fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
        finger_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
        table_z_m=eff_table_z_m,
        fingertip_clearance_m=float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
        finger_half_thickness_m=float(
            (grasp_cfg.get("attitude_select") or {}).get("finger_half_thickness_m")
            or (grasp_cfg.get("ik_candidates") or {}).get("finger_half_thickness_m")
            or 0.008
        ),
        mask_erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
        allowed_sources=(
            ("top_surface",) if att_non_top
            else ("top_surface", "cam_position", "rgb_centroid")
        ),
        jaw_is_full_open=(abs(planned_jaw_open_m - FULL_OPEN_M) < 1e-4),
        on_annotated_frame=_servo_show_frame,
        ik_precheck=_servo_ik_precheck,
        wait_still=(
            lambda min_s: ops.wait_arm_still(
                grasp_driver,
                min_s,
                max_wait_s=eff_vs_cfg.oneshot_settle_max_s,
                still_deg=eff_vs_cfg.oneshot_still_deg,
            )
        ),
        T_hand_eye=T_hand_eye,
    )

    if args_dry_run:
        dry_res = ops.run_visual_servo(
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
        return _ss().ServoHookBundle(
            servo_dir=servo_dir, servo_dir_rel=servo_dir_rel,
            pregrasp_adjust_hook=None, pre_close_check=None, retry_runner=None,
        )

    outer_grasp6d = grasp6d
    servo_obj_top = obj_top_xyz

    def pregrasp_adjust_hook(
        xg,
        yg,
        *,
        zg,
        pre6d,
        grasp6d=outer_grasp6d,
        dz_tilt=0.0,
        _obj_top=servo_obj_top,
    ):
        servo_state["dz_tilt"] = float(dz_tilt)
        res = ops.run_visual_servo(
            servo_ctx,
            eff_vs_cfg,
            grasp6d=grasp6d,
            pre6d=pre6d,
            insertion_depth_m=insertion_depth_m,
            logger=servo_logger,
            z_lift_m=float(dz_tilt),
            object_top_xyz=_obj_top,
            advance_tool_x_m=(
                float(direct_land_extra_m)
                if side_reobs_cfg.get("direct_s6_advance", False)
                else 0.0
            ),
        )
        servo_state["result"] = res
        stop_record["visual_servo"] = servo_logger.summary_dict(res)
        if res.reason in (Termination.FEEDBACK_LOST, Termination.ESTOP_INACTIVE):
            raise ServoAbort(res.reason)
        if res.reason is Termination.TARGET_LOST and eff_vs_cfg.oneshot_retreat_on_target_lost:
            raise ServoAbort(res.reason)
        if not getattr(res, "applied", True):
            return None
        if res.offset is None or float(np.linalg.norm(
                np.asarray(res.offset, dtype=np.float64))) < 1e-9:
            return None
        return res.offset

    pre_close_check = None
    if run_top_wrap_retry:
        def pre_close_check(g6d, _obj_top=servo_obj_top):  # noqa: F811
            res = servo_state["result"]
            if _obj_top is not None:
                ref = np.asarray(_obj_top, dtype=np.float64).copy()
                if res is not None and res.offset:
                    for i, val in enumerate(res.offset[:3]):
                        ref[i] += float(val)
                pre_close_ref = ref
            else:
                pre_close_ref = None
            wres = ops.wrap_check(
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
                stop_record["visual_servo"] = servo_logger.summary_dict(res, wrap=wres)
            elif wres is not None:
                stop_record["visual_servo"] = {"wrap_check": wres}
            return wres

    retry_runner = None
    if run_top_wrap_retry and retry_cfg.enabled and not args_stop and not args_dry_run:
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
            _obj_top=servo_obj_top,
            _state=servo_state,
            held_out=None,
            exec_report=None,
            pre_close_photo=None,
        ) -> bool:
            return ops.retry_grasp(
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
                j1lead=j1lead_cfg if not args_stop else None,
                exec_report=exec_report,
                pre_close_photo=pre_close_photo,
                descend_lin_vel_m_s=descend_lin_vel_m_s,
                to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
                descend_min_duration_s=descend_min_duration_s,
                descend_ease_out_alpha=descend_ease_out_alpha,
                descend_settle_s=descend_settle_s,
            )

        retry_runner = _run_retry

    return _ss().ServoHookBundle(
        servo_dir=servo_dir,
        servo_dir_rel=servo_dir_rel,
        pregrasp_adjust_hook=pregrasp_adjust_hook,
        pre_close_check=pre_close_check,
        retry_runner=retry_runner,
    )


def run_legacy_select_stage(
    *,
    ops: Any,
    best: Any,
    best_reach_m: Any,
    snap_color: Any,
    snap_depth: Any,
    snap_grasps: Any,
    T_cam2base: Optional[np.ndarray],
    last_results: Any,
    last_grasps: Any,
    snap_display: Any,
    last_display: Any,
    frozen: bool,
    plane_fit: Any,
    plane_corr: Any,
    table_plane: Any,
    ready_obs: ReadyObservation,
    side_dir: Optional[Path],
    side_images: list[str],
    side_record: Optional[dict[str, Any]],
    need_ready: bool,
    ready_override_data: Optional[dict[str, Any]],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    depth_quantile: float,
    max_reach: float,
    fallback_max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    att_cfg: Any,
    att_scored: bool,
    grasp_cfg: dict[str, Any],
    att_failed_keys: list[str],
    cfg: dict[str, Any],
    approach_mode: str,
    measure_mode: str,
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    table_z_m: float,
    steepest_max_tilt: float,
    side_env: Any,
    reobs: dict[str, Any],
    side_obs_tilt: Optional[float],
    j1lead_cfg: Any,
    stop_flag: bool,
    estop: Any,
    window_name: str,
    display_scale: float,
    dry_run: bool,
    args_log: bool,
    stop_record: dict[str, Any],
    remount_free_j1_fn: Callable[[bool], None],
    vlm_advice: Any = None,
    vlm_cfg: Any = None,
) -> SideStageResult:
    """Non-preplan reobserve + attitude_select / build_base_frame_grasp path."""
    reobserve_record: Optional[dict[str, Any]] = None
    ik_check = None
    q_seed = None

    def _ret(
        outcome: str,
        *,
        grasp6d: Any = None,
        pre6d: Any = None,
        bf_info: Optional[dict[str, Any]] = None,
        tabletop_rpy: Optional[tuple[float, float, float]] = None,
        att_sel: Optional[dict[str, Any]] = None,
    ) -> _ss().SideStageResult:
        return _ss().SideStageResult(
            outcome=outcome, best=best, best_reach_m=best_reach_m,
            snap_color=snap_color, snap_depth=snap_depth,
            snap_grasps=snap_grasps, T_cam2base=T_cam2base,
            last_results=last_results, last_grasps=last_grasps,
            snap_display=snap_display, last_display=last_display,
            frozen=frozen, plane_fit=plane_fit, plane_corr=plane_corr,
            table_plane=table_plane, reobserve_record=reobserve_record,
            ik_check=ik_check, q_seed=q_seed, grasp6d=grasp6d, pre6d=pre6d,
            bf_info=bf_info, tabletop_rpy=tabletop_rpy,
            att_sel=att_sel or {}, side_skip_confirm=False,
            side_dir=side_dir, side_images=side_images,
            side_record=side_record, need_ready=need_ready,
            ready_override_data=ready_override_data,
        )

    if reobs.get("enabled") and not dry_run and approach_mode != "camera_ray" and controller is not None:
        obj_est = (
            T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
            + T_cam2base[:3, 3]
        )
        ops.estop_ctx("G: re-observe move")
        try:
            reobserve_record = ops.reobserve(
                controller, cam, model, grasp_driver, yolo_opts, K,
                depth_quantile, obj_est, best.class_name, T_hand_eye, cfg, reobs,
                j1lead=j1lead_cfg if not stop_flag else None,
                side_observe_tilt_deg=side_obs_tilt,
            )
        except EStopAbort:
            need_ready = not ops.estop_recover(
                estop, controller, cam, window_name, display_scale,
            )
            frozen = False
            last_display = None
            ops.estop_ctx("idle (live view)")
            return _ret("continue")
        if reobserve_record["used"]:
            ready_obs.overwritten = True
            best = reobserve_record["best"]
            snap_color = reobserve_record["color"]
            snap_depth = reobserve_record["depth"]
            snap_grasps = reobserve_record["grasps"]
            T_cam2base = reobserve_record["T_cam2base"]
            ops.print_best_grasp(best)
            snap_display = ops.render_display(
                snap_color, snap_grasps, best, "OBSERVE",
                T_cam2base=T_cam2base, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
            )
            last_display = snap_display
            ops.show_scaled(snap_display)
            last_results = reobserve_record["results"]
            last_grasps = snap_grasps
            if grasp_cfg.get("plane_correction"):
                T_cam2base, plane_fit, plane_corr = ops.fit_plane_and_correct(
                    snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg,
                )
                table_plane = (
                    plane_fit if (plane_fit is not None and not plane_corr["applied"]) else None
                )
        else:
            print(f"[G] Reobserve failed ({reobserve_record.get('reason', '?')}); using first detection")

    if approach_mode == "steepest":
        ik_margin = (
            math.radians(float(att_cfg.ik_margin_deg))
            if att_scored else math.radians(10.0)
        )
        ik_check, q_seed = ops.ik_chain_for_plan(
            controller, ready_cfg, min_joint_margin_rad=ik_margin,
        )

    if approach_mode == "camera_ray" and measure_mode == "center_pixel":
        grasp6d, pre6d = ops.transform_grasp_pose_to_base(
            best.position, best.tcp_rotation, T_cam2base,
            pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        )
        return _ret("ok", grasp6d=grasp6d, pre6d=pre6d, bf_info=None, tabletop_rpy=None, att_sel={})

    if att_scored:
        grasp6d, pre6d, bf_info = _ss().run_attitude_select_for_frame(
            best, snap_depth, T_cam2base, table_plane, ik_check, q_seed,
            **_ss()._select_kw_from(
                ops=ops, controller=controller, K=K, table_z_m=table_z_m,
                att_cfg=att_cfg, grasp_cfg=grasp_cfg, att_failed_keys=att_failed_keys,
                cfg=cfg, measure_mode=measure_mode, ready_cfg=ready_cfg,
                pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
                steepest_max_tilt=steepest_max_tilt, max_reach=max_reach, side_env=side_env,
                vlm_advice=vlm_advice, vlm_cfg=vlm_cfg,
            ),
        )
        if grasp6d is None:
            print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
            if side_env is not None and not stop_flag and not dry_run:
                ops.side_write_rejected(
                    project_root=ops.project_root,
                    **_ss()._reject_args_kw(
                        bf_info=bf_info, best=best, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
                        T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                        approach_mode=approach_mode, measure_mode=measure_mode,
                        best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                        reobserve_record=reobserve_record, snap_color=snap_color,
                        snap_depth=snap_depth, snap_display=snap_display, args_log=args_log,
                    ),
                )
            if (reobserve_record or {}).get("moved_to_observe"):
                ops.trace_mark(grasp_driver, "return_ready")
                ops.estop_ctx("side reject -> ready")
                try:
                    ops.move_ready_g(
                        controller, grasp_driver, ready_cfg,
                        j1lead_cfg if not stop_flag else None,
                    )
                except EStopAbort:
                    need_ready = not ops.estop_recover(
                        estop, controller, cam, window_name, display_scale,
                    )
                ops.estop_ctx("idle (live view)")
            remount_free_j1_fn(need_ready)
            return _ret("continue", bf_info=bf_info)
        tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
        asel = bf_info.get("attitude_select") or {}
        print(
            f"[G] attitude_select: family={asel.get('family')} "
            f"source={asel.get('source')} tilt={asel.get('tilt_deg')} "
            f"score={asel.get('score')}"
        )
        print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
        return _ret(
            "ok", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info,
            tabletop_rpy=tabletop_rpy, att_sel=asel,
        )

    steepest_fallback = str(grasp_cfg.get("steepest_fallback", "camera_ray")).strip().lower()
    grasp6d, pre6d, bf_info = build_base_frame_grasp(
        best, snap_depth, K, T_cam2base,
        approach_mode=approach_mode, measure_mode=measure_mode,
        ready_pitch_rad=float(ready_cfg.get("pitch", 0.7)),
        fixed_pitch_rad=grasp_cfg.get("fixed_pitch_rad"),
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        table_z_m=table_z_m,
        min_base_z_m=float(grasp_cfg.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
        erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
        ik_check=ik_check, q_seed=q_seed,
        steepest_max_tilt_deg=steepest_max_tilt,
        steepest_step_deg=float(grasp_cfg.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(grasp_cfg.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(grasp_cfg.get("steepest_max_open_m", 0.075)),
        steepest_fallback=steepest_fallback,
        fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
        finger_half_thickness_m=float(
            (grasp_cfg.get("ik_candidates") or {}).get("finger_half_thickness_m", 0.008)
        ),
        table_plane=table_plane, max_reach_m=max_reach,
        fallback_max_reach_m=fallback_max_reach,
    )
    if grasp6d is None:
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
        return _ret("continue", bf_info=bf_info)
    if bf_info.get("fallback") == "camera_ray":
        stop_record["steepest_fallback"] = {
            "fallback": "camera_ray",
            "reason": bf_info.get("fallback_reason") or bf_info.get("rejected"),
        }
        print("[G][WARN] steepest 无水平姿态可达，回退 camera_ray（两指可能不等高）")
    elif approach_mode == "steepest":
        print(f"[G] steepest: tilt={bf_info['tilt_deg']}deg dir={bf_info['tilt_dir']} open_axis={bf_info['open_axis']}")
    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
    return _ret("ok", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info, tabletop_rpy=tabletop_rpy)
