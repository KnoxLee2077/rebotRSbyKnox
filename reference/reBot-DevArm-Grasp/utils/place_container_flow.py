"""L4 cylinder-container (pen-holder) placement execution (D1-a, 2026-12-02).

Extracted from ``utils/place_flow.py`` so container-specific rim localization,
in-hand inspection, same-frame alignment, and guarded release stay decoupled
from planar tray routing and hand-guided teach replay.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Any, Callable, Optional

import numpy as np

from utils.camera_utils import compose_cam_to_base_transform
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
from utils.estop import EStopAbort
from utils.grasp_flow import (
    _blended_lift_to_pose,
    _move_ready_g,
    _pregrasp_ptp,
    _read_arm_joint_positions,
    _scale_limit,
    _trace_mark,
    _wait_settle,
    get_max_joint_jerk,
    get_max_joint_vel,
)
from utils.live_ui import _estop_ctx
from utils.place_plan import DropZone, PlaceGraspContext
from utils.runtime_ctx import CameraContext, HardwareContext
from utils.scene_3d_ref import backproject_pixels


def _pf() -> Any:
    """Resolve ``utils.place_flow`` dynamically so monkeypatches stay active."""
    import utils.place_flow as _mod

    return _mod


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
    place_state: Any,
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
    hw_ctx: Optional[HardwareContext] = None,
    cam_ctx: Optional[CameraContext] = None,
) -> dict[str, Any]:
    """Zero-extra-motion cylinder-container placement (Stage 0/3/4/5, Plan B)."""
    if hw_ctx is not None:
        controller = hw_ctx.controller
        grasp_driver = hw_ctx.grasp_driver
        ready_cfg = hw_ctx.ready_cfg
        grasp_cfg = hw_ctx.grasp_cfg
        j1lead_cfg = hw_ctx.j1lead_cfg
    if cam_ctx is not None:
        wrist_cam = cam_ctx.cam
        K = cam_ctx.K
        T_hand_eye = cam_ctx.T_hand_eye

    pf = _pf()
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
                ret_ok = pf._safe_return_holding_to_ready(
                    controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                    table_z_m, j1lead_cfg, ops, log=log,
                )
        else:
            ret_ok = pf._safe_return_holding_to_ready(
                controller, grasp_driver, ready_cfg, cfg, grasp_cfg,
                table_z_m, j1lead_cfg, ops, log=log,
            )
        return {
            "ok": False, "reason": reason, "stage": stage, "zone": zone.name, "slot_index": slot_idx,
            "held_low": not ret_ok, "returned_ready": ret_ok, "container": True,
        }

    ik_check = getattr(ops, "ik_check", None)
    if ik_check is None and hasattr(controller, "_model") and getattr(controller, "_running", False):
        from utils.base_frame_grasp import make_controller_ik_check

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
                if not pf._safe_return_holding_to_ready(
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
            pf._wait_observe_still(ops, grasp_driver, max(0.12, float(pcfg.pre_place_settle_s)))
            _trace_mark(grasp_driver, "place_container_observe", iter_idx=iter_idx)
            _color_bgr, depth_mm = pf._read_latest_wrist_frame(wrist_cam)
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
        gcfg_eff = grasp_cfg if isinstance(grasp_cfg, dict) else (((cfg or {}).get("grasp_pipeline") or {}).get("grasp") or {})
        att_eff = gcfg_eff.get("attitude_select") or {}
        ik_eff = gcfg_eff.get("ik_candidates") or {}
        tip_beyond = float(gcfg_eff.get("fingertip_beyond_tcp_m", 0.005) or 0.0)
        fht_raw = att_eff.get("finger_half_thickness_m")
        if fht_raw is None:
            fht_raw = ik_eff.get("finger_half_thickness_m")
        fht_m = float(fht_raw) if fht_raw is not None else 0.008
        plan = build_container_drop_poses(
            rim_cur, obj_final, table_ref, ccfg,
            target_tilt_deg=chosen_tilt, ik_check=ik_check, q_seed=q_cur,
            fingertip_beyond_tcp_m=tip_beyond,
            finger_half_thickness_m=fht_m,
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
            controller, grasp_driver, pf._ready_T(ready_cfg),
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
