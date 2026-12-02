"""L4 gripper close/retry, visual reobserve & display helpers (20261130-03 T8)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from drivers.robot.grasp_driver import GraspDriver
from reBotArm_control_py.controllers import RebotArmEndPose
from utils.base_frame_grasp import (
    apply_plane_correction,
    fit_table_plane_base,
    j1_needed_rad,
    j1_reach_margin_rad,
    make_controller_ik_check,
    observe_pose_for,
    predict_pixel,
    reassociate_grasp,
    side_observe_pose_for,
)
from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get
from utils.grasp_cfg import _scale_limit, _tracking_report, descend_nominal_s, parse_side_reobserve_cfg
from utils.grasp_retry import (
    FULL_OPEN_M,
    RetryConfig,
    RetryState,
    cap_retry_offset,
    next_action,
    plan_jaw_opening,
    tilt_raise_m,
)
from utils.ordinary_grasp import GraspPose, draw_grasp, estimate_grasps
from utils.smooth_motion import ease_out_peak_ratio, plan_safe_duration
from utils.transforms import mat4_to_pose6d, pose6d_to_mat4
from utils.visual_servo import ServoConfig, ServoContext, ServoLogger, Termination, run_visual_servo, wrap_check


def _gf():
    import importlib, sys
    return sys.modules.get('utils.grasp_flow') or sys.modules.get('grasp_flow') or importlib.import_module('utils.grasp_flow')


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
    max_joint_vel: float | np.ndarray = 0.9,
    held_out: Optional[list] = None,
    j1lead: Optional[dict[str, Any]] = None,
    exec_report: Optional[dict[str, Any]] = None,
    pre_close_photo: Optional[Callable[[], None]] = None,
    descend_lin_vel_m_s: Optional[float] = None,
    to_pregrasp_lin_vel_m_s: Optional[float] = None,
    descend_min_duration_s: Optional[float] = None,
    descend_ease_out_alpha: float = 0.0,
    descend_settle_s: float = 0.0,
    descend_joint_ptp: bool = False,
    table_z_m: Optional[float] = None,
    side_descend_lin_vel_m_s: Optional[float] = None,
    side_descend_min_duration_s: Optional[float] = None,
    side_descend_settle_s: Optional[float] = None,
    # 2026-11-23 Phase-2 T2: global P75 jerk floor forwarded into the
    # push-in _pregrasp_ptp (None = off — legacy callers unchanged).
    max_joint_jerk: Optional[Any] = None,
    # 20261124-04 T5 (Muse #3): optional line-dev override for the joint-PTP
    # push-in. None keeps the strict 0.003 m guard byte-identical; a
    # configured value only applies when push_dist_m > 0.065.
    direct_descend_line_dev_m: Optional[float] = None,
    # 2026-11-26: S7 --side joint-PTP 独立速度/急动度倍率（默认 1.0 不变）
    side_descend_vel_scale: float = 1.0,
    side_descend_jerk_scale: float = 1.0,
    skip_descend: bool = False,
) -> dict[str, Any]:
    """Descend to ``grasp6d``, run ``pre_close_check``, and close the gripper (no ready return)."""
    _ptp_done = bool(skip_descend)
    if not skip_descend:
        print("[Grasp] Move to grasp")
        nominal_s = descend_nominal_s(pre6d, grasp6d, descend_lin_vel_m_s,
                                      descend_min_duration_s)
        dur_grasp = nominal_s
        if descend_lin_vel_m_s is not None:
            print(f"[Motion] 推入段按 {descend_lin_vel_m_s * 1000:.0f} mm/s 规划，"
                  f"nominal {nominal_s:.2f} s（plan_safe_duration 兜底）")
        if hasattr(controller, "_model") and getattr(controller, "_running", False):
            try:
                q_seed = _gf()._read_arm_joint_positions(controller)
                ik_check = _gf().make_controller_ik_check(controller)
                T_start = grasp_driver.get_tcp_pose() if (grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose")) else pose6d_to_mat4(*pre6d)
                T_goal = pose6d_to_mat4(*grasp6d)
                mjv: Any = max_joint_vel
                if descend_ease_out_alpha > 0.0:
                    # warp_ease_out amplifies the velocity peak by
                    # ease_out_peak_ratio (~1.17x at alpha=1.2): shrink the
                    # planner's budget by that factor so the WARPED joint peak
                    # still stays strictly under max_joint_vel.
                    mjv_arr = np.asarray(max_joint_vel, dtype=np.float64) \
                        / ease_out_peak_ratio(descend_ease_out_alpha)
                    mjv = float(mjv_arr) if mjv_arr.ndim == 0 else mjv_arr
                safe_dur, info = _gf().plan_safe_duration(ik_check, q_seed, T_start, T_goal, nominal_s=nominal_s, max_joint_vel=mjv)
                if safe_dur is None:
                    print("[Grasp] Grasp safe duration IK check failed")
                    return {"status": "ik_failed", "ok": False, "wrap_res": None, "grasp6d": grasp6d}
                dur_grasp = safe_dur
                if info.get("extended"):
                    print(f"[Motion] 抓取移动延长 {info['nominal_duration_s']:.1f}→{info['duration_s']:.1f} s（{info['worst_joint_name']} 预测峰值 {info['max_joint_vel_nominal']:.2f}→{info['max_joint_vel_final']:.2f} rad/s）")
            except Exception:
                pass
        _gf()._trace_mark(grasp_driver, "descend")
        if descend_joint_ptp and descend_ease_out_alpha == 0.0:
            # 2026-11-22 --side task book T3 (P3): the pregrasp->grasp push-in
            # rides the same _pregrasp_ptp joint leg as observe->pregrasp —
            # monotone min-jerk, IK seeded from the commanded start qa (no
            # q_meas blend-start reversal), max_line_dev_m=0.003 pins the TCP
            # to the straight FK(qa)->FK(qb) line. Any skip/failure falls back
            # to the incumbent move_to_traj below unchanged.
            # 2026-11-22 --side S7 柔刹：PTP 段专属线速度/时长下限（默认
            # 0.050 m/s + 1.05 s）只作用于关节空间推入；回退笛卡尔时仍由
            # 上方 dur_grasp（全局 0.068 m/s 规划）驱动，绝不让笛卡尔段
            # 以 50 mm/s 跌入 J1 粘滑区。
            _ptp_vel = (float(side_descend_lin_vel_m_s)
                        if (side_descend_lin_vel_m_s is not None
                            and float(side_descend_lin_vel_m_s) > 0.0)
                        else descend_lin_vel_m_s)
            _ptp_min = (float(side_descend_min_duration_s)
                        if (side_descend_min_duration_s is not None
                            and float(side_descend_min_duration_s) > 0.0)
                        else descend_min_duration_s)
            if side_descend_lin_vel_m_s is not None \
                    or side_descend_min_duration_s is not None:
                # 20261130-04 T4: an explicitly configured side_descend_* pair
                # sizes the joint-PTP nominal by itself — the unscaled
                # Cartesian dur_grasp (plan_safe_duration may have stretched
                # it for the Cartesian fallback) must not drag the PTP leg
                # back out. Both None keeps the incumbent dur_grasp value.
                ptp_dur = float(descend_nominal_s(
                    pre6d, grasp6d, _ptp_vel, _ptp_min))
            else:
                ptp_dur = float(dur_grasp)
            # 20261124-04 T5 (Muse #3): strict 0.003 m guard unless an explicit
            # configured value AND a >65 mm push-in — the >65 mm straight push
            # is where the wider envelope was gray-verified offline.
            _line_dev = 0.003
            if direct_descend_line_dev_m is not None:
                try:
                    _push_dist = float(np.linalg.norm(
                        np.asarray(grasp6d[:3], dtype=np.float64)
                        - np.asarray(pre6d[:3], dtype=np.float64)))
                    if _push_dist > 0.065:
                        _line_dev = float(direct_descend_line_dev_m)
                except Exception:
                    pass
            try:
                _ptp_done = _gf()._pregrasp_ptp(
                    controller, grasp_driver, pose6d_to_mat4(*grasp6d),
                    nominal_s=ptp_dur,
                    max_joint_vel=_scale_limit(max_joint_vel, side_descend_vel_scale),
                    max_line_dev_m=_line_dev, table_z_m=table_z_m,
                    max_joint_jerk=_scale_limit(max_joint_jerk, side_descend_jerk_scale),
                    label="pregrasp→grasp")
            except EStopAbort:
                raise
            except Exception as exc:
                print(f"[PTP] 推入关节段异常（{exc}）——走原 move_to_traj")
                _ptp_done = False
        armed_ease_out = bool(
            descend_ease_out_alpha > 0.0
            and grasp_driver is not None
            and hasattr(grasp_driver, "arm_next_ease_out"))
        if not _ptp_done:
            if armed_ease_out:
                # One-shot: GraspDriver._smooth_send_loop consumes + clears the
                # value at entry, so it can never leak into the retreat leg.
                grasp_driver.arm_next_ease_out(float(descend_ease_out_alpha))
            try:
                move_ok = bool(controller.move_to_traj(*grasp6d, duration=dur_grasp))
            except BaseException:
                if armed_ease_out:
                    grasp_driver.arm_next_ease_out(0.0)   # send thread never started
                raise
            if not move_ok:
                if armed_ease_out:
                    grasp_driver.arm_next_ease_out(0.0)   # send thread never started
                print("[Grasp] Grasp IK failed")
                return {"status": "ik_failed", "ok": False, "wrap_res": None, "grasp6d": grasp6d}
            _gf()._wait_motion(controller, dur_grasp)
    # Settle window: the warped/slowed descend still carries a small
    # overshoot — let it decay fully before sampling the tracking error,
    # taking the pre-close photo or wrapping the fingers (e-stop aware).
    # --side S7: a successful joint PTP gets the longer side settle;
    # the Cartesian fallback keeps the global descend_settle_s.
    _eff_settle_s = (
        float(side_descend_settle_s)
        if (_ptp_done and side_descend_settle_s is not None
            and float(side_descend_settle_s) >= 0.0)
        else float(descend_settle_s)
    )
    if skip_descend:
        # C² 热切换已沿连续轨迹平滑减速到位，跳过长停稳门禁，
        # 仅保留极短固定稳定窗（<= 0.04 s）避免静置期间误差反涨。
        _gf()._wait_settle(min(max(_eff_settle_s, 0.0), 0.04))
    elif _eff_settle_s > 0.0:
        # 2026-11-22-06 T3: measured stillness gate (s==0 keeps the legacy
        # zero-wait contract — mock drivers/tests see no behaviour change).
        _gf()._wait_arm_still(
            grasp_driver, _eff_settle_s,
            max_wait_s=max(float(_eff_settle_s), 0.60))
    else:
        _gf()._wait_settle(_eff_settle_s)

    if exec_report is not None:
        # At-grasp tracking snapshot: commanded pose vs measured-joint FK,
        # plus joint tracking error — diagnostics only, motion unchanged.
        try:
            exec_report["tracking"] = _tracking_report(
                grasp6d, grasp_driver.get_tcp_pose())
            q_cmd = np.asarray(
                controller._q_target[: int(getattr(controller, "_n", 6))],
                dtype=np.float64)
            exec_report["q_err_deg"] = np.degrees(
                _gf()._read_arm_joint_positions(controller) - q_cmd).tolist()
        except Exception:
            pass
    if pre_close_photo is not None:
        # --side --log: snapshot the scene at the grasp pose BEFORE closing.
        # A photo failure must never interrupt the grasp.
        try:
            pre_close_photo()
        except Exception as exc:
            print(f"[Grasp][WARN] at_grasp photo failed: {exc}")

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
        ready_ok = _gf()._retreat_to_ready(
            controller,
            grasp_driver,
            ready_cfg,
            grasp6d,
            pre6d,
            retreat6d,
            pregrasp_offset_m,
            j1lead=j1lead,
        )
        if held_out is not None and not ready_ok:
            held_out.append(True)
        return {"status": "stop_hook", "ok": False, "wrap_res": wrap_res,
                "grasp6d": grasp6d, "held_low": not ready_ok}

    _gf()._trace_mark(grasp_driver, "close_gripper")
    print("[Grasp] Closing")
    ok = bool(grasp_driver.grasp())
    if exec_report is not None:
        try:
            exec_report["close_info"] = _gf()._grip_close_info(grasp_driver)
        except Exception:
            pass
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
    j1lead: Optional[dict[str, Any]] = None,
    exec_report: Optional[dict[str, Any]] = None,
    pre_close_photo: Optional[Callable[[], None]] = None,
    descend_lin_vel_m_s: Optional[float] = None,
    to_pregrasp_lin_vel_m_s: Optional[float] = None,
    descend_min_duration_s: Optional[float] = None,
    descend_ease_out_alpha: float = 0.0,
    descend_settle_s: float = 0.0,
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
                _gf()._trace_mark(grasp_driver, "retreat_pregrasp")
                if controller.move_to_traj(*cur_pre6d, duration=1.5):
                    _gf()._wait_motion(controller, 1.5)
                    state.phase = "at_pregrasp_unopened"
                else:
                    chk = _gf()._lift_ik_check(controller)
                    alt6d = None
                    if chk is not None:
                        cur_tcp6d = tuple(float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose()))
                        alt6d = _gf()._feasible_lift6d(chk[0], chk[1], cur_tcp6d, pregrasp_offset_m)
                    if alt6d is not None and controller.move_to_traj(*alt6d, duration=1.5):
                        _gf()._wait_motion(controller, 1.5)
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

                close_res = _gf()._attempt_close(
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
                    j1lead=j1lead,
                    exec_report=exec_report,
                    pre_close_photo=pre_close_photo,
                    descend_lin_vel_m_s=descend_lin_vel_m_s,
                    to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
                    descend_min_duration_s=descend_min_duration_s,
                    descend_ease_out_alpha=descend_ease_out_alpha,
                    descend_settle_s=descend_settle_s,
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
                if not _gf()._retreat_to_ready(
                    controller,
                    grasp_driver,
                    ready_cfg,
                    cur_grasp6d,
                    cur_pre6d,
                    None,
                    pregrasp_offset_m,
                    j1lead=j1lead,
                ) and held_out is not None:
                    held_out.append(True)
            else:
                print("[Grasp] Return ready")
                _gf()._trace_mark(grasp_driver, "return_ready")
                _gf()._move_ready_g(controller, grasp_driver, ready_cfg, j1lead)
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
        if exec_report is not None:
            # The retry loop owns the final outcome: overwrite the attempt-1
            # fields _execute_grasp seeded so info.json reflects the LAST
            # executed attempt (poses, status, held-low).
            exec_report.update({
                "ok": bool(final_holding),
                "status": str(final_status),
                "held_low": bool(held_out) if held_out is not None else False,
                "final_grasp6d": (
                    [float(v) for v in cur_grasp6d] if cur_grasp6d else None),
                "final_pregrasp6d": (
                    [float(v) for v in cur_pre6d] if cur_pre6d else None),
                # 20261201-04: immutable per-episode retry audit trail.
                "attempts": [dict(x) for x in attempts_log],
            })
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
    j1lead: Optional[dict[str, Any]] = None,
    side_observe_tilt_deg: Optional[float] = None,
    side_observe_azimuth_rad: Optional[float] = None,
    side_observe_azimuth_blend: float = 0.5,
    observe_joint_ptp: bool = False,
    max_joint_vel: Optional[float | np.ndarray] = None,
    # 2026-11-23 Phase-2 T2: global P75 jerk floor (None = off) forwarded
    # to _j1_lead / the ready->observe _pregrasp_ptp below.
    max_joint_jerk: Optional[Any] = None,
) -> dict[str, Any]:
    """G2: move the camera to a pose whose optical axis crosses `obj_est` at
    cam_dist_m, re-detect, and re-associate by class + predicted pixel.

    Returns a record dict. record["used"] is True only when the second
    observation succeeded; on any failure the caller keeps the first
    detection (record["reason"] explains why).

    --side ready-preplan additions (defaults = historical behaviour):
    ``side_observe_azimuth_rad`` rotates the tilted observe azimuth
    ``side_observe_azimuth_blend`` of the way (clamped inside
    side_observe_pose_for) toward the approach direction the ready-position
    preplan selected; a blended pose that fails the same single-seed IK
    check move_to_traj would use falls back to pure radial.
    ``observe_joint_ptp`` replaces the fixed 2.0 s Cartesian move with the
    _pregrasp_ptp joint-space min-jerk leg (large ready->observe wrist
    reorientation stays monotone instead of coupling through CLIK); any
    skip/failure runs the original move_to_traj unchanged.
    """
    _gf()._trace_mark(grasp_driver, "reobserve")
    obs6d, used_blend = _observe_pose6d(
        controller, obj_est, reobs, T_hand_eye,
        side_observe_tilt_deg, side_observe_azimuth_rad,
        side_observe_azimuth_blend)
    rec: dict[str, Any] = {"observe6d": obs6d, "used": False}
    if side_observe_azimuth_rad is not None \
            and side_observe_tilt_deg is not None \
            and float(side_observe_tilt_deg) > 0.0:
        rec["observe_azimuth_blended"] = bool(used_blend)
    # J1-lead: pre-position J1 for the slow observe move (same convention as
    # _execute_grasp — a skipped/failed lead runs the original move_to_traj).
    _maybe_moved = False
    # 2026-11-22 --side task book T5 (P5): under observe_joint_ptp the
    # single-axis lead is redundant — the 6-axis min-jerk owns the J1 swing
    # (the extra lead + hard brake was the measured pre-PTP jolt). The
    # Cartesian fallback below re-runs the lead in the incumbent order.
    if (j1lead or {}).get("enabled", False) and not observe_joint_ptp:
        try:
            if _gf()._j1_lead(controller, grasp_driver, pose6d_to_mat4(*obs6d), j1lead,
                        max_joint_jerk=max_joint_jerk):
                _maybe_moved = True
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[J1-lead] 观察位预定位异常（{exc}）——走原 move_to_traj")
    _ptp_done = False
    if observe_joint_ptp:
        # ready→observe as a joint-space min-jerk leg: large wrist/elbow
        # reorientation stays monotone and plan_safe_duration_joint sizes
        # the duration (the 2.0 s Cartesian nominal had no joint-vel bound).
        _obs_cfg = parse_side_reobserve_cfg(reobs)
        _obs_nom = _obs_cfg["observe_nominal_s"]
        _mjv = 0.9 if max_joint_vel is None else max_joint_vel
        _mjv_eff = _scale_limit(_mjv, _obs_cfg["observe_vel_scale"])
        _mjk_eff = _scale_limit(max_joint_jerk, _obs_cfg["observe_jerk_scale"])
        try:
            _ptp_done = _gf()._pregrasp_ptp(
                controller, grasp_driver, pose6d_to_mat4(*obs6d),
                nominal_s=_obs_nom, max_joint_vel=_mjv_eff,
                max_joint_jerk=_mjk_eff, label="ready→observe")
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[PTP] observe 关节段异常（{exc}）——走原 move_to_traj")
        _maybe_moved = True   # a PTP attempt may have run part of the leg
    if not _ptp_done:
        if observe_joint_ptp and (j1lead or {}).get("enabled", False):
            # PTP fallback: the lead was skipped because the joint leg owns
            # the J1 swing — restore the incumbent lead-then-move ordering
            # for the Cartesian leg.
            try:
                if _gf()._j1_lead(controller, grasp_driver,
                            pose6d_to_mat4(*obs6d), j1lead,
                            max_joint_jerk=max_joint_jerk):
                    _maybe_moved = True
            except EStopAbort:
                raise
            except Exception as exc:
                print(f"[J1-lead] 观察位预定位异常（{exc}）——走原 move_to_traj")
        if not controller.move_to_traj(*obs6d, duration=2.0):
            rec["reason"] = "observe_ik_failed"
            # Only when a joint leg could already have moved the arm (PTP
            # attempt, or a completed J1-lead under a PTP plan) is it honest
            # to say "not at ready anymore" — the plain Cartesian failure
            # keeps the legacy flag unset.
            if _maybe_moved and observe_joint_ptp:
                rec["moved_to_observe"] = True
            return rec
        _gf()._wait_motion(controller, 2.0)
    # The arm really is at the observe pose now — the pregrasp leg after
    # this starts HERE, not at ready (main.py then passes
    # pregrasp_j1lead=False into _execute_grasp).
    rec["moved_to_observe"] = True
    return _reobserve_detect(
        cam, model, grasp_driver, yolo_opts, K, depth_quantile,
        obj_est, cls_name, T_hand_eye, cfg, reobs, rec)


def _observe_pose6d(
    controller: Any,
    obj_est: np.ndarray,
    reobs: dict[str, Any],
    T_hand_eye: np.ndarray,
    side_observe_tilt_deg: Optional[float],
    side_observe_azimuth_rad: Optional[float],
    side_observe_azimuth_blend: float,
) -> tuple[tuple[float, ...], bool]:
    """Observe target pose6d + azimuth-blend flag — the selection rules of
    _reobserve lifted out verbatim (tilted side_observe_pose_for, azimuth
    blend, single-seed IK back-stop to pure radial)."""
    used_blend = False
    if side_observe_tilt_deg is not None and float(side_observe_tilt_deg) > 0.0:
        # --side: camera looks from behind/above along the approach radial
        # instead of straight down — observe wrist sits halfway to the side
        # pregrasp branch (side_observe_pose_for), IK-solvable at full reach.
        obs6d = side_observe_pose_for(
            obj_est,
            float(reobs.get("side_cam_dist_m") or reobs.get("cam_dist_m", 0.27)),
            T_hand_eye,
            tilt_from_vertical_deg=float(side_observe_tilt_deg),
            approach_azimuth_rad=side_observe_azimuth_rad,
            azimuth_blend=float(side_observe_azimuth_blend))
        used_blend = (
            side_observe_azimuth_rad is not None
            and math.isfinite(float(side_observe_azimuth_rad))
            and float(side_observe_azimuth_blend) > 0.0)
        if used_blend and hasattr(controller, "_model"):
            # Online IK back-stop: a blended azimuth that the SAME single-seed
            # chain move_to_traj uses cannot reach would fail mid-move —
            # detect it now and fall back to the pure-radial observe.
            try:
                _chk = _gf().make_controller_ik_check(controller)
                _q_now = _gf()._read_arm_joint_positions(controller)
                if _chk(pose6d_to_mat4(*obs6d), _q_now) is None:
                    print("[G] side observe 方位偏转 IK 不可达，回退纯径向 observe")
                    obs6d = side_observe_pose_for(
                        obj_est,
                        float(reobs.get("side_cam_dist_m") or reobs.get("cam_dist_m", 0.27)),
                        T_hand_eye,
                        tilt_from_vertical_deg=float(side_observe_tilt_deg))
                    used_blend = False
            except Exception:
                # precheck unavailable (no joint readback / model mismatch) —
                # keep the blended pose; the move itself still validates.
                pass
    else:
        obs6d = observe_pose_for(obj_est, float(reobs.get("cam_dist_m", 0.27)), T_hand_eye)
    return obs6d, used_blend


def _reobserve_detect(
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
    rec: dict[str, Any],
) -> dict[str, Any]:
    """Observe-pose capture -> YOLO -> estimate -> T_cam2base -> re-associate
    tail of _reobserve (arm already stopped at the observe pose). Fills
    ``rec`` exactly like the incumbent inline block did."""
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
    grasps2 = _gf().estimate_grasps(res2, d2, K, depth_quantile=depth_quantile)
    T2 = _gf()._cam_to_base(T_hand_eye, grasp_driver, cfg)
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


def _reobserve_public(rec: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """JSON-safe view of a _reobserve record for stop_record -> info.json.

    The live record carries raw frames, YOLO Results and GraspPose objects
    the caller still needs, but none of them serialize — and color/depth
    would bloat the json to megabytes. The stored copy keeps every scalar
    field plus a compact summary of the re-associated detection."""
    if rec is None:
        return None
    out = {k: v for k, v in rec.items()
           if k not in ("best", "grasps", "results", "color", "depth")}
    b = rec.get("best")
    if rec.get("used") and b is not None:
        out["best"] = {
            "class_name": b.class_name,
            "conf": float(b.conf),
            "center_px": [int(b.center_px[0]), int(b.center_px[1])],
            "angle_deg": float(b.angle_deg),
            "jaw_width_m": float(b.jaw_width_m),
            "position_cam_m": (None if b.position is None
                               else np.asarray(b.position, dtype=np.float64).tolist()),
        }
        out["n_grasps"] = len(rec.get("grasps") or [])
    return out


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
