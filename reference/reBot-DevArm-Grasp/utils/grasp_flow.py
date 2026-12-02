"""Grasp execution flow moved verbatim from scripts/main.py (helpers split 2026-11-16)."""

from __future__ import annotations

import inspect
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
from utils.camera_utils import compose_cam_to_base_transform, load_config
from utils.ordinary_grasp import GraspPose, draw_grasp, estimate_grasps
from utils.smooth_motion import (
    EASE_OUT_MAX_ALPHA,
    _as_joint_vel_limits,
    ease_out_peak_ratio,
    plan_safe_duration,
    plan_safe_duration_joint,
)
from utils.grasp_retry import (
    FULL_OPEN_M,
    RetryConfig,
    RetryState,
    cap_retry_offset,
    next_action,
    plan_jaw_opening,
    tilt_raise_m,
)
from utils.visual_servo import (
    ServoAbort,
    ServoConfig,
    ServoContext,
    ServoLogger,
    Termination,
    run_visual_servo,
    wrap_check,
)
from utils.transforms import (
    canonicalize_parallel_gripper_tcp_rotation,
    mat4_to_pose6d,
    pose6d_to_mat4,
    rotation_matrix_to_euler_zyx,
)
from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get
from utils import safe_exit as _safe_exit_mod
from utils.safe_exit import (
    _arm_snaps,
    _exit_clearance_planner,
    _feasible_lift6d,
    _home_leg_clearance,
    _lift_ik_check,
    _make_watchdog,
    _minjerk_traj,
    _move_ready,
    _run_path,
)


def _wait_motion(controller: Any, duration: float, extra: float = 0.6) -> None:
    """Delegate via safe_exit's hook so patches on scripts.main._wait_motion
    keep working (main.py binds _wait_motion_impl at import)."""
    _safe_exit_mod._call_wait_motion(controller, duration, extra)


def _wait_settle(duration_s: float) -> None:
    """E-stop-aware settle window after a motion leg ends.

    Lets the endpoint overshoot/vibration decay before the next phase
    (servo, tracking snapshot, photo, gripper close). duration_s <= 0 is a
    no-op — the legacy zero-buffer segment chain is preserved exactly.
    Otherwise sleeps in <= 30 ms steps re-checking the e-stop latch; a
    latched e-stop raises EStopAbort immediately instead of sleeping it
    away."""
    if duration_s <= 0.0:
        return
    deadline = time.monotonic() + float(duration_s)
    while True:
        es = _estop_get()
        if es is not None and getattr(es, "latched", False):
            raise EStopAbort("e-stop latched during settle wait")
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return
        if _safe_exit_mod._ui_pump_hook is not None:
            _safe_exit_mod._ui_pump_hook()
        time.sleep(min(rem, 0.03))


def _wait_arm_still(
    grasp_driver: Any,
    min_dwell_s: float,
    *,
    max_wait_s: float = 0.60,
    window_s: float = 0.08,
    still_deg: float = 0.12,
) -> dict[str, Any]:
    """2026-11-22-06 T3 measured settle gate (replaces blind fixed sleeps).

    Reuses safe_exit._arm_snaps cached motor snapshots — ZERO CAN frames —
    and judges stillness by the sliding-window position peak-to-peak
    ``max(q_meas)-min(q_meas)`` over the last ``window_s``. NEVER uses
    |q_meas - q_cmd| (J1 static friction Fs=0.75 N·m holds a permanent
    0.4-0.7 deg steady-state error) or raw |v_meas| (rs-06 rest noise peaks
    ~10.7 deg/s) — both would time out 100% or pass while swinging.

    Returns {"elapsed_s", "ptp_deg", "settled"}; settled=False only when
    the arm kept swinging past max_wait_s (caller proceeds anyway — this
    is a gate, not a blocker). Offline fakes without a motor snapshot
    cache degrade to the legacy _wait_settle(min_dwell_s)."""
    min_dwell = float(min_dwell_s)
    max_wait = float(max_wait_s)
    if min_dwell <= 0.0 and max_wait <= 0.0:
        return {"elapsed_s": 0.0, "ptp_deg": None, "settled": True}
    try:
        snaps0, _names0 = (
            _arm_snaps(grasp_driver)
            if grasp_driver is not None
            else (None, None)
        )
    except Exception:
        snaps0 = None
    if (
        snaps0 is None
        or len(snaps0) == 0
        or any(st is None for st in snaps0)
    ):
        _wait_settle(min_dwell)
        return {"elapsed_s": min_dwell, "ptp_deg": None, "settled": True}

    n_j = len(snaps0)
    win: list[tuple[float, np.ndarray]] = []
    t0 = time.monotonic()
    ptp_deg: Optional[float] = None
    while True:
        es = _estop_get()
        if es is not None and getattr(es, "latched", False):
            raise EStopAbort("e-stop latched during arm-still wait")
        try:
            snaps, _names = _arm_snaps(grasp_driver)
        except Exception:
            snaps = None
        if snaps is not None and len(snaps) == n_j and all(
            st is not None for st in snaps
        ):
            try:
                q = np.array(
                    [float(st.pos) for st in snaps[:n_j]], dtype=np.float64
                )
                if np.all(np.isfinite(q)):
                    now = time.monotonic()
                    win.append((now, q))
                    cutoff = now - float(window_s)
                    while win and win[0][0] < cutoff:
                        win.pop(0)
            except Exception:
                pass
        elapsed = time.monotonic() - t0
        w = float(window_s)
        if elapsed >= max(min_dwell, w) and len(win) >= 4:
            win_q = np.stack([qq for _t, qq in win])
            ptp_deg = float(
                np.degrees(np.max(np.ptp(win_q, axis=0)))
            )
            if ptp_deg <= float(still_deg):
                return {
                    "elapsed_s": elapsed,
                    "ptp_deg": ptp_deg,
                    "settled": True,
                }
        if elapsed >= max(min_dwell, max_wait):
            print(
                f"[Settle] 停稳等待达上限 {elapsed:.2f}s"
                f"（80ms 极差 {ptp_deg if ptp_deg is not None else float('nan'):.3f}°"
                f" > {float(still_deg):.2f}°），继续下一步"
            )
            return {
                "elapsed_s": elapsed,
                "ptp_deg": ptp_deg,
                "settled": False,
            }
        if _safe_exit_mod._ui_pump_hook is not None:
            _safe_exit_mod._ui_pump_hook()
        time.sleep(0.01)


def _cam_to_base(T_hand_eye: np.ndarray, grasp_driver: GraspDriver, cfg: dict[str, Any]) -> np.ndarray:
    return compose_cam_to_base_transform(grasp_driver.get_tcp_pose(), T_hand_eye, cfg)


def _ik_chain_for_plan(
    controller: Optional[RebotArmEndPose],
    ready_cfg: dict[str, Any],
    min_joint_margin_rad: float = math.radians(10.0),
) -> tuple[Any, np.ndarray]:
    """(ik_check, q_seed) matching move_to_traj's single-seed chain (G1).

    With a connected arm the seed is the CURRENT measured joints — exactly
    what move_to_traj uses. Offline the same model is loaded standalone and
    the chain starts at the ready-pose IK solution. ``min_joint_margin_rad``
    forwards to make_controller_ik_check (attitude_select.ik_margin_deg).
    """
    if controller is not None and getattr(controller, "_running", False):
        q = np.asarray(controller.rebotarm.get_state(request_feedback=False)[0][: controller._n], dtype=np.float64)
        return make_controller_ik_check(controller, min_joint_margin_rad=min_joint_margin_rad), q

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
    return make_controller_ik_check(ns, min_joint_margin_rad=min_joint_margin_rad), q_seed



from utils.grasp_cfg import (  # noqa: F401
    DESCEND_NOMINAL_S,
    SIDE_MODES,
    TO_PREGRASP_NOMINAL_S,
    _parse_stage_scales,
    _scale_j1_jerk,
    _scale_limit,
    _to_jsonable,
    _tracking_report,
    descend_nominal_s,
    get_max_joint_jerk,
    get_max_joint_vel,
    parse_descend_ease_out_alpha,
    parse_descend_lin_vel_m_s,
    parse_descend_min_duration_s,
    parse_j1lead_config,
    parse_settle_s,
    parse_side_descend,
    parse_side_descend_scales,
    parse_side_reobserve_cfg,
    parse_to_pregrasp_lin_vel_m_s,
    parse_to_pregrasp_scales,
    to_pregrasp_nominal_s,
    _print_best_grasp,
)
from utils.grasp_traj_exec import (  # noqa: F401
    _apply_jerk_floor,
    _blended_lift_to_pose,
    _controller_cpp_planner_bundle,
    _cpp_traj_cfg,
    _j1_aim_at_ready,
    _make_c2_retarget_hook,
    _move_ready_blended,
    _move_ready_staged,
    _pregrasp_ptp,
    _retreat_to_ready,
    _select_non_singular_lift6d,
    compute_retarget_grasp_pose,
    rotate_j1_to_rad,
)
from utils.grasp_retry_exec import (  # noqa: F401
    _attempt_close,
    _fit_plane_and_correct,
    _observe_pose6d,
    _render_display,
    _reobserve,
    _reobserve_detect,
    _reobserve_public,
    _retry_grasp,
    _wait_retry_confirm,
)

# -- J1-lead (grasp_pipeline.grasp.j1_lead, default off) ---------------------
# The slow Cartesian segments (pregrasp / return-ready) stretch J1 over
# seconds at ~0.04 rad/s, inside the stick-slip band. j1_lead first walks J1
# alone to the segment's IK J1 angle at >= j1_vel_rad_s, then the unchanged
# move_to_traj/_move_ready runs with J1 ~stationary. Any failure falls back
# to the plain segment — it never blocks or alters the original motion.

_J1LEAD_CFG_PATH = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
_J1LEAD_CFG: Optional[dict[str, Any]] = None


def set_j1lead_config(cfg: Optional[dict[str, Any]]) -> None:
    """main.py calls once after load_config so _j1_lead's clearance /
    verify_traj / watchdog limits come from the ACTIVE config (a custom
    --config's table_z / finger / motion values), not default.yaml. None or
    never-called falls back to default.yaml (offline tests)."""
    global _J1LEAD_CFG
    _J1LEAD_CFG = cfg


def _j1lead_full_cfg() -> dict[str, Any]:
    """Full config for the clearance planner / monitor / verify limits
    (the j1lead sub-dict alone does not carry them). Uses the active config
    set via set_j1lead_config, else default.yaml. Cached; tests may patch."""
    global _J1LEAD_CFG
    if _J1LEAD_CFG is None:
        _J1LEAD_CFG = load_config(_J1LEAD_CFG_PATH)
    return _J1LEAD_CFG


def _j1_lead(controller: Any, grasp_driver: Any, T_goal: np.ndarray,
              cfg_j1lead: Optional[dict[str, Any]],
              max_joint_jerk: Optional[Any] = None) -> bool:
    """Pre-position J1 for a slow Cartesian segment. Returns True when the
    J1-only min-jerk leg ran to completion; False on any skip/failure — the
    caller then runs the original move_to_traj/_move_ready unchanged.

    2026-11-23-06 T2: the motion tail (delta gate -> min-jerk -> jerk floor
    -> verify_traj -> clearance -> watchdog -> _run_path) now lives in
    rotate_j1_to_rad; this wrapper only resolves the goal J1 from the
    segment's IK solution and delegates — the trajectories and every guard
    are bit-identical to the pre-extraction version."""
    jl = dict(cfg_j1lead or {})
    if not jl.get("enabled", False):
        return False
    if not (hasattr(controller, "_model") and getattr(controller, "_running", False)):
        return False
    try:
        min_delta_deg = float(jl["min_delta_deg"])
        v_peak = float(jl["j1_vel_rad_s"])
    except (KeyError, TypeError, ValueError):
        return False
    if v_peak <= 0.0 or min_delta_deg < 0.0:
        return False
    n = int(getattr(controller, "_n", 6))
    try:
        q_seed = _read_arm_joint_positions(controller)      # measured, move_to_traj's seed
        qa = np.asarray(controller._q_target[:n], dtype=np.float64).copy()  # commanded start
    except Exception:
        return False
    if q_seed.shape[0] < n or qa.shape[0] < n:
        return False
    try:
        ik_check = make_controller_ik_check(controller)
        q_goal = ik_check(np.asarray(T_goal, dtype=np.float64), q_seed)
    except Exception:
        return False
    if q_goal is None:
        return False
    q1_goal = float(np.asarray(q_goal, dtype=np.float64)[0])
    return rotate_j1_to_rad(controller, grasp_driver, q1_goal, cfg_j1lead,
                            max_joint_jerk=max_joint_jerk, label="[j1-lead]")


def _move_ready_g(controller: Any, grasp_driver: Any, ready_cfg: dict[str, Any],
                  j1lead: Optional[dict[str, Any]],
                  max_joint_jerk: Optional[Any] = None) -> Any:
    """Return-to-ready for the G flow (startup/e-stop/safe_exit keep using
    the shared ``_move_ready`` untouched).

    With ``j1_lead.enabled`` and ``|q_ready[0] - qa[0]| >= min_delta_deg``
    the return runs as two verified joint-space legs instead of one
    Cartesian move that drags J1 through the stick-slip band at full reach:

      leg 1 — J1 held at ``qa[0]``, J2..J6 fold to ``q_ready[1:]`` (reach
              and overturning stiction come down first);
      leg 2 — J1 alone rotates to ``q_ready[0]`` at ``j1_vel_rad_s``.

    Both legs must pass ``verify_traj`` + ``_home_leg_clearance`` and run
    under the same watchdog construction as ``_j1_lead``. Any validation
    failure, missing IK/planner support or leg abort falls back immediately
    to the original ``_move_ready(controller, ready_cfg)``; EStopAbort still
    propagates. On success the rest-mark is updated exactly like
    safe_exit's ready path (es.mark_rest(controller._q_target)).
    """
    jl = dict(j1lead or {})
    if jl.get("enabled", False):
        try:
            if _move_ready_staged(controller, grasp_driver, ready_cfg, jl,
                                  max_joint_jerk=max_joint_jerk):
                return None
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[J1-lead] 回位分段异常（{exc}）——走原回位")
    return _move_ready(controller, ready_cfg)


def _trace_mark(grasp_driver: Any, seg: str, **meta: Any) -> None:
    """Semantic 500 Hz trace segment mark — no-op unless --log tracing is on.

    Labeling only: MotionTrace keeps its own sampling/capacity/file format;
    these marks just tag phase boundaries for motion_trace_report. The same
    boundaries drive the frozen-window stage text: _ui_stage_hook is
    notified BEFORE the trace check so a run without --log still updates
    the [G: stage] overlay (hook is None unless a G is executing)."""
    hook = _safe_exit_mod._ui_stage_hook
    if hook is not None:
        try:
            hook(seg)
        except Exception:
            pass
    tr = getattr(grasp_driver, "_trace", None)
    if tr is None or not getattr(tr, "enabled", False):
        return
    try:
        tr.mark(seg, **meta)
    except Exception:
        pass


def _grip_close_info(grasp_driver: Any) -> dict[str, Any]:
    """Post-close gripper snapshot for info.json execution.close_info.

    Same fields the stop path records about the gripper, read defensively —
    offline fakes may not implement every accessor."""
    info: dict[str, Any] = {}
    try:
        st = grasp_driver.get_gripper_state()
        info["grip_pos"] = float(st[0])
        info["grip_vel"] = float(st[1])
        info["grip_torque"] = float(st[2])
    except Exception:
        last = getattr(grasp_driver, "_last_gripper_state", None)
        info["grip_pos"] = None if last is None else float(last[0])
    for key, attr in (("grip_target", "_target_pos"), ("grip_state", "_state"),
                      ("grasp_result", "_grasp_result")):
        info[key] = getattr(grasp_driver, attr, None)
    return info


def _call_with_optional(fn: Callable[..., Any], **kwargs: Any) -> Any:
    """Invoke ``fn(**kwargs)`` adding exec_report/pre_close_photo only when
    the callable's signature accepts them (keeps third-party/fake runners
    working unchanged)."""
    base = {k: v for k, v in kwargs.items()
            if k not in ("exec_report", "pre_close_photo")}
    extra: dict[str, Any] = {}
    try:
        params = inspect.signature(fn).parameters
        accepts_va = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_va or "exec_report" in params:
            extra["exec_report"] = kwargs.get("exec_report")
        if accepts_va or "pre_close_photo" in params:
            extra["pre_close_photo"] = kwargs.get("pre_close_photo")
    except (TypeError, ValueError):
        pass
    return fn(**base, **extra)


def _start_open_gripper(
    grasp_driver: Any,
    jaw_open_m: Optional[float] = None,
    *,
    async_open: bool = True,
) -> bool:
    """20261130-04 T2: dispatch the gripper open; True means ``wait=False``
    was accepted and a later ``_wait_gripper_open`` gate is REQUIRED.

    Degrade ladder keeps every legacy fake driver working:
    jaw set -> open_gripper(distance_m=..., wait=False), then without
    wait, then the bare full-open call; jaw unset -> open_gripper(wait=False)
    then open_gripper(). A synchronous fallback returns False (no gate
    needed — the call itself already blocked).
    """
    if grasp_driver is None:
        return False
    if async_open:
        try:
            if jaw_open_m is not None:
                grasp_driver.open_gripper(distance_m=float(jaw_open_m), wait=False)
            else:
                grasp_driver.open_gripper(wait=False)
            return True
        except TypeError:
            pass
    if jaw_open_m is not None:
        try:
            grasp_driver.open_gripper(distance_m=float(jaw_open_m))
            return False
        except TypeError:
            pass
    grasp_driver.open_gripper()
    return False


def _wait_gripper_open(
    grasp_driver: Any,
    *,
    timeout: float = 3.0,
    jaw_open_m: Optional[float] = None,
) -> bool:
    """20261130-04 T2 + review fix: gate on GraspDriver.wait_gripper_open
    when present — now returns the OPEN verdict. False means the jaw
    cannot prove it opened and the caller MUST abort the attempt (retreat
    to ready, never descend):

      * ``gripper_locked`` set — a lock flips the driver to IDLE which
        ``wait_gripper_open`` reports as True, so it is checked explicitly
        BEFORE the wait AND again after it (``_lock_gripper`` can trip
        mid-wait and force ``_position_reached``);
      * the wait timed out below the arrive tolerance (e.g. a physical
        stop under ``angle_open - tol`` would otherwise burn 3 s then
        descend onto the block with an unknown opening);
      * the measured jaw angle still sits under the required opening —
        ``jaw_open_m`` mapped through ``opening_to_angle`` (FULL_OPEN_M
        when the attempt opened fully), with the driver's own
        ``_arrive_tol`` / ``_open_sign`` as the floor.

    Fake drivers without ``wait_gripper_open`` pass silently (their open
    call was synchronous); EStopAbort propagates.
    """
    if grasp_driver is None:
        return True

    def _locked() -> Optional[str]:
        v = getattr(grasp_driver, "gripper_locked", None)
        if callable(v):
            try:
                v = v()
            except EStopAbort:
                raise
            except Exception:
                v = None
        return v

    why = _locked()
    if why:
        print(f"[Gripper][WARN] 夹爪已锁定（{why}）——放弃本把，回 Ready")
        return False
    fn = getattr(grasp_driver, "wait_gripper_open", None)
    if not callable(fn):
        return True
    if not bool(fn(timeout=timeout)):
        print("[Gripper][WARN] 异步开爪超时未达目标容差——放弃本把，回 Ready")
        return False
    why = _locked()
    if why:
        print(f"[Gripper][WARN] 开爪途中夹爪锁定（{why}）——放弃本把，回 Ready")
        return False
    meas = getattr(grasp_driver, "get_gripper_state", None)
    conv = getattr(grasp_driver, "opening_to_angle", None)
    if callable(meas) and callable(conv):
        try:
            req_d = FULL_OPEN_M if jaw_open_m is None else float(jaw_open_m)
            want = float(conv(req_d))
            sign = float(getattr(grasp_driver, "_open_sign", 1.0)) or 1.0
            tol = float(getattr(grasp_driver, "_arrive_tol", 0.12))
            pos = float(meas()[0])
            if sign * pos < sign * want - tol:
                print(f"[Gripper][WARN] 实测开口不足：pos={pos:+.3f} rad "
                      f"< 需求 {want:+.3f} rad − tol {tol:.2f}——放弃本把，回 Ready")
                return False
        except EStopAbort:
            raise
        except RuntimeError as exc:
            print(f"[Gripper][WARN] 读取夹爪反馈失败（{exc}）——放弃本把，回 Ready")
            return False
        except (TypeError, AttributeError, ValueError, IndexError):
            pass
    return True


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
    max_joint_vel: float | np.ndarray = 0.9,
    held_out: Optional[list] = None,
    j1lead: Optional[dict[str, Any]] = None,
    pregrasp_j1lead: bool = True,
    pregrasp_joint_ptp: bool = False,
    post_grasp_lift: bool = False,
    exec_report: Optional[dict[str, Any]] = None,
    pre_close_photo: Optional[Callable[[], None]] = None,
    descend_lin_vel_m_s: Optional[float] = None,
    to_pregrasp_lin_vel_m_s: Optional[float] = None,
    descend_min_duration_s: Optional[float] = None,
    descend_ease_out_alpha: float = 0.0,
    pregrasp_settle_s: float = 0.0,
    descend_settle_s: float = 0.0,
    descend_joint_ptp: bool = False,
    live_table_z_m_fn: Optional[Callable[[], Optional[float]]] = None,
    side_descend_lin_vel_m_s: Optional[float] = None,
    side_descend_min_duration_s: Optional[float] = None,
    side_descend_settle_s: Optional[float] = None,
    jaw_open_m: Optional[float] = None,
    # 2026-11-22 --side S6 task book T4: read-only probe — True means the
    # servo already PHYSICALLY moved the pregrasp this attempt, so the
    # returned offset must shift pre6d as well as grasp6d (keeps the
    # push-in vector pure tool_x for the joint-PTP descend).
    pregrasp_moved_fn: Optional[Callable[[], bool]] = None,
    # 2026-11-23 Phase-2 T2: global P75 jerk floor (None = off, legacy
    # callers unchanged) forwarded to _j1_lead / _pregrasp_ptp /
    # _attempt_close / _move_ready_g below.
    max_joint_jerk: Optional[Any] = None,
    # 2026-11-23 Phase-4 T3 (j1_aim_direct Step 3): deterministic geometric
    # landing back-off d_land - d_cand. >1e-6 lands the single joint-PTP
    # leg at pre6d_land = pre6d - extra*tool_x (front-clearance margin for
    # the direct drop); the S6 servo then merges the SAME scalar into its
    # align move (advance_tool_x_m) so the arm ends at the standard
    # pre6d + correction. 0.0 keeps every legacy pose byte-identical.
    pregrasp_land_extra_m: float = 0.0,
    # 2026-11-23 Phase-4 T4 (j1_aim_direct): when True AND the servo hook
    # aborts with Termination.TARGET_LOST (both RGB + 3D bump channels
    # lost), skip _attempt_close entirely and retreat to ready instead —
    # a blind push-in on a vanished target is never allowed.
    servo_retreat_on_target_lost: bool = False,
    # 20261124-04 T5: three independent gray switches — ALL default False
    # at merge (yaml reobserve.*, Muse #2). When True AND the C++ .so is
    # present: phase_sync -> the observe->pregrasp PTP runs
    # plan_phase_sync_ptp natively; blended_arc -> the post-grasp return
    # runs plan_blended_lift_return. Either degrades seamlessly to the
    # incumbent Python chain on any failure. The descend line-dev
    # override forwards to _attempt_close (None = strict 0.003 m).
    # pregrasp_land_advanced_fn reports whether the S6 servo PHYSICALLY
    # landed the +tool_x advance (ServoResult.land_adv_done) — with
    # direct_s6_advance=false it stays False and the push-in nominal is
    # sized from pre6d_land so S7 covers the full straight distance.
    direct_outbound_phase_sync: bool = False,
    direct_return_blended_arc: bool = False,
    direct_descend_line_dev_m: Optional[float] = None,
    pregrasp_land_advanced_fn: Optional[Callable[[], bool]] = None,
    # 2026-11-26: observe->pregrasp 独立速度/急动度倍率（默认 1.0 逐位不变，
    # 不影响后续 S6/S7/抬升/回位）。
    to_pregrasp_vel_scale: float = 1.0,
    to_pregrasp_jerk_scale: float = 1.0,
    # 2026-11-26: S7 关节空间推入独立速度/急动度倍率（默认 1.0 逐位不变）。
    side_descend_vel_scale: float = 1.0,
    side_descend_jerk_scale: float = 1.0,
    retarget_ctx: Optional[dict[str, Any]] = None,
    skip_return_ready: bool = False,
) -> bool:
    xg, yg, zg, rxg, ryg, rzg = grasp6d
    xp, yp, zp, rxp, ryp, rzp = pre6d
    _pre_mjv = _scale_limit(max_joint_vel, to_pregrasp_vel_scale)
    _pre_mjk = _scale_limit(max_joint_jerk, to_pregrasp_jerk_scale)

    def _ptp_table_z() -> Optional[float]:
        """Clearance-check table height for the joint PTP legs: the live
        S6 annulus measurement when the servo produced one this attempt,
        else the configured table_z_m."""
        if live_table_z_m_fn is not None:
            try:
                v = live_table_z_m_fn()
                if v is not None and math.isfinite(float(v)):
                    return float(v)
            except Exception:
                pass
        return None if table_z_m is None else float(table_z_m)

    # Optional execution-report sink (info.json "execution" field): seeded
    # here, filled at each exit. Read-only w.r.t. motion — never alters it.
    rep = exec_report
    if rep is not None:
        rep.update({
            "ok": False,
            "status": "started",
            "estop_triggered": False,
            "held_low": False,
            "tracking": None,
            "q_err_deg": None,
            "close_info": None,
            "post_grasp_lift_dz_m": None,
            "final_grasp6d": None,
            "final_pregrasp6d": None,
        })

    def _abort_gripper_not_open(*, at_grasp: bool = False) -> bool:
        """20261130-04 review fix: the async-open gate could not prove the
        jaw is open — never descend or close on an unconfirmed jaw. When
        still at pregrasp, _move_ready_g flies home directly; when C²
        retarget has already landed at the low grasp pose (at_grasp=True),
        first run the guarded lift/retreat arc (blended return or
        _retreat_to_ready) and refuse to park the jaw if still held low."""
        print("[Gripper] 放弃本把：开爪未确认到位——平顺回 Ready（不下探、不闭抓）")
        if at_grasp:
            retreat_ok = False
            if post_grasp_lift and direct_return_blended_arc:
                try:
                    if _move_ready_blended(
                        controller, grasp_driver, ready_cfg,
                        max_joint_vel=max_joint_vel, table_z_m=_ptp_table_z(),
                    ) is not None:
                        retreat_ok = True
                except EStopAbort:
                    raise
                except Exception as exc:
                    print(f"[Blended] 低位中止回位异常（{exc}）——回退退避链")
            if not retreat_ok:
                retreat_ok = bool(_retreat_to_ready(
                    controller, grasp_driver, ready_cfg,
                    (xg, yg, zg, rxg, ryg, rzg),
                    (xp, yp, zp, rxp, ryp, rzp),
                    None, pregrasp_offset_m, j1lead=j1lead,
                ))
            if not retreat_ok:
                if held_out is not None:
                    held_out.append(True)
                if rep is not None:
                    rep["held_low"] = True
                    rep["status"] = "gripper_open_failed"
                return False
        else:
            _trace_mark(grasp_driver, "return_ready")
            _move_ready_g(controller, grasp_driver, ready_cfg, j1lead,
                          max_joint_jerk=max_joint_jerk)
        try:
            grasp_driver.rest_gripper()
        except Exception as exc:
            print(f"[Gripper][WARN] rest_gripper 回位跳过：{exc}")
        if rep is not None:
            rep["status"] = "gripper_open_failed"
        return False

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
        if rep is not None:
            rep["status"] = "dry_run"
        return False

    # Phase-4 T3: the pregrasp MOVE target is pre6d_land when a landing
    # back-off was planned — the standard pre6d itself stays untouched so
    # the S6 advance and the S7 push-in keep their <=62 mm geometry.
    _land_extra = float(pregrasp_land_extra_m or 0.0)
    if _land_extra > 1e-6:
        _Rg_p = pose6d_to_mat4(0.0, 0.0, 0.0, rxp, ryp, rzp)
        xp_l = xp - float(_Rg_p[0, 0]) * _land_extra
        yp_l = yp - float(_Rg_p[1, 0]) * _land_extra
        zp_l = zp - float(_Rg_p[2, 0]) * _land_extra
        print(f"[Grasp] 直飞安全落点：沿 -tool_x 垫回 "
              f"{_land_extra * 1000:.1f} mm -> "
              f"({xp_l:+.3f},{yp_l:+.3f},{zp_l:+.3f})")
    else:
        xp_l, yp_l, zp_l = xp, yp, zp
    pre_move6d = (xp_l, yp_l, zp_l, rxp, ryp, rzp)

    print("[Grasp] Open gripper")
    # 20261130-04 T2: dispatch the open WITHOUT blocking — the ~0.68 s
    # ramp now rides inside the 1.35~1.52 s to_pregrasp leg instead of
    # freezing the arm for ~1.95 s. Two gates below still guarantee the
    # fingers are fully open before the servo measures finger_gap_px and
    # before _attempt_close descends/closes.
    _async_open_pending = _start_open_gripper(
        grasp_driver, jaw_open_m, async_open=True)

    print("[Grasp] Move to pregrasp")
    _trace_mark(grasp_driver, "to_pregrasp")

    nom = TO_PREGRASP_NOMINAL_S

    def _pre_dur() -> Optional[float]:
        """plan_safe_duration for the pregrasp leg from the CURRENT state —
        re-run after a successful J1-lead so the lead's J1 swing is not
        charged to the Cartesian leg's time budget. None mirrors the
        original IK-check failure branch. The nominal is
        to_pregrasp_nominal_s (legacy 2.0 s when to_pregrasp_lin_vel_m_s is
        null); without the IK check the nominal is the commanded duration,
        exceptions keep it."""
        nonlocal nom
        nom = TO_PREGRASP_NOMINAL_S
        if to_pregrasp_lin_vel_m_s is not None and grasp_driver is not None \
                and hasattr(grasp_driver, "get_tcp_pose"):
            try:
                nom = to_pregrasp_nominal_s(
                    tuple(float(v) for v in mat4_to_pose6d(
                        grasp_driver.get_tcp_pose())),
                    (xp_l, yp_l, zp_l, rxp, ryp, rzp), to_pregrasp_lin_vel_m_s)
            except Exception:
                nom = TO_PREGRASP_NOMINAL_S
        if not (hasattr(controller, "_model") and getattr(controller, "_running", False)):
            return nom
        try:
            q_seed = _read_arm_joint_positions(controller)
            ik_check = make_controller_ik_check(controller)
            T_start = grasp_driver.get_tcp_pose() if (grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose")) else pose6d_to_mat4(xp_l, yp_l, zp_l, rxp, ryp, rzp)
            T_goal = pose6d_to_mat4(xp_l, yp_l, zp_l, rxp, ryp, rzp)
            safe_dur, info = plan_safe_duration(ik_check, q_seed, T_start, T_goal, nominal_s=nom, max_joint_vel=_pre_mjv)
            if safe_dur is not None and info.get("extended"):
                print(f"[Motion] 预抓取移动延长 {info['nominal_duration_s']:.1f}→{info['duration_s']:.1f} s（{info['worst_joint_name']} 预测峰值 {info['max_joint_vel_nominal']:.2f}→{info['max_joint_vel_final']:.2f} rad/s）")
            return safe_dur
        except Exception:
            return nom

    dur_pre = _pre_dur()
    if dur_pre is None and not pregrasp_joint_ptp:
        print("[Grasp] Pregrasp safe duration IK check failed")
        if rep is not None:
            rep["status"] = "pregrasp_plan_failed"
        return False
    # J1-lead: pre-position J1 for the slow pregrasp segment (default off).
    # pregrasp_j1lead=False — the G flow already moved to the observe pose
    # this run (reobserve_record.moved_to_observe): its J1-lead aligned J1
    # at full reach, so a second single-axis lead to the nearby pregrasp
    # first swings the TCP sideways and pulls it back. J1 then rides the
    # Cartesian leg together with the wrist instead (dur_pre above already
    # prices the residual J1 into the segment duration).
    # --side (main.py forces pregrasp_j1lead=True): the lateral pregrasp
    # sits to the object's side — its J1 differs 8°–27° from the observe
    # pose, so the lead runs FIRST and the residual is already <2° when
    # the joint-space PTP below (or the Cartesian fallback) starts.
    if (j1lead or {}).get("enabled", False) and not pregrasp_j1lead:
        print("[J1-lead] 观察位已完成 J1 对准——预抓取跳过单轴预定位，"
              "J1 随笛卡尔段与手腕同步协调")
    # 2026-11-22 --side task book T5 (P5): under pregrasp_joint_ptp the
    # single-axis lead is redundant — the 6-axis min-jerk finishes the J1
    # swing synchronously, and the extra single-axis move + hard brake was
    # the measured pre-PTP jolt. On a PTP skip/failure the Cartesian
    # fallback below restores the incumbent lead ordering.
    if (j1lead or {}).get("enabled", False) and pregrasp_j1lead \
            and not pregrasp_joint_ptp:
        try:
            if _j1_lead(controller, grasp_driver,
                        pose6d_to_mat4(xp_l, yp_l, zp_l, rxp, ryp, rzp), j1lead,
                        max_joint_jerk=_pre_mjk):
                dur_re = _pre_dur()
                if dur_re is None:
                    # With the PTP leg enabled a failed Cartesian re-plan is
                    # not fatal — _pregrasp_ptp sizes its own duration; the
                    # Cartesian fallback below still refuses without a plan.
                    if not pregrasp_joint_ptp:
                        print("[Grasp] Pregrasp safe duration IK check failed")
                        if rep is not None:
                            rep["status"] = "pregrasp_plan_failed"
                        return False
                else:
                    dur_pre = dur_re
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[J1-lead] 预抓取预定位异常（{exc}）——走原 move_to_traj")
    # T1-C (2026-11-21 --side task book): non-top winners travel observe->
    # pregrasp in JOINT space. The Cartesian line is only ~10 cm but flips
    # the wrist ~110 deg (J4) through the Jacobian bottleneck — measured
    # reversals. Any PTP skip/failure falls back to the plain move_to_traj.
    _ptp_done = False
    _rt_diag: Optional[dict[str, Any]] = None
    _rt_hook = None
    if retarget_ctx is not None and pregrasp_joint_ptp:
        try:
            _rt_diag = dict(retarget_ctx.get("diag") or {})
            retarget_ctx["diag"] = _rt_diag
            rcfg = dict(retarget_ctx.get("config") or {})
            _cand_pre_dist = float(np.linalg.norm(
                np.array([xg - xp, yg - yp, zg - zp], dtype=np.float64)))
            _rt_pre_off = (_cand_pre_dist if _cand_pre_dist > 1e-4
                           else float(pregrasp_offset_m))
            _rt_hook = _make_c2_retarget_hook(
                controller, _j1lead_full_cfg(),
                seed_top_xyz=retarget_ctx.get("seed_top_xyz"),
                grasp6d=(xg, yg, zg, rxg, ryg, rzg),
                snapshot_fn=retarget_ctx.get("snapshot_fn"),
                retarget_cfg=rcfg,
                pregrasp_offset_m=_rt_pre_off,
                oneshot_side_insertion_m=float(retarget_ctx.get("oneshot_side_insertion_m", 0.0)),
                oneshot_z_down_limit_m=float(retarget_ctx.get("oneshot_z_down_limit_m", 0.02)),
                oneshot_z_up_limit_m=float(retarget_ctx.get("oneshot_z_up_limit_m", 0.02)),
                palm_drop_m=float(retarget_ctx.get("palm_drop_m", 0.0)),
                tip_drop_m=float(retarget_ctx.get("tip_drop_m", 0.0)),
                fingertip_clearance_m=float(retarget_ctx.get("fingertip_clearance_m", 0.005)),
                oneshot_live_table_clear_m=float(retarget_ctx.get("oneshot_live_table_clear_m", 0.005)),
                max_joint_vel=_scale_limit(max_joint_vel, side_descend_vel_scale),
                max_line_dev_m=direct_descend_line_dev_m,
                diag=_rt_diag,
                grasp_driver=grasp_driver,
                raw_pregrasp_xyz=(xp, yp, zp))
        except Exception as exc:
            _rt_diag = {"enabled": True, "triggered": False, "applied": False,
                        "reason": f"setup_error:{exc}"}
            retarget_ctx["diag"] = _rt_diag
            _rt_hook = None
    if pregrasp_joint_ptp and not _ptp_done:
        _trace_mark(grasp_driver, "to_pregrasp_ptp")
        try:
            _ptp_done = _pregrasp_ptp(
                controller, grasp_driver,
                pose6d_to_mat4(xp_l, yp_l, zp_l, rxp, ryp, rzp),
                nominal_s=nom, max_joint_vel=_pre_mjv,
                max_joint_jerk=_pre_mjk,
                table_z_m=_ptp_table_z(),
                phase_sync=direct_outbound_phase_sync,
                gen_update_hook=_rt_hook)
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[PTP] 预抓取关节段异常（{exc}）——走原 move_to_traj")
            _ptp_done = False
    if not _ptp_done:
        if (pregrasp_joint_ptp and pregrasp_j1lead
                and (j1lead or {}).get("enabled", False)):
            # PTP fallback: the single-axis lead was skipped above because
            # the joint leg owns the J1 swing — with the Cartesian leg back
            # in charge, restore the incumbent lead-then-move ordering and
            # re-price the residual J1 into dur_pre.
            try:
                if _j1_lead(controller, grasp_driver,
                            pose6d_to_mat4(xp_l, yp_l, zp_l, rxp, ryp, rzp), j1lead,
                            max_joint_jerk=_pre_mjk):
                    dur_re = _pre_dur()
                    if dur_re is not None:
                        dur_pre = dur_re
            except EStopAbort:
                raise
            except Exception as exc:
                print(f"[J1-lead] 预抓取预定位异常（{exc}）——走原 move_to_traj")
        if dur_pre is None:
            print("[Grasp] Pregrasp safe duration IK check failed")
            if rep is not None:
                rep["status"] = "pregrasp_plan_failed"
            return False
        if to_pregrasp_lin_vel_m_s is not None:
            print(f"[Motion] 预抓取段按 {to_pregrasp_lin_vel_m_s * 1000:.0f} mm/s 规划，"
                  f"nominal {nom:.2f} s（plan_safe_duration 兜底）")
        if not controller.move_to_traj(xp_l, yp_l, zp_l, rxp, ryp, rzp,
                                     duration=dur_pre):
            print("[Grasp] Pregrasp IK failed")
            if rep is not None:
                rep["status"] = "pregrasp_ik_failed"
            return False
        _wait_motion(controller, dur_pre)
    _retarget_applied = False
    if _rt_diag is not None:
        try:
            _st = getattr(controller, "_smooth_stream", None)
            _g2 = int(_rt_diag.get("gen2", -1))
            _retarget_applied = bool(
                _ptp_done and _g2 >= 0 and _st is not None
                and int(getattr(_st, "done_gen", -2)) == _g2)
        except Exception:
            _retarget_applied = False
        _rt_diag["applied"] = bool(_retarget_applied)
        if _retarget_applied:
            _rt_diag["reason"] = "applied"
            _trace_mark(grasp_driver, "c2_retarget_applied", gen2=_g2)
            print(f"[Retarget] C² 热切换直推到位: dy={_rt_diag.get('dy_mm', 0.0):+.1f}mm "
                  f"dz={_rt_diag.get('dz_mm', 0.0):+.1f}mm "
                  f"T1={_rt_diag.get('t1_s', 0.0):.2f}s+T2={_rt_diag.get('t2_s', 0.0):.2f}s（跳过 S6/S7）")
            try:
                xg, yg, zg, rxg, ryg, rzg = [float(v) for v in _rt_diag["grasp6d_new"]]
                xp, yp, zp, rxp, ryp, rzp = [float(v) for v in _rt_diag["pre6d_new"]]
            except Exception:
                pass
        elif _rt_diag.get("reason") == "armed":
            _rt_diag["reason"] = "swap_missed_fallback_s6"
        if rep is not None:
            rep["c2_retarget"] = dict(_rt_diag)

    # Settle window after the pregrasp leg: non-vertical approaches skip
    # the visual servo entirely, so without this dwell the descend starts
    # on top of the previous leg's residual swing (0 ms gap before). With
    # the servo mounted its own settle_time_s already covers this — do not
    # double-wait.
    if pregrasp_adjust_hook is None and pregrasp_settle_s > 0.0 and not _retarget_applied:
        # 2026-11-22-06 T3: measured stillness gate instead of the blind
        # fixed dwell (hook-mounted servo covers its own settle anyway).
        _wait_arm_still(
            grasp_driver, pregrasp_settle_s,
            max_wait_s=max(float(pregrasp_settle_s), 0.60))

    # 20261130-04 T2 gate: the async open must be complete BEFORE visual
    # servo (finger_gap_px) and BEFORE descend/close (also covers no-servo
    # and C² retarget branches — usually ~0 ms since the ramp rode inside
    # the to_pregrasp leg). A False verdict aborts safely to ready.
    if _async_open_pending:
        _async_open_pending = False
        if not _wait_gripper_open(grasp_driver, jaw_open_m=jaw_open_m):
            return _abort_gripper_not_open(at_grasp=bool(_retarget_applied))

    # G3 / wrist visual servo at the pregrasp pose.
    if pregrasp_adjust_hook is not None and not _retarget_applied:
        _trace_mark(grasp_driver, "visual_servo")
        try:
            # cmd_pre_xyz is the servo's move base — hand it the landed
            # pre6d so advance_tool_x_m ends on the standard pre6d.
            d = pregrasp_adjust_hook(
                xg,
                yg,
                zg=zg,
                pre6d=(xp_l, yp_l, zp_l, rxp, ryp, rzp),
                grasp6d=(xg, yg, zg, rxg, ryg, rzg),
                dz_tilt=dz_tilt,
            )
        except EStopAbort:
            raise
        except ServoAbort as exc:
            if servo_retreat_on_target_lost \
                    and getattr(exc, "reason", None) is Termination.TARGET_LOST:
                # Phase-4 T4: dual-channel target loss — never blind-push,
                # never close. The arm parked at pre6d_land: _move_ready_g
                # flies it home through the guarded joint legs.
                print("[Servo] 目标丢失（双通道）——放弃盲抓，平顺回 Ready")
                _trace_mark(grasp_driver, "return_ready")
                _move_ready_g(controller, grasp_driver, ready_cfg, j1lead,
                              max_joint_jerk=max_joint_jerk)
                grasp_driver.rest_gripper()
                if rep is not None:
                    rep["status"] = "servo_target_lost"
                return False
            print(f"[Grasp][ERROR] 伺服安全中止 ({exc.reason.value})，保持当前构型，不下降、不闭爪")
            if rep is not None:
                rep["status"] = "servo_abort"
            # 2026-11-23 Phase-4 T4 fix: a hardware-deactivation abort left
            # the arm frozen low mid-air but never flagged held_low — the
            # tail then remounted Free-J1 onto a hanging arm.
            if held_out is not None:
                held_out.append(True)
            return False
        except Exception as exc:
            print(f"[Grasp] pregrasp adjust failed: {exc}")
            d = None
        if d is not None:
            xg += d[0]
            yg += d[1]
            # --side S6: the joint-PTP descend starts from the arm's actual
            # (already reached) pregrasp — only the ENDPOINT moves. Shifting
            # pre6d would fabricate a phantom pose the arm never visits and
            # skew the descend distance estimate. EXCEPT when the servo
            # itself physically moved the pregrasp (pregrasp_moved_fn): then
            # the arm IS at the shifted pose and keeping grasp-pre identical
            # preserves the pure tool_x push-in vector (2026-11-22 --side S6
            # task book T4). Top/legacy (no descend PTP) keeps shifting
            # both poses unchanged.
            shift_pre = (not descend_joint_ptp) or bool(
                pregrasp_moved_fn is not None and pregrasp_moved_fn()
            )
            if shift_pre:
                xp += d[0]
                yp += d[1]
            dz_msg = ""
            if len(d) >= 3:
                zg += d[2]
                base_zg += d[2]
                if shift_pre:
                    zp += d[2]
                    base_zp += d[2]
                dz_msg = f" dz={d[2]*1000:+.1f}mm"
            print(f"[Grasp] pregrasp adjust applied: dx={d[0]*1000:+.1f}mm dy={d[1]*1000:+.1f}mm{dz_msg}")

    held = held_out if held_out is not None else []
    # 20261124-04 T5: the push-in nominal is sized from where the arm
    # ACTUALLY sits — with direct_s6_advance=false the S6 servo did a
    # pure 2D align (land_adv_done=False) and the arm still rests at
    # pre6d_land, so S7's straight push covers the full land_extra too.
    _push_pre6d = (xp, yp, zp, rxp, ryp, rzp)
    if pregrasp_land_advanced_fn is not None:
        try:
            if not bool(pregrasp_land_advanced_fn()):
                _push_pre6d = (xp_l, yp_l, zp_l, rxp, ryp, rzp)
        except Exception:
            pass
    attempt_res = _attempt_close(
        controller,
        grasp_driver,
        (xg, yg, zg, rxg, ryg, rzg),
        pre6d=_push_pre6d,
        ready_cfg=ready_cfg,
        pregrasp_offset_m=pregrasp_offset_m,
        stop_hook=stop_hook,
        pre_close_check=pre_close_check,
        wrap_informative=False,
        max_joint_vel=max_joint_vel,
        held_out=held,
        j1lead=j1lead,
        exec_report=rep,
        pre_close_photo=pre_close_photo,
        descend_lin_vel_m_s=descend_lin_vel_m_s,
        to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
        descend_min_duration_s=descend_min_duration_s,
        descend_ease_out_alpha=descend_ease_out_alpha,
        descend_settle_s=descend_settle_s,
        descend_joint_ptp=descend_joint_ptp,
        table_z_m=_ptp_table_z(),
        side_descend_lin_vel_m_s=side_descend_lin_vel_m_s,
        side_descend_min_duration_s=side_descend_min_duration_s,
        side_descend_settle_s=side_descend_settle_s,
        side_descend_vel_scale=side_descend_vel_scale,
        side_descend_jerk_scale=side_descend_jerk_scale,
        max_joint_jerk=max_joint_jerk,
        direct_descend_line_dev_m=direct_descend_line_dev_m,
        skip_descend=bool(_retarget_applied),
    )
    status = str(attempt_res["status"])
    if rep is not None:
        rep["status"] = status
        rep["ok"] = bool(attempt_res.get("ok")) and status == "holding"
        rep["final_grasp6d"] = [float(v) for v in (xg, yg, zg, rxg, ryg, rzg)]
        rep["final_pregrasp6d"] = [float(v) for v in (xp, yp, zp, rxp, ryp, rzp)]
    if status in ("stop_hook", "ik_failed"):
        return False

    if status in ("empty_grasp", "wrap_check_fail") and retry_runner is not None and stop_hook is None:
        ok_retry = bool(
            _call_with_optional(
                retry_runner,
                trigger=status,
                attempt1_grasp6d=(xg, yg, zg, rxg, ryg, rzg),
                attempt1_pre6d=(xp, yp, zp, rxp, ryp, rzp),
                attempt1_base_z=base_zg,
                attempt1_base_pre_z=base_zp,
                attempt1_dz_tilt=dz_tilt,
                attempt1_wrap_res=attempt_res.get("wrap_res"),
                held_out=held,
                exec_report=rep,
                pre_close_photo=pre_close_photo,
            )
        )
        if rep is not None:
            rep["ok"] = ok_retry
        return ok_retry

    if status == "wrap_check_fail":
        if not _retreat_to_ready(
            controller,
            grasp_driver,
            ready_cfg,
            (xg, yg, zg, rxg, ryg, rzg),
            (xp, yp, zp, rxp, ryp, rzp),
            None,
            pregrasp_offset_m,
            j1lead=j1lead,
        ):
            held.append(True)
        if rep is not None:
            rep["held_low"] = bool(held)
        return False

    if skip_return_ready and bool(attempt_res["ok"]) and not held:
        # 20261127-05 T2: Pick-and-Place direct carry — stay holding at the
        # grasp pose so place_flow can fly directly to T_pre_place via
        # planBlendedLiftReturn without an unnecessary stop at ready.
        if rep is not None:
            rep["holding_at_grasp"] = True
            rep["held_low"] = False
        return True

    if post_grasp_lift and direct_return_blended_arc:
        # 20261124-04 T5/T1-B: one native call replaces the 3-stop
        # lift -> halt -> fold -> halt -> J1 chain. Any failure returns
        # None and the incumbent block below runs byte-identical.
        # 20261130-04 T3: empty_grasp (ok=False) rides the same blended arc —
        # 与下方 if post_grasp_lift 分支对齐；skip_return_ready 的 ok 门禁
        # 严格不动（抓空绝不进放置链）。
        _blended_dz: Optional[float] = None
        try:
            _blended_dz = _move_ready_blended(
                controller, grasp_driver, ready_cfg,
                max_joint_vel=max_joint_vel, table_z_m=_ptp_table_z())
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[Blended] 异常（{exc}）——回退原链")
            _blended_dz = None
        if _blended_dz is not None:
            if rep is not None:
                rep["post_grasp_lift_dz_m"] = float(_blended_dz)
                rep["held_low"] = bool(held)
            return bool(attempt_res["ok"])

    if post_grasp_lift:
        # Non-top attitude (attitude_select family side/oblique): the held
        # block must clear the table BEFORE the diagonal return-ready leg.
        # Straight-up lift reuses _feasible_lift6d's magnitudes (max =
        # pregrasp_offset_m, min 0.02 m, step 0.01 m — same as the retry
        # retreat); infeasible -> keep the current configuration and do NOT
        # go home (held_out convention, B4).
        chk = _lift_ik_check(controller)
        lift6d = None
        if chk is not None and grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose"):
            cur6d = tuple(float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose()))
            lift6d = _feasible_lift6d(
                chk[0], chk[1], cur6d, pregrasp_offset_m,
                allow_pullback=True, pre6d=pre6d,
            )
        if lift6d is None:
            if not bool(attempt_res["ok"]):
                print("[Grasp][WARN] 空爪直上抬升不可行，改沿原路退回 pregrasp 并回 ready")
                ready_ok = _retreat_to_ready(
                    controller,
                    grasp_driver,
                    ready_cfg,
                    grasp6d,
                    pre6d,
                    pre6d,
                    pregrasp_offset_m,
                    j1lead=j1lead,
                )
                if not ready_ok:
                    held.append(True)
                if rep is not None:
                    rep["held_low"] = bool(held)
                return False
            print("[Grasp][WARN] 非竖直姿态抓后直上/微后撤抬升均不可行，保持当前构型不回 ready（可按 G 回 ready / U 松爪 / Q 退出归位）")
            held.append(True)
            if rep is not None:
                rep["held_low"] = True
            return bool(attempt_res["ok"])
        reobs_full = (((_j1lead_full_cfg().get("grasp_pipeline") or {})
                        .get("grasp") or {}).get("reobserve") or {})
        dh_mm = math.hypot(lift6d[0] - cur6d[0], lift6d[1] - cur6d[1]) * 1000.0
        if dh_mm <= 1.0 and bool(reobs_full.get("direct_return_sing_guard_enabled", False)):
            q_now_arr = np.asarray(chk[1], dtype=np.float64).reshape(-1)
            if q_now_arr.shape[0] >= 3 and np.any(np.abs(q_now_arr) > 1e-9):
                lift6d = _select_non_singular_lift6d(
                    chk[0], q_now_arr, cur6d, pregrasp_offset_m,
                    min_lift_m=float(reobs_full.get(
                        "direct_return_sing_min_lift_m", 0.035)),
                    max_j2_inc_deg=float(reobs_full.get(
                        "direct_return_max_lift_j2_inc_deg", 2.0)),
                    max_j3_inc_deg=float(reobs_full.get(
                        "direct_return_max_lift_j3_inc_deg", 15.0)),
                ) or lift6d
        dur_lift = 0.80
        try:
            q_now = _read_arm_joint_positions(controller)
            T_now = grasp_driver.get_tcp_pose()
            safe_dur, _info = plan_safe_duration(
                chk[0], q_now, T_now, pose6d_to_mat4(*lift6d),
                nominal_s=0.80, max_joint_vel=max_joint_vel)
            if safe_dur is not None:
                dur_lift = safe_dur
        except Exception:
            pass
        if dh_mm > 1.0:
            print(f"[Grasp] 抓后微后撤抬升 dh={dh_mm:.1f} mm dz={(lift6d[2] - cur6d[2]) * 1000:+.1f} mm")
        else:
            print(f"[Grasp] 抓后直上抬升 dz={(lift6d[2] - cur6d[2]) * 1000:+.1f} mm")
        _trace_mark(grasp_driver, "post_grasp_lift")
        if not controller.move_to_traj(*lift6d, duration=dur_lift):
            print("[Grasp][WARN] 抓后抬升移动失败，保持当前构型不回 ready（可按 G 回 ready / U 松爪 / Q 退出归位）")
            held.append(True)
            if rep is not None:
                rep["held_low"] = True
            return bool(attempt_res["ok"])
        _wait_motion(controller, dur_lift)
        if rep is not None:
            rep["post_grasp_lift_dz_m"] = float(lift6d[2] - cur6d[2])

    print("[Grasp] Return ready")
    _trace_mark(grasp_driver, "return_ready")
    _move_ready_g(controller, grasp_driver, ready_cfg, j1lead,
                  max_joint_jerk=max_joint_jerk)
    if rep is not None:
        rep["held_low"] = bool(held)
    return bool(attempt_res["ok"])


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
