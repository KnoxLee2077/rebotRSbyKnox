"""L4 J1 rotation, C++ retarget, pregrasp PTP & blended lift/return helpers (20261130-03 T8)."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional

import numpy as np

from drivers.robot.grasp_driver import GraspDriver
from reBotArm_control_py.controllers import RebotArmEndPose
from utils.base_frame_grasp import make_controller_ik_check
from utils.estop import EStopAbort
from utils.grasp_cfg import parse_j1lead_config
from utils.safe_exit import (
    _exit_clearance_planner,
    _feasible_lift6d,
    _home_leg_clearance,
    _lift_ik_check,
    _make_watchdog,
    _minjerk_traj,
    _move_ready,
    _run_path,
)
from utils.smooth_motion import _as_joint_vel_limits, plan_safe_duration_joint
from utils.transforms import mat4_to_pose6d, pose6d_to_mat4


def _gf():
    import importlib, sys
    return sys.modules.get('utils.grasp_flow') or sys.modules.get('grasp_flow') or importlib.import_module('utils.grasp_flow')



def rotate_j1_to_rad(
    controller: Any,
    grasp_driver: Any,
    q1_goal: float,
    cfg_j1lead: Optional[dict[str, Any]],
    max_joint_jerk: Optional[Any] = None,
    *,
    label: str = "[j1-lead]",
) -> bool:
    """Rotate J1 alone to ``q1_goal`` (rad) via a verified single-joint
    min-jerk leg — the motion tail of _j1_lead lifted out for the
    global-camera look-at relay (20261123-06 T2). Identical guards:
    enabled/params gate, _q_target start, min-delta skip, jerk floor,
    verify_traj, home-leg clearance, shared watchdog. Every failure returns
    False (caller falls back); EStopAbort still propagates."""
    ptag = label[:2].upper() + label[2:]
    skip_hint = "走原 move_to_traj" if label == "[j1-lead]" else "未转动"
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
        qa = np.asarray(controller._q_target[:n], dtype=np.float64).copy()  # commanded start
    except Exception:
        return False
    if qa.shape[0] < n:
        return False
    q1_now = float(qa[0])
    q1_goal = float(q1_goal)
    dq = q1_goal - q1_now
    if abs(dq) < math.radians(min_delta_deg):
        return False

    cfg = _gf()._j1lead_full_cfg()
    mcfg = ((((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
             .get("ik_candidates") or {}).get("motion") or {})
    max_vel = float(mcfg.get("max_joint_vel", 1.0))
    max_acc = float(mcfg.get("max_joint_acc", 4.0))
    max_step = math.radians(float(mcfg.get("max_joint_step_deg", 1.0)))

    j1_jerk_scale = jl.get("j1_jerk_scale")
    j1_acc_cap = jl.get("j1_acc_cap")
    eff_acc = min(max_acc, float(j1_acc_cap)) if j1_acc_cap is not None else max_acc

    qb = qa.copy()
    qb[0] = q1_goal
    adq = abs(dq)
    # min-jerk: peak vel = 1.875*dq/T, peak acc = 5.77*dq/T^2 — take the
    # longer of the two limits, then measure the real samples and bump T
    # until the J1 peak stays under j1_vel_rad_s.
    T = max(1.875 * adq / max(v_peak, 1e-6),
            math.sqrt(5.77 * adq / max(eff_acc, 1e-6)))
    # 2026-11-23 Phase-2 T2: global P75 jerk floor (None = legacy).
    T = _apply_jerk_floor(
        T, qa, qb, _gf()._scale_j1_jerk(max_joint_jerk, j1_jerk_scale), "j1-lead")
    Q = _minjerk_traj(qa, qb, T)
    for _ in range(8):
        vj = float(np.max(np.abs(np.diff(Q[:, 0])) / 0.01)) if len(Q) > 1 else 0.0
        if vj <= v_peak:
            break
        T *= (vj / v_peak) * 1.03 if vj > 0.0 else 1.5
        Q = _minjerk_traj(qa, qb, T)

    eff_max_vel = max(max_vel, v_peak * 1.05)
    eff_max_step = max(max_step, v_peak * 0.01 * 1.05)
    try:
        from utils.estop import verify_traj
        model = controller._model
        lo = np.asarray(model.lowerPositionLimit[:n], dtype=np.float64)
        hi = np.asarray(model.upperPositionLimit[:n], dtype=np.float64)
        ok, why, _stats = verify_traj(
            np.asarray(Q, dtype=np.float64), qa,
            max_step_rad=eff_max_step, max_vel=eff_max_vel, max_acc=max_acc,
            lo=lo, hi=hi)
    except Exception as exc:
        ok, why = False, f"verify_traj 异常 {exc}"
    if not ok:
        print(f"{ptag} 轨迹校验未过（{why}）——跳过，{skip_hint}")
        return False

    try:
        planner = _gf()._exit_clearance_planner(controller, cfg)
        if planner is None:
            print(f"{ptag} 间隙校验器不可用——跳过，{skip_hint}")
            return False
        clr = _gf()._home_leg_clearance(planner, qa, qb)
        if clr is not None:
            print(f"{ptag} 间隙校验未过（{clr}）——跳过，{skip_hint}")
            return False
    except Exception as exc:
        print(f"{ptag} 间隙校验异常（{exc}）——跳过，{skip_hint}")
        return False

    es = _gf()._estop_get()
    mon = ((cfg.get("estop") or {}).get("monitor") or {})
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stream = getattr(controller, "_smooth_stream", None)
    wd = _gf()._make_watchdog(controller, grasp_driver, es, track_err_rad,
                        track_hold_s, stream)
    stop_s = float((((cfg.get("robot") or {}).get("motion_smoothing") or {})
                    .get("stop_decel_s", 0.15)))
    try:
        reason = _gf()._run_path(controller, grasp_driver,
                           np.asarray(Q, dtype=np.float64), wd, stop_s, label)
    except EStopAbort:
        raise
    except Exception as exc:
        print(f"{ptag} 执行异常（{exc}）——{skip_hint}")
        return False
    if reason is not None:
        print(f"{ptag} 中止（{reason}）——{skip_hint}")
        return False
    print(f"{ptag} J1 {math.degrees(q1_now):+.1f}→{math.degrees(q1_goal):+.1f}° "
          f"({abs(math.degrees(dq)):.1f}° in {T:.2f}s)")
    return True


def _j1_aim_at_ready(
    controller: Any,
    grasp_driver: Any,
    q1_goal_rad: float,
    cfg_j1lead: Optional[dict[str, Any]],
    *,
    min_delta_deg: float = 8.0,
    settle_s: float = 0.12,
    max_joint_jerk: Optional[Any] = None,
) -> dict[str, Any]:
    """2026-11-23 Phase-4 T2 (j1_aim_direct Step 1): single-axis J1 turn at
    the safe ready height so the wrist camera faces the target head-on.

    J2..J6 stay frozen on the commanded start — the whole motion reuses
    rotate_j1_to_rad (qb = qa with only [0] rewritten -> min-jerk -> jerk
    floor -> verify_traj -> _home_leg_clearance -> watchdog -> _run_path)
    bit-for-bit, then the arm is measured-still through _wait_arm_still and
    the e-stop rest baseline re-marks on the NEW configuration.
    ``|dq| < min_delta_deg`` is a zero-motion deadband (no move, no resnap
    downstream). EStopAbort propagates; every other failure reports
    ``moved=False`` and lets the caller keep the unchanged chain."""
    q1_goal = float(q1_goal_rad)
    rec: dict[str, Any] = {
        "moved": False,
        "dq_deg": None,
        "q1_goal_deg": math.degrees(q1_goal),
        "reason": "unavailable",
    }
    n = int(getattr(controller, "_n", 6))
    try:
        qa = np.asarray(controller._q_target[:n], dtype=np.float64).copy()
    except Exception:
        return rec
    if qa.shape[0] < n:
        return rec
    dq = q1_goal - float(qa[0])
    rec["dq_deg"] = float(math.degrees(dq))
    if abs(dq) < math.radians(float(min_delta_deg)):
        rec["reason"] = "within_deadband"
        return rec
    jl = dict(cfg_j1lead or {})
    jl["enabled"] = True
    jl["min_delta_deg"] = float(min_delta_deg)
    jl["j1_vel_rad_s"] = float(jl.get("j1_vel_rad_s") or 0.65)
    _gf()._trace_mark(grasp_driver, "j1_aim")
    t0 = time.monotonic()
    ok = _gf().rotate_j1_to_rad(controller, grasp_driver, q1_goal, jl,
                          max_joint_jerk=max_joint_jerk, label="[j1-aim]")
    if not ok:
        rec["reason"] = "rotate_failed"
        return rec
    rec["moved"] = True
    rec["duration_s"] = float(time.monotonic() - t0)
    _gf()._wait_arm_still(grasp_driver, float(settle_s), max_wait_s=0.60)
    try:
        q_after = np.asarray(controller._q_target[:n], dtype=np.float64)
        rec["q1_after_deg"] = float(math.degrees(float(q_after[0])))
    except Exception:
        rec["q1_after_deg"] = rec["q1_goal_deg"]
    # The arm stands on the NEW J1 — re-baseline the e-stop rest pose so a
    # later freeze returns HERE, never to the pre-turn stale ready config.
    es = _gf()._estop_get()
    th = getattr(controller, "_send_thread", None)
    if es is not None and not (th is not None and th.is_alive()):
        try:
            es.mark_rest(controller._q_target)
        except Exception:
            pass
    return rec


def _apply_jerk_floor(dur: float, qa: np.ndarray, qb: np.ndarray,
                      max_joint_jerk: Optional[Any], label: str = "") -> float:
    """Shared jerk floor (extracted from _pregrasp_ptp 2026-11-22-06 T6,
    promoted to the whole chain 2026-11-23 Phase-2 T2): per-joint jerk cap
    (rad/s^3) that only ever LENGTHENS ``dur``. Quintic boundary jerk peak
    = 60*|dq|/T^3, so T >= (60*|dq|/j_cap)^(1/3). ``None`` returns ``dur``
    untouched — the explicit off switch every legacy caller relies on.
    Scalar expands to all joints; a length-n sequence reuses the same
    _as_joint_vel_limits validator as the velocity caps; unparseable
    values degrade to the original duration, never to a shorter one."""
    if max_joint_jerk is None:
        return float(dur)
    n = int(np.asarray(qb, dtype=np.float64).reshape(-1).shape[0])
    try:
        if isinstance(max_joint_jerk, (int, float, np.integer, np.floating)) \
                and not isinstance(max_joint_jerk, (bool, np.bool_)):
            j_caps = np.full(n, float(max_joint_jerk), dtype=np.float64)
        else:
            j_caps = _as_joint_vel_limits(max_joint_jerk, n)
        dq_abs = np.abs(np.asarray(qb, dtype=np.float64).reshape(-1)
                        - np.asarray(qa, dtype=np.float64).reshape(-1))
        t_jerk = float(np.max(
            (60.0 * dq_abs / np.maximum(j_caps, 1e-6)) ** (1.0 / 3.0)))
        if t_jerk > float(dur):
            print(f"[Motion] {label} 急动度下限抬升时长 "
                  f"{float(dur):.3f}→{t_jerk:.3f} s")
            return t_jerk
    except Exception as exc:
        print(f"[Motion] {label} 急动度下限解析异常（{exc}）——按原时长执行")
    return float(dur)


def _controller_cpp_planner_bundle(
    controller: Any,
    cfg: dict[str, Any],
    table_z_m: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """20261124-04 T5: lazily build + cache ONE ``IkPlannerCore`` and the
    table/finger geometry dict the native planners need, on the
    controller. Returns ``None`` when the C++ extension is unavailable,
    the clearance planner can't be built, or the table function is not
    affine (native ``checkPointsBatch`` takes a planar ``z=a*x+b*y+c``) —
    every caller then falls back to the incumbent Python path.

    ``table_z_m`` overrides the configured affine plane with a live
    measured height (the S6 annulus value), same rule as _pregrasp_ptp.
    """
    try:
        bun = getattr(controller, "_cpp_traj_bundle", None)
    except Exception:
        bun = None
    if bun is not None:
        if table_z_m is not None and math.isfinite(float(table_z_m)):
            return {**bun, "tz": (0.0, 0.0, float(table_z_m))}
        return bun
    try:
        from utils import cpp_backend
        if not cpp_backend.is_available():
            return None
        planner = _gf()._exit_clearance_planner(controller, cfg)
        if planner is None:
            return None
        tz_fn = getattr(planner, "table_z_fn", None)
        if table_z_m is not None and math.isfinite(float(table_z_m)):
            tz = (0.0, 0.0, float(table_z_m))
        elif tz_fn is None:
            tz = (0.0, 0.0, 0.0)
        else:
            c0 = float(tz_fn(0.0, 0.0))
            a = float(tz_fn(1.0, 0.0)) - c0
            b_ = float(tz_fn(0.0, 1.0)) - c0
            for x, y in ((0.3, -0.2), (-0.25, 0.4), (0.6, 0.6)):
                if abs(float(tz_fn(x, y)) - (a * x + b_ * y + c0)) > 1e-6:
                    return None   # nonlinear table -> keep the Python chain
            tz = (a, b_, c0)
        core = cpp_backend.build_planner(controller, math.radians(10.0))
        model = controller._model
        bun = {
            "core": core,
            "tz": tz,
            "finger_pts": np.asarray(planner.finger_local, dtype=np.float64),
            "housing_pts": np.asarray(planner.housing_local, dtype=np.float64),
            "body_frames": [nm for nm in ("link5", "link6")
                            if model.existFrame(nm)],
            "T_he": (None if getattr(planner, "T_he", None) is None
                     else np.asarray(planner.T_he, dtype=np.float64)),
            "finger_clearance_m": float(planner.lim.finger_clearance_m),
            "body_clearance_m": float(planner.lim.body_clearance_m),
        }
    except Exception:
        return None
    try:
        controller._cpp_traj_bundle = bun
    except Exception:
        pass
    return bun


def _cpp_traj_cfg(
    bundle: dict[str, Any],
    *,
    nominal_s: Optional[float] = None,
    pregrasp_offset_m: Optional[float] = None,
    max_vel: Any = 0.9,
    max_acc: float = 4.0,
    max_step_rad: float = 0.0174533,
    has_jerk_cap: bool = False,
    jerk_cap: Any = None,
    phase_sync: bool = False,
    max_line_dev_m: float = -1.0,
) -> dict[str, Any]:
    """Config dict for ``IkPlannerCore.plan_phase_sync_ptp`` /
    ``plan_blended_lift_return`` — thresholds mirror mcfg defaults so the
    native and Python planners gate on identical bounds (20261124-04 T5)."""
    n = 6
    caps = (np.asarray(max_vel, dtype=np.float64)[:n]
            if isinstance(max_vel, (list, tuple, np.ndarray))
            else np.full(n, float(max_vel)))
    cfg: dict[str, Any] = {
        "dt": 0.01,
        "max_vel": caps,
        "max_acc": float(max_acc),
        "max_step_rad": float(max_step_rad),
        "has_jerk_cap": bool(has_jerk_cap),
        "jerk_cap": (np.zeros(n) if jerk_cap is None
                     else np.asarray(jerk_cap, dtype=np.float64)[:n]),
        "phase_sync": bool(phase_sync),
        "v_escape": np.array([1.10, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "min_phase_deg": 5.0,
        "min_phase_dur_s": 0.55,
        "phase_acc_cap": 2.2,
        "short_min_dur_s": 0.45,
        "max_line_dev_m": float(max_line_dev_m),
        "check_clearance": True,
        "tz": bundle["tz"],
        "finger_pts": bundle["finger_pts"],
        "housing_pts": bundle["housing_pts"],
        "body_frames": bundle["body_frames"],
        "T_he": bundle["T_he"],
        "finger_clearance_m": bundle["finger_clearance_m"],
        "body_clearance_m": bundle["body_clearance_m"],
    }
    if nominal_s is not None:
        cfg["nominal_s"] = float(nominal_s)
    if pregrasp_offset_m is not None:
        cfg["pregrasp_offset_m"] = float(pregrasp_offset_m)
    return cfg


def compute_retarget_grasp_pose(
    *,
    fused_xyz_base: Any,
    seed_top_xyz: Any,
    grasp6d: tuple[float, ...],
    pregrasp_offset_m: float,
    oneshot_side_insertion_m: float,
    oneshot_z_down_limit_m: float,
    oneshot_z_up_limit_m: float,
    live_table_z_m: float,
    palm_drop_m: float,
    tip_drop_m: float,
    fingertip_clearance_m: float,
    oneshot_live_table_clear_m: float,
    retarget_max_corr_m: float = 0.030,
    retarget_lock_tool_x: bool = True,
    raw_pregrasp_xyz: Any = None,
    retarget_fwd_limit_m: float = 0.0,
    retarget_bwd_limit_m: Optional[float] = None,
) -> dict[str, Any]:
    """Shared continuous-retarget geometry correction (visual-servo parity).

    Returns a dict with ``ok``/``reason``; on success ``pre6d_new`` and
    ``grasp6d_new`` keep orientation unchanged, shift laterally along the
    horizontalized jaw axis, optionally apply bounded purely-horizontal forward
    correction along ``u_fwd``, preserve the pure tool_x push-in vector, and
    clamp height by the measured live-table hard floor.
    """
    try:
        fused = np.asarray(fused_xyz_base, dtype=np.float64).reshape(3)
        seed = np.asarray(seed_top_xyz, dtype=np.float64).reshape(3)
        xg, yg, zg, rxg, ryg, rzg = [float(v) for v in grasp6d]
        eff_pre_off = float(pregrasp_offset_m)
        if raw_pregrasp_xyz is not None:
            raw_p = np.asarray(raw_pregrasp_xyz, dtype=np.float64).reshape(3)
            dist_pre = float(np.linalg.norm(
                np.array([xg, yg, zg], dtype=np.float64) - raw_p))
            if dist_pre > 1e-4:
                eff_pre_off = dist_pre
        R = pose6d_to_mat4(xg, yg, zg, rxg, ryg, rzg)[:3, :3]
        tool_x = R[:, 0].copy()
        ty = R[:, 1]
        un = float(math.hypot(float(ty[0]), float(ty[1])))
        u_lat = (np.array([ty[0] / un, ty[1] / un, 0.0])
                 if un > 1e-9 else np.array([ty[0], ty[1], 0.0]))
        fn = float(math.hypot(float(tool_x[0]), float(tool_x[1])))
        u_fwd = (np.array([tool_x[0] / fn, tool_x[1] / fn, 0.0])
                 if fn > 1e-9 else np.zeros(3, dtype=np.float64))
        diff = fused - seed
        dy = float(np.dot(diff, u_lat))
        if abs(dy) > float(retarget_max_corr_m):
            return {"ok": False, "reason": "corr_over_limit", "dy_m": dy}
        fwd_lim = max(0.0, float(retarget_fwd_limit_m))
        bwd_lim = fwd_lim if retarget_bwd_limit_m is None else max(0.0, float(retarget_bwd_limit_m))
        dfwd_raw = float(np.dot(diff, u_fwd))
        if fwd_lim > 0.0 or bwd_lim > 0.0:
            dfwd = float(np.clip(dfwd_raw, -bwd_lim, +fwd_lim))
            dx = dfwd
            shift = u_lat * dy + u_fwd * dfwd
        else:
            dfwd = 0.0
            dx = 0.0 if retarget_lock_tool_x else float(np.dot(diff, tool_x))
            shift = u_lat * dy + (0.0 if retarget_lock_tool_x else tool_x * dx)
        z_want = float(fused[2]) - float(oneshot_side_insertion_m)
        dz_reg = float(np.clip(z_want - zg,
                               -float(oneshot_z_down_limit_m),
                               +float(oneshot_z_up_limit_m)))
        floor_z = float(live_table_z_m) + max(
            float(palm_drop_m) + float(oneshot_live_table_clear_m),
            float(tip_drop_m) + float(fingertip_clearance_m) + 0.002)
        zg_new = max(zg + dz_reg, floor_z)
        xyz_g = np.array([xg, yg, zg_new], dtype=np.float64) + shift
        xyz_g[2] = zg_new
        xyz_pre = xyz_g - eff_pre_off * tool_x
        g_new = tuple(float(v) for v in (*xyz_g, rxg, ryg, rzg))
        p_new = tuple(float(v) for v in (*xyz_pre, rxg, ryg, rzg))
        return {"ok": True, "reason": "", "pre6d_new": p_new,
                "grasp6d_new": g_new, "dy_m": dy, "dx_m": dx,
                "dfwd_m": dfwd, "dfwd_raw_m": dfwd_raw,
                "dz_m": float(zg_new - zg), "floor_z_m": floor_z,
                "pregrasp_offset_used_m": eff_pre_off}
    except Exception as exc:
        return {"ok": False, "reason": f"geometry_error:{exc}"}


def _make_c2_retarget_hook(
    controller: Any,
    cfg: dict[str, Any],
    *,
    seed_top_xyz: Any,
    grasp6d: tuple[float, ...],
    snapshot_fn: Callable[[], Any],
    retarget_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    oneshot_side_insertion_m: float,
    oneshot_z_down_limit_m: float,
    oneshot_z_up_limit_m: float,
    palm_drop_m: float,
    tip_drop_m: float,
    fingertip_clearance_m: float,
    oneshot_live_table_clear_m: float,
    max_joint_vel: Any,
    max_line_dev_m: Optional[float],
    diag: dict[str, Any],
    grasp_driver: Any = None,
    raw_pregrasp_xyz: Any = None,
) -> Callable[[Any, int], Optional[int]]:
    """Build the one-shot timed hot-swap hook used by the outbound PTP wait loop."""
    state: dict[str, Any] = {"tried": False, "gen2": None, "attempts": 0, "last_snap": None}

    def hook(stream: Any, active_gen: int) -> Optional[int]:
        if state["tried"]:
            return state["gen2"]
        diag.update({"enabled": True, "triggered": False, "applied": False,
                     "reason": "not_attempted"})
        try:
            now = time.perf_counter()
            rem = float(stream.end_time()) - now
            if rem < float(retarget_cfg.get("retarget_min_rem_s", 0.080)):
                state["tried"] = True
                diag["reason"] = "too_late"
                ls = state.get("last_snap")
                if ls is None:
                    diag["last_snap_reason"] = "no_snap"
                else:
                    diag["last_snap_reason"] = str(getattr(ls, "reject_reason", None) or "unconverged")
                    diag["last_n_used"] = int(getattr(ls, "n_used", 0))
                    diag["last_n_raw"] = int(getattr(ls, "n_raw", 0))
                    diag["last_z_min_m"] = float(getattr(ls, "z_cam_min_m", 0.0))
                    _std = getattr(ls, "std_xyz_m", None)
                    if _std is not None:
                        diag["last_std_mm"] = float(np.max(np.asarray(_std, dtype=np.float64))) * 1000.0
                return None
            if rem > float(retarget_cfg.get("retarget_max_rem_s", 0.350)):
                diag["reason"] = "waiting_near_window"
                return None
            snap = snapshot_fn()
            state["last_snap"] = snap
            if snap is None or not bool(getattr(snap, "converged", False)):
                diag["reason"] = "waiting_convergence"
                return None
            state["tried"] = True
            live_tz = getattr(snap, "live_table_z_m", None)
            if (bool(retarget_cfg.get("retarget_require_live_table_z", True))
                    and (live_tz is None or not math.isfinite(float(live_tz)))):
                diag["reason"] = "no_live_table_z"
                return None
            live_tz = 0.0 if live_tz is None else float(live_tz)
            geom = compute_retarget_grasp_pose(
                fused_xyz_base=snap.xyz_base,
                seed_top_xyz=seed_top_xyz,
                grasp6d=grasp6d,
                pregrasp_offset_m=pregrasp_offset_m,
                oneshot_side_insertion_m=oneshot_side_insertion_m,
                oneshot_z_down_limit_m=oneshot_z_down_limit_m,
                oneshot_z_up_limit_m=oneshot_z_up_limit_m,
                live_table_z_m=live_tz,
                palm_drop_m=palm_drop_m,
                tip_drop_m=tip_drop_m,
                fingertip_clearance_m=fingertip_clearance_m,
                oneshot_live_table_clear_m=oneshot_live_table_clear_m,
                retarget_max_corr_m=float(retarget_cfg.get("retarget_max_corr_m", 0.030)),
                retarget_lock_tool_x=bool(retarget_cfg.get("retarget_lock_tool_x", True)),
                raw_pregrasp_xyz=raw_pregrasp_xyz,
                retarget_fwd_limit_m=float(retarget_cfg.get("retarget_fwd_limit_m", 0.0)),
                retarget_bwd_limit_m=retarget_cfg.get("retarget_bwd_limit_m"))
            if not geom.get("ok"):
                diag["reason"] = str(geom.get("reason"))
                diag["dy_mm"] = float(geom.get("dy_m", 0.0)) * 1000.0
                return None
            diag["triggered"] = True
            t_swap = time.perf_counter() + float(retarget_cfg.get("retarget_lead_s", 0.030))
            st = stream.eval_state_at(t_swap)
            if st is None:
                diag["reason"] = "no_boundary_state"
                return None
            q0, v0, a0, gen1 = [np.asarray(x, dtype=np.float64) if i < 3 else int(x)
                                for i, x in enumerate(st)]
            if int(gen1) != int(active_gen):
                diag["reason"] = "gen_mismatch"
                return None
            # 2026-11-26: the frozen boundary A1(0)=a0 legally reads up to
            # hard_max_acc+0.05 while J4 is still on its outbound
            # deceleration peak — that peak passes in 1~2 ticks (~20-40
            # ms), so wait it out instead of latching a rejection on a
            # boundary no planner could ever satisfy. The tried latch
            # stays open; once rem <= 0.18 the swap goes ahead with the
            # boundary-tolerant seg1 caps as-is.
            if float(np.max(np.abs(a0))) > 3.75 and rem > 0.18:
                state["tried"] = False
                diag["reason"] = "waiting_a0_calm"
                return None
            bun = _gf()._controller_cpp_planner_bundle(controller, cfg, live_tz)
            if bun is None:
                diag["reason"] = "no_cpp_planner"
                return None
            pre6d_use = geom["pre6d_new"]
            grasp6d_use = geom["grasp6d_new"]
            if hasattr(bun["core"], "fk"):
                p0 = np.asarray(bun["core"].fk(q0), dtype=np.float64)[:3, 3]
                p_pre = np.asarray(pre6d_use[:3], dtype=np.float64)
                p_grasp = np.asarray(grasp6d_use[:3], dtype=np.float64)
                tool_x = pose6d_to_mat4(*grasp6d_use)[:3, 0]
                s_pre = float(np.dot(p_pre - p0, tool_x))
                s_grasp = float(np.dot(p_grasp - p0, tool_x))
                min_pre_ahead_m = float(retarget_cfg.get("retarget_min_pre_ahead_m", 0.012))
                min_push_rem_m = float(retarget_cfg.get("retarget_min_push_rem_m", 0.025))
                if s_pre < min_pre_ahead_m:
                    push_rem_m = s_grasp - min_pre_ahead_m
                    if push_rem_m < min_push_rem_m:
                        diag["reason"] = "pre_passed_too_close"
                        diag["s_pre_mm"] = s_pre * 1000.0
                        diag["push_rem_mm"] = push_rem_m * 1000.0
                        return None
                    p_pre_adj = p_pre + (min_pre_ahead_m - s_pre) * tool_x
                    pre6d_use = (
                        float(p_pre_adj[0]), float(p_pre_adj[1]), float(p_pre_adj[2]),
                        float(pre6d_use[3]), float(pre6d_use[4]), float(pre6d_use[5]),
                    )
            caps = (np.asarray(max_joint_vel, dtype=np.float64)[:6]
                    if isinstance(max_joint_vel, (list, tuple, np.ndarray))
                    else np.full(6, float(max_joint_vel)))
            # Match _pregrasp_ptp: allow scaled per-joint velocity caps (e.g.
            # J4-J6 1.875 rad/s under side_descend_vel_scale=1.25) instead of
            # false-rejecting at the 1.0 deg/10ms (=1.745 rad/s) step default.
            eff_max_step = max(0.0174533, float(np.max(caps)) * 0.01 * 1.05)
            ccfg = _cpp_traj_cfg(
                bun, max_vel=caps, max_acc=3.8, max_step_rad=eff_max_step,
                max_line_dev_m=(float(max_line_dev_m) if max_line_dev_m is not None else 0.004))
            # 2026-11-26: per-axis target caps — the hot swap used to kick
            # J1 at 2.7-3.4 rad/s^2 mid-flight; far-reach targets (>0.58 m
            # horizontal) get an even lower J1 cap, the rest stay at 3.8.
            _reach = math.hypot(float(grasp6d_use[0]), float(grasp6d_use[1]))
            _j1_acc = 1.2 if _reach > 0.58 else 1.5
            ccfg.update({
                "hard_max_acc": 4.0,
                "max_acc_vec": np.array(
                    [_j1_acc, 3.8, 3.8, 3.8, 3.8, 3.8], dtype=np.float64),
                "beta_pass": float(retarget_cfg.get("retarget_beta_pass", 0.75)),
                "t1_min_s": float(np.clip(rem, 0.14, 0.35)),
                "t2_min_s": float(retarget_cfg.get("retarget_t2_min_s", 0.55)),
                "stretch_iters": 12,
                "stretch_factor": 1.15,
            })
            t_plan0 = time.perf_counter()
            res = bun["core"].plan_c2_retarget(
                pose6d_to_mat4(*pre6d_use),
                pose6d_to_mat4(*grasp6d_use),
                q0, v0, a0, ccfg)
            diag["plan_ms"] = (time.perf_counter() - t_plan0) * 1000.0
            state["attempts"] += 1
            if not res.get("ok"):
                diag["reason"] = "plan_reject:" + str(res.get("reason"))
                diag["tries"] = int(state["attempts"])
                # 2026-11-26: a rejection is not terminal while the window
                # still has margin — up to 4 plan calls may retry on the
                # next tick; only the last failure or a tight rem latches.
                if (rem > float(retarget_cfg.get("retarget_min_rem_s", 0.080)) + 0.04
                        and int(state["attempts"]) < 4):
                    state["tried"] = False
                return None
            gen2 = int(stream.schedule_swap(
                np.asarray(res["Q"], dtype=np.float64),
                np.asarray(res["V"], dtype=np.float64),
                np.asarray(res["A"], dtype=np.float64),
                0.01, t_swap, int(gen1), 0.015))
            if gen2 < 0:
                diag["reason"] = "schedule_reject"
                return None
            state["gen2"] = int(gen2)
            _gf()._trace_mark(grasp_driver, "c2_retarget_armed", gen2=int(gen2))
            diag.update({
                "reason": "armed", "gen2": gen2, "tries": int(state["attempts"]),
                "lead_ms": float(retarget_cfg.get("retarget_lead_s", 0.030)) * 1000.0,
                "n_used": int(getattr(snap, "n_used", 0)),
                "z_min_m": float(getattr(snap, "z_cam_min_m", 0.0)),
                "dy_mm": float(geom.get("dy_m", 0.0)) * 1000.0,
                "dfwd_mm": float(geom.get("dfwd_m", 0.0)) * 1000.0,
                "dfwd_raw_mm": float(geom.get("dfwd_raw_m", 0.0)) * 1000.0,
                "dz_mm": float(geom.get("dz_m", 0.0)) * 1000.0,
                "live_table_z_m": live_tz,
                "t1_s": float(res.get("t1_s", 0.0)),
                "t2_s": float(res.get("t2_s", 0.0)),
                "beta_used": float(res.get("beta_used", ccfg["beta_pass"])),
                "pre6d_new": list(pre6d_use),
                "grasp6d_new": list(grasp6d_use),
            })
            return int(gen2)
        except Exception as exc:
            diag["reason"] = f"hook_error:{exc}"
            return None

    return hook


def _pregrasp_ptp(
    controller: Any,
    grasp_driver: Any,
    T_goal: np.ndarray,
    *,
    nominal_s: float,
    max_joint_vel: float | np.ndarray,
    label: str = "observe→pregrasp",
    max_line_dev_m: Optional[float] = None,
    table_z_m: Optional[float] = None,
    max_joint_jerk: Optional[Any] = None,
    phase_sync: bool = False,
    gen_update_hook: Optional[Callable[[Any, int], bool]] = None,
) -> bool:
    """observe -> pregrasp joint-space PTP leg (T1-C, --side lateral grasps).

    The lateral observe->pregrasp leg is only ~10 cm in TCP but flips the
    wrist ~110 deg (J4): the Cartesian CLIK drags the arm through the
    Jacobian bottleneck and forces joint reversals. A joint-space min-jerk
    interpolation is monotone by construction; its duration is re-estimated
    on uniform joint samples (plan_safe_duration_joint), where the 1.875
    peak factor is exact.

    Same discipline as _j1_lead: measured-joint IK seed, commanded start,
    verify_traj + table-clearance sweep + watchdog, then _run_path.
    False on any skip/failure — the caller runs the original move_to_traj
    unchanged (this leg never blocks or alters the Cartesian fallback).

    `label` is report-only (2026-11-21: the ready→observe joint leg reuses
    this helper verbatim — same guards, same PTP semantics).

    2026-11-22 --side task book T3: the IK goal is solved from the COMMANDED
    start ``qa`` first (pregrasp->grasp stays on the same branch), the
    measured seed is only the fallback. ``max_line_dev_m`` (None = off, all
    incumbent callers unchanged) FK-samples the generated joint segment and
    refuses the PTP when the TCP path deviates from the straight
    FK(qa)->FK(qb) line by more than the limit — a short push-in that would
    swing sideways falls back to the Cartesian leg instead of sweeping the
    block off the table.

    ``table_z_m`` (None = keep the planner's configured table plane)
    re-points the clearance check at a live-measured local table height:
    the --side S6 servo feeds its annulus-measured value here so the
    sweep test guards against the REAL table, not a stale estimate.

    ``max_joint_jerk`` (2026-11-22-06 T6, None = off — every incumbent
    caller unchanged): per-joint jerk cap (rad/s^3) that only ever
    LENGTHENS dur. The quintic boundary jerk peak is 60*|dq|/T^3, so
    T >= (60*|dq|/j_cap)^(1/3); a 0.45 s servo-align tweak on J1
    auto-stretches past the J1 0.52-0.59 s pendulum period instead of
    ringing it."""
    if not (hasattr(controller, "_model") and getattr(controller, "_running", False)):
        return False
    n = int(getattr(controller, "_n", 6))
    try:
        q_seed = _gf()._read_arm_joint_positions(controller)      # measured — fallback IK seed
        qa = np.asarray(controller._q_target[:n], dtype=np.float64).copy()  # commanded start
    except Exception:
        return False
    if q_seed.shape[0] < n or qa.shape[0] < n:
        return False
    try:
        ik_check = _gf().make_controller_ik_check(controller)
        qb = ik_check(np.asarray(T_goal, dtype=np.float64), qa)
        if qb is None:
            qb = ik_check(np.asarray(T_goal, dtype=np.float64), q_seed)
    except Exception:
        return False
    if qb is None:
        print(f"[PTP] {label} IK 无解——跳过，走原 move_to_traj")
        return False
    qb = np.asarray(qb, dtype=np.float64)[:n]

    cfg = _gf()._j1lead_full_cfg()
    mcfg = ((((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
             .get("ik_candidates") or {}).get("motion") or {})
    max_acc = float(mcfg.get("max_joint_acc", 4.0))
    max_step = math.radians(float(mcfg.get("max_joint_step_deg", 1.0)))
    caps = (_as_joint_vel_limits(max_joint_vel, n)
            if not isinstance(max_joint_vel, (int, float, np.integer, np.floating))
            else np.full(n, float(max_joint_vel)))
    # 2026-11-26: allow the per-joint velocity cap (e.g. J4 ~2.1 rad/s under
    # observe_vel_scale=1.40) instead of false-rejecting at 1.0 deg/10ms
    # (=1.745 rad/s) and falling back to slow j1_lead + Cartesian move.
    eff_max_step = max(max_step, float(np.max(caps)) * 0.01 * 1.05)

    pts = None
    Vc = Ac = None
    dur = dur_info = None
    if phase_sync:
        # 20261124-04 T5/T1-A: ONE native call does IK + phase-synced
        # quintics + FK line-dev + densify/checkPointsBatch + auto-fallback
        # — its (Q,V,A) streams straight into _run_path, no np.gradient.
        # The C++ core re-solves IK from the same qa/q_seed pair.
        try:
            bun = _gf()._controller_cpp_planner_bundle(controller, cfg, table_z_m)
        except Exception:
            bun = None
        if bun is not None:
            try:
                ccfg = _cpp_traj_cfg(
                    bun, nominal_s=nominal_s, max_vel=max_joint_vel,
                    max_acc=max_acc, max_step_rad=eff_max_step,
                    has_jerk_cap=max_joint_jerk is not None,
                    jerk_cap=max_joint_jerk, phase_sync=True,
                    max_line_dev_m=(float(max_line_dev_m)
                                    if max_line_dev_m is not None
                                    else -1.0))
                # 2026-11-26: far outbound reaches (>0.55 m horizontal)
                # soften J1's early phase-sync brake for THIS call only;
                # near moves and the default stay at 2.2 rad/s^2.
                _Tg = np.asarray(T_goal, dtype=np.float64)
                if math.hypot(float(_Tg[0, 3]), float(_Tg[1, 3])) > 0.55:
                    ccfg["phase_acc_cap"] = 1.6
                res = bun["core"].plan_phase_sync_ptp(
                    np.asarray(T_goal, dtype=np.float64), qa,
                    np.asarray(q_seed, dtype=np.float64)[:n], ccfg)
            except Exception as exc:
                res = {"ok": False, "reason": f"C++ 规划异常 {exc}"}
            if res.get("ok"):
                pts = np.asarray(res["Q"], dtype=np.float64)
                Vc = np.asarray(res["V"], dtype=np.float64)
                Ac = np.asarray(res["A"], dtype=np.float64)
                dur = float(res["duration_s"])
                print(f"[PTP] {label} C++ 原生规划 "
                      f"{'相移命中' if res.get('used_phase_sync') else '回退等时同步'}"
                      f"（{res.get('reason') or 'gate-ok'}）")
            else:
                print(f"[PTP] {label} C++ 原生规划失败（{res.get('reason')}）"
                      "——走原 Python 链")

    if pts is None:
        try:
            dur, dur_info = plan_safe_duration_joint(
                qa, qb, nominal_s=float(nominal_s),
                max_joint_vel=max_joint_vel, max_acc=max_acc)
        except Exception as exc:
            print(f"[PTP] 时长估算异常（{exc}）——跳过，走原 move_to_traj")
            return False

        if max_joint_jerk is not None:
            # 2026-11-22-06 T6 -> 2026-11-23 Phase-2 T2: jerk floor extracted
            # into the shared _apply_jerk_floor (lengthen-only, same quintic
            # boundary-jerk formula — None keeps dur byte-identical).
            dur = _apply_jerk_floor(dur, qa, qb, max_joint_jerk, label)

        try:
            planner = _gf()._exit_clearance_planner(controller, cfg)
            if planner is None:
                print("[PTP] 间隙校验器不可用——跳过，走原 move_to_traj")
                return False
            if table_z_m is not None and math.isfinite(float(table_z_m)):
                _tz = float(table_z_m)
                planner.table_z_fn = lambda _x, _y, _z=_tz: _z
            pts = planner.joint_segment(qa, qb, planner.lim.exec_joint_vel,
                                        planner.lim.exec_joint_acc, T_s=dur)
        except Exception as exc:
            print(f"[PTP] 轨迹生成异常（{exc}）——跳过，走原 move_to_traj")
            return False
    pts = np.asarray(pts, dtype=np.float64)

    if Vc is None and max_line_dev_m is not None:
        # 2026-11-22 --side task book T3: on the pregrasp->grasp push-in the
        # TCP must track the straight FK(qa)->FK(qb) line — a joint min-jerk
        # that bows sideways sweeps the block off the table. Uniformly
        # sample >=15 waypoints of pts through the real model FK and take
        # the max perpendicular distance to the segment; over the limit we
        # refuse the PTP and the caller keeps the Cartesian move_to_traj.
        try:
            import pinocchio as pin
            model, fid = controller._model, controller._end_frame_id
            # Local Data, NOT controller._data: the 500 Hz _loop_cb reads/
            # writes that same pinocchio.Data in compute_generalized_gravity
            # lock-free — sharing it here could corrupt a torque frame.
            # Offline fake models may lack createData -> fall back to the
            # controller's (single-threaded offline, no race).
            data = (model.createData() if hasattr(model, "createData")
                    else controller._data)

            def _fk_pos(qq):
                q_model = np.zeros(model.nq)
                q_model[:n] = np.asarray(qq, dtype=np.float64)[:n]
                pin.framesForwardKinematics(model, data, q_model)
                return np.asarray(data.oMf[fid].translation,
                                  dtype=np.float64).copy()

            pa, pb = _fk_pos(qa), _fk_pos(qb)
            ab = pb - pa
            ab2 = float(ab @ ab)
            idx = np.linspace(0, len(pts) - 1,
                              max(15, int(len(pts)))).round().astype(int)
            dev_m = 0.0
            for i in idx:
                p = _fk_pos(pts[int(i)])
                if ab2 > 0.0:
                    t = float(np.clip((p - pa) @ ab / ab2, 0.0, 1.0))
                    d = float(np.linalg.norm(p - (pa + t * ab)))
                else:
                    d = float(np.linalg.norm(p - pa))
                dev_m = max(dev_m, d)
            if dev_m > float(max_line_dev_m):
                print(f"[PTP] {label} 直线偏差 {dev_m*1000:.1f}mm 超限——走原 move_to_traj")
                return False
        except Exception as exc:
            print(f"[PTP] 直线偏差检查异常（{exc}）——跳过，走原 move_to_traj")
            return False

    # Per-joint peak check against the real caps (scalar verify below uses
    # their max): duration was sized so no joint exceeds its own cap.
    if Vc is None:
        try:
            peaks = (np.max(np.abs(np.diff(pts, axis=0)) / 0.01, axis=0)
                     if len(pts) > 1 else np.zeros(n))
            over = peaks - caps
            if float(np.max(over)) > 1e-6:
                j = int(np.argmax(over))
                print(f"[PTP] J{j + 1} 峰速 {peaks[j]:.2f} rad/s 超上限 "
                      f"{caps[j]:.2f}——走原 move_to_traj")
                return False
        except Exception as exc:
            print(f"[PTP] 峰速检查异常（{exc}）——跳过，走原 move_to_traj")
            return False

        try:
            from utils.estop import verify_traj
            model = controller._model
            lo = np.asarray(model.lowerPositionLimit[:n], dtype=np.float64)
            hi = np.asarray(model.upperPositionLimit[:n], dtype=np.float64)
            ok, why, _st = verify_traj(
                pts, qa,
                max_step_rad=eff_max_step, max_vel=float(np.max(caps)),
                max_acc=max_acc, lo=lo, hi=hi)
        except Exception as exc:
            ok, why = False, f"verify_traj 异常 {exc}"
        if not ok:
            print(f"[PTP] 轨迹校验未过（{why}）——跳过，走原 move_to_traj")
            return False

        try:
            clr = _gf()._home_leg_clearance(planner, qa, qb)
            if clr is not None:
                print(f"[PTP] 间隙校验未过（{clr}）——跳过，走原 move_to_traj")
                return False
        except Exception as exc:
            print(f"[PTP] 间隙校验异常（{exc}）——跳过，走原 move_to_traj")
            return False

    es = _gf()._estop_get()
    mon = ((cfg.get("estop") or {}).get("monitor") or {})
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stream = getattr(controller, "_smooth_stream", None)
    wd = _gf()._make_watchdog(controller, grasp_driver, es, track_err_rad,
                        track_hold_s, stream)
    stop_s = float((((cfg.get("robot") or {}).get("motion_smoothing") or {})
                    .get("stop_decel_s", 0.15)))
    try:
        reason = _gf()._run_path(controller, grasp_driver, pts, wd, stop_s,
                           f"[PTP] {label}", V=Vc, A=Ac,
                           gen_update_hook=gen_update_hook)
    except EStopAbort:
        raise
    except Exception as exc:
        print(f"[PTP] 执行异常（{exc}）——走原 move_to_traj")
        return False
    if reason is not None:
        print(f"[PTP] 中止（{reason}）——走原 move_to_traj")
        return False
    print(f"[PTP] {label} 关节段完成 {dur:.2f} s"
          + (f"（{dur_info.get('worst_joint_name')} 预测峰值 "
             f"{dur_info.get('max_joint_vel_final', 0.0):.2f} rad/s）"
             if dur_info else ""))
    return True


def _blended_lift_to_pose(
    controller: Any,
    grasp_driver: Any,
    T_goal: np.ndarray,
    *,
    max_joint_vel: Any = 0.9,
    table_z_m: Optional[float] = None,
    vel_scale: Optional[float] = None,
    pregrasp_offset_m: Optional[float] = None,
    min_lift_m: Optional[float] = None,
    t_lift_min_s: Optional[float] = None,
    fold_start_frac: Optional[float] = None,
    q_seed_fallback: Optional[np.ndarray] = None,
    trace_tag: str = "return_blended_arc",
    log_prefix: str = "[Blended] 回程三合一",
) -> Optional[float]:
    """Native C++ ``plan_blended_lift_return`` to an arbitrary 4x4 target pose.

    Locks J1 through a pure-vertical lift (>=55..85 mm), then folds the arm
    and blends J1 overhead into ``T_goal`` with zero dwell. Returns actual
    lift dz on success, or ``None`` on any failure/gate rejection so the
    caller can fall back cleanly.
    """
    if not (hasattr(controller, "_model") and getattr(controller, "_running", False)):
        return None
    n = int(getattr(controller, "_n", 6))
    cfg = _gf()._j1lead_full_cfg()
    try:
        bun = _gf()._controller_cpp_planner_bundle(controller, cfg, table_z_m)
    except Exception:
        bun = None
    if bun is None:
        return None
    try:
        qa = np.asarray(controller._q_target[:n], dtype=np.float64).copy()
        if q_seed_fallback is not None:
            q_seed = np.asarray(q_seed_fallback, dtype=np.float64)[:n]
        else:
            q_seed = np.asarray(_gf()._read_arm_joint_positions(controller),
                                dtype=np.float64)[:n]
        if q_seed.shape[0] < n:
            q_seed = qa
        gcfg = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
        mcfg = ((gcfg.get("ik_candidates") or {}).get("motion") or {})
        reobs = (gcfg.get("reobserve") or {})
        ret_scale = (
            float(vel_scale)
            if vel_scale is not None
            else float(reobs.get("direct_return_vel_scale") or 1.0)
        )
        base_caps = (_as_joint_vel_limits(max_joint_vel, n)
                     if not isinstance(max_joint_vel, (int, float, np.integer, np.floating))
                     else np.full(n, float(max_joint_vel)))
        scaled_caps = base_caps * ret_scale
        max_step = math.radians(float(mcfg.get("max_joint_step_deg", 1.0)))
        eff_max_step = max(max_step, float(np.max(scaled_caps)) * 0.01 * 1.05)
        pre_off = (
            float(pregrasp_offset_m)
            if pregrasp_offset_m is not None
            else float(gcfg.get("pregrasp_offset_m", 0.062))
        )
        lcfg = _cpp_traj_cfg(
            bun,
            pregrasp_offset_m=pre_off,
            max_vel=scaled_caps,
            max_acc=float(mcfg.get("max_joint_acc", 4.0)),
            max_step_rad=eff_max_step)
        if min_lift_m is None and bool(
                reobs.get("direct_return_sing_guard_enabled", False)):
            lcfg["max_lift_j2_inc_deg"] = float(
                reobs.get("direct_return_max_lift_j2_inc_deg", 2.0))
            lcfg["max_lift_j3_inc_deg"] = float(
                reobs.get("direct_return_max_lift_j3_inc_deg", 15.0))
            lcfg["sing_min_lift_m"] = float(
                reobs.get("direct_return_sing_min_lift_m", 0.035))
        if min_lift_m is not None:
            lcfg["min_lift_m"] = float(min_lift_m)
        if fold_start_frac is not None:
            lcfg["fold_start_frac"] = float(fold_start_frac)
        eff_lift_min = (
            t_lift_min_s
            if t_lift_min_s is not None
            else reobs.get("direct_return_lift_min_s")
        )
        if eff_lift_min is not None:
            lcfg["t_lift_min_s"] = float(eff_lift_min)
        res = bun["core"].plan_blended_lift_return(
            np.asarray(T_goal, dtype=np.float64), qa, q_seed, lcfg)
    except Exception as exc:
        print(f"{log_prefix} C++ 规划异常（{exc}）——回退原链")
        return None
    if not res.get("ok"):
        print(f"{log_prefix} C++ 规划失败（{res.get('reason')}）——回退原链")
        return None
    es = _gf()._estop_get()
    mon = ((cfg.get("estop") or {}).get("monitor") or {})
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stream = getattr(controller, "_smooth_stream", None)
    wd = _gf()._make_watchdog(controller, grasp_driver, es, track_err_rad,
                        track_hold_s, stream)
    stop_s = float((((cfg.get("robot") or {}).get("motion_smoothing") or {})
                    .get("stop_decel_s", 0.15)))
    _gf()._trace_mark(grasp_driver, trace_tag)
    try:
        reason = _gf()._run_path(
            controller, grasp_driver,
            np.asarray(res["Q"], dtype=np.float64), wd, stop_s,
            log_prefix,
            V=np.asarray(res["V"], dtype=np.float64),
            A=np.asarray(res["A"], dtype=np.float64))
    except EStopAbort:
        raise
    except Exception as exc:
        print(f"{log_prefix} 执行异常（{exc}）——回退原链")
        return None
    if reason is not None:
        print(f"{log_prefix} 中止（{reason}）——回退原链")
        return None
    if es is not None:
        try:
            es.mark_rest(np.asarray(controller._q_target[:n],
                                    dtype=np.float64))
        except Exception:
            pass
    _dz = float(res.get("dz_lift_m", 0.0))
    print(f"{log_prefix} 垂直起拔 {_dz * 1000.0:.0f} mm "
          f"+ 融合轨迹 {float(res.get('duration_s', 0.0)):.2f} s 完成")
    return _dz


def _move_ready_blended(
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    *,
    max_joint_vel: Any = 0.9,
    table_z_m: Optional[float] = None,
) -> Optional[float]:
    """20261124-04 T5/T1-B: one native ``plan_blended_lift_return`` call to ready."""
    from utils.transforms import pose6d_to_mat4
    T_ready = pose6d_to_mat4(
        float(ready_cfg.get("x", 0.25)), float(ready_cfg.get("y", 0.0)),
        float(ready_cfg.get("z", 0.35)), float(ready_cfg.get("roll", 0.0)),
        float(ready_cfg.get("pitch", 1.2)), float(ready_cfg.get("yaw", 0.0)))
    return _blended_lift_to_pose(
        controller, grasp_driver, T_ready,
        max_joint_vel=max_joint_vel, table_z_m=table_z_m,
        trace_tag="return_blended_arc", log_prefix="[Blended] 回程三合一",
    )


def _select_non_singular_lift6d(
    ik_check: Any,
    q_now: np.ndarray,
    cur6d: tuple[float, ...],
    max_lift_m: float,
    *,
    min_lift_m: float,
    max_j2_inc_deg: float,
    max_j3_inc_deg: float,
    step_m: float = 0.01,
) -> Optional[tuple[float, ...]]:
    """Pick the highest straight-up lift whose J2/J3 excursion stays outside
    the far-reach elbow-slump band. The original feasible lift is the final
    fallback — never report infeasible merely because every height slumps."""
    q_now = np.asarray(q_now, dtype=np.float64).reshape(-1)
    lift6d = _gf()._feasible_lift6d(ik_check, q_now, cur6d, max_lift_m)
    if lift6d is None:
        return None

    def _q_lift(pose6d: tuple[float, ...]) -> Optional[np.ndarray]:
        q = ik_check(pose6d_to_mat4(*pose6d), q_now)
        if q is None:
            return None
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        return q_arr if q_arr.shape[0] >= 3 else None

    def _sing_ok(q_lift: np.ndarray) -> bool:
        d_j2 = math.degrees(float(q_lift[1] - q_now[1]))
        d_j3 = math.degrees(float(q_lift[2] - q_now[2]))
        return ((max_j2_inc_deg <= 0.0 or d_j2 <= max_j2_inc_deg)
                and (max_j3_inc_deg <= 0.0 or d_j3 <= max_j3_inc_deg))

    q0 = _q_lift(lift6d)
    if q0 is not None and _sing_ok(q0):
        return lift6d
    probes: list[float] = []
    dz = float(max_lift_m) - float(step_m)
    while dz >= float(min_lift_m) - 1e-9:
        probes.append(round(dz, 6))
        dz -= float(step_m)
    if (float(min_lift_m) < float(max_lift_m) - 1e-9
            and (not probes or abs(probes[-1] - float(min_lift_m)) > 1e-9)):
        probes.append(round(float(min_lift_m), 6))
    for probe_dz in probes:
        cand = (cur6d[0], cur6d[1], cur6d[2] + probe_dz,
                cur6d[3], cur6d[4], cur6d[5])
        q_c = _q_lift(cand)
        if q_c is not None and _sing_ok(q_c):
            return cand
    return lift6d




def _move_ready_staged(controller: Any, grasp_driver: Any,
                       ready_cfg: dict[str, Any], jl: dict[str, Any],
                       max_joint_jerk: Optional[Any] = None) -> bool:
    """The two-leg joint-space return behind _move_ready_g. Returns True
    only when both legs verified AND ran to completion; False on any
    skip/failure — the caller then runs the original Cartesian _move_ready."""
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
        q_seed = _gf()._read_arm_joint_positions(controller)      # measured seed
        qa = np.asarray(controller._q_target[:n], dtype=np.float64).copy()
    except Exception:
        return False
    if q_seed.shape[0] < n or qa.shape[0] < n:
        return False
    T_goal = pose6d_to_mat4(
        float(ready_cfg.get("x", 0.25)), float(ready_cfg.get("y", 0.0)),
        float(ready_cfg.get("z", 0.35)), float(ready_cfg.get("roll", 0.0)),
        float(ready_cfg.get("pitch", 1.2)), float(ready_cfg.get("yaw", 0.0)))
    try:
        ik_check = _gf().make_controller_ik_check(controller)
        q_goal = ik_check(np.asarray(T_goal, dtype=np.float64), q_seed)
    except Exception:
        return False
    if q_goal is None:
        return False
    q_ready = np.asarray(q_goal, dtype=np.float64)[:n]
    dq1 = float(q_ready[0] - qa[0])
    small_j1 = abs(dq1) < math.radians(min_delta_deg)
    adq_all = float(np.max(np.abs(q_ready - qa)))
    if small_j1:
        if not bool(jl.get("joint_fold_when_small_j1", False)):
            return False
        if adq_all <= 1e-6:
            return False

    cfg = _gf()._j1lead_full_cfg()
    mcfg = ((((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
             .get("ik_candidates") or {}).get("motion") or {})
    max_vel = float(mcfg.get("max_joint_vel", 1.0))
    max_acc = float(mcfg.get("max_joint_acc", 4.0))
    max_step = math.radians(float(mcfg.get("max_joint_step_deg", 1.0)))

    try:
        from utils.estop import verify_traj
        model = controller._model
        lo = np.asarray(model.lowerPositionLimit[:n], dtype=np.float64)
        hi = np.asarray(model.upperPositionLimit[:n], dtype=np.float64)
    except Exception:
        return False

    try:
        planner = _gf()._exit_clearance_planner(controller, cfg)
    except Exception:
        planner = None
    if planner is None:
        print("[J1-lead] 间隙校验器不可用——跳过两段式回位，走原回位")
        return False

    es = _gf()._estop_get()
    mon = ((cfg.get("estop") or {}).get("monitor") or {})
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stream = getattr(controller, "_smooth_stream", None)
    wd = _gf()._make_watchdog(controller, grasp_driver, es, track_err_rad,
                        track_hold_s, stream)
    stop_s = float((((cfg.get("robot") or {}).get("motion_smoothing") or {})
                    .get("stop_decel_s", 0.15)))

    def _checked_leg(q_from: np.ndarray, q_to: np.ndarray, dur: float,
                     label: str, *, leg_max_vel: Optional[float] = None,
                     leg_max_step: Optional[float] = None) -> Optional[str]:
        """verify_traj + clearance on one leg -> failure string or None.
        Trajectory generation lives in the caller; a leg with duration ~0
        (already at the target) skips silently."""
        Q = _minjerk_traj(q_from, q_to, dur)
        try:
            ok, why, _stats = verify_traj(
                np.asarray(Q, dtype=np.float64), np.asarray(q_from, dtype=np.float64),
                max_step_rad=(max_step if leg_max_step is None else leg_max_step),
                max_vel=(max_vel if leg_max_vel is None else leg_max_vel),
                max_acc=max_acc, lo=lo, hi=hi)
        except Exception as exc:
            return f"verify_traj 异常 {exc}"
        if not ok:
            return f"verify_traj 未过（{why}）"
        try:
            clr = _gf()._home_leg_clearance(planner, q_from, q_to)
        except Exception as exc:
            return f"间隙校验异常 {exc}"
        if clr is not None:
            return f"间隙校验未过（{clr}）"
        return _gf()._run_path(controller, grasp_driver,
                         np.asarray(Q, dtype=np.float64), wd, stop_s, label)

    def _run_fold_leg(q_from: np.ndarray, q_to: np.ndarray, adq: float,
                      label: str, fail_prefix: str) -> Optional[bool]:
        fold_scale = jl.get("fold_vel_scale")
        fold_vel = max_vel * float(fold_scale) if fold_scale is not None else max_vel
        t_leg = max(1.875 * adq / max(fold_vel, 1e-6),
                    math.sqrt(5.77 * adq / max(max_acc, 1e-6)))
        # 2026-11-23 Phase-2 T2: ready-fold gets the same global jerk floor
        # (measured 133 deg/s^2 on J2 pre-fix); lengthen-only, never cuts.
        fold_jerk = max_joint_jerk
        if fold_scale is not None and max_joint_jerk is not None:
            if isinstance(max_joint_jerk, (int, float, np.integer, np.floating)) \
                    and not isinstance(max_joint_jerk, (bool, np.bool_)):
                fold_jerk = float(max_joint_jerk) * 3.5
            else:
                fold_jerk = np.asarray(max_joint_jerk, dtype=np.float64) * 3.5
        t_leg = _apply_jerk_floor(
            t_leg, q_from, q_to, fold_jerk, label.strip("[]"))
        fail_reason = _checked_leg(
            q_from, q_to, t_leg, label,
            leg_max_vel=(max(max_vel, fold_vel * 1.05)
                         if fold_scale is not None else None),
            leg_max_step=(max(max_step, fold_vel * 0.01 * 1.05)
                          if fold_scale is not None else None))
        if fail_reason is not None:
            print(f"[J1-lead] {fail_prefix} {fail_reason}——走原回位")
            return False
        return None

    def _mark_rest_pose() -> None:
        th = getattr(controller, "_send_thread", None)
        if es is not None and not (th is not None and th.is_alive()):
            es.mark_rest(controller._q_target)  # rest = ready pose, same as safe_exit

    if small_j1:
        if _run_fold_leg(
            qa, q_ready, adq_all, "[ready-direct-joint]", "小ΔJ1直回段"
        ) is False:
            return False
        _mark_rest_pose()
        print(
            f"[J1-lead] 小ΔJ1单段关节快回完成：|ΔJ1|={math.degrees(abs(dq1)):.1f}°"
            f"<{min_delta_deg:.1f}°，max|Δq|={math.degrees(adq_all):.1f}°")
        return True

    # Leg 1: J1 held at qa[0], J2..J6 fold to q_ready[1:] — reach and
    # overturning stiction come down BEFORE J1 swings.
    qb_fold = qa.copy()
    qb_fold[1:] = q_ready[1:]
    adq_fold = float(np.max(np.abs(qb_fold[1:] - qa[1:])))
    if adq_fold > 1e-6:
        if _run_fold_leg(
            qa, qb_fold, adq_fold, "[ready-fold]", "收臂段"
        ) is False:
            return False
    else:
        qb_fold = qa.copy()

    # Leg 2: J1 alone to q_ready[0] at j1_vel_rad_s — same speed cap as
    # _j1_lead (min-jerk peak = 1.875*dq/T, bump T until it fits).
    j1_jerk_scale = jl.get("j1_jerk_scale")
    j1_acc_cap = jl.get("j1_acc_cap")
    eff_j1_acc = min(max_acc, float(j1_acc_cap)) if j1_acc_cap is not None else max_acc
    qb_home = qb_fold.copy()
    qb_home[0] = q_ready[0]
    adq1 = abs(float(qb_home[0] - qb_fold[0]))
    T2 = max(1.875 * adq1 / max(v_peak, 1e-6),
             math.sqrt(5.77 * adq1 / max(eff_j1_acc, 1e-6)))
    # 2026-11-23 Phase-2 T2: ready-j1 — the measured 228.3 deg/s^2 leg.
    T2 = _apply_jerk_floor(
        T2, qb_fold, qb_home, _gf()._scale_j1_jerk(max_joint_jerk, j1_jerk_scale), "ready-j1")
    for _ in range(8):
        Q2 = _minjerk_traj(qb_fold, qb_home, T2)
        vj = float(np.max(np.abs(np.diff(Q2[:, 0])) / 0.01)) if len(Q2) > 1 else 0.0
        if vj <= v_peak:
            break
        T2 *= (vj / v_peak) * 1.03 if vj > 0.0 else 1.5
    reason = _checked_leg(
        qb_fold, qb_home, T2, "[ready-j1]",
        leg_max_vel=max(max_vel, v_peak * 1.05),
        leg_max_step=max(max_step, v_peak * 0.01 * 1.05))
    if reason is not None:
        print(f"[J1-lead] J1 回转段 {reason}——走原回位")
        return False

    _mark_rest_pose()
    print(f"[J1-lead] 两段式回位完成：先收 J2..J6，再 J1 "
          f"{math.degrees(qa[0]):+.1f}→{math.degrees(q_ready[0]):+.1f}°")
    return True




def _retreat_to_ready(
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    ready_cfg: dict[str, Any],
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    retreat6d: Optional[tuple[float, ...]],
    pregrasp_offset_m: float,
    j1lead: Optional[dict[str, Any]] = None,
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
    _gf()._trace_mark(grasp_driver, "retreat_pregrasp")
    if controller.move_to_traj(*retreat6d, duration=1.5):
        _gf()._wait_motion(controller, 1.5)
    else:
        # Planned retreat IK failed (e.g. the taught tool-x back-out jams
        # a joint at its limit): fall back to a straight-up lift from the
        # measured TCP pose so the fingers still clear the block.
        chk = _gf()._lift_ik_check(controller)
        alt6d = None
        if chk is not None:
            cur6d = tuple(float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose()))
            alt6d = _gf()._feasible_lift6d(chk[0], chk[1], cur6d, pregrasp_offset_m)
        if alt6d is not None:
            print(f"[Grasp] retreat IK failed — straight-up lift dz=+{(alt6d[2] - cur6d[2]) * 100:.1f} cm instead")
            if controller.move_to_traj(*alt6d, duration=1.5):
                _gf()._wait_motion(controller, 1.5)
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
    _gf()._trace_mark(grasp_driver, "return_ready")
    _gf()._move_ready_g(controller, grasp_driver, ready_cfg, j1lead)
    # --stop ends with the jaw parked at rest (near-closed) — the earlier
    # version left it hanging open until the exit path released it.
    if grasp_driver is not None:
        grasp_driver.rest_gripper()
    return True
