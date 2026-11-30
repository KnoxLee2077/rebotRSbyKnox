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


# -- descend_lin_vel_m_s (grasp_pipeline.grasp, default null = legacy) -------

# Legacy fixed nominal descend duration — kept when descend_lin_vel_m_s is
# null so the planned leg is byte-identical to before.
DESCEND_NOMINAL_S = 1.5


def parse_descend_lin_vel_m_s(grasp_cfg: Optional[dict[str, Any]]) -> Optional[float]:
    """grasp_pipeline.grasp.descend_lin_vel_m_s: null -> None (legacy 1.5 s
    nominal descend). A finite number > 0 plans the pregrasp->grasp Cartesian
    leg at that TCP linear speed — plan_safe_duration still applies as the
    joint-velocity safety floor, so it can only EXTEND the duration.
    Illegal values (<=0, non-numeric, NaN/inf) refuse at startup."""
    raw = (grasp_cfg or {}).get("descend_lin_vel_m_s", None)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
            or not math.isfinite(float(raw)) or float(raw) <= 0.0:
        raise ValueError(
            "grasp_pipeline.grasp.descend_lin_vel_m_s must be null or a "
            "finite number > 0 (TCP linear speed for the descend leg)")
    return float(raw)


def descend_nominal_s(
    pre6d: tuple[float, ...],
    grasp6d: tuple[float, ...],
    descend_lin_vel_m_s: Optional[float] = None,
    descend_min_duration_s: Optional[float] = None,
) -> float:
    """Nominal descend duration (s) handed to plan_safe_duration.

    ``descend_lin_vel_m_s is None`` -> the legacy fixed DESCEND_NOMINAL_S.
    Otherwise the pregrasp->grasp Cartesian distance / configured speed.
    ``descend_min_duration_s`` (when not None) only ever RAISES the result:
    short push-ins that would finish at >150 mm/s mid-stroke get a sane
    floor, long descends keep their distance/speed timing. ``None``
    (default) is byte-identical to before.
    """
    if descend_lin_vel_m_s is None:
        nom = DESCEND_NOMINAL_S
    else:
        dist = float(np.linalg.norm(
            np.asarray(grasp6d[:3], dtype=np.float64)
            - np.asarray(pre6d[:3], dtype=np.float64)))
        nom = dist / float(descend_lin_vel_m_s)
    if descend_min_duration_s is not None:
        return max(nom, float(descend_min_duration_s))
    return nom


def parse_descend_min_duration_s(grasp_cfg: Optional[dict[str, Any]]) -> Optional[float]:
    """grasp_pipeline.grasp.descend_min_duration_s: null -> None (no floor,
    legacy nominal unchanged). A finite number > 0 clamps the descend
    nominal up from below — it can never shorten a leg below the
    distance/speed value, and plan_safe_duration still applies on top.
    Illegal values (<=0, bool, non-numeric, NaN/inf) refuse at startup."""
    raw = (grasp_cfg or {}).get("descend_min_duration_s", None)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
            or not math.isfinite(float(raw)) or float(raw) <= 0.0:
        raise ValueError(
            "grasp_pipeline.grasp.descend_min_duration_s must be null or a "
            "finite number > 0 (lower bound for the descend-leg duration)")
    return float(raw)


def parse_descend_ease_out_alpha(grasp_cfg: Optional[dict[str, Any]]) -> float:
    """grasp_pipeline.grasp.descend_ease_out_alpha: null -> 0.0 (off,
    symmetric min-jerk descend — legacy). A finite number in
    [0, EASE_OUT_MAX_ALPHA] re-times the descend leg via
    smooth_motion.warp_ease_out: fast over the early open stroke, gentle
    over the final approach. Illegal values (bool, non-numeric, NaN/inf,
    out of range) refuse at startup."""
    raw = (grasp_cfg or {}).get("descend_ease_out_alpha", None)
    if raw is None:
        return 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
            or not math.isfinite(float(raw)) \
            or float(raw) < 0.0 or float(raw) > EASE_OUT_MAX_ALPHA:
        raise ValueError(
            "grasp_pipeline.grasp.descend_ease_out_alpha must be null or a "
            f"finite number in [0.0, {EASE_OUT_MAX_ALPHA}] (0 = symmetric)")
    return float(raw)


def parse_settle_s(grasp_cfg: Optional[dict[str, Any]], key: str) -> float:
    """grasp_pipeline.grasp.<key> settle window in seconds: null -> 0.0 (no
    dwell, legacy zero-buffer chaining). A finite number in [0.0, 2.0]
    holds the arm at the leg's end so residual overshoot decays before the
    next phase. Illegal values (bool, non-numeric, NaN/inf, out of range)
    refuse at startup."""
    raw = (grasp_cfg or {}).get(key, None)
    if raw is None:
        return 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
            or not math.isfinite(float(raw)) \
            or not (0.0 <= float(raw) <= 2.0):
        raise ValueError(
            f"grasp_pipeline.grasp.{key} must be null or a finite number "
            "in [0.0, 2.0] (settle window, seconds; 0 = off)")
    return float(raw)


def parse_side_descend(grasp_cfg: Optional[dict[str, Any]]) -> dict[str, Optional[float]]:
    """grasp_pipeline.grasp.side_descend_* (--side 非 top 关节 PTP 推入段
    专属柔刹): null -> None (沿用全局 descend 值). Each key must be a
    finite number > 0 (settle_s may be 0.0) — illegal values refuse at
    startup, same as the global descend parsers."""
    g = grasp_cfg or {}
    out: dict[str, Optional[float]] = {
        "lin_vel_m_s": None,
        "min_duration_s": None,
        "settle_s": None,
    }
    for key, allow_zero in (
            ("side_descend_lin_vel_m_s", False),
            ("side_descend_min_duration_s", False),
            ("side_descend_settle_s", True)):
        raw = g.get(key, None)
        if raw is None:
            continue
        lo_ok = (float(raw) >= 0.0) if allow_zero else (float(raw) > 0.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
                or not math.isfinite(float(raw)) or not lo_ok:
            bound = ">= 0" if allow_zero else "> 0"
            raise ValueError(
                f"grasp_pipeline.grasp.{key} must be null or a finite "
                f"number {bound} (--side joint-PTP descend soft-brake)")
        out[key[len("side_descend_"):]] = float(raw)
    return out


# -- to_pregrasp_lin_vel_m_s (grasp_pipeline.grasp, default null = legacy) --

# Legacy fixed nominal to-pregrasp duration — kept when
# to_pregrasp_lin_vel_m_s is null so the planned leg is byte-identical.
TO_PREGRASP_NOMINAL_S = 2.0


def parse_to_pregrasp_lin_vel_m_s(
    grasp_cfg: Optional[dict[str, Any]],
) -> Optional[float]:
    """grasp_pipeline.grasp.to_pregrasp_lin_vel_m_s: null -> None (legacy
    2.0 s nominal). A finite number > 0 plans the current->pregrasp Cartesian
    leg at that TCP linear speed — plan_safe_duration still applies as the
    joint-velocity safety floor, so it can only EXTEND the duration.
    Illegal values (<=0, non-numeric, NaN/inf) refuse at startup."""
    raw = (grasp_cfg or {}).get("to_pregrasp_lin_vel_m_s", None)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
            or not math.isfinite(float(raw)) or float(raw) <= 0.0:
        raise ValueError(
            "grasp_pipeline.grasp.to_pregrasp_lin_vel_m_s must be null or a "
            "finite number > 0 (TCP linear speed for the to-pregrasp leg)")
    return float(raw)


def _scale_limit(val: Any, scale: float) -> Any:
    """Scale scalar or sequence motion limit without mutating caller inputs."""
    if val is None:
        return None
    if isinstance(val, (list, tuple, np.ndarray)):
        return np.asarray(val, dtype=np.float64) * float(scale)
    return float(val) * float(scale)


def _parse_stage_scales(
    grasp_cfg: Optional[dict[str, Any]],
    prefix: str,
) -> dict[str, float]:
    """Shared validator for ``<prefix>_{vel,jerk}_scale`` (2026-11-26):
    null/omitted -> 1.0 (legacy limits unchanged). Bool / NaN / Inf /
    out-of-range refuse at startup."""
    g = grasp_cfg or {}
    out: dict[str, float] = {}
    for suffix, out_key, hi in (
        ("vel_scale", "vel_scale", 2.0),
        ("jerk_scale", "jerk_scale", 5.0),
    ):
        cfg_key = f"{prefix}_{suffix}"
        raw = g.get(cfg_key, None)
        if raw is None:
            out[out_key] = 1.0
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(
                f"grasp_pipeline.grasp.{cfg_key} must be null or a number, "
                f"got {raw!r}"
            )
        f = float(raw)
        if not math.isfinite(f) or not (0.0 < f <= hi):
            raise ValueError(
                f"grasp_pipeline.grasp.{cfg_key} must be in (0.0, {hi}], "
                f"got {f!r}"
            )
        out[out_key] = f
    return out


def parse_to_pregrasp_scales(
    grasp_cfg: Optional[dict[str, Any]],
) -> dict[str, float]:
    """grasp_pipeline.grasp.to_pregrasp_{vel,jerk}_scale (2026-11-26):
    null/omitted -> 1.0 (legacy observe->pregrasp limits unchanged).
    Bool / NaN / Inf / out-of-range refuse at startup."""
    return _parse_stage_scales(grasp_cfg, "to_pregrasp")


def parse_side_descend_scales(
    grasp_cfg: Optional[dict[str, Any]],
) -> dict[str, float]:
    """grasp_pipeline.grasp.side_descend_{vel,jerk}_scale (2026-11-26):
    null/omitted -> 1.0 (legacy S7 joint-PTP descend limits unchanged).
    Bool / NaN / Inf / out-of-range refuse at startup."""
    return _parse_stage_scales(grasp_cfg, "side_descend")


def to_pregrasp_nominal_s(
    start6d: tuple[float, ...],
    pregrasp6d: tuple[float, ...],
    to_pregrasp_lin_vel_m_s: Optional[float] = None,
) -> float:
    """Nominal to-pregrasp duration (s) handed to plan_safe_duration.

    ``to_pregrasp_lin_vel_m_s is None`` -> the legacy fixed
    TO_PREGRASP_NOMINAL_S.  Otherwise the current->pregrasp Cartesian
    distance / configured speed.
    """
    if to_pregrasp_lin_vel_m_s is None:
        return TO_PREGRASP_NOMINAL_S
    dist = float(np.linalg.norm(
        np.asarray(pregrasp6d[:3], dtype=np.float64)
        - np.asarray(start6d[:3], dtype=np.float64)))
    return dist / float(to_pregrasp_lin_vel_m_s)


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


def _scale_j1_jerk(max_joint_jerk: Optional[Any],
                   j1_jerk_scale: Optional[Any]) -> Optional[Any]:
    """Scale only J1's jerk cap by ``j1_jerk_scale`` when both are present."""
    if max_joint_jerk is None or j1_jerk_scale is None:
        return max_joint_jerk
    scale = float(j1_jerk_scale)
    if isinstance(max_joint_jerk, (int, float, np.integer, np.floating)) \
            and not isinstance(max_joint_jerk, (bool, np.bool_)):
        return float(max_joint_jerk) * scale
    arr = np.asarray(max_joint_jerk, dtype=np.float64).copy()
    if arr.ndim >= 1 and arr.shape[0] >= 1:
        arr[0] *= scale
    return arr


def parse_j1lead_config(grasp_cfg: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Validate grasp_pipeline.grasp.j1_lead at startup. ``enabled: true``
    with a null parameter is a ValueError — null is not treated as 0."""
    jl = (grasp_cfg or {}).get("j1_lead")
    if jl is None:
        return None
    if not isinstance(jl, dict):
        raise ValueError("grasp_pipeline.grasp.j1_lead must be a mapping")
    if jl.get("enabled", False):
        for k in ("min_delta_deg", "j1_vel_rad_s"):
            if jl.get(k) is None:
                raise ValueError(
                    f"grasp_pipeline.grasp.j1_lead.enabled is true but {k} is null")
    if "joint_fold_when_small_j1" in jl:
        v_fold = jl["joint_fold_when_small_j1"]
        if not isinstance(v_fold, (bool, np.bool_)):
            raise ValueError(
                "grasp_pipeline.grasp.j1_lead.joint_fold_when_small_j1 "
                f"must be bool, got {v_fold!r}")
    for k in ("j1_jerk_scale", "j1_acc_cap", "fold_vel_scale"):
        v = jl.get(k)
        if v is not None:
            if isinstance(v, (bool, np.bool_)) or not isinstance(
                    v, (int, float, np.integer, np.floating)):
                raise ValueError(f"grasp_pipeline.grasp.j1_lead.{k} must be numeric")
            fv = float(v)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"grasp_pipeline.grasp.j1_lead.{k} must be > 0")
    return jl


SIDE_MODES = ("reobserve", "j1_aim_direct", "continuous_retarget")


def parse_side_reobserve_cfg(
    reobs: Optional[dict[str, Any]],
    cli_override: Optional[str] = None,
) -> dict[str, Any]:
    """2026-11-23 Phase-4 T1 (20261123-05 Rev.1): validate
    ``grasp_pipeline.grasp.reobserve``'s ``side_mode`` contract plus the
    j1_aim_direct knobs BEFORE any motor is powered.

    ``reobserve.side_mode``:
      * ``"reobserve"``     — shipped default; the incumbent 4-step
                              ready-preplan state machine runs byte-for-byte.
      * ``"j1_aim_direct"`` — gray rollout only (CLI --side-mode or explicit
                              yaml): Ready J1-aim resnap -> select(q_aim) ->
                              confirm -> one PTP to pre6d_land -> S6 -> S7.
    A missing/None side_mode resolves to ``"reobserve"`` so every stored
    test/config keeps its bits; a non-empty ``cli_override`` beats yaml.
    Illegal modes / bool / out-of-range numerics raise ValueError."""
    reobs = dict(reobs or {})
    mode = cli_override if cli_override not in (None, "") else reobs.get("side_mode")
    if mode is None:
        mode = "reobserve"
    if not isinstance(mode, str) or mode not in SIDE_MODES:
        raise ValueError(
            f"reobserve.side_mode: 仅允许 {SIDE_MODES}，当前为 {mode!r}")

    def _num(
        key: str,
        default: float,
        lo: float,
        *,
        lo_incl: bool = True,
        hi: Optional[float] = None,
    ) -> float:
        v = reobs.get(key)
        if v is None:
            return float(default)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"reobserve.{key}: 必须是数字，当前为 {v!r}")
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"reobserve.{key}: 不能为 NaN/Inf")
        if (lo_incl and f < lo) or (not lo_incl and f <= lo):
            rel = ">=" if lo_incl else ">"
            raise ValueError(f"reobserve.{key}: {f} 越界（要求 {rel} {lo}）")
        if hi is not None and f > hi:
            raise ValueError(f"reobserve.{key}: {f} 越界（要求 <= {hi}）")
        return f

    def _bool(key: str) -> bool:
        # 20261124-04 T5: the three gray switches must be literal bools —
        # a yaml `1`/`"yes"` silently flipping the C++ path on would
        # violate the zero-delta merge gate; missing/None -> False.
        v = reobs.get(key)
        if v is None:
            return False
        if not isinstance(v, bool):
            raise ValueError(
                f"reobserve.{key}: 必须是 true/false，当前为 {v!r}")
        return bool(v)

    def _line_dev() -> Optional[float]:
        # 20261124-04 T5 (Muse #3): null keeps the strict 0.003 m guard;
        # a configured value is only legal inside (0.002, 0.005] and only
        # applies to >65 mm pushes — see _attempt_close.
        v = reobs.get("direct_descend_line_dev_m")
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(float(v)) \
                or not (0.002 <= float(v) <= 0.005):
            raise ValueError(
                "reobserve.direct_descend_line_dev_m: 必须为 null 或 "
                f"(0.002, 0.005] 内的数字，当前为 {v!r}")
        return float(v)

    def _bool_default(key: str, default: bool) -> bool:
        v = reobs.get(key)
        if v is None:
            return bool(default)
        if not isinstance(v, bool):
            raise ValueError(f"reobserve.{key}: 必须是 true/false，当前为 {v!r}")
        return bool(v)

    return {
        "side_mode": mode,
        "j1_aim_min_delta_deg": _num("j1_aim_min_delta_deg", 8.0, 0.0),
        "j1_aim_settle_s": _num("j1_aim_settle_s", 0.12, 0.0),
        "direct_front_clear_m": _num(
            "direct_front_clear_m", 0.020, 0.0, lo_incl=False),
        "direct_land_max_m": _num("direct_land_max_m", 0.076, 0.058),
        # 2026-11-26 ready->observe 独立提速（仅作用于 observe_joint_ptp；
        # null/省略时与旧行为 2.0s / 1.0x / 1.0x 逐位一致）
        "observe_nominal_s": _num(
            "observe_nominal_s", 2.0, 0.0, lo_incl=False, hi=10.0),
        "observe_vel_scale": _num(
            "observe_vel_scale", 1.0, 0.0, lo_incl=False, hi=2.0),
        "observe_jerk_scale": _num(
            "observe_jerk_scale", 1.0, 0.0, lo_incl=False, hi=5.0),
        # 20261124-04 T5: three independent gray switches, ALL default
        # False at merge — the reobserve main chain stays byte-identical.
        "direct_s6_advance": _bool("direct_s6_advance"),
        "direct_outbound_phase_sync": _bool("direct_outbound_phase_sync"),
        "direct_return_blended_arc": _bool("direct_return_blended_arc"),
        "direct_return_vel_scale": _num(
            "direct_return_vel_scale", 1.0, 0.0, lo_incl=False, hi=2.0),
        "direct_return_lift_min_s": (
            None if reobs.get("direct_return_lift_min_s") is None
            else _num("direct_return_lift_min_s", 0.65, 0.25, hi=2.0)
        ),
        # 20261128-03: far/steep return singularity guard — default off keeps
        # every legacy lift height byte-identical; explicit place-flow
        # min_lift_m callers are isolated in _blended_lift_to_pose below.
        "direct_return_sing_guard_enabled": _bool("direct_return_sing_guard_enabled"),
        "direct_return_max_lift_j2_inc_deg": _num(
            "direct_return_max_lift_j2_inc_deg", 2.0, 0.0,
            lo_incl=False, hi=20.0),
        "direct_return_max_lift_j3_inc_deg": _num(
            "direct_return_max_lift_j3_inc_deg", 15.0, 0.0,
            lo_incl=False, hi=45.0),
        "direct_return_sing_min_lift_m": _num(
            "direct_return_sing_min_lift_m", 0.035, 0.030, hi=0.065),
        "direct_descend_line_dev_m": _line_dev(),
        # 20261126-01 continuous_retarget gray gates (defaults inert unless
        # side_mode is explicitly switched on).
        "retarget_lead_s": _num("retarget_lead_s", 0.030, 0.010, lo_incl=False, hi=0.100),
        "retarget_min_rem_s": _num("retarget_min_rem_s", 0.080, 0.0, lo_incl=False),
        "retarget_max_rem_s": _num("retarget_max_rem_s", 0.350, 0.080, hi=1.0),
        "retarget_max_corr_m": _num("retarget_max_corr_m", 0.030, 0.0, lo_incl=False),
        "retarget_lock_tool_x": _bool_default("retarget_lock_tool_x", True),
        "retarget_require_live_table_z": _bool_default("retarget_require_live_table_z", True),
        "retarget_beta_pass": _num("retarget_beta_pass", 0.75, 0.3, hi=1.0),
        "retarget_t2_min_s": _num("retarget_t2_min_s", 0.55, 0.25, hi=2.0),
        "retarget_fwd_limit_m": _num("retarget_fwd_limit_m", 0.0, 0.0, hi=0.040),
        "retarget_bwd_limit_m": (
            None if reobs.get("retarget_bwd_limit_m") is None
            else _num("retarget_bwd_limit_m", 0.0, 0.0, hi=0.040)
        ),
    }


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

    cfg = _j1lead_full_cfg()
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
        T, qa, qb, _scale_j1_jerk(max_joint_jerk, j1_jerk_scale), "j1-lead")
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
        planner = _exit_clearance_planner(controller, cfg)
        if planner is None:
            print(f"{ptag} 间隙校验器不可用——跳过，{skip_hint}")
            return False
        clr = _home_leg_clearance(planner, qa, qb)
        if clr is not None:
            print(f"{ptag} 间隙校验未过（{clr}）——跳过，{skip_hint}")
            return False
    except Exception as exc:
        print(f"{ptag} 间隙校验异常（{exc}）——跳过，{skip_hint}")
        return False

    es = _estop_get()
    mon = ((cfg.get("estop") or {}).get("monitor") or {})
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stream = getattr(controller, "_smooth_stream", None)
    wd = _make_watchdog(controller, grasp_driver, es, track_err_rad,
                        track_hold_s, stream)
    stop_s = float((((cfg.get("robot") or {}).get("motion_smoothing") or {})
                    .get("stop_decel_s", 0.15)))
    try:
        reason = _run_path(controller, grasp_driver,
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
    _trace_mark(grasp_driver, "j1_aim")
    t0 = time.monotonic()
    ok = rotate_j1_to_rad(controller, grasp_driver, q1_goal, jl,
                          max_joint_jerk=max_joint_jerk, label="[j1-aim]")
    if not ok:
        rec["reason"] = "rotate_failed"
        return rec
    rec["moved"] = True
    rec["duration_s"] = float(time.monotonic() - t0)
    _wait_arm_still(grasp_driver, float(settle_s), max_wait_s=0.60)
    try:
        q_after = np.asarray(controller._q_target[:n], dtype=np.float64)
        rec["q1_after_deg"] = float(math.degrees(float(q_after[0])))
    except Exception:
        rec["q1_after_deg"] = rec["q1_goal_deg"]
    # The arm stands on the NEW J1 — re-baseline the e-stop rest pose so a
    # later freeze returns HERE, never to the pre-turn stale ready config.
    es = _estop_get()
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
        planner = _exit_clearance_planner(controller, cfg)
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
            bun = _controller_cpp_planner_bundle(controller, cfg, live_tz)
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
            _trace_mark(grasp_driver, "c2_retarget_armed", gen2=int(gen2))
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
        q_seed = _read_arm_joint_positions(controller)      # measured — fallback IK seed
        qa = np.asarray(controller._q_target[:n], dtype=np.float64).copy()  # commanded start
    except Exception:
        return False
    if q_seed.shape[0] < n or qa.shape[0] < n:
        return False
    try:
        ik_check = make_controller_ik_check(controller)
        qb = ik_check(np.asarray(T_goal, dtype=np.float64), qa)
        if qb is None:
            qb = ik_check(np.asarray(T_goal, dtype=np.float64), q_seed)
    except Exception:
        return False
    if qb is None:
        print(f"[PTP] {label} IK 无解——跳过，走原 move_to_traj")
        return False
    qb = np.asarray(qb, dtype=np.float64)[:n]

    cfg = _j1lead_full_cfg()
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
            bun = _controller_cpp_planner_bundle(controller, cfg, table_z_m)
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
            planner = _exit_clearance_planner(controller, cfg)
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
            clr = _home_leg_clearance(planner, qa, qb)
            if clr is not None:
                print(f"[PTP] 间隙校验未过（{clr}）——跳过，走原 move_to_traj")
                return False
        except Exception as exc:
            print(f"[PTP] 间隙校验异常（{exc}）——跳过，走原 move_to_traj")
            return False

    es = _estop_get()
    mon = ((cfg.get("estop") or {}).get("monitor") or {})
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stream = getattr(controller, "_smooth_stream", None)
    wd = _make_watchdog(controller, grasp_driver, es, track_err_rad,
                        track_hold_s, stream)
    stop_s = float((((cfg.get("robot") or {}).get("motion_smoothing") or {})
                    .get("stop_decel_s", 0.15)))
    try:
        reason = _run_path(controller, grasp_driver, pts, wd, stop_s,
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
    cfg = _j1lead_full_cfg()
    try:
        bun = _controller_cpp_planner_bundle(controller, cfg, table_z_m)
    except Exception:
        bun = None
    if bun is None:
        return None
    try:
        qa = np.asarray(controller._q_target[:n], dtype=np.float64).copy()
        if q_seed_fallback is not None:
            q_seed = np.asarray(q_seed_fallback, dtype=np.float64)[:n]
        else:
            q_seed = np.asarray(_read_arm_joint_positions(controller),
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
    es = _estop_get()
    mon = ((cfg.get("estop") or {}).get("monitor") or {})
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stream = getattr(controller, "_smooth_stream", None)
    wd = _make_watchdog(controller, grasp_driver, es, track_err_rad,
                        track_hold_s, stream)
    stop_s = float((((cfg.get("robot") or {}).get("motion_smoothing") or {})
                    .get("stop_decel_s", 0.15)))
    _trace_mark(grasp_driver, trace_tag)
    try:
        reason = _run_path(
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
    lift6d = _feasible_lift6d(ik_check, q_now, cur6d, max_lift_m)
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
        q_seed = _read_arm_joint_positions(controller)      # measured seed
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
        ik_check = make_controller_ik_check(controller)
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

    cfg = _j1lead_full_cfg()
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
        planner = _exit_clearance_planner(controller, cfg)
    except Exception:
        planner = None
    if planner is None:
        print("[J1-lead] 间隙校验器不可用——跳过两段式回位，走原回位")
        return False

    es = _estop_get()
    mon = ((cfg.get("estop") or {}).get("monitor") or {})
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stream = getattr(controller, "_smooth_stream", None)
    wd = _make_watchdog(controller, grasp_driver, es, track_err_rad,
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
            clr = _home_leg_clearance(planner, q_from, q_to)
        except Exception as exc:
            return f"间隙校验异常 {exc}"
        if clr is not None:
            return f"间隙校验未过（{clr}）"
        return _run_path(controller, grasp_driver,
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
        T2, qb_fold, qb_home, _scale_j1_jerk(max_joint_jerk, j1_jerk_scale), "ready-j1")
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
    _trace_mark(grasp_driver, "retreat_pregrasp")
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
    _trace_mark(grasp_driver, "return_ready")
    _move_ready_g(controller, grasp_driver, ready_cfg, j1lead)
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
                q_seed = _read_arm_joint_positions(controller)
                ik_check = make_controller_ik_check(controller)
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
                safe_dur, info = plan_safe_duration(ik_check, q_seed, T_start, T_goal, nominal_s=nominal_s, max_joint_vel=mjv)
                if safe_dur is None:
                    print("[Grasp] Grasp safe duration IK check failed")
                    return {"status": "ik_failed", "ok": False, "wrap_res": None, "grasp6d": grasp6d}
                dur_grasp = safe_dur
                if info.get("extended"):
                    print(f"[Motion] 抓取移动延长 {info['nominal_duration_s']:.1f}→{info['duration_s']:.1f} s（{info['worst_joint_name']} 预测峰值 {info['max_joint_vel_nominal']:.2f}→{info['max_joint_vel_final']:.2f} rad/s）")
            except Exception:
                pass
        _trace_mark(grasp_driver, "descend")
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
                _ptp_done = _pregrasp_ptp(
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
            _wait_motion(controller, dur_grasp)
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
        _wait_settle(min(max(_eff_settle_s, 0.0), 0.04))
    elif _eff_settle_s > 0.0:
        # 2026-11-22-06 T3: measured stillness gate (s==0 keeps the legacy
        # zero-wait contract — mock drivers/tests see no behaviour change).
        _wait_arm_still(
            grasp_driver, _eff_settle_s,
            max_wait_s=max(float(_eff_settle_s), 0.60))
    else:
        _wait_settle(_eff_settle_s)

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
                _read_arm_joint_positions(controller) - q_cmd).tolist()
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
        ready_ok = _retreat_to_ready(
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

    _trace_mark(grasp_driver, "close_gripper")
    print("[Grasp] Closing")
    ok = bool(grasp_driver.grasp())
    if exec_report is not None:
        try:
            exec_report["close_info"] = _grip_close_info(grasp_driver)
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
                _trace_mark(grasp_driver, "retreat_pregrasp")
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
                if not _retreat_to_ready(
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
                _trace_mark(grasp_driver, "return_ready")
                _move_ready_g(controller, grasp_driver, ready_cfg, j1lead)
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
        except Exception:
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

    def _abort_gripper_not_open() -> bool:
        """20261130-04 review fix: the async-open gate could not prove the
        jaw is open — never descend or close on an unconfirmed jaw. The
        arm is still parked at the pregrasp pose: fly it home through the
        guarded legs and park the jaw (a locked driver raises through
        rest_gripper -> skipped, the jaw stays passive). Same shape as
        the servo_target_lost retreat below."""
        print("[Gripper] 放弃本把：开爪未确认到位——平顺回 Ready（不下探、不闭抓）")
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

    # 20261130-04 T2 gate 1: the async open must be complete BEFORE the
    # visual servo measures finger_gap_px — wait here (usually ~0 ms since
    # the ramp rode inside the to_pregrasp leg). A False verdict aborts
    # the attempt to ready — no blind descend on an unconfirmed jaw.
    if _async_open_pending:
        _async_open_pending = False
        if not _wait_gripper_open(grasp_driver, jaw_open_m=jaw_open_m):
            return _abort_gripper_not_open()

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
    # 20261130-04 T2 gate 2 (last): covers no-servo / skipped-servo /
    # C² retarget branches — fingers fully open before descend + close;
    # the same False verdict aborts to ready instead of pushing in blind.
    if _async_open_pending:
        _async_open_pending = False
        if not _wait_gripper_open(grasp_driver, jaw_open_m=jaw_open_m):
            return _abort_gripper_not_open()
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
            lift6d = _feasible_lift6d(chk[0], chk[1], cur6d, pregrasp_offset_m)
        if lift6d is None:
            print("[Grasp][WARN] 非竖直姿态抓后直上抬升不可行，保持当前构型不回 ready")
            held.append(True)
            if rep is not None:
                rep["held_low"] = True
            return bool(attempt_res["ok"])
        reobs_full = (((_j1lead_full_cfg().get("grasp_pipeline") or {})
                        .get("grasp") or {}).get("reobserve") or {})
        if bool(reobs_full.get("direct_return_sing_guard_enabled", False)):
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
        print(f"[Grasp] 抓后直上抬升 dz={(lift6d[2] - cur6d[2]) * 1000:+.1f} mm")
        _trace_mark(grasp_driver, "post_grasp_lift")
        if not controller.move_to_traj(*lift6d, duration=dur_lift):
            print("[Grasp][WARN] 直上抬升移动失败，保持当前构型不回 ready")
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
    _trace_mark(grasp_driver, "reobserve")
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
            if _j1_lead(controller, grasp_driver, pose6d_to_mat4(*obs6d), j1lead,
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
            _ptp_done = _pregrasp_ptp(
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
                if _j1_lead(controller, grasp_driver,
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
        _wait_motion(controller, 2.0)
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
                _chk = make_controller_ik_check(controller)
                _q_now = _read_arm_joint_positions(controller)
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


def get_max_joint_vel(cfg: dict[str, Any]) -> float | np.ndarray:
    """Read max joint velocity limit (rad/s) following task §3.2.

    robot.motion_limits.max_joint_vel_rad_s:
      * null     -> grasp_pipeline.grasp.ik_candidates.motion.exec_joint_vel
                  (legacy top-level ik_candidates.motion still works),
                  default 0.9, returns float;
      * positive finite scalar (bool excluded) -> float(val);
      * length-6 list/tuple/ndarray of positive finite entries (bool
        excluded) -> np.asarray(val, dtype=np.float64), per-joint caps
        (slow rs-06 big arm J1-J3 vs fast rs-00 wrist J4-J6);
      * anything else (<=0, wrong length, bool, NaN/inf, string) ->
        ValueError at startup, never a silent fallback.
    """
    lim = cfg.get("robot", {}).get("motion_limits", {}) or {}
    val = lim.get("max_joint_vel_rad_s")
    if val is None:
        ik_motion = (((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
                     .get("ik_candidates") or {}).get("motion") or {}
        exec_vel = ik_motion.get("exec_joint_vel")
        if exec_vel is None:
            ik_motion = (cfg.get("ik_candidates") or {}).get("motion") or {}
            exec_vel = ik_motion.get("exec_joint_vel", 0.9)
        return float(exec_vel)
    if isinstance(val, (int, float, np.integer, np.floating)) \
            and not isinstance(val, (bool, np.bool_)):
        fv = float(val)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(
                f"robot.motion_limits.max_joint_vel_rad_s={val!r} 必须是正的有限数")
        return fv
    return _as_joint_vel_limits(val, 6)


def get_max_joint_jerk(cfg: dict[str, Any]) -> Optional[float | np.ndarray]:
    """Read the global joint jerk floor (rad/s^3) — 2026-11-23 Phase-2 T2.

    robot.motion_limits.max_joint_jerk_rad_s3:
      * null / omitted -> None (no global jerk-duration floor; every leg
        stays bit-identical to the pre-Phase-2 behaviour);
      * positive finite scalar (bool excluded) -> float(val);
      * length-6 list/tuple/ndarray of positive finite entries (bool
        excluded) -> per-joint caps via the same _as_joint_vel_limits
        validator the velocity caps use;
      * anything else (<=0, wrong length, bool, NaN/inf, string) ->
        ValueError at startup, never a silent fallback.
    """
    lim = cfg.get("robot", {}).get("motion_limits", {}) or {}
    val = lim.get("max_joint_jerk_rad_s3")
    if val is None:
        return None
    if isinstance(val, (int, float, np.integer, np.floating)) \
            and not isinstance(val, (bool, np.bool_)):
        fv = float(val)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(
                f"robot.motion_limits.max_joint_jerk_rad_s3={val!r} 必须是正的有限数")
        return fv
    try:
        return _as_joint_vel_limits(val, 6)
    except ValueError as exc:
        raise ValueError(
            f"robot.motion_limits.max_joint_jerk_rad_s3={val!r} "
            f"必须是正标量或长度 6 的正数序列（{exc}）") from exc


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
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # Unknown objects degrade to their repr — a diagnostic info.json must
    # never lose the whole record over one unserializable field.
    return str(value)
