"""L3 grasp timing/scale/J1-lead/reobserve config parsers & JSON helpers (20261130-03 T8)."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from utils.camera_utils import load_config
from utils.ordinary_grasp import GraspPose
from utils.smooth_motion import EASE_OUT_MAX_ALPHA, _as_joint_vel_limits
from utils.transforms import canonicalize_parallel_gripper_tcp_rotation, pose6d_to_mat4, rotation_matrix_to_euler_zyx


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
