"""``--side`` lateral-grasp safety gates (task book GRASP_SIDE_FLAG_SWE §3-§9).

Everything here runs ONLY when the caller passes a :class:`SideGateEnv`
into ``attitude_candidates.select_attitude_grasp`` — i.e. only under the
``--side`` CLI flag. Without ``--side`` none of this code executes and the
scored/legacy paths stay bit-identical.

Layers implemented:

* §3 per-sample table clearance on every motion leg the candidate will fly
  (current -> pregrasp, pregrasp -> grasp, post-grasp straight-up lift),
  sampled with the SAME SE3-geodesic chained-IK method
  ``smooth_motion.plan_safe_duration`` uses (which is frozen — the sampler
  below mirrors it and returns the q sequence), densified to <= 2 deg joint
  step like ``safe_exit._home_leg_clearance``, checked through
  ``safe_exit._exit_clearance_planner``'s ArmPlanner.check_points.
* §3 mesh collision via ``ArmPlanner.check_collision_traj`` when
  ``ik_candidates.collision.enabled`` is true and the model loads —
  block-mode per leg follows ``ik_plan.plan_candidate``'s
  approach/descend/lift convention. Camera bracket unmeasured -> the
  COLLISION UNCHECKED banner path (fail-open with a loud record), never a
  silent pass.
* §3 opening margin (block extent along the closing axis + wrap_margin_m
  < steepest_max_open_m), §3 grip-height band for EVERY non-top family,
  §5 template branch limit vs ``MotionLimits.branch_tol_deg`` and the
  no-shrink pregrasp rule, §4 lift pre-verification with the same
  ``_feasible_lift6d`` ladder execution uses.
* §6 ``side_confirm_prompt`` — terminal y / OpenCV Enter confirm, anything
  else (Esc, other keys, Ctrl-C, e-stop) abandons the G with zero motion.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from utils.attitude_candidates import _wrap_pi, closing_axis_extent_m
from utils.smooth_motion import _interpolate_se3, _to_se3_mat4

# Joint-step ceiling for the per-sample clearance sweep — the same 2 deg
# ``safe_exit._home_leg_clearance`` uses (its ``step_rad`` default).
SIDE_SAMPLE_STEP_RAD = math.radians(2.0)
# Geodesic IK samples per leg — identical count to plan_safe_duration's
# default n_samples=20 so the checked sequence matches the executed
# move_to_traj pre-check one-for-one.
SIDE_LEG_N_SAMPLES = 20


@dataclass
class SideGateEnv:
    """Runtime context for the --side gates, built once per process by the
    caller (scripts/main.py or the offline check). ``planner`` is the
    ArmPlanner from ``safe_exit._exit_clearance_planner`` (table_z_fn may be
    re-pointed at the plane-corrected one per G); ``lift_ik_check`` mirrors
    ``safe_exit._lift_ik_check``'s 5 deg margin so the pre-verified lift is
    the lift execution will actually pick."""

    planner: Any = None                    # ArmPlanner | None
    planner_error: str = ""
    lift_ik_check: Optional[Callable[..., Optional[np.ndarray]]] = None
    collision_enabled: bool = False        # ik_candidates.collision.enabled
    collision_status: str = "disabled"     # checked | unchecked:<why> | disabled
    extra_clearance_m: Optional[float] = None   # attitude_select.side_extra_clearance_m
    ik_margin_deg: float = 10.0            # attitude_select.ik_margin_deg
    branch_tol_deg: float = 45.0           # MotionLimits.branch_tol_deg (yaml motion)
    wrap_margin_m: float = 0.0             # grasp.visual_servo.wrap_margin_m
    max_open_m: float = 0.075              # steepest_max_open_m (jaw-fit budget)
    max_lift_m: float = 0.08               # = pregrasp_offset_m arg (_feasible_lift6d max)
    min_lift_m: float = 0.02               # _feasible_lift6d defaults
    lift_step_m: float = 0.01
    abort_check: Optional[Callable[[], None]] = None   # raises on e-stop latch
    scene: Any = None                      # per-G build_block_scene result
    scene_built: bool = False              # scene attempted this G (success or not)
    scene_has_block: bool = False
    log: Callable[..., Any] = print


def _is_non_top(family: str) -> bool:
    return family in ("oblique", "side")


def geodesic_q_samples(
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    q_seed: np.ndarray,
    T_start: Any,
    T_goal: Any,
    n_samples: int = SIDE_LEG_N_SAMPLES,
) -> Optional[list[np.ndarray]]:
    """SE3-geodesic chained-IK sampling — the exact loop
    ``smooth_motion.plan_safe_duration`` runs (same ``_to_se3_mat4`` /
    ``_interpolate_se3`` helpers, same seed chaining, same u grid), except it
    RETURNS the joint sequence instead of only a duration. ``plan_safe_duration``
    itself is frozen by the task book, so this mirrors it locally.

    20261124-01 T4: when ``ik_check._cpp_planner`` is present the whole
    chain runs inside IkPlannerCore.geodesic — a bitwise port of the same
    solve_ik_checked loop; the failing ``last_reason`` is mirrored back
    onto ik_check so rejection bookkeeping is unchanged."""
    T0 = _to_se3_mat4(T_start)
    T1 = _to_se3_mat4(T_goal)
    q_curr = np.asarray(q_seed, dtype=np.float64).copy()
    _cpp = getattr(ik_check, "_cpp_planner", None)
    if _cpp is not None:
        out, reason = _cpp.geodesic(T0, T1, q_curr, int(n_samples))
        try:
            ik_check.last_reason = str(reason)
        except Exception:
            pass
        if out is None:
            return None
        return [np.asarray(row, dtype=np.float64).copy() for row in np.asarray(out)]
    qs: list[np.ndarray] = []
    for i in range(max(2, int(n_samples))):
        u = float(i) / float(n_samples - 1)
        q_sol = ik_check(_interpolate_se3(T0, T1, u), q_curr)
        if q_sol is None:
            return None
        q_curr = np.asarray(q_sol, dtype=np.float64).copy()
        qs.append(q_curr)
    return qs


def densify_joint_samples(
    qs: list[np.ndarray] | np.ndarray,
    step_rad: float = SIDE_SAMPLE_STEP_RAD,
) -> np.ndarray:
    """Linear joint interpolation between consecutive IK samples so no joint
    moves more than ``step_rad`` between checked samples — the
    ``_home_leg_clearance`` densification rule applied per leg."""
    arr = [np.asarray(q, dtype=np.float64) for q in qs]
    if not arr:
        return np.zeros((0, 6))
    out = [arr[0]]
    for a, b in zip(arr, arr[1:]):
        d = float(np.max(np.abs(b - a)))
        n = max(1, int(math.ceil(d / step_rad)))
        for i in range(1, n + 1):
            out.append(a + (b - a) * (float(i) / n))
    return np.asarray(out, dtype=np.float64)


def _side_abort(side: SideGateEnv) -> None:
    if side.abort_check is not None:
        side.abort_check()


def _dead(stage: str, reason: str, detail: Optional[dict] = None) -> dict[str, Any]:
    return {"ok": False, "dead_stage": stage, "dead_reason": reason,
            "detail": detail or {}}


def _ok(detail: dict[str, Any]) -> dict[str, Any]:
    return {"ok": True, "dead_stage": None, "dead_reason": "", "detail": detail}


def build_side_env(
    controller: Any,
    cfg: dict[str, Any],
    *,
    att_cfg: Any = None,
    grasp_cfg: Optional[dict[str, Any]] = None,
    ik_cfg: Optional[dict[str, Any]] = None,
    table_z_fn: Optional[Callable[[float, float], float]] = None,
    lift_ik_check: Optional[Callable[..., Optional[np.ndarray]]] = None,
    abort_check: Optional[Callable[[], None]] = None,
    log: Callable[..., Any] = print,
) -> SideGateEnv:
    """Assemble the SideGateEnv for one process: the clearance/collision
    ArmPlanner (via ``safe_exit._exit_clearance_planner`` — the same builder
    J1-lead uses), the collision enable from ``grasp.ik_candidates.collision``
    (correct yaml path), and all gate tunables from yaml/att_cfg. Never
    raises — an unbuildable planner is recorded and every non-top candidate
    is then rejected fail-closed."""
    env = SideGateEnv(log=log, abort_check=abort_check)
    gp = (cfg or {}).get("grasp_pipeline") or {}
    gcfg = grasp_cfg if grasp_cfg is not None else (gp.get("grasp") or {})
    ik_cfg = dict(ik_cfg if ik_cfg is not None else (gcfg.get("ik_candidates") or {}))
    try:
        from utils import safe_exit
        planner = safe_exit._exit_clearance_planner(controller, cfg)
    except Exception as exc:
        planner = None
        env.planner_error = f"planner build raised: {exc}"
    if planner is None:
        env.planner_error = env.planner_error or "no controller._model (offline fake?)"
    else:
        env.planner = planner
        if table_z_fn is not None:
            planner.table_z_fn = table_z_fn
        col = dict(ik_cfg.get("collision") or {})
        env.collision_enabled = bool(col.get("enabled", False))
        if env.collision_enabled:
            # _exit_clearance_planner builds ArmPlanner WITHOUT collision_cfg
            # (safe_exit.py is frozen this task); enable the mesh checks on
            # the same object — ArmPlanner only reads _col_* inside
            # check_collision_traj/_ensure_collision_model.
            planner._col_enabled = True
            planner._col_bracket = col.get("camera_bracket")
            planner._col_step_deg = float(col.get("sample_step_deg", 1.0))
            try:
                ok = bool(planner._ensure_collision_model())
            except Exception as exc:
                ok = False
                planner._col_error = f"collision model init raised: {exc}"
            env.collision_status = ("checked" if ok
                                     else f"unchecked:{planner._col_error or 'model load failed'}")
        else:
            env.collision_status = "disabled"
    env.ik_margin_deg = float(getattr(att_cfg, "ik_margin_deg", 10.0) or 10.0)
    env.extra_clearance_m = getattr(att_cfg, "side_extra_clearance_m", None)
    _wm = (gcfg.get("visual_servo") or {}).get("wrap_margin_m")
    env.wrap_margin_m = 0.0 if _wm is None else float(_wm)
    env.max_open_m = float(gcfg.get("steepest_max_open_m", 0.075))
    env.max_lift_m = float(gcfg.get("pregrasp_offset_m", 0.08))
    _bt = (ik_cfg.get("motion") or {}).get("branch_tol_deg")
    env.branch_tol_deg = 45.0 if _bt is None else float(_bt)
    env.lift_ik_check = lift_ik_check
    return env


# ---------------------------------------------------------------------------
# §3 sub-gates (cheap geometry first; first failure wins)
# ---------------------------------------------------------------------------

def _grip_height_gate(cand: Any, ctx: Any, att_cfg: Any) -> Optional[str]:
    """§3 握持高度 for EVERY non-top family (v3 §3.4-3 band, extended from
    'side' to 'oblique' under --side): TCP must sit inside the block's
    height range and above finger_half_thickness + fingertip_clearance."""
    T_g = cand.T_grasp
    fht = getattr(att_cfg, "finger_half_thickness_m", None)
    if fht is None:
        return "finger_half_thickness_m unmeasured — grip height unverifiable"
    tz = float(ctx.table_z_fn(float(T_g[0, 3]), float(T_g[1, 3])))
    z_tcp = float(T_g[2, 3]) - tz
    block_h = float(ctx.z_top) - tz
    lo = float(fht) + float(ctx.fingertip_clearance_m)
    if not (lo < z_tcp < block_h):
        return (f"grip height {z_tcp * 1000:.1f} mm outside block band "
                f"({lo * 1000:.1f} .. {block_h * 1000:.1f} mm)")
    return None


def _opening_margin_gate(cand: Any, ctx: Any, side: SideGateEnv) -> Optional[str]:
    """§3 开口余量: block extent along the closing axis (tool-y) +
    wrap_margin_m must be < the jaw-fit budget (steepest_max_open_m — the
    existing 'does the block fit the jaw' criterion). Extent prefers the
    measured top-face rect; falls back to the detector jaw/object lengths
    along the candidate's jaw axis."""
    extent, why = closing_axis_extent_m(cand, ctx)
    if extent is None or extent <= 0.0:
        return why
    need = extent + float(side.wrap_margin_m)
    if not (need < float(side.max_open_m)):
        return (f"closing-axis block extent {extent * 1000:.1f} mm + wrap "
                f"{side.wrap_margin_m * 1000:.1f} mm = {need * 1000:.1f} mm "
                f">= jaw budget {side.max_open_m * 1000:.1f} mm")
    return None


def _branch_dq_deg(res: Any) -> Optional[np.ndarray]:
    """Signed per-joint ``q_g - q_taught`` in degrees (wrap_pi, same metric
    the branch gate enforces) — None unless a template candidate carries
    both the taught prior and a solved q_g. Diagnostic only."""
    cand = res.cand
    if cand.source_kind != "template" or cand.prior_q is None or res.q_g is None:
        return None
    return np.degrees(_wrap_pi(
        np.asarray(res.q_g, dtype=np.float64)
        - np.asarray(cand.prior_q, dtype=np.float64)))


def _branch_gate(res: Any, side: SideGateEnv,
                 dq_deg: Optional[np.ndarray] = None) -> Optional[str]:
    """§5 模板硬性分支上限: max|q_g - q_taught| <= branch_tol_deg on J2..J6.
    Only template candidates carry a taught prior; steepest/param have none.
    J1 is exempt: it tracks the object azimuth (scene-dependent) rather than
    the elbow/wrist branch this gate protects; a large J1 mismatch is
    already flagged by check_ik_templates_j1 at startup."""
    cand = res.cand
    if cand.source_kind != "template" or cand.prior_q is None or res.q_g is None:
        return None
    if dq_deg is None:
        dq_deg = _branch_dq_deg(res)
    if dq_deg is None:
        return None
    j = int(np.argmax(np.abs(dq_deg[1:]))) + 1
    d = float(abs(dq_deg[j]))
    if d > float(side.branch_tol_deg):
        return (f"|q_g - q_taught| max J{j + 1} {float(dq_deg[j]):+.1f} deg "
                f"> branch limit {side.branch_tol_deg:.1f} deg "
                f"(J1 {float(dq_deg[0]):+.1f} deg exempt)")
    return None


def _lift_preverify(
    res: Any,
    ctx: Any,
    side: SideGateEnv,
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
) -> tuple[Optional[np.ndarray], Optional[float], Optional[str]]:
    """§4 抬升预验证: run the SAME ``_feasible_lift6d`` ladder execution will
    run (max = ctx.pregrasp_offset_m, min 0.02, step 0.01, 5 deg-margin IK)
    from the candidate's q_g, then return (T_lift, dz_m, err). Any IK-feasible
    dz whose straight-up path is later found unsafe still kills the candidate
    — execution cannot be steered to a different dz."""
    from utils.safe_exit import _feasible_lift6d
    from utils.transforms import mat4_to_pose6d, pose6d_to_mat4

    T_g = res.cand.T_grasp
    if T_g is None or res.q_g is None:
        return None, None, "no grasp pose / q_g"
    lift_check = side.lift_ik_check or ik_check
    pose6d = mat4_to_pose6d(T_g)
    lift6d = _feasible_lift6d(
        lift_check, np.asarray(res.q_g, dtype=np.float64), pose6d,
        float(side.max_lift_m), min_lift_m=float(side.min_lift_m),
        step_m=float(side.lift_step_m))
    if lift6d is None:
        return None, None, (f"no IK-feasible straight-up lift in "
                            f"[{side.min_lift_m * 1000:.0f}..{side.max_lift_m * 1000:.0f}] mm")
    T_lift = pose6d_to_mat4(*lift6d)
    dz = float(T_lift[2, 3] - T_g[2, 3])
    return T_lift, dz, None


# ---------------------------------------------------------------------------
# §3/§5 per-leg sweep
# ---------------------------------------------------------------------------

def _leg_block_mode(leg_name: str) -> str:
    """plan_candidate segment convention (ik_plan.COL_BLOCK_MODE):
    current->pregrasp is the APPROACH leg -> 'no_fingers'; pregrasp->grasp
    is the DESCEND leg -> 'all'; post-grasp lift -> 'none' (block held)."""
    return {"to_pregrasp": "no_fingers", "pregrasp_to_grasp": "all",
            "post_grasp_lift": "none"}.get(leg_name, "all")


def _cpp_table_form(table_z_fn: Any) -> Optional[tuple]:
    """Probe a ``table_z_fn(x, y)`` for affinity — the only forms
    IkPlannerCore.check_points_batch supports (constant / planar, per the
    task book; anything else falls back to the Python per-sample path).
    Returns ("plane", n3, d) describing z = -(nx*x + ny*y + d)/nz, or None.
    Three exact evaluations pin (a, b, c); a fourth random probe must then
    match to float noise or the function is refused as non-affine."""
    if table_z_fn is None:
        return None
    try:
        z00 = float(table_z_fn(0.0, 0.0))
        z10 = float(table_z_fn(1.0, 0.0))
        z01 = float(table_z_fn(0.0, 1.0))
        a, b, c = z10 - z00, z01 - z00, z00
        x, y = 0.371, -0.623
        if abs(float(table_z_fn(x, y)) - (a * x + b * y + c)) > 1e-9:
            return None
        x, y = -0.913, 0.447
        if abs(float(table_z_fn(x, y)) - (a * x + b * y + c)) > 1e-9:
            return None
        return ("plane", np.array([a, b, -1.0], dtype=np.float64), c)
    except Exception:
        return None


def _check_leg_clearance(
    planner: Any,
    qs_dense: np.ndarray,
    extra_m: float,
    *,
    cpp_planner: Any = None,
) -> tuple[bool, dict[str, float], str]:
    """Per-sample check_points over one densified leg. Thresholds are the
    planner's MotionLimits (finger_clearance_m / body_clearance_m) plus the
    --side extra margin; the camera point uses the body threshold (same as
    safe_exit._home_leg_clearance).

    20261124-01 T4: with ``cpp_planner`` the whole batch is FK'd inside
    IkPlannerCore.check_points_batch (bitwise port of ArmPlanner.check_
    points) — only when the table_z_fn probes affine; any other form
    keeps the Python per-sample loop."""
    lim = planner.lim
    finger_min = float(lim.finger_clearance_m) + extra_m
    body_min = float(lim.body_clearance_m) + extra_m
    mins = {"finger": float("inf"), "body": float("inf"), "camera": float("inf")}
    done = False
    if cpp_planner is not None:
        table = _cpp_table_form(getattr(planner, "table_z_fn", None))
        if table is not None:
            try:
                body_names = [planner.model.frames[int(f)].name
                              for f in planner.body_fids]
                arr = np.asarray(
                    cpp_planner.check_points_batch(
                        np.asarray(qs_dense, dtype=np.float64),
                        np.asarray(planner.finger_local, dtype=np.float64),
                        np.asarray(planner.housing_local, dtype=np.float64),
                        body_names,
                        (None if planner.T_he is None
                         else np.asarray(planner.T_he, dtype=np.float64)),
                        table),
                    dtype=np.float64)
                mins["finger"] = float(arr[:, 0].min())
                mins["body"] = float(arr[:, 1].min())
                if planner.T_he is not None:
                    mins["camera"] = float(arr[:, 2].min())
                done = True
            except Exception:
                done = False
    if not done:
        for q in qs_dense:
            c = planner.check_points(q)
            for k in mins:
                if k in c:
                    mins[k] = min(mins[k], float(c[k]))
    out = {k: (None if v == float("inf") else v) for k, v in mins.items()}
    if mins["finger"] < finger_min:
        return False, out, (f"finger {mins['finger'] * 1000:.1f} mm < "
                            f"{finger_min * 1000:.1f} mm")
    if mins["body"] < body_min:
        return False, out, (f"body {mins['body'] * 1000:.1f} mm < "
                            f"{body_min * 1000:.1f} mm")
    if math.isfinite(mins["camera"]) and mins["camera"] < body_min:
        return False, out, (f"camera {mins['camera'] * 1000:.1f} mm < "
                            f"{body_min * 1000:.1f} mm")
    return True, out, ""


def _check_leg_collision(
    planner: Any,
    qs: list[np.ndarray],
    scene: Any,
    leg_name: str,
) -> tuple[bool, str, dict[str, Any]]:
    """Mesh-collision gate for one leg. block_mode follows
    plan_candidate's approach/descend/lift convention."""
    pts = np.asarray(qs, dtype=np.float64)
    ok, info = planner.check_collision_traj(
        pts, scene, block_mode=_leg_block_mode(leg_name))
    if info.get("unchecked"):
        return False, f"collision model unavailable: {info.get('skipped')}", info
    if not ok:
        hits = "; ".join(str(h) for h in (info.get("hits") or [])[:3])
        return False, f"collision hits: {hits}", info
    return True, "", info


def check_side_candidate(
    res: Any,
    ctx: Any,
    att_cfg: Any,
    side: SideGateEnv,
    *,
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    q_seed: np.ndarray,
    kin: Any,
) -> dict[str, Any]:
    """Run every --side gate on ONE feasible non-top CandidateResult.

    Returns {"ok": bool, "dead_stage", "dead_reason", "detail"}; detail
    carries per-leg min clearances + lift dz for the confirm summary and
    info.json even when a later leg fails."""
    cand = res.cand
    detail: dict[str, Any] = {
        "family": cand.family, "source": cand.source,
        "variant_key": cand.variant_key,
        "extra_clearance_m": side.extra_clearance_m,
        "collision_status": side.collision_status,
        "legs": {}, "lift_dz_m": None,
    }
    # Per-joint taught-vs-solved delta (same name/metric as ik_plan's
    # dq_vs_taught_deg) — recorded for EVERY template candidate up front so
    # the side_gates detail explains a side_branch rejection even when a
    # later field would have been overwritten.
    dq_deg = _branch_dq_deg(res)
    if dq_deg is not None:
        detail["dq_vs_taught_deg"] = [round(float(v), 1) for v in dq_deg]
    if kin is None:
        return _dead("side_kinematics", "pinocchio kinematics unavailable — cannot sample legs", detail)
    planner = side.planner
    if planner is None:
        return _dead("side_planner", f"clearance planner unavailable: {side.planner_error or 'no model'}", detail)

    _side_abort(side)

    # --- cheap geometry gates first -------------------------------------
    why = _grip_height_gate(cand, ctx, att_cfg)
    if why is not None:
        return _dead("side_grip_height", why, detail)
    why = _opening_margin_gate(cand, ctx, side)
    if why is not None:
        return _dead("side_opening", why, detail)
    why = _branch_gate(res, side, dq_deg=dq_deg)
    if why is not None:
        return _dead("side_branch", why, detail)

    # --- lift pre-verification (§4) --------------------------------------
    T_lift, dz, lerr = _lift_preverify(res, ctx, side, ik_check)
    if T_lift is None:
        return _dead("side_lift", str(lerr), detail)
    detail["lift_dz_m"] = dz

    # --- per-leg geodesic sampling + clearance/collision/margin -----------
    T_g = cand.T_grasp
    T_pre = res.T_pre_used if res.T_pre_used is not None else cand.T_pre
    if T_pre is None or res.q_pre is None or res.q_g is None:
        return _dead("side_ik", "missing pre/grasp solution for leg sampling", detail)
    try:
        T_now = kin.fk(np.asarray(q_seed, dtype=np.float64))
    except Exception as exc:
        return _dead("side_kinematics", f"fk(q_seed) failed: {exc}", detail)

    lift_check = side.lift_ik_check or ik_check
    legs = [
        ("to_pregrasp", np.asarray(q_seed, dtype=np.float64), T_now, T_pre, ik_check),
        ("pregrasp_to_grasp", np.asarray(res.q_pre, dtype=np.float64), T_pre, T_g, ik_check),
        ("post_grasp_lift", np.asarray(res.q_g, dtype=np.float64), T_g, T_lift, lift_check),
    ]
    extra = float(side.extra_clearance_m or 0.0)
    margin_req = float(side.ik_margin_deg)
    min_margin = float("inf")
    for leg_name, q_from, T_from, T_to, leg_ik in legs:
        _side_abort(side)
        qs = geodesic_q_samples(leg_ik, q_from, T_from, T_to)
        if qs is None:
            return _dead("side_ik",
                         f"{leg_name}: geodesic IK sampling failed "
                         f"(plan_safe_duration-equivalent)", detail)
        _cpp = getattr(leg_ik, "_cpp_planner", None)
        if _cpp is not None:
            dense = np.asarray(
                _cpp.densify(np.asarray(qs, dtype=np.float64),
                             SIDE_SAMPLE_STEP_RAD), dtype=np.float64)
        else:
            dense = densify_joint_samples(qs)
        for q in dense:
            try:
                min_margin = min(min_margin, float(planner.margin_deg(q)))
            except Exception:
                pass
        ok_c, mins, cerr = _check_leg_clearance(planner, dense, extra,
                                                cpp_planner=_cpp)
        detail["legs"][leg_name] = {
            "n_samples": int(len(qs)), "n_dense": int(len(dense)),
            "min_finger_m": mins.get("finger"), "min_body_m": mins.get("body"),
            "min_camera_m": mins.get("camera"),
        }
        if not ok_c:
            return _dead("side_clearance", f"{leg_name}: {cerr}", detail)
        if side.collision_enabled:
            ok_k, kerr, kinfo = _check_leg_collision(planner, qs, side.scene, leg_name)
            detail["legs"][leg_name]["collision_checked"] = int(kinfo.get("checked", 0))
            if not ok_k:
                return _dead("side_collision", f"{leg_name}: {kerr}", detail)

    detail["min_joint_margin_deg"] = (None if min_margin == float("inf") else min_margin)
    if min_margin < margin_req:
        return _dead("side_margin",
                     f"joint-limit margin {min_margin:.1f} deg < {margin_req:.1f} deg "
                     f"on a sampled config", detail)
    return _ok(detail)


# ---------------------------------------------------------------------------
# §6 human confirm
# ---------------------------------------------------------------------------

def side_confirm_prompt(
    summary_lines: list[str],
    *,
    key_poll: Optional[Callable[[], int]] = None,
    line_poll: Optional[Callable[[], Optional[str]]] = None,
    estop_check: Optional[Callable[[], None]] = None,
    render: Optional[Callable[[str], None]] = None,
    log: Callable[..., Any] = print,
) -> str:
    """§6 side_confirm: print the lateral-grasp summary and wait for the
    operator. Returns "confirm" only on terminal ``y``/``yes`` or an
    OpenCV-window Enter; EVERY other input — Esc, any other key, EOF, a
    typed non-y line, Ctrl-C, or a latched e-stop — returns "abort" so the
    caller abandons this G with zero motion (arm stays put).

    ``key_poll`` returns a cv2-style keycode (-1 = none); ``line_poll``
    returns one stdin line or None (non-blocking); ``estop_check`` raises
    EStopAbort when latched — all injectable for offline tests."""
    for ln in summary_lines:
        log(ln)
    log("[Side] 等待确认：终端输入 y 或 OpenCV 窗口按 Enter 继续；"
        "其它输入 / Esc / Ctrl-C / 急停 = 放弃本次 G（机械臂不动）")

    while True:
        if estop_check is not None:
            estop_check()
        k = -1
        try:
            if key_poll is not None:
                k = int(key_poll())
            else:
                import cv2
                k = int(cv2.waitKey(30))
        except KeyboardInterrupt:
            return "abort"
        except Exception:
            k = -1
        if k >= 0:
            key = k & 0xFF
            if key in (13, 10, ord("y"), ord("Y")):
                return "confirm"
            return "abort"
        if line_poll is not None:
            try:
                line = line_poll()
            except KeyboardInterrupt:
                return "abort"
            except Exception:
                line = None
            if line is None:
                pass
            elif line == "":
                # stdin EOF: no operator can ever confirm via terminal —
                # fail safe and abandon this G (window Enter also dies with
                # a closed stdin; --side is meant for attended runs anyway).
                return "abort"
            else:
                s = line.strip().lower()
                return "confirm" if s in ("y", "yes") else "abort"
        if render is not None:
            try:
                render("SIDE-CONFIRM: y/Enter=go  other/Esc=abort")
            except Exception:
                pass
        time.sleep(0.02)
