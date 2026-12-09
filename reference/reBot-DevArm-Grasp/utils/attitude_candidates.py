"""Multi-attitude candidate pool + configurable scoring for the ordinary-G
steepest flow (SWE task book v3).

Local rig code — NOT part of the upstream snapshot (see the note next to
ALLOWED_LOCAL_MODS in scripts/verify_sources.py).

When ``grasp_pipeline.grasp.attitude_select.mode == "scored"`` and
``approach_mode == "steepest"``, the ordinary G path no longer returns the
first feasible minimum-tilt pose. It builds ONE candidate pool from three
sources — the legacy steepest enumeration (``base_frame_grasp._iter_steepest_poses``),
the taught --IK templates (``ik_geometry.load_templates`` +
``ik_plan.TemplateSweepSource`` + ``compose_grasp_pose``), and an optional
yaml ``param_sweep`` grid — validates every candidate through the SAME chain
the real ``move_to_traj`` uses (pregrasp -> grasp -> midpoint IK on the
execution seeds, then ``plan_safe_duration``'s 20-point geodesic IK
sampling on both motion legs), ranks the feasible ones with a configurable
``ik_plan.ScorePolicy``, and executes the lowest score.

``mode: legacy`` (default, also when the block is absent) never reaches this
module's selection path — behaviour stays bit-identical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

try:
    from .base_frame_grasp import (
        _ang_diff,
        _iter_steepest_poses,
        _poses_for_rotation,
        _short_axis_xy,
        _tilted_rotation,
        build_base_frame_grasp,
        canonicalize_parallel_gripper_tcp_rotation,
        j1_needed_rad,
        mat4_to_pose6d,
    )
    from .ik_geometry import (
        FingerGeom,
        load_templates,
        measure_block_frame,
    )
    from .ik_plan import (
        ScorePolicy,
        TemplateSweepSource,
        _margin_norm,
        score_total,
    )
    from .smooth_motion import plan_safe_duration, plan_safe_duration_joint
    from .vision_cloud_math import mask_cloud_base as _mask_cloud_base
except ImportError:  # pragma: no cover - flat import when run from utils/
    from base_frame_grasp import (
        _ang_diff,
        _iter_steepest_poses,
        _poses_for_rotation,
        _short_axis_xy,
        _tilted_rotation,
        build_base_frame_grasp,
        canonicalize_parallel_gripper_tcp_rotation,
        j1_needed_rad,
        mat4_to_pose6d,
    )
    from ik_geometry import (
        FingerGeom,
        load_templates,
        measure_block_frame,
    )
    from ik_plan import (
        ScorePolicy,
        TemplateSweepSource,
        _margin_norm,
        score_total,
    )
    from smooth_motion import plan_safe_duration, plan_safe_duration_joint
    from vision_cloud_math import mask_cloud_base as _mask_cloud_base


# ---------------------------------------------------------------------------
# attitude_select configuration
# ---------------------------------------------------------------------------

# Operator-facing weight names (yaml ``attitude_select.weights``) -> the
# ScorePolicy fields that carry them. branch/path/margin_pen/sing_pen reuse
# the existing dmax/dsum/margin/singular slots (task book: dmax=branch,
# dsum=path in the ordinary-G meaning); tilt_pref/wrist_twist/clear_pen are
# the new ScorePolicy weights, all default 0 so --IK scoring is unchanged.
WEIGHT_KEYS: tuple[str, ...] = (
    "tilt_pref", "wrist_twist", "branch", "path", "margin_pen", "sing_pen",
    "clear_pen", "opening_pen", "radial_align",
)
_WEIGHT_TO_POLICY: dict[str, str] = {
    "branch": "w_dmax",
    "path": "w_dsum",
    "margin_pen": "w_margin",
    "sing_pen": "w_singular",
    "tilt_pref": "w_tilt_pref",
    "wrist_twist": "w_wrist_twist",
    "clear_pen": "w_clear_pen",
    "opening_pen": "w_opening_pen",
    "radial_align": "w_radial_align",
}

FAMILIES = ("top", "oblique", "side")

# clear_pen normalisation: finger_low_above_table_m / this reference, clipped
# to [0,1]. 2 cm = "plenty of clearance" for a finger above the table; the
# absolute scale only matters relative to the other weights, which are all
# yaml-tunable (no labelled data — see delivery notes).
CLEAR_REF_M = 0.02


@dataclass
class AttitudeConfig:
    """Parsed grasp_pipeline.grasp.attitude_select block."""

    mode: str = "legacy"                    # legacy | scored
    side_min_tilt_deg: float = 60.0         # family boundary (report/weights only)
    ik_margin_deg: float = 10.0             # joint-limit margin for candidate IK
    param_sweep: Optional[dict[str, Any]] = None
    weights: dict[str, float] = field(default_factory=dict)   # resolved WEIGHT_KEYS terms
    presets: dict[str, dict[str, float]] = field(default_factory=dict)
    finger_half_thickness_m: Optional[float] = None  # null = unmeasured -> top only
    servo_non_top: bool = False             # allow servo/wrap on non-top (default skip)
    failed_mode: str = "penalize"           # penalize | exclude (ik_plan convention)
    failed_penalty: float = 5.0
    sv_ref: float = 0.15                    # ScorePolicy.sv_ref for sing_pen
    top_k_report: int = 8                   # candidates printed/written per G
    post_grasp_lift: bool = True            # non-top: lift straight up before ready
    # --- --side safety layer (GRASP_SIDE_FLAG_SWE) ---
    side_extra_clearance_m: Optional[float] = None  # extra table margin; null = base thresholds
    side_confirm: bool = True               # human confirm before any lateral motion
    side_fallback: str = "top"              # top | reject — no feasible lateral candidate
    # --- 20261128-01 fused launch profile (--legacy escape hatch) ---
    active_preset: str = "prefer_side"      # preset name apply_side_preset resolved ("auto" = fused multi-IK)
    top_fast_exec: bool = False             # auto preset: top winners reuse joint PTP outbound + blended return
    cpp_batch_eval: bool = False            # 20261130-03 T5: C++ evaluateCandidatesBatch opt-in
    # --- 20261208-03c T2: Antipodal 6-DoF local-surface grasp candidates
    # (Phase 1 — pure-Python L1 local_surface_3d; bound to mode=="scored":
    # a True flag under mode:legacy raises at parse, never a silent no-op) ---
    grasp_3d_enabled: bool = False
    grasp_3d_roi_voxel_size_m: float = 0.002
    grasp_3d_roi_grid_dim: int = 80
    grasp_3d_friction_cos_min: float = 0.88
    grasp_3d_max_candidates: int = 48
    grasp_3d_coal_filter: bool = True
    # --- 20261128-02 VLM soft biases (grasp_vlm_advisor.apply_vlm_advice_to_
    # att_cfg writes these on a per-G copy; all defaults inert -> bit-identical) ---
    target_tilt_deg: Optional[float] = None      # continuous tilt anchor (deg from vertical)
    tilt_target_weight: float = 0.0
    preferred_heading_sign: int = 0               # -1 left / +1 right / 0 none
    heading_pref_weight: float = 0.0
    preferred_open_axis: Optional[str] = None     # "short" | "long" | None
    open_axis_pref_weight: float = 0.0


def _weight_dict(raw: Any, where: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ValueError(f"attitude_select.{where} must be a mapping of the {len(WEIGHT_KEYS)} weight keys")
    missing = [k for k in WEIGHT_KEYS if k not in raw]
    extra = [k for k in raw if k not in WEIGHT_KEYS]
    if missing or extra:
        raise ValueError(
            f"attitude_select.{where} needs exactly {list(WEIGHT_KEYS)}; "
            f"missing={missing} unknown={extra}")
    out: dict[str, float] = {}
    for k in WEIGHT_KEYS:
        v = raw[k]
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) \
                or not math.isfinite(float(v)):
            raise ValueError(f"attitude_select.{where}.{k} must be a finite number")
        out[k] = float(v)
    return out


def _range_spec(raw: Any, key: str, where: str) -> list[float]:
    """[lo, hi, step] -> inclusive value list (same convention as
    ik_plan._sweep_values)."""
    if not (isinstance(raw, (list, tuple)) and len(raw) == 3):
        raise ValueError(f"attitude_select.{where}.{key} must be [lo, hi, step]")
    lo, hi, st = (float(v) for v in raw)
    if st <= 0.0 or lo > hi:
        raise ValueError(f"attitude_select.{where}.{key} needs lo<=hi, step>0")
    n = int(round((hi - lo) / st))
    return [round(lo + i * st, 6) for i in range(n + 1)]


def parse_attitude_config(grasp_cfg: Optional[dict[str, Any]]) -> Optional[AttitudeConfig]:
    """Parse grasp_pipeline.grasp.attitude_select. Returns None when the block
    is absent (legacy). mode:scored with missing/illegal fields -> ValueError
    at startup, never silently treated as 0."""
    raw = (grasp_cfg or {}).get("attitude_select")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("grasp_pipeline.grasp.attitude_select must be a mapping")
    mode = str(raw.get("mode", "legacy")).strip().lower()
    if mode not in ("legacy", "scored"):
        raise ValueError(f"attitude_select.mode must be legacy|scored, got {mode!r}")
    cfg = AttitudeConfig(mode=mode)
    # 20261208-03c T2: grasp_3d binding is parsed BEFORE the legacy early
    # return — grasp_3d_enabled=True under mode:legacy must raise, never
    # degrade into a silent no-op (--grasp-3d arms mode==scored in memory
    # via apply_side_preset first).
    g3 = raw.get("grasp_3d_enabled", False)
    if not isinstance(g3, bool):
        raise ValueError(
            f"attitude_select.grasp_3d_enabled must be true|false, got {g3!r}")
    if g3 and mode != "scored":
        raise ValueError(
            "attitude_select.grasp_3d_enabled=True requires mode=='scored' — "
            "a legacy-mode block must never silently no-op")
    cfg.grasp_3d_enabled = bool(g3)
    if mode == "legacy":
        return cfg

    cfg.side_min_tilt_deg = float(raw.get("side_min_tilt_deg", 60.0))
    if not (0.0 < cfg.side_min_tilt_deg <= 90.0):
        raise ValueError("attitude_select.side_min_tilt_deg must be in (0, 90]")
    cfg.ik_margin_deg = float(raw.get("ik_margin_deg", 10.0))
    if cfg.ik_margin_deg <= 0.0:
        raise ValueError("attitude_select.ik_margin_deg must be > 0")

    presets_raw = raw.get("presets") or {}
    if not isinstance(presets_raw, dict):
        raise ValueError("attitude_select.presets must be a mapping name -> weights")
    cfg.presets = {str(n): _weight_dict(w, f"presets.{n}") for n, w in presets_raw.items()}

    w = raw.get("weights")
    if isinstance(w, str):
        if w not in cfg.presets:
            raise ValueError(f"attitude_select.weights names unknown preset {w!r}")
        w = cfg.presets[w]
    cfg.weights = _weight_dict(w, "weights")

    ps = raw.get("param_sweep")
    if ps is not None:
        if not isinstance(ps, dict):
            raise ValueError("attitude_select.param_sweep must be a mapping")
        axes = ps.get("open_axes")
        if not (isinstance(axes, (list, tuple)) and axes
                and all(str(a).lower() in ("short", "long") for a in axes)):
            raise ValueError("attitude_select.param_sweep.open_axes must be a non-empty subset of [short, long]")
        # 2026-11-22 --side task book T2: optional per-sweep pregrasp offset
        # (null = ctx.pregrasp_offset_m) and horizontal forward push along
        # the infeed axis (default 0.0 = legacy bit-identical poses).
        pre_off = ps.get("pregrasp_offset_m", None)
        if pre_off is not None:
            if isinstance(pre_off, bool) or not isinstance(pre_off, (int, float)) \
                    or not math.isfinite(float(pre_off)) or float(pre_off) <= 0.0:
                raise ValueError(
                    "attitude_select.param_sweep.pregrasp_offset_m must be "
                    "null or a finite number > 0")
            pre_off = float(pre_off)
        fwd_push = ps.get("forward_push_m", 0.0)
        if fwd_push is None or isinstance(fwd_push, bool) \
                or not isinstance(fwd_push, (int, float)) \
                or not math.isfinite(float(fwd_push)) or float(fwd_push) < 0.0:
            raise ValueError(
                "attitude_select.param_sweep.forward_push_m must be a "
                "finite number >= 0 (absent = 0.0)")
        # 2026-11-23 Phase-3 T4: gray-rollout front-face-clearance adaptive
        # retraction. pregrasp_front_clear_m null = OFF — iter_param_candidates
        # then passes the static pregrasp_offset_m to _poses_for_rotation
        # bit-identically. Bounds parse-strict like the other offsets.
        front_clear = ps.get("pregrasp_front_clear_m", None)
        if front_clear is not None:
            if isinstance(front_clear, bool) or not isinstance(front_clear, (int, float)) \
                    or not math.isfinite(float(front_clear)) or float(front_clear) <= 0.0:
                raise ValueError(
                    "attitude_select.param_sweep.pregrasp_front_clear_m must be "
                    "null or a finite number > 0")
            front_clear = float(front_clear)
        off_min = ps.get("pregrasp_offset_min_m", 0.048)
        if off_min is None or isinstance(off_min, bool) \
                or not isinstance(off_min, (int, float)) \
                or not math.isfinite(float(off_min)) or float(off_min) <= 0.0:
            raise ValueError(
                "attitude_select.param_sweep.pregrasp_offset_min_m must be a "
                "finite number > 0 (absent = 0.048)")
        hb_min = ps.get("pregrasp_high_block_min_m", 0.052)
        if hb_min is None or isinstance(hb_min, bool) \
                or not isinstance(hb_min, (int, float)) \
                or not math.isfinite(float(hb_min)) or float(hb_min) <= 0.0:
            raise ValueError(
                "attitude_select.param_sweep.pregrasp_high_block_min_m must be "
                "a finite number > 0 (absent = 0.052)")
        cfg.param_sweep = {
            "tilt_deg": _range_spec(ps.get("tilt_deg"), "tilt_deg", "param_sweep"),
            "heading_offset_deg": _range_spec(ps.get("heading_offset_deg"), "heading_offset_deg", "param_sweep"),
            "open_axes": [str(a).lower() for a in axes],
            "try_inward": bool(ps.get("try_inward", False)),
            "pregrasp_offset_m": pre_off,
            "forward_push_m": float(fwd_push),
            "pregrasp_front_clear_m": front_clear,
            "pregrasp_offset_min_m": float(off_min),
            "pregrasp_high_block_min_m": float(hb_min),
            # 2026-11-22 --side S6 task book T2: optional fallback heading
            # sweep — appended ONLY when the main pool produced no feasible
            # non-top "short" candidate (select_attitude_grasp). None =
            # absent, legacy configs stay bit-identical.
            "fallback_heading_offset_deg": (
                None
                if ps.get("fallback_heading_offset_deg", None) is None
                else _range_spec(
                    ps.get("fallback_heading_offset_deg"),
                    "fallback_heading_offset_deg",
                    "param_sweep",
                )
            ),
        }

    fht = raw.get("finger_half_thickness_m", None)
    if fht is not None:
        fht = float(fht)
        if not (fht > 0.0):
            raise ValueError("attitude_select.finger_half_thickness_m must be > 0 when set")
    cfg.finger_half_thickness_m = fht

    cfg.servo_non_top = bool(raw.get("servo_non_top", False))
    cfg.failed_mode = str(raw.get("failed_mode", "penalize")).strip().lower()
    if cfg.failed_mode not in ("penalize", "exclude"):
        raise ValueError("attitude_select.failed_mode must be penalize|exclude")
    cfg.failed_penalty = float(raw.get("failed_penalty", 5.0))
    cfg.sv_ref = float(raw.get("sv_ref", 0.15))
    if cfg.sv_ref <= 0.0:
        raise ValueError("attitude_select.sv_ref must be > 0")
    cfg.top_k_report = int(raw.get("top_k_report", 8))
    cfg.post_grasp_lift = bool(raw.get("post_grasp_lift", True))

    # --side layer fields: absent -> documented default; explicit null or an
    # illegal value -> ValueError (never silently 0/guess).
    sec = raw.get("side_extra_clearance_m", None)
    if sec is not None:
        if isinstance(sec, bool) or not isinstance(sec, (int, float)) \
                or not math.isfinite(float(sec)) or float(sec) < 0.0:
            raise ValueError(
                "attitude_select.side_extra_clearance_m must be null or a "
                "finite number >= 0")
        sec = float(sec)
    cfg.side_extra_clearance_m = sec
    sc = raw.get("side_confirm", True)
    if sc is None or not isinstance(sc, bool):
        raise ValueError("attitude_select.side_confirm must be true|false")
    cfg.side_confirm = bool(sc)
    sf = raw.get("side_fallback", "top")
    if sf is None:
        raise ValueError("attitude_select.side_fallback must be top|reject")
    sf = str(sf).strip().lower()
    if sf not in ("top", "reject"):
        raise ValueError(f"attitude_select.side_fallback must be top|reject, got {sf!r}")
    cfg.side_fallback = sf

    # 20261128-01 fused launch profile: active_preset records which preset
    # apply_side_preset resolved ("prefer_side" default keeps the legacy
    # fallback semantics; "auto" = fused multi-IK where a top winner is a
    # legitimate scored outcome, never a lateral fallback). Explicit null /
    # empty -> ValueError, never silently guessed.
    ap = raw.get("active_preset", "prefer_side")
    if ap is None:
        raise ValueError("attitude_select.active_preset must be a non-empty string")
    cfg.active_preset = str(ap).strip()
    if not cfg.active_preset:
        raise ValueError("attitude_select.active_preset must be a non-empty string")
    cfg.top_fast_exec = bool(raw.get("top_fast_exec", False))
    cbe = raw.get("cpp_batch_eval", False)
    if not isinstance(cbe, bool):
        raise ValueError(f"attitude_select.cpp_batch_eval must be true|false, got {cbe!r}")
    cfg.cpp_batch_eval = bool(cbe)

    # 20261208-03c T2: antipodal pool params — strict bounds like the rest
    # (parsed whenever the block is scored, even while the flag is off, so
    # a malformed value can never hide behind the kill switch).
    gs = raw.get("grasp_3d_roi_voxel_size_m", 0.002)
    if gs is None or isinstance(gs, bool) or not isinstance(gs, (int, float)) \
            or not math.isfinite(float(gs)) or not (0.001 <= float(gs) <= 0.01):
        raise ValueError(
            "attitude_select.grasp_3d_roi_voxel_size_m must be a finite "
            "number in [0.001, 0.01]")
    cfg.grasp_3d_roi_voxel_size_m = float(gs)
    gd = raw.get("grasp_3d_roi_grid_dim", 80)
    if isinstance(gd, bool) or not isinstance(gd, int) or not (16 <= int(gd) <= 160):
        raise ValueError(
            "attitude_select.grasp_3d_roi_grid_dim must be an int in [16, 160]")
    cfg.grasp_3d_roi_grid_dim = int(gd)
    fc = raw.get("grasp_3d_friction_cos_min", 0.88)
    if fc is None or isinstance(fc, bool) or not isinstance(fc, (int, float)) \
            or not math.isfinite(float(fc)) or not (0.0 < float(fc) <= 1.0):
        raise ValueError(
            "attitude_select.grasp_3d_friction_cos_min must be a finite "
            "number in (0, 1]")
    cfg.grasp_3d_friction_cos_min = float(fc)
    mc = raw.get("grasp_3d_max_candidates", 48)
    if isinstance(mc, bool) or not isinstance(mc, int) or int(mc) <= 0:
        raise ValueError(
            "attitude_select.grasp_3d_max_candidates must be an int > 0")
    cfg.grasp_3d_max_candidates = int(mc)
    cf = raw.get("grasp_3d_coal_filter", True)
    if not isinstance(cf, bool):
        raise ValueError(
            f"attitude_select.grasp_3d_coal_filter must be true|false, got {cf!r}")
    cfg.grasp_3d_coal_filter = bool(cf)
    return cfg


def to_score_policy(cfg: AttitudeConfig) -> ScorePolicy:
    """Map the operator-facing weight names onto ScorePolicy fields."""
    p = ScorePolicy()
    for term, w in cfg.weights.items():
        setattr(p, _WEIGHT_TO_POLICY[term], float(w))
    p.failed_mode = cfg.failed_mode
    p.failed_penalty = cfg.failed_penalty
    p.sv_ref = cfg.sv_ref
    # 20261128-02 VLM soft biases: inert (weight 0 / target None) unless a
    # per-G effective AttitudeConfig carried them in.
    p.w_tilt_target = float(getattr(cfg, "tilt_target_weight", 0.0) or 0.0)
    p.tilt_target_deg = getattr(cfg, "target_tilt_deg", None)
    p.w_heading_pref = float(getattr(cfg, "heading_pref_weight", 0.0) or 0.0)
    p.heading_pref_sign = int(getattr(cfg, "preferred_heading_sign", 0) or 0)
    p.w_open_axis_pref = float(getattr(cfg, "open_axis_pref_weight", 0.0) or 0.0)
    p.open_axis_pref = getattr(cfg, "preferred_open_axis", None)
    return p


def apply_side_preset(grasp_cfg: Optional[dict[str, Any]], *,
                      bias: float = 1.0,
                      preset: str = "prefer_side") -> None:
    """``--side`` CLI override (scripts/main.py): force ``attitude_select``
    into scored mode weighted by the yaml ``presets.<preset>`` — IN MEMORY
    ONLY, the config file is never rewritten.

    ``preset`` (20261128-01) selects the weight preset: ``"prefer_side"``
    keeps the legacy lateral preference; ``"auto"`` is the fused default —
    unified top/oblique/side scoring that also arms ``top_fast_exec`` so a
    top winner reuses the joint-PTP outbound and blended return legs.

    ``bias`` (--side-bias, default 1.0, range [0, 5]) amplifies ONLY the
    ``tilt_pref`` weight; every other weight keeps its preset value.

    Every missing or illegal field raises ValueError (unknown/malformed
    preset, null finger_half_thickness_m, failed scored-mode parse); the
    caller treats that as a startup refusal BEFORE any hardware init."""
    if not isinstance(grasp_cfg, dict):
        raise ValueError("grasp_pipeline.grasp must be a mapping for --side")
    bias = float(bias)
    if not (0.0 <= bias <= 5.0):
        raise ValueError(f"--side-bias must be in [0, 5], got {bias}")
    preset = str(preset)
    raw = grasp_cfg.get("attitude_select")
    if not isinstance(raw, dict):
        raise ValueError(
            "--side requires grasp_pipeline.grasp.attitude_select "
            "(block missing or not a mapping)")
    presets = raw.get("presets")
    preset_w = presets.get(preset) if isinstance(presets, dict) else None
    if not isinstance(preset_w, dict):
        raise ValueError(
            f"--side: attitude_select.presets.{preset} is missing — "
            "define the preset weights in config/default.yaml first")
    if raw.get("finger_half_thickness_m", None) is None:
        raise ValueError(
            "--side: attitude_select.finger_half_thickness_m is null — "
            "measure the finger half-thickness along tool-z with calipers "
            "and fill it into config/default.yaml (no default is assumed)")
    weights = dict(preset_w)
    weights["tilt_pref"] = float(weights.get("tilt_pref", 0.0)) * bias
    merged = dict(raw)
    merged["mode"] = "scored"
    merged["weights"] = weights
    merged["active_preset"] = preset
    if preset == "auto":
        merged["top_fast_exec"] = True
    # Validate the would-be config through the real parser BEFORE mutating,
    # so a refused --side leaves cfg exactly as loaded.
    parse_attitude_config({"attitude_select": merged})
    raw["mode"] = "scored"
    raw["weights"] = weights
    raw["active_preset"] = preset
    if preset == "auto":
        raw["top_fast_exec"] = True


def family_of(tilt_deg: float, side_min_tilt_deg: float) -> str:
    """top | oblique | side from the tilt-from-vertical angle alone.

    Symmetric split on the single configured threshold: tilt <= 90-side_min
    is 'top' (the legacy downward-grasp regime), tilt >= side_min is 'side'
    (truly lateral), between is 'oblique'. Reporting/weighting label only —
    never a hard geometry branch."""
    if tilt_deg >= float(side_min_tilt_deg):
        return "side"
    if tilt_deg <= 90.0 - float(side_min_tilt_deg):
        return "top"
    return "oblique"


def is_non_top(family: str) -> bool:
    return family in ("oblique", "side")


def servo_allowed(cfg: AttitudeConfig, family: str) -> bool:
    """Visual servo / wrap check / retry tilt compensation are vertical-
    attitude machinery; non-top families skip them unless the operator sets
    attitude_select.servo_non_top."""
    return family == "top" or bool(cfg.servo_non_top)


def lift_after_grasp(cfg: AttitudeConfig, family: str) -> bool:
    """Non-top grasps rise straight up before the return-ready leg so the
    held block cannot drag across the table (attitude_select.post_grasp_lift)."""
    return is_non_top(family) and bool(cfg.post_grasp_lift)


# ---------------------------------------------------------------------------
# Candidate pool
# ---------------------------------------------------------------------------

@dataclass
class AttitudeCandidate:
    """One fully-resolved grasp proposal (any source)."""

    source: str                     # "steepest" | "param" | "antipodal_3d" | template name
    source_kind: str                # "steepest" | "param" | "template" | "antipodal" (20261208-03c)
    variant_key: str
    order: int                      # generation order — stable tie-break
    family: str
    tilt_deg: float                 # tilt from vertical
    heading_offset_deg: float       # lean azimuth offset from the outward perpendicular
    open_axis: str                  # "short" | "long" | ""
    dir_label: str                  # "outward" | "inward" | ""
    T_grasp: Optional[np.ndarray]
    T_pre: Optional[np.ndarray]     # nominal pregrasp (templates may shrink at validation)
    prior_q: Optional[np.ndarray]   # taught config prior (templates only)
    pregrasp_offset_m: float        # nominal back-off along -tool_x
    pre_min_m: float                # shortest allowed back-off (templates: top-clear rule)
    pose_info: dict[str, Any] = field(default_factory=dict)
    template: Any = None            # IKTemplate for template candidates
    frame_z_top: Optional[float] = None


@dataclass
class AttitudeContext:
    """Everything candidate generation/validation needs, assembled by the
    caller from the same measurements build_base_frame_grasp reports."""

    target: np.ndarray              # (3,) measured object top centre, base frame
    open_xy: np.ndarray             # (3,) unit object short axis projected to base XY
    j1_azimuth: float               # rad
    z_floor_m: float                # table_z_eff + fingertip_clearance (pre-fingertip term)
    min_base_z_m: float
    fingertip_clearance_m: float
    pregrasp_offset_m: float
    insertion_depth_m: float
    fingertip_beyond_tcp_m: float
    grasp: Any                      # GraspPose-like (jaw_width_m / object_length_m)
    table_z_fn: Callable[[float, float], float]
    z_top: float                    # measured block-top z (height-band checks)
    block_frame: Optional[dict[str, Any]]
    ik_cfg: dict[str, Any]
    finger: FingerGeom
    max_open_m: float               # steepest_max_open_m (long-axis gate)
    steepest_max_tilt_deg: float
    steepest_step_deg: float
    steepest_square_ratio: float
    max_joint_vel: float | np.ndarray   # scalar uniform cap or per-joint (6,) array
    clearance_m: float = 0.005
    max_raise_m: float = 0.015
    pre_top_clear_m: float = 0.008
    # J1 angle (rad) needed to face the target (j1_needed_rad on its xy).
    # Drives the alternative taught seed in _try_ik; None disables it.
    j1_needed_rad: Optional[float] = None
    # 20261208-03c T2: local surface cloud for the antipodal source — base
    # frame (N,3) from vision_cloud_math.mask_cloud_base on THIS detection,
    # assembled in _ctx_from_legacy_info (no grasp_flow/base_frame_grasp
    # signature changes). None disables iter_antipodal_candidates.
    local_points_base: Optional[np.ndarray] = None
    cam_origin_base: Optional[np.ndarray] = None
    log: Callable[..., Any] = print


def _perp_xy(v: np.ndarray) -> np.ndarray:
    return np.array([-float(v[1]), float(v[0]), 0.0])


def _axis_outward_az(oxy: np.ndarray, j1_azimuth: float) -> float:
    """Perpendicular-to-open-axis lean azimuth on the side away from the base
    (same rule as _solve_steepest: closer to the J1/radial azimuth)."""
    th = math.atan2(float(oxy[1]), float(oxy[0]))
    return min((th - math.pi / 2.0, th + math.pi / 2.0),
               key=lambda c: abs(_ang_diff(c, j1_azimuth)))


def _axis_inward_az(oxy: np.ndarray, j1_azimuth: float, outward: float) -> float:
    th = math.atan2(float(oxy[1]), float(oxy[0]))
    return th + math.pi / 2.0 if abs(_ang_diff(outward, th - math.pi / 2.0)) < 1e-9 else th - math.pi / 2.0


def _heading_rel(psi: float, outward_az: float) -> float:
    """Lean azimuth expressed as an offset from the outward perpendicular,
    wrapped to [-180, 180]."""
    return float(math.degrees(_ang_diff(psi, outward_az)))


def _candidate_from_pose(
    *,
    source: str,
    source_kind: str,
    variant_key: str,
    order: int,
    cfg: AttitudeConfig,
    tilt_deg: float,
    heading_offset_deg: float,
    open_axis: str,
    dir_label: str,
    R: np.ndarray,
    T_g: np.ndarray,
    T_p: np.ndarray,
    prior_q: Optional[np.ndarray],
    pregrasp_offset_m: float,
    pre_min_m: float,
    pose_info: Optional[dict[str, Any]] = None,
    template: Any = None,
    frame_z_top: Optional[float] = None,
) -> AttitudeCandidate:
    return AttitudeCandidate(
        source=source, source_kind=source_kind, variant_key=variant_key,
        order=order, family=family_of(tilt_deg, cfg.side_min_tilt_deg),
        tilt_deg=float(tilt_deg), heading_offset_deg=float(heading_offset_deg),
        open_axis=open_axis, dir_label=dir_label,
        T_grasp=T_g, T_pre=T_p, prior_q=prior_q,
        pregrasp_offset_m=float(pregrasp_offset_m), pre_min_m=float(pre_min_m),
        pose_info=dict(pose_info or {}), template=template,
        frame_z_top=frame_z_top)


def _fht_m(ctx: AttitudeContext, cfg: AttitudeConfig) -> float:
    """Floor-clearance finger half-thickness (T2-A): the measured
    attitude_select value when set; otherwise the ik_candidates
    FingerGeom thickness the ctx already carries. Vertical poses see
    ~0 contribution either way (|tool_z.z| ~ 0)."""
    if cfg.finger_half_thickness_m is not None:
        return float(cfg.finger_half_thickness_m)
    return float(ctx.finger.half_thickness_m)


def iter_steepest_candidates(ctx: AttitudeContext, cfg: AttitudeConfig) -> Iterator[AttitudeCandidate]:
    """The legacy steepest enumeration as pool members (source 'steepest').

    Same poses, same order as _solve_steepest — under tilt-only weights the
    argmin reproduces the legacy first-feasible pick exactly."""
    order = 0
    for pose in _iter_steepest_poses(
            ctx.target, ctx.open_xy, ctx.grasp,
            j1_azimuth=ctx.j1_azimuth,
            pregrasp_offset_m=ctx.pregrasp_offset_m,
            insertion_depth_m=ctx.insertion_depth_m,
            z_floor_m=ctx.z_floor_m,
            fingertip_beyond_tcp_m=ctx.fingertip_beyond_tcp_m,
            finger_half_thickness_m=_fht_m(ctx, cfg),
            max_tilt_deg=ctx.steepest_max_tilt_deg,
            step_deg=ctx.steepest_step_deg,
            square_ratio=ctx.steepest_square_ratio,
            max_open_m=ctx.max_open_m):
        outward_az = _axis_outward_az(pose["open_xy"], ctx.j1_azimuth)
        # _iter_steepest_poses does not expose psi; outward leans exactly on
        # the outward perpendicular (offset 0) and inward is the opposite
        # perpendicular (offset 180).
        head = 0.0 if pose["dir"] == "outward" else 180.0
        yield _candidate_from_pose(
            source="steepest", source_kind="steepest",
            variant_key=f"steepest|t{pose['tilt_deg']:.1f}|{pose['axis']}|{pose['dir']}",
            order=order, cfg=cfg,
            tilt_deg=pose["tilt_deg"], heading_offset_deg=head,
            open_axis=pose["axis"], dir_label=pose["dir"],
            R=pose["R"], T_g=pose["T_g"], T_p=pose["T_p"],
            prior_q=None,
            pregrasp_offset_m=ctx.pregrasp_offset_m,
            pre_min_m=ctx.pregrasp_offset_m,
            pose_info={"floor_z": pose["floor_z"], "z_clamped": pose["clamped"],
                       "raw_pz": pose["raw_pz"]})
        order += 1


def iter_template_candidates(ctx: AttitudeContext, cfg: AttitudeConfig) -> Iterator[AttitudeCandidate]:
    """Taught --IK templates expanded by TemplateSweepSource (arbitrary
    names, arbitrary count — no template-name strings in code)."""
    frame = ctx.block_frame
    if frame is None:
        return
    templates = load_templates(ctx.ik_cfg)
    src = TemplateSweepSource(
        templates, table_z_fn=ctx.table_z_fn, finger=ctx.finger,
        clearance_m=ctx.clearance_m, max_raise_m=ctx.max_raise_m)
    order = 0
    for gc in src.generate(frame):
        tpl = gc.template
        tilt_deg = 90.0 - float(tpl.tilt_below_horizontal_deg)
        T_g = gc.T_grasp
        if T_g is None:
            yield _candidate_from_pose(
                source=tpl.name, source_kind="template",
                variant_key=gc.variant_key, order=order, cfg=cfg,
                tilt_deg=tilt_deg, heading_offset_deg=float(tpl.heading_offset_deg),
                open_axis="", dir_label="", R=None, T_g=None, T_p=None,
                prior_q=gc.prior_q,
                pregrasp_offset_m=ctx.pregrasp_offset_m,
                pre_min_m=ctx.pregrasp_offset_m,
                pose_info=dict(gc.pose_info), template=tpl,
                frame_z_top=(float(frame["z_top"]) if frame.get("z_top") is not None else None))
            order += 1
            continue
        pre_off = ctx.pregrasp_offset_m if tpl.pregrasp_offset_m is None else float(tpl.pregrasp_offset_m)
        # plan_candidate's rule: vertical approaches may shorten the pregrasp
        # but the fingertips must stay pre_top_clear above the block top;
        # side approaches keep the full offset.
        pre_min = pre_off
        if not tpl.is_side:
            tip_low = float(np.min((ctx.finger.points_local() @ T_g[:3, :3].T)[:, 2])) + float(T_g[2, 3])
            pre_min = min(pre_off, max(0.0, float(frame["z_top"]) + ctx.pre_top_clear_m - tip_low))
        # Nominal T_pre at the FULL offset; validation shrinks it toward
        # pre_min exactly like plan_candidate when the IK chain demands.
        T_p = _pre_from_grasp(T_g, pre_off)
        yield _candidate_from_pose(
            source=tpl.name, source_kind="template",
            variant_key=gc.variant_key, order=order, cfg=cfg,
            tilt_deg=tilt_deg, heading_offset_deg=float(tpl.heading_offset_deg),
            open_axis=tpl.approach_axis if tpl.approach_axis != "vertical" else "",
            dir_label="", R=T_g[:3, :3], T_g=T_g, T_p=T_p,
            prior_q=gc.prior_q,
            pregrasp_offset_m=pre_off, pre_min_m=pre_min,
            pose_info=dict(gc.pose_info), template=tpl,
            frame_z_top=(float(frame["z_top"]) if frame.get("z_top") is not None else None))
        order += 1


def _pre_from_grasp(T_g: np.ndarray, offset_m: float) -> np.ndarray:
    T_p = np.eye(4)
    T_p[:3, :3] = T_g[:3, :3]
    T_p[:3, 3] = T_g[:3, 3] - T_g[:3, 0] * float(offset_m)
    return T_p


def compute_adaptive_pregrasp_offset_m(
    *,
    default_offset_m: float,
    front_clear_m: Optional[float],
    tilt_rad: float,
    heading_offset_rad: float,
    open_axis: str,
    jaw_width_m: Optional[float],
    object_length_m: Optional[float],
    block_height_m: Optional[float] = None,
    forward_push_m: float = 0.0,
    fingertip_beyond_tcp_m: float = 0.0,
    finger_half_thickness_m: float = 0.008,
    offset_min_m: float = 0.048,
    high_block_min_m: float = 0.052,
) -> float:
    """2026-11-23 Phase-3 T4 gray rollout: per-candidate pregrasp back-off
    derived from the SAME infeed/front-face geometry _poses_for_rotation
    realises, hard-clipped to [offset_min, default_offset_m] — never above
    the nominal 0.062 m, never below 0.048 m.

    The approach ray descends at ``tilt_rad`` from vertical; before the
    fingertip lands the finger slab must clear the block's front face by
    ``front_clear_m``. a_in is the block half-extent along the infeed
    (narrow axis when the jaw opens on the long edge), a_open the jaw-open
    half-extent; the heading offset rotates them in the infeed plane:
        a_proj = a_in*|cos dpsi| + a_open*|sin dpsi|
        d_raw  = d_push + d_tip
                 + (a_proj + c_front + h_thk*cos th)/sin th
    Tall blocks (height > 0.050 m) raise the floor to high_block_min_m.
    front_clear_m=None, missing/non-positive dims, or sin(tilt)<=0.2 all
    return ``default_offset_m`` — the gray-off path is bit-identical to
    the fixed-offset code it replaced.
    """
    if front_clear_m is None:
        return float(default_offset_m)
    try:
        jw = None if jaw_width_m is None else float(jaw_width_m)
        ol = None if object_length_m is None else float(object_length_m)
    except (TypeError, ValueError):
        return float(default_offset_m)
    if (jw is None or ol is None or not math.isfinite(jw)
            or not math.isfinite(ol) or jw <= 0.0 or ol <= 0.0
            or math.sin(float(tilt_rad)) <= 0.2):
        return float(default_offset_m)
    if open_axis == "long":
        a_in, a_open = 0.5 * min(jw, ol), 0.5 * max(jw, ol)
    elif open_axis == "short":
        a_in, a_open = 0.5 * max(jw, ol), 0.5 * min(jw, ol)
    else:
        return float(default_offset_m)
    dpsi = abs(float(heading_offset_rad))
    a_proj = a_in * abs(math.cos(dpsi)) + a_open * abs(math.sin(dpsi))
    th = float(tilt_rad)
    d_raw = (float(forward_push_m) + float(fingertip_beyond_tcp_m)
             + (a_proj + float(front_clear_m)
                + float(finger_half_thickness_m) * math.cos(th))
             / math.sin(th))
    lo = float(offset_min_m)
    if block_height_m is not None and float(block_height_m) > 0.050:
        lo = max(lo, float(high_block_min_m))
    return float(np.clip(d_raw, lo, float(default_offset_m)))


def compute_direct_landing_backoff_m(
    *,
    d_cand_m: float,
    tilt_rad: float,
    heading_offset_rad: float,
    open_axis: str,
    jaw_width_m: Optional[float] = None,
    object_length_m: Optional[float] = None,
    block_height_m: Optional[float] = None,
    forward_push_m: float = 0.0,
    fingertip_beyond_tcp_m: float = 0.0,
    finger_half_thickness_m: float = 0.008,
    front_clear_m: float = 0.020,
    land_max_m: float = 0.076,
    reachable_fn: Optional[Callable[[float], bool]] = None,
) -> tuple[float, float]:
    """2026-11-23 Phase-4 T3 (j1_aim_direct Step 3): the SAFE landing
    back-off d_land for the single direct joint-PTP drop.

    The direct chain skips the 35° observe waypoint, so the drop starts
    from the high Ready pose — residual depth error on a long front face
    could clip the leading edge mid-descent. d_land therefore widens the
    front-face clearance to ``front_clear_m`` (>= 20 mm) through the same
    compute_adaptive_pregrasp_offset_m geometry the Phase-3B adaptive
    pregrasp uses, hard-clipped to ``[max(d_cand, 0.058), land_max_m]``
    (tall blocks floor at ``max(d_cand, 0.062)``). The extra margin is
    purely deterministic geometry — S6 later merges the identical scalar
    ``extra_backoff_m = d_land - d_cand`` into its align move so the S7
    push-in keeps the standard <=62 mm stroke.

    ``reachable_fn(d_m) -> bool`` probes IK + _home_leg_clearance per
    candidate; the ladder ``[d_want, 0.5*(d_want+d_cand), d_cand]`` returns
    the FIRST reachable pair ``(d_land, extra_backoff_m)`` — a widened
    margin must never kill an edge-reachable block. None -> trust d_want.
    """
    d_cand = float(d_cand_m)
    d_want = float(compute_adaptive_pregrasp_offset_m(
        default_offset_m=float(land_max_m),
        front_clear_m=float(front_clear_m),
        tilt_rad=float(tilt_rad),
        heading_offset_rad=float(heading_offset_rad),
        open_axis=str(open_axis),
        jaw_width_m=jaw_width_m,
        object_length_m=object_length_m,
        block_height_m=block_height_m,
        forward_push_m=float(forward_push_m),
        fingertip_beyond_tcp_m=float(fingertip_beyond_tcp_m),
        finger_half_thickness_m=float(finger_half_thickness_m),
        offset_min_m=max(d_cand, 0.058),
        high_block_min_m=max(d_cand, 0.062),
    ))
    d_want = float(min(max(d_want, d_cand), float(land_max_m)))
    ladder = [d_want, 0.5 * (d_want + d_cand), d_cand]
    for d in ladder:
        d = float(d)
        if reachable_fn is not None and not bool(reachable_fn(d)):
            continue
        return d, max(0.0, d - d_cand)
    # d_cand itself unreachable -> stay on it (downstream IK gates own the
    # final verdict); extra_backoff collapses to 0 -> legacy geometry.
    return d_cand, 0.0


def iter_param_candidates(
    ctx: AttitudeContext,
    cfg: AttitudeConfig,
    *,
    heads_override: Optional[list[float]] = None,
    axes_override: Optional[list[str]] = None,
    start_order: int = 0,
) -> Iterator[AttitudeCandidate]:
    """Yaml param_sweep grid: tilt-from-vertical x heading offset x open axis
    (x optional inward lean). Independent of any template.

    2026-11-22 --side S6 task book T2: the optional overrides let the
    heading-fallback pass re-issue a supplementary short-axis pool with
    non-zero headings; defaults reproduce the legacy grid bit-identically.
    """
    spec = cfg.param_sweep
    if spec is None:
        return
    tilts = spec["tilt_deg"]
    heads = (
        spec["heading_offset_deg"]
        if heads_override is None
        else [float(h) for h in heads_override]
    )
    axes = (
        spec["open_axes"]
        if axes_override is None
        else [str(a).lower() for a in axes_override]
    )
    try_inward = bool(spec.get("try_inward", False))
    # 2026-11-22 --side task book T2: sweep-local back-off + forward push;
    # absent pregrasp_offset_m falls back to the shared ctx value so legacy
    # sweeps keep their poses bit-identical.
    pre_off = (float(spec["pregrasp_offset_m"])
               if spec.get("pregrasp_offset_m") is not None
               else ctx.pregrasp_offset_m)
    fwd_push = float(spec.get("forward_push_m") or 0.0)
    # 2026-11-23 Phase-3 T4 gray rollout: front_clear None -> the helper
    # returns pre_off for every candidate (poses bit-identical); enabled
    # (0.010) -> per-candidate back-off clipped to [0.048, 0.062].
    front_clear = spec.get("pregrasp_front_clear_m")
    block_h: Optional[float] = None
    if front_clear is not None:
        try:
            tbl = float(ctx.table_z_fn(
                float(ctx.target[0]), float(ctx.target[1])))
            block_h = float(ctx.z_top) - tbl
            if not math.isfinite(block_h):
                block_h = None
        except Exception:
            block_h = None
    # 2026-11-23 Phase-3B T1: block dims for the adaptive back-off prefer the
    # measured 3D top-face rect (same source closing_axis_extent_m uses) so
    # oblique-view 2D foreshortening and upright tall blocks cannot leak the
    # height into the horizontal axes. Detector dims remain the fallback.
    jw_dim = getattr(ctx.grasp, "jaw_width_m", None)
    ol_dim = getattr(ctx.grasp, "object_length_m", None)
    frame = getattr(ctx, "block_frame", None)
    if frame is not None:
        rect = frame.get("top_rect_m") or (0.0, 0.0)
        try:
            r0, r1 = float(rect[0]), float(rect[1])
        except (TypeError, IndexError, ValueError):
            r0, r1 = 0.0, 0.0
        if math.isfinite(r0) and math.isfinite(r1) and r0 > 0.0 and r1 > 0.0:
            jw_dim, ol_dim = float(min(r0, r1)), float(max(r0, r1))
    order = int(start_order)
    for tilt_deg in tilts:
        tilt = math.radians(float(tilt_deg))
        for axis in axes:
            if axis == "short":
                oxy = ctx.open_xy
            else:
                # Same physical gate as the steepest search: closing along
                # the object's long axis needs its length within jaw reach.
                obj_len = float(getattr(ctx.grasp, "object_length_m", 0.0) or 0.0)
                if not (0.0 < obj_len <= ctx.max_open_m):
                    continue
                oxy = _perp_xy(ctx.open_xy)
            outward = _axis_outward_az(oxy, ctx.j1_azimuth)
            inward = _axis_inward_az(oxy, ctx.j1_azimuth, outward)
            dirs = [("outward", outward)] + ([("inward", inward)] if try_inward else [])
            for dir_label, base_az in dirs:
                for head in heads:
                    if abs(tilt) < 1e-12 and (dir_label != "outward" or head != heads[0]):
                        continue  # vertical: azimuth/heading degenerate — one pose
                    psi = base_az + math.radians(float(head))
                    R = canonicalize_parallel_gripper_tcp_rotation(_tilted_rotation(oxy, tilt, psi))
                    cand_pre_off = compute_adaptive_pregrasp_offset_m(
                        default_offset_m=pre_off,
                        front_clear_m=front_clear,
                        tilt_rad=tilt,
                        heading_offset_rad=math.radians(float(head)),
                        open_axis=axis,
                        jaw_width_m=jw_dim,
                        object_length_m=ol_dim,
                        block_height_m=block_h,
                        forward_push_m=fwd_push,
                        fingertip_beyond_tcp_m=float(ctx.fingertip_beyond_tcp_m),
                        finger_half_thickness_m=_fht_m(ctx, cfg),
                        offset_min_m=float(spec.get("pregrasp_offset_min_m") or 0.048),
                        high_block_min_m=float(spec.get("pregrasp_high_block_min_m") or 0.052),
                    )
                    T_g, T_p, T_m, floor_z, clamped, raw_pz = _poses_for_rotation(
                        R, ctx.target,
                        pregrasp_offset_m=cand_pre_off,
                        insertion_depth_m=ctx.insertion_depth_m,
                        z_floor_m=ctx.z_floor_m,
                        fingertip_beyond_tcp_m=ctx.fingertip_beyond_tcp_m,
                        finger_half_thickness_m=_fht_m(ctx, cfg),
                        forward_push_m=fwd_push)
                    yield _candidate_from_pose(
                        source="param", source_kind="param",
                        variant_key=f"param|t{float(tilt_deg):g}|h{float(head):+g}|{axis}|{dir_label}",
                        order=order, cfg=cfg,
                        tilt_deg=float(tilt_deg),
                        heading_offset_deg=_heading_rel(psi, outward),
                        open_axis=axis, dir_label=dir_label,
                        R=R, T_g=T_g, T_p=T_p, prior_q=None,
                        pregrasp_offset_m=cand_pre_off,
                        pre_min_m=cand_pre_off,
                        pose_info={"floor_z": floor_z, "z_clamped": clamped, "raw_pz": raw_pz})
                    order += 1


def _table_plane_for_ctx(ctx: AttitudeContext) -> Optional[tuple]:
    """Affine table plane for the antipodal clearance checks
    (local_surface_3d._plane_nd convention): probe the ctx's table_z_fn
    through cpp_backend.probe_table_plane first; when the fn is
    non-affine fall back to a local least-squares fit around the target —
    same ("plane", n, c) triple probe_table_plane returns."""
    try:
        from . import cpp_backend as _cpb
    except ImportError:  # pragma: no cover
        import cpp_backend as _cpb
    pl = _cpb.probe_table_plane(ctx.table_z_fn)
    if pl is not None:
        return pl
    try:
        t = np.asarray(ctx.target, dtype=np.float64)
        A, b = [], []
        for dx in (-0.05, 0.0, 0.05):
            for dy in (-0.05, 0.0, 0.05):
                x, y = float(t[0] + dx), float(t[1] + dy)
                A.append([x, y, 1.0])
                b.append(float(ctx.table_z_fn(x, y)))
        sol, *_ = np.linalg.lstsq(
            np.asarray(A, dtype=np.float64), np.asarray(b, dtype=np.float64),
            rcond=None)
        return ("plane",
                np.array([sol[0], sol[1], -1.0], dtype=np.float64),
                float(sol[2]))
    except Exception:
        return None


def iter_antipodal_candidates(
    ctx: AttitudeContext, cfg: AttitudeConfig,
) -> Iterator[AttitudeCandidate]:
    """20261208-03c T2: Antipodal 6-DoF candidates from the local surface
    cloud (L1 local_surface_3d, pure-Python Phase 1).

    Runs only when cfg.grasp_3d_enabled AND ctx.local_points_base is
    non-empty; every sampled TCP pose is projected onto the FULL
    AttitudeCandidate schema (tilt/family/heading/open_axis/dir_label/
    T_pre) so downstream scoring, side gates and reporting never special-
    case the source. pose_info["jaw_width_m"] doubles as the exact
    closing-axis extent (closing_axis_extent_m antipodal branch) — the
    measured pair distance needs no 2D rect/open_xy projection."""
    pts = getattr(ctx, "local_points_base", None)
    if not bool(getattr(cfg, "grasp_3d_enabled", False)) \
            or pts is None or len(pts) == 0:
        return
    try:
        from . import local_surface_3d as _ls3d
    except ImportError:  # pragma: no cover
        import local_surface_3d as _ls3d
    log = getattr(ctx, "log", None) or print
    plane = _table_plane_for_ctx(ctx)
    if plane is None:
        log("[Grasp3D] table plane unavailable — antipodal source skipped")
        return
    # Phase 1 feeds the single-frame masked cloud directly; the
    # LocalRoiSurfaceFuser multi-view coverage is exercised offline in
    # scripts/analysis/grasp_3d_antipodal_offline_eval.py (T3).
    normals, _curv = _ls3d.estimate_surface_normals_pca(
        pts, radius_m=0.012, max_k=24,
        view_origin_base=getattr(ctx, "cam_origin_base", None))
    max_jaw = float(ctx.max_open_m)
    if not math.isfinite(max_jaw) or max_jaw <= 0.0:
        max_jaw = 0.085
    cands = _ls3d.sample_antipodal_grasps_6dof(
        pts, normals, plane,
        finger_half_thickness_m=_fht_m(ctx, cfg),
        finger_len_m=float(ctx.finger.finger_len_m),
        finger_half_span_m=float(ctx.finger.half_span_m),
        max_jaw_width_m=max_jaw, min_jaw_width_m=0.008,
        friction_cos_min=float(cfg.grasp_3d_friction_cos_min),
        max_candidates=int(cfg.grasp_3d_max_candidates),
        seed=42, tcp_offset_m=float(ctx.fingertip_beyond_tcp_m))
    if not cands:
        log("[Grasp3D] 点云/摩擦锥约束下无 antipodal 候选 — 回退既有候选池")
        return
    outward_az = _axis_outward_az(ctx.open_xy, ctx.j1_azimuth)
    for i, gc in enumerate(cands):
        T_g = np.asarray(gc["T_tcp"], dtype=np.float64)
        tx = T_g[:3, 0]
        tilt_deg = math.degrees(
            math.acos(min(1.0, max(-1.0, -float(tx[2])))))
        head = _heading_rel(
            math.atan2(float(tx[1]), float(tx[0])), outward_az)
        ty = T_g[:3, 1]
        nrm_xy = float(math.hypot(ty[0], ty[1]))
        axis = ""
        if nrm_xy > 1e-9:
            axis = ("short" if abs(
                (ty[0] * float(ctx.open_xy[0]) + ty[1] * float(ctx.open_xy[1]))
                / nrm_xy) >= 0.7071 else "long")
        yield _candidate_from_pose(
            source="antipodal_3d", source_kind="antipodal",
            variant_key=(f"antipodal|{i:02d}|t{tilt_deg:.1f}"
                         f"|w{float(gc['jaw_width_m']) * 1000:.0f}"),
            order=i, cfg=cfg,
            tilt_deg=tilt_deg, heading_offset_deg=head,
            open_axis=axis,
            dir_label=("outward" if abs(head) <= 90.0 else "inward"),
            R=T_g[:3, :3], T_g=T_g,
            T_p=_pre_from_grasp(T_g, ctx.pregrasp_offset_m),
            prior_q=None,
            pregrasp_offset_m=ctx.pregrasp_offset_m,
            pre_min_m=ctx.pregrasp_offset_m,
            pose_info={"antipodal_score": float(gc["score"]),
                       "jaw_width_m": float(gc["jaw_width_m"]),
                       "antipodal_cos": float(gc["antipodal_cos"])})


def generate_candidates(ctx: AttitudeContext, cfg: AttitudeConfig) -> list[AttitudeCandidate]:
    """One pool, four sources, deterministic order: steepest (legacy
    priority for score ties) -> taught templates -> parametric sweep ->
    antipodal 6-DoF (20261208-03c, grasp_3d_enabled only — never runs on
    the legacy path). Exact-duplicate poses keep the first occurrence."""
    pool: list[AttitudeCandidate] = []
    seen: set[tuple] = set()
    for gen in (iter_steepest_candidates, iter_template_candidates, iter_param_candidates,
                iter_antipodal_candidates):
        for cand in gen(ctx, cfg):
            if cand.T_grasp is None:
                pool.append(cand)      # compose-rejected templates stay visible
                continue
            key = (tuple(np.round(cand.T_grasp[:3, 3], 4)),
                   tuple(np.round(cand.T_grasp[:3, :3].ravel(), 3)))
            if key in seen:
                continue
            seen.add(key)
            pool.append(cand)
    # Re-number order over the deduped pool so ties resolve by pool position.
    for i, c in enumerate(pool):
        c.order = i
    return pool


# ---------------------------------------------------------------------------
# Validation — the same chain the real move_to_traj uses
# ---------------------------------------------------------------------------

class _Kin:
    """FK + task-space Jacobian access on the arm model (controller's own
    model online, an equivalent standalone load offline — same URDF)."""

    def __init__(self, model: Any, data: Any, fid: int, n: int) -> None:
        self.model = model
        self.data = data
        self.fid = fid
        self.n = int(n)
        self.lo = np.asarray(model.lowerPositionLimit[: self.n], dtype=np.float64)
        self.hi = np.asarray(model.upperPositionLimit[: self.n], dtype=np.float64)

    def _pad(self, q: np.ndarray) -> np.ndarray:
        qq = np.zeros(self.model.nq, dtype=np.float64)
        qq[: self.n] = np.asarray(q, dtype=np.float64)[: self.n]
        return qq

    def fk(self, q: np.ndarray) -> np.ndarray:
        import pinocchio as pin
        qq = self._pad(q)
        pin.framesForwardKinematics(self.model, self.data, qq)
        return np.asarray(self.data.oMf[self.fid].homogeneous, dtype=np.float64)

    def sv_min(self, q: np.ndarray) -> float:
        """ArmPlanner.task_sv_min algorithm: min sigma of the 6-dof task
        Jacobian, position rows scaled /0.30 m."""
        import pinocchio as pin
        qq = self._pad(q)
        pin.framesForwardKinematics(self.model, self.data, qq)
        J = pin.computeFrameJacobian(self.model, self.data, qq, self.fid,
                                     pin.LOCAL_WORLD_ALIGNED)
        J = np.asarray(J[:, : self.n], dtype=np.float64)
        J[:3] /= 0.30
        sv = np.linalg.svd(J, compute_uv=False)
        return float(sv[-1]) if sv.size else 0.0


def kinematics_for(controller: Any = None) -> Optional[_Kin]:
    """_Kin on the live controller's model, or a standalone equivalent when
    offline (same URDF -> identical FK/Jacobian values)."""
    if controller is not None and getattr(controller, "_model", None) is not None:
        return _Kin(controller._model, controller._data,
                    int(controller._end_frame_id), int(controller._n))
    try:
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame, load_robot_model)
        model = load_robot_model()
        data = model.createData()
        fid = model.getFrameId(get_end_effector_frame())
        return _Kin(model, data, fid, 6)
    except Exception:
        return None


@dataclass
class CandidateResult:
    cand: AttitudeCandidate
    feasible: bool = False
    dead_stage: Optional[str] = None     # compose|gate|pregrasp_ik|grasp_ik|mid_ik|path_pre|path_grasp
    dead_reason: str = ""
    q_pre: Optional[np.ndarray] = None
    q_g: Optional[np.ndarray] = None
    q_m: Optional[np.ndarray] = None
    T_pre_used: Optional[np.ndarray] = None
    pregrasp_offset_used_m: float = 0.0
    terms: dict[str, float] = field(default_factory=dict)
    score: Optional[float] = None
    finger_low_m: Optional[float] = None
    side_gates: dict[str, Any] = field(default_factory=dict)  # --side gate record
    alt_seed: bool = False               # a solved config came from the alt taught seed


def _wrap_pi(d: np.ndarray) -> np.ndarray:
    return (np.asarray(d, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def _finger_low_above_table(T_g: np.ndarray, finger: FingerGeom,
                            table_z_fn: Callable[[float, float], float]) -> float:
    """compose_grasp_pose's finger-floor metric on the FINAL grasp pose."""
    p = T_g[:3, 3]
    R = T_g[:3, :3]
    fp = p + finger.points_local() @ R.T
    tz = np.array([table_z_fn(float(q[0]), float(q[1])) for q in fp[:, :2]])
    return float(np.min(fp[:, 2] - tz))


def closing_axis_extent_m(cand: Any, ctx: Any) -> tuple[Optional[float], str]:
    """Block extent (m) along the candidate's closing axis (tool-y XY).

    Shared between the --side opening-margin gate and the opening_pen score
    term — same measurement, two consumers. Returns ``(extent_m, "")`` or
    ``(None, reason)``. Prefers the measured top-face rect; falls back to the
    detector jaw/object lengths along the candidate's jaw axis, worst-case
    (long) when the axis is unknown.

    20261208-03c T2: an antipodal candidate's closing axis is arbitrary in
    3D — the measured point-pair distance IS the true jaw extent, so the
    2D top_rect/open_xy projection is skipped entirely."""
    if getattr(cand, "source_kind", "") == "antipodal":
        jw = (getattr(cand, "pose_info", None) or {}).get("jaw_width_m")
        try:
            jw = float(jw)
        except (TypeError, ValueError):
            jw = float("nan")
        if math.isfinite(jw) and jw > 0.0:
            return jw, ""
        return None, "antipodal: jaw_width_m missing"
    T_g = cand.T_grasp
    if T_g is None:
        return None, "no grasp pose"
    ty = np.asarray(T_g[:3, 1], dtype=np.float64)
    nrm = float(math.hypot(ty[0], ty[1]))
    if nrm < 1e-9:
        return None, "closing axis has no XY component"
    d = np.array([ty[0] / nrm, ty[1] / nrm])
    frame = getattr(ctx, "block_frame", None)
    if frame is not None:
        rect = frame.get("top_rect_m") or (0.0, 0.0)
        if rect[0] > 0.0 and rect[1] > 0.0:
            es = np.asarray(frame["e_short"][:2], dtype=np.float64)
            el = np.asarray(frame["e_long"][:2], dtype=np.float64)
            es = es / max(float(np.linalg.norm(es)), 1e-9)
            el = el / max(float(np.linalg.norm(el)), 1e-9)
            extent = (float(rect[0]) * abs(float(np.dot(d, es)))
                      + float(rect[1]) * abs(float(np.dot(d, el))))
            return float(extent), ""
    # Detector fallback: jaw_width_m / object_length_m are the measured
    # short/long block dims; the closing axis label picks which one. Template
    # candidates carry their jaw axis on the template (open_axis on the
    # candidate is the APPROACH axis for templates — different semantics),
    # so templates resolve jaw_axis first.
    g = getattr(ctx, "grasp", None)
    jaw = float(getattr(g, "jaw_width_m", 0.0) or 0.0)
    ln = float(getattr(g, "object_length_m", 0.0) or 0.0)
    axis = ""
    if getattr(cand, "template", None) is not None:
        axis = str(getattr(cand.template, "jaw_axis", "") or "")
    if not axis:
        axis = str(getattr(cand, "open_axis", "") or "")
    if axis == "short" and jaw > 0.0:
        return jaw, ""
    if axis == "long" and ln > 0.0:
        return ln, ""
    if jaw > 0.0 and ln > 0.0:
        # Unknown axis: assume the worse (long) dim — conservative.
        return max(jaw, ln), ""
    return None, "block extent along closing axis unmeasurable"


def _ik_fail_reason(ik_check: Callable[..., Any]) -> str:
    """Rejection cause attached by make_controller_ik_check ('no_ik' |
    'limit J#'). Reason-blind callables degrade to the generic label."""
    return str(getattr(ik_check, "last_reason", "") or "ik_failed")


def _cpp_winner_poses_ok(
    winner: Any,
    kin: Any,
    py_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    log: Callable[..., Any],
) -> bool:
    """Phase-1 执行前复核 (20261124-01 T4): the cpp-planner winner's
    q_pre / q_g are cross-verified on the PYTHON chain — Python FK of the
    cpp joints must land within 0.1 mm / 0.05 deg of the target pose, and
    the python margin-gated check (seeded by that cpp q) must converge to
    the same pose. Any miss means the backends diverged for this scene:
    select_attitude_grasp then reruns the whole selection with
    planner_backend='python' and prints a warning."""
    from utils.arm_planner import _rot_err_deg

    cand = winner.cand
    pairs: list[tuple[str, np.ndarray, np.ndarray]] = []
    if winner.q_pre is not None and winner.T_pre_used is not None:
        pairs.append(("q_pre", np.asarray(winner.q_pre, dtype=np.float64),
                      np.asarray(winner.T_pre_used, dtype=np.float64)))
    if winner.q_g is not None and cand.T_grasp is not None:
        pairs.append(("q_g", np.asarray(winner.q_g, dtype=np.float64),
                      np.asarray(cand.T_grasp, dtype=np.float64)))
    if not pairs:
        return False
    for name, q_cpp, T_tgt in pairs:
        try:
            T_fk = np.asarray(kin.fk(q_cpp), dtype=np.float64)
            pos_mm = float(np.linalg.norm(T_fk[:3, 3] - T_tgt[:3, 3]) * 1000.0)
            rot_deg = float(_rot_err_deg(T_fk[:3, :3], T_tgt[:3, :3]))
        except Exception as exc:
            log(f"[cpp-planner][WARN] winner {name}: python-FK recheck raised {exc}")
            return False
        if pos_mm > 0.1 or rot_deg > 0.05:
            log(f"[cpp-planner][WARN] winner {name}: cpp joints {pos_mm:.3f} mm / "
                f"{rot_deg:.4f} deg off target on python FK")
            return False
        q_py = py_check(T_tgt, q_cpp)
        if q_py is None:
            log(f"[cpp-planner][WARN] winner {name}: python ik_check refused "
                f"({getattr(py_check, 'last_reason', '') or 'ik_failed'})")
            return False
        T_py = np.asarray(kin.fk(np.asarray(q_py, dtype=np.float64)), dtype=np.float64)
        pos_mm = float(np.linalg.norm(T_py[:3, 3] - T_tgt[:3, 3]) * 1000.0)
        rot_deg = float(_rot_err_deg(T_py[:3, :3], T_tgt[:3, :3]))
        if pos_mm > 0.1 or rot_deg > 0.05:
            log(f"[cpp-planner][WARN] winner {name}: python re-solve "
                f"{pos_mm:.3f} mm / {rot_deg:.4f} deg off target")
            return False
    return True


def _try_ik(
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    T: np.ndarray,
    q_seed: np.ndarray,
    *,
    j1_needed: Optional[float] = None,
    prior_q: Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], bool, str]:
    """Single-seed IK, then ONE alternative taught seed when the primary fails.

    The alt seed is the template's taught config with J1 corrected to the
    azimuth the target needs (``prior_q[0] = j1_needed``) — the same grasp
    demonstrated at a different J1, which gives solve_ik a valid branch when
    the measured seed sits far from the required azimuth (the 163221 case:
    side_long died at pregrasp_ik while the taught branch solves cleanly).
    Only template candidates carry ``prior_q`` — everything else keeps the
    incumbent single-seed behaviour exactly.

    Returns ``(q or None, used_alt_seed, reason)``; ``reason`` combines the
    per-attempt causes ('no_ik' / 'limit J#') for dead_reason reporting."""
    q = ik_check(T, q_seed)
    if q is not None:
        return q, False, ""
    reason = _ik_fail_reason(ik_check)
    if prior_q is None or j1_needed is None:
        return None, False, reason
    alt = np.asarray(prior_q, dtype=np.float64).copy()
    alt[0] = float(j1_needed)
    if np.allclose(alt, np.asarray(q_seed, dtype=np.float64), atol=1e-9):
        return None, False, reason
    q = ik_check(T, alt)
    if q is not None:
        return q, True, ""
    return None, False, f"{reason}; alt_seed {_ik_fail_reason(ik_check)}"


def _gate_check(cand: AttitudeCandidate, ctx: AttitudeContext,
                cfg: AttitudeConfig) -> tuple[bool, str]:
    """finger_half_thickness / grip-height gates (task book 3.4).

    Non-top candidates from the NEW sources (templates, param) need a
    measured finger half-thickness — null means unmeasured, so only the
    incumbent steepest family (and top-family proposals) may run. The true
    lateral 'side' family additionally needs the TCP inside the block's
    height band: above half_thickness + fingertip clearance, below the top."""
    fam = cand.family
    needs_thickness = (fam != "top" and cand.source_kind != "steepest") or fam == "side"
    if needs_thickness and cfg.finger_half_thickness_m is None:
        return False, ("finger_half_thickness_m unmeasured (null) — "
                       "non-vertical candidates disabled")
    if fam == "side" and cand.T_grasp is not None:
        fht = cfg.finger_half_thickness_m
        if fht is not None:
            T_g = cand.T_grasp
            tz = float(ctx.table_z_fn(float(T_g[0, 3]), float(T_g[1, 3])))
            z_tcp = float(T_g[2, 3]) - tz
            block_h = float(ctx.z_top) - tz
            lo = float(fht) + float(ctx.fingertip_clearance_m)
            if not (lo < z_tcp < block_h):
                return False, (f"grip height {z_tcp * 1000:.1f} mm outside block band "
                               f"({lo * 1000:.1f} .. {block_h * 1000:.1f} mm)")
    return True, ""


def validate_candidate(
    cand: AttitudeCandidate,
    ctx: AttitudeContext,
    cfg: AttitudeConfig,
    *,
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    q_seed: np.ndarray,
    kin: Optional[_Kin],
    policy: ScorePolicy,
    nominal_pre_s: float = 2.0,
    nominal_grasp_s: float = 1.5,
    side: Any = None,
) -> CandidateResult:
    """Run the execution-equivalent feasibility chain on one candidate.

    Stages (first failure wins, reason recorded):
      compose -> gate -> pregrasp IK -> grasp IK -> midpoint IK ->
      path_pre (20-pt geodesic FK(q_seed)->T_pre) -> path_grasp (T_pre->T_grasp).
    Joint-limit margin is inside ik_check (built with ik_margin_deg).

    ``side`` (SideGateEnv, --side only): non-top candidates must NOT shrink
    the template pregrasp offset to gain feasibility (task book §5) — the
    full nominal back-off is required or the candidate dies at
    pregrasp_ik."""
    res = CandidateResult(cand=cand)
    T_g = cand.T_grasp
    if T_g is None:
        res.dead_stage = "compose"
        res.dead_reason = str(cand.pose_info.get("rejected") or "compose_grasp_pose rejected")
        return res

    ok, why = _gate_check(cand, ctx, cfg)
    if not ok:
        res.dead_stage = "gate"
        res.dead_reason = why
        return res

    # --- pregrasp IK: templates may shrink the back-off (plan_candidate
    # rule) — EXCEPT under --side for non-top families, where the nominal
    # offset is a safety margin and must not be shortened to pass (§5).
    lateral_no_shrink = side is not None and cand.family != "top"
    q_pre = None
    T_pre_used = cand.T_pre
    off_used = cand.pregrasp_offset_m
    j1_needed = getattr(ctx, "j1_needed_rad", None)
    ik_why = ""
    if cand.source_kind == "template" and cand.template is not None \
            and not lateral_no_shrink:
        off = cand.pregrasp_offset_m
        while off >= cand.pre_min_m - 1e-9:
            T_try = _pre_from_grasp(T_g, off)
            q_try, alt, why = _try_ik(
                ik_check, T_try, q_seed,
                j1_needed=j1_needed, prior_q=cand.prior_q)
            if not ik_why:
                ik_why = why          # keep the nominal-offset cause
            if q_try is not None:
                q_pre, T_pre_used, off_used = q_try, T_try, off
                res.alt_seed = alt
                break
            off = round(off - 0.005, 6)
    elif T_pre_used is not None:
        q_pre, alt, ik_why = _try_ik(
            ik_check, T_pre_used, q_seed,
            j1_needed=j1_needed, prior_q=cand.prior_q)
        if q_pre is not None:
            off_used = cand.pregrasp_offset_m
            res.alt_seed = alt
    if q_pre is None:
        res.dead_stage = "pregrasp_ik"
        res.dead_reason = (f"pregrasp IK failed"
                           + (f" down to {cand.pre_min_m * 1000:.0f} mm offset"
                              if cand.source_kind == "template" else "")
                           + (f" ({ik_why})" if ik_why else ""))
        return res
    res.q_pre = q_pre
    res.T_pre_used = T_pre_used
    res.pregrasp_offset_used_m = float(off_used)

    q_g, alt, ik_why = _try_ik(
        ik_check, T_g, q_pre, j1_needed=j1_needed, prior_q=cand.prior_q)
    if q_g is None:
        res.dead_stage = "grasp_ik"
        res.dead_reason = f"grasp IK failed" + (f" ({ik_why})" if ik_why else "")
        return res
    res.q_g = q_g
    res.alt_seed = res.alt_seed or alt

    T_m = np.eye(4)
    T_m[:3, :3] = T_g[:3, :3]
    T_m[:3, 3] = 0.5 * (T_pre_used[:3, 3] + T_g[:3, 3])
    q_m, alt, ik_why = _try_ik(
        ik_check, T_m, q_pre, j1_needed=j1_needed, prior_q=cand.prior_q)
    if q_m is None:
        res.dead_stage = "mid_ik"
        res.dead_reason = f"midpoint IK failed" + (f" ({ik_why})" if ik_why else "")
        return res
    res.q_m = q_m
    res.alt_seed = res.alt_seed or alt

    # --- path sampling: the real move_to_traj pre-check, both legs
    if kin is not None:
        try:
            if side is not None and cand.family != "top":
                # 2026-11-22 --side task book T4: non-top winners under --side
                # execute observe->pregrasp as the _pregrasp_ptp JOINT leg, so
                # path_pre must validate what actually runs — a q_seed->q_pre
                # joint min-jerk — not the Cartesian 20-pt geodesic (the 0.49 m
                # mid-range observe at J3=7.7 deg died on sample 1 while the
                # joint replay passes the full 2.00 s leg). path_grasp keeps
                # the Cartesian check.
                dur, _info = plan_safe_duration_joint(
                    q_seed, q_pre,
                    nominal_s=nominal_pre_s, max_joint_vel=ctx.max_joint_vel)
            else:
                T_start = kin.fk(q_seed)
                dur, _info = plan_safe_duration(
                    ik_check, q_seed, T_start, T_pre_used,
                    nominal_s=nominal_pre_s, max_joint_vel=ctx.max_joint_vel)
            if dur is None:
                res.dead_stage = "path_pre"
                res.dead_reason = "20-pt IK sampling failed on the pregrasp leg"
                return res
            dur, _info = plan_safe_duration(
                ik_check, q_pre, T_pre_used, T_g,
                nominal_s=nominal_grasp_s, max_joint_vel=ctx.max_joint_vel)
            if dur is None:
                res.dead_stage = "path_grasp"
                res.dead_reason = "20-pt IK sampling failed on the descent leg"
                return res
        except Exception as exc:  # kinematics unavailable -> do not silently pass
            res.dead_stage = "path_error"
            res.dead_reason = f"path sampling error: {exc}"
            return res

    res.feasible = True
    res.finger_low_m = _finger_low_above_table(T_g, ctx.finger, ctx.table_z_fn)
    if (res.finger_low_m is not None and res.finger_low_m < -1e-6
            and cand.source_kind != "steepest"):
        # Fingertip below the measured table — a real collision, not a
        # scoring nuance (task book 3.2 dead-stage list). The steepest
        # incumbent family is exempt: its floor clamp IS the legacy
        # behaviour and scored mode must reproduce it position-for-position.
        res.feasible = False
        res.dead_stage = "finger_floor"
        res.dead_reason = f"finger_low_above_table {res.finger_low_m * 1000:.1f} mm < 0"
        return res
    res.terms = compute_terms(cand, res, ctx, q_seed, kin, policy)
    res.score = score_total(res.terms, policy)
    return res


def _compute_terms_with_metrics(
    cand: AttitudeCandidate,
    res: CandidateResult,
    ctx: AttitudeContext,
    q_seed: np.ndarray,
    marg: float,
    sv: float,
    policy: ScorePolicy,
) -> dict[str, float]:
    q_pre, q_g, q_m = res.q_pre, res.q_g, res.q_m
    tilt_pref = float(cand.tilt_deg) / 90.0
    wrist = float(np.sum(np.abs(_wrap_pi(q_g[3:6] - q_seed[3:6])))) / (3.0 * math.pi)
    wrist_twist = float(np.clip(wrist, 0.0, 1.0))
    if cand.prior_q is not None:
        prior = np.asarray(cand.prior_q, dtype=np.float64)
        branch = float(np.max(np.abs(_wrap_pi(q_g - prior)))) / math.pi
    else:
        branch = 0.0
    legs = [q_pre - q_seed, q_m - q_pre, q_g - q_m]
    path_len = float(sum(np.linalg.norm(_wrap_pi(d)) for d in legs))
    dsum_norm = path_len / (6.0 * math.pi)
    margin_pen = float(np.clip(1.0 - float(marg), 0.0, 1.0))
    sing_pen = float(np.clip(1.0 - float(sv) / policy.sv_ref, 0.0, 1.0))
    low = res.finger_low_m if res.finger_low_m is not None else CLEAR_REF_M
    clear_pen = float(np.clip(1.0 - low / CLEAR_REF_M, 0.0, 1.0))
    extent, _why = closing_axis_extent_m(cand, ctx)
    max_open = float(getattr(ctx, "max_open_m", 0.0) or 0.0)
    opening_pen = (float(np.clip(extent / max_open, 0.0, 1.0))
                   if extent is not None and max_open > 0.0 else 1.0)
    radial_align = 0.0
    tgt = getattr(ctx, "target", None)
    tgt_xy = np.asarray(tgt, dtype=np.float64)[:2] if tgt is not None else np.zeros(2)
    tx = np.asarray(cand.T_grasp[:3, 0], dtype=np.float64)[:2] \
        if cand.T_grasp is not None else np.zeros(2)
    n_tgt, n_tx = float(np.linalg.norm(tgt_xy)), float(np.linalg.norm(tx))
    if n_tgt > 1e-9 and n_tx > 1e-9:
        radial_align = float(np.clip(np.dot(tx / n_tx, tgt_xy / n_tgt), -1.0, 1.0))
    tilt_target_dev = 0.0
    if policy.tilt_target_deg is not None:
        tilt_target_dev = float(np.clip(
            abs(float(cand.tilt_deg) - float(policy.tilt_target_deg)) / 90.0,
            0.0, 1.0))
    heading_pref = 0.0
    if policy.heading_pref_sign:
        hs = (1.0 if cand.heading_offset_deg > 1e-9
              else (-1.0 if cand.heading_offset_deg < -1e-9 else 0.0))
        heading_pref = float(np.clip(
            -float(policy.heading_pref_sign) * hs, -1.0, 1.0))
    open_axis_pref = 0.0
    if policy.open_axis_pref:
        oa = str(cand.open_axis or "")
        if oa:
            open_axis_pref = (-1.0 if oa == str(policy.open_axis_pref)
                              else 1.0)
    return {
        "dmax_norm": float(branch),
        "dsum_norm": float(dsum_norm),
        "path_norm": 0.0,
        "margin_pen": margin_pen,
        "sing_pen": sing_pen,
        "tilt_pref": tilt_pref,
        "wrist_twist": wrist_twist,
        "clear_pen": clear_pen,
        "opening_pen": opening_pen,
        "radial_align": radial_align,
        "tilt_target_dev": tilt_target_dev,
        "heading_pref": heading_pref,
        "open_axis_pref": open_axis_pref,
    }


def compute_terms(
    cand: AttitudeCandidate,
    res: CandidateResult,
    ctx: AttitudeContext,
    q_seed: np.ndarray,
    kin: Optional[_Kin],
    policy: ScorePolicy,
) -> dict[str, float]:
    q_pre, q_g, q_m = res.q_pre, res.q_g, res.q_m
    if kin is not None:
        marg = min(_margin_norm(kin.lo, kin.hi, q) for q in (q_pre, q_m, q_g))
        sv = min(kin.sv_min(q) for q in (q_pre, q_m, q_g))
    else:
        marg, sv = 1.0, policy.sv_ref
    return _compute_terms_with_metrics(cand, res, ctx, q_seed, marg, sv, policy)


def _validate_pool_cpp(
    pool: list[AttitudeCandidate],
    ctx: AttitudeContext,
    cfg: AttitudeConfig,
    *,
    cpp_planner: Any,
    q_seed: np.ndarray,
    kin: Optional[_Kin],
    policy: ScorePolicy,
    side: Any = None,
) -> list[CandidateResult]:
    """Batch-validate the candidate pool inside C++ IkPlannerCore (20261130-03 T5)."""
    from utils.cpp_backend import probe_table_plane

    out: list[Optional[CandidateResult]] = [None] * len(pool)
    batch_idx: list[int] = []
    batch_inputs: list[dict[str, Any]] = []
    for i, cand in enumerate(pool):
        res = CandidateResult(cand=cand)
        if cand.T_grasp is None:
            res.dead_stage = "compose"
            res.dead_reason = str(cand.pose_info.get("rejected") or "compose_grasp_pose rejected")
            out[i] = res
            continue
        ok, why = _gate_check(cand, ctx, cfg)
        if not ok:
            res.dead_stage = "gate"
            res.dead_reason = why
            out[i] = res
            continue
        batch_idx.append(i)
        batch_inputs.append({
            "T_grasp": np.asarray(cand.T_grasp, dtype=np.float64),
            "T_pre": None if cand.T_pre is None else np.asarray(cand.T_pre, dtype=np.float64),
            "is_template": bool(cand.source_kind == "template" and cand.template is not None),
            "is_top": bool(cand.family == "top"),
            "is_steepest": bool(cand.source_kind == "steepest"),
            "pregrasp_offset_m": float(cand.pregrasp_offset_m),
            "pre_min_m": float(cand.pre_min_m),
            "prior_q": None if cand.prior_q is None else np.asarray(cand.prior_q, dtype=np.float64),
        })

    if batch_inputs:
        tbl_plane = probe_table_plane(getattr(ctx, "table_z_fn", None))
        j1_need = getattr(ctx, "j1_needed_rad", None)
        cfg_py = {
            "q_seed": np.asarray(q_seed, dtype=np.float64),
            "j1_needed_rad": None if j1_need is None else float(j1_need),
            "side_active": bool(side is not None),
            "check_paths": bool(kin is not None),
            "n_path_samples": 20,
            "finger_pts": np.asarray(ctx.finger.points_local(), dtype=np.float64),
            "table_plane": tbl_plane,
        }
        cpp_outs = cpp_planner.evaluate_candidates_batch(batch_inputs, cfg_py)
        for pool_i, c_out in zip(batch_idx, cpp_outs):
            cand = pool[pool_i]
            res = CandidateResult(cand=cand)
            res.alt_seed = bool(c_out["alt_seed"])
            res.pregrasp_offset_used_m = float(c_out["pregrasp_offset_used_m"])
            res.T_pre_used = np.asarray(c_out["T_pre_used"], dtype=np.float64) if c_out["q_pre"] is not None else None
            res.q_pre = None if c_out["q_pre"] is None else np.asarray(c_out["q_pre"], dtype=np.float64)
            res.q_g = None if c_out["q_g"] is None else np.asarray(c_out["q_g"], dtype=np.float64)
            res.q_m = None if c_out["q_m"] is None else np.asarray(c_out["q_m"], dtype=np.float64)
            f_low = float(c_out["finger_low_m"])
            if not bool(c_out["feasible"]):
                res.feasible = False
                res.dead_stage = None if c_out["dead_stage"] is None else str(c_out["dead_stage"])
                res.dead_reason = str(c_out["dead_reason"] or "")
                res.finger_low_m = f_low if math.isfinite(f_low) else None
                out[pool_i] = res
                continue
            if math.isfinite(f_low):
                res.finger_low_m = f_low
            else:
                res.finger_low_m = _finger_low_above_table(cand.T_grasp, ctx.finger, ctx.table_z_fn)
                if res.finger_low_m < -1e-6 and cand.source_kind != "steepest":
                    res.feasible = False
                    res.dead_stage = "finger_floor"
                    res.dead_reason = f"finger_low_above_table {res.finger_low_m * 1000:.1f} mm < 0"
                    out[pool_i] = res
                    continue
            res.feasible = True
            marg = float(c_out["margin_min_norm"]) if kin is not None else 1.0
            sv = float(c_out["sv_min"]) if kin is not None else policy.sv_ref
            res.terms = _compute_terms_with_metrics(cand, res, ctx, q_seed, marg, sv, policy)
            res.score = score_total(res.terms, policy)
            out[pool_i] = res

    return [r for r in out if r is not None]


def validate_pool(
    pool: list[AttitudeCandidate],
    ctx: AttitudeContext,
    cfg: AttitudeConfig,
    *,
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    q_seed: np.ndarray,
    kin: Optional[_Kin],
    policy: Optional[ScorePolicy] = None,
    nominal_pre_s: float = 2.0,
    nominal_grasp_s: float = 1.5,
    log: Optional[Callable[..., Any]] = None,
    side: Any = None,
) -> list[CandidateResult]:
    """Validate every candidate; returns CandidateResult per pool member.
    ``side`` (SideGateEnv) only changes the template pregrasp no-shrink rule
    for non-top families — see validate_candidate."""
    policy = policy or to_score_policy(cfg)
    if bool(getattr(cfg, "cpp_batch_eval", False)):
        cpp_planner = getattr(ik_check, "_cpp_planner", None)
        if cpp_planner is None or not hasattr(cpp_planner, "evaluate_candidates_batch"):
            raise RuntimeError(
                "attitude_select.cpp_batch_eval=True requires planner_backend='cpp' "
                "with IkPlannerCore.evaluate_candidates_batch"
            )
        return _validate_pool_cpp(
            pool, ctx, cfg, cpp_planner=cpp_planner,
            q_seed=np.asarray(q_seed, dtype=np.float64),
            kin=kin, policy=policy, side=side,
        )
    out: list[CandidateResult] = []
    n = len(pool)
    for i, cand in enumerate(pool):
        res = validate_candidate(
            cand, ctx, cfg, ik_check=ik_check, q_seed=q_seed, kin=kin,
            policy=policy, nominal_pre_s=nominal_pre_s, nominal_grasp_s=nominal_grasp_s,
            side=side)
        out.append(res)
        if log is not None and (i + 1) % 25 == 0:
            log(f"[Attitude] 校验 {i + 1}/{n} ...")
    return out


def select_winner(
    results: list[CandidateResult],
    policy: ScorePolicy,
    *,
    failed_keys: tuple[str, ...] | list[str] = (),
) -> tuple[Optional[CandidateResult], list[CandidateResult]]:
    """Lowest score wins; stable order tie-break = generation order.

    failed_variants convention (ik_plan.plan_all): 'penalize' adds
    failed_penalty to the score, 'exclude' marks the variant infeasible."""
    failed = set(failed_keys)
    for r in results:
        if not r.feasible:
            continue
        if r.cand.variant_key in failed:
            if policy.failed_mode == "exclude":
                r.feasible = False
                r.dead_stage = "failed_variant"
                r.dead_reason = "previously failed variant_key"
            else:
                r.score = (r.score or 0.0) + float(policy.failed_penalty)
    feas = [r for r in results if r.feasible and r.score is not None]
    feas.sort(key=lambda r: (float(r.score), int(r.cand.order)))
    return (feas[0] if feas else None), feas


# ---------------------------------------------------------------------------
# Top-level selection used by scripts/main.py (scored mode only)
# ---------------------------------------------------------------------------

class _IkCheckMemo:
    """Per-call memo cache for an ``ik_check`` callable (20261124-01 T2).

    ``select_attitude_grasp`` re-solves the identical chained-IK queries twice
    for every gated candidate: ``validate_candidate``'s ``path_grasp``
    (``plan_safe_duration``) and ``check_side_candidate``'s
    ``pregrasp_to_grasp`` (``geodesic_q_samples``) run the same 20-sample
    SE3-geodesic chain on the same (T_pre_used -> T_g) leg seeded by the same
    q_pre — and ``solve_ik`` is a pure function of (T, q_seed), so caching on
    the exact input bytes is behaviour-neutral. ``last_reason`` is cached and
    replayed with the result so ``_ik_fail_reason`` still reports the
    identical cause; every other attribute (``_cpp_planner``, …) delegates to
    the wrapped callable. The cache lives only for the enclosing
    select_attitude_grasp call."""

    __slots__ = ("_inner", "_cache", "last_reason", "n_calls", "n_hits")

    def __init__(self, inner: Callable[..., Any]) -> None:
        self._inner = inner
        self._cache: dict[tuple[bytes, bytes], tuple[Optional[np.ndarray], str]] = {}
        self.last_reason = str(getattr(inner, "last_reason", "") or "")
        self.n_calls = 0
        self.n_hits = 0

    def __call__(self, T_target: np.ndarray, q_seed: np.ndarray) -> Optional[np.ndarray]:
        key = (np.ascontiguousarray(np.asarray(T_target, dtype=np.float64)).tobytes(),
               np.ascontiguousarray(np.asarray(q_seed, dtype=np.float64)).tobytes())
        self.n_calls += 1
        ent = self._cache.get(key)
        if ent is not None:
            self.n_hits += 1
            q, reason = ent
            self.last_reason = reason
            return None if q is None else q.copy()
        q = self._inner(T_target, q_seed)
        reason = str(getattr(self._inner, "last_reason", "") or "")
        self.last_reason = reason
        self._cache[key] = (None if q is None
                            else np.asarray(q, dtype=np.float64).copy(), reason)
        return q

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)


def _ctx_from_legacy_info(
    grasp: Any,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    bf_info: dict[str, Any],
    *,
    table_z_fn: Callable[[float, float], float],
    table_z_m: float,
    min_base_z_m: float,
    fingertip_clearance_m: float,
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    fingertip_beyond_tcp_m: float,
    erode_px: int,
    top_band_m: float,
    min_cloud_points: int,
    ik_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    steepest_max_tilt_deg: float,
    steepest_step_deg: float,
    steepest_square_ratio: float,
    steepest_max_open_m: float,
    max_joint_vel: float | np.ndarray,
    grasp_3d_enabled: bool = False,
    log: Callable[..., Any] = print,
) -> AttitudeContext:
    """Assemble the generation/validation context from the legacy steepest
    pass's measurements (same target/open-axis/z-floor the incumbent used).

    20261208-03c T2: ``grasp_3d_enabled`` adds the zero-intrusion pointcloud
    lane — mask_cloud_base on THIS detection's mask/depth (same erode_px /
    min_cloud_points the measurement pass already used) fills
    ctx.local_points_base for the antipodal source; missing mask or a thin
    cloud just leaves it None (source skips, rest of the pool unaffected)."""
    target = np.asarray(bf_info["object_top_xyz_m"], dtype=np.float64)
    R_cb = np.asarray(T_cam2base, dtype=np.float64)
    open_xy = _short_axis_xy(grasp, R_cb)
    if open_xy is None:
        j1_az = float(bf_info.get("j1_azimuth_rad", math.atan2(target[1], target[0])))
        open_xy = np.array([-math.sin(j1_az), math.cos(j1_az), 0.0])
    table_z_eff = float(bf_info.get("z_floor_table_m", table_z_m))
    z_floor = max(table_z_eff + float(fingertip_clearance_m), float(min_base_z_m))

    center_source = str(ik_cfg.get("center_source") or "top_surface")
    frame = measure_block_frame(
        grasp, depth_mm, K, T_cam2base,
        erode_px=erode_px, band_m=top_band_m, min_points=min_cloud_points,
        center_source=center_source)
    z_top = float(frame["z_top"]) if (frame is not None and frame.get("z_top") is not None) else float(target[2])

    finger = FingerGeom(
        half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
        beyond_tcp_m=float(fingertip_beyond_tcp_m),
        finger_len_m=float(ik_cfg.get("finger_len_m", 0.042)),
        half_thickness_m=float(ik_cfg.get("finger_half_thickness_m", 0.010)),
    )
    local_pts = None
    if grasp_3d_enabled:
        mask = getattr(grasp, "mask", None)
        if mask is not None:
            try:
                local_pts = _mask_cloud_base(
                    depth_mm, mask, K, T_cam2base,
                    erode_px=erode_px, min_points=min_cloud_points)
            except Exception as exc:
                log(f"[Grasp3D] 局部点云提取失败（{exc}）— antipodal 候选跳过")
                local_pts = None
    return AttitudeContext(
        target=target, open_xy=open_xy,
        j1_azimuth=float(bf_info.get("j1_azimuth_rad", math.atan2(target[1], target[0]))),
        z_floor_m=z_floor, min_base_z_m=float(min_base_z_m),
        fingertip_clearance_m=float(fingertip_clearance_m),
        pregrasp_offset_m=float(pregrasp_offset_m),
        insertion_depth_m=float(insertion_depth_m),
        fingertip_beyond_tcp_m=float(fingertip_beyond_tcp_m),
        grasp=grasp, table_z_fn=table_z_fn, z_top=z_top,
        block_frame=frame, ik_cfg=dict(ik_cfg or {}), finger=finger,
        max_open_m=float(steepest_max_open_m),
        steepest_max_tilt_deg=float(steepest_max_tilt_deg),
        steepest_step_deg=float(steepest_step_deg),
        steepest_square_ratio=float(steepest_square_ratio),
        # per-joint (6,) ndarray passes through to plan_safe_duration as-is —
        # a float() cast here would TypeError on the vector form.
        max_joint_vel=(max_joint_vel.copy() if isinstance(max_joint_vel, np.ndarray)
                       else max_joint_vel),
        clearance_m=float(fingertip_clearance_m),
        max_raise_m=float(ik_cfg.get("max_finger_raise_m", 0.015)),
        pre_top_clear_m=float(ik_cfg.get("pregrasp_top_clearance_m", 0.008)),
        j1_needed_rad=j1_needed_rad((float(target[0]), float(target[1]))),
        local_points_base=local_pts,
        cam_origin_base=np.asarray(
            T_cam2base, dtype=np.float64)[:3, 3].copy(),
        log=log)


def select_attitude_grasp(
    grasp: Any,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    table_z_fn: Callable[[float, float], float],
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    q_seed: np.ndarray,
    kin: Optional[_Kin],
    att_cfg: AttitudeConfig,
    grasp_cfg: dict[str, Any],
    ik_cfg: Optional[dict[str, Any]] = None,
    failed_keys: tuple[str, ...] | list[str] = (),
    max_joint_vel: float | np.ndarray = 0.9,
    log: Callable[..., Any] = print,
    # build_base_frame_grasp passthrough (same kwargs main.py uses)
    measure_mode: str = "top_surface",
    ready_pitch_rad: float = 0.7,
    fixed_pitch_rad: Optional[float] = None,
    pregrasp_offset_m: float = 0.08,
    insertion_depth_m: float = 0.026,
    table_z_m: float = 0.0,
    min_base_z_m: float = -0.01,
    fingertip_clearance_m: float = 0.005,
    top_band_m: float = 0.008,
    erode_px: int = 3,
    min_cloud_points: int = 30,
    steepest_max_tilt_deg: float = 40.0,
    steepest_step_deg: float = 5.0,
    steepest_square_ratio: float = 1.3,
    steepest_max_open_m: float = 0.075,
    fingertip_beyond_tcp_m: float = 0.0,
    table_plane: Optional[dict[str, Any]] = None,
    max_reach_m: float = 0.45,
    side: Any = None,
    prefer_variant_keys: Optional[Sequence[str]] = None,
) -> tuple[Optional[tuple[float, ...]], Optional[tuple[float, ...]], dict[str, Any]]:
    """Scored-mode entry: legacy steepest pass for measurement + incumbent,
    then the full candidate pool validated and ranked.

    ``prefer_variant_keys`` (2026-11-21 --side ready-preplan fast refine):
    an ordered short-list of variant_keys (the ready-position Top-3). Only
    those candidates go through validate_pool + the side gates first —
    when at least one is feasible (and, under ``side``, at least one is
    non-top) its best member wins directly
    (info["attitude_select"]["fast_refine_used"]=True, ~30-50 ms instead of
    re-validating the whole pool). On any miss the remainder of the pool is
    validated as usual and the normal selection runs — a short-list miss
    can never report a false no-solution (fast_refine_used=False).

    Returns (grasp6d, pregrasp6d, info) with the same shape as
    build_base_frame_grasp; info["attitude_select"] carries the selection
    record (family/source/tilt/scores/rejections) for logging and info.json."""
    # 20261208-03c T2 runtime guard: a hand-built AttitudeConfig that skips
    # parse_attitude_config must still fail closed here, never no-op.
    if bool(getattr(att_cfg, "grasp_3d_enabled", False)) \
            and str(att_cfg.mode) != "scored":
        raise ValueError(
            "attitude_select.grasp_3d_enabled=True requires att_cfg.mode=='scored'")
    ik_cfg = dict(ik_cfg if ik_cfg is not None else (grasp_cfg.get("ik_candidates") or {}))

    # 20261124-01 T2: per-call memo on ik_check — solve_ik is deterministic,
    # so identical (T, q_seed) queries (path_grasp vs the side-gate
    # pregrasp_to_grasp geodesic chain, template alt-seed retries, steepest
    # re-queries) are answered from the byte-keyed cache instead of a second
    # damped-solver run. Selection output is bitwise-identical by
    # construction; the cache is local and dropped when this call returns.
    # T4: _py_peer/_cpp_planner forward through __getattr__ — the peer is
    # captured here for the winner recheck fallback below.
    _winner_py_peer = getattr(ik_check, "_py_peer", None)
    ik_check = _IkCheckMemo(ik_check)

    # 1) Legacy steepest pass: measurement + incumbent + bf_info fields the
    #    downstream G flow already reads. steepest_fallback="reject" keeps
    #    the scored path from silently falling back to camera_ray.
    g6, p6, info = build_base_frame_grasp(
        grasp, depth_mm, K, T_cam2base,
        approach_mode="steepest", measure_mode=measure_mode,
        ready_pitch_rad=ready_pitch_rad, fixed_pitch_rad=fixed_pitch_rad,
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        table_z_m=table_z_m, min_base_z_m=min_base_z_m,
        fingertip_clearance_m=fingertip_clearance_m, top_band_m=top_band_m,
        erode_px=erode_px, min_cloud_points=min_cloud_points,
        ik_check=ik_check, q_seed=q_seed,
        steepest_max_tilt_deg=steepest_max_tilt_deg,
        steepest_step_deg=steepest_step_deg,
        steepest_square_ratio=steepest_square_ratio,
        steepest_max_open_m=steepest_max_open_m,
        steepest_fallback="reject",
        fingertip_beyond_tcp_m=fingertip_beyond_tcp_m,
        # T2-A: floor-clamp finger half-thickness — measured attitude_select
        # value first, else the ik_candidates thickness FingerGeom uses.
        finger_half_thickness_m=(float(att_cfg.finger_half_thickness_m)
                                 if att_cfg.finger_half_thickness_m is not None
                                 else float(ik_cfg.get("finger_half_thickness_m", 0.008))),
        table_plane=table_plane, max_reach_m=max_reach_m)
    info["approach_mode"] = "steepest"
    info["attitude_select"] = {"mode": "scored"}

    if "object_top_xyz_m" not in info:
        info["rejected"] = info.get("rejected") or "no measurement"
        return None, None, info

    ctx = _ctx_from_legacy_info(
        grasp, depth_mm, K, T_cam2base, info,
        table_z_fn=table_z_fn, table_z_m=table_z_m,
        min_base_z_m=min_base_z_m, fingertip_clearance_m=fingertip_clearance_m,
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        fingertip_beyond_tcp_m=fingertip_beyond_tcp_m,
        erode_px=erode_px, top_band_m=top_band_m, min_cloud_points=min_cloud_points,
        ik_cfg=ik_cfg, grasp_cfg=grasp_cfg,
        steepest_max_tilt_deg=steepest_max_tilt_deg,
        steepest_step_deg=steepest_step_deg,
        steepest_square_ratio=steepest_square_ratio,
        steepest_max_open_m=steepest_max_open_m,
        max_joint_vel=max_joint_vel,
        grasp_3d_enabled=bool(getattr(att_cfg, "grasp_3d_enabled", False)),
        log=log)
    if ctx.block_frame is None:
        log("[Attitude] block frame unavailable — template source skipped")

    # 2) Pool + validation + scoring
    pool = generate_candidates(ctx, att_cfg)
    policy = to_score_policy(att_cfg)
    q_seed_arr = np.asarray(q_seed, dtype=np.float64)

    def _validate(pl: list[AttitudeCandidate]) -> list[CandidateResult]:
        return validate_pool(pl, ctx, att_cfg, ik_check=ik_check,
                             q_seed=q_seed_arr, kin=kin,
                             policy=policy, log=log, side=side)

    # 2b) --side safety gates (§3-§5): every feasible non-top candidate must
    # also survive per-sample clearance / collision / opening / grip-height /
    # branch / lift pre-verification or it is eliminated here — before any
    # motion is planned. Top-family candidates are untouched. Runs over
    # whichever (sub-)pool was validated — a fast-refine short-list is gated
    # exactly like the full pool, never bypassed.
    _gated_cands: set[int] = set()

    def _run_side_gates(res_list: list[CandidateResult]) -> None:
        if side is None:
            return
        from utils.side_gates import _is_non_top, check_side_candidate
        # Per-G refresh: the planner may carry a plane-corrected table and
        # the mesh-collision scene needs THIS detection's block frame.
        if getattr(side, "planner", None) is not None:
            side.planner.table_z_fn = table_z_fn
        if (getattr(side, "collision_enabled", False)
                and getattr(side, "scene", None) is None
                and not getattr(side, "scene_built", False)):
            side.scene_built = True
            try:
                from utils.ik_plan import build_block_scene
                if ctx.block_frame is not None:
                    side.scene = build_block_scene(ctx.block_frame,
                                                   side.planner.table_z_fn)
                    side.scene_has_block = any(
                        n == "block" for n, _o, _t in side.scene.objects)
            except Exception as exc:
                log(f"[Side] 碰撞场景构建失败（{exc}）— 方块碰撞不检")
        for r in res_list:
            if not r.feasible or r.cand.T_grasp is None:
                continue
            if not _is_non_top(r.cand.family):
                continue
            if id(r.cand) in _gated_cands:
                continue
            _gated_cands.add(id(r.cand))
            v = check_side_candidate(
                r, ctx, att_cfg, side, ik_check=ik_check,
                q_seed=q_seed_arr, kin=kin)
            r.side_gates = dict(v.get("detail") or {})
            if not v.get("ok"):
                r.feasible = False
                r.dead_stage = str(v.get("dead_stage") or "side_gate")
                r.dead_reason = str(v.get("dead_reason") or "side gate failed")

        # 20261208-03c T2: antipodal coal recheck — a TOP-family antipodal
        # pose bypasses check_side_candidate above (non-top only). With
        # grasp_3d_coal_filter and a live Coal scene, its
        # pregrasp->grasp joint leg is re-verified through the existing
        # Python planner.check_collision_traj (CandEvalConfig untouched).
        # Non-top antipodal members are already covered by the same
        # _check_leg_collision inside check_side_candidate.
        if not (bool(getattr(att_cfg, "grasp_3d_enabled", False))
                and bool(getattr(att_cfg, "grasp_3d_coal_filter", True))):
            return
        planner = getattr(side, "planner", None)
        scene = getattr(side, "scene", None)
        if (planner is None or scene is None
                or not getattr(side, "collision_enabled", False)):
            return
        from utils.side_gates import _check_leg_collision, geodesic_q_samples
        for r in res_list:
            c = r.cand
            if not r.feasible or c.source_kind != "antipodal" or c.family != "top":
                continue
            r.side_gates.setdefault("coal_filter", "checked")
            if r.q_pre is None or r.T_pre_used is None:
                r.feasible = False
                r.dead_stage = "coal_filter"
                r.dead_reason = "antipodal coal recheck: no IK chain"
                continue
            qs = geodesic_q_samples(ik_check, r.q_pre, r.T_pre_used, c.T_grasp)
            if qs is None:
                r.feasible = False
                r.dead_stage = "coal_filter"
                r.dead_reason = "antipodal coal recheck: geodesic IK failed"
                continue
            ok_c, reason_c, _info_c = _check_leg_collision(
                planner, qs, scene, "pregrasp_to_grasp")
            if not ok_c:
                r.feasible = False
                r.dead_stage = "coal_filter"
                r.dead_reason = f"antipodal coal recheck: {reason_c}"

    # Fast-refine short-list (2026-11-21 --side ready-preplan): only the
    # ready-position preferred variant_keys are validated + gated first.
    # A feasible non-top member wins directly (~30-50 ms); a miss validates
    # the rest of the pool and re-runs the normal selection — a short-list
    # miss can never look like "no solution".
    results: list[CandidateResult] = []
    fast_refine_used = False
    if prefer_variant_keys:
        by_key = {c.variant_key: c for c in pool}
        short_pool = [by_key[str(k)] for k in prefer_variant_keys
                      if str(k) in by_key]
        if short_pool:
            short_res = _validate(short_pool)
            _run_side_gates(short_res)
            feas_short = [r for r in short_res if r.feasible]
            if side is not None:
                hit = any(str(r.cand.family) != "top" for r in feas_short)
                if not hit and str(att_cfg.active_preset) != "prefer_side":
                    # 20261128-02: fused auto preset treats a feasible TOP
                    # short-list member as a legitimate hit — otherwise a
                    # top winner would re-validate the whole pool for
                    # nothing. prefer_side keeps the strict non-top rule.
                    hit = bool(feas_short)
            else:
                hit = bool(feas_short)
            if hit:
                results = short_res
                fast_refine_used = True
            else:
                log("[Side] 短名单精修未命中非竖直可行解，回退全池搜索")
                short_ids = {id(c) for c in short_pool}
                rest_res = _validate(
                    [c for c in pool if id(c) not in short_ids])
                _run_side_gates(rest_res)
                results = sorted(short_res + rest_res,
                                 key=lambda r: int(r.cand.order))
    if not results:
        results = _validate(pool)
        _run_side_gates(results)

    # 2026-11-22 --side S6 task book T2: heading locked to 0° in the main
    # pool (正对短轴推进, kills the one-sided oblique approach). Only when
    # NO feasible non-top "short" candidate survived does the optional
    # fallback_heading_offset_deg sweep (e.g. ±15°) generate a
    # supplementary short-axis pool — validated + side-gated like every
    # other candidate, never re-checked twice.
    heading_fallback_used = False
    fb_spec = (att_cfg.param_sweep or {}).get("fallback_heading_offset_deg")
    if fb_spec:
        has_non_top_short = any(
            r.feasible
            and is_non_top(r.cand.family)
            and r.cand.open_axis == "short"
            for r in results)
        if not has_non_top_short:
            fb_heads = [
                float(h) for h in fb_spec if abs(float(h)) > 1e-9
            ]
            fb_pool: list[AttitudeCandidate] = []
            if fb_heads:
                fb_pool = list(
                    iter_param_candidates(
                        ctx,
                        att_cfg,
                        heads_override=fb_heads,
                        axes_override=["short"],
                        start_order=len(pool),
                    )
                )
            if fb_pool:
                log(
                    "[Attitude] 非 top short 候选在 heading 0° 下无可行解，"
                    f"启用 fallback heading 兜底（{len(fb_pool)} 补充候选）"
                )
                fb_res = _validate(fb_pool)
                _run_side_gates(fb_res)
                results.extend(fb_res)
                pool.extend(fb_pool)
                heading_fallback_used = True

    winner, feas = select_winner(results, policy, failed_keys=failed_keys)

    # 2c) --side fallback decision (§7): only when NO non-top candidate
    # survived the gates. 'reject' abandons this G; 'top' keeps the best
    # feasible (vertical) winner with a loud WARN.
    side_info: Optional[dict[str, Any]] = None
    side_reject = False
    if side is not None:
        from utils.side_gates import _is_non_top
        feas_non_top = [r for r in feas if _is_non_top(r.cand.family)]
        feas_top = [r for r in feas if r.cand.family == "top"]
        winner_lat = winner is not None and _is_non_top(winner.cand.family)
        side_info = {
            "enabled": True,
            "preset": str(att_cfg.active_preset),
            "extra_clearance_m": att_cfg.side_extra_clearance_m,
            "side_confirm": bool(att_cfg.side_confirm),
            "side_fallback": att_cfg.side_fallback,
            "collision_status": str(getattr(side, "collision_status", "unknown")),
            "collision_unchecked": not str(getattr(side, "collision_status", "")).startswith("checked"),
            "best_top_score": (None if not feas_top else feas_top[0].score),
            "best_side_score": (None if not feas_non_top else feas_non_top[0].score),
            "n_feasible_non_top": len(feas_non_top),
            "confirm_required": bool(winner_lat),
        }
        if winner_lat:
            side_info["winner_gates"] = winner.side_gates or {}
        elif not feas_non_top:
            if str(att_cfg.active_preset) != "prefer_side":
                # 20261128-01 fused auto preset: a top winner is a legitimate
                # scored outcome, not a lateral fallback — never reject and
                # never print the prefer_side WARN.
                if winner is not None:
                    side_info["note"] = "top winner (auto preset)"
                    log(f"[Fused] 本次选型 top 胜出 (preset={att_cfg.active_preset})")
            elif att_cfg.side_fallback == "reject":
                side_reject = True
            elif winner is not None:
                side_info["fallback"] = "top"
                log("[Side][WARN] 无可行横向候选，退回竖直抓取 "
                    "(attitude_select.side_fallback=top)")
        else:
            # Scored top winner while lateral candidates remain feasible —
            # the weights chose vertical; record it, no WARN needed.
            side_info["note"] = "top winner despite feasible lateral candidates"

    # 3) Observability record
    att_info = info["attitude_select"]
    att_info.update(
        weights=cfg_weights_public(att_cfg),
        side_min_tilt_deg=att_cfg.side_min_tilt_deg,
        ik_margin_deg=att_cfg.ik_margin_deg,
        finger_half_thickness_m=att_cfg.finger_half_thickness_m,
        param_sweep=(None if att_cfg.param_sweep is None else {
            "tilt_deg": att_cfg.param_sweep["tilt_deg"],
            "heading_offset_deg": att_cfg.param_sweep["heading_offset_deg"],
            "open_axes": att_cfg.param_sweep["open_axes"],
            "try_inward": att_cfg.param_sweep["try_inward"],
            # 2026-11-22 --side S6 task book T2: recorded only when
            # configured so the legacy param_sweep record stays
            # byte-identical without the field.
            **({"fallback_heading_offset_deg": att_cfg.param_sweep[
                "fallback_heading_offset_deg"]}
               if att_cfg.param_sweep.get("fallback_heading_offset_deg")
               is not None else {})}),
        n_candidates=len(pool),
        n_feasible=len(feas),
        grasp_3d=bool(getattr(att_cfg, "grasp_3d_enabled", False)),
        n_antipodal=sum(1 for r in results if r.cand.source_kind == "antipodal"),
        failed_keys=list(failed_keys),
        # 20261124-01 T4: which planner backend produced this record —
        # "cpp" when the wrapped check carries _cpp_planner.
        planner_backend=("cpp" if getattr(ik_check, "_cpp_planner", None)
                         is not None else "python"),
        heading_fallback_used=heading_fallback_used,
        candidates=[_result_public(r) for r in results],
        ranking=[_result_public(r) for r in feas[: max(1, att_cfg.top_k_report * 4)]],
    )
    if prefer_variant_keys is not None:
        att_info["fast_refine_used"] = bool(fast_refine_used)
        att_info["fast_refine_keys"] = [str(k) for k in prefer_variant_keys]
    if side_info is not None:
        att_info["side"] = side_info
    _print_attitude_report(results, feas, att_cfg, log)
    if side_info is not None:
        st = side_info.get("collision_status", "")
        if st.startswith("checked"):
            log(f"[Side] COLLISION CHECKED: 桌面/自碰撞/方块网格检查已启用 ({st})")
        else:
            log("[Side] COLLISION UNCHECKED: 相机支架未建模/碰撞检查未启用，"
                f"仅做桌面间隙检查 ({st}) — 不把'没报碰撞'当成安全")

    if side_reject:
        info["rejected"] = ("side_fallback=reject: no feasible lateral "
                            "candidate — this G is skipped")
        return None, None, info
    if winner is None:
        info["rejected"] = "no attitude candidate feasible"
        return None, None, info

    # 20261124-01 T4 执行前复核: a winner found through the cpp planner is
    # cross-verified once on the python chain (FK pose + python re-solve);
    # a divergence reruns the whole selection on the python backend.
    if (getattr(ik_check, "_cpp_planner", None) is not None
            and _winner_py_peer is not None and kin is not None
            and not _cpp_winner_poses_ok(winner, kin, _winner_py_peer, log)):
        log("[cpp-planner][WARN] winner pose recheck failed — rerunning "
            "selection with planner_backend='python'")
        g6, p6, inf = select_attitude_grasp(
            grasp, depth_mm, K, T_cam2base,
            table_z_fn=table_z_fn, ik_check=_winner_py_peer, q_seed=q_seed,
            kin=kin, att_cfg=att_cfg, grasp_cfg=grasp_cfg, ik_cfg=ik_cfg,
            failed_keys=failed_keys, max_joint_vel=max_joint_vel, log=log,
            measure_mode=measure_mode, ready_pitch_rad=ready_pitch_rad,
            fixed_pitch_rad=fixed_pitch_rad,
            pregrasp_offset_m=pregrasp_offset_m,
            insertion_depth_m=insertion_depth_m, table_z_m=table_z_m,
            min_base_z_m=min_base_z_m,
            fingertip_clearance_m=fingertip_clearance_m,
            top_band_m=top_band_m, erode_px=erode_px,
            min_cloud_points=min_cloud_points,
            steepest_max_tilt_deg=steepest_max_tilt_deg,
            steepest_step_deg=steepest_step_deg,
            steepest_square_ratio=steepest_square_ratio,
            steepest_max_open_m=steepest_max_open_m,
            fingertip_beyond_tcp_m=fingertip_beyond_tcp_m,
            table_plane=table_plane, max_reach_m=max_reach_m,
            side=side, prefer_variant_keys=prefer_variant_keys)
        if isinstance(inf, dict):
            (inf.setdefault("attitude_select", {})
             ["cpp_recheck"]) = "failed->python_rerun"
        return g6, p6, inf

    # 4) Return shape identical to build_base_frame_grasp for the winner.
    cand = winner.cand
    T_g = cand.T_grasp
    T_p = winner.T_pre_used
    grasp6d = mat4_to_pose6d(T_g)
    pre6d = mat4_to_pose6d(T_p)
    att_info.update(
        family=cand.family, source=cand.source, source_kind=cand.source_kind,
        variant_key=cand.variant_key, tilt_deg=cand.tilt_deg,
        heading_offset_deg=cand.heading_offset_deg, open_axis=cand.open_axis,
        dir_label=cand.dir_label, score=winner.score, terms=winner.terms,
        q_grasp_deg=np.degrees(np.asarray(winner.q_g)).tolist(),
        pregrasp_offset_used_m=winner.pregrasp_offset_used_m,
        finger_low_m=winner.finger_low_m,
    )
    # Downstream readers of the legacy steepest info keys.
    info["tilt_deg"] = round(float(cand.tilt_deg), 1)
    info["tilt_dir"] = cand.dir_label or "template"
    info["open_axis"] = cand.open_axis or ""
    # Actual gripper open direction (tool-y) projected to base XY — honest
    # for every source, including templates whose jaw axis differs.
    ty = T_g[:3, 1]
    nrm = float(math.hypot(ty[0], ty[1]))
    info["open_dir_xy"] = ([float(ty[0] / nrm), float(ty[1] / nrm)] if nrm > 1e-9 else None)
    info["calculated_grasp_z_m"] = float(T_g[2, 3])
    info["z_clamped"] = bool(cand.pose_info.get("z_clamped", False))
    info["grasp6d"] = grasp6d
    info["pregrasp6d"] = pre6d
    info["target_xyz_m"] = T_g[:3, 3].tolist()
    return grasp6d, pre6d, info


def cfg_weights_public(cfg: AttitudeConfig) -> dict[str, float]:
    return {k: float(v) for k, v in cfg.weights.items()}


def _result_public(r: CandidateResult) -> dict[str, Any]:
    c = r.cand
    d = {
        "variant_key": c.variant_key,
        "source": c.source,
        "source_kind": c.source_kind,
        "family": c.family,
        "tilt_deg": round(float(c.tilt_deg), 2),
        "heading_offset_deg": round(float(c.heading_offset_deg), 2),
        "open_axis": c.open_axis,
        "dir": c.dir_label,
        "feasible": bool(r.feasible),
        "dead_stage": r.dead_stage,
        "dead_reason": r.dead_reason,
        "score": (None if r.score is None else round(float(r.score), 4)),
        "terms": ({k: round(float(v), 4) for k, v in r.terms.items()} if r.terms else {}),
        "alt_seed": bool(r.alt_seed),
    }
    # --side only: per-leg min clearances / lift dz for candidates that went
    # through the §3-§5 gates. Absent entirely without --side so the scored
    # record stays byte-identical to the pre-side shape.
    if r.side_gates:
        d["side_gates"] = r.side_gates
    return d


def _print_attitude_report(
    results: list[CandidateResult],
    feas: list[CandidateResult],
    cfg: AttitudeConfig,
    log: Callable[..., Any],
) -> None:
    n_dead = {}
    for r in results:
        if not r.feasible:
            key = r.dead_stage or "?"
            n_dead[key] = n_dead.get(key, 0) + 1
    log(f"[Attitude] 候选 {len(results)} 个，可行 {len(feas)} 个，"
        f"死因分布 {n_dead or '{}'}")
    for i, r in enumerate(feas[: max(1, cfg.top_k_report)]):
        c = r.cand
        t = r.terms
        log(f"[Attitude] #{i + 1} {c.family}/{c.source} tilt={c.tilt_deg:.1f} "
            f"head={c.heading_offset_deg:+.1f} score={r.score:.3f} "
            f"(tilt={t.get('tilt_pref', 0):.3f} twist={t.get('wrist_twist', 0):.3f} "
            f"branch={t.get('dmax_norm', 0):.3f} path={t.get('dsum_norm', 0):.3f} "
            f"marg={t.get('margin_pen', 0):.3f} sing={t.get('sing_pen', 0):.3f} "
            f"clear={t.get('clear_pen', 0):.3f} open={t.get('opening_pen', 0):.3f} "
            f"radial={t.get('radial_align', 0):+.3f})"
            + (" alt_seed" if r.alt_seed else ""))
    shown = 0
    for r in results:
        if not r.feasible and shown < 12:
            c = r.cand
            log(f"[Attitude]   x {c.family}/{c.source} tilt={c.tilt_deg:.1f} "
                f"-> {r.dead_stage}: {r.dead_reason}")
            shown += 1
    if sum(1 for r in results if not r.feasible) > shown:
        log(f"[Attitude]   ... 其余 {sum(1 for r in results if not r.feasible) - shown} 个拒绝候选见 info.json")
