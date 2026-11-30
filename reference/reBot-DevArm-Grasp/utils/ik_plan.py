"""Candidate scoring, scene collision builder, and template sweep source.

Retains the active ScorePolicy, score_total, build_block_scene, and
TemplateSweepSource shared by attitude_candidates, side_gates, and VLM advisor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

try:
    from .ik_geometry import IKTemplate, FingerGeom, compose_grasp_pose
except ImportError:  # pragma: no cover - flat import when run from utils/
    from ik_geometry import IKTemplate, FingerGeom, compose_grasp_pose


@dataclass
class ScorePolicy:
    """Ranking weights (normalised bounded terms, lower = better)."""
    w_dmax: float = 1.0       # max|dq| vs taught / pi
    w_dsum: float = 0.3       # sum|dq_home->raised| / (6*pi)
    w_path: float = 0.5       # execution route joint length / (6*pi)
    w_margin: float = 0.5     # 1 - min normalised joint-limit margin along route
    w_singular: float = 1.0   # 1 - worst_sv/sv_ref, clipped [0,1]
    sv_ref: float = 0.15      # tag sv_ref
    sv_samples: int = 9       # conditioning samples over the route (tag path_samples)
    top_k: int = 12
    failed_mode: str = "penalize"   # 'penalize' (score += penalty) | 'exclude'
    failed_penalty: float = 5.0
    # Ordinary-G attitude_select terms (utils/attitude_candidates.py).
    w_tilt_pref: float = 0.0    # tilt_deg/90 — positive prefers vertical
    w_wrist_twist: float = 0.0  # sum|J4,J5,J6 dq vs seed| / (3*pi)
    w_clear_pen: float = 0.0    # 1 - finger_low_above_table / clear_ref
    w_opening_pen: float = 0.0  # closing-axis block extent / max_open_m
    w_radial_align: float = 0.0
    # 20261128-02 VLM soft biases (utils/grasp_vlm_advisor.py).
    w_tilt_target: float = 0.0     # |tilt_deg - tilt_target_deg| / 90
    w_heading_pref: float = 0.0    # heading sign agreement in [-1, 1]
    w_open_axis_pref: float = 0.0  # open_axis match in {-1, 0, +1}
    tilt_target_deg: Optional[float] = None
    heading_pref_sign: int = 0     # -1 left / +1 right / 0 none
    open_axis_pref: Optional[str] = None   # "short" | "long" | None

    @classmethod
    def from_dict(cls, d: Optional[dict[str, Any]]) -> "ScorePolicy":
        p = cls()
        for k, v in (d or {}).items():
            if k == "enabled":
                continue
            if not hasattr(p, k):
                raise ValueError(f"scoring: unknown key {k}")
            setattr(p, k, v)
        if p.failed_mode not in ("penalize", "exclude"):
            raise ValueError("scoring.failed_mode must be penalize|exclude")
        return p


def _margin_norm(lo: np.ndarray, hi: np.ndarray, q: np.ndarray) -> float:
    """Worst joint-limit clearance, normalised 1.0 at range centre."""
    span = (hi - lo) / 2.0
    return float(np.min(np.minimum(q - lo, hi - q) / span))


def score_total(terms: dict[str, float], policy: ScorePolicy) -> float:
    return float(policy.w_dmax * terms["dmax_norm"]
                 + policy.w_dsum * terms["dsum_norm"]
                 + policy.w_path * terms["path_norm"]
                 + policy.w_margin * terms["margin_pen"]
                 + policy.w_singular * terms["sing_pen"]
                 + policy.w_tilt_pref * terms.get("tilt_pref", 0.0)
                 + policy.w_wrist_twist * terms.get("wrist_twist", 0.0)
                 + policy.w_clear_pen * terms.get("clear_pen", 0.0)
                 + policy.w_opening_pen * terms.get("opening_pen", 0.0)
                 + policy.w_radial_align * terms.get("radial_align", 0.0)
                 + policy.w_tilt_target * terms.get("tilt_target_dev", 0.0)
                 + policy.w_heading_pref * terms.get("heading_pref", 0.0)
                 + policy.w_open_axis_pref * terms.get("open_axis_pref", 0.0))


def _sign_variants(tpl: IKTemplate, frame: dict[str, Any]) -> list[tuple[float, float]]:
    amb = frame.get("ambiguous", {})
    ss = [1.0, -1.0] if amb.get("short") else [1.0]
    sl = [1.0, -1.0] if amb.get("long") else [1.0]
    return [(a, b) for a in ss for b in sl]


def build_block_scene(frame: dict[str, Any],
                      table_z_fn: Callable[[float, float], float]) -> Any:
    """Scene for mesh-collision checks: tabletop box + the measured block."""
    from .rs_kinematics import Scene
    cx, cy = (float(v) for v in frame["center_xy"])
    tz = float(table_z_fn(cx, cy))
    scene = Scene.tabletop(tz)
    rect = frame.get("top_rect_m") or (0.0, 0.0)
    z_top = float(frame.get("z_top", tz))
    h = max(0.005, z_top - tz)
    if rect[0] > 0.0 and rect[1] > 0.0:
        T = np.eye(4)
        T[:3, :3] = np.column_stack([np.asarray(frame["e_short"], dtype=np.float64),
                                     np.asarray(frame["e_long"], dtype=np.float64),
                                     np.array([0.0, 0.0, 1.0])])
        T[:3, 3] = [cx, cy, tz + h / 2.0]
        scene.add_box("block", [float(rect[0]), float(rect[1]), h], T)
    return scene


@dataclass
class GraspCandidate:
    """One fully-resolved grasp pose proposal: the swept template instance,
    the sign/jaw choices, and the composed pose (or its rejection)."""
    template: IKTemplate          # expanded clone (swept values baked in)
    base_name: str                # name of the configured template it came from
    group_key: str                # records are grouped/compared within this key
    variant_key: str              # stable id: params + signs + resolved jaw
    sign_short: float
    sign_long: float
    jaw_sign: Optional[float]     # requested; None = auto from tool_z_hint
    T_grasp: Optional[np.ndarray]
    pose_info: dict[str, Any]
    prior_q: np.ndarray           # seed/prefer reference (taught config)


def _sweep_values(spec: dict[str, Any], key: str, base: float) -> list[float]:
    rng = spec.get(key)
    if rng is None:
        return [float(base)]
    lo, hi, st = (float(v) for v in rng)
    n = int(round((hi - lo) / st))
    return [round(lo + i * st, 6) for i in range(n + 1)]


class CandidateSource:
    """Minimal provider interface: frame in, candidates out."""

    def generate(self, frame: dict[str, Any]) -> list[GraspCandidate]:
        raise NotImplementedError


class TemplateSweepSource(CandidateSource):
    """Taught templates x optional sweep ranges x sign/jaw variants."""

    def __init__(self, templates: Sequence[IKTemplate], *, table_z_fn: Callable,
                 finger: FingerGeom, clearance_m: float, max_raise_m: float) -> None:
        self.templates = list(templates)
        self.table_z_fn = table_z_fn
        self.finger = finger
        self.clearance_m = clearance_m
        self.max_raise_m = max_raise_m

    def generate(self, frame: dict[str, Any]) -> list[GraspCandidate]:
        out: list[GraspCandidate] = []
        for tpl in self.templates:
            spec = tpl.sweep or {}
            tilts = _sweep_values(spec, "tilt_deg", tpl.tilt_below_horizontal_deg)
            heads = ([tpl.heading_offset_deg] if not tpl.is_side
                     else _sweep_values(spec, "heading_offset_deg", tpl.heading_offset_deg))
            jaws = [None] if not spec.get("jaw_sign") else [float(j) for j in spec["jaw_sign"]]
            for tilt in tilts:
                for head in heads:
                    d = asdict(tpl)
                    d.pop("sweep", None)
                    d.update(tilt_below_horizontal_deg=tilt, heading_offset_deg=head)
                    etpl = IKTemplate.from_dict(d)     # re-validated
                    for jaw in jaws:
                        parts = []
                        if len(tilts) > 1 or tilt != tpl.tilt_below_horizontal_deg:
                            parts.append(f"t{tilt:g}")
                        if len(heads) > 1 or head != tpl.heading_offset_deg:
                            parts.append(f"h{head:+g}")
                        if jaw is not None:
                            parts.append(f"j{int(jaw):+d}")
                        group = tpl.name + ("/" + ",".join(parts) if parts else "")
                        for s_s, s_l in _sign_variants(tpl, frame):
                            T_g, pinfo = compose_grasp_pose(
                                etpl, frame, sign_short=s_s, sign_long=s_l,
                                jaw_sign=jaw, table_z_fn=self.table_z_fn,
                                finger=self.finger, clearance_m=self.clearance_m,
                                max_raise_m=self.max_raise_m)
                            j_res = pinfo.get("jaw_sign", jaw if jaw is not None else 0.0)
                            vkey = f"{group}|s{int(s_s):+d}{int(s_l):+d}|j{int(j_res):+d}" if j_res \
                                else f"{group}|s{int(s_s):+d}{int(s_l):+d}|jA"
                            out.append(GraspCandidate(
                                template=etpl, base_name=tpl.name, group_key=group,
                                variant_key=vkey, sign_short=s_s, sign_long=s_l,
                                jaw_sign=jaw, T_grasp=T_g, pose_info=pinfo,
                                prior_q=tpl.q_taught))
        return out
