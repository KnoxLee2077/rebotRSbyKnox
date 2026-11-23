"""Candidate scoring and plan_all orchestration for --IK.

Split from utils/ik_candidates.py (2026-11-16): score policy, candidate
generation, per-segment planning and trajectory dict assembly."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

try:
    from .ik_geometry import IKTemplate, FingerGeom, compose_grasp_pose
    from .arm_planner import ArmPlanner, _reverse_stage_marks, _horiz_angle_deg, shifted
except ImportError:  # pragma: no cover - flat import when run from utils/
    from ik_geometry import IKTemplate, FingerGeom, compose_grasp_pose
    from arm_planner import ArmPlanner, _reverse_stage_marks, _horiz_angle_deg, shifted


# ---------------------------------------------------------------------------
# Candidate planning
# ---------------------------------------------------------------------------

@dataclass
class PlanParams:
    pregrasp_offset_m: float = 0.08
    demo_raise_m: float = 0.05
    lift_m: float = 0.08
    min_lift_m: float = 0.02
    lift_step_m: float = 0.01
    max_raise_m: float = 0.015
    pre_top_clear_m: float = 0.008    # vertical pregrasp: fingertips above block top


@dataclass
class ScorePolicy:
    """Ranking weights — copied verbatim from
    backup/pre-purge-20261107:scripts/rs_kinematics/grasp.py GraspPolicy
    (normalised bounded terms, lower = better). Only the reference frame
    differs: dmax is vs the taught config (plan §打分), dsum is the
    already-computed q_home travel cost."""
    w_dmax: float = 1.0       # max|dq| vs taught / pi
    w_dsum: float = 0.3       # sum|dq_home->raised| / (6*pi)
    w_path: float = 0.5       # execution route joint length / (6*pi)
    w_margin: float = 0.5     # 1 - min normalised joint-limit margin along route
    w_singular: float = 1.0   # 1 - worst_sv/sv_ref, clipped [0,1]
    sv_ref: float = 0.15      # tag sv_ref
    sv_samples: int = 9       # conditioning samples over the route (tag path_samples)
    # pruning + retry policy (local, not tag numbers)
    top_k: int = 12           # (variant, branch) pairs that get full segment plans
    failed_mode: str = "penalize"   # 'penalize' (score += penalty) | 'exclude'
    failed_penalty: float = 5.0
    # Ordinary-G attitude_select terms (utils/attitude_candidates.py). All
    # default 0 -> --IK scoring output is bit-identical; only the G-flow
    # candidate pool supplies the matching term keys.
    w_tilt_pref: float = 0.0    # tilt_deg/90 — positive prefers vertical
    w_wrist_twist: float = 0.0  # sum|J4,J5,J6 dq vs seed| / (3*pi)
    w_clear_pen: float = 0.0    # 1 - finger_low_above_table / clear_ref
    w_opening_pen: float = 0.0  # closing-axis block extent / max_open_m
    # 2026-11-21 --side task book T2-D: raw radial alignment in [-1, 1]
    # (dot of approach tool_x XY vs base->object radial XY). NEGATIVE
    # weight prefers the radial approach — same convention as
    # prefer_side's tilt_pref: -1.0 preferring larger tilt.
    w_radial_align: float = 0.0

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
    """Worst joint-limit clearance, normalised 1.0 at range centre
    (tag grasp._margin_norm)."""
    span = (hi - lo) / 2.0
    return float(np.min(np.minimum(q - lo, hi - q) / span))


# Execution route = the segments the arm actually flies for the grasp
# (demo legs are replay-only and share to_raised's path backwards anyway).
EXEC_SEGS = ("to_raised", "descend", "approach", "lift", "to_home")


def _route_stats(planner: ArmPlanner, traj: dict[str, np.ndarray],
                 sv_samples: int) -> tuple[float, float, float]:
    """(path_len_rad, min_margin_norm, min_sv) over the execution route."""
    path_len, min_marg, min_sv = 0.0, math.inf, math.inf
    lo, hi, span = planner.lo, planner.hi, (planner.hi - planner.lo) / 2.0
    budget = max(1, int(sv_samples))
    for name in EXEC_SEGS:
        pts = traj.get(name)
        if pts is None or len(pts) == 0:
            continue
        if len(pts) > 1:
            path_len += float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        m = np.minimum(pts - lo, hi - pts) / span
        min_marg = min(min_marg, float(np.min(m)))
        # conditioning: sv_samples spread across the segment
        idxs = np.unique(np.linspace(0, len(pts) - 1,
                                     min(len(pts), budget)).astype(int))
        for i in idxs:
            min_sv = min(min_sv, planner.task_sv_min(pts[int(i)]))
    return path_len, min_marg, min_sv


def score_terms(planner: ArmPlanner, rec: dict[str, Any],
                policy: ScorePolicy) -> Optional[dict[str, float]]:
    """The five bounded score parts of a feasible record (tag
    _score_candidate structure; references per ScorePolicy doc)."""
    traj = rec.get("_traj")
    if not traj or rec.get("dq_branch_max_deg") is None:
        return None
    path_len, min_marg, min_sv = _route_stats(planner, traj, policy.sv_samples)
    return {
        "dmax_norm": math.radians(rec["dq_branch_max_deg"]) / math.pi,
        "dsum_norm": rec["cost"] / (6.0 * math.pi),
        "path_norm": path_len / (6.0 * math.pi),
        "margin_pen": 1.0 - min_marg,
        "sing_pen": float(np.clip(1.0 - min_sv / policy.sv_ref, 0.0, 1.0)),
    }


def score_total(terms: dict[str, float], policy: ScorePolicy) -> float:
    # The three attitude terms are read with .get(..., 0.0): --IK score_terms
    # never emits them, so existing scoring stays bit-identical.
    return float(policy.w_dmax * terms["dmax_norm"]
                 + policy.w_dsum * terms["dsum_norm"]
                 + policy.w_path * terms["path_norm"]
                 + policy.w_margin * terms["margin_pen"]
                 + policy.w_singular * terms["sing_pen"]
                 + policy.w_tilt_pref * terms.get("tilt_pref", 0.0)
                 + policy.w_wrist_twist * terms.get("wrist_twist", 0.0)
                 + policy.w_clear_pen * terms.get("clear_pen", 0.0)
                 + policy.w_opening_pen * terms.get("opening_pen", 0.0)
                 + policy.w_radial_align * terms.get("radial_align", 0.0))


def _coarse_terms(planner: ArmPlanner, q: np.ndarray, prior_q: np.ndarray,
                  sv: float, policy: ScorePolicy) -> dict[str, float]:
    """Pre-generation score from what a solved branch already knows:
    dmax vs taught, endpoint margin, endpoint conditioning."""
    return {
        "dmax_norm": float(np.max(np.abs(q - prior_q))) / math.pi,
        "margin_pen": 1.0 - _margin_norm(planner.lo, planner.hi, q),
        "sing_pen": float(np.clip(1.0 - sv / policy.sv_ref, 0.0, 1.0)),
    }


def _coarse_total(terms: dict[str, float], policy: ScorePolicy) -> float:
    return float(policy.w_dmax * terms["dmax_norm"]
                 + policy.w_margin * terms["margin_pen"]
                 + policy.w_singular * terms["sing_pen"])


def _sign_variants(tpl: IKTemplate, frame: dict[str, Any]) -> list[tuple[float, float]]:
    amb = frame.get("ambiguous", {})
    ss = [1.0, -1.0] if amb.get("short") else [1.0]
    sl = [1.0, -1.0] if amb.get("long") else [1.0]
    return [(a, b) for a in ss for b in sl]


def build_block_scene(frame: dict[str, Any],
                      table_z_fn: Callable[[float, float], float]) -> Any:
    """Scene for mesh-collision checks: tabletop box + the measured block.

    The tabletop is checked against every link EXCEPT base_link (the arm
    stand is inside it structurally — see _SCENE_SKIP_NAMES). The block is
    a box built from the measured top face (top_rect_m) extruded down to
    the table; segment rules decide which links pair with it.

    The box is centred on frame['center_xy'] — whichever origin
    center_source selected (top_surface or ordinary). Axes still come
    from the top-face rectangle, so a centre switch only translates the
    box, it does not rotate it."""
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


# Per-segment block pairing rules (plan: all links vs block except where the
# jaw may surround it). Self + table are always checked when a scene is
# passed. Segments after the gripper closes treat the block as HELD and do
# not re-check it (it moves with the gripper, the static scene box stays).
COL_BLOCK_MODE = {
    "demo_in": "all", "demo_out": "all", "to_raised": "all",
    "descend": "all", "approach": "no_fingers",
    "lift": "none", "to_home": "none",
}


def plan_lift(planner: ArmPlanner, q_grasp: np.ndarray, pp: PlanParams,
              col_scene: Any = None, col_block: str = "none") -> tuple[Optional[np.ndarray], dict[str, Any]]:
    """Straight-up lift from FK(q_grasp): largest dz in [min_lift, lift]
    whose Cartesian segment verifies. Fallback: back out along -tool_x."""
    T_g = planner.fk(q_grasp)
    tried = []
    n = int(round((pp.lift_m - pp.min_lift_m) / pp.lift_step_m)) + 1
    for i in range(n):
        dz = round(pp.lift_m - i * pp.lift_step_m, 6)
        pts, inf = planner.cart_segment(q_grasp, shifted(T_g, [0.0, 0.0, dz]), planner.lim.lift_lin_vel,
                                        col_scene=col_scene, col_block=col_block)
        if pts is not None:
            return pts, {"kind": "straight_up", "dz_m": dz, **inf, "tried": tried}
        tried.append({"dz_m": dz, "reason": inf.get("rejected")})
    back = -T_g[:3, 0] * pp.pregrasp_offset_m
    pts, inf = planner.cart_segment(q_grasp, shifted(T_g, back), planner.lim.lift_lin_vel,
                                    col_scene=col_scene, col_block=col_block)
    if pts is not None:
        return pts, {"kind": "back_out_tool_x", **inf, "tried": tried}
    return None, {"kind": None, "rejected": "no feasible lift or back-out", "tried": tried}


# ---------------------------------------------------------------------------
# Candidate sources — Q3(c): the provider is an interface. TemplateSweepSource
# expands the taught templates (optional per-template `sweep` ranges) into
# fully-determined GraspCandidate poses; other providers (e.g. GraspNet) can
# plug in by emitting the same dataclass.
# ---------------------------------------------------------------------------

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
    """Taught templates x optional sweep ranges x sign/jaw variants.

    With no `sweep` configured the emitted poses are exactly what the old
    per-template loop produced (sign variants on ambiguous axes, jaw sign
    from tool_z_hint). Compose needs the same geometric context the
    planner uses, so it is handed in at construction."""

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


def candidate_by_key(source: CandidateSource, frame: dict[str, Any],
                     variant_key: str) -> Optional[GraspCandidate]:
    """Re-derive ONE candidate by its variant_key — the generation is
    deterministic, so this reproduces the identical T_grasp/sign/jaw the
    demonstrated record was planned from (used by _execute)."""
    for c in source.generate(frame):
        if c.variant_key == variant_key:
            return c
    return None


def plan_candidate(
    planner: ArmPlanner,
    cand: GraspCandidate,
    frame: dict[str, Any],
    q_home: np.ndarray,
    pp: PlanParams,
    scene: Any = None,
    forced_q_g: Optional[np.ndarray] = None,
    score_policy: Optional[ScorePolicy] = None,
) -> dict[str, Any]:
    """Fully pre-verify ONE resolved candidate. Returns a JSON-able record;
    record['feasible'] says whether it may be demonstrated/selected.
    Trajectories are kept under record['_traj'] (numpy, not logged).
    forced_q_g: an ik_all branch already validated — skips the internal
    grasp solve so the ranked planner can pin the chosen branch."""
    lim = planner.lim
    tpl = cand.template
    q_home = np.asarray(q_home, dtype=np.float64)[: planner.n]
    if planner._col_enabled and scene is None:
        scene = build_block_scene(frame, planner.table_z_fn)
    rec: dict[str, Any] = {"name": tpl.name, "label": tpl.label,
                           "variant_key": cand.variant_key, "group_key": cand.group_key,
                           "sign_short": cand.sign_short, "sign_long": cand.sign_long,
                           "jaw_sign": cand.jaw_sign, "feasible": False}
    rec["pose"] = cand.pose_info
    T_g = cand.T_grasp
    if T_g is None:
        rec["reason"] = cand.pose_info.get("rejected")
        return rec
    else:
        pre_off = pp.pregrasp_offset_m if tpl.pregrasp_offset_m is None else tpl.pregrasp_offset_m
        # Vertical approaches may shorten the pregrasp (folded-arm joint
        # limits) but the fingertips must stay pre_top_clear_m above the
        # measured block top there; side approaches keep the full offset.
        pre_min = pre_off
        if not tpl.is_side:
            tip_low = float(np.min((planner.finger_local @ T_g[:3, :3].T)[:, 2])) + float(T_g[2, 3])
            pre_min = min(pre_off, max(0.0, float(frame["z_top"]) + pp.pre_top_clear_m - tip_low))
        rec.update(T_grasp=T_g.tolist())
        qt = np.asarray(cand.prior_q, dtype=np.float64)
        if forced_q_g is not None:
            q_g, ig = np.asarray(forced_q_g, dtype=np.float64)[: planner.n], {"tried": ["ik_all"]}
        else:
            q_g, ig = planner.ik(T_g, [qt, q_home], prefer=qt)
        if q_g is None:
            rec["reason"] = f"grasp IK failed ({','.join(ig['tried'])})"
            return rec
        dq_t = np.degrees(q_g - qt)
        rec.update(q_grasp_deg=np.degrees(q_g).tolist(), dq_vs_taught_deg=dq_t.tolist(),
                   grasp_margin_deg=planner.margin_deg(q_g),
                   heading_offset_deg=float(tpl.heading_offset_deg))
        if float(np.max(np.abs(dq_t))) > lim.branch_tol_deg:
            rec["reason"] = f"IK branch differs from taught by {np.max(np.abs(dq_t)):.0f}deg"
            return rec
        q_p, ip, T_p = None, {"tried": []}, None
        off = pre_off
        while off >= pre_min - 1e-9:
            T_try = shifted(T_g, -T_g[:3, 0] * off)
            q_p, ip = planner.ik(T_try, [q_g, qt], prefer=q_g)
            if q_p is not None:
                T_p = T_try
                break
            off = round(off - 0.005, 6)
        if q_p is None:
            rec["reason"] = (f"pregrasp IK failed down to {pre_min*1000:.0f} mm offset ({','.join(ip['tried'])})")
            return rec
        rec.update(T_pregrasp=T_p.tolist(), pregrasp_offset_m=off, pregrasp_offset_min_m=pre_min)
        # demo / approach-start pose: pregrasp raised by demo_raise_m, or by
        # less (down to 0) where the arm cannot reach that high.
        q_r, T_r, raise_used = None, None, None
        nr = int(round(pp.demo_raise_m / 0.01))
        for i in range(nr + 1):
            dz = round(pp.demo_raise_m - i * 0.01, 6)
            if dz < 0.0:
                break
            T_try = shifted(T_p, [0.0, 0.0, dz])
            q_try, _ = planner.ik(T_try, [q_p, q_g], prefer=q_p)
            if q_try is None:
                continue
            if dz > 0.0:
                p_try, _ = planner.cart_segment(q_try, T_p, lim.approach_lin_vel)
                if p_try is None:
                    continue
            q_r, T_r, raise_used = q_try, T_try, dz
            break
        if q_r is None:
            rec["reason"] = "demo/raised pose IK failed"
            return rec
        rec.update(q_pregrasp_deg=np.degrees(q_p).tolist(), q_demo_deg=np.degrees(q_r).tolist(),
                   T_demo=T_r.tolist(), demo_raise_m=raise_used)
        segs: dict[str, Any] = {}
        traj: dict[str, np.ndarray] = {}
        jstage = str(getattr(lim, "joint_staging", "none")) == "j1_first"
        stage_map: dict[str, list] = {}
        # demo (and the real approach start): home -> raised, joint space
        if jstage:
            pts, stage_map["demo_in"] = planner.staged_joint_segment(
                q_home, q_r, lim.demo_joint_vel, lim.demo_joint_acc, outbound=True)
        else:
            pts = planner.joint_segment(q_home, q_r, lim.demo_joint_vel, lim.demo_joint_acc)
        ok, st = planner.verify(pts, col_scene=scene, col_block=COL_BLOCK_MODE["demo_in"])
        segs["demo_in"] = st
        if not ok:
            rec.update(segments=segs, reason=f"demo move: {st['reason']}")
            return rec
        traj["demo_in"] = pts
        traj["demo_out"] = pts[::-1].copy()
        segs["demo_out"] = dict(st)
        if jstage:
            stage_map["demo_out"] = _reverse_stage_marks(stage_map["demo_in"], len(pts))
            segs["demo_in"]["stages"] = [[nm, int(i)] for nm, i in stage_map["demo_in"]]
            segs["demo_out"]["stages"] = [[nm, int(i)] for nm, i in stage_map["demo_out"]]
        # execution approach
        if jstage:
            pts, stage_map["to_raised"] = planner.staged_joint_segment(
                q_home, q_r, lim.exec_joint_vel, lim.exec_joint_acc, outbound=True)
        else:
            pts = planner.joint_segment(q_home, q_r, lim.exec_joint_vel, lim.exec_joint_acc)
        ok, st = planner.verify(pts, col_scene=scene, col_block=COL_BLOCK_MODE["to_raised"])
        segs["to_raised"] = st
        if not ok:
            rec.update(segments=segs, reason=f"to raised: {st['reason']}")
            return rec
        traj["to_raised"] = pts
        if jstage:
            segs["to_raised"]["stages"] = [[nm, int(i)] for nm, i in stage_map["to_raised"]]
        if raise_used > 0.0:
            pts, inf = planner.cart_segment(pts[-1], T_p, lim.approach_lin_vel,
                                            col_scene=scene, col_block=COL_BLOCK_MODE["descend"])
            segs["descend"] = inf
            if pts is None:
                rec.update(segments=segs, reason=f"descend: {inf.get('rejected')}")
                return rec
            segs["descend"].update(planner.verify(pts)[1])
        else:
            pts = pts[-1:].copy()
            segs["descend"] = {"skipped": "demo pose == pregrasp"}
        traj["descend"] = pts
        prefer_joint = str(getattr(lim, "approach_method", "cartesian")) == "joint_if_straight"
        q_app0 = pts[-1]
        pts, inf = planner.cart_segment(q_app0, T_g, lim.approach_lin_vel,
                                        col_scene=scene, col_block=COL_BLOCK_MODE["approach"],
                                        prefer_joint=prefer_joint)
        segs["approach"] = inf
        if pts is None:
            rec.update(segments=segs, reason=f"approach: {inf.get('rejected')}")
            return rec
        segs["approach"].update(planner.verify(pts)[1])
        segs["approach"]["joint_travel_deg"] = np.degrees(pts[-1] - q_app0).tolist()
        T_app0 = planner.fk(q_app0)
        segs["approach"]["approach_vs_radial_deg"] = _horiz_angle_deg(
            T_g[:2, 3] - T_app0[:2, 3], frame["center_xy"])
        traj["approach"] = pts
        q_g_exec = pts[-1]
        rec["q_grasp_exec_deg"] = np.degrees(q_g_exec).tolist()
        pts, inf = plan_lift(planner, q_g_exec, pp,
                             col_scene=scene, col_block=COL_BLOCK_MODE["lift"])
        segs["lift"] = inf
        if pts is None:
            rec.update(segments=segs, reason="lift: no feasible straight-up lift or back-out")
            return rec
        segs["lift"].update(planner.verify(pts, col_scene=scene, col_block=COL_BLOCK_MODE["lift"])[1])
        traj["lift"] = pts
        if jstage:
            pts, stage_map["to_home"] = planner.staged_joint_segment(
                pts[-1], q_home, lim.exec_joint_vel, lim.exec_joint_acc, outbound=False)
        else:
            pts = planner.joint_segment(pts[-1], q_home, lim.exec_joint_vel, lim.exec_joint_acc)
        ok, st = planner.verify(pts, col_scene=scene, col_block=COL_BLOCK_MODE["to_home"])
        segs["to_home"] = st
        if not ok:
            rec.update(segments=segs, reason=f"return home: {st['reason']}")
            return rec
        traj["to_home"] = pts
        if jstage:
            segs["to_home"]["stages"] = [[nm, int(i)] for nm, i in stage_map["to_home"]]
            traj["_stages"] = stage_map
        rec.update(segments=segs, feasible=True, reason="ok",
                   cost=float(np.sum(np.abs(q_r - q_home))),
                   dq_branch_max_deg=float(np.max(np.abs(dq_t))))
        rec["_traj"] = traj
        if score_policy is not None:
            terms = score_terms(planner, rec, score_policy)
            if terms is not None:
                rec["score_terms"] = terms
                rec["score"] = score_total(terms, score_policy)
        return rec


def plan_group(planner: ArmPlanner, cands: Sequence[GraspCandidate],
               frame: dict[str, Any], q_home: np.ndarray, pp: PlanParams,
               scene: Any = None) -> dict[str, Any]:
    """Plan every candidate of one group, return the best feasible record
    with the others under 'variants' (same shape as the old per-template
    record). Best = smallest dq_branch_max_deg."""
    best: Optional[dict[str, Any]] = None
    variants: list[dict[str, Any]] = []
    # Scores are recorded for every feasible variant (tag weights). The
    # pick inside one sweep-combo stays "smallest |dq| vs taught", which is
    # what the no-sweep baseline compares against. Across combos of one
    # template, collapse_templates picks the lowest score.
    policy = ScorePolicy()
    for cand in cands:
        rec = plan_candidate(planner, cand, frame, q_home, pp, scene=scene)
        if rec.get("feasible"):
            terms = score_terms(planner, rec, policy)
            if terms is not None:
                rec["score_terms"] = terms
                rec["score"] = score_total(terms, policy)
        variants.append(rec)
        if rec.get("feasible") and (best is None
                                    or rec["dq_branch_max_deg"] < best["dq_branch_max_deg"]):
            best = rec
    if best is None:
        out = dict(variants[-1]) if variants else {
            "name": cands[0].base_name if cands else "?",
            "label": cands[0].template.label if cands else "?",
            "feasible": False, "reason": "no variant"}
        out["variants"] = [{k: v for k, v in r.items() if k != "_traj"} for r in variants]
        return out
    if len(variants) > 1:
        best = dict(best)
        best["variants"] = [{k: v for k, v in r.items() if k != "_traj"} for r in variants]
    return best


def collapse_templates(recs: Sequence[dict[str, Any]], planner: ArmPlanner,
                       policy: Optional[ScorePolicy] = None) -> list[dict[str, Any]]:
    """One displayed record per template name.

    Every feasible variant is scored with `policy` (tag weights when None).
    The shown record is the lowest score; the rest stay under 'variants'
    with their scores, so info.json keeps the whole search. Infeasible
    templates stay visible with their rejection. Does not change plan_all's
    per-combo output — callers that compare that (the sweep baseline) are
    unaffected."""
    policy = policy or ScorePolicy()
    order: list[str] = []
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in recs:
        name = str(rec.get("name") or "?")
        if name not in groups:
            order.append(name)
            groups[name] = []
        groups[name].append(rec)
    out: list[dict[str, Any]] = []
    for name in order:
        pool: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rec in groups[name]:
            for item in (rec, *(rec.get("variants") or [])):
                key = str(item.get("variant_key") or id(item))
                if key in seen:
                    continue
                seen.add(key)
                pool.append(item)
        for rec in pool:
            if rec.get("feasible") and rec.get("score") is None and rec.get("_traj") is not None:
                terms = score_terms(planner, rec, policy)
                if terms is not None:
                    rec["score_terms"] = terms
                    rec["score"] = score_total(terms, policy)
        feas = [r for r in pool if r.get("feasible") and r.get("score") is not None]
        shown = dict(min(feas, key=lambda r: r["score"]) if feas else pool[0])
        shown["variants"] = [jsonable_candidate(r) for r in pool]
        shown["n_variants"] = len(pool)
        shown["n_feasible"] = sum(1 for r in pool if r.get("feasible"))
        out.append(shown)
    for i, rec in enumerate(out):
        rec["index"] = i + 1
    return out


def plan_all(planner: ArmPlanner, templates: Sequence[IKTemplate],
             frame: dict[str, Any], q_home: np.ndarray, pp: PlanParams,
             source: Optional[CandidateSource] = None,
             scoring: Optional[ScorePolicy] = None,
             failed_variants: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
    """Plan candidates and return records. Two modes:

    scoring=None (legacy): one record per candidate GROUP — identical to
    the old per-template output (best sign/jaw variant kept, rest under
    'variants', chosen by smallest dq_branch_max_deg).

    scoring=ScorePolicy: ik_all on every pose, coarse score per
    (variant, branch) pair, full segment generation only for the top-K
    pairs, then a flat list sorted by final score. 'failed_variants'
    (variant_key set from a previous attempt) is excluded or penalised
    per scoring.failed_mode."""
    lim = planner.lim
    if source is None:
        source = TemplateSweepSource(templates, table_z_fn=planner.table_z_fn,
                                     finger=planner.finger,
                                     clearance_m=lim.finger_clearance_m,
                                     max_raise_m=pp.max_raise_m)
    cands = source.generate(frame)
    scene = build_block_scene(frame, planner.table_z_fn) if planner._col_enabled else None
    if scoring is None:
        groups: dict[str, list[GraspCandidate]] = {}
        for c in cands:
            groups.setdefault(c.group_key, []).append(c)
        out = []
        for i, (gkey, gcands) in enumerate(groups.items()):
            try:
                rec = plan_group(planner, gcands, frame, q_home, pp, scene=scene)
            except Exception as exc:  # never let one group kill the session
                rec = {"name": gcands[0].base_name, "label": gcands[0].template.label,
                       "feasible": False, "reason": f"planning error: {exc}"}
            rec["index"] = i + 1
            out.append(rec)
        return out

    # -- ranked mode ---------------------------------------------------------
    failed = set(failed_variants or [])
    pairs = []       # (cand, sol|None, coarse|None, note)
    branches_of: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        if c.T_grasp is None:
            pairs.append((c, None, None, c.pose_info.get("rejected") or "pose rejected"))
            continue
        sols, iinfo = planner.ik_all(c.T_grasp, [c.prior_q, q_home], prefer=c.prior_q)
        branches_of[c.variant_key] = [
            {"seed": s["seed"], "margin_deg": s["margin_deg"],
             "sv_min": s["sv_min"], "near_singular": s["near_singular"],
             "q_deg": np.degrees(s["q"]).tolist()} for s in sols]
        if not sols:
            pairs.append((c, None, None,
                          f"grasp IK failed ({','.join(iinfo['tried'])})"))
            continue
        for s in sols:
            pairs.append((c, s, _coarse_terms(planner, s["q"], c.prior_q,
                                              s["sv_min"], scoring), None))

    order = sorted(range(len(pairs)),
                   key=lambda i: _coarse_total(pairs[i][2], scoring)
                   if pairs[i][2] is not None else 9e9)
    keep = {i for i in order[: max(0, int(scoring.top_k))] if pairs[i][2] is not None}
    recs: list[dict[str, Any]] = []
    for i, (c, sol, coarse, note) in enumerate(pairs):
        base = {"name": c.template.name, "label": c.template.label,
                "variant_key": c.variant_key, "group_key": c.group_key,
                "sign_short": c.sign_short, "sign_long": c.sign_long,
                "jaw_sign": c.jaw_sign, "feasible": False,
                "ik_branches": branches_of.get(c.variant_key, []),
                "coarse_terms": coarse}
        if c.variant_key in failed and scoring.failed_mode == "exclude":
            recs.append({**base, "reason": "failed variant (excluded)"})
            continue
        if sol is None:
            recs.append({**base, "reason": note})
            continue
        if i not in keep:
            recs.append({**base, "reason": f"pruned: coarse {_coarse_total(coarse, scoring):.3f} outside top-{scoring.top_k}",
                         "coarse_total": _coarse_total(coarse, scoring)})
            continue
        try:
            rec = plan_candidate(planner, c, frame, q_home, pp, scene=scene,
                                 forced_q_g=sol["q"], score_policy=scoring)
        except Exception as exc:
            rec = {**base, "reason": f"planning error: {exc}"}
        else:
            rec["branch_key"] = f"{c.variant_key}|{sol['seed']}"
            rec["ik_branches"] = base["ik_branches"]
            rec["coarse_terms"] = coarse
        if c.variant_key in failed and scoring.failed_mode == "penalize":
            rec["failed_variant"] = True
            if rec.get("score") is not None:
                rec["score"] = float(rec["score"]) + scoring.failed_penalty
                rec["score_terms"]["failed_pen"] = scoring.failed_penalty
        recs.append(rec)

    recs.sort(key=lambda r: (not r.get("feasible"),
                             r["score"] if r.get("feasible") and r.get("score") is not None
                             else r.get("coarse_total", 9e9)))
    for i, r in enumerate(recs):
        r["index"] = i + 1
        r["rank"] = i + 1
    return recs


def jsonable_candidate(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k != "_traj"}
