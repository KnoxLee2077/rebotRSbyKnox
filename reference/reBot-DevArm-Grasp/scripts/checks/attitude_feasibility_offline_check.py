#!/usr/bin/env python3
"""S0 offline feasibility + score-distribution study for attitude_select.

Pure offline: no hardware, no camera — a standalone pinocchio model is seeded
at the ready-pose IK (or the per-cell reobserve-pose IK with --seed
reobserve) exactly like scripts/main.py:_ik_chain_for_plan, then the SAME
validation chain the scored G flow uses runs on every candidate:

  pregrasp -> grasp -> midpoint IK on the execution seeds
  -> plan_safe_duration 20-point geodesic IK sampling on both legs
  -> joint-limit margin (ik_margin_deg) inside the IK check
  -> finger-half-thickness / grip-height gates

Grid (task book S0): reach 0.25..0.70 m x azimuth {-60,-25,0,25,60} deg x
block orientation {0,15,30,45,60,90} deg (0 = short axis tangential, 90 =
radial). For every cell the script reports, per source
(steepest / template / param), how many candidates were feasible and the
dead-stage histogram; then, under several weight presets, which attitude
family (top/oblique/side) each preset would execute.

Usage:
  python scripts/checks/attitude_feasibility_offline_check.py [--seed ready|reobserve]
      [--jobs N] [--reach-lo 0.25] [--reach-hi 0.70] [--reach-step 0.05]
      [--tag NAME]     # suffix for the JSON report filename
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = PROJECT_ROOT.parent / "reBotArm_control_py"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if SDK_ROOT.is_dir() and str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from scripts.checks.ik_steepest_offline_check import _make_block_detection  # noqa: E402
from utils.attitude_candidates import (  # noqa: E402
    AttitudeConfig,
    _ctx_from_legacy_info,
    generate_candidates,
    kinematics_for,
    select_winner,
    to_score_policy,
    validate_pool,
)
from utils.side_gates import (  # noqa: E402
    _is_non_top,
    build_side_env,
    check_side_candidate,
)
from utils.base_frame_grasp import build_base_frame_grasp, j1_needed_rad, observe_pose_for  # noqa: E402
from utils.camera_utils import load_config, load_hand_eye  # noqa: E402

BLOCK_Z_M = 0.035
JAW_WIDTH_M = 0.035
OBJECT_LENGTH_M = 0.067

AZIMUTHS_DEG = [-60.0, -25.0, 0.0, 25.0, 60.0]
ORIENTS_DEG = [0.0, 15.0, 30.0, 45.0, 60.0, 90.0]

# S0 presets: pure-min-tilt (= legacy semantics on a pool), a middle ground,
# and an explicit lateral pull. Numbers are study inputs, not shipped
# defaults — default.yaml weights come from the regression test instead.
PRESETS: dict[str, dict[str, float]] = {
    "prefer_top": {
        "tilt_pref": 1.0, "wrist_twist": 0.0, "branch": 0.0, "path": 0.0,
        "margin_pen": 0.0, "sing_pen": 0.0, "clear_pen": 0.0, "opening_pen": 0.0,
        "radial_align": 0.0,
    },
    "balanced": {
        "tilt_pref": 0.6, "wrist_twist": 0.3, "branch": 0.2, "path": 0.2,
        "margin_pen": 0.3, "sing_pen": 0.3, "clear_pen": 0.2, "opening_pen": 0.0,
        "radial_align": 0.0,
    },
    "prefer_side": {
        "tilt_pref": -1.0, "wrist_twist": 0.2, "branch": 0.3, "path": 0.1,
        "margin_pen": 0.3, "sing_pen": 0.2, "clear_pen": 0.1, "opening_pen": 0.3,
        "radial_align": -0.25,
    },
}

# Moderate parametric grid for the study (full yaml ranges stay operator
# territory); heading offsets cover lean azimuths around the outward
# perpendicular without exploding the cell count.
S0_PARAM_SWEEP = {
    "tilt_deg": [0.0, 90.0, 15.0],
    "heading_offset_deg": [-30.0, 0.0, 30.0],
    "open_axes": ["short", "long"],
    "try_inward": False,
}

# ---------------------------------------------------------------------------
# worker globals (built once per process)
# ---------------------------------------------------------------------------

_G: dict[str, Any] = {}


def _worker_init(seed_mode: str, ready_cfg: dict, margin_deg: float,
                  gcfg: dict, ik_cfg: dict, att_base: dict,
                  reobserve_ctx: Any, side_flag: bool = False,
                  cfg: Optional[dict] = None,
                  j1_align: bool = False) -> None:
    from reBotArm_control_py.kinematics.inverse_kinematics import (
        IKParams, pos_rot_to_se3, solve_ik)
    from utils.base_frame_grasp import make_controller_ik_check

    _G["gcfg"] = gcfg
    _G["ik_cfg"] = ik_cfg
    _G["att_base"] = att_base
    _G["seed_mode"] = seed_mode
    _G["reobserve_ctx"] = reobserve_ctx
    _G["j1_align"] = j1_align
    _G["kin"] = kinematics_for()

    # Same offline chain as _ik_chain_for_plan's no-controller branch, but
    # with the study's configurable joint-limit margin.
    ns = _offline_ns()
    params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
    T_ready = pos_rot_to_se3(
        np.array([ready_cfg.get("x", 0.25), ready_cfg.get("y", 0.0), ready_cfg.get("z", 0.35)], dtype=np.float64),
        roll=float(ready_cfg.get("roll", 0.0)),
        pitch=float(ready_cfg.get("pitch", 0.7)),
        yaw=float(ready_cfg.get("yaw", 0.0)))
    r = solve_ik(ns._model, ns._data, ns._end_frame_id, T_ready, np.zeros(6), params,
                 controlled_joints=6)
    _G["q_seed_ready"] = np.asarray(r.q[:6], dtype=np.float64) if r.success else np.zeros(6)
    _G["ik_check"] = make_controller_ik_check(
        ns, min_joint_margin_rad=math.radians(margin_deg))

    # --side study mode (GRASP_SIDE_FLAG_SWE §10.3): the same SideGateEnv
    # main.py builds, on the standalone model — per-sample clearance /
    # collision / opening / grip-height / branch / lift gates for every
    # feasible non-top candidate. lift_ik_check mirrors main.py's 5 deg
    # margin variant.
    _G["side_env"] = None
    if side_flag:
        att_obj = AttitudeConfig(**att_base)
        lift_ik = make_controller_ik_check(
            ns, min_joint_margin_rad=math.radians(5.0))
        _G["side_env"] = build_side_env(
            ns, cfg or {}, att_cfg=att_obj, grasp_cfg=gcfg, ik_cfg=ik_cfg,
            lift_ik_check=lift_ik, log=lambda *a, **k: None)


def _offline_ns() -> Any:
    """Standalone model namespace identical to _ik_chain_for_plan's offline
    branch (same URDF, same IK params)."""
    from reBotArm_control_py.kinematics.inverse_kinematics import IKParams
    from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame, load_robot_model

    class _NS:
        pass

    ns = _NS()
    ns._model = load_robot_model()
    ns._data = ns._model.createData()
    ns._end_frame_id = ns._model.getFrameId(get_end_effector_frame())
    ns._n = 6
    ns._ik_solver_params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
    return ns


# ---------------------------------------------------------------------------
# per-cell evaluation
# ---------------------------------------------------------------------------

def _short_dir_for(reach: float, az_deg: float, orient_deg: float) -> np.ndarray:
    """Block short-axis direction: tangential at orient=0, rotated toward
    radial by `orient` degrees (orient=90 -> radial)."""
    az = math.radians(az_deg)
    tang = math.atan2(math.cos(az), -math.sin(az))  # az + 90 deg
    psi = tang + math.radians(orient_deg)
    return np.array([math.cos(psi), math.sin(psi), 0.0])


def _eval_cell(cell: dict[str, Any]) -> dict[str, Any]:
    gcfg = _G["gcfg"]
    ik_cfg = _G["ik_cfg"]
    att_base = dict(_G["att_base"])
    reach, az, orient = cell["reach"], cell["az"], cell["orient"]

    p_base = np.array([reach * math.cos(math.radians(az)),
                       reach * math.sin(math.radians(az)), BLOCK_Z_M])
    grasp, depth_mm, K, T_cb = _make_block_detection(
        p_base, short_dir_xy=_short_dir_for(reach, az, orient),
        jaw_width_m=JAW_WIDTH_M, object_length_m=OBJECT_LENGTH_M)

    # IK seed: ready, or the reobserve pose over this object (runtime truth).
    q_seed = _G["q_seed_ready"]
    if _G["seed_mode"] == "reobserve" and _G["reobserve_ctx"] is not None:
        q = _reobserve_seed(p_base, *_G["reobserve_ctx"])
        if q is not None:
            q_seed = q
    if _G.get("j1_align"):
        # --side study (§10.3): seed J1 = object azimuth — the Free-J1 lead
        # is assumed aligned, so lateral candidates start from the same
        # shoulder the runtime would command.
        q_seed = np.array(q_seed, dtype=np.float64)
        q_seed[0] = math.radians(az)

    # 1) Legacy steepest pass -> measurements + incumbent.
    g6, _p6, info = build_base_frame_grasp(
        grasp, depth_mm, K, T_cb,
        approach_mode="steepest", measure_mode="center_pixel",
        pregrasp_offset_m=float(gcfg.get("pregrasp_offset_m", 0.08)),
        insertion_depth_m=float(gcfg.get("insertion_depth_m", 0.026)),
        table_z_m=float(gcfg.get("table_z_m", 0.0)),
        min_base_z_m=float(gcfg.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(gcfg.get("fingertip_clearance_m", 0.005)),
        ik_check=_G["ik_check"], q_seed=q_seed,
        steepest_max_tilt_deg=float(gcfg.get("steepest_max_tilt_deg", 40.0)),
        steepest_step_deg=float(gcfg.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(gcfg.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(gcfg.get("steepest_max_open_m", 0.075)),
        steepest_fallback="reject",
        fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
        max_reach_m=0.0, fallback_max_reach_m=0.0)

    out: dict[str, Any] = {
        "reach": reach, "az": az, "orient": orient,
        "legacy": None if g6 is None else {
            "tilt_deg": info.get("tilt_deg"), "open_axis": info.get("open_axis"),
            "dir": info.get("tilt_dir")},
    }
    if "object_top_xyz_m" not in info:
        out["error"] = info.get("rejected") or "no measurement"
        return out

    table_z_fn = lambda x, y: float(gcfg.get("table_z_m", 0.0))  # noqa: E731
    ctx = _ctx_from_legacy_info(
        grasp, depth_mm, K, T_cb, info,
        table_z_fn=table_z_fn, table_z_m=float(gcfg.get("table_z_m", 0.0)),
        min_base_z_m=float(gcfg.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(gcfg.get("fingertip_clearance_m", 0.005)),
        pregrasp_offset_m=float(gcfg.get("pregrasp_offset_m", 0.08)),
        insertion_depth_m=float(gcfg.get("insertion_depth_m", 0.026)),
        fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
        erode_px=int(ik_cfg.get("erode_px", gcfg.get("erode_px", 3))),
        top_band_m=float(ik_cfg.get("top_band_m", 0.008)),
        min_cloud_points=int(ik_cfg.get("min_cloud_points", 30)),
        ik_cfg=ik_cfg, grasp_cfg=gcfg,
        steepest_max_tilt_deg=float(gcfg.get("steepest_max_tilt_deg", 40.0)),
        steepest_step_deg=float(gcfg.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(gcfg.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(gcfg.get("steepest_max_open_m", 0.075)),
        max_joint_vel=float(ik_cfg.get("motion", {}).get("exec_joint_vel", 0.9)),
        log=lambda *a, **k: None)
    out["block_frame"] = ctx.block_frame is not None

    # 2) Pool + one validation pass; presets only re-rank afterwards.
    att = AttitudeConfig(**att_base)
    att.param_sweep = dict(S0_PARAM_SWEEP)
    pool = generate_candidates(ctx, att)
    policy = to_score_policy(att)
    results = validate_pool(pool, ctx, att, ik_check=_G["ik_check"],
                            q_seed=np.asarray(q_seed, dtype=np.float64),
                            kin=_G["kin"], policy=policy, log=None)

    # 2b) --side gates (§3-§5): per-sample clearance/collision/opening/
    # grip-height/branch/lift on every feasible non-top candidate — the
    # same elimination select_attitude_grasp applies before scoring.
    side_out: Optional[dict[str, Any]] = None
    side_env = _G.get("side_env")
    if side_env is not None:
        side_env.planner.table_z_fn = table_z_fn
        if (side_env.collision_enabled and side_env.scene is None
                and ctx.block_frame is not None):
            try:
                from utils.ik_plan import build_block_scene
                side_env.scene = build_block_scene(ctx.block_frame,
                                                   side_env.planner.table_z_fn)
            except Exception:
                side_env.scene = None
        gate_dead: Counter = Counter()
        n_non_top_pre = 0
        for r in results:
            if not r.feasible or r.cand.T_grasp is None:
                continue
            if not _is_non_top(r.cand.family):
                continue
            n_non_top_pre += 1
            v = check_side_candidate(
                r, ctx, att, side_env, ik_check=_G["ik_check"],
                q_seed=np.asarray(q_seed, dtype=np.float64), kin=_G["kin"])
            r.side_gates = dict(v.get("detail") or {})
            if not v.get("ok"):
                r.feasible = False
                r.dead_stage = str(v.get("dead_stage") or "side_gate")
                r.dead_reason = str(v.get("dead_reason") or "side gate failed")
                gate_dead[r.dead_stage] += 1
        side_out = {
            "collision_status": str(side_env.collision_status),
            "n_non_top_pre_gates": n_non_top_pre,
            "n_non_top_post_gates": sum(
                1 for r in results if r.feasible and _is_non_top(r.cand.family)),
            "gate_dead": dict(gate_dead),
        }

    # Per-source feasibility + dead-stage histogram.
    per_source: dict[str, Any] = {}
    for r in results:
        sk = r.cand.source_kind
        s = per_source.setdefault(sk, {"n": 0, "feasible": 0, "dead": Counter()})
        s["n"] += 1
        if r.feasible:
            s["feasible"] += 1
        else:
            s["dead"][r.dead_stage or "?"] += 1
    out["sources"] = {
        k: {"n": v["n"], "feasible": v["feasible"],
            "dead": dict(v["dead"]),
            "feasible_keys": [r.cand.variant_key for r in results
                              if r.feasible and r.cand.source_kind == k][:200]}
        for k, v in per_source.items()}
    out["n_candidates"] = len(pool)

    # 3) Winner family under each preset: re-score the SAME validated terms
    #    under each preset's weights, then argmin (failed penalties n/a here).
    from utils.ik_plan import score_total
    winners = {}
    for name, w in PRESETS.items():
        pol = to_score_policy(AttitudeConfig(weights=dict(w)))
        for r in results:
            if r.feasible and r.terms:
                r.score = score_total(r.terms, pol)
        win, feas = select_winner(results, pol)
        winners[name] = None if win is None else {
            "family": win.cand.family, "source": win.cand.source,
            "source_kind": win.cand.source_kind, "tilt_deg": round(win.cand.tilt_deg, 1),
            "score": round(float(win.score), 4),
            "variant_key": win.cand.variant_key}
    out["winners"] = winners
    if side_out is not None:
        # winners["prefer_side"] was computed AFTER the gates ran — it is
        # exactly the --side decision input (post-gate feasibility).
        side_out["prefer_side_winner"] = winners.get("prefer_side")
        side_out["prefer_side_fallback"] = (
            "top" if (side_out["n_non_top_post_gates"] == 0
                      and (winners.get("prefer_side") or {}).get("family") == "top")
            else None)
        out["side"] = side_out
    return out


def _reobserve_seed(p_base: np.ndarray, T_he: np.ndarray, cam_dist_m: float,
                    model: object, data: object, fid: object, params: object) -> np.ndarray | None:
    from reBotArm_control_py.kinematics.inverse_kinematics import solve_ik
    from utils.transforms import pose6d_to_mat4

    obs6d = observe_pose_for(p_base, cam_dist_m, T_he)
    r = solve_ik(model, data, fid, pose6d_to_mat4(*obs6d), np.zeros(6), params,
                 controlled_joints=6)
    return np.asarray(r.q[:6], dtype=np.float64) if r.success else None


# ---------------------------------------------------------------------------
# aggregation + report
# ---------------------------------------------------------------------------

def _aggregate(cells: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [c for c in cells if "error" not in c]
    agg: dict[str, Any] = {
        "n_cells": len(cells), "n_ok": len(ok),
        "n_legacy_ok": sum(1 for c in ok if c.get("legacy")),
        "source_totals": {},
        "winner_family": {p: Counter() for p in PRESETS},
        "winner_none": Counter(),
        "by_orient": {},
        "side": {"n_cells": 0, "n_lateral_ok": 0, "n_side_winner": 0,
                 "n_fallback_top": 0, "gate_dead": Counter(),
                 "collision_status": ""},
    }
    for c in ok:
        for sk, s in (c.get("sources") or {}).items():
            t = agg["source_totals"].setdefault(sk, {"n": 0, "feasible": 0, "dead": Counter()})
            t["n"] += s["n"]
            t["feasible"] += s["feasible"]
            for k, v in s["dead"].items():
                t["dead"][k] += v
        for pname, w in (c.get("winners") or {}).items():
            if w is None:
                agg["winner_none"][pname] += 1
            else:
                agg["winner_family"][pname][w["family"]] += 1
        o = str(int(c["orient"]))
        bo = agg["by_orient"].setdefault(o, {"n": 0, "legacy_ok": 0,
                                            "side_winners": {p: 0 for p in PRESETS},
                                            "side_feasible_cells": 0})
        bo["n"] += 1
        if c.get("legacy"):
            bo["legacy_ok"] += 1
        # a cell "has lateral coverage" when any preset can pick side/oblique
        any_side = any((c.get("winners") or {}).get(p, {}) and
                       (c["winners"][p]["family"] in ("side", "oblique"))
                       for p in PRESETS)
        if any_side:
            bo["side_feasible_cells"] += 1
        for p in PRESETS:
            w = (c.get("winners") or {}).get(p)
            if w and w["family"] in ("side", "oblique"):
                bo["side_winners"][p] += 1
        sd = c.get("side")
        if sd is not None:
            agg["side"]["n_cells"] += 1
            if not agg["side"]["collision_status"]:
                agg["side"]["collision_status"] = str(sd.get("collision_status"))
            if sd.get("n_non_top_post_gates", 0) > 0:
                agg["side"]["n_lateral_ok"] += 1
            w = sd.get("prefer_side_winner")
            if w and w.get("family") in ("side", "oblique"):
                agg["side"]["n_side_winner"] += 1
            if sd.get("prefer_side_fallback") == "top":
                agg["side"]["n_fallback_top"] += 1
            for k, v in (sd.get("gate_dead") or {}).items():
                agg["side"]["gate_dead"][k] += int(v)
    for sk, t in agg["source_totals"].items():
        t["dead"] = dict(t["dead"])
    for p in PRESETS:
        agg["winner_family"][p] = dict(agg["winner_family"][p])
    agg["winner_none"] = dict(agg["winner_none"])
    agg["side"]["gate_dead"] = dict(agg["side"]["gate_dead"])
    return agg


def _print_report(agg: dict[str, Any], cells: list[dict[str, Any]]) -> None:
    print("\n================ S0 REPORT ================")
    print(f"cells={agg['n_cells']} ok={agg['n_ok']} legacy_ok={agg['n_legacy_ok']}")
    print("\n-- per-source feasibility (all cells) --")
    for sk, t in sorted(agg["source_totals"].items()):
        print(f"  {sk:9s} n={t['n']:5d} feasible={t['feasible']:5d} "
              f"({100.0 * t['feasible'] / max(t['n'], 1):5.1f}%) dead={t['dead']}")
    print("\n-- winner family distribution per preset --")
    for p in PRESETS:
        dist = agg["winner_family"].get(p, {})
        none = agg["winner_none"].get(p, 0)
        print(f"  {p:12s} {dist}  none={none}")
    print("\n-- per block orientation (short-axis azimuth offset from tangential) --")
    print("  orient | cells | legacy_ok | cells w/ lateral winner | side/oblique picks per preset")
    for o in sorted(agg["by_orient"], key=float):
        bo = agg["by_orient"][o]
        picks = " ".join(f"{p}:{bo['side_winners'][p]}" for p in PRESETS)
        print(f"  {o:>6s} | {bo['n']:5d} | {bo['legacy_ok']:9d} | "
              f"{bo['side_feasible_cells']:24d} | {picks}")

    sd = agg.get("side")
    if sd and sd.get("n_cells"):
        print("\n-- --side safety gates (§10.3) --")
        print(f"  cells={sd['n_cells']} lateral_ok={sd['n_lateral_ok']} "
              f"({100.0 * sd['n_lateral_ok'] / max(sd['n_cells'], 1):.1f}%) "
              f"prefer_side lateral winner={sd['n_side_winner']} "
              f"fallback_top={sd['n_fallback_top']}")
        print(f"  collision_status={sd['collision_status']} "
              f"gate_dead={sd['gate_dead']}")

    # Per-cell compact table for spot checks.
    print("\n-- per-cell winners (r, az, orient) --")
    for c in cells:
        if "error" in c:
            print(f"  r={c['reach']:.2f} az={c['az']:+.0f} o={c['orient']:>4.0f}  ERROR {c['error']}")
            continue
        leg = c.get("legacy") or {}
        ws = " ".join(
            f"{p}={((c.get('winners') or {}).get(p) or {}).get('family', '-')[:4]}/"
            f"{((c.get('winners') or {}).get(p) or {}).get('tilt_deg', '-')}"
            for p in PRESETS)
        print(f"  r={c['reach']:.2f} az={c['az']:+.0f} o={c['orient']:>4.0f}  "
              f"legacy={leg.get('tilt_deg')}  {ws}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", choices=("ready", "reobserve"), default="ready")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--reach-lo", type=float, default=0.25)
    ap.add_argument("--reach-hi", type=float, default=0.70)
    ap.add_argument("--reach-step", type=float, default=0.05)
    ap.add_argument("--margin-deg", type=float, default=10.0,
                    help="attitude_select.ik_margin_deg for the study")
    ap.add_argument("--finger-half-thickness", type=float, default=None,
                    help="set to enable non-top NEW-source candidates "
                         "(null = top-only gate, the shipped default)")
    ap.add_argument("--side", action="store_true",
                    help="GRASP_SIDE_FLAG_SWE §10.3: apply the --side safety "
                         "gates (per-sample clearance/collision/opening/"
                         "grip-height/branch/lift) to every non-top candidate "
                         "and report lateral feasibility + per-gate rejects")
    ap.add_argument("--j1-align", action="store_true",
                    help="seed joint0 = cell azimuth (Free-J1 assumed aligned "
                         "to the object, as the --side study requires)")
    ap.add_argument("--tag", default="", help="report filename suffix")
    args = ap.parse_args()

    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    ready_cfg = cfg["robot"]["ready_pose"]
    gcfg = dict(cfg["grasp_pipeline"]["grasp"])
    ik_cfg = dict(gcfg.get("ik_candidates") or {})

    att_base = {
        "mode": "scored",
        "side_min_tilt_deg": 60.0,
        "ik_margin_deg": args.margin_deg,
        "finger_half_thickness_m": args.finger_half_thickness,
        "weights": PRESETS["prefer_top"],
        "param_sweep": None,
        "top_k_report": 4,
        # --side study fields (defaults mirror the shipped yaml)
        "side_extra_clearance_m": None,
        "side_confirm": True,
        "side_fallback": "top",
    }

    # Reobserve context (same construction as reach_tilt_sweep).
    reobserve_ctx = None
    if args.seed == "reobserve":
        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame, load_robot_model)
        cam_type = str((cfg.get("camera") or {}).get("type", "")).lower()
        T_he, _mode = load_hand_eye(PROJECT_ROOT, cam_type)
        cam_dist = float((gcfg.get("reobserve") or {}).get("cam_dist_m", 0.27))
        model = load_robot_model()
        reobserve_ctx = (T_he, cam_dist, model, model.createData(),
                         model.getFrameId(get_end_effector_frame()),
                         IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6))

    reaches = [round(args.reach_lo + args.reach_step * i, 3)
               for i in range(int(round((args.reach_hi - args.reach_lo) / args.reach_step)) + 1)]
    cells = [{"reach": r, "az": az, "orient": o}
             for r in reaches for az in AZIMUTHS_DEG for o in ORIENTS_DEG]
    print(f"S0 grid: {len(cells)} cells "
          f"(reach {args.reach_lo}..{args.reach_hi} x az {AZIMUTHS_DEG} x orient {ORIENTS_DEG}); "
          f"seed={args.seed} margin={args.margin_deg} fht={args.finger_half_thickness} "
          f"side={args.side} j1_align={args.j1_align} jobs={args.jobs}")

    t0 = time.time()
    results: list[dict[str, Any]] = []
    if args.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(args.jobs, initializer=_worker_init,
                     initargs=(args.seed, ready_cfg, args.margin_deg, gcfg, ik_cfg,
                               att_base, reobserve_ctx, args.side, cfg,
                               args.j1_align)) as pool:
            for i, res in enumerate(pool.imap_unordered(_eval_cell, cells, chunksize=1)):
                results.append(res)
                if (i + 1) % 10 == 0:
                    print(f"  ... {i + 1}/{len(cells)} cells ({time.time() - t0:.0f}s)")
    else:
        _worker_init(args.seed, ready_cfg, args.margin_deg, gcfg, ik_cfg,
                     att_base, reobserve_ctx, args.side, cfg, args.j1_align)
        for i, cell in enumerate(cells):
            results.append(_eval_cell(cell))
            if (i + 1) % 10 == 0:
                print(f"  ... {i + 1}/{len(cells)} cells ({time.time() - t0:.0f}s)")

    results.sort(key=lambda c: (c["reach"], c["az"], c["orient"]))
    agg = _aggregate(results)
    _print_report(agg, results)

    out_path = PROJECT_ROOT / "scripts" / f"attitude_feasibility_report{args.tag}.json"
    out_path.write_text(json.dumps(
        {"seed": args.seed, "margin_deg": args.margin_deg,
         "finger_half_thickness": args.finger_half_thickness,
         "elapsed_s": round(time.time() - t0, 1),
         "param_sweep": S0_PARAM_SWEEP, "presets": PRESETS,
         "aggregate": {k: (dict(v) if isinstance(v, dict) else v)
                       for k, v in agg.items()},
         "cells": results},
        indent=1, default=str))
    print(f"\nreport -> {out_path}  ({time.time() - t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
