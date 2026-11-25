#!/usr/bin/env python3
"""Offline check: score/prune/rank in plan_all (Task 5).

1.  Hand-check: for the top record of one session, recompute all five
    score terms + weighted total from raw record data and compare with
    the function's output exactly.
2.  Determinism: two plan_all runs give identical order and scores.
3.  Ordering sanity vs the old dq_branch_max heuristic: printed as a
    table — no hard equality required, differences are the point of the
    score (it sees margin/route/singularity dq_branch_max cannot see).
4.  Timing: plan_all(scoring) over all 14 Log/ik sessions, p50 / max.
5.  failed_variants: 'penalize' bumps the failed variant's score by
    failed_penalty and pushes it behind every still-feasible candidate;
    'exclude' marks it infeasible outright.

Run inside the `rebot` conda env, from the repo root:
    python scripts/checks/ik_score_offline_check.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402

CFG = load_config(os.path.join(ROOT, "config", "default.yaml"))
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from utils import ik_candidates as ikc  # noqa: E402
from utils.ik_session import build_planner  # noqa: E402

FAIL = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def make_planner():
    gcfg = CFG.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    ik_cfg["collision"] = {"enabled": False}
    return build_planner(np.eye(4), gcfg, ik_cfg, lambda x, y: 0.0)


def main() -> int:
    gcfg = CFG.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    ik_cfg["collision"] = {"enabled": False}
    templates = ikc.load_templates(ik_cfg)
    pol = ikc.ScorePolicy()
    logs = sorted(glob.glob(os.path.join(ROOT, "Log", "ik", "*", "info.json")))
    check("Log/ik sessions found", len(logs) >= 15, f"{len(logs)}")

    info = json.load(open(logs[3]))                      # an executed session
    q_home = np.asarray(info["q_home_rad"])
    pl, pp, _ = build_planner(np.asarray(info["T_hand_eye"]), gcfg, ik_cfg,
                              lambda x, y: 0.0)
    recs = ikc.plan_all(pl, templates, info["block_frame"], q_home, pp,
                        scoring=pol)

    # -- 1. hand-check the top record -----------------------------------------
    top = next(r for r in recs if r["feasible"])
    traj = top["_traj"]
    path_len, min_marg, min_sv = ikc._route_stats(pl, traj, pol.sv_samples)
    manual = {
        "dmax_norm": math.radians(top["dq_branch_max_deg"]) / math.pi,
        "dsum_norm": top["cost"] / (6.0 * math.pi),
        "path_norm": path_len / (6.0 * math.pi),
        "margin_pen": 1.0 - min_marg,
        "sing_pen": float(np.clip(1.0 - min_sv / pol.sv_ref, 0.0, 1.0)),
    }
    same_terms = all(abs(manual[k] - top["score_terms"][k]) < 1e-9 for k in manual)
    manual_total = (pol.w_dmax * manual["dmax_norm"] + pol.w_dsum * manual["dsum_norm"]
                    + pol.w_path * manual["path_norm"] + pol.w_margin * manual["margin_pen"]
                    + pol.w_singular * manual["sing_pen"])
    check("score terms hand-verified", same_terms,
          "; ".join(f"{k}={top['score_terms'][k]:.3f}" for k in manual))
    check("score total = weighted sum", abs(manual_total - top["score"]) < 1e-9,
          f"{top['score']:.4f}")
    check("feasible recs carry score+terms+branch_key+variant_key",
          all(r.get("score") is not None and r.get("score_terms")
              and r.get("branch_key") and r.get("variant_key")
              for r in recs if r["feasible"]))

    # -- 2. determinism ---------------------------------------------------------
    recs2 = ikc.plan_all(pl, templates, info["block_frame"], q_home, pp, scoring=pol)
    check("deterministic order+scores",
          [r["branch_key"] for r in recs] == [r["branch_key"] for r in recs2]
          and all(abs((a.get("score") or 0) - (b.get("score") or 0)) < 1e-12
                  for a, b in zip(recs, recs2)))

    # -- 3. ordering vs dq_branch_max -------------------------------------------
    feas = [r for r in recs if r["feasible"]]
    print("  rank  variant_key                     score  dmax°   margin_pen path_n")
    for r in recs[:6]:
        t = r.get("score_terms") or {}
        print(f"  {r['rank']:>4}  {r['variant_key']:<30} {r.get('score', float('nan')):>5.3f} "
          f"{r.get('dq_branch_max_deg', float('nan')):>5.1f}   "
          f"{t.get('margin_pen', float('nan')):>8.3f} {t.get('path_norm', float('nan')):>7.3f}")
    best_dq = min(feas, key=lambda r: r["dq_branch_max_deg"])
    check("top-1 is among smallest dq_branch_max candidates",
          feas[0]["dq_branch_max_deg"] <= best_dq["dq_branch_max_deg"] + 1e-9
          or feas[0]["dq_branch_max_deg"] <= 10.0,
          f"top={feas[0]['variant_key']} dq={feas[0]['dq_branch_max_deg']:.1f} "
          f"vs min-dq={best_dq['variant_key']} {best_dq['dq_branch_max_deg']:.1f}")

    # -- 4. timing over all logs ---------------------------------------------------
    times = []
    for path in logs:
        i2 = json.load(open(path))
        pl2, pp2, _ = build_planner(np.asarray(i2.get("T_hand_eye", np.eye(4))),
                                    gcfg, ik_cfg, lambda x, y: 0.0)
        t0 = time.time()
        r2 = ikc.plan_all(pl2, templates, i2["block_frame"],
                          np.asarray(i2["q_home_rad"]), pp2, scoring=pol)
        times.append(time.time() - t0)
    t = np.asarray(times)
    print(f"  plan_all(scoring) p50 {np.median(t):.2f}s max {t.max():.2f}s  (14 sessions)")
    check("plan time within sanity bound (max < 30 s)", t.max() < 30.0,
          f"max {t.max():.2f}s")

    # -- 5. failed_variants -------------------------------------------------------
    failed_key = top["variant_key"]
    recs_p = ikc.plan_all(pl, templates, info["block_frame"], q_home, pp,
                          scoring=pol, failed_variants=[failed_key])
    hit = next(r for r in recs_p if r["variant_key"] == failed_key
               and r.get("branch_key") == top.get("branch_key"))
    feas_p = [r for r in recs_p if r["feasible"]]
    check("penalize: failed variant penalised", hit.get("failed_variant") is True)
    if hit.get("score") is not None:
        check("penalize: score bumped by penalty",
              abs(hit["score"] - top["score"] - pol.failed_penalty) < 1e-6,
              f"{hit['score']:.3f}")
    check("penalize: failed variant ranks behind all unpenalised feasible",
          all(r["variant_key"] == failed_key or r["score"] <= hit.get("score", 9e9)
              for r in feas_p))
    pol_ex = ikc.ScorePolicy(failed_mode="exclude")
    recs_x = ikc.plan_all(pl, templates, info["block_frame"], q_home, pp,
                          scoring=pol_ex, failed_variants=[failed_key])
    hitx = next(r for r in recs_x if r["variant_key"] == failed_key)
    check("exclude: failed variant infeasible", not hitx["feasible"],
          hitx.get("reason", ""))

    print(f"\n{len(FAIL)} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
