#!/usr/bin/env python3
"""Replay three blocks through the configured template sweep.

Reports, per log and per template: how many variants were tried, how many
are feasible, which one the session would show, its dq vs taught, grasp
margin, approach joint travel and approach-vs-radial angle, and plan time.

Also lists candidates rejected ONLY by branch_tol_deg (IK solved, then the
45 deg taught-config gate fired) and which joints exceeded it. That gate
is not changed here.

    python scripts/checks/ik_orient_offline_check.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.camera_utils import load_config  # noqa: E402
from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402

CFG = load_config(PROJECT_ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from utils import ik_candidates as ikc  # noqa: E402
from utils.ik_session import build_planner  # noqa: E402

LOGS = (
    "Log/ik/20261112-145218_red_rectangular_block",
    "Log/ik/20261112-144139_orange_rectangular_block",
    "Log/ik/20261112-140755_orange_rectangular_block",
)


def _load(rel: str):
    info = json.loads((PROJECT_ROOT / rel / "info.json").read_text())
    gcfg = CFG["grasp_pipeline"]["grasp"]
    ik_cfg = gcfg.get("ik_candidates") or {}
    table_z = float(gcfg.get("table_z_m", 0.0))
    planner, pp, lim = build_planner(
        np.asarray(info["T_hand_eye"]), gcfg, ik_cfg, lambda x, y: table_z)
    templates = ikc.load_templates(ik_cfg)
    return info, planner, pp, lim, templates


def main() -> int:
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    # Logs that were feasible before the sweep (3 templates, no heading search).
    previously_ok = {
        "Log/ik/20261112-144139_orange_rectangular_block",
        "Log/ik/20261112-140755_orange_rectangular_block",
    }
    rotated = "Log/ik/20261112-145218_red_rectangular_block"

    for rel in LOGS:
        info, planner, pp, lim, templates = _load(rel)
        print(f"\n=== {Path(rel).name}  short_az={info['block_frame'].get('short_az_deg')}")
        t0 = time.perf_counter()
        raw = ikc.plan_all(planner, templates, info["block_frame"],
                           np.asarray(info["q_home_rad"]), pp)
        dt = time.perf_counter() - t0
        shown = ikc.collapse_templates(raw, planner, ikc.ScorePolicy())
        print(f"  plan_time_s={dt:.2f}  raw={len(raw)}  shown={len(shown)}")
        only_branch = []
        seen_branch: set[str] = set()
        for rec in raw:
            items = [rec, *(rec.get("variants") or [])]
            for item in items:
                reason = str(item.get("reason") or "")
                key = str(item.get("variant_key"))
                if not reason.startswith("IK branch differs") or key in seen_branch:
                    continue
                seen_branch.add(key)
                dq = item.get("dq_vs_taught_deg") or []
                joints = [i + 1 for i, d in enumerate(dq) if abs(d) > lim.branch_tol_deg]
                only_branch.append((key, joints, [round(d, 1) for d in dq]))
        print(f"  rejected only by branch_tol ({lim.branch_tol_deg:.0f} deg): {len(only_branch)}")
        for key, joints, dq in only_branch[:8]:
            print(f"    {key}  joints {joints}  dq {dq}")
        if len(only_branch) > 8:
            print(f"    ... {len(only_branch) - 8} more")
        print(f"  {'template':<12} {'tried':>5} {'ok':>4} {'variant':<28} {'|dq|':>6} "
              f"{'margin':>7} {'J1':>7} {'J4':>7} {'J6':>7} {'vsR':>6}")
        any_ok = False
        for rec in shown:
            ap = (rec.get("segments") or {}).get("approach") or {}
            trav = ap.get("joint_travel_deg") or [float("nan")] * 6
            tried = rec.get("n_variants", 1)
            nfe = rec.get("n_feasible", 1 if rec.get("feasible") else 0)
            any_ok = any_ok or bool(rec.get("feasible"))
            print(f"  {rec.get('name', '?'):<12} {tried:5d} {nfe:4d} "
                  f"{str(rec.get('variant_key'))[:28]:<28} "
                  f"{rec.get('dq_branch_max_deg', float('nan')):6.1f} "
                  f"{rec.get('grasp_margin_deg', float('nan')):7.1f} "
                  f"{trav[0]:+7.1f} {trav[3]:+7.1f} {trav[5]:+7.1f} "
                  f"{ap.get('approach_vs_radial_deg', float('nan')):6.1f}"
                  + ("" if rec.get("feasible") else f"  {rec.get('reason')}"))
        if rel == rotated:
            chk("rotated block has a feasible template", any_ok)
        if rel in previously_ok:
            chk(f"{Path(rel).name} all three templates still feasible",
                all(r.get("feasible") for r in shown),
                str([(r.get("name"), r.get("feasible"), r.get("reason")) for r in shown]))
        chk(f"{Path(rel).name} plan time < 60s", dt < 60.0, f"{dt:.1f}s")
    print("ORIENT CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
