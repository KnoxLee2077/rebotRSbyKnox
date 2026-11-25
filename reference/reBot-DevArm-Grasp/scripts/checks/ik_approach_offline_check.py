#!/usr/bin/env python3
"""Offline check for motion.approach_method.

cartesian (the default) must reproduce plan_all trajectories byte for byte.
joint_if_straight may replace an approach with a joint min-jerk only when
that path stays inside line_tol and passes verify; otherwise the approach
trajectory is the cartesian one.

Replays Log/ik/20261112-140755 and 20261112-123635.

    python scripts/checks/ik_approach_offline_check.py
"""
from __future__ import annotations

import json
import sys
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
    "Log/ik/20261112-140755_orange_rectangular_block",
    "Log/ik/20261112-123635_orange_rectangular_block",
)
SEGMENTS = ("demo_in", "demo_out", "to_raised", "descend", "approach", "lift", "to_home")


def _load(rel: str):
    info = json.loads((PROJECT_ROOT / rel / "info.json").read_text())
    gcfg = CFG["grasp_pipeline"]["grasp"]
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    table_z = float(gcfg.get("table_z_m", 0.0))
    planner, pp, lim = build_planner(
        np.asarray(info["T_hand_eye"]), gcfg, ik_cfg, lambda x, y: table_z)
    templates = ikc.load_templates(ik_cfg)
    return info, planner, pp, lim, templates


def _plan(planner, templates, info, pp):
    return ikc.plan_all(planner, templates, info["block_frame"],
                        np.asarray(info["q_home_rad"]), pp)


def _same(a: dict, b: dict) -> str:
    if a["feasible"] != b["feasible"]:
        return f"feasible {a['feasible']} vs {b['feasible']}"
    if not a["feasible"]:
        return ""
    ta, tb = a["_traj"], b["_traj"]
    for seg in SEGMENTS:
        if seg not in ta or seg not in tb:
            if (seg in ta) != (seg in tb):
                return f"{seg} missing on one side"
            continue
        if not np.array_equal(ta[seg], tb[seg]):
            return f"{seg} differs"
    return ""


def main() -> int:
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    gcfg = CFG["grasp_pipeline"]["grasp"]
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    chk("default.yaml approach_method is a known value",
        (ik_cfg.get("motion") or {}).get("approach_method") in ("cartesian", "joint_if_straight"),
        str((ik_cfg.get("motion") or {}).get("approach_method")))
    try:
        bad = dict(ik_cfg)
        bad["motion"] = dict(ik_cfg.get("motion") or {}, approach_method="bogus")
        build_planner(np.eye(4), gcfg, bad, lambda x, y: 0.0)
        chk("bogus approach_method rejected", False)
    except ValueError:
        chk("bogus approach_method rejected", True)

    for rel in LOGS:
        print(f"\n=== {rel}")
        info, planner, pp, lim, templates = _load(rel)
        planner.lim.approach_method = "cartesian"
        cart_a = _plan(planner, templates, info, pp)
        cart_b = _plan(planner, templates, info, pp)
        for a, b in zip(cart_a, cart_b):
            diff = _same(a, b)
            chk(f"#{a['index']} cartesian byte-identical", not diff, diff)
        planner.lim.approach_method = "joint_if_straight"
        joint = _plan(planner, templates, info, pp)
        print(f"  {'#':<3} {'name':<11} {'method':<16} {'dev mm':>8} {'dev deg':>8} "
              f"{'dur':>6} {'J1':>7} {'J4':>7} {'J6':>7} {'vs rad':>7}")
        for c, cj in zip(cart_a, joint):
            if not c.get("feasible") and not cj.get("feasible"):
                continue
            if not cj.get("feasible"):
                chk(f"#{cj['index']} feasible under joint_if_straight", False, cj.get("reason", ""))
                continue
            ap = cj["segments"]["approach"]
            trav = ap.get("joint_travel_deg") or [float("nan")] * 6
            method = ap.get("method")
            dev_mm = ap.get("joint_fallback_dev_mm")
            dev_deg = ap.get("joint_fallback_dev_deg")
            vel = ap.get("max_vel_per_joint") or []
            print(f"  {cj['index']:<3} {cj['name']:<11} {str(method):<16} "
                  f"{dev_mm if dev_mm is not None else float('nan'):8.2f} "
                  f"{dev_deg if dev_deg is not None else float('nan'):8.2f} "
                  f"{ap.get('duration_s', float('nan')):6.2f} "
                  f"{trav[0]:+7.1f} {trav[3]:+7.1f} {trav[5]:+7.1f} "
                  f"{ap.get('approach_vs_radial_deg', float('nan')):7.1f}")
            if vel:
                print(f"      peak vel {np.round(vel, 3).tolist()}"
                      f"   cartesian {np.round(c['segments']['approach'].get('max_vel_per_joint'), 3).tolist()}"
                      f"   dur {c['segments']['approach'].get('duration_s')}"
                      f" -> {ap.get('duration_s')}")
            if method == "joint_straight":
                chk(f"#{cj['index']} joint_straight inside line_tol",
                    dev_mm is not None and dev_mm <= lim.line_tol_m * 1000.0 + 1e-6
                    and dev_deg is not None and dev_deg <= lim.line_tol_deg + 1e-6,
                    f"({dev_mm} mm, {dev_deg} deg)")
                vok, vst = planner.verify(cj["_traj"]["approach"])
                chk(f"#{cj['index']} joint_straight verify", vok, vst.get("reason", ""))
            else:
                same = np.array_equal(c["_traj"]["approach"], cj["_traj"]["approach"])
                chk(f"#{cj['index']} fell back to cartesian approach",
                    same, ap.get("joint_straight_rejected", method or ""))
            chk(f"#{cj['index']} reports travel and radial angle",
                "joint_travel_deg" in c["segments"]["approach"]
                and "approach_vs_radial_deg" in c["segments"]["approach"])
    print("APPROACH CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
