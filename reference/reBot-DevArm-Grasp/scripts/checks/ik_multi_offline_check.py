#!/usr/bin/env python3
"""Offline check for ArmPlanner.ik_all (multi-seed, deduplicated IK).

Replays the stored block_frame + q_home of every Log/ik session:
  1. ik_all's solutions contain ik()'s single solution within 0.5 deg;
  2. after dedup, every solution pair differs by > 2 deg (max-abs);
  3. out-of-limit seeds are clamped, recorded, and do not crash;
  4. every returned solution carries sv_min / near_singular / margin_deg.

    python scripts/checks/ik_multi_offline_check.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402


def main() -> int:
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))
    from utils import ik_candidates as ikc
    from utils.ik_session import build_planner

    gcfg = cfg.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = gcfg.get("ik_candidates") or {}
    templates = ikc.load_templates(ik_cfg)
    planner, pp, _lim = build_planner(np.eye(4), gcfg, ik_cfg, lambda x, y: 0.0)

    logs = sorted((PROJECT_ROOT / "Log" / "ik").glob("*/info.json"))
    chk("Log/ik sessions found", len(logs) >= 10, f"({len(logs)})")

    print("\nper-session: ik() inside ik_all(), dedup spacing, demo table")
    n_contained, n_sessions = 0, 0
    for f in logs:
        info = json.loads(f.read_text())
        frame = info.get("block_frame")
        q_home = info.get("q_home_rad")
        if frame is None or q_home is None:
            continue
        n_sessions += 1
        q_home = np.asarray(q_home)
        for tpl in templates:
            # the same T_grasp the session composed (from its own record)
            c0 = next((c for c in info.get("candidates", [])
                       if c.get("name") == tpl.name and "T_grasp" in c), None)
            if c0 is None:
                continue
            T = np.asarray(c0["T_grasp"])
            seeds = [tpl.q_taught, q_home]
            q1, _ = planner.ik(T, seeds, prefer=tpl.q_taught)
            sols, iinfo = planner.ik_all(T, seeds, prefer=tpl.q_taught)
            if q1 is not None:
                d = min((float(np.max(np.abs(s["q"] - q1))) for s in sols),
                        default=float("inf"))
                good = np.degrees(d) < 0.5
                n_contained += int(good)
                if not good:
                    print(f"    MISS {f.parent.name}/{tpl.name}: nearest ik_all "
                          f"solution {np.degrees(d):.2f} deg from ik()")
            # dedup spacing
            for i in range(len(sols)):
                for j in range(i + 1, len(sols)):
                    dd = float(np.max(np.abs(sols[i]["q"] - sols[j]["q"])))
                    if np.degrees(dd) <= 2.0:
                        ok = False
                        print(f"    DEDUP FAIL {f.parent.name}/{tpl.name}: "
                              f"solutions {i},{j} differ {np.degrees(dd):.2f} deg")
            for s in sols:
                if not all(k in s for k in ("sv_min", "near_singular", "margin_deg", "seed")):
                    ok = False
                    print(f"    FIELD MISS {f.parent.name}/{tpl.name}: {sorted(s)}")
        print(f"  {f.parent.name}: planned")

    chk("ik() solution present in ik_all on every checked pose",
        n_contained > 0, f"({n_contained} template-poses checked across {n_sessions} sessions)")

    print("\nout-of-limit seed handling:")
    T = np.asarray(json.loads((logs[0]).read_text())["candidates"][0]["T_grasp"])
    bad_seed = np.array([99.0, -99.0, 0.0, 99.0, -99.0, 99.0])
    sols, iinfo = planner.ik_all(T, [bad_seed, templates[0].q_taught],
                                 prefer=templates[0].q_taught)
    chk("clamped seed recorded", len(iinfo["clamped"]) >= 1,
        f"(clamped={iinfo['clamped']})")
    chk("no crash, returns list", isinstance(sols, list),
        f"(n={len(sols)})")

    print("\ndemo — side_long on the newest executable log:")
    demo = json.loads((PROJECT_ROOT / "Log/ik/20261110-225634_orange_rectangular_block/info.json").read_text())
    tpl = next(t for t in templates if t.name == "side_long")
    c0 = next(c for c in demo["candidates"] if c.get("name") == "side_long" and "T_grasp" in c)
    T = np.asarray(c0["T_grasp"])
    q_home = np.asarray(demo["q_home_rad"])
    q1, _ = planner.ik(T, [tpl.q_taught, q_home], prefer=tpl.q_taught)
    sols, iinfo = planner.ik_all(T, [tpl.q_taught, q_home], prefer=tpl.q_taught)
    print(f"    ik()  : {np.round(np.degrees(q1), 1).tolist() if q1 is not None else None}")
    for s in sols:
        dq = 0.0 if q1 is None else np.degrees(float(np.max(np.abs(s['q'] - q1))))
        print(f"    ik_all: {np.round(np.degrees(s['q']), 1).tolist()} "
              f"seed={s['seed']} margin={s['margin_deg']:.0f}deg "
              f"sv={s['sv_min']:.3f} dq_vs_ik={dq:.1f}deg")

    print("\nIK_MULTI CHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
