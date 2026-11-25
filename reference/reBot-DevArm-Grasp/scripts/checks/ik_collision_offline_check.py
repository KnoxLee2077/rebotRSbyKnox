#!/usr/bin/env python3
"""Offline check: mesh-collision gate over generated trajectories (Task 3).

What it proves, in order:

1.  A sampled joint path that dips a link through the tabletop is
    rejected (found below-table config puts link5 ~10 cm under z=0).
2.  A block box placed on the wrist's descend path is rejected in
    'all' mode but not in 'none' (lift) mode.
3.  Finger exemption: a box spanning both finger plates collides in
    'all' mode and is clean in 'no_fingers' (approach) mode; a box
    inside the jaw opening is clean in both.
4.  Replay: on every Log/ik/*/info.json with a block_frame, planning
    with collision enabled must keep every previously-feasible
    candidate feasible; previously EXECUTED candidates absolutely so.
    Feasible->infeasible flips must carry a 'collision:' reason and
    are itemized.
5.  Timing: per-session plan_all wall time (p50 / max).
6.  MISSING_GEOMETRY (camera bracket) is present while unmeasured.

Run inside the `rebot` conda env (pinocchio/coal), from the repo root:
    python scripts/checks/ik_collision_offline_check.py
"""
from __future__ import annotations

import glob
import json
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
from utils.rs_kinematics import Scene  # noqa: E402

FAIL = []
WARN = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def warn(name: str, detail: str) -> None:
    print(f"[WARN] {name}  {detail}")
    WARN.append(name)


def make_planner(collision_cfg=None):
    gcfg = CFG.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    ik_cfg["collision"] = collision_cfg if collision_cfg is not None else {
        "enabled": True, "sample_step_deg": 1.0}
    return build_planner(np.eye(4), gcfg, ik_cfg, lambda x, y: 0.0)


def main() -> int:
    planner, pp, lim = make_planner()
    check("collision model builds", planner._ensure_collision_model(),
          planner._col_error or "")
    cm = planner._cm
    check("MISSING_GEOMETRY lists camera bracket (unmeasured)",
          bool(cm.missing_geometry) and "camera" in cm.missing_geometry[0],
          str(cm.missing_geometry))

    # -- 1. table penetration ------------------------------------------------
    # In-limit config measured to put link5_0 at z=-0.106 (under the table).
    q_bad = np.deg2rad(np.array([-96.4, 169.5, 65.7, -71.0, 23.2, 153.7]))
    q_ok = np.deg2rad(np.array([40.9, 132.5, 109.5, -66.8, -2.4, -49.9]))  # top_down taught
    hits_bad = planner._collision_check_q(q_bad, Scene.tabletop(0.0), "all")
    hits_ok = planner._collision_check_q(q_ok, Scene.tabletop(0.0), "all")
    check("table: below-table config rejected",
          any("table" in h and "link5" in h for h in hits_bad), str(hits_bad))
    check("table: taught config clean (base_link pair skipped)",
          not any("table" in h for h in hits_ok), str(hits_ok))
    ok_c, ci = planner.check_collision_traj(np.stack([q_ok, q_bad]), Scene.tabletop(0.0), "all")
    check("table: 2-sample trajectory rejected", not ok_c and ci["hits"], str(ci["hits"][:2]))

    # -- 2. block box on the descend path ------------------------------------
    # Box placed at link4's position at the grasp config: descending into it
    # must hit in 'all' mode; 'none' (lift, block held) must not consult it.
    q_g = np.array([0.3, 1.2, 0.9, -0.6, -0.9, 0.2])
    cm._update(q_g)
    p4 = cm.gdata.oMg[cm.geom.getGeometryId("link4_0")].translation
    sc = Scene()
    Tb = np.eye(4); Tb[:3, 3] = p4
    sc.add_box("block", [0.06, 0.06, 0.06], Tb)
    h_all = planner._collision_check_q(q_g, sc, "all")
    h_none = planner._collision_check_q(q_g, sc, "none")
    check("block sweep: 'all' hits link4", any("block<->link4" in h for h in h_all), str(h_all))
    check("block sweep: 'none' ignores block", not any("block" in h for h in h_none), str(h_none))

    # -- 3. finger wrap -------------------------------------------------------
    T = planner.fk(q_g)
    Tb = T.copy(); Tb[:3, 3] = T[:3, 3] - T[:3, 0] * 0.042  # finger roots
    sc_wide = Scene(); sc_wide.add_box("block", [0.06, 0.095, 0.03], Tb)
    sc_jaw = Scene(); sc_jaw.add_box("block", [0.06, 0.05, 0.03], Tb)
    h = planner._collision_check_q(q_g, sc_wide, "all")
    check("wrap: box spanning fingers hits in 'all'",
          sum("gripper" in x for x in h) >= 2, str(h))
    check("wrap: same box clean in 'no_fingers'",
          not planner._collision_check_q(q_g, sc_wide, "no_fingers"))
    check("wrap: box inside jaw clean in both modes",
          not planner._collision_check_q(q_g, sc_jaw, "all")
          and not planner._collision_check_q(q_g, sc_jaw, "no_fingers"))

    # -- 4+5. replay all Log/ik sessions --------------------------------------
    gcfg = CFG.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    ik_cfg["collision"] = {"enabled": True, "sample_step_deg": 1.0}
    templates = ikc.load_templates(ik_cfg)
    logs = sorted(glob.glob(os.path.join(ROOT, "Log", "ik", "*", "info.json")))
    check("Log/ik sessions found", len(logs) >= 15, f"{len(logs)} info.json")

    times, n_cand, flips = [], 0, []
    executed_kept, executed_total = 0, 0
    for path in logs:
        info = json.load(open(path))
        if "block_frame" not in info or "q_home_rad" not in info:
            continue
        tag = os.path.basename(os.path.dirname(path))
        pl, _, _ = build_planner(np.asarray(info.get("T_hand_eye", np.eye(4))),
                                 gcfg, ik_cfg, lambda x, y: 0.0)
        t0 = time.time()
        cands = ikc.plan_all(pl, templates, info["block_frame"],
                             np.asarray(info["q_home_rad"]), pp)
        times.append(time.time() - t0)
        old = {c["name"]: c for c in info.get("candidates", [])}
        ci = info.get("chosen_index")
        executed = any(e.get("kind") == "execute_result"
                       for e in info.get("events", []) if isinstance(e, dict))
        for c in cands:
            n_cand += 1
            was = old.get(c["name"], {}).get("feasible")
            if was and not c["feasible"]:
                flips.append((tag, c["name"], c.get("reason", "?")))
        if executed and ci:
            executed_total += 1
            chosen = info["candidates"][ci - 1]
            now = next(c for c in cands if c["name"] == chosen["name"])
            if now["feasible"]:
                executed_kept += 1
            else:
                flips.append((tag + " [EXECUTED]", chosen["name"],
                              now.get("reason", "?")))
    t_arr = np.asarray(times)
    print(f"  replay: {len(times)} sessions, {n_cand} candidates, "
          f"plan_all p50 {np.median(t_arr):.2f}s max {t_arr.max():.2f}s")
    for tag, name, reason in flips:
        is_col = "collision:" in reason and "[EXECUTED]" not in tag
        check(f"flip {tag}:{name}", is_col, reason)
        if not is_col:
            FAIL.append(f"unexplained flip {tag}:{name}")
    check("executed candidates stay feasible", executed_kept == executed_total,
          f"{executed_kept}/{executed_total}")

    # -- 6. verify() records collision stats ----------------------------------
    info_j = json.load(open(logs[0]))
    pl, _, _ = build_planner(np.asarray(info_j.get("T_hand_eye", np.eye(4))),
                             gcfg, ik_cfg, lambda x, y: 0.0)
    cands = ikc.plan_all(pl, templates, info_j["block_frame"],
                         np.asarray(info_j["q_home_rad"]), pp)
    st = cands[0]["segments"].get("to_raised", {})
    check("verify() records collision stats", isinstance(st.get("collision"), dict)
          and st["collision"].get("checked", 0) > 0,
          f"checked={st.get('collision', {}).get('checked')}")

    print(f"\n{len(FAIL)} FAIL, {len(WARN)} WARN")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
