#!/usr/bin/env python3
"""OFFLINE reach sweep for the --IK candidates (no arm, no camera).

Places a synthetic block (taught block's height) at reach r / azimuth az /
yaw psi (block short axis vs. the radial direction) and runs the full
candidate pre-verification (plan_all) for every template.  Reports the
feasible reach interval per template and azimuth.

  python scripts/analysis/ik_reach_sweep.py                       # current code + config
  python scripts/analysis/ik_reach_sweep.py --module utils/ik_candidates.py.bak-20261110-smooth \
        --config config/default.yaml.bak-20261110-smooth --tag before
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

_G: dict = {}


def _init(module_path: str, config_path: str) -> None:
    from utils.camera_utils import load_config, load_hand_eye
    from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath
    cfg = load_config(config_path)
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))
    # Dotted name keeps the module inside the `utils` package so the
    # post-split relative imports (ik_geometry/arm_planner/ik_plan) resolve;
    # a bare top-level name falls back to flat imports that do not exist.
    spec = importlib.util.spec_from_file_location("utils.ikc_sweep", module_path)
    ikc = importlib.util.module_from_spec(spec)
    sys.modules["utils.ikc_sweep"] = ikc
    spec.loader.exec_module(ikc)
    import utils.ik_session as iks
    iks.ikc = ikc  # build_planner / ready_q_offline use the module under test
    gcfg = cfg.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = gcfg.get("ik_candidates") or {}
    # Hand-eye + ready seed used to come from a Log/stop capture (deleted
    # 2026-11-16); the calibration npz and a zero-seeded ready-pose IK give
    # the same inputs offline.
    cam_type = str((cfg.get("camera") or {}).get("type", "")).lower()
    T_he, _mode = load_hand_eye(PROJECT_ROOT, cam_type)
    if T_he is None:
        raise RuntimeError(f"hand_eye calibration missing for camera type {cam_type!r}")
    table_z = float(gcfg.get("table_z_m", 0.0))
    planner, pp, lim = iks.build_planner(np.asarray(T_he), gcfg, ik_cfg, lambda x, y: table_z)
    q_home = iks.ready_q_offline(planner, cfg.get("robot", {}).get("ready_pose", {}), np.zeros(6))
    _G.update(ikc=ikc, planner=planner, pp=pp, templates=ikc.load_templates(ik_cfg), q_home=q_home)


def synth_frame(r: float, az_deg: float, psi_deg: float, z_top: float = 0.039) -> dict:
    az = math.radians(az_deg)
    radial = np.array([math.cos(az), math.sin(az), 0.0])
    ps = math.radians(psi_deg)
    e_s = np.array([math.cos(az + ps), math.sin(az + ps), 0.0])
    e_l = np.array([-e_s[1], e_s[0], 0.0])
    amb = {}
    axes = {}
    for nm, e in (("short", e_s), ("long", e_l)):
        d = float(e @ radial)
        if d < 0:
            e, d = -e, -d
        axes[nm] = e
        amb[nm] = d < 0.26
    return {"center_xy": (r * radial[:2]).tolist(), "z_top": z_top, "e_short": axes["short"].tolist(),
            "e_long": axes["long"].tolist(), "radial": radial.tolist(), "ambiguous": amb,
            "center_source": "synthetic", "axis_source": "synthetic"}


def _job(args):
    r, az, psi = args
    ikc = _G["ikc"]
    t0 = time.time()
    cands = ikc.plan_all(_G["planner"], _G["templates"], synth_frame(r, az, psi), _G["q_home"], _G["pp"])
    out = []
    for c in cands:
        out.append({"name": c.get("name"), "feasible": bool(c.get("feasible")), "reason": str(c.get("reason"))[:90],
                    "adapt": c.get("adapt", {}).get("desc") if isinstance(c.get("adapt"), dict) else None})
    return {"r": r, "az": az, "psi": psi, "cands": out, "t": time.time() - t0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="utils/ik_candidates.py")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--tag", default="after")
    ap.add_argument("--reach", default="0.20:0.55:0.05")
    ap.add_argument("--az", default="-90,-60,-40,-20,0,20")
    ap.add_argument("--yaw", default="10,40,70")
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--out", default="/tmp/grasp_ana/reach")
    a = ap.parse_args()
    r0, r1, dr = (float(v) for v in a.reach.split(":"))
    reaches = [round(v, 4) for v in np.arange(r0, r1 + 1e-9, dr)]
    azs = [float(v) for v in a.az.split(",")]
    yaws = [float(v) for v in a.yaw.split(",")]
    jobs = [(r, az, psi) for az in azs for psi in yaws for r in reaches]
    t0 = time.time()
    with Pool(a.procs, initializer=_init, initargs=(str(PROJECT_ROOT / a.module), str(PROJECT_ROOT / a.config))) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"sweep_{a.tag}.json").write_text(json.dumps(res, indent=1))
    names = [c["name"] for c in res[0]["cands"]]
    print(f"[{a.tag}] {len(jobs)} block poses, {time.time()-t0:.0f}s wall")
    print("feasible reach per template (m) | az x yaw grid; '.'=reject, '#'=ok; columns r=" + ",".join(f"{r:.2f}" for r in reaches))
    for i, nm in enumerate(names):
        print(f"  {nm}")
        for az in azs:
            row = []
            for psi in yaws:
                s = "".join("#" if next(x for x in res if x["r"] == r and x["az"] == az and x["psi"] == psi)["cands"][i]["feasible"] else "."
                            for r in reaches)
                row.append(s)
            print(f"    az={az:+5.0f}  " + "  ".join(f"yaw{int(p):02d}:{s}" for p, s in zip(yaws, row)))
    tot = {nm: sum(x["cands"][i]["feasible"] for x in res) for i, nm in enumerate(names)}
    anyok = sum(any(c["feasible"] for c in x["cands"]) for x in res)
    print("  feasible poses per template:", tot, f" any-candidate: {anyok}/{len(res)}")
    rs = {}
    for x in res:
        for c in x["cands"]:
            if not c["feasible"]:
                k = c["reason"].split("(")[0].split(":")[0][:40]
                rs[k] = rs.get(k, 0) + 1
    print("  reject reasons:", dict(sorted(rs.items(), key=lambda kv: -kv[1])[:8]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
