#!/usr/bin/env python3
"""Offline check: CandidateSource interface + template sweep (Task 4).

1.  Baseline: on every Log/ik session, plan_all with NO sweep configured
    must reproduce the stored candidates of that session (the info.json
    was written by the pre-refactor code — it IS the baseline). All
    stored fields must match within tolerance; new metadata keys
    (variant_key/group_key/jaw_sign) are additive.
2.  Sweep: a configured sweep expands a template into exactly
    tilt*heading*jaw records (one per combo), each with a unique
    variant_key, rejected combos reported not lost.
3.  Reproduction: candidate_by_key() re-derives every emitted
    variant_key to the identical T_grasp.

Run inside the `rebot` conda env, from the repo root:
    python scripts/checks/ik_sweep_offline_check.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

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
NEW_KEYS = {"variant_key", "group_key", "jaw_sign"}


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def _close(a, b, path="") -> str:
    """None if equal within tolerance, else a diff description."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            # 1e-6 covers IK ulps (degrees and metres). A real pose change is far larger.
            if abs(float(a) - float(b)) <= 1e-6 or (math.isnan(float(a)) and math.isnan(float(b))):
                return None
        except (TypeError, ValueError):
            pass
        return f"{path}: {a} != {b}"
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _close(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:                      # every STORED key must match
            if k not in b:
                return f"{path}: missing key {k}"
            if k in NEW_KEYS:
                continue
            d = _close(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def make_planner(collision=None):
    gcfg = CFG.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    ik_cfg["collision"] = collision or {"enabled": False}
    return build_planner(np.eye(4), gcfg, ik_cfg, lambda x, y: 0.0)


def main() -> int:
    gcfg = CFG.get("grasp_pipeline", {}).get("grasp", {})
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    ik_cfg["collision"] = {"enabled": False}
    templates = ikc.load_templates(ik_cfg)
    # Baseline is the no-sweep path (one pose per template). The yaml may
    # carry an experiment sweep; strip it here so stored logs still compare.
    for t in templates:
        t.sweep = None
    logs = sorted(glob.glob(os.path.join(ROOT, "Log", "ik", "*", "info.json")))
    check("Log/ik sessions found", len(logs) >= 15, f"{len(logs)}")

    # -- 1. unswept baseline ---------------------------------------------------
    for path in logs:
        info = json.load(open(path))
        tag = os.path.basename(os.path.dirname(path))
        # Replay this log's own speeds and pregrasp. The live yaml may have
        # a shorter side approach or joint_if_straight; the baseline asks
        # whether no-sweep planning still reproduces the stored record.
        fresh = ikc.load_templates(ik_cfg)
        for t in fresh:
            t.sweep = None
            for old_c in info.get("candidates") or []:
                if old_c.get("name") == t.name and old_c.get("pregrasp_offset_m") is not None:
                    t.pregrasp_offset_m = float(old_c["pregrasp_offset_m"])
        ik_use = dict(ik_cfg)
        motion = dict(ik_use.get("motion") or {})
        stored_motion = info.get("motion_limits") or {}
        # Replay the speeds this log was planned with. The live yaml is faster
        # now; using it shifts the CLIK endpoint by a few millidegrees.
        for k in ("dt", "approach_lin_vel", "lift_lin_vel", "ang_vel",
                  "exec_joint_vel", "exec_joint_acc", "demo_joint_vel",
                  "demo_joint_acc", "min_segment_s"):
            if isinstance(stored_motion.get(k), (int, float)):
                motion[k] = float(stored_motion[k])
        motion["approach_method"] = stored_motion.get("approach_method") or "cartesian"
        if stored_motion.get("joint_staging"):
            motion["joint_staging"] = stored_motion["joint_staging"]
        ik_use["motion"] = motion
        pl, pp, _ = build_planner(np.asarray(info.get("T_hand_eye", np.eye(4))),
                                  gcfg, ik_use, lambda x, y: 0.0)
        cands = ikc.plan_all(pl, fresh, info["block_frame"],
                             np.asarray(info["q_home_rad"]), pp)
        old = info.get("candidates", [])
        if len(cands) != len(old):
            check(f"baseline {tag}", False, f"{len(cands)} vs stored {len(old)}")
            continue
        diff = ""
        for i, (new, old_rec) in enumerate(zip(cands, old)):
            diff = _close(old_rec, ikc.jsonable_candidate(new), f"{tag}[{i}]") or ""
            if diff:
                break
        check(f"baseline {tag}", not diff, diff)

    # -- 2. sweep expansion -----------------------------------------------------
    info = json.load(open(logs[0]))
    swept = [dict(t) for t in [ikc.asdict(t) for t in templates]]
    for t in swept:
        if t["name"] == "side_long":
            t["sweep"] = {"tilt_deg": [55.0, 75.0, 10.0],
                          "heading_offset_deg": [-10.0, 10.0, 10.0],
                          "jaw_sign": [1, -1]}
    templates_s = [ikc.IKTemplate.from_dict(t) for t in swept]
    pl, pp, _ = make_planner()
    src = ikc.TemplateSweepSource(
        templates_s, table_z_fn=pl.table_z_fn, finger=pl.finger,
        clearance_m=pl.lim.finger_clearance_m, max_raise_m=pp.max_raise_m)
    cands = src.generate(info["block_frame"])
    n_side = sum(1 for c in cands if c.base_name == "side_long")
    # 3 tilts x 3 headings x 2 jaws = 18 groups; sign variants multiply
    # candidates inside each group.
    amb = info["block_frame"].get("ambiguous", {})
    n_sign = (2 if amb.get("short") else 1) * (2 if amb.get("long") else 1)
    check("sweep: side_long candidate count = 18*signs",
          n_side == 18 * n_sign, f"{n_side} (signs={n_sign})")
    keys = [c.variant_key for c in cands]
    check("sweep: variant_key unique", len(keys) == len(set(keys)),
          f"{len(keys) - len(set(keys))} dup")
    recs = ikc.plan_all(pl, templates_s, info["block_frame"],
                        np.asarray(info["q_home_rad"]), pp)
    n_groups = sum(1 for r in recs if r["name"] == "side_long")
    check("sweep: one record per combo", n_groups == 18, f"{n_groups}")
    check("sweep: every record has variant_key + verdict",
          all(r.get("variant_key") and (r["feasible"] or r.get("reason"))
              for r in recs if r["name"] == "side_long"))

    # -- 3. reproduction --------------------------------------------------------
    bad = 0
    for c in cands:
        c2 = ikc.candidate_by_key(src, info["block_frame"], c.variant_key)
        if c2 is None:
            bad += 1
            continue
        if (c.T_grasp is None) != (c2.T_grasp is None):
            bad += 1
        elif c.T_grasp is not None and not np.allclose(c.T_grasp, c2.T_grasp, atol=0.0):
            bad += 1
    check("reproduce: every key re-derives identical pose", bad == 0, f"{bad} bad")

    print(f"\n{len(FAIL)} FAIL")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
