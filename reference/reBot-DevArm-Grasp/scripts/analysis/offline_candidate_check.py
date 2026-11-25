#!/usr/bin/env python3
"""Focused per-cell attitude-candidate check (2026-11-21 --side task book
T2-C verification tool).

Same validation chain as scripts/checks/attitude_feasibility_offline_check.py and
the runtime scored G flow — legacy steepest measurement pass -> ctx ->
generate_candidates (yaml param_sweep incl. the new 60-80 deg grid) ->
validate_pool -> optional --side safety gates — but driven at ONE cell (or
N random cells) with a pass/fail assertion instead of a distribution study.

Usage:
  python scripts/analysis/offline_candidate_check.py \
      --tilt 60 70 80 --source param --side
      # every listed tilt must keep >=1 feasible candidate of that source
  python scripts/analysis/offline_candidate_check.py --random 50 --side
      # report the side-candidate pass rate over 50 random poses

Exit code 0 = all assertions held; 1 = a required tilt produced no
feasible candidate (or --min-pass-rate not met in --random mode).
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = PROJECT_ROOT.parent / "reBotArm_control_py"
for p in (str(PROJECT_ROOT), str(SDK_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.checks.attitude_feasibility_offline_check import (  # noqa: E402
    BLOCK_Z_M, JAW_WIDTH_M, OBJECT_LENGTH_M, _offline_ns, _short_dir_for)
from scripts.checks.ik_steepest_offline_check import _make_block_detection  # noqa: E402
from utils.attitude_candidates import (  # noqa: E402
    AttitudeConfig, _ctx_from_legacy_info, generate_candidates,
    kinematics_for, parse_attitude_config, to_score_policy, validate_pool)
from utils.base_frame_grasp import (  # noqa: E402
    build_base_frame_grasp, make_controller_ik_check)
from utils.camera_utils import load_config  # noqa: E402
from utils.ik_plan import score_total  # noqa: E402
from utils.side_gates import (  # noqa: E402
    _is_non_top, build_side_env, check_side_candidate)


def _cell_ctx(reach: float, az_deg: float, orient_deg: float,
              gcfg: dict, ik_cfg: dict, ik_check, q_seed, log):
    """Block detection + legacy measurement pass + AttitudeContext — the
    same assembly _eval_cell uses (single process, no worker globals)."""
    p_base = np.array([reach * math.cos(math.radians(az_deg)),
                       reach * math.sin(math.radians(az_deg)), BLOCK_Z_M])
    grasp, depth_mm, K, T_cb = _make_block_detection(
        p_base, short_dir_xy=_short_dir_for(reach, az_deg, orient_deg),
        jaw_width_m=JAW_WIDTH_M, object_length_m=OBJECT_LENGTH_M)
    _g6, _p6, info = build_base_frame_grasp(
        grasp, depth_mm, K, T_cb,
        approach_mode="steepest", measure_mode="center_pixel",
        pregrasp_offset_m=float(gcfg.get("pregrasp_offset_m", 0.08)),
        insertion_depth_m=float(gcfg.get("insertion_depth_m", 0.026)),
        table_z_m=float(gcfg.get("table_z_m", 0.0)),
        min_base_z_m=float(gcfg.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(gcfg.get("fingertip_clearance_m", 0.005)),
        ik_check=ik_check, q_seed=q_seed,
        steepest_max_tilt_deg=float(gcfg.get("steepest_max_tilt_deg", 40.0)),
        steepest_step_deg=float(gcfg.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(gcfg.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(gcfg.get("steepest_max_open_m", 0.075)),
        steepest_fallback="reject",
        fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
        max_reach_m=0.0, fallback_max_reach_m=0.0)
    if "object_top_xyz_m" not in info:
        return None, grasp, depth_mm, K, T_cb, info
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
        log=log)
    return ctx, grasp, depth_mm, K, T_cb, info


def _eval_cell(reach, az, orient, env) -> Optional[dict[str, Any]]:
    gcfg, ik_cfg = env["gcfg"], env["ik_cfg"]
    q_seed = np.asarray(env["q_seed"], dtype=np.float64)
    if env["j1_align"]:
        q_seed = q_seed.copy()
        q_seed[0] = math.radians(az)
    ctx, grasp, _d, _k, _t, info = _cell_ctx(
        reach, az, orient, gcfg, ik_cfg, env["ik_check"], q_seed, log=None)
    if ctx is None:
        print(f"  cell r={reach:.3f} az={az:+.0f} o={orient:.0f}: "
              f"measurement failed ({info.get('rejected') or 'no measurement'})")
        return None
    att = env["att"]
    pool = generate_candidates(ctx, att)
    results = validate_pool(pool, ctx, att, ik_check=env["ik_check"],
                            q_seed=q_seed, kin=env["kin"],
                            policy=to_score_policy(att), log=None)
    side_env = env.get("side_env")
    if side_env is not None:
        side_env.planner.table_z_fn = ctx.table_z_fn
        for r in results:
            if not r.feasible or r.cand.T_grasp is None \
                    or not _is_non_top(r.cand.family):
                continue
            v = check_side_candidate(
                r, ctx, att, side_env, ik_check=env["ik_check"],
                q_seed=q_seed, kin=env["kin"])
            if not v.get("ok"):
                r.feasible = False
                r.dead_stage = str(v.get("dead_stage") or "side_gate")
                r.dead_reason = str(v.get("dead_reason") or "side gate failed")
    return {"reach": reach, "az": az, "orient": orient,
            "results": results, "pool": pool}


def _tilt_of(cand) -> float:
    return float(round(float(cand.tilt_deg), 3))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reach", type=float, default=0.45)
    ap.add_argument("--az", type=float, default=0.0)
    ap.add_argument("--orient", type=float, default=0.0)
    ap.add_argument("--random", type=int, default=0,
                    help="evaluate N random cells instead of the single cell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reach-lo", type=float, default=0.30)
    ap.add_argument("--reach-hi", type=float, default=0.60)
    ap.add_argument("--tilt", type=float, nargs="*", default=None,
                    help="each listed tilt must keep >=1 feasible --source candidate")
    ap.add_argument("--source", default="param",
                    choices=("param", "template", "steepest", "all"))
    ap.add_argument("--min-pass-rate", type=float, default=0.60,
                    help="--random: required fraction of cells with >=1 "
                         "feasible side-family candidate (default 0.60)")
    ap.add_argument("--side", action="store_true",
                    help="prefer_side weights + the --side safety gates")
    ap.add_argument("--j1-align", action="store_true", default=True,
                    help="seed J1 = cell azimuth (default on; --no-j1-align off)")
    ap.add_argument("--no-j1-align", dest="j1_align", action="store_false")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    gcfg = dict(cfg["grasp_pipeline"]["grasp"])
    ik_cfg = dict(gcfg.get("ik_candidates") or {})

    # Real yaml parse (param_sweep + presets included). --side applies the
    # prefer_side preset + side gates exactly like main.py's CLI flag.
    from utils.attitude_candidates import apply_side_preset
    if args.side:
        apply_side_preset(gcfg, bias=1.0)
    att = parse_attitude_config(gcfg)
    if att is None or att.mode != "scored":
        att = AttitudeConfig(mode="scored", weights={
            "tilt_pref": 1.0, "wrist_twist": 0.0, "branch": 0.0, "path": 0.0,
            "margin_pen": 0.0, "sing_pen": 0.0, "clear_pen": 0.0,
            "opening_pen": 0.0, "radial_align": 0.0})
    print(f"[cfg] mode={att.mode} sweep={att.param_sweep} "
          f"fht={att.finger_half_thickness_m} side={args.side}")

    ns = _offline_ns()
    ready = cfg["robot"]["ready_pose"]
    from reBotArm_control_py.kinematics.inverse_kinematics import (
        IKParams, pos_rot_to_se3, solve_ik)
    params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
    T_ready = pos_rot_to_se3(
        np.array([ready.get("x", 0.25), ready.get("y", 0.0),
                  ready.get("z", 0.35)]),
        roll=float(ready.get("roll", 0.0)), pitch=float(ready.get("pitch", 0.7)),
        yaw=float(ready.get("yaw", 0.0)))
    r = solve_ik(ns._model, ns._data, ns._end_frame_id, T_ready,
                 np.zeros(6), params, controlled_joints=6)
    q_seed = np.asarray(r.q[:6], dtype=np.float64) if r.success else np.zeros(6)
    margin = float(getattr(att, "ik_margin_deg", 10.0) or 10.0)
    env = {"gcfg": gcfg, "ik_cfg": ik_cfg, "att": att,
           "ik_check": make_controller_ik_check(
               ns, min_joint_margin_rad=math.radians(margin)),
           "q_seed": q_seed, "kin": kinematics_for(),
           "j1_align": bool(args.j1_align)}
    if args.side:
        lift_ik = make_controller_ik_check(
            ns, min_joint_margin_rad=math.radians(5.0))
        env["side_env"] = build_side_env(
            ns, cfg, att_cfg=att, grasp_cfg=gcfg, ik_cfg=ik_cfg,
            lift_ik_check=lift_ik, log=lambda *a, **k: None)

    if args.random > 0:
        rng = np.random.default_rng(int(args.seed))
        cells = [(float(rng.uniform(args.reach_lo, args.reach_hi)),
                  float(rng.uniform(-70.0, 70.0)),
                  float(rng.choice([0.0, 15.0, 30.0, 45.0, 60.0, 90.0])))
                 for _ in range(int(args.random))]
    else:
        cells = [(args.reach, args.az, args.orient)]

    wanted_tilts = [float(t) for t in (args.tilt or [])]
    tilt_hits: dict[float, int] = {t: 0 for t in wanted_tilts}
    n_ok, n_side_feasible = 0, 0
    dead_tot: Counter = Counter()
    for reach, az, orient in cells:
        out = _eval_cell(reach, az, orient, env)
        if out is None:
            continue
        n_ok += 1
        results = out["results"]
        for r in results:
            if r.feasible:
                continue
            dead_tot[r.dead_stage or "?"] += 1
        # required-tilt bookkeeping over the --source subset
        for r in results:
            if not r.feasible:
                continue
            if args.source != "all" and r.cand.source_kind != args.source:
                continue
            for t in wanted_tilts:
                if abs(_tilt_of(r.cand) - t) < 1e-6:
                    tilt_hits[t] += 1
        if any(r.feasible and _is_non_top(r.cand.family) for r in results):
            n_side_feasible += 1
        if args.verbose:
            feas = [r for r in results if r.feasible]
            print(f"  r={reach:.3f} az={az:+.1f} o={orient:.0f}: "
                  f"pool={len(out['pool'])} feasible={len(feas)} "
                  f"side_feasible="
                  f"{sum(1 for r in feas if _is_non_top(r.cand.family))}")
            for r in feas[:12]:
                print(f"    ok {r.cand.source_kind:8s} {r.cand.family:7s} "
                      f"tilt={r.cand.tilt_deg:.1f} head={r.cand.heading_offset_deg:+.1f} "
                      f"axis={r.cand.open_axis} {r.cand.dir_label}")

    print(f"[cells] evaluated={n_ok}/{len(cells)} dead_hist={dict(dead_tot)}")
    rc = 0
    for t in wanted_tilts:
        status = "OK" if tilt_hits[t] > 0 else "MISS"
        print(f"[tilt {t:g}] feasible {args.source} candidates: {tilt_hits[t]} -> {status}")
        if tilt_hits[t] == 0:
            rc = 1
    if args.random > 0:
        rate = (n_side_feasible / n_ok) if n_ok else 0.0
        ok = rate >= float(args.min_pass_rate)
        print(f"[coverage] side-feasible cells {n_side_feasible}/{n_ok} "
              f"= {rate:.1%} (required {args.min_pass_rate:.0%}) -> "
              f"{'OK' if ok else 'MISS'}")
        if not ok:
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
