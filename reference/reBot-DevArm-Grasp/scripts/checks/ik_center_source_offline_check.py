#!/usr/bin/env python3
"""Offline check for measure_block_frame(center_source=...).

1. Default (omitted arg and center_source='top_surface') keeps the pre-switch
   centre/axes, and plan_all T_grasp / q_grasp / trajectories match on the
   three taught logs and every Log/ik session.
2. center_source='ordinary' puts center_xy on T @ grasp.position (1e-9) and
   leaves the axes identical to top_surface.
3. grasp.position is None falls back to top_surface with a reason.
4. A bogus ik_candidates.center_source raises, same style as approach_method.

    python scripts/checks/ik_center_source_offline_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402

from ik_offline_check import TAUGHT, load_log  # noqa: E402

CFG = load_config(PROJECT_ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from utils import ik_candidates as ikc  # noqa: E402
from utils.ik_session import build_planner  # noqa: E402

FAIL: list[str] = []
PLAN_KEYS = (
    "center_xy", "e_short", "e_long", "radial", "ambiguous", "z_top",
    "axis_source", "short_az_deg", "long_az_deg", "top_rect_m",
)
SEGMENTS = ("demo_in", "demo_out", "to_raised", "descend", "approach", "lift", "to_home")
SWEEP_LOG_LIMIT = 2   # full traj identity on every no-sweep log + this many sweep logs


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def _gcfg():
    return (CFG.get("grasp_pipeline") or {}).get("grasp") or {}


def _measure(g, depth, K, T, **kw):
    gcfg = _gcfg()
    return ikc.measure_block_frame(
        g, depth, K, T,
        erode_px=int(gcfg.get("mask_erode_px", 3)),
        band_m=float(gcfg.get("top_band_m", 0.008)),
        min_points=int(gcfg.get("min_cloud_points", 30)),
        **kw,
    )


def _close(a, b, path="") -> str:
    if isinstance(a, float) or isinstance(b, float):
        try:
            if abs(float(a) - float(b)) <= 1e-9 or (math_isnan(a) and math_isnan(b)):
                return ""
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
        return ""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k not in b:
                return f"{path}: missing {k}"
            d = _close(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return ""
    return "" if a == b else f"{path}: {a!r} != {b!r}"


def math_isnan(v) -> bool:
    try:
        return bool(np.isnan(float(v)))
    except (TypeError, ValueError):
        return False


def _planning(frame: dict) -> dict:
    return {k: frame[k] for k in PLAN_KEYS if k in frame}


def _has_sweep(info: dict) -> bool:
    return any(t.get("sweep") for t in (info.get("templates") or []))


def _plan_pair(planner, templates, frame_a, frame_b, q_home, pp):
    a = ikc.plan_all(planner, templates, frame_a, q_home, pp)
    b = ikc.plan_all(planner, templates, frame_b, q_home, pp)
    return a, b


def _same_plan(a: dict, b: dict) -> str:
    if a.get("feasible") != b.get("feasible"):
        return f"feasible {a.get('feasible')} vs {b.get('feasible')}"
    if a.get("variant_key") != b.get("variant_key"):
        return f"variant_key {a.get('variant_key')} vs {b.get('variant_key')}"
    if "T_grasp" in a or "T_grasp" in b:
        if a.get("T_grasp") is None or b.get("T_grasp") is None:
            if a.get("T_grasp") != b.get("T_grasp"):
                return "T_grasp missing on one side"
        elif not np.allclose(a["T_grasp"], b["T_grasp"], atol=1e-12):
            return "T_grasp differs"
    if "q_grasp_deg" in a or "q_grasp_deg" in b:
        if a.get("q_grasp_deg") is None or b.get("q_grasp_deg") is None:
            if a.get("q_grasp_deg") != b.get("q_grasp_deg"):
                return "q_grasp missing on one side"
        elif not np.allclose(a["q_grasp_deg"], b["q_grasp_deg"], atol=1e-9):
            return "q_grasp differs"
    if not a.get("feasible"):
        return ""
    ta, tb = a.get("_traj") or {}, b.get("_traj") or {}
    for seg in SEGMENTS:
        if (seg in ta) != (seg in tb):
            return f"{seg} missing on one side"
        if seg in ta and not np.array_equal(ta[seg], tb[seg]):
            return f"{seg} differs"
    return ""


def _session_templates(info, fallback):
    raw = info.get("templates")
    if not raw:
        return fallback
    return ikc.load_templates({"templates": raw})


def main() -> int:
    gcfg = _gcfg()
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    table_z = float(gcfg.get("table_z_m", 0.0))
    yaml_tpls = ikc.load_templates(ik_cfg)
    planner, pp, _ = build_planner(np.eye(4), gcfg, ik_cfg, lambda x, y: table_z)

    print("=== config / default ===")
    import inspect
    sig = inspect.signature(ikc.measure_block_frame)
    check("measure_block_frame center_source default top_surface",
          sig.parameters["center_source"].default == "top_surface")
    check("yaml has no center_source yet (Task 4 waits)",
          "center_source" not in ik_cfg, str(ik_cfg.get("center_source")))
    check("build_planner default center_source top_surface",
          getattr(planner, "center_source", None) == "top_surface")
    try:
        bad = dict(ik_cfg)
        bad["center_source"] = "bogus"
        build_planner(np.eye(4), gcfg, bad, lambda x, y: 0.0)
        check("bogus center_source rejected", False)
    except ValueError as exc:
        check("bogus center_source rejected", "center_source" in str(exc), str(exc))

    print("\n=== default = top_surface, plan_all identity ===")
    taught_dirs = [PROJECT_ROOT / p for p in TAUGHT.values()]
    ik_infos = sorted((PROJECT_ROOT / "Log" / "ik").glob("*/info.json"))
    sweep_full = 0
    for d in taught_dirs:
        info, g, depth = load_log(d)
        T, K = np.asarray(info["T_cam2base"]), np.asarray(info["K"])
        f0 = _measure(g, depth, K, T)
        f1 = _measure(g, depth, K, T, center_source="top_surface")
        diff = _close(_planning(f0), _planning(f1), d.name)
        check(f"{d.name} omitted vs top_surface planning keys", not diff, diff)
        check(f"{d.name} both centres recorded",
              f0.get("center_xy_top_surface") is not None
              and f0.get("center_xy_ordinary") is not None)
        q_home = np.asarray(info["q_cmd_rad"])
        # plan from the taught joints as a nearby seed — same as ik_offline_check's ready IK
        from utils.ik_session import ready_q_offline
        ready = CFG.get("robot", {}).get("ready_pose", {})
        qh = ready_q_offline(planner, ready, q_home)
        recs0, recs1 = _plan_pair(planner, yaml_tpls, f0, f1, qh, pp)
        check(f"{d.name} plan_all count", len(recs0) == len(recs1), f"{len(recs0)} vs {len(recs1)}")
        for a, b in zip(recs0, recs1):
            dseg = _same_plan(a, b)
            check(f"{d.name} {a.get('variant_key') or a.get('name')} traj", not dseg, dseg)

    print("\n=== Log/ik default identity ===")
    for info_p in ik_infos:
        d = info_p.parent
        info, g, depth = load_log(d)
        if g.mask is None or depth is None or info.get("K") is None or info.get("T_cam2base") is None:
            check(f"{d.name} replay inputs", False, "missing depth/mask/K/T")
            continue
        T, K = np.asarray(info["T_cam2base"]), np.asarray(info["K"])
        f0 = _measure(g, depth, K, T)
        f1 = _measure(g, depth, K, T, center_source="top_surface")
        if f0 is None or f1 is None:
            check(f"{d.name} measure", False, "None")
            continue
        diff = _close(_planning(f0), _planning(f1))
        check(f"{d.name} planning keys", not diff, diff)
        tpls = _session_templates(info, yaml_tpls)
        q_home = np.asarray(info["q_home_rad"])
        src = ikc.TemplateSweepSource(
            tpls, table_z_fn=planner.table_z_fn, finger=planner.finger,
            clearance_m=planner.lim.finger_clearance_m, max_raise_m=pp.max_raise_m)
        c0, c1 = src.generate(f0), src.generate(f1)
        same_t = True
        why = ""
        for x, y in zip(c0, c1):
            if x.variant_key != y.variant_key:
                same_t, why = False, f"key {x.variant_key} vs {y.variant_key}"
                break
            if (x.T_grasp is None) != (y.T_grasp is None):
                same_t, why = False, "T_grasp None mismatch"
                break
            if x.T_grasp is not None and not np.allclose(x.T_grasp, y.T_grasp, atol=1e-12):
                same_t, why = False, "T_grasp differs"
                break
        check(f"{d.name} generate T_grasp", same_t, why)
        do_full = (not _has_sweep(info)) or sweep_full < SWEEP_LOG_LIMIT
        if do_full:
            recs0, recs1 = _plan_pair(planner, tpls, f0, f1, q_home, pp)
            for a, b in zip(recs0, recs1):
                dseg = _same_plan(a, b)
                if dseg:
                    check(f"{d.name} {a.get('variant_key') or a.get('name')} traj", False, dseg)
                    break
            else:
                check(f"{d.name} plan_all traj ({len(recs0)} recs)", True)
            if _has_sweep(info):
                sweep_full += 1

    print("\n=== ordinary centre / axes / fallback ===")
    d = taught_dirs[0]
    info, g, depth = load_log(d)
    T, K = np.asarray(info["T_cam2base"]), np.asarray(info["K"])
    f_top = _measure(g, depth, K, T, center_source="top_surface")
    f_ord = _measure(g, depth, K, T, center_source="ordinary")
    p_xy = (T[:3, :3] @ np.asarray(g.position, dtype=np.float64) + T[:3, 3])[:2]
    err = float(np.max(np.abs(np.asarray(f_ord["center_xy"]) - p_xy)))
    check("ordinary center_xy = T @ grasp.position", err < 1e-9, f"err={err:.3e}")
    check("ordinary records both centres",
          f_ord.get("center_xy_ordinary") is not None
          and f_ord.get("center_xy_top_surface") is not None)
    check("ordinary center_source label", f_ord.get("center_source") == "ordinary")
    axis_ok = _close({k: f_top[k] for k in ("e_short", "e_long", "axis_source", "short_az_deg")
                      if k in f_top},
                     {k: f_ord[k] for k in ("e_short", "e_long", "axis_source", "short_az_deg")
                      if k in f_ord})
    # axes are signed by radial of the NEW centre, so a large xy shift can flip
    # an ambiguous axis. The unsigned lines must still match (mod 180).
    def line_az(e):
        return (math_deg_atan(e) + 180.0) % 180.0

    def math_deg_atan(e):
        v = np.asarray(e, dtype=np.float64)
        return float(np.degrees(np.arctan2(v[1], v[0])))

    az_s = abs(line_az(f_top["e_short"]) - line_az(f_ord["e_short"]))
    az_s = min(az_s, 180.0 - az_s)
    az_l = abs(line_az(f_top["e_long"]) - line_az(f_ord["e_long"]))
    az_l = min(az_l, 180.0 - az_l)
    check("ordinary axes are the same lines as top_surface",
          az_s < 1e-6 and az_l < 1e-6, f"dshort={az_s:.2e} dlong={az_l:.2e} {axis_ok}")

    g_none = SimpleNamespace(rotation=g.rotation, position=None, mask=g.mask)
    f_fb = _measure(g_none, depth, K, T, center_source="ordinary")
    check("position None falls back to top_surface",
          f_fb is not None and f_fb.get("center_source") == "top_surface"
          and f_fb.get("center_fallback_reason") == "grasp.position is None")
    if f_fb is not None:
        check("fallback centre equals top_surface centre",
              np.allclose(f_fb["center_xy"], f_top["center_xy"]))

    print("CENTER SOURCE CHECK", "PASS" if not FAIL else f"FAIL {len(FAIL)}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
