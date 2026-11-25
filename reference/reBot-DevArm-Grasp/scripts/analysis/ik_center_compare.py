#!/usr/bin/env python3
"""Offline compare of --IK top-surface centre vs ordinary-G centre.

Replays every Log/ik session that still has snapshot/depth/mask/K/T_cam2base,
plus the Log/stop sessions that carry teach.T_taught. Does not change
planning. Writes Log/ik/center_compare.json.

    python scripts/analysis/ik_center_compare.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402

from scripts.checks.ik_offline_check import (  # noqa: E402
    load_log,
    ordinary_best,
    perception_gaps,
)

CFG = load_config(PROJECT_ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from utils import ik_candidates as ikc  # noqa: E402
from utils.ik_session import build_planner  # noqa: E402

IK_ROOT = PROJECT_ROOT / "Log" / "ik"
STOP_ROOT = PROJECT_ROOT / "Log" / "stop"
OUT_PATH = IK_ROOT / "center_compare.json"
OVER_MM = 10.0


def _native(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _native(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_native(v) for v in o]
    if isinstance(o, tuple):
        return [_native(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    return str(o)


def _xy(p) -> np.ndarray:
    return np.asarray(p, dtype=np.float64).reshape(-1)[:2]


def _split_xy(delta_xy: np.ndarray, origin_xy: np.ndarray,
              e_short: np.ndarray, e_long: np.ndarray) -> dict[str, float]:
    d = np.asarray(delta_xy, dtype=np.float64)[:2]
    o = np.asarray(origin_xy, dtype=np.float64)[:2]
    n = float(np.linalg.norm(o))
    radial = o / n if n > 1e-12 else np.array([1.0, 0.0])
    tang = np.array([-radial[1], radial[0]])
    es, el = np.asarray(e_short, dtype=np.float64)[:2], np.asarray(e_long, dtype=np.float64)[:2]
    return {
        "dx_mm": float(d[0] * 1000.0),
        "dy_mm": float(d[1] * 1000.0),
        "radial_mm": float(d @ radial) * 1000.0,
        "tangential_mm": float(d @ tang) * 1000.0,
        "along_short_mm": float(d @ es) * 1000.0,
        "along_long_mm": float(d @ el) * 1000.0,
        "norm_mm": float(np.linalg.norm(d) * 1000.0),
    }


def _cam_to_base_xy(T: np.ndarray, position) -> Optional[np.ndarray]:
    if position is None:
        return None
    p = np.asarray(position, dtype=np.float64).reshape(-1)[:3]
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        return None
    b = T[:3, :3] @ p + T[:3, 3]
    return b[:2].copy()


def _executed(info: dict) -> bool:
    if info.get("dry_run"):
        return False
    out = info.get("outcome")
    if isinstance(out, dict) and "contact" in out:
        return True
    ex = info.get("execution") or {}
    if isinstance(ex, dict) and ("contact" in ex or "T_grasp" in ex):
        return True
    return any(isinstance(e, dict) and e.get("kind") == "execute_result"
               for e in info.get("events") or [])


def _selected_cand(info: dict) -> Optional[dict]:
    chosen = info.get("chosen") if isinstance(info.get("chosen"), dict) else {}
    idx = info.get("chosen_index")
    if idx is None:
        idx = chosen.get("index")
    for c in info.get("candidates") or []:
        if c.get("index") == idx:
            return c
    return None


def _variant_key(info: dict, cand: Optional[dict]) -> Optional[str]:
    chosen = info.get("chosen") if isinstance(info.get("chosen"), dict) else {}
    if chosen.get("variant_key"):
        return str(chosen["variant_key"])
    if cand and cand.get("variant_key"):
        return str(cand["variant_key"])
    if not cand:
        return None
    name = str(cand.get("name") or "?")
    ss, sl = int(cand.get("sign_short", 1)), int(cand.get("sign_long", 1))
    j = cand.get("jaw_sign")
    if j is None:
        j = (cand.get("pose") or {}).get("jaw_sign")
    if j is None:
        return f"{name}|s{ss:+d}{sl:+d}|jA"
    return f"{name}|s{ss:+d}{sl:+d}|j{int(j):+d}"


def _contact(info: dict):
    out = info.get("outcome")
    if isinstance(out, dict) and "contact" in out:
        return out.get("contact")
    ex = info.get("execution") or {}
    if isinstance(ex, dict) and "contact" in ex:
        return ex.get("contact")
    for e in reversed(info.get("events") or []):
        if isinstance(e, dict) and e.get("kind") == "execute_result" and "contact" in e:
            return e.get("contact")
    return None


def _session_templates(info: dict, fallback: list) -> list:
    raw = info.get("templates")
    if not raw:
        return fallback
    return ikc.load_templates({"templates": raw})


def _measure(g, depth, K, T, gcfg, center_source="top_surface"):
    return ikc.measure_block_frame(
        g, depth, K, T,
        erode_px=int(gcfg.get("mask_erode_px", 3)),
        band_m=float(gcfg.get("top_band_m", 0.008)),
        min_points=int(gcfg.get("min_cloud_points", 30)),
        center_source=center_source,
    )


def _one_dir(kind: str, d: Path, gcfg, depth_q: float, templates) -> dict[str, Any]:
    rec: dict[str, Any] = {"kind": kind, "dir": d.name, "path": str(d.relative_to(PROJECT_ROOT))}
    try:
        info, g, depth = load_log(d)
    except Exception as exc:
        rec.update(replayable=False, missing=[f"load_log: {exc}"])
        return rec
    rec["class_name"] = info.get("class_name")
    gaps = perception_gaps(d, info, g, depth)
    rec["missing"] = gaps
    if gaps:
        rec["replayable"] = False
        return rec
    T = np.asarray(info["T_cam2base"], dtype=np.float64)
    K = np.asarray(info["K"])
    frame = _measure(g, depth, K, T, gcfg, "top_surface")
    if frame is None:
        rec.update(replayable=False, missing=gaps + ["measure_block_frame returned None"])
        return rec
    rec["replayable"] = True
    c_top = _xy(frame["center_xy"])
    best = ordinary_best(depth, g.mask, K, depth_q,
                         class_name=str(info.get("class_name") or "object"),
                         conf=float(info.get("conf") or 1.0))
    pos_src = "estimate_grasps"
    pos = None if best is None else best.position
    if pos is None:
        pos = g.position
        pos_src = "stored position_cam_m" if pos is not None else None
    c_ord = _cam_to_base_xy(T, pos)
    stored_xy = _cam_to_base_xy(T, g.position)
    if c_ord is None:
        rec.update(replayable=False, missing=gaps + ["ordinary centre unavailable"])
        rec["block"] = {
            "c_top_xy_m": c_top.tolist(),
            "top_rect_m": frame.get("top_rect_m"),
            "z_top": frame.get("z_top"),
            "short_az_deg": frame.get("short_az_deg"),
        }
        return rec
    delta = c_top - c_ord
    split = _split_xy(delta, c_top, frame["e_short"], frame["e_long"])
    rec["block"] = {
        "c_top_xy_m": c_top.tolist(),
        "c_ord_xy_m": c_ord.tolist(),
        "c_ord_source": pos_src,
        "top_rect_m": frame.get("top_rect_m"),
        "z_top": frame.get("z_top"),
        "short_az_deg": frame.get("short_az_deg"),
        "axis_source": frame.get("axis_source"),
        "center_source": frame.get("center_source"),
    }
    rec["c_top_minus_c_ord_mm"] = split
    if stored_xy is not None:
        rec["recompute_vs_stored_ord_mm"] = float(np.linalg.norm(c_ord - stored_xy) * 1000.0)
    rec["executed"] = bool(kind == "ik" and _executed(info))
    if rec["executed"]:
        rec["execution"] = _execution(info, gcfg, frame, c_top, c_ord, templates, T)
    return rec


def _execution(info, gcfg, frame, c_top, c_ord, fallback_tpls, T_c2b) -> dict[str, Any]:
    cand = _selected_cand(info)
    vk = _variant_key(info, cand)
    contact = _contact(info)
    out: dict[str, Any] = {
        "variant_key": vk,
        "contact": contact,
        "contact_is_not_success": True,
        "name": None if cand is None else cand.get("name"),
        "T_grasp_source": None,
    }
    tpls = _session_templates(info, fallback_tpls)
    table_z = float(gcfg.get("table_z_m", 0.0))
    T_he = info.get("T_hand_eye")
    planner, pp, _ = build_planner(
        np.eye(4) if T_he is None else np.asarray(T_he),
        gcfg, gcfg.get("ik_candidates") or {}, lambda x, y: table_z)
    source = ikc.TemplateSweepSource(
        tpls, table_z_fn=planner.table_z_fn, finger=planner.finger,
        clearance_m=planner.lim.finger_clearance_m, max_raise_m=pp.max_raise_m)
    gc = ikc.candidate_by_key(source, frame, vk) if vk else None
    T_g = None if gc is None or gc.T_grasp is None else np.asarray(gc.T_grasp, dtype=np.float64)
    if T_g is not None:
        out["T_grasp_source"] = "candidate_by_key"
        heading = float(gc.template.heading_offset_deg)
        off_s = float(gc.template.offset_short_m) * float(gc.sign_short)
        off_l = float(gc.template.offset_long_m) * float(gc.sign_long)
        # Heading rotates approach, not TCP xy. Confirm by composing heading=0.
        from dataclasses import asdict
        raw = asdict(gc.template)
        raw.pop("sweep", None)
        raw["heading_offset_deg"] = 0.0
        T0, _ = ikc.compose_grasp_pose(
            ikc.IKTemplate.from_dict(raw), frame,
            sign_short=gc.sign_short, sign_long=gc.sign_long, jaw_sign=gc.jaw_sign,
            table_z_fn=planner.table_z_fn, finger=planner.finger,
            clearance_m=planner.lim.finger_clearance_m, max_raise_m=pp.max_raise_m)
        heading_xy = (T_g[:2, 3] - T0[:2, 3]) if T0 is not None else np.zeros(2)
    else:
        stored = (info.get("execution") or {}).get("T_grasp")
        if stored is None and cand is not None:
            stored = cand.get("T_grasp")
        if stored is None:
            out["reason"] = f"candidate_by_key missed {vk!r} and no stored T_grasp"
            return out
        T_g = np.asarray(stored, dtype=np.float64)
        out["T_grasp_source"] = "stored"
        heading = float((cand or {}).get("heading_offset_deg") or 0.0)
        tpl = next((t for t in tpls if t.name == (cand or {}).get("name")), None)
        ss = float((cand or {}).get("sign_short", 1.0))
        sl = float((cand or {}).get("sign_long", 1.0))
        off_s = (0.0 if tpl is None else float(tpl.offset_short_m) * ss)
        off_l = (0.0 if tpl is None else float(tpl.offset_long_m) * sl)
        heading_xy = np.zeros(2)
    tcp = T_g[:2, 3]
    es, el = np.asarray(frame["e_short"]), np.asarray(frame["e_long"])
    tcp_vs_ord = _split_xy(tcp - c_ord, c_top, es, el)
    centre = _split_xy(c_top - c_ord, c_top, es, el)
    templ = _split_xy(off_s * es[:2] + off_l * el[:2], c_top, es, el)
    head = _split_xy(heading_xy, c_top, es, el)
    resid = np.array([
        tcp_vs_ord["along_short_mm"] - centre["along_short_mm"] - templ["along_short_mm"] - head["along_short_mm"],
        tcp_vs_ord["along_long_mm"] - centre["along_long_mm"] - templ["along_long_mm"] - head["along_long_mm"],
    ])
    out.update(
        heading_offset_deg=heading,
        tcp_xy_m=tcp.tolist(),
        tcp_minus_c_ord_mm=tcp_vs_ord,
        from_center_diff_mm=centre,
        from_template_offset_mm=templ,
        from_heading_mm=head,
        residual_short_long_mm=resid.tolist(),
        template_offset_signed_m={"short": off_s, "long": off_l},
    )
    return out


def _stats(vals: list[float]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"mean": float("nan"), "rms": float("nan"), "max_abs": float("nan")}
    return {
        "mean": float(np.mean(a)),
        "rms": float(np.sqrt(np.mean(a ** 2))),
        "max_abs": float(np.max(np.abs(a))),
    }


def _conclusion(samples: list[dict], executed: list[dict]) -> str:
    diffs = [s["c_top_minus_c_ord_mm"] for s in samples if s.get("c_top_minus_c_ord_mm")]
    if not diffs:
        return "No replayable centres; cannot compare."
    nrms = np.array([d["norm_mm"] for d in diffs])
    rms, mx = float(np.sqrt(np.mean(nrms ** 2))), float(np.max(nrms))
    over = int(np.sum(nrms > OVER_MM))
    short = np.array([d["along_short_mm"] for d in diffs])
    # A 25-37 mm short face misses if the TCP is off by more than ~half that.
    lines = [
        f"c_top − c_ord: n={len(diffs)}  RMS {rms:.1f} mm  max {mx:.1f} mm  "
        f">{OVER_MM:.0f} mm on {over}/{len(diffs)}.",
        f"Along the block short axis the mean shift is {float(np.mean(short)):+.1f} mm "
        f"(RMS {float(np.sqrt(np.mean(short**2))):.1f} mm).",
    ]
    if executed:
        tcp_n = [e["execution"]["tcp_minus_c_ord_mm"]["norm_mm"]
                 for e in executed if e.get("execution", {}).get("tcp_minus_c_ord_mm")]
        contacts = [e["execution"].get("contact") for e in executed if e.get("execution")]
        n_true = sum(1 for c in contacts if c is True)
        n_false = sum(1 for c in contacts if c is False)
        if tcp_n:
            lines.append(
                f"{len(executed)} executed --IK records (contact true={n_true} false={n_false}; "
                f"contact is NOT a grasp-success label). TCP vs c_ord RMS "
                f"{float(np.sqrt(np.mean(np.square(tcp_n)))):.1f} mm.")
        # How much of TCP−c_ord is the centre choice vs the baked-in template offset.
        if all(e.get("execution", {}).get("from_center_diff_mm") for e in executed):
            c_rms = float(np.sqrt(np.mean([
                e["execution"]["from_center_diff_mm"]["norm_mm"] ** 2 for e in executed])))
            t_rms = float(np.sqrt(np.mean([
                e["execution"]["from_template_offset_mm"]["norm_mm"] ** 2 for e in executed])))
            h_rms = float(np.sqrt(np.mean([
                e["execution"]["from_heading_mm"]["norm_mm"] ** 2 for e in executed])))
            lines.append(
                f"Of TCP − c_ord, centre-diff RMS {c_rms:.1f} mm, template-offset RMS {t_rms:.1f} mm, "
                f"heading-scan xy RMS {h_rms:.1f} mm (heading rotates approach, it does not move TCP xy).")
    if rms >= 5.0:
        lines.append(
            "The two centres already differ by several millimetres to more than a centimetre, "
            "on a block whose short face is ~25–37 mm. That is large enough to put the jaw off "
            "the block even before the template offset is added, so the centre choice can explain "
            "empty grasps. It does not prove every miss is this; contact:true still includes empty grabs.")
    else:
        lines.append(
            "The two centres are close (RMS < 5 mm). Centre choice alone is unlikely to be the "
            "whole empty-grasp story; look at the template offset and heading of the executed variant.")
    return " ".join(lines)


def main() -> int:
    gcfg = (CFG.get("grasp_pipeline") or {}).get("grasp") or {}
    depth_q = float(gcfg.get("depth_quantile", 0.5))
    templates = ikc.load_templates(gcfg.get("ik_candidates") or {})

    missing: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    skipped_stop: list[dict[str, Any]] = []

    ik_dirs = sorted(p.parent for p in IK_ROOT.glob("*/info.json"))
    stop_dirs = sorted(p.parent for p in STOP_ROOT.glob("*/info.json"))
    for d in ik_dirs:
        rec = _one_dir("ik", d, gcfg, depth_q, templates)
        (samples if rec.get("replayable") else missing).append(rec)
    n_taught = 0
    for d in stop_dirs:
        try:
            info = json.loads((d / "info.json").read_text())
        except Exception as exc:
            skipped_stop.append({"dir": d.name, "reason": f"info.json: {exc}"})
            continue
        teach = info.get("teach") if isinstance(info.get("teach"), dict) else None
        if not teach or "T_taught" not in teach:
            skipped_stop.append({"dir": d.name, "reason": "no teach.T_taught"})
            continue
        n_taught += 1
        rec = _one_dir("stop", d, gcfg, depth_q, templates)
        (samples if rec.get("replayable") else missing).append(rec)

    diffs = [s["c_top_minus_c_ord_mm"] for s in samples if s.get("c_top_minus_c_ord_mm")]
    over = [s["dir"] for s, d in
            ((s, s.get("c_top_minus_c_ord_mm") or {}) for s in samples)
            if d.get("norm_mm", 0) > OVER_MM]
    summary = {
        "n_replayable": len(samples),
        "n_missing": len(missing),
        "dx_mm": _stats([d["dx_mm"] for d in diffs]),
        "dy_mm": _stats([d["dy_mm"] for d in diffs]),
        "radial_mm": _stats([d["radial_mm"] for d in diffs]),
        "tangential_mm": _stats([d["tangential_mm"] for d in diffs]),
        "along_short_mm": _stats([d["along_short_mm"] for d in diffs]),
        "along_long_mm": _stats([d["along_long_mm"] for d in diffs]),
        "norm_mm": _stats([d["norm_mm"] for d in diffs]),
        "over_10mm": over,
    }
    executed = [s for s in samples if s.get("executed")]
    coverage = {
        "ik_dirs": len(ik_dirs),
        "ik_replayable": sum(1 for s in samples if s["kind"] == "ik"),
        "stop_dirs": len(stop_dirs),
        "stop_with_T_taught": n_taught,
        "stop_taught_replayable": sum(1 for s in samples if s["kind"] == "stop"),
        "stop_without_T_taught": len(skipped_stop),
        "executed_ik": len(executed),
    }
    conclusion = _conclusion(samples, executed)
    payload = {
        "coverage": coverage,
        "missing": missing,
        "stop_without_T_taught": skipped_stop,
        "samples": samples,
        "summary": summary,
        "conclusion": conclusion,
        "note": "contact:true is a gripper-blocked flag, not a pick-up success label.",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(_native(payload), indent=2, ensure_ascii=False) + "\n")

    print(f"coverage  Log/ik {coverage['ik_replayable']}/{coverage['ik_dirs']} replayable   "
          f"Log/stop taught {coverage['stop_taught_replayable']}/{coverage['stop_with_T_taught']}  "
          f"stop without T_taught {coverage['stop_without_T_taught']}  "
          f"executed --IK {coverage['executed_ik']}")
    if missing:
        print("missing / not replayable:")
        for m in missing:
            print(f"  {m['kind']} {m['dir']}: {', '.join(m.get('missing') or ['?'])}")
    if skipped_stop:
        print("Log/stop without teach.T_taught (not in the compare set):")
        for s in skipped_stop:
            print(f"  {s['dir']}")
    print(f"\n{'kind':<5} {'dir':<44} {'dxy':>7} {'rad':>7} {'tan':>7} {'short':>7} {'long':>7} "
          f"{'rect mm':>11} {'z_top':>6} {'az':>6}")
    for s in samples:
        dlt = s.get("c_top_minus_c_ord_mm") or {}
        blk = s.get("block") or {}
        rect = blk.get("top_rect_m") or [0, 0]
        flag = " *" if dlt.get("norm_mm", 0) > OVER_MM else ""
        print(f"{s['kind']:<5} {s['dir']:<44} {dlt.get('norm_mm', float('nan')):7.1f} "
              f"{dlt.get('radial_mm', float('nan')):7.1f} {dlt.get('tangential_mm', float('nan')):7.1f} "
              f"{dlt.get('along_short_mm', float('nan')):7.1f} {dlt.get('along_long_mm', float('nan')):7.1f} "
              f"{rect[0]*1000:5.0f}x{rect[1]*1000:<4.0f} {float(blk.get('z_top') or 0)*1000:6.1f} "
              f"{float(blk.get('short_az_deg') or 0):6.1f}{flag}")
    print(f"\nc_top − c_ord (mm):  mean dx {summary['dx_mm']['mean']:+.1f}  dy {summary['dy_mm']['mean']:+.1f}  "
          f"radial {summary['radial_mm']['mean']:+.1f}  tan {summary['tangential_mm']['mean']:+.1f}  "
          f"short {summary['along_short_mm']['mean']:+.1f}  long {summary['along_long_mm']['mean']:+.1f}")
    print(f"                 RMS |dxy| {summary['norm_mm']['rms']:.1f}   max {summary['norm_mm']['max_abs']:.1f}   "
          f"> {OVER_MM:.0f} mm: {over or 'none'}")
    if executed:
        print("\nexecuted --IK  (contact:true is NOT success)")
        print(f"  {'dir':<44} {'variant':<32} {'tcp-ord':>7} {'centre':>7} {'templ':>7} {'head':>6} {'hdeg':>5} contact")
        for s in executed:
            ex = s.get("execution") or {}
            vk = str(ex.get("variant_key") or "")[:32]
            tcp = (ex.get("tcp_minus_c_ord_mm") or {}).get("norm_mm", float("nan"))
            ce = (ex.get("from_center_diff_mm") or {}).get("norm_mm", float("nan"))
            te = (ex.get("from_template_offset_mm") or {}).get("norm_mm", float("nan"))
            he = (ex.get("from_heading_mm") or {}).get("norm_mm", float("nan"))
            print(f"  {s['dir']:<44} {vk:<32} {tcp:7.1f} {ce:7.1f} {te:7.1f} {he:6.1f} "
                  f"{float(ex.get('heading_offset_deg') or 0):5.0f}  {ex.get('contact')}")
    print("\n" + conclusion)
    print(f"wrote {OUT_PATH.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
