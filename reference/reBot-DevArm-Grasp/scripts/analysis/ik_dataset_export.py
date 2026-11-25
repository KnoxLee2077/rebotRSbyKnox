#!/usr/bin/env python3
"""Export Log/ik sessions to a per-candidate jsonl dataset (Task 8).

One row per selectable candidate (the unit a human can pick): block-frame
features, pose/IK/solve diagnostics, score terms, whether it was chosen,
and the session outcome. Compatible with pre-schema logs: fields that did
not exist are emitted as null and ``schema`` is null for those rows.

    python scripts/analysis/ik_dataset_export.py [--log-root Log/ik] [-o dataset.jsonl]

With no -o the rows print to stdout plus a per-template summary on stderr.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _pick(d: dict, *names: str) -> dict:
    return {k: d.get(k) for k in names}


def _block_features(info: dict) -> dict:
    bf = info.get("block_frame") or {}
    return _pick(bf, "center_xy", "z_top", "e_short", "e_long", "radial",
                 "axis_source", "ambiguous", "short_az_deg", "long_az_deg",
                 "top_rect_m", "n_top", "center_source",
                 "detector_short_az_deg", "cloud_short_az_deg")


def _outcome(info: dict) -> Optional[dict]:
    """Normalised outcome: schema'd logs carry record['outcome']; legacy
    logs are reconstructed from the events list where possible."""
    out = info.get("outcome")
    if isinstance(out, dict):
        tag = out.get("tracking_at_grasp") or {}
        return {
            "status": out.get("status"),
            "contact": out.get("contact"),
            "aborted_segment": out.get("aborted_segment"),
            "reason": out.get("reason"),
            "tracking_err_mm": tag.get("err_mm"),
            "tracking_err_deg": tag.get("err_deg"),
            "retry_of": out.get("retry_of", info.get("retry_of")),
        }
    ev = next((e for e in reversed(info.get("events", []))
               if isinstance(e, dict) and e.get("kind") == "execute_result"), None)
    ex = info.get("execution") or {}
    tag = ex.get("tracking_at_grasp") or {}
    if ev is None and not ex:
        return None
    return {
        "status": (ev or {}).get("status"),
        "contact": (ev or {}).get("contact"),
        "aborted_segment": (ev or {}).get("segment"),
        "reason": (ev or {}).get("reason"),
        "tracking_err_mm": tag.get("err_mm"),
        "tracking_err_deg": tag.get("err_deg"),
        "retry_of": info.get("retry_of"),
    }


def export_rows(log_root: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(log_root, "*", "info.json"))):
        try:
            info = json.load(open(path, encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[warn] {path}: {exc}", file=sys.stderr)
            continue
        session = os.path.basename(os.path.dirname(path))
        outcome = _outcome(info)
        chosen = info.get("chosen") or {}
        cidx = info.get("chosen_index")
        for c in info.get("candidates", []):
            is_sel = (c.get("index") == cidx) if cidx is not None else False
            rows.append({
                "schema": info.get("schema"),          # null on legacy logs
                "session": session,
                "class_name": info.get("class_name"),
                "dry_run": info.get("dry_run"),
                "retry_of": info.get("retry_of"),
                "block": _block_features(info),
                "candidate": {
                    "index": c.get("index"), "rank": c.get("rank"),
                    "name": c.get("name"), "label": c.get("label"),
                    "variant_key": c.get("variant_key"),
                    "group_key": c.get("group_key"),
                    "branch_key": c.get("branch_key"),
                    "sign_short": c.get("sign_short"),
                    "sign_long": c.get("sign_long"),
                    "jaw_sign": c.get("jaw_sign"),
                    "feasible": c.get("feasible"), "reason": c.get("reason"),
                    "score": c.get("score"), "score_terms": c.get("score_terms"),
                    "coarse_terms": c.get("coarse_terms"),
                    "ik_branches": c.get("ik_branches"),
                    "failed_variant": c.get("failed_variant"),
                    "q_grasp_deg": c.get("q_grasp_deg"),
                    "dq_branch_max_deg": c.get("dq_branch_max_deg"),
                    "grasp_margin_deg": c.get("grasp_margin_deg"),
                    "cost": c.get("cost"),
                    "T_grasp": c.get("T_grasp"),
                    "pose": _pick(c.get("pose") or {}, "raised_m",
                                  "finger_low_above_table_m", "table_z",
                                  "sign_short", "sign_long", "jaw_sign",
                                  "tool_z_hint_dot", "rejected"),
                    "pregrasp_offset_m": c.get("pregrasp_offset_m"),
                    "demo_raise_m": c.get("demo_raise_m"),
                    "variants": c.get("variants"),
                },
                "chosen": bool(is_sel),
                "chosen_via": ("record" if chosen else "index"),
                "outcome": outcome if is_sel else None,
            })
    return rows


def summary(rows: list[dict[str, Any]]) -> str:
    per: dict[str, list[int]] = {}
    for r in rows:
        if not r["chosen"] or r["outcome"] is None:
            continue
        key = r["candidate"]["name"]
        ok = 1 if r["outcome"].get("contact") else 0
        a = per.setdefault(key, [0, 0])
        a[0] += 1
        a[1] += ok
    lines = [f"{len(rows)} candidate rows"]
    for k, (n, ok) in sorted(per.items()):
        lines.append(f"  {k}: {n} executed, {ok} contact")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-root", default=os.path.join(ROOT, "Log", "ik"))
    ap.add_argument("-o", "--out", default=None, help="jsonl path (default: stdout)")
    args = ap.parse_args()
    rows = export_rows(args.log_root)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    print(summary(rows), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
