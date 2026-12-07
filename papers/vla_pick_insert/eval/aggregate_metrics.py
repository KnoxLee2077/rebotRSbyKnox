#!/usr/bin/env python3
"""Offline metrics aggregator reusing scripts.analysis.smolvla_ablation_report."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Optional

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
_DEVARM = _REPO / "reference" / "reBot-DevArm-Grasp"
for _p in (str(_REPO), str(_DEVARM)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.analysis.smolvla_ablation_report import (  # noqa: E402
    effective_success,
    exact_mcnemar,
    load_records,
    safety_veto,
    wilson_ci,
)


def collect_trial_records(trials_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(trials_dir)
    if not root.exists():
        raise FileNotFoundError(f"trials_dir does not exist: {root}")
    if root.is_file():
        return load_records(root)
    rows: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.jsonl")) + sorted(root.rglob("*.csv")):
        rows.extend(load_records(p))
    return rows


def _paired_mcnemar_vs_ref(
    cand_rows: list[dict[str, Any]],
    ref_rows: list[dict[str, Any]],
) -> Optional[float]:
    if not ref_rows:
        return None
    rmap = {(str(r.get("cell_id")), int(r.get("trial_idx", 0))): effective_success(r) for r in ref_rows}
    cmap = {(str(r.get("cell_id")), int(r.get("trial_idx", 0))): effective_success(r) for r in cand_rows}
    keys = sorted(set(rmap) & set(cmap))
    if not keys:
        return None
    b10 = sum(1 for k in keys if rmap[k] and not cmap[k])
    b01 = sum(1 for k in keys if not rmap[k] and cmap[k])
    return float(exact_mcnemar(b10, b01))


def aggregate_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        task = str(r.get("task") or "unknown")
        method = str(r.get("method") or "unknown")
        split = str(r.get("split") or "eval")
        grouped[(task, method, split)].append(r)

    ref_by_ts: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (task, method, split), grp in grouped.items():
        if method == "ours_full":
            ref_by_ts[(task, split)] = grp

    any_synthetic = any(bool(r.get("synthetic", False)) for r in rows)
    entries: list[dict[str, Any]] = []
    for (task, method, split) in sorted(grouped):
        grp = grouped[(task, method, split)]
        n = len(grp)
        eff_ok = [effective_success(r) for r in grp]
        raw_ok = [bool(r.get("success", False)) for r in grp]
        colls = [
            int(r.get("collision_count") or 0) > 0
            or bool(r.get("table_collision", False))
            or bool(r.get("rim_collision", False))
            for r in grp
        ]
        veto_fails = [not safety_veto(r)[0] for r in grp]
        errs = [
            float(r["lateral_err_mm"])
            for r in grp
            if r.get("lateral_err_mm") is not None and math.isfinite(float(r["lateral_err_mm"]))
        ]
        cycles = [
            float(r["cycle_time_s"])
            for r in grp
            if r.get("cycle_time_s") is not None and math.isfinite(float(r["cycle_time_s"]))
        ]
        recs = [
            float(r["recovery_time_s"])
            for r in grp
            if r.get("recovery_time_s") is not None and math.isfinite(float(r["recovery_time_s"])) and float(r["recovery_time_s"]) > 0.0
        ]
        intercepts = [
            float(r["shield_intercept_rate"])
            for r in grp
            if r.get("shield_intercept_rate") is not None and math.isfinite(float(r["shield_intercept_rate"]))
        ]
        nsucc = sum(eff_ok)
        lo, hi = wilson_ci(nsucc, n)
        p_vs_ours = None if method == "ours_full" else _paired_mcnemar_vs_ref(grp, ref_by_ts.get((task, split), []))
        entries.append({
            "task": task,
            "method": method,
            "split": split,
            "n": n,
            "sr_pct": (100.0 * nsucc / n) if n else math.nan,
            "raw_sr_pct": (100.0 * sum(raw_ok) / n) if n else math.nan,
            "cr_pct": (100.0 * sum(colls) / n) if n else math.nan,
            "safety_veto_pct": (100.0 * sum(veto_fails) / n) if n else math.nan,
            "e_xy_mean_mm": (float(np.mean(errs)) if errs else None),
            "e_xy_p95_mm": (float(np.percentile(errs, 95)) if errs else None),
            "cycle_time_mean_s": (float(np.mean(cycles)) if cycles else None),
            "recovery_time_mean_s": (float(np.mean(recs)) if recs else None),
            "shield_intercept_rate_pct": (100.0 * float(np.mean(intercepts)) if intercepts else 0.0),
            "wilson95_pct": [100.0 * lo, 100.0 * hi] if math.isfinite(lo) else [None, None],
            "mcnemar_p_vs_ours": p_vs_ours,
            "any_synthetic": any(bool(r.get("synthetic", False)) for r in grp),
        })

    # Task-level rollups (e.g., overall CR / mean cycle time across splits for Table III).
    by_tm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tm[(str(r.get("task") or "unknown"), str(r.get("method") or "unknown"))].append(r)
    rollups: dict[str, dict[str, Any]] = {}
    for (task, method), grp in sorted(by_tm.items()):
        n = len(grp)
        colls = [
            int(r.get("collision_count") or 0) > 0
            or bool(r.get("table_collision", False))
            or bool(r.get("rim_collision", False))
            for r in grp
        ]
        cycles = [
            float(r["cycle_time_s"])
            for r in grp
            if r.get("cycle_time_s") is not None and math.isfinite(float(r["cycle_time_s"]))
        ]
        rollups[f"{task}::{method}"] = {
            "task": task,
            "method": method,
            "n": n,
            "cr_pct": (100.0 * sum(colls) / n) if n else None,
            "cycle_time_mean_s": (float(np.mean(cycles)) if cycles else None),
        }

    return {
        "schema_version": "vla_pick_insert.eval.v1",
        "total_records": len(rows),
        "any_synthetic": any_synthetic,
        "groups": entries,
        "rollups": rollups,
    }


def write_summary(trials_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    rows = collect_trial_records(trials_dir)
    summary = aggregate_records(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = [
        "task", "method", "split", "n", "sr_pct", "raw_sr_pct", "cr_pct",
        "e_xy_mean_mm", "e_xy_p95_mm", "cycle_time_mean_s", "recovery_time_mean_s",
        "shield_intercept_rate_pct", "mcnemar_p_vs_ours", "any_synthetic",
    ]
    with (out / "results_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for g in summary["groups"]:
            w.writerow({k: g.get(k) for k in fields})
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    summary = write_summary(args.trials_dir, args.out_dir)
    print(json.dumps({"ok": True, "total_records": summary["total_records"], "any_synthetic": summary["any_synthetic"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
