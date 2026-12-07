#!/usr/bin/env python3
"""Export IEEE booktabs LaTeX table bodies (Tables I-III) from results_summary.json.

Fail-closed: refuses to emit tables if ``any_synthetic`` is true unless
``--allow-synthetic`` is explicitly passed (and marks such outputs with a
``% SYNTHETIC_DRY_RUN — DO NOT SUBMIT`` banner).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Optional


def _fmt(val: Optional[float], decimals: int = 1, *, bold: bool = False) -> str:
    if val is None or not math.isfinite(float(val)):
        return r"\tbd{--}"
    txt = f"{float(val):.{decimals}f}"
    return rf"\textbf{{{txt}}}" if bold else txt


def _lookup(summary: dict[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for g in summary.get("groups", []):
        out[(str(g["task"]), str(g["method"]), str(g["split"]))] = g
    return out


def render_tab1(summary: dict[str, Any], *, banner: str = "") -> str:
    idx = _lookup(summary)
    rows_spec = [
        ("act", r"ACT \cite{zhao2023aloha}", False),
        ("vanilla_smolvla", r"Vanilla SmolVLA \cite{shukor2025smolvla}", False),
        ("smolvla_blind_rollback", r"SmolVLA + Blind Rollback \cite{lou2026safeloop}", False),
        ("ours_full", r"\textbf{Ours (Shielded + Partial Retreat)}", True),
    ]
    lines = [
        *([] if not banner else [banner]),
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l cc cc cc cc cc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Method}} & \multicolumn{2}{c}{\textbf{Seen (7 Cells)}} & \multicolumn{2}{c}{\textbf{Interp. (\#5)}} & \multicolumn{2}{c}{\textbf{Extrap. (\#9)}} & \multicolumn{2}{c}{\textbf{Multi-Color}} & \multicolumn{2}{c}{\textbf{Relocation ($10\text{--}20\text{ cm}$)}} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}",
        r" & SR (\%) $\uparrow$ & CR (\%) $\downarrow$ & SR (\%) $\uparrow$ & $e_{xy}$ (mm) $\downarrow$ & SR (\%) $\uparrow$ & $e_{xy}$ (mm) $\downarrow$ & SR (\%) $\uparrow$ & $\bar{T}$ (s) $\downarrow$ & SR (\%) $\uparrow$ & $\bar{T}_{\mathrm{rec}}$ (s) $\downarrow$ \\",
        r"\midrule",
    ]
    for mkey, label, is_bold in rows_spec:
        g_seen = idx.get(("task1_pen_grid", mkey, "seen"), {})
        g_interp = idx.get(("task1_pen_grid", mkey, "interp"), idx.get(("task1_pen_grid", mkey, "ood"), {}))
        g_extrap = idx.get(("task1_pen_grid", mkey, "extrap"), idx.get(("task1_pen_grid", mkey, "ood"), {}))
        g_mc = idx.get(("task1_pen_grid", mkey, "multi_color"), {})
        g_rel = idx.get(("task1_pen_grid", mkey, "relocation"), {})
        vals = [
            _fmt(g_seen.get("sr_pct"), 1, bold=is_bold),
            _fmt(g_seen.get("cr_pct"), 1, bold=is_bold),
            _fmt(g_interp.get("sr_pct"), 1, bold=is_bold),
            _fmt(g_interp.get("e_xy_mean_mm"), 1, bold=is_bold),
            _fmt(g_extrap.get("sr_pct"), 1, bold=is_bold),
            _fmt(g_extrap.get("e_xy_mean_mm"), 1, bold=is_bold),
            _fmt(g_mc.get("sr_pct"), 1, bold=is_bold),
            _fmt(g_mc.get("cycle_time_mean_s"), 1, bold=is_bold),
            _fmt(g_rel.get("sr_pct"), 1, bold=is_bold),
            _fmt(g_rel.get("recovery_time_mean_s"), 2, bold=is_bold),
        ]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}%"])
    return "\n".join(lines) + "\n"


def render_tab2(summary: dict[str, Any], *, banner: str = "") -> str:
    idx = _lookup(summary)
    rows_spec = [
        ("vanilla_smolvla", r"Vanilla SmolVLA", False),
        ("smolvla_blind_rollback", r"SmolVLA + Rollback", False),
        ("ours_full", r"\textbf{Ours (Full)}", True),
    ]
    clrs = ["clr_6mm", "clr_3mm", "clr_1.5mm", "clr_0.8mm"]
    lines = [
        *([] if not banner else [banner]),
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{\textbf{Method}} & \multicolumn{4}{c}{\textbf{Success Rate (\%) at Clearance $\Delta D$}} \\",
        r"\cmidrule(lr){2-5}",
        r" & $6.0\text{ mm}$ & $3.0\text{ mm}$ & $1.5\text{ mm}$ & $0.8\text{ mm}$ \\",
        r"\midrule",
    ]
    for mkey, label, is_bold in rows_spec:
        vals = [_fmt(idx.get(("task2_peg_ladder", mkey, c), {}).get("sr_pct"), 1, bold=is_bold) for c in clrs]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}%"])
    return "\n".join(lines) + "\n"


def render_tab3(summary: dict[str, Any], *, banner: str = "") -> str:
    idx = _lookup(summary)
    rollups = summary.get("rollups") or {}
    rows_spec = [
        ("wo_stage1_shield", r"w/o Stage-1 Floor Shield", False),
        ("wo_stage2_rim_gate", r"w/o Stage-2 Rim Gate", False),
        ("home_reset_no_partial", r"Home Reset (No Partial)", False),
        ("wo_temporal_ensemble", r"w/o Temporal Ensembling", False),
        ("ours_full", r"\textbf{Ours (Full System)}", True),
    ]
    lines = [
        *([] if not banner else [banner]),
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{OOD (\%)} & \textbf{Reloc. (\%)} & \textbf{CR (\%)} & $\bar{T}$ \textbf{(s)} \\",
        r"\midrule",
    ]
    for mkey, label, is_bold in rows_spec:
        g_ood = idx.get(("ablation", mkey, "ood"), {})
        g_rel = idx.get(("ablation", mkey, "relocation"), {})
        ru = rollups.get(f"ablation::{mkey}", {})
        vals = [
            _fmt(g_ood.get("sr_pct"), 1, bold=is_bold),
            _fmt(g_rel.get("sr_pct"), 1, bold=is_bold),
            _fmt(ru.get("cr_pct"), 1, bold=is_bold),
            _fmt(ru.get("cycle_time_mean_s"), 1, bold=is_bold),
        ]
        lines.append(f"{label} & " + " & ".join(vals) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}%"])
    return "\n".join(lines) + "\n"


def export_tables(summary_json: str | Path, out_dir: str | Path, *, allow_synthetic: bool = False) -> list[Path]:
    summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    is_syn = bool(summary.get("any_synthetic", False))
    if is_syn and not allow_synthetic:
        raise ValueError(
            "Refusing to export LaTeX tables from synthetic dry-run records; pass --allow-synthetic only for offline testing."
        )
    banner = "% SYNTHETIC_DRY_RUN — DO NOT SUBMIT" if is_syn else ""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, txt in (
        ("tab1_pen_insert.tex", render_tab1(summary, banner=banner)),
        ("tab2_peg_ladder.tex", render_tab2(summary, banner=banner)),
        ("tab3_ablation.tex", render_tab3(summary, banner=banner)),
    ):
        p = out / name
        p.write_text(txt, encoding="utf-8")
        written.append(p)
    return written


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--allow-synthetic", action="store_true")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        paths = export_tables(args.summary_json, args.out_dir, allow_synthetic=bool(args.allow_synthetic))
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, "files": [str(p) for p in paths]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
