#!/usr/bin/env python3
"""Publication-grade vector PDF figure generator for the IEEE manuscript."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


DEFAULT_LATENCY_MS = {
    "C++ RtLoopCore (500 Hz)": 0.88,
    "Stage-1 Whole-Chunk Shield": 1.60,
    "Stage-2 Tip + Huber Rim": 9.40,
    "Async SmolVLA (RTX 4060)": 77.86,
}


def plot_fov_retreat(out_path: Path, *, hfov_deg: float = 85.6, vfov_deg: float = 55.0) -> Path:
    z = np.linspace(0.10, 0.40, 200)
    w_cm = 2.0 * z * math.tan(math.radians(hfov_deg / 2.0)) * 100.0
    h_cm = 2.0 * z * math.tan(math.radians(vfov_deg / 2.0)) * 100.0
    area_cm2 = w_cm * h_cm

    fig, ax1 = plt.subplots(figsize=(3.5, 2.35), dpi=300)
    ax1.plot(z, area_cm2, color="#1f6f43", lw=1.8, label="Tabletop FOV Area ($\\mathrm{cm}^2$)")
    ax1.set_xlabel("Camera-to-Table Distance $z_C$ (m)", fontsize=8)
    ax1.set_ylabel("Visible Footprint Area ($\\mathrm{cm}^2$)", fontsize=8, color="#1f6f43")
    ax1.tick_params(axis="both", labelsize=7)
    ax1.tick_params(axis="y", labelcolor="#1f6f43")
    ax1.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)

    for zd, tag, col, dx, dy in (
        (0.14, "Pregrasp $z_C=0.14$ m\n(25.9$\\times$14.6 cm)", "#b02a37", 0.015, 180),
        (0.30, "Partial Retreat $d_{\\mathrm{obs}}=0.30$ m\n(55.5$\\times$31.2 cm, 4.6$\\times$ area)", "#1f6f43", -0.115, 220),
    ):
        a = 2.0 * zd * math.tan(math.radians(hfov_deg / 2.0)) * 100.0 * 2.0 * zd * math.tan(math.radians(vfov_deg / 2.0)) * 100.0
        ax1.scatter([zd], [a], color=col, s=26, zorder=5)
        ax1.annotate(
            tag, xy=(zd, a), xytext=(zd + dx, a + dy),
            fontsize=6.5, color=col,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.7},
        )

    fig.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def plot_latency_budget(out_path: Path, latency_ms: Optional[dict[str, float]] = None) -> Path:
    data = dict(latency_ms or DEFAULT_LATENCY_MS)
    labels = list(data.keys())[::-1]
    vals = [float(data[k]) for k in labels]
    colors = ["#e07a22", "#6f42c1", "#2463eb", "#1f8a4c"]

    fig, ax = plt.subplots(figsize=(3.5, 2.0), dpi=300)
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors[: len(labels)], height=0.55)
    ax.set_yticks(y, labels, fontsize=7)
    ax.set_xlabel("Measured / Verified Latency (ms)", fontsize=8)
    ax.set_xlim(0.0, max(vals) * 1.28)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35, linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{v:.2f} ms", va="center", fontsize=6.5)

    fig.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def plot_clearance_ladder(out_path: Path, summary: dict[str, Any]) -> Optional[Path]:
    groups = [g for g in summary.get("groups", []) if g.get("task") == "task2_peg_ladder"]
    if not groups:
        return None
    clrs = [("clr_6mm", 6.0), ("clr_3mm", 3.0), ("clr_1.5mm", 1.5), ("clr_0.8mm", 0.8)]
    fig, ax = plt.subplots(figsize=(3.5, 2.1), dpi=300)
    for m, lbl, col in (
        ("vanilla_smolvla", "Vanilla SmolVLA", "#b02a37"),
        ("smolvla_blind_rollback", "SmolVLA + Rollback", "#e07a22"),
        ("ours_full", "Ours (Full)", "#1f6f43"),
    ):
        xs, ys = [], []
        for sk, mm in clrs:
            match = [g for g in groups if g["method"] == m and g["split"] == sk]
            if match and match[0].get("sr_pct") is not None:
                xs.append(mm)
                ys.append(float(match[0]["sr_pct"]))
        if xs:
            ax.plot(xs, ys, marker="o", lw=1.6, label=lbl, color=col)
    ax.invert_xaxis()
    ax.set_xlabel("Diametric Clearance $\\Delta D$ (mm)", fontsize=8)
    ax.set_ylabel("Success Rate (%)", fontsize=8)
    ax.set_ylim(-5, 105)
    ax.tick_params(labelsize=7)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def generate_all_figures(
    out_dir: str | Path,
    *,
    summary_json: Optional[str | Path] = None,
    latency_json: Optional[str | Path] = None,
) -> list[Path]:
    out = Path(out_dir)
    lat = dict(DEFAULT_LATENCY_MS)
    if latency_json is not None:
        lat.update({str(k): float(v) for k, v in json.loads(Path(latency_json).read_text(encoding="utf-8")).items()})
    written = [
        plot_fov_retreat(out / "fig3_fov_retreat.pdf"),
        plot_latency_budget(out / "fig4_latency.pdf", latency_ms=lat),
    ]
    if summary_json is not None:
        summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
        p5 = plot_clearance_ladder(out / "fig5_clearance_ladder.pdf", summary)
        if p5 is not None:
            written.append(p5)
    return written


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--summary-json", default=None)
    ap.add_argument("--latency-json", default=None)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    files = generate_all_figures(args.out_dir, summary_json=args.summary_json, latency_json=args.latency_json)
    print(json.dumps({"ok": True, "files": [str(p) for p in files]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
