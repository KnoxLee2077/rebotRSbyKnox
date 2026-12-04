#!/usr/bin/env python3
"""Generate the 3x3 placement / recovery episode plan for teleop collection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

DEVARM = Path(__file__).resolve().parents[2]
REPO_ROOT = DEVARM.parents[1]
DATASETS_ROOT = (REPO_ROOT.parent / "datasets") if REPO_ROOT.parent.is_dir() else (REPO_ROOT / "datasets")
if str(DEVARM) not in sys.path:
    sys.path.insert(0, str(DEVARM))

CELLS = [f"G{i}" for i in range(1, 10)]


def generate_plan(
    *,
    task_text: str = "grasp the wooden block",
    episode_scope: str = "handoff_grasp",
    holdout_cells: tuple[str, ...] = ("G5", "G9"),
    episodes_per_train_cell: int = 10,
    episodes_per_holdout_cell: int = 5,
    recovery_ratio: float = 0.15,
    seed: int = 20261203,
) -> dict:
    if episode_scope not in ("handoff_grasp", "full_pick_place"):
        raise ValueError("episode_scope must be handoff_grasp or full_pick_place")
    if not task_text.strip():
        raise ValueError("task_text must be non-empty")
    bad = [c for c in holdout_cells if c not in CELLS]
    if bad:
        raise ValueError(f"unknown holdout cells: {bad}")
    if len(set(holdout_cells)) != len(holdout_cells):
        raise ValueError("holdout cells must be unique")
    if not (1 <= episodes_per_train_cell <= 50) or not (1 <= episodes_per_holdout_cell <= 50):
        raise ValueError("episodes per cell must be in [1,50]")
    if not (0.0 <= recovery_ratio <= 0.5):
        raise ValueError("recovery_ratio must be in [0,0.5]")
    holdouts = set(holdout_cells)
    train_cells = [c for c in CELLS if c not in holdouts]
    episodes = []
    seq = 0
    total_train = len(train_cells) * int(episodes_per_train_cell)
    recovery_total = int(round(total_train * float(recovery_ratio)))
    # Deterministic spread over cells; for the canonical 7x10@15% plan this
    # gives exactly 10 recovery demos (four cells x2, three cells x1).
    base_rec = recovery_total // len(train_cells)
    extra_rec = recovery_total % len(train_cells)
    for ci, cell in enumerate(train_cells):
        n = int(episodes_per_train_cell)
        n_recovery = min(n, base_rec + (1 if ci < extra_rec else 0))
        start = (n - n_recovery) // 2
        recovery_ids = set(range(start, start + n_recovery))
        for k in range(n):
            seq += 1
            rec = k in recovery_ids
            episodes.append({
                "episode_seq": seq,
                "plan_id": f"teleop_{seq:03d}",
                "placement_slot": cell,
                "split_tag": "train",
                "episode_scope": episode_scope,
                "task_text": task_text,
                "is_recovery_demo": bool(rec),
                "recording_started_from_offset": bool(rec),
                "operator_note": (
                    "预备阶段先手动偏左 2 cm；按 S 后只录纠正→闭爪段"
                    if rec else "对齐后按 S，录完整 handoff_grasp 闭爪段"
                ),
            })
    for cell in sorted(holdouts):
        for k in range(int(episodes_per_holdout_cell)):
            seq += 1
            episodes.append({
                "episode_seq": seq,
                "plan_id": f"teleop_{seq:03d}",
                "placement_slot": cell,
                "split_tag": "val_holdout",
                "episode_scope": episode_scope,
                "task_text": task_text,
                "is_recovery_demo": False,
                "recording_started_from_offset": False,
                "operator_note": "留出评估格；严禁用于 train 导出",
            })
    counts = {
        "train": sum(1 for e in episodes if e["split_tag"] == "train"),
        "val_holdout": sum(1 for e in episodes if e["split_tag"] == "val_holdout"),
        "total": len(episodes),
        "recovery": sum(1 for e in episodes if e["is_recovery_demo"]),
    }
    return {
        "schema_version": 1,
        "seed": int(seed),
        "task_text": task_text,
        "episode_scope": episode_scope,
        "grid": CELLS,
        "holdout_cells": sorted(holdouts),
        "episodes_per_train_cell": int(episodes_per_train_cell),
        "episodes_per_holdout_cell": int(episodes_per_holdout_cell),
        "recovery_ratio": float(recovery_ratio),
        "recording_policy": "ALIGNING 不录制；纠偏样本故意偏离段严禁录制，仅 ACTIVE 纠正段入数据集",
        "episodes": episodes,
        "counts": counts,
    }


def markdown_table(plan: dict) -> str:
    lines = ["| seq | slot | split | recovery | note |", "|---:|:---:|:---:|:---:|---|"]
    for e in plan["episodes"]:
        lines.append(f"| {e['episode_seq']} | {e['placement_slot']} | {e['split_tag']} | {'yes' if e['is_recovery_demo'] else 'no'} | {e['operator_note']} |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(DATASETS_ROOT / "teleop_plans" / "plan_80.json"))
    p.add_argument("--markdown-out", default=None)
    p.add_argument("--task-text", default="grasp the wooden block")
    p.add_argument("--episode-scope", choices=("handoff_grasp", "full_pick_place"), default="handoff_grasp")
    p.add_argument("--holdout-cells", default="G5,G9")
    p.add_argument("--episodes-per-train-cell", type=int, default=10)
    p.add_argument("--episodes-per-holdout-cell", type=int, default=5)
    p.add_argument("--recovery-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    holdouts = tuple(v.strip() for v in args.holdout_cells.split(",") if v.strip())
    plan = generate_plan(
        task_text=args.task_text, episode_scope=args.episode_scope,
        holdout_cells=holdouts,
        episodes_per_train_cell=args.episodes_per_train_cell,
        episodes_per_holdout_cell=args.episodes_per_holdout_cell,
        recovery_ratio=args.recovery_ratio, seed=args.seed,
    )
    if args.selftest:
        assert plan["counts"] == {"train": 70, "val_holdout": 10, "total": 80, "recovery": 10}
        assert not any(e["split_tag"] == "train" and e["placement_slot"] in plan["holdout_cells"] for e in plan["episodes"])
        assert all(e["recording_started_from_offset"] for e in plan["episodes"] if e["is_recovery_demo"])
        print("PLACEMENT_PLAN_SELFTEST_OK")
        return 0
    out = Path(args.out)
    if not out.is_absolute():
        out = DEVARM / out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    mdout = Path(args.markdown_out) if args.markdown_out else out.with_suffix(".md")
    if not mdout.is_absolute():
        mdout = DEVARM / mdout
    mdout.write_text(markdown_table(plan), encoding="utf-8")
    print(f"WROTE {out} total={plan['counts']['total']} train={plan['counts']['train']} val_holdout={plan['counts']['val_holdout']}")
    print(f"WROTE {mdout}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
