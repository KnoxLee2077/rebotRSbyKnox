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
RECOVERY_DIRS: tuple[tuple[str, str], ...] = (
    ("left", "偏左 2 cm"),
    ("right", "偏右 2 cm"),
    ("front", "偏前 2 cm"),
    ("back", "偏后 2 cm"),
)


def _make_episode(
    *,
    cell: str,
    split_tag: str,
    episode_scope: str,
    task_text: str,
    is_recovery_demo: bool,
    round_num: int,
    recovery_offset_dir: str | None = None,
    recovery_note: str = "",
) -> dict:
    if split_tag == "val_holdout":
        note = "留出评估格；严禁用于 train 导出"
    elif split_tag == "val_in_dist":
        note = "格内同分布留出评估；严禁用于 train 导出"
    elif is_recovery_demo:
        if episode_scope == "full_pick_place":
            note = f"预备阶段先手动{recovery_note}；按 Space/S 后只录纠正→抓取→放入容器段，松爪退离后立刻停录"
        else:
            note = f"预备阶段先手动{recovery_note}；按 S 后只录纠正→闭爪段"
    else:
        if episode_scope == "full_pick_place":
            note = "对齐后按 Space/S，录完整抓取→放入容器段，松爪退离后立刻按 Space/Y 停录"
        else:
            note = "对齐后按 S，录完整 handoff_grasp 闭爪段"
    return {
        "episode_seq": 0,
        "plan_id": "",
        "round": int(round_num),
        "placement_slot": cell,
        "split_tag": split_tag,
        "episode_scope": episode_scope,
        "task_text": task_text,
        "is_recovery_demo": bool(is_recovery_demo),
        "recording_started_from_offset": bool(is_recovery_demo),
        "recovery_offset_dir": recovery_offset_dir,
        "operator_note": note,
    }


def generate_plan(
    *,
    task_text: str = "grasp the wooden block",
    episode_scope: str = "handoff_grasp",
    holdout_cells: tuple[str, ...] = ("G5", "G9"),
    episodes_per_train_cell: int = 10,
    episodes_per_holdout_cell: int = 5,
    recovery_ratio: float = 0.15,
    seed: int = 20261203,
    in_dist_per_train_cell: int = 0,
    schedule_order: str = "cell_grouped",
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
    n_in_dist = int(in_dist_per_train_cell)
    if n_in_dist < 0 or n_in_dist >= int(episodes_per_train_cell):
        raise ValueError("in_dist_per_train_cell must be in [0, episodes_per_train_cell - 1]")
    if schedule_order not in ("cell_grouped", "two_round"):
        raise ValueError(f"schedule_order must be cell_grouped or two_round, got {schedule_order!r}")

    holdouts = set(holdout_cells)
    train_cells = [c for c in CELLS if c not in holdouts]
    total_train_pool = len(train_cells) * int(episodes_per_train_cell)
    recovery_total = int(round(total_train_pool * float(recovery_ratio)))
    # Deterministic spread over cells; for the canonical 7x10@15% plan this
    # gives exactly 10 recovery demos (three cells x2, four cells x1).
    base_rec = recovery_total // len(train_cells)
    extra_rec = recovery_total % len(train_cells)

    round1_eps: list[dict] = []
    round2_eps: list[dict] = []
    odd_rec_seen = 0

    for ci, cell in enumerate(train_cells):
        n = int(episodes_per_train_cell)
        n_recovery = min(n - n_in_dist, base_rec + (1 if ci < extra_rec else 0))
        if schedule_order == "cell_grouped":
            start = (n - n_in_dist - n_recovery) // 2
            rec_ids = set(range(start, start + n_recovery))
            for k in range(n - n_in_dist):
                round1_eps.append(_make_episode(
                    cell=cell, split_tag="train", episode_scope=episode_scope,
                    task_text=task_text, is_recovery_demo=(k in rec_ids), round_num=1,
                ))
            for _ in range(n_in_dist):
                round1_eps.append(_make_episode(
                    cell=cell, split_tag="val_in_dist", episode_scope=episode_scope,
                    task_text=task_text, is_recovery_demo=False, round_num=1,
                ))
        else:
            r1_total = (n + 1) // 2
            r2_total = n - r1_total
            r1_vid = min(n_in_dist, r1_total)
            r2_vid = n_in_dist - r1_vid
            if n_recovery % 2 == 1:
                r1_rec = n_recovery // 2 + (1 if odd_rec_seen % 2 == 0 else 0)
                odd_rec_seen += 1
            else:
                r1_rec = n_recovery // 2
            r1_rec = min(r1_rec, r1_total - r1_vid)
            r2_rec = min(n_recovery - r1_rec, r2_total - r2_vid)
            # If r2 lacked room, shift remainder back to r1 if room exists.
            if r1_rec + r2_rec < n_recovery:
                r1_rec = min(n_recovery - r2_rec, r1_total - r1_vid)

            r1_train_n = r1_total - r1_vid
            r1_start = (r1_train_n - r1_rec) // 2
            r1_rec_ids = set(range(r1_start, r1_start + r1_rec))
            for k in range(r1_train_n):
                round1_eps.append(_make_episode(
                    cell=cell, split_tag="train", episode_scope=episode_scope,
                    task_text=task_text, is_recovery_demo=(k in r1_rec_ids), round_num=1,
                ))
            for _ in range(r1_vid):
                round1_eps.append(_make_episode(
                    cell=cell, split_tag="val_in_dist", episode_scope=episode_scope,
                    task_text=task_text, is_recovery_demo=False, round_num=1,
                ))

            r2_train_n = r2_total - r2_vid
            r2_start = (r2_train_n - r2_rec) // 2
            r2_rec_ids = set(range(r2_start, r2_start + r2_rec))
            for k in range(r2_train_n):
                round2_eps.append(_make_episode(
                    cell=cell, split_tag="train", episode_scope=episode_scope,
                    task_text=task_text, is_recovery_demo=(k in r2_rec_ids), round_num=2,
                ))
            for _ in range(r2_vid):
                round2_eps.append(_make_episode(
                    cell=cell, split_tag="val_in_dist", episode_scope=episode_scope,
                    task_text=task_text, is_recovery_demo=False, round_num=2,
                ))

    for cell in sorted(holdouts):
        for _k in range(int(episodes_per_holdout_cell)):
            round1_eps.append(_make_episode(
                cell=cell, split_tag="val_holdout", episode_scope=episode_scope,
                task_text=task_text, is_recovery_demo=False, round_num=1,
            ))

    episodes = round1_eps + round2_eps
    rec_idx = 0
    for seq, ep in enumerate(episodes, start=1):
        ep["episode_seq"] = seq
        ep["plan_id"] = f"teleop_{seq:03d}"
        if ep["is_recovery_demo"]:
            dir_key, dir_note = RECOVERY_DIRS[rec_idx % len(RECOVERY_DIRS)]
            ep["recovery_offset_dir"] = dir_key
            if episode_scope == "full_pick_place":
                ep["operator_note"] = f"预备阶段先手动{dir_note}；按 Space/S 后只录纠正→抓取→放入容器段，松爪退离后立刻停录"
            else:
                ep["operator_note"] = f"预备阶段先手动{dir_note}；按 S 后只录纠正→闭爪段"
            rec_idx += 1

    counts: dict[str, int] = {
        "train": sum(1 for e in episodes if e["split_tag"] == "train"),
        "val_holdout": sum(1 for e in episodes if e["split_tag"] == "val_holdout"),
        "total": len(episodes),
        "recovery": sum(1 for e in episodes if e["is_recovery_demo"]),
    }
    if n_in_dist > 0:
        counts["val_in_dist"] = sum(1 for e in episodes if e["split_tag"] == "val_in_dist")

    return {
        "schema_version": 1,
        "seed": int(seed),
        "task_text": task_text,
        "episode_scope": episode_scope,
        "schedule_order": schedule_order,
        "in_dist_per_train_cell": n_in_dist,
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
    lines = [
        "| seq | round | slot | split | recovery | dir | note |",
        "|---:|:---:|:---:|:---:|:---:|:---:|---|",
    ]
    for e in plan["episodes"]:
        lines.append(
            f"| {e['episode_seq']} | {e.get('round', 1)} | {e['placement_slot']} | {e['split_tag']} | "
            f"{'yes' if e['is_recovery_demo'] else 'no'} | {e.get('recovery_offset_dir') or '-'} | {e['operator_note']} |"
        )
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
    p.add_argument("--in-dist-per-train-cell", type=int, default=0)
    p.add_argument("--schedule-order", choices=("cell_grouped", "two_round"), default="cell_grouped")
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
        in_dist_per_train_cell=args.in_dist_per_train_cell,
        schedule_order=args.schedule_order,
    )
    if args.selftest:
        assert plan["counts"] == {"train": 70, "val_holdout": 10, "total": 80, "recovery": 10}
        assert not any(e["split_tag"] == "train" and e["placement_slot"] in plan["holdout_cells"] for e in plan["episodes"])
        assert all(e["recording_started_from_offset"] for e in plan["episodes"] if e["is_recovery_demo"])
        assert {e["recovery_offset_dir"] for e in plan["episodes"] if e["is_recovery_demo"]} == {"left", "right", "front", "back"}

        tr = generate_plan(in_dist_per_train_cell=1, schedule_order="two_round")
        assert tr["counts"] == {"train": 63, "val_holdout": 10, "total": 80, "recovery": 10, "val_in_dist": 7}
        r1 = [e for e in tr["episodes"] if e["round"] == 1]
        r2 = [e for e in tr["episodes"] if e["round"] == 2]
        assert len(r1) == 45 and len(r2) == 35
        assert {e["placement_slot"] for e in r1} == set(CELLS)
        assert sum(1 for e in r1 if e["split_tag"] == "val_in_dist") == 7
        assert sum(1 for e in r1 if e["split_tag"] == "val_holdout") == 10
        assert sum(1 for e in r1 if e["is_recovery_demo"]) == 5
        assert {e["recovery_offset_dir"] for e in r1 if e["is_recovery_demo"]} == {"left", "right", "front", "back"}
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
    vid_n = plan["counts"].get("val_in_dist", 0)
    print(f"WROTE {out} total={plan['counts']['total']} train={plan['counts']['train']} val_in_dist={vid_n} val_holdout={plan['counts']['val_holdout']}")
    print(f"WROTE {mdout}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
