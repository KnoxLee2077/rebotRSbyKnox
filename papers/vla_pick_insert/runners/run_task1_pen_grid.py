#!/usr/bin/env python3
"""Task 1 runner: Multi-Color Pen 6-DoF Pick-and-Insert (Table I)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Optional

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from papers.vla_pick_insert.configs.loader import load_paper_config  # noqa: E402
from papers.vla_pick_insert.runners._sim_harness import run_dry_episode, write_jsonl  # noqa: E402

METHODS = ("act", "vanilla_smolvla", "smolvla_blind_rollback", "ours_full")
SPLITS = ("seen", "interp", "extrap", "multi_color", "relocation")


def build_task1_schedule(task_cfg: dict[str, Any], *, split: str = "all", trials_per_cell: Optional[int] = None) -> list[dict[str, Any]]:
    grid = task_cfg["workspace_grid"]
    cells = grid["cells"]
    seen_cells = list(grid["seen_cells"])
    interp_cells = list(grid.get("interp_cells", grid["ood_cells"][:1]))
    extrap_cells = list(grid.get("extrap_cells", grid["ood_cells"][1:]))
    colors = list(task_cfg["prompts"]["colors"])
    tmpl = str(task_cfg["prompts"]["template"])
    tpc = int(trials_per_cell if trials_per_cell is not None else task_cfg.get("trials_per_cell", 5))
    if split == "all":
        chosen_splits = SPLITS
    elif split == "ood":
        chosen_splits = ("interp", "extrap")
    else:
        chosen_splits = (split,)
    schedule: list[dict[str, Any]] = []

    for sp in chosen_splits:
        if sp == "seen":
            for cid in seen_cells:
                for idx in range(tpc):
                    col = colors[idx % len(colors)]
                    schedule.append({"split": "seen", "cell_id": cid, "xy": tuple(cells[cid]), "trial_idx": idx, "prompt": tmpl.format(color=col), "relocation": False})
        elif sp == "interp":
            for cid in interp_cells:
                for idx in range(tpc):
                    col = colors[idx % len(colors)]
                    schedule.append({"split": "interp", "cell_id": cid, "xy": tuple(cells[cid]), "trial_idx": idx, "prompt": tmpl.format(color=col), "relocation": False})
        elif sp == "extrap":
            for cid in extrap_cells:
                for idx in range(tpc):
                    col = colors[idx % len(colors)]
                    schedule.append({"split": "extrap", "cell_id": cid, "xy": tuple(cells[cid]), "trial_idx": idx, "prompt": tmpl.format(color=col), "relocation": False})
        elif sp == "multi_color":
            n_mc = int(task_cfg["prompts"].get("multi_color_count", 20)) if trials_per_cell is None else max(1, tpc * 2)
            for idx in range(n_mc):
                cid = seen_cells[idx % len(seen_cells)]
                col = colors[idx % len(colors)]
                schedule.append({"split": "multi_color", "cell_id": cid, "xy": tuple(cells[cid]), "trial_idx": idx, "prompt": tmpl.format(color=col), "relocation": False})
        elif sp == "relocation":
            n_rel = int(task_cfg["relocation"].get("trial_count", 20)) if trials_per_cell is None else max(1, tpc * 2)
            for idx in range(n_rel):
                cid = seen_cells[idx % len(seen_cells)]
                col = colors[idx % len(colors)]
                schedule.append({"split": "relocation", "cell_id": cid, "xy": tuple(cells[cid]), "trial_idx": idx, "prompt": tmpl.format(color=col), "relocation": True})
    return schedule


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=(*SPLITS, "ood", "all"), default="all")
    ap.add_argument("--method", choices=(*METHODS, "all"), default="all")
    ap.add_argument("--trials-per-cell", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--dry-run-sim", action="store_true")
    ap.add_argument("--out-dir", default="/mnt/rebot/rebotRS/Log/paper_vla_pick_insert/task1")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.dry_run_sim:
        print("FATAL: live Task 1 hardware mode requires P3 hardware bringup; pass --dry-run-sim for offline synthetic verification.", file=sys.stderr)
        return 2
    cfg = load_paper_config("task1_pen_grid.yaml")
    schedule = build_task1_schedule(cfg["task"], split=args.split, trials_per_cell=args.trials_per_cell)
    methods = METHODS if args.method == "all" else (args.method,)
    out_dir = Path(args.out_dir)
    for m in methods:
        rows = [
            run_dry_episode(
                method_name=m,
                task_name="task1_pen_grid",
                split=item["split"],
                cell_id=item["cell_id"],
                trial_idx=item["trial_idx"],
                prompt=item["prompt"],
                rim_xy=item["xy"],
                seed=int(args.seed) + idx,
                relocation=bool(item["relocation"]),
            )
            for idx, item in enumerate(schedule)
        ]
        write_jsonl(rows, out_dir / f"task1_{m}.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
