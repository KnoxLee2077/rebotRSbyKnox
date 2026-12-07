#!/usr/bin/env python3
"""Table III Ablation Suite runner across OOD Insertion and Relocation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from papers.vla_pick_insert.configs.loader import load_paper_config  # noqa: E402
from papers.vla_pick_insert.runners._sim_harness import run_dry_episode, write_jsonl  # noqa: E402

VARIANTS = (
    "wo_stage1_shield",
    "wo_stage2_rim_gate",
    "home_reset_no_partial",
    "wo_temporal_ensemble",
    "ours_full",
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--dry-run-sim", action="store_true")
    ap.add_argument("--out-dir", default="/mnt/rebot/rebotRS/Log/paper_vla_pick_insert/ablation")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.dry_run_sim:
        print("FATAL: live ablation hardware mode requires P3 hardware bringup; pass --dry-run-sim for offline synthetic verification.", file=sys.stderr)
        return 2
    cfg = load_paper_config("task1_pen_grid.yaml")
    grid = cfg["task"]["workspace_grid"]
    ood_cells = list(grid["ood_cells"])
    cells = grid["cells"]
    out_dir = Path(args.out_dir)

    for variant in args.variants:
        rows = []
        idx = 0
        for cid in ood_cells:
            for t in range(int(args.trials)):
                rows.append(
                    run_dry_episode(
                        method_name=variant,
                        task_name="ablation",
                        split="ood",
                        cell_id=cid,
                        trial_idx=t,
                        prompt="pick up the red pen and insert it into the pen holder",
                        rim_xy=tuple(cells[cid]),
                        seed=int(args.seed) + idx,
                        relocation=False,
                    )
                )
                idx += 1
        for t in range(int(args.trials)):
            cid = grid["seen_cells"][t % len(grid["seen_cells"])]
            rows.append(
                run_dry_episode(
                    method_name=variant,
                    task_name="ablation",
                    split="relocation",
                    cell_id=cid,
                    trial_idx=t,
                    prompt="pick up the blue pen and insert it into the pen holder",
                    rim_xy=tuple(cells[cid]),
                    seed=int(args.seed) + idx,
                    relocation=True,
                )
            )
            idx += 1
        write_jsonl(rows, out_dir / f"ablation_{variant}.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
