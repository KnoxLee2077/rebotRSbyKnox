#!/usr/bin/env python3
"""Task 2 runner: Zero-Shot Chamfered Peg-in-Hole Clearance Ladder (Table II)."""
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

METHODS = ("vanilla_smolvla", "smolvla_blind_rollback", "ours_full")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clearances", nargs="+", type=float, default=None)
    ap.add_argument("--method", choices=(*METHODS, "all"), default="all")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--dry-run-sim", action="store_true")
    ap.add_argument("--out-dir", default="/mnt/rebot/rebotRS/Log/paper_vla_pick_insert/task2")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.dry_run_sim:
        print("FATAL: live Task 2 hardware mode requires P3 hardware bringup; pass --dry-run-sim for offline synthetic verification.", file=sys.stderr)
        return 2
    cfg = load_paper_config("task2_peg_ladder.yaml")
    tcfg = cfg["task"]
    clearances = [float(c) for c in (args.clearances or tcfg["clearances_mm"])]
    trials = int(args.trials if args.trials is not None else tcfg.get("trials_per_clearance", 10))
    xy = tuple(tcfg["fixture_xy_base_m"])
    prompt = str(tcfg["prompt"])
    methods = METHODS if args.method == "all" else (args.method,)
    out_dir = Path(args.out_dir)

    for m in methods:
        rows = []
        idx = 0
        for clr in clearances:
            for t in range(trials):
                rows.append(
                    run_dry_episode(
                        method_name=m,
                        task_name="task2_peg_ladder",
                        split=f"clr_{clr:g}mm",
                        cell_id=f"clr_{clr:g}mm",
                        trial_idx=t,
                        prompt=prompt,
                        rim_xy=(float(xy[0]), float(xy[1])),
                        seed=int(args.seed) + idx,
                        clearance_mm=float(clr),
                    )
                )
                idx += 1
        write_jsonl(rows, out_dir / f"task2_{m}.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
