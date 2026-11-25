#!/usr/bin/env python3
"""Compute z tracking error statistics from ordinary (non-teach) grasp logs.

Usage:
    python scripts/analysis/z_track_stats.py [--log-dir Log/stop]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def compute_z_track_stats(log_dir: Path) -> dict[str, float]:
    infos = sorted(log_dir.glob("*/info.json"))
    z_errs: list[float] = []
    skipped_teach = 0
    skipped_no_tracking = 0

    for info_path in infos:
        try:
            with open(info_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            print(f"[WARN] 无法读取 {info_path}: {exc}", file=sys.stderr)
            continue

        if data.get("teach") or data.get("teach_history") or data.get("teach_aborts"):
            skipped_teach += 1
            continue

        tracking = data.get("tracking")
        if not tracking or "err_xyz_mm" not in tracking:
            skipped_no_tracking += 1
            continue

        err_z_mm = tracking["err_xyz_mm"][2]
        z_errs.append(float(err_z_mm))

    if not z_errs:
        raise RuntimeError(f"在 {log_dir} 中未找到有效的普通抓取 tracking.err_xyz_mm[2] 记录")

    arr = np.array(z_errs, dtype=np.float64)
    med = float(np.median(arr))
    p90 = float(np.percentile(arr, 90))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    return {
        "count": len(z_errs),
        "skipped_teach": skipped_teach,
        "skipped_no_tracking": skipped_no_tracking,
        "median_mm": med,
        "p90_mm": p90,
        "min_mm": min_val,
        "max_mm": max_val,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Z tracking error statistics for ordinary grasps")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=PROJECT_ROOT / "Log" / "stop",
        help="Path to stop logs directory",
    )
    args = parser.parse_args()

    stats = compute_z_track_stats(args.log_dir)
    print("=" * 60)
    print("Z Tracking Error Statistics (Ordinary grasps only, excluding teach)")
    print("=" * 60)
    print(f"Sample count:       {stats['count']} (skipped teach: {stats['skipped_teach']}, no-tracking: {stats['skipped_no_tracking']})")
    print(f"Median:             {stats['median_mm']:+.3f} mm")
    print(f"P90:                {stats['p90_mm']:+.3f} mm")
    print(f"Min (worst sag):    {stats['min_mm']:+.3f} mm")
    print(f"Max:                {stats['max_mm']:+.3f} mm")
    print("=" * 60)
    recommended_tol_m = round(abs(min(stats['min_mm'], 0.0)) / 1000.0, 3)
    if recommended_tol_m < 0.005:
        recommended_tol_m = 0.005
    print(f"Recommended z_track_tol_m: {recommended_tol_m:.3f} m ({recommended_tol_m * 1000.0:.1f} mm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
