#!/usr/bin/env python3
"""teach_report.py — scan Log/stop/*/info.json and emit a per-run CSV.

New local script for the --stop teach branch (task book §3). Not in
provenance lock; registered in scripts/verify_sources.py comments.

Each row carries:
  run, time, class, reach_xy (m), approach/measure mode, object orientation
  (long axis vs radial, deg), executed tilt, the delta_vs_actual components
  (mm / deg), per-joint max |diff|, max |jump_deg|, the 2 s drift after
  stiffening, attempts, and the operator note.

Rows for runs WITHOUT a teach record are emitted with taught=0 so aborted or
non-teach inspections stay visible.

Usage:
    python scripts/analysis/teach_report.py [--log-root Log/stop] [--out teach.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _wrap_deg(a: float, period: float = 180.0) -> float:
    return (a + period / 2.0) % period - period / 2.0


def _euler_zyx(R: list[list[float]]) -> tuple[float, float, float]:
    sy = math.sqrt(R[0][0] ** 2 + R[1][0] ** 2)
    if sy > 1e-6:
        roll = math.atan2(R[2][1], R[2][2])
        pitch = math.atan2(-R[2][0], sy)
        yaw = math.atan2(R[1][0], R[0][0])
    else:
        roll = math.atan2(-R[1][2], R[1][1])
        pitch = math.atan2(-R[2][0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def _rpy_to_R(rx: float, ry: float, rz: float) -> list[list[float]]:
    """main.py's pose6d convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(rx), math.sin(rx)
    cp, sp = math.cos(ry), math.sin(ry)
    cy, sy = math.cos(rz), math.sin(rz)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _object_long_axis_vs_radial_deg(rec: dict[str, Any]) -> Optional[float]:
    """Angle between the object's long axis and the radial direction (deg).

    The gripper opening axis (tool-y) clamps the object's SHORT axis, so the
    long axis is jaw-azimuth + 90 deg. Azimuth of the object = atan2(y, x) of
    the recorded grasp position.
    """
    g6 = rec.get("final_grasp6d") or rec.get("raw_grasp6d")
    if not g6 or len(g6) < 6:
        return None
    try:
        R = _rpy_to_R(float(g6[3]), float(g6[4]), float(g6[5]))
        ty = (R[0][1], R[1][1], R[2][1])
        jaw_az = math.atan2(ty[1], ty[0])
        long_az = jaw_az + math.pi / 2.0
        obj_az = math.atan2(float(g6[1]), float(g6[0]))
        return float(math.degrees(_wrap_deg(long_az - obj_az)))
    except Exception:
        return None


def _row(info_path: Path) -> dict[str, Any]:
    rec = json.loads(info_path.read_text(encoding="utf-8"))
    reach = (rec.get("tracking") or {}).get("reach_xy_m")
    if reach is None:
        reach = rec.get("reach_m")
    bfg = rec.get("base_frame_grasp") or {}
    row: dict[str, Any] = {
        "run": info_path.parent.name,
        "time": rec.get("time", ""),
        "class": rec.get("class_name", ""),
        "reach_xy_m": round(float(reach), 4) if reach is not None else "",
        "approach_mode": rec.get("approach_mode", ""),
        "measure_mode": rec.get("measure_mode", ""),
        "tilt_deg": bfg.get("tilt_deg", ""),
        "open_axis": bfg.get("open_axis", ""),
        "obj_vs_radial_deg": _object_long_axis_vs_radial_deg(rec),
        "taught": 0,
    }
    teach = rec.get("teach")
    delta = (rec.get("delta") or {}).get("delta_vs_actual") or {}
    if teach is not None:
        row["taught"] = 1
        jump = teach.get("jump_deg") or []
        drift = teach.get("drift_2s_deg") or []
        joint = delta.get("joint_diff_deg") or []
        row.update(
            dx_mm=round(delta.get("xyz_mm", [None])[0], 2) if delta.get("xyz_mm") else "",
            dy_mm=round(delta.get("xyz_mm", [None, None])[1], 2) if delta.get("xyz_mm") else "",
            dz_mm=round(delta.get("xyz_mm", [None, None, None])[2], 2) if delta.get("xyz_mm") else "",
            radial_mm=round(delta["radial_mm"], 2) if "radial_mm" in delta else "",
            tangential_mm=round(delta["tangential_mm"], 2) if "tangential_mm" in delta else "",
            vertical_mm=round(delta["vertical_mm"], 2) if "vertical_mm" in delta else "",
            tilt_diff_deg=round(delta["tilt_diff_deg"], 2) if "tilt_diff_deg" in delta else "",
            jaw_diff_deg=round(delta["jaw_off_level_diff_deg"], 2) if "jaw_off_level_diff_deg" in delta else "",
            yaw_diff_deg=round(delta["yaw_diff_deg"], 2) if "yaw_diff_deg" in delta else "",
            max_joint_diff_deg=round(max(abs(v) for v in joint), 2) if joint else "",
            max_jump_deg=round(max(abs(v) for v in jump), 2) if jump else "",
            drift_2s_max_deg=round(max(abs(v) for v in drift), 2) if drift else "",
            n_attempts=teach.get("n_attempts", ""),
            note=teach.get("note", ""),
        )
    row["n_aborts"] = len(rec.get("teach_aborts") or [])
    return row


FIELDS = [
    "run", "time", "class", "reach_xy_m", "approach_mode", "measure_mode",
    "tilt_deg", "open_axis", "obj_vs_radial_deg", "taught",
    "dx_mm", "dy_mm", "dz_mm", "radial_mm", "tangential_mm", "vertical_mm",
    "tilt_diff_deg", "jaw_diff_deg", "yaw_diff_deg", "max_joint_diff_deg",
    "max_jump_deg", "drift_2s_max_deg", "n_attempts", "n_aborts", "note",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarise Log/stop teach records into CSV")
    ap.add_argument("--log-root", default=str(PROJECT_ROOT / "Log" / "stop"))
    ap.add_argument("--out", default="-", help="CSV path or '-' for stdout")
    args = ap.parse_args()

    root = Path(args.log_root)
    infos = sorted(root.glob("*/info.json"))
    rows = []
    for p in infos:
        try:
            rows.append(_row(p))
        except Exception as e:
            print(f"[skip] {p}: {e}", file=sys.stderr)

    out = sys.stdout if args.out == "-" else open(args.out, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(out, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    if out is not sys.stdout:
        out.close()
        print(f"[done] {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
