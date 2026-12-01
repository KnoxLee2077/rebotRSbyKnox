#!/usr/bin/env python3
"""Read-only report & operator annotation tool for Log/place/*/info.json.

Task book 20261201-01 T0.3 (L5 offline analysis, stdlib-only, zero hardware).

Usage:
    python scripts/analysis/place_session_report.py [--log-root Log/place]
    python scripts/analysis/place_session_report.py --mark Log/place/<run> --outcome ok
    python scripts/analysis/place_session_report.py --selftest
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_ROOT = PROJECT_ROOT / "Log" / "place"

OBSERVE_FAIL_REASONS = frozenset({
    "observe_pose_unreachable",
    "observe_ik_failed",
    "observe_carry_failed",
    "observe_carry_retreat_failed",
    "observe_depth_invalid",
})

CONTEXT_OR_FULL_REASONS = frozenset({
    "tray_full",
    "no_free_slot",
    "placement_area_full",
    "missing_grasp_tilt",
    "missing_grasp_height",
    "missing_closed_loop_inputs",
})

EXEC_FAIL_STAGES = frozenset({"transfer", "descend", "exit"})
VALID_OUTCOMES = ("ok", "tipped", "shifted", "scraped", "other")


def load_place_runs(log_root: Path) -> list[dict[str, Any]]:
    """Load sorted Log/place/*/info.json records plus optional operator.json."""
    root = Path(log_root)
    if not root.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        info_path = entry / "info.json"
        if not info_path.is_file():
            continue
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[place_session_report][WARN] 跳过损坏 JSON {info_path}: {exc}", file=sys.stderr)
            continue
        if not isinstance(info, dict):
            continue
        op_path = entry / "operator.json"
        operator: Optional[dict[str, Any]] = None
        if op_path.is_file():
            try:
                loaded_op = json.loads(op_path.read_text(encoding="utf-8"))
                if isinstance(loaded_op, dict):
                    operator = loaded_op
            except Exception as exc:
                print(f"[place_session_report][WARN] 跳过损坏 operator.json {op_path}: {exc}", file=sys.stderr)
        runs.append({
            "dir": entry,
            "name": entry.name,
            "info": info,
            "operator": operator,
        })
    return runs


def _run_fields(rec: dict[str, Any]) -> dict[str, Any]:
    info = rec.get("info") or {}
    res = info.get("result") or {}
    op = rec.get("operator") or {}
    ok = bool(res.get("ok", False))
    stage = str(res.get("stage") or ("done" if ok else "unknown"))
    reason = str(res.get("reason") or ("ok" if ok else "unknown"))
    outcome = str(op.get("outcome") or "")
    return {
        "name": str(rec.get("name", "")),
        "kind": str(info.get("kind") or "place"),
        "zone": str(info.get("zone") or ""),
        "slot_index": info.get("slot_index"),
        "class_name": str(info.get("class_name") or ""),
        "scan_mode": str(info.get("scan_mode") or "holding"),
        "ok": ok,
        "stage": stage,
        "reason": reason,
        "elapsed_s": res.get("elapsed_s"),
        "outcome": outcome,
        "shift_mm": op.get("shift_mm"),
        "note": str(op.get("note") or ""),
    }


def summarize_place_sessions(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate histograms and Phase 1 verdict using strict P1.3 reason sets."""
    rows = [_run_fields(r) for r in runs]
    place_rows = [r for r in rows if r["kind"] == "place"]
    scan_rows = [r for r in rows if r["kind"] == "scan"]

    stage_hist: Counter[str] = Counter()
    reason_hist: Counter[str] = Counter()
    outcome_hist: Counter[str] = Counter()

    ok_count = 0
    fail_count = 0
    observe_fail_count = 0
    context_or_full_count = 0
    place_plan_fail_count = 0
    exec_fail_count = 0
    descend_fail_count = 0
    tipped_or_shifted_ok_count = 0
    scraped_count = 0

    for row in place_rows:
        stage_hist[row["stage"]] += 1
        if row["outcome"]:
            outcome_hist[row["outcome"]] += 1
        if row["outcome"] == "scraped":
            scraped_count += 1
        if row["ok"]:
            ok_count += 1
            if row["outcome"] in ("tipped", "shifted"):
                tipped_or_shifted_ok_count += 1
            continue

        fail_count += 1
        reason = row["reason"]
        stage = row["stage"]
        reason_hist[reason] += 1

        if reason in OBSERVE_FAIL_REASONS:
            observe_fail_count += 1
        elif reason in CONTEXT_OR_FULL_REASONS:
            context_or_full_count += 1
        elif stage == "place_plan" and reason not in ("no_free_slot", "placement_area_full"):
            place_plan_fail_count += 1

        if stage in EXEC_FAIL_STAGES:
            exec_fail_count += 1
            if stage == "descend":
                descend_fail_count += 1

    total = len(place_rows)
    trigger_2a = observe_fail_count >= 3
    priority_2b = tipped_or_shifted_ok_count >= 1
    need_referee_review = place_plan_fail_count >= 3
    need_2c = scraped_count >= 1

    verdicts: list[str] = []
    if total == 0:
        verdicts.append("无放置会话记录")
    else:
        if priority_2b:
            verdicts.append("2B 优先于 2A 真机灰度（出现可复现 tipped/shifted，2A 代码可继续离线推进）")
        if trigger_2a:
            verdicts.append("2A 立即上真机灰度（观察段失败 >= 3）")
        if need_referee_review:
            verdicts.append("另立「裁判门禁阈值复核」小单（place_plan 失败 >= 3；2A 照常推进）")
        if exec_fail_count >= 1:
            if descend_fail_count >= 1:
                verdicts.append("执行段下放失败（descend -> 2B，结合 info.json 与录波排查）")
            else:
                verdicts.append("执行段失败（transfer/exit -> 查 info.json 与录波单点修复）")
        if need_2c:
            verdicts.append("立项 2C（出现邻物擦碰 scraped）")
        if not verdicts:
            if fail_count == 0:
                verdicts.append("全部成功（记录观察段耗时，由用户拍板是否推 2A）")
            else:
                verdicts.append("未达 2A 触发阈值（检查满盘/上下文或单点故障）")

    return {
        "total_place_runs": total,
        "total_scan_runs": len(scan_rows),
        "ok_count": ok_count,
        "fail_count": fail_count,
        "observe_fail_count": observe_fail_count,
        "context_or_full_count": context_or_full_count,
        "place_plan_fail_count": place_plan_fail_count,
        "exec_fail_count": exec_fail_count,
        "descend_fail_count": descend_fail_count,
        "tipped_or_shifted_ok_count": tipped_or_shifted_ok_count,
        "scraped_count": scraped_count,
        "trigger_2a": trigger_2a,
        "priority_2b": priority_2b,
        "need_referee_review": need_referee_review,
        "need_2c": need_2c,
        "sample_size_sufficient": total >= 10,
        "stage_hist": dict(sorted(stage_hist.items())),
        "reason_hist": dict(sorted(reason_hist.items())),
        "outcome_hist": dict(sorted(outcome_hist.items())),
        "verdicts": verdicts,
        "rows": rows,
    }


def mark_place_run(
    run_dir: Path,
    *,
    log_root: Path,
    outcome: str,
    shift_mm: Optional[float] = None,
    note: str = "",
) -> Path:
    """Write operator.json inside an existing Log/place/<run>/ directory."""
    if outcome not in VALID_OUTCOMES:
        raise ValueError(f"outcome must be one of {VALID_OUTCOMES}, got {outcome!r}")
    if shift_mm is not None:
        if isinstance(shift_mm, bool) or not math.isfinite(float(shift_mm)):
            raise ValueError(f"shift_mm must be a finite number, got {shift_mm!r}")
        shift_val: Optional[float] = float(shift_mm)
    else:
        shift_val = None

    root_r = Path(log_root).resolve()
    run_r = Path(run_dir).resolve()
    if root_r.name != "place" or root_r.parent.name != "Log":
        raise ValueError(f"log_root must point to .../Log/place, got {root_r}")
    if run_r == root_r or not run_r.is_relative_to(root_r):
        raise ValueError(f"run_dir must be a subdirectory of Log/place: {run_r}")
    if not (run_r / "info.json").is_file():
        raise ValueError(f"run_dir missing info.json: {run_r}")

    payload = {
        "schema": "place_operator/1",
        "outcome": str(outcome),
        "shift_mm": shift_val,
        "note": str(note or ""),
        "marked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    op_path = run_r / "operator.json"
    tmp = run_r / "operator.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, op_path)
    return op_path


def format_report(summary: dict[str, Any]) -> str:
    """Format a human-readable Phase 1 summary report."""
    lines: list[str] = []
    rows = [r for r in summary.get("rows", []) if r["kind"] == "place"]
    lines.append(f"=== Place Sessions ({summary['total_place_runs']} place, {summary['total_scan_runs']} scan) ===")
    for row in rows:
        status = "OK  " if row["ok"] else "FAIL"
        slot_txt = "-" if row["slot_index"] is None else str(row["slot_index"])
        zone_slot = f"{row['zone']}#{slot_txt}" if row["zone"] else "-"
        el = "-" if row["elapsed_s"] is None else f"{float(row['elapsed_s']):.2f}s"
        op_txt = f" op={row['outcome']}" if row["outcome"] else ""
        if row["shift_mm"] is not None:
            op_txt += f"({float(row['shift_mm']):.1f}mm)"
        lines.append(
            f"  {row['name']}  {status}  {zone_slot:<16}  {row['class_name']:<16}  "
            f"stage={row['stage']:<16}  reason={row['reason']:<28}  {el}{op_txt}"
        )

    lines.append("")
    lines.append(f"Stage histogram : {summary['stage_hist']}")
    lines.append(f"Reason histogram: {summary['reason_hist']}")
    if summary["outcome_hist"]:
        lines.append(f"Outcome hist    : {summary['outcome_hist']}")

    lines.append("")
    lines.append("=== Phase 1 判定（按 P1.3 严格 reason 集合）===")
    lines.append(
        f"  total={summary['total_place_runs']} ok={summary['ok_count']} fail={summary['fail_count']} "
        f"| observe_fail={summary['observe_fail_count']} "
        f"| context_or_full={summary['context_or_full_count']} "
        f"| place_plan_fail={summary['place_plan_fail_count']} "
        f"| exec_fail={summary['exec_fail_count']} "
        f"| tipped/shifted_ok={summary['tipped_or_shifted_ok_count']} "
        f"| scraped={summary['scraped_count']}"
    )
    if summary["total_place_runs"] > 0 and not summary["sample_size_sufficient"]:
        lines.append(f"  [注意] 当前样本量 {summary['total_place_runs']} < 10（Phase 1 基线建议 >= 10 次）")
    lines.append(f"  trigger_2a={summary['trigger_2a']}  priority_2b={summary['priority_2b']}")
    for v in summary["verdicts"]:
        lines.append(f"  -> {v}")
    return "\n".join(lines)


def _run_selftest() -> int:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        place_root = Path(tmp) / "Log" / "place"
        place_root.mkdir(parents=True)

        def _add(name: str, ok: bool, stage: str, reason: str) -> Path:
            d = place_root / name
            d.mkdir(parents=True)
            info = {
                "schema": "place_run/1",
                "kind": "place",
                "class_name": "green_block",
                "zone": "right_tray",
                "slot_index": 0,
                "scan_mode": "holding",
                "result": {"ok": ok, "stage": stage, "reason": reason, "elapsed_s": 2.1},
            }
            (d / "info.json").write_text(json.dumps(info), encoding="utf-8")
            return d

        # Case 1: 4 context/full failures + 2 observe failures must NOT trigger 2A
        _add("20261201-120001_a", False, "context", "tray_full")
        _add("20261201-120002_b", False, "context", "missing_grasp_tilt")
        _add("20261201-120003_c", False, "observe_decision", "no_free_slot")
        _add("20261201-120004_d", False, "observe_decision", "placement_area_full")
        _add("20261201-120005_e", False, "observe_plan", "observe_pose_unreachable")
        _add("20261201-120006_f", False, "observe_carry", "observe_carry_failed")
        d_ok = _add("20261201-120007_g", True, "done", "ok")
        for idx in range(8, 11):
            _add(f"20261201-1200{idx:02d}_h", True, "done", "ok")

        s1 = summarize_place_sessions(load_place_runs(place_root))
        check("context/full excluded from 2A trigger", s1["observe_fail_count"] == 2 and not s1["trigger_2a"])
        check("context_or_full_count == 4", s1["context_or_full_count"] == 4)

        # Case 2: 3rd observe failure triggers 2A
        _add("20261201-120011_obs3", False, "observe_capture", "observe_depth_invalid")
        s2 = summarize_place_sessions(load_place_runs(place_root))
        check("3 observe failures triggers 2A", s2["observe_fail_count"] == 3 and s2["trigger_2a"])

        # Case 3: mark_place_run writes operator.json & rejects outside Log/place
        op_file = mark_place_run(d_ok, log_root=place_root, outcome="tipped", shift_mm=4.5, note="selftest")
        check("operator.json written", op_file.is_file())
        outside = Path(tmp) / "outside_run"
        outside.mkdir()
        rejected = False
        try:
            mark_place_run(outside, log_root=place_root, outcome="ok")
        except ValueError:
            rejected = True
        check("outside path rejected by --mark", rejected)

        s3 = summarize_place_sessions(load_place_runs(place_root))
        check("tipped on ok run flags priority_2b", s3["priority_2b"] and s3["tipped_or_shifted_ok_count"] == 1)

    return 0 if not failures else 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize Log/place placement sessions and mark outcomes.")
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT, help="Path to Log/place directory")
    parser.add_argument("--mark", type=Path, default=None, help="Run directory inside Log/place to annotate")
    parser.add_argument("--outcome", choices=VALID_OUTCOMES, default=None, help="Operator outcome for --mark")
    parser.add_argument("--shift-mm", type=float, default=None, help="Optional measured placement shift (mm)")
    parser.add_argument("--note", type=str, default="", help="Optional operator note")
    parser.add_argument("--json", action="store_true", help="Emit summary JSON instead of text report")
    parser.add_argument("--selftest", action="store_true", help="Run synthetic offline self-test")
    args = parser.parse_args(argv)

    if args.selftest:
        return _run_selftest()

    if args.mark is not None:
        if args.outcome is None:
            print("[Error] --mark requires --outcome", file=sys.stderr)
            return 2
        try:
            out_path = mark_place_run(
                args.mark,
                log_root=args.log_root,
                outcome=args.outcome,
                shift_mm=args.shift_mm,
                note=args.note,
            )
            print(f"[Place][Mark] 已写入 {out_path}")
            return 0
        except ValueError as exc:
            print(f"[Error] {exc}", file=sys.stderr)
            return 2

    runs = load_place_runs(args.log_root)
    summary = summarize_place_sessions(runs)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
