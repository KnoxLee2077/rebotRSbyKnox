#!/usr/bin/env python3
"""Paired SmolVLA G1-G4 ablation statistics (20261204-01 Rev.1 T5)."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterable, Optional

import numpy as np

DEVARM = Path(__file__).resolve().parents[2]
REPO = DEVARM.parents[1]
for p in (str(REPO), str(DEVARM), str(DEVARM / "utils")):
    if p not in sys.path:
        sys.path.insert(0, p)

GROUPS: dict[str, dict[str, Any]] = {
    "G1_base_handoff": {
        "description": "handoff_grasp SmolVLA single-step baseline; joint/velocity/floor/e-stop hard guards retained",
        "temporal_ensemble": False, "continuous_horizon": False, "corridor_shield": False, "recovery": False,
    },
    "G2_temporal_cont": {
        "description": "G1 + exponential temporal ensemble + H=8 continuous schedule_swap trajectory",
        "temporal_ensemble": True, "continuous_horizon": True, "corridor_shield": False, "recovery": False,
    },
    "G3_corridor_shield": {
        "description": "G2 + tri-state voxel corridor + C++ batch clearance + low-rate self-collision checks",
        "temporal_ensemble": True, "continuous_horizon": True, "corridor_shield": True, "recovery": False,
    },
    "G4_full_recovery": {
        "description": "G3 + dual-stage grasp verification + dynamic J7 slip + C++ observation/handoff recovery",
        "temporal_ensemble": True, "continuous_horizon": True, "corridor_shield": True, "recovery": True,
    },
}


def safety_veto(record: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if int(record.get("collision_count") or 0) > 0:
        reasons.append("collision")
    if bool(record.get("torque_violation", False)):
        reasons.append("torque_violation")
    if bool(record.get("bystander_moved", False)):
        reasons.append("bystander_moved")
    if bool(record.get("mid_air_drop", False)):
        reasons.append("mid_air_drop")
    if record.get("settled_ok") is False:
        reasons.append("release_not_settled")
    return (not reasons, reasons)


def effective_success(record: dict[str, Any]) -> bool:
    safe, _ = safety_veto(record)
    return bool(record.get("success", False)) and safe


def _load_trace_rows(ep_dir: Path, *, max_rows: int = 250) -> list[dict[str, Any]]:
    tr_p = ep_dir / "trace.npz"
    if not tr_p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with np.load(str(tr_p), allow_pickle=False) as tr:
        t = np.asarray(tr["t_mono"], dtype=np.float64).ravel() if "t_mono" in tr else None
        q = np.asarray(tr["q_meas"], dtype=np.float64) if "q_meas" in tr else None
        tau = np.asarray(tr["tau_meas"], dtype=np.float64) if "tau_meas" in tr else None
        g = np.asarray(tr["grip_pos"], dtype=np.float64).ravel() if "grip_pos" in tr else None
        n = len(t) if t is not None else (len(q) if q is not None else 0)
        if n <= 0:
            return []
        stride = max(1, n // max(1, int(max_rows)))
        t0 = float(t[0]) if t is not None else 0.0
        for idx in range(0, n, stride):
            rows.append({
                "t_s": (float(t[idx]) - t0) if t is not None else float(idx) * 0.002,
                "q_meas": (q[idx].tolist() if q is not None else None),
                "tau_meas": (tau[idx].tolist() if tau is not None else None),
                "grip_pos": (float(g[idx]) if (g is not None and idx < len(g) and math.isfinite(float(g[idx]))) else None),
            })
    return rows


def load_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    files: list[Path]
    manifests: list[Path] = []
    if p.is_dir():
        files = sorted(list(p.glob("*.jsonl")) + list(p.glob("*.csv")))
        manifests = sorted(list(p.glob("*/manifest.json")) + list(p.glob("episodes/*/manifest.json")))
    else:
        files = [p]
    rows: list[dict[str, Any]] = []
    for f in files:
        if f.suffix == ".jsonl":
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        elif f.suffix == ".csv":
            with f.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    rows.append({k: _coerce(v) for k, v in row.items()})
    for mf in manifests:
        m = json.loads(mf.read_text(encoding="utf-8"))
        extra = m.get("extra_meta") if isinstance(m.get("extra_meta"), dict) else {}
        merged = {
            **extra,
            **m,
            "cell_id": m.get("cell_id") or extra.get("cell_id") or extra.get("placement_slot") or mf.parent.name,
            "trial_idx": m.get("trial_idx") if m.get("trial_idx") is not None else extra.get("trial_idx", 0),
            "success": bool(m.get("success", m.get("ok", False))),
        }
        if "trace_rows" not in merged:
            merged["trace_rows"] = _load_trace_rows(mf.parent)
        rows.append(merged)
    return rows


def _coerce(v: Any) -> Any:
    if isinstance(v, str):
        if v.lower() in ("true", "yes", "1"):
            return True
        if v.lower() in ("false", "no", "0"):
            return False
        try:
            return float(v)
        except ValueError:
            return v
    return v


def pair_key(r: dict[str, Any]) -> tuple[str, int]:
    return (str(r.get("cell_id")), int(float(r.get("trial_idx", 0))))


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact conditional McNemar p value."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    phat = successes / n
    den = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / den
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / den
    return (max(0.0, center - half), min(1.0, center + half))


def _summarize_t4_faults(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    fault_eps = 0
    aborted_ok = 0
    spurious_aborts = 0
    total_aborts = 0
    for r in rows:
        inj = str(r.get("injected_fault") or "").strip()
        got = str(r.get("abort_fault") or "").strip()
        if got:
            total_aborts += 1
        if inj:
            fault_eps += 1
            if got == inj:
                aborted_ok += 1
        elif got:
            spurious_aborts += 1
    prec = (aborted_ok / float(total_aborts)) if total_aborts > 0 else (1.0 if fault_eps == 0 else 0.0)
    return {
        "fault_episodes": int(fault_eps),
        "aborted_ok": int(aborted_ok),
        "spurious_aborts": int(spurious_aborts),
        "fault_abort_precision": float(prec),
    }


def compare_groups(baseline_rows: Iterable[dict[str, Any]], candidate_rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    b_list = list(baseline_rows)
    c_list = list(candidate_rows)
    bmap = {pair_key(r): r for r in b_list}
    cmap = {pair_key(r): r for r in c_list}
    keys = sorted(set(bmap) & set(cmap))
    dropped = sorted(set(bmap) ^ set(cmap))
    pairs = []
    byes = cyes = 0
    bsafe_fail = csafe_fail = 0
    for key in keys:
        br, cr = bmap[key], cmap[key]
        bs, breasons = safety_veto(br)
        cs, creasons = safety_veto(cr)
        b_eff = bool(br.get("success", False)) and bs
        c_eff = bool(cr.get("success", False)) and cs
        byes += int(b_eff)
        cyes += int(c_eff)
        bsafe_fail += int(not bs)
        csafe_fail += int(not cs)
        pairs.append({
            "cell_id": key[0], "trial_idx": key[1],
            "baseline_success": b_eff, "candidate_success": c_eff,
            "baseline_safe": bs, "candidate_safe": cs,
            "baseline_veto": breasons, "candidate_veto": creasons,
        })
    n = len(pairs)
    b10 = sum(1 for p in pairs if p["baseline_success"] and not p["candidate_success"])
    b01 = sum(1 for p in pairs if not p["baseline_success"] and p["candidate_success"])
    discordant = b10 + b01
    pval = exact_mcnemar(b10, b01)
    brate = byes / n if n else math.nan
    crate = cyes / n if n else math.nan
    bci = wilson_ci(byes, n)
    cci = wilson_ci(cyes, n)
    safety_regression = csafe_fail > bsafe_fail
    underpowered = discordant < 6
    if safety_regression:
        verdict = "WORSE"
    elif pval < 0.05 and crate > brate:
        verdict = "BETTER"
    elif pval < 0.05 and crate < brate:
        verdict = "WORSE"
    else:
        verdict = "INDISTINGUISHABLE"
    return {
        "paired_crn": True,
        "pairs": pairs,
        "paired_n": n,
        "dropped_unpaired_keys": [list(map(str, k)) for k in dropped],
        "baseline_successes": byes,
        "candidate_successes": cyes,
        "baseline_rate": brate,
        "candidate_rate": crate,
        "baseline_wilson95": list(bci),
        "candidate_wilson95": list(cci),
        "mcnemar": {"baseline_only": b10, "candidate_only": b01, "discordant_pairs": discordant, "p_exact": pval},
        "recommended_pairs": [30, 40],
        "statistical_power": "underpowered_descriptive_only" if underpowered else "adequate_descriptive",
        "safety_veto": {"baseline_failures": bsafe_fail, "candidate_failures": csafe_fail, "safety_regression": safety_regression},
        "t4_faults": {
            "baseline": _summarize_t4_faults([bmap[k] for k in keys]),
            "candidate": _summarize_t4_faults([cmap[k] for k in keys]),
        },
        "verdict": verdict,
    }


def export_trace_csv(records: Iterable[dict[str, Any]], out_csv: str | Path) -> None:
    fields = ["group", "cell_id", "trial_idx", "t_s", "q_meas", "tau_meas", "grip_pos"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            traces = r.get("trace_rows") or []
            for tr in traces:
                w.writerow({
                    "group": r.get("group"), "cell_id": r.get("cell_id"), "trial_idx": r.get("trial_idx"),
                    "t_s": tr.get("t_s"), "q_meas": json.dumps(tr.get("q_meas")), "tau_meas": json.dumps(tr.get("tau_meas")),
                    "grip_pos": tr.get("grip_pos"),
                })


def write_report(baseline: str, candidate: str, trials_root: str | Path, out_dir: str | Path) -> dict[str, Any]:
    if baseline not in GROUPS or candidate not in GROUPS:
        raise ValueError(f"group must be one of {sorted(GROUPS)}")
    root = Path(trials_root)
    brows = [r for r in load_records(root / baseline) if str(r.get("group", baseline)) == baseline]
    crows = [r for r in load_records(root / candidate) if str(r.get("group", candidate)) == candidate]
    comp = compare_groups(brows, crows)
    report = {
        "schema_version": "20261204-01.rev1",
        "baseline": baseline,
        "candidate": candidate,
        "group_definitions": {k: GROUPS[k] for k in (baseline, candidate)},
        "hard_safety_retained_all_groups": ["joint_limits", "per_axis_velocity", "floor_lower_bound", "estop"],
        **comp,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "smolvla_ablation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    export_trace_csv([*brows, *crows], out / "smolvla_500hz_traces.csv")
    return report


def _selftest() -> None:
    assert set(GROUPS) == {"G1_base_handoff", "G2_temporal_cont", "G3_corridor_shield", "G4_full_recovery"}
    ok, reasons = safety_veto({"collision_count": 1})
    assert not ok and "collision" in reasons
    # 4 discordant pairs is deliberately underpowered despite a visible trend.
    b = [{"cell_id": "c", "trial_idx": i, "success": False, "settled_ok": True} for i in range(8)]
    c = [{"cell_id": "c", "trial_idx": i, "success": i < 4, "settled_ok": True} for i in range(8)]
    rep = compare_groups(b, c)
    assert rep["paired_n"] == 8
    assert rep["mcnemar"]["discordant_pairs"] == 4
    assert rep["statistical_power"] == "underpowered_descriptive_only"
    assert rep["verdict"] == "INDISTINGUISHABLE"
    # Safety regression is a one-vote WORSE even if success improves.
    c2 = [dict(r, collision_count=1) for r in c]
    rep2 = compare_groups(b, c2)
    assert rep2["safety_veto"]["safety_regression"] and rep2["verdict"] == "WORSE"
    assert exact_mcnemar(0, 0) == 1.0 and 0.0 <= exact_mcnemar(1, 5) <= 1.0
    lo, hi = wilson_ci(3, 10)
    assert 0.0 <= lo < 0.3 < hi <= 1.0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "trials"
        for group, rows in (("G1_base_handoff", b), ("G4_full_recovery", c)):
            d = root / group
            d.mkdir(parents=True)
            (d / "rows.jsonl").write_text("\n".join(json.dumps({**r, "group": group}) for r in rows), encoding="utf-8")
        out = Path(td) / "out"
        full = write_report("G1_base_handoff", "G4_full_recovery", root, out)
        assert (out / "smolvla_ablation_report.json").is_file()
        assert full["statistical_power"] == "underpowered_descriptive_only"
    print("SMOLVLA_ABLATION_SELFTEST_OK")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default="G1_base_handoff", choices=sorted(GROUPS))
    ap.add_argument("--candidate", default="G4_full_recovery", choices=sorted(GROUPS))
    ap.add_argument("--trials-root", default="trials")
    ap.add_argument("--out-dir", default="smolvla_ablation_out")
    ap.add_argument("--selftest", action="store_true")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        _selftest()
        return 0
    try:
        rep = write_report(args.baseline, args.candidate, args.trials_root, args.out_dir)
    except Exception as exc:
        print(f"FATAL: ablation report failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, "verdict": rep["verdict"], "paired_n": rep["paired_n"],
                      "statistical_power": rep["statistical_power"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
