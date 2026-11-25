#!/usr/bin/env python3
"""motion_trace_report — turn motion_trace.npz into a per-segment verdict table.

For every marked segment it reports: duration & kind, tick-gap buckets
(recomputed from the recorded t column — catches the 2-6 ms stalls the
production `overruns` counter cannot see), cb_ms p99/max, max tracking
error, 2-20 Hz band tremor per joint (mrad, shared `band_tremor`) and its
dominant frequency, the same tremor mapped through the official
`compute_fk` to TCP mm, tau ripple, and the fraction of band energy that
overlaps >2.5 ms stalls (suspect #1 signature). Numbers only — thresholds
stay with the human.

    python scripts/analysis/motion_trace_report.py run_ik.npz
    python scripts/analysis/motion_trace_report.py run_normal.npz --compare run_ik.npz
    python scripts/analysis/motion_trace_report.py --selftest
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from utils.motion_trace import (  # noqa: E402
    band_component, band_tremor, load_trace, stick_slip_events)

_FK = None
_JAC = None


def _fk():
    global _FK
    if _FK is None:
        try:
            from reBotArm_control_py.kinematics import (  # noqa: PLC0415
                compute_fk, load_robot_model, pad_q_for_model)
            model = load_robot_model()
            _FK = (compute_fk, model, pad_q_for_model)
        except Exception as e:  # noqa: BLE001 — pinocchio-less envs still report rad metrics
            print(f"[warn] compute_fk unavailable ({e}); tcp_mm will be NaN")
            _FK = False
    return _FK


def _jac():
    global _JAC
    if _JAC is None:
        try:
            import pinocchio as pin  # noqa: PLC0415
            from reBotArm_control_py.kinematics import pad_q_for_model  # noqa: PLC0415
            from reBotArm_control_py.kinematics.robot_model import (  # noqa: PLC0415
                get_end_effector_frame, load_robot_model)
            model = load_robot_model()
            _JAC = (pin, model, model.createData(),
                    model.getFrameId(get_end_effector_frame()), pad_q_for_model)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] frame Jacobian unavailable ({e}); tcp_mm_by_joint = NaN")
            _JAC = False
    return _JAC


def _smooth(x: np.ndarray, dt: float) -> np.ndarray:
    """~50 ms box smoothing for the tremor envelope (not a measurement)."""
    w = max(3, int(round(0.05 / dt)) | 1)
    return np.convolve(np.pad(x, w // 2, mode="edge"), np.ones(w) / w, mode="valid")[: len(x)]


def _tcp_mm(q_nom: np.ndarray, q_pert: np.ndarray, max_n: int = 4000) -> float:
    """RMS TCP displacement (mm) between two joint trajectories via official FK."""
    fk = _fk()
    if fk is False:
        return float("nan")
    compute_fk, model, pad_q = fk
    n = min(len(q_nom), max_n)
    step = max(1, len(q_nom) // n)
    d = []
    for i in range(0, len(q_nom), step):
        a, _r, _ = compute_fk(model, pad_q(model, q_nom[i], 6))
        b, _r, _ = compute_fk(model, pad_q(model, q_pert[i], 6))
        d.append(np.linalg.norm(a - b))
    return float(np.sqrt(np.mean(np.square(d))) * 1e3) if d else float("nan")


def _tcp_mm_by_joint(qf: np.ndarray, err: np.ndarray, tf: np.ndarray,
                     max_n: int = 4000) -> list[float]:
    """Per-joint contribution to the 2-20 Hz TCP tremor: RMS of
    |J_pos(q)[:, j] * band_j(t)| sampled along the segment — the same
    pin.computeFrameJacobian(..., LOCAL_WORLD_ALIGNED) call convention as
    ArmPlanner.task_sv_min. Per-joint shares do not sum to the total (cross
    terms live in the joint motion, already in tremor_tcp_mm)."""
    jac = _jac()
    if jac is False or len(tf) < 8:
        return [float("nan")] * 6
    pin, model, data, fid, pad_q = jac
    dt = float(np.median(np.diff(tf)))
    band = np.stack([band_component(err[:, j], dt, 2.0, 20.0)
                     for j in range(err.shape[1])], axis=1)
    idx = range(0, len(tf), max(1, len(tf) // max_n))
    acc = np.zeros(err.shape[1])
    for i in idx:
        J = np.asarray(pin.computeFrameJacobian(
            model, data, pad_q(model, qf[i], 6), fid, pin.LOCAL_WORLD_ALIGNED))[:3, : err.shape[1]]
        acc += np.sum(J * J, axis=0) * band[i] ** 2
    return [float(np.sqrt(v / max(1, len(idx))) * 1e3) for v in acc]


def analyze(trace: dict[str, Any]) -> list[dict[str, Any]]:
    t = trace["t"]
    marks = trace.get("marks") or []
    idx = sorted(((int(m["tick"]), m) for m in marks if 0 <= int(m["tick"]) <= len(t)), key=lambda x: x[0])
    bounds = [(0, {"label": "pre", "meta": {}})] + idx if (not idx or idx[0][0] > 0) else idx
    bounds = bounds + [(len(t), None)]
    out: list[dict[str, Any]] = []
    for (a, mk), (b, _nxt) in zip(bounds, bounds[1:]):
        if b - a < 16:
            continue
        seg_t = t[a:b]
        dt = np.diff(seg_t)
        gaps_ms = dt[dt > 0] * 1e3
        row: dict[str, Any] = {
            "label": mk["label"], "kind": (mk.get("meta") or {}).get("kind", "?"),
            "ticks": int(b - a), "dur_s": float(seg_t[-1] - seg_t[0]),
            "gap_lt_2p5ms": int(np.sum(gaps_ms < 2.5)),
            "gap_2p5_6ms": int(np.sum((gaps_ms >= 2.5) & (gaps_ms <= 6.0))),
            "gap_gt_6ms": int(np.sum(gaps_ms > 6.0)),
            "gap_max_ms": float(gaps_ms.max()) if gaps_ms.size else 0.0,
        }
        if "cb_ms" in trace:
            cb = trace["cb_ms"][a:b]
            cb = cb[np.isfinite(cb)]
            if cb.size:
                row["cb_p99_ms"] = float(np.percentile(cb, 99))
                row["cb_max_ms"] = float(np.max(cb))
        qc, qm = trace.get("q_cmd"), trace.get("q_meas")
        if qc is not None and qm is not None:
            err = np.abs(qc[a:b] - qm[a:b])
            err = err[np.all(np.isfinite(err), axis=1)] if err.size else err
            row["track_err_max_deg"] = float(np.degrees(np.nanmax(err))) if err.size else float("nan")
            finite = np.isfinite(qm[a:b]).all(axis=1)
            qf, tf = qm[a:b][finite], seg_t[finite]
            if len(tf) >= 32:
                tr = band_tremor(qf, tf)      # absolute band (spec metric)
                row["tremor_rms_mrad"] = [round(v, 3) for v in tr["rms_mrad"]]
                row["tremor_fpeak_hz"] = [round(v, 2) for v in tr["f_peak_hz"]]
                row["tremor_rms_max_mrad"] = round(max(tr["rms_mrad"]), 3)
                # tracking-error band: absolute band is swamped by the intended
                # motion's own 2-20 Hz content during moves — err band is the
                # motion the command never asked for (the decision metric).
                err = qf - qc[a:b][finite] if qc is not None else qf * 0.0
                te = band_tremor(err, tf)
                row["tremor_err_rms_mrad"] = [round(v, 3) for v in te["rms_mrad"]]
                row["tremor_err_fpeak_hz"] = [round(v, 2) for v in te["f_peak_hz"]]
                row["tremor_err_rms_max_mrad"] = round(max(te["rms_mrad"]), 3)
                row["track_err_rms_deg"] = [round(float(np.degrees(np.sqrt(np.mean(np.square(err[:, j]))))), 3)
                                            for j in range(err.shape[1])]
                row["track_err_max_deg_j"] = [round(float(np.degrees(float(np.max(np.abs(err[:, j]))))), 3)
                                              for j in range(err.shape[1])]
                row["tcp_mm_by_joint"] = [round(v, 4) for v in _tcp_mm_by_joint(qf, err, tf)]
                dtq = float(np.median(np.diff(tf)))
                if row["kind"] == "joint":
                    # signed: q_meas - q_cmd. Positive means the joint is ahead
                    # of the command (friction feedforward too strong); negative
                    # means it is lagging (the stick-slip pattern).
                    signed = []
                    for jn in range(err.shape[1]):
                        col = err[:, jn]
                        col = col[np.isfinite(col)]
                        signed.append(round(float(np.degrees(np.mean(col))), 4) if col.size else float("nan"))
                    row["track_err_mean_deg"] = signed
                    qd = trace.get("qd_cmd")
                    if qd is not None and qd.shape[1] == err.shape[1]:
                        counts = []
                        for jn in range(err.shape[1]):
                            ev = stick_slip_events(qf[:, jn], qd[a:b][finite, jn], dtq)
                            counts.append(len(ev))
                        row["stick_count"] = counts
                j = int(np.argmax(te["rms_mrad"]))
                xb = band_component(err[:, j], dtq, *te["band_hz"])
                q_pert = qf.copy()
                q_pert[:, j] -= xb            # TCP dev the err band adds vs removing it
                row["tremor_tcp_mm"] = round(_tcp_mm(q_pert, qf), 4)
                env = _smooth(np.abs(xb), dtq)
                stall_t = seg_t[1:][np.diff(seg_t) * 1e3 > 2.5]
                stall_t = stall_t[np.isfinite(stall_t)]
                if stall_t.size and np.sum(env) > 0:
                    mask = np.zeros(len(tf), dtype=bool)
                    tt = tf[: len(env)]
                    for s in stall_t:
                        mask |= np.abs(tt - s) < 0.1
                    row["tremor_stall_overlap"] = round(float(np.sum(env[mask]) / np.sum(env)), 3)
                else:
                    row["tremor_stall_overlap"] = 0.0
        tm = trace.get("tau_meas")
        if tm is not None:
            tv = tm[a:b]
            tv = tv[np.isfinite(tv).all(axis=1)] if tv.size else tv
            if len(tv) >= 32:
                dtq = float(np.median(np.diff(seg_t)))
                rip = [float(np.sqrt(np.mean(np.square(band_component(tv[:, j], dtq, 2.0, 100.0)))))
                       for j in range(tv.shape[1])]
                row["tau_ripple_rms_nm"] = [round(v, 4) for v in rip]
        meta = {k: v for k, v in (mk.get("meta") or {}).items() if k != "kind"}
        if meta:
            row["meta"] = meta
        out.append(row)
    return out


def _fmt_seg(r: dict[str, Any]) -> str:
    j = ", ".join(f"{v:.2f}" for v in r.get("tremor_rms_mrad", []))
    o = (f"{r['label']:<18s} [{r['kind']:<13s}] {r['dur_s']:5.1f}s "
         f"gaps {r['gap_lt_2p5ms']}/{r['gap_2p5_6ms']}/{r['gap_gt_6ms']} "
         f"max {r['gap_max_ms']:4.1f}ms")
    if "cb_p99_ms" in r:
        o += f" cb {r['cb_p99_ms']:.2f}/{r['cb_max_ms']:.1f}ms"
    if "track_err_max_deg" in r:
        o += f" err {r['track_err_max_deg']:.2f}deg"
    if "tremor_rms_max_mrad" in r:
        o += (f"\n    tremor mrad [{j}] peak {r['tremor_fpeak_hz']}Hz")
    if "tremor_err_rms_max_mrad" in r:
        je = ", ".join(f"{v:.2f}" for v in r["tremor_err_rms_mrad"])
        o += (f"\n    err-band mrad [{je}] peak {r['tremor_err_fpeak_hz']}Hz"
              f" tcp {r.get('tremor_tcp_mm', float('nan'))}mm"
              f" stall_overlap {r.get('tremor_stall_overlap', 0.0):.2f}")
    if "track_err_rms_deg" in r:
        o += f"\n    err deg rms {r['track_err_rms_deg']} max {r['track_err_max_deg_j']}"
    if "track_err_mean_deg" in r:
        o += "\n    err mean deg (meas-cmd, +ahead) " + " ".join(
            f"J{i + 1}:{v:+.3f}" for i, v in enumerate(r["track_err_mean_deg"]))
    if "stick_count" in r:
        o += "\n    stick_count " + " ".join(
            f"J{i + 1}:{n}" for i, n in enumerate(r["stick_count"]))
    mm = r.get("tcp_mm_by_joint")
    if mm:
        tot = sum(v for v in mm if np.isfinite(v))
        if tot > 0:
            order = sorted(range(len(mm)),
                           key=lambda j: mm[j] if np.isfinite(mm[j]) else -1.0,
                           reverse=True)
            o += ("\n    tcp mm by joint " + "  ".join(
                f"J{j + 1} {mm[j]:.3f} ({mm[j] / tot * 100:.0f}%)" for j in order[:3]))
    if "tau_ripple_rms_nm" in r:
        o += " tau_rms " + ", ".join(f"{v:.3f}" for v in r["tau_ripple_rms_nm"][:3])
    if r.get("meta"):
        o += "\n    meta " + json.dumps(r["meta"], ensure_ascii=False)[:160]
    return o


def compare(a: list[dict], b: list[dict]) -> str:
    la = {r["label"]: r for r in a}
    lines = ["compare (B/A, matched labels):"]
    for rb in b:
        # staged segments mark sub-stages as "<seg>/<stage>" — fall back to
        # the unsplit segment label so j1_first runs still compare to none.
        ra = la.get(rb["label"]) or la.get(str(rb["label"]).split("/")[0])
        if ra is None:
            continue
        keys = ("tremor_rms_max_mrad", "tremor_tcp_mm", "gap_2p5_6ms",
                "gap_gt_6ms", "track_err_max_deg")
        parts = []
        for k in keys:
            va, vb = ra.get(k), rb.get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va:
                parts.append(f"{k} {vb:.3g}/{va:.3g} = {vb / va:.2f}x")
        lines.append(f"  {rb['label']:<18s} " + "  ".join(parts))
    return "\n".join(lines)


def selftest() -> int:
    """Synthetic trace: segA = clean path + 8 Hz / 0.5 mrad on j2;
    segB = clean path, periodic 5 ms stalls with tremor bursts after them;
    segC = 3 Hz / 0.2 deg on J1 only, segD = same on J5 only (per-joint TCP
    attribution must put >90% of the tremor on the injected joint)."""
    rate = 500.0
    n = 6000
    t = [0.0]
    stall_at: set[int] = set()
    for i in range(1, n):
        step = 1.0 / rate
        if 1500 <= i < 3000 and (i - 1500) % 17 == 6:      # ~5 ms gap every ~34 ms in segB
            step += 0.005
            stall_at.add(i)
        t.append(t[-1] + step)
    t = np.asarray(t)
    rng = np.random.default_rng(0)
    qb = np.array([0.786, 0.977, 1.324, -1.047, 0.0, 0.0])[None, :] \
        + np.cumsum(rng.normal(0, 2e-5, (n, 6)), axis=0)   # intended path, near ready pose
    q = qb + rng.normal(0, 1e-5, qb.shape)               # measured = path + tremor + noise
    q[:, 1] += 0.5e-3 * np.sin(2 * np.pi * 8 * t) * (np.arange(n) < 1500)
    seg = np.arange(n)
    q[:, 0] += 3.49e-3 * np.sin(2 * np.pi * 3 * t) * ((seg >= 3000) & (seg < 4500))   # J1, segC
    q[:, 4] += 3.49e-3 * np.sin(2 * np.pi * 3 * t) * (seg >= 4500)                    # J5, segD
    for i in stall_at:                               # 3 ms tremor burst after each stall
        w = np.exp(-0.5 * ((np.arange(n) - i) / 8.0) ** 2)
        q[:, 2] += 0.4e-3 * np.sin(2 * np.pi * 12 * (t - t[i])) * w
    from utils.motion_trace import _columns
    cols = _columns(6)
    data = np.full((n, len(cols)), np.nan, dtype=np.float32)
    data[:, 1] = 0.3
    for j in range(6):
        data[:, cols.index(f"q_cmd_{j}")] = qb[:, j]     # command stays clean —
        data[:, cols.index(f"q_meas_{j}")] = q[:, j]     # tremor lives only in q_meas
        data[:, cols.index(f"tau_meas_{j}")] = rng.normal(0, 0.02, n)
    marks = [{"tick": 0, "label": "segA", "meta": {"kind": "joint"}},
             {"tick": 1500, "label": "segB", "meta": {"kind": "joint"}},
             {"tick": 3000, "label": "segC", "meta": {"kind": "joint"}},
             {"tick": 4500, "label": "segD", "meta": {"kind": "joint"}}]
    trace = {"t": t, "cols": cols, "marks": marks, "rate_hz": rate}
    for i, c in enumerate(cols):
        trace[c] = data[:, i].astype(np.float64)
    for p in ("q_cmd", "q_meas", "tau_meas"):
        ix = [cols.index(f"{p}_{j}") for j in range(6)]
        trace[p] = data[:, ix].astype(np.float64)
    rows = analyze(trace)
    for r in rows:
        print(_fmt_seg(r))
    a, b, c, d = rows[0], rows[1], rows[2], rows[3]

    def _share(r: dict[str, Any], j: int) -> float:
        mm = np.asarray(r["tcp_mm_by_joint"], dtype=np.float64)
        return float(mm[j] / np.nansum(mm))
    # 0.5 mrad sine -> band RMS 0.5/sqrt(2) = 0.354; segB's +5 ms holds ride on
    # top of the 2 ms period, so they land as ~7 ms gaps in the >6 ms bucket.
    ok = (abs(a["tremor_fpeak_hz"][1] - 8.0) < 1.5
          and 0.25 < a["tremor_rms_mrad"][1] < 0.5
          and 0.25 < a["tremor_err_rms_mrad"][1] < 0.5      # err band catches it too
          and b["gap_2p5_6ms"] + b["gap_gt_6ms"] > 50
          and b["tremor_stall_overlap"] > a["tremor_stall_overlap"])
    if np.isfinite(np.asarray(c["tcp_mm_by_joint"], dtype=np.float64)).all():
        s1, s5 = _share(c, 0), _share(d, 4)
        print(f"attribution: segC J1 share={s1:.2f}  segD J5 share={s5:.2f} (need >0.90)")
        ok &= s1 > 0.9 and s5 > 0.9
    else:
        print("attribution: SKIPPED (frame Jacobian unavailable)")

    # Two marks on the same tick used to crash the segment walker. The
    # zero-length piece is skipped; the later mark (stable sort) owns the
    # samples after that tick.
    dup_marks = [{"tick": 0, "label": "segA", "meta": {"kind": "joint"}},
                 {"tick": 1500, "label": "first", "meta": {"kind": "joint"}},
                 {"tick": 1500, "label": "second", "meta": {"kind": "joint"}}]
    dup = dict(trace)
    dup["marks"] = dup_marks
    dup_rows = analyze(dup)
    dup_labels = [r["label"] for r in dup_rows]
    ok &= dup_labels[:2] == ["segA", "second"]
    print(f"same-tick marks: {dup_labels[:2]} (need segA, second)")

    # Stick injection: J1 holds still for 80 ms every 0.3 s while the command
    # keeps a constant speed, then resumes. Smooth motion of the same command
    # must count 0.
    n_st, dt_st, v_cmd = 900, 0.002, 0.25
    t_st = np.arange(n_st) * dt_st
    q_cmd_j = v_cmd * t_st
    q_hold = q_cmd_j.copy()
    n_injected = 0
    lag = 0.0
    for k in range(1, 6):
        i0 = int(round(k * 0.3 / dt_st))
        i1 = i0 + int(round(0.08 / dt_st))
        if i1 >= n_st - 5:
            break
        q_hold[i0:i1] = q_hold[i0 - 1]
        lag += v_cmd * (i1 - i0) * dt_st
        q_hold[i1:] = q_cmd_j[i1:] - lag
        n_injected += 1
    qd_j = np.full(n_st, v_cmd)
    from utils.motion_trace import stick_slip_events as _sticks
    n_found = len(_sticks(q_hold, qd_j, dt_st))
    n_smooth = len(_sticks(q_cmd_j, qd_j, dt_st))
    print(f"sticks injected={n_injected} found={n_found} smooth={n_smooth}")
    ok &= n_found == n_injected and n_smooth == 0

    # The same series through analyze() on a joint segment.
    qb_st = np.zeros((n_st, 6))
    qm_st = np.zeros((n_st, 6))
    qd_st = np.zeros((n_st, 6))
    qb_st[:, 0] = q_cmd_j
    qm_st[:, 0] = q_hold
    qd_st[:, 0] = v_cmd
    cols_st = trace["cols"]
    data_st = np.full((n_st, len(cols_st)), np.nan, dtype=np.float32)
    for j in range(6):
        data_st[:, cols_st.index(f"q_cmd_{j}")] = qb_st[:, j]
        data_st[:, cols_st.index(f"q_meas_{j}")] = qm_st[:, j]
        data_st[:, cols_st.index(f"qd_cmd_{j}")] = qd_st[:, j]
    st_trace = {"t": t_st, "cols": cols_st, "rate_hz": 1.0 / dt_st,
                "marks": [{"tick": 0, "label": "to_demo_pose/j1", "meta": {"kind": "joint"}}]}
    for i, c in enumerate(cols_st):
        st_trace[c] = data_st[:, i].astype(np.float64)
    for p in ("q_cmd", "qd_cmd", "q_meas"):
        ix = [cols_st.index(f"{p}_{j}") for j in range(6)]
        st_trace[p] = data_st[:, ix].astype(np.float64)
    st_rows = analyze(st_trace)
    st_row = st_rows[0]
    print(f"analyze sticks J1={st_row['stick_count'][0]} "
          f"mean_deg={st_row['track_err_mean_deg'][0]:+.3f}")
    ok &= st_row["stick_count"][0] == n_injected
    ok &= st_row["track_err_mean_deg"][0] < 0.0   # held back: measured lags command
    ok &= all(c == 0 for c in st_row["stick_count"][1:])

    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?")
    ap.add_argument("--compare", metavar="NPZ2")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.npz:
        ap.error("npz path or --selftest required")
    rows = analyze(load_trace(a.npz))
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
    else:
        print(f"segments in {a.npz}:")
        for r in rows:
            print(_fmt_seg(r))
    if a.compare:
        rows_b = analyze(load_trace(a.compare))
        print(compare(rows, rows_b))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
