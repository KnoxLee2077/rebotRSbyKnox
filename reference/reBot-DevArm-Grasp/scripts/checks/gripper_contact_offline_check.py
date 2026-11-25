"""Offline check for the gripper contact estimator + Layer-0 measurement.

Two jobs, one file:

1) CODE CORRECTNESS (default): synthetic close traces are replayed through
   BOTH the old firmware-vel stall rule (replica of the driver's previous
   `moved and |vel| < _stall_vel`) and utils/gripper_contact.py's
   GripperContactEstimator, in the driver's own branch order (hard-stop
   first). The confusion table shows false contacts / misses / delays per
   scenario. Synthetic traces only prove the code implements the spec —
   they CANNOT prove the spec fits the hardware.

2) LAYER-0 MEASUREMENT (the real gate): per-series statistics that size
   the detector — fresh update rate, exact-repeat ratio, encoder
   quantization step, free-close speed baseline — plus labelled replay.
   Runs on the synthetic set now and on real recordings later:
     python scripts/checks/gripper_contact_offline_check.py --npz Log/trace/<run>.npz
     python scripts/checks/gripper_contact_offline_check.py --csv file.csv --sweep
   npz = motion_trace dump (t + grip_pos columns). csv = header
   `t,pos[,torq][,contact]`; `contact`=1 marks ground-truth contact ticks
   (first such tick is the label). --sweep replays every given trace over a
   drop_ratio x confirm_s grid and reports misses / false contacts /
   mean delay per cell — pick min delay at zero misses, then write those
   values AND their source logs into config/default.yaml's contact block.

Exit 0 = all code-correctness assertions pass; 1 = failure; 2 = bad args.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.gripper_contact import GripperContactEstimator  # noqa: E402

DT = 0.002            # nominal 500 Hz tick
START = 2.0           # close start pos (test frame, open_sign=+1)
OPEN_SIGN = 1.0
HARD_STOP = 0.05
STARTUP_DIST = 0.30   # old rule's moved gate
STALL_VEL = 0.05      # old rule's firmware-vel threshold

NEW_DEFAULTS = dict(close_torque=1.5)


# ---------------------------------------------------------------------------
# replay harness — mirrors the driver's branch order (hard stop FIRST)
# ---------------------------------------------------------------------------

def simulate(seq, est: Optional[GripperContactEstimator] = None,
             start_pos: float = START):
    """Replay (pos, vel_reported, torq, fresh, dt) ticks.

    Returns {old: (t, verdict)|None, new: (t, verdict)|None,
             unknown: (t)|None, est}. Verdicts are 'contact'|'empty'|'unknown';
    first verdict per rule wins, same as the driver's latching branches.
    """
    old_v = new_v = unk_v = None
    if est is not None:
        est.reset(start_pos, OPEN_SIGN, HARD_STOP)
    for i, (pos, vel, tq, fresh, dt) in enumerate(seq):
        t = i * DT
        moved = abs(pos - start_pos) >= STARTUP_DIST
        at_hs = OPEN_SIGN * pos < OPEN_SIGN * HARD_STOP
        if old_v is None:
            if moved and at_hs:
                old_v = (t, "empty")
            elif moved and abs(vel) < STALL_VEL:
                old_v = (t, "contact")
        if est is not None:
            if moved and at_hs:
                if new_v is None:
                    new_v = (t, "empty")       # driver checks hard stop first
            else:
                v = est.update(pos, tq, dt, fresh)
                if v == "unknown" and unk_v is None:
                    unk_v = t
                elif v == "contact" and new_v is None:
                    new_v = (t, "contact")
    return {"old": old_v, "new": new_v, "unknown": unk_v, "est": est}


# ---------------------------------------------------------------------------
# synthetic scenarios — each returns (name, seq, truth, expect_note)
# ---------------------------------------------------------------------------

def _rigid(stop_pos=0.8, t_stop=1.2, speed=-1.0, noise=0.002, dur=2.4,
           vel_mode="true", seed=1, start=START):
    """Close toward 0, stop dead at stop_pos at t_stop.
    vel_mode: true=real vel; zero=reports 0; dropout=4% ticks read 0 while
    moving; stuck=keeps reporting motion after the stop."""
    rng = np.random.default_rng(seed)
    seq = []
    for i in range(int(dur / DT)):
        t = i * DT
        moving = t < t_stop
        pos = stop_pos if not moving else max(stop_pos, start + speed * t)
        pos += float(rng.normal(0.0, noise))
        v = speed if moving else 0.0
        if vel_mode == "zero":
            v = 0.0
        elif vel_mode == "dropout" and moving and rng.random() < 0.04:
            v = 0.0
        elif vel_mode == "stuck" and not moving:
            v = -0.30
        seq.append((pos, v, 0.0, True, DT))
    return seq


def _wide_object():
    # Contact after 0.15 rad of travel — under the old 0.30 moved gate.
    return _rigid(stop_pos=0.45, t_stop=0.35, start=0.6, dur=1.4)


def _empty_grasp():
    return _rigid(stop_pos=0.01, t_stop=2.0, speed=-1.0, dur=2.6)


def _vel_lies_zero():
    # pos keeps moving the whole window; firmware vel is stuck at 0.
    seq = _rigid(stop_pos=0.5, t_stop=9.9, speed=-0.8, dur=1.8, vel_mode="true")
    return [(p, 0.0, tq, fr, dt) for p, _, tq, fr, dt in seq]


def _soft_creep():
    rng = np.random.default_rng(5)
    seq = []
    for i in range(int(2.4 / DT)):
        t = i * DT
        pos = START - t if t < 1.2 else 0.8 + 0.1 * float(np.exp(-(t - 1.2) / 0.08))
        pos += float(rng.normal(0.0, 0.002))
        seq.append((pos, -1.0 if t < 1.2 else -0.2 * np.exp(-(t - 1.2) / 0.08),
                    0.0, True, DT))
    return seq


def _glitch():
    seq = _rigid()
    p, v, tq, fr, dt = seq[300]
    seq[300] = (p + 0.1, v, tq, fr, dt)
    return seq


def _freeze(frozen_vel=-1.0):
    """250 ms exact-repeat mid-travel; cached vel stays at `frozen_vel`."""
    rng = np.random.default_rng(4)
    seq = []
    pos = START
    for i in range(int(2.6 / DT)):
        t = i * DT
        if 0.6 <= t < 0.85:
            seq.append((pos, frozen_vel, 0.0, True, DT))   # replayed tuple
            continue
        tt = t - 0.25 if t >= 0.85 else t
        pos = 0.8 if tt >= 1.2 else max(0.8, START - tt)
        seq.append((pos + float(rng.normal(0, 0.002)),
                    -1.0 if tt < 1.2 else 0.0, 0.0, True, DT))
    return seq


def _bit_frozen_stall():
    # Jaw stalls AND the encoder goes perfectly bit-frozen (noise=0).
    return _rigid(noise=0.0)


def _blocked_start():
    rng = np.random.default_rng(3)
    return [(START + float(rng.normal(0, 0.002)), 0.0, 0.0, True, DT)
            for _ in range(800)]


def _dt_jitter():
    seq = _rigid()
    rng = np.random.default_rng(8)
    for k in range(0, len(seq), 97):
        p, v, tq, fr, _ = seq[k]
        seq[k] = (p, v, tq, fr, 0.09)
    for k in range(50, len(seq), 211):
        p, v, tq, fr, _ = seq[k]
        seq[k] = (p, v, tq, fr, 0.0)
    return seq


# (name, seq, start_pos, note)
SCENARIOS = [
    ("rigid_contact",   _rigid(),                    START, "real stop at 1.200s"),
    ("wide_object",     _wide_object(),              0.6,   "stop at 0.350s, moved 0.15 < old gate"),
    ("empty_grasp",     _empty_grasp(),              START, "hard stop ~2.0s"),
    ("vel_lies_zero",   _vel_lies_zero(),            START, "vel=0 but pos moving — old rule FP"),
    ("vel_dropout",     _rigid(vel_mode="dropout"),  START, "4% vel dropouts mid-travel"),
    ("vel_stuck",       _rigid(vel_mode="stuck"),    START, "vel reports motion after stop — old rule miss"),
    ("soft_creep",      _soft_creep(),               START, "exp creep after 1.200s"),
    ("pos_glitch",      _glitch(),                   START, "single +0.1 rad tick at 0.600s"),
    ("freeze_vel_kept", _freeze(-1.0),               START, "250 ms repeat, vel honest"),
    ("freeze_vel_0",    _freeze(0.02),               START, "250 ms repeat, cached vel=0.02 — old rule FP"),
    ("blocked_start",   _blocked_start(),            START, "jaw blocked at start"),
    ("bit_frozen_stall", _bit_frozen_stall(),        START, "stall + dead-silent encoder (ambiguity)"),
    ("dt_jitter",       _dt_jitter(),                START, "0/0.09 s dt spikes"),
]


# ---------------------------------------------------------------------------
# Layer-0 measurement — same code path for synthetic and real series
# ---------------------------------------------------------------------------

def analyze_series(t: np.ndarray, pos: np.ndarray) -> dict[str, Any]:
    """Stats that size the detector on a real (t, pos) recording."""
    t = np.asarray(t, float)
    pos = np.asarray(pos, float)
    span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    dpos = np.diff(pos)
    reps = dpos == 0.0
    nz = np.abs(dpos[dpos != 0.0])
    med_dt = float(np.median(np.diff(t))) if len(t) > 1 else np.nan
    # per-tick diffs are noise-dominated; measure speed over a ~25 ms hop
    w = max(1, int(round(0.025 / med_dt))) if np.isfinite(med_dt) and med_dt > 0 else 1
    hop = np.abs(pos[w:] - pos[:-w]) / np.maximum(t[w:] - t[:-w], 1e-9)
    free = hop[hop >= 0.2]
    return {
        "n": len(t), "span_s": span, "med_dt_ms": med_dt * 1e3,
        "repeat_ratio": float(np.mean(reps)) if len(reps) else np.nan,
        "fresh_hz": float(np.count_nonzero(~reps) / span) if span > 0 else np.nan,
        "quant_step": float(nz.min()) if len(nz) else 0.0,
        "quant_med": float(np.median(nz)) if len(nz) else 0.0,
        "free_speed_med": float(np.median(free)) if len(free) else np.nan,
        "free_speed_n": int(len(free)),
    }


def _print_stats(name: str, st: dict[str, Any]) -> None:
    print(f"  {name:<18} n={st['n']:<6} span={st['span_s']:5.2f}s "
          f"repeat={st['repeat_ratio']*100:5.1f}% fresh~{st['fresh_hz']:6.1f}Hz "
          f"quant(min/med)={st['quant_step']:.5f}/{st['quant_med']:.5f} "
          f"v_free={st['free_speed_med']:.3f} ({st['free_speed_n']} samples)")


# ---------------------------------------------------------------------------
# real-trace loading
# ---------------------------------------------------------------------------

def load_npz_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    from utils.motion_trace import load_trace
    tr = load_trace(path)
    if "grip_pos" not in tr:
        raise ValueError(f"{path}: no grip_pos column (cols={tr['cols']})")
    t = np.asarray(tr["t"], float)
    t = t - t[0]
    return t, np.asarray(tr["grip_pos"], float)


def load_csv_series(path: Path) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    t = np.asarray([float(r["t"]) for r in rows])
    pos = np.asarray([float(r["pos"]) for r in rows])
    label = (np.asarray([float(r["contact"]) for r in rows])
             if rows and "contact" in rows[0] else None)
    t = t - t[0]
    return t, pos, label


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def check_confusion_table() -> bool:
    """Replay all synthetic scenarios; print old-vs-new confusion table and
    assert the code-correctness contract."""
    ok = True
    rows = []
    for name, seq, start_pos, note in SCENARIOS:
        est = GripperContactEstimator(**NEW_DEFAULTS)
        r = simulate(seq, est, start_pos=start_pos)
        t_stop = {"rigid_contact": 1.2, "wide_object": 0.35, "vel_dropout": 1.2,
                  "vel_stuck": 1.2, "pos_glitch": 1.2, "freeze_vel_kept": 1.45,
                  "freeze_vel_0": 1.45, "bit_frozen_stall": 1.2,
                  "soft_creep": 1.2, "dt_jitter": 1.2}.get(name)
        rows.append((name, r, t_stop, note))

    hdr = (f"{'scenario':<18}{'old verdict':<20}{'new verdict':<20}"
           f"{'d_old':>7}{'d_new':>7}  note")
    print(hdr)
    print("-" * len(hdr))
    for name, r, t_stop, note in rows:
        o, n = r["old"], r["new"]

        def fmt(v):
            return f"{v[1]}@{v[0]:.3f}" if v else "none"

        def dly(v):
            return f"{v[0]-t_stop:+.3f}" if v and v[1] == "contact" and t_stop else "-"

        unk = f" unk@{r['unknown']:.3f}" if r["unknown"] is not None else ""
        print(f"{name:<18}{fmt(o):<20}{fmt(n)+unk:<20}{dly(o):>7}{dly(n):>7}  {note}")

        if name == "rigid_contact":
            ok &= r["old"] is not None and r["old"][1] == "contact"
            ok &= r["new"] is not None and r["new"][1] == "contact"
            ok &= r["new"][0] - 1.2 <= 0.30
        elif name == "wide_object":
            ok &= r["old"] is None                       # old gate misses it
            ok &= r["new"] is not None and r["new"][1] == "contact"
        elif name == "empty_grasp":
            ok &= r["old"] is not None and r["old"][1] == "empty"
            ok &= r["new"] is not None and r["new"][1] == "empty"
        elif name == "vel_lies_zero":
            ok &= r["old"] is not None and r["old"][1] == "contact"   # old FP
            ok &= r["new"] is None                                  # new immune
        elif name == "vel_dropout":
            ok &= r["old"] is not None and r["old"][1] == "contact" and r["old"][0] < 1.2
            ok &= r["new"] is not None and abs(r["new"][0] - 1.2) < 0.45
        elif name == "vel_stuck":
            ok &= r["old"] is None                                   # old miss
            ok &= r["new"] is not None and r["new"][1] == "contact"
        elif name == "soft_creep":
            ok &= r["new"] is not None and r["new"][1] == "contact"
            ok &= 0.10 < r["new"][0] - 1.2 < 1.2                    # late, not instant
        elif name == "pos_glitch":
            ok &= r["new"] is not None and abs(r["new"][0] - 1.2) < 0.45
        elif name == "freeze_vel_kept":
            ok &= r["unknown"] is not None and r["unknown"] < 0.90
            ok &= r["new"] is not None and r["new"][1] == "contact"
        elif name == "freeze_vel_0":
            ok &= r["old"] is not None and r["old"][1] == "contact" and r["old"][0] < 0.85  # stale FP
            ok &= r["new"] is not None and r["new"][1] == "contact" and r["new"][0] > 0.85
        elif name == "blocked_start":
            ok &= r["old"] is None and r["new"] is None
        elif name == "bit_frozen_stall":
            ok &= r["old"] is not None and r["old"][1] == "contact"
            ok &= r["new"] is None and r["unknown"] is not None      # honest ambiguity
        elif name == "dt_jitter":
            ok &= r["new"] is not None and r["new"][1] == "contact"
    return ok


def check_layer0_stats() -> bool:
    """Layer-0 stats on the synthetic set — sanity of the measurement code
    itself (same functions run on real traces)."""
    print("\nLayer-0 stats (synthetic set — same code runs on real traces):")
    rigid = _rigid()
    t = np.arange(len(rigid)) * DT
    pos = np.asarray([s[0] for s in rigid])
    st = analyze_series(t, pos)
    _print_stats("rigid_contact", st)
    ok = st["repeat_ratio"] < 0.05 and 0.8 < st["free_speed_med"] < 1.2
    frozen = _rigid(noise=0.0)
    pos2 = np.asarray([s[0] for s in frozen])
    st2 = analyze_series(t, pos2)
    _print_stats("bit_frozen", st2)
    ok &= st2["repeat_ratio"] > 0.3
    return bool(ok)


def check_param_monotonicity() -> bool:
    """Sanity: larger drop_ratio fires earlier-or-equal; larger confirm_s
    fires later-or-equal on the same trace."""
    seq = _rigid()
    times = []
    for dr in (0.15, 0.25, 0.35):
        est = GripperContactEstimator(drop_ratio=dr, **NEW_DEFAULTS)
        r = simulate(seq, est)
        times.append(r["new"][0] if r["new"] else None)
    ok = times[0] is not None and times[2] is not None and times[2] <= times[0]
    times2 = []
    for cf in (0.05, 0.15, 0.30):
        est = GripperContactEstimator(confirm_s=cf, **NEW_DEFAULTS)
        r = simulate(seq, est)
        times2.append(r["new"][0] if r["new"] else None)
    ok &= times2[0] is not None and times2[2] is not None and times2[0] <= times2[2]
    print(f"\nparam monotonicity: drop_ratio t_fire={times}  confirm_s t_fire={times2}")
    return ok


# ---------------------------------------------------------------------------
# real-trace replay + sweep (Layer-0 deliverable path)
# ---------------------------------------------------------------------------

def replay_series(t, pos, torq=None, label_t=None, **est_kw):
    """Replay a real (t,pos[,torq]) series through the estimator.

    Ticks are fed as dt=diff(t); fresh is left to the estimator's own
    repeat check. Returns first 'contact'/'unknown' verdicts."""
    est = GripperContactEstimator(**{**NEW_DEFAULTS, **est_kw})
    est.reset(float(pos[0]), OPEN_SIGN, HARD_STOP)
    contact = unk = None
    for i in range(1, len(t)):
        dt = float(t[i] - t[i - 1])
        v = est.update(float(pos[i]), float(torq[i]) if torq is not None else 0.0,
                       dt, True)
        if v == "unknown" and unk is None:
            unk = float(t[i])
        elif v == "contact" and contact is None:
            contact = float(t[i])
    return {"contact": contact, "unknown": unk, "delay": (contact - label_t) if (contact is not None and label_t is not None) else None, "est": est}


def sweep(traces: list[dict[str, Any]]) -> bool:
    """drop_ratio x confirm_s grid over labeled traces -> miss/false/delay."""
    ratios = [0.15, 0.20, 0.25, 0.30, 0.35]
    confirms = [0.05, 0.10, 0.15, 0.20, 0.30]
    print(f"\n{'drop\\confirm':>12}" + "".join(f"{c:>18}" for c in confirms))
    any_zero_miss = False
    for dr in ratios:
        cells = []
        for cf in confirms:
            miss = false = 0
            delays = []
            for tr in traces:
                r = replay_series(tr["t"], tr["pos"], tr.get("torq"),
                                  tr.get("label_t"), drop_ratio=dr, confirm_s=cf)
                lbl = tr.get("label_t")
                if r["contact"] is None:
                    if lbl is not None:
                        miss += 1          # expected contact never detected
                elif lbl is None or r["contact"] < lbl - 0.15:
                    false += 1             # fired without / far before contact
                else:
                    delays.append(r["contact"] - lbl)
            md = f"{np.mean(delays):.3f}" if delays else "-"
            cells.append(f"m{miss}/f{false}/d{md:>6}")
            if miss == 0 and false == 0:
                any_zero_miss = True
        print(f"{dr:>12.2f}" + "".join(f"{c:>18}" for c in cells))
    print("(m=missed labeled contacts, f=false/early contacts, d=mean delay s)")
    return any_zero_miss


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", type=Path, action="append", default=[],
                    help="motion_trace npz (uses t + grip_pos)")
    ap.add_argument("--csv", type=Path, action="append", default=[],
                    help="csv with t,pos[,torq][,contact] columns")
    ap.add_argument("--sweep", action="store_true",
                    help="drop_ratio x confirm_s sweep over the given traces")
    ap.add_argument("--no-synthetic", action="store_true",
                    help="skip the built-in synthetic suite")
    args = ap.parse_args()

    ok = True
    traces: list[dict[str, Any]] = []
    for p in args.npz:
        t, pos = load_npz_series(p)
        traces.append({"name": p.name, "t": t, "pos": pos, "label_t": None})
        _print_stats(p.name, analyze_series(t, pos))
        r = replay_series(t, pos)
        print(f"  -> replay: contact={r['contact']} unknown={r['unknown']}")
    for p in args.csv:
        t, pos, label = load_csv_series(p)
        lbl = float(t[np.argmax(label > 0.5)]) if label is not None and np.any(label > 0.5) else None
        traces.append({"name": p.name, "t": t, "pos": pos, "label_t": lbl})
        _print_stats(p.name, analyze_series(t, pos))
        r = replay_series(t, pos, label_t=lbl)
        print(f"  -> replay: contact={r['contact']} unknown={r['unknown']} "
              f"label={lbl} delay={r['delay']}")

    if not args.no_synthetic or not traces:
        ok &= check_confusion_table()
        ok &= check_layer0_stats()
        ok &= check_param_monotonicity()

    if args.sweep or (traces and any(tr["label_t"] is not None for tr in traces)):
        ok &= sweep(traces)

    if not ok:
        print("FAILED: see scenario rows above", file=sys.stderr)
        return 1
    print("ALL GRIPPER CONTACT OFFLINE CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
