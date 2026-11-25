#!/usr/bin/env python3
"""Replay J1 stick-slip on the slow mark-segments of a trace under the
open-loop Fc feedforward, and evaluate lever 1 (planning-side re-timing
of the descend command).

Closed-loop integral friction (tau_i) was evaluated here and falsified
(Stribeck negative damping -> reactive integral worsens/keeps stick-slip);
do not re-add.

Model (per 500 Hz tick, joint 1 only):

    I*qdd = kp*(q_cmd - q) + kd*(qd_cmd - qd_fb) + tau_ff + g1 - friction(qd)

kp/kd are joint1's MIT gains read from config/rebotarm_rs.yaml (read-only).
tau_ff is the open-loop feedforward under test: the tanh law in
GraspDriver._j1_friction_extra, clipped to +/-fs_max_nm as on the real
controller.

Two model details are needed before the replay reproduces the measured
stick-slip at all; both are physical, not tuned to the answer:

  * friction is Stribeck, f = Fc + (Fs-Fc)*exp(-|qd|/sv) + b*|qd|, with a
    static branch: |qd| < V_STICK_RAD_S and |T| <= fs_phys pins qd to 0.
    fs_phys is the PHYSICAL static friction of the extended arm (input,
    scanned over --fs-phys); it is intentionally separate from the
    controller-side fs_max_nm clip — the trace only makes sense if the
    physical stiction exceeds the assumed 0.75 N*m.
  * the kd term acts on qd_fb, a first-order lag of the true qd with time
    constant TAU_V_EST_S (the firmware damps on a filtered estimate, not
    the instantaneous derivative).

Baseline gate: the open-loop replay must roughly reproduce the measured
slow-segment stick-slip (the gate segment must show >=1 event and a stuck
fraction in the measured band). If it cannot, the script prints
"MODEL CANNOT REPRODUCE BASELINE" and stops.

Comparison: rows "ff off" / "current fc" x columns seg4/seg6/seg10 + the
fast control segment seg0, reporting events, stuck_frac, err_pp_deg and
overshoot_deg.

Lever 1 (planning side) is evaluated by re-emitting the recorded command
at a shorter duration: warp_command() phase-resamples q_cmd/qd_cmd —
exactly what the planner would output for the same path at a different
duration — so the re-timed rows replay the descend at 0.9/0.8/0.7 s
instead of the fixed 1.5 s. The --fs-scenarios matrix prints the
recorded-duration and re-timed rows per physical-stiction scenario, for
each slow segment plus the fast control segment.

    python scripts/checks/j1_stick_replay_offline_check.py [npz] [--fit]
        [--segs 4,6,10] [--fast-seg 0] [--gate-seg 6]
        [--fs-phys 0.9,1.05,1.2] [--inertia 0.02,0.04,0.08]
        [--fs-scenarios 0.65,0.85,1.05] [--dur 0.9,0.8,0.7]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "analysis"))

from utils.camera_utils import load_config  # noqa: E402
from utils.motion_trace import (  # noqa: E402
    STICK_CMD_EPS_RAD_S, load_trace, stick_slip_events)

from j1_friction_identify import load_joint1_mit  # noqa: E402

DEFAULT_NPZ = PROJECT_ROOT / "Log/trace/20261119-124910_normal.npz"

# Model constants. fs_phys/I are inputs (--fit or explicit CLI); the rest
# are physical model constants documented in the module docstring.
I_FIT = 0.04             # kg m^2, J1 reflected inertia (fitted default)
B_VISCOUS = 0.1          # N m s/rad viscous coefficient
STRIBECK_SV = 0.05       # rad/s, Stribeck width: friction Fc -> Fs as qd -> 0
V_STICK_RAD_S = 0.005    # below this |qd| the joint may stick if |T| <= Fs
TAU_V_EST_S = 0.010      # s, first-order lag of the motor velocity estimate
DEG = 180.0 / np.pi
ENC_STEP_RAD = 3.83e-4   # rad, J1 encoder quantum measured on this trace

# Friction params, filled in main() from config/default.yaml.
FRIC: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 1.0)


def friction_ff(qd_cmd: np.ndarray, fc_pos: float, fc_neg: float, fs: float,
                vs: float, scale: float) -> np.ndarray:
    """Same law as GraspDriver._j1_friction_extra, vectorised for replay.

    raw = scale*fc*tanh(qd/vs); clip to +/-fs. qd==0 -> 0.
    """
    qd = np.asarray(qd_cmd, dtype=np.float64)
    fc = np.where(qd > 0.0, fc_pos, fc_neg)
    raw = scale * fc * np.tanh(qd / vs)
    return np.clip(raw, -fs, fs)


def warp_command(qc: np.ndarray, qdc: np.ndarray, dt: float,
                 dur_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Re-emit a recorded command at a different duration.

    A phase-preserving resample: for a planner profile q(t) = f(t/T) the
    same path at duration T' is f(t/T'), i.e. positions interpolate onto a
    compressed phase grid and velocities scale by T/T'. That is what
    changing ``duration`` in move_to_traj produces for lever 1 — it is not
    just a qd_cmd gain, the position command is re-timed too.
    """
    n = len(qc)
    t_old = n * dt
    if n < 2 or not (t_old > 0.0) or dur_s is None or dur_s <= 0.0:
        return qc, qdc
    scale = t_old / float(dur_s)
    if abs(scale - 1.0) < 1e-9:
        return qc, qdc
    n_new = max(8, int(round(n / scale)))
    phase = np.linspace(0.0, n - 1.0, n_new)
    base = np.arange(n, dtype=np.float64)
    q_new = np.interp(phase, base, qc)
    q_new[0] = qc[0]
    q_new[-1] = qc[-1]
    qd_new = np.interp(phase, base, qdc) * scale
    return q_new, qd_new


def simulate(q_cmd: np.ndarray, qd_cmd: np.ndarray, dt: float,
             tau_ff: np.ndarray, kp: float, kd: float,
             I: float, b: float, fs_phys: float
             ) -> tuple[np.ndarray, np.ndarray]:
    """Replay one segment -> (q_sim, qd_sim). J1 gravity g1 ~ 0 (vertical).

    tau_ff is the (open-loop) extra torque per tick, applied directly.
    """
    fc_pos, fc_neg, _fs_clip, _vs, _sc = FRIC
    n = len(q_cmd)
    q = float(q_cmd[0])
    qd = 0.0
    qd_fb = 0.0
    qs = np.empty(n)
    vs_ = np.empty(n)
    a = min(1.0, dt / TAU_V_EST_S)

    for i in range(n):
        tff = float(tau_ff[i])
        qs[i] = q
        vs_[i] = qd
        qd_fb += (qd - qd_fb) * a
        T = kp * (q_cmd[i] - q) + kd * (qd_cmd[i] - qd_fb) + tff
        if abs(qd) < V_STICK_RAD_S and abs(T) <= fs_phys:
            qd = 0.0
        else:
            s = 1.0 if (qd if qd != 0.0 else T) > 0.0 else -1.0
            fc = fc_pos if s > 0.0 else fc_neg
            f = fc + (fs_phys - fc) * np.exp(-abs(qd) / STRIBECK_SV) + b * abs(qd)
            qd += ((T - s * f) / I) * dt
            if abs(qd) < V_STICK_RAD_S and abs(T) <= fs_phys:
                qd = 0.0
        q += qd * dt
    return qs, vs_


def metrics(q_sim: np.ndarray, q_cmd: np.ndarray, qd_cmd: np.ndarray,
            dt: float) -> dict[str, float]:
    """err peak-to-peak (deg), stick-slip events, stuck fraction while the
    command moves, and max overshoot past q_cmd along the commanded direction
    (deg)."""
    err = q_cmd - q_sim
    ev = stick_slip_events(q_sim, qd_cmd, dt)
    cmd_move = np.abs(qd_cmd) > STICK_CMD_EPS_RAD_S
    stuck_mask = np.zeros(len(q_sim), dtype=bool)
    for a, b in ev:
        stuck_mask[a:b] = True
    n_cmd = int(np.count_nonzero(cmd_move))
    stuck_frac = float(np.count_nonzero(stuck_mask & cmd_move) / n_cmd) if n_cmd else 0.0
    direction = np.sign(q_cmd[-1] - q_cmd[0]) or 1.0
    past = direction * (q_sim - q_cmd)   # >0 means q_sim ahead of q_cmd
    overshoot = float(np.max(past)) * DEG if len(past) else 0.0
    return {
        "err_pp_deg": float((np.max(err) - np.min(err)) * DEG),
        "events": float(len(ev)),
        "stuck_frac": stuck_frac,
        "overshoot_deg": max(0.0, overshoot),
    }


def mark_segments(trace: dict[str, Any]) -> dict[int, tuple]:
    """Segment the trace by mark index: seg k spans
    [marks[k].tick, marks[k+1].tick). Segment 0 covers the pre-first-mark
    head only when no mark sits at tick 0; the convention used for this
    trace is seg N = the segment OPENED by the N-th mark (seg0 -> the first
    sdk_move, the fast -61 deg swing; seg4/seg6/seg10 -> slow moves)."""
    marks = trace["marks"]
    t = trace["t"]
    bounds = [(0, int(marks[0]["tick"]))] if int(marks[0]["tick"]) > 0 else []
    for k, m in enumerate(marks):
        a = int(m["tick"])
        b = int(marks[k + 1]["tick"]) if k + 1 < len(marks) else len(t)
        if b > a:
            bounds.append((a, b))
    out = {}
    # seg index = index of the mark that opened the segment. When an
    # unmarked head exists it is inserted as seg -1.
    for idx, (a, b) in enumerate(bounds):
        seg_i = idx - 1 if int(marks[0]["tick"]) > 0 else idx
        q_c = trace["q_cmd"][a:b, 0]
        qd_c = trace["qd_cmd"][a:b, 0]
        q_m = trace["q_meas"][a:b, 0]
        dt = float(np.median(np.diff(t[a:b]))) if b - a > 1 else 0.002
        label = marks[seg_i]["label"] if seg_i >= 0 else "pre"
        gen = float(trace["gen"][a]) if "gen" in trace else -1.0
        out[seg_i] = (q_c, qd_c, q_m, dt, label, gen)
    return out


def move_segs(segs: dict[int, tuple]) -> list[int]:
    """Segments opened by an sdk_move mark (or, lacking labels, segments
    whose command actually moves)."""
    out = []
    for k, (qc, qdc, _qm, _dt, label, _gen) in segs.items():
        if "move" in str(label) or (k >= 0 and np.max(np.abs(qdc)) > 0.05):
            out.append(k)
    return out


def _replay(segs, g, kp, kd, I, b, fs_phys, mode="current",
            enc=ENC_STEP_RAD, dur_s: float | None = None) -> dict[str, float]:
    """Metrics for one replay. mode: 'off' (no ff) or 'current' (open-loop
    fc clipped to fs_max_nm). dur_s re-emits the command at that duration
    (lever 1)."""
    qc, qdc, _qm, dt, _label, _gen = segs[g]
    if dur_s is not None:
        qc, qdc = warp_command(qc, qdc, dt, dur_s)
    fc_pos, fc_neg, fs, vs, scale = FRIC
    tff = (np.zeros_like(qdc) if mode == "off"
           else friction_ff(qdc, fc_pos, fc_neg, fs, vs, scale))
    qs, _ = simulate(qc, qdc, dt, tff, kp, kd, I, b, fs_phys)
    if enc > 0.0:
        qs = np.round(qs / enc) * enc
    return metrics(qs, qc, qdc, dt)


def _real(segs, g) -> dict[str, float]:
    qc, qdc, qm, dt, _label, _gen = segs[g]
    return metrics(qm, qc, qdc, dt)


def _fit(segs, slow, kp, kd, fs_grid, i_grid, b=B_VISCOUS) -> dict[str, float]:
    """Grid-fit (fs_phys, I) so the CURRENT-ff replay best reproduces the
    measured slow-segment stick-slip (event count + stuck fraction)."""
    real = {g: _real(segs, g) for g in slow}
    best = None
    for fs_p in fs_grid:
        for I in i_grid:
            ev_err = sf_err = 0.0
            for g in slow:
                m = _replay(segs, g, kp, kd, I, b, fs_p)
                ev_err += abs(m["events"] - real[g]["events"])
                sf_err += abs(m["stuck_frac"] - real[g]["stuck_frac"])
            score = ev_err + 20.0 * sf_err
            if best is None or score < best[0]:
                best = (score, fs_p, I)
    _score, fs_p, I = best
    print(f"[fit] fs_phys={fs_p} N*m  I={I} kg m^2  b={b} N m s/rad "
          f"(score={_score:.3f})")
    return {"fs_phys": float(fs_p), "I": float(I), "b": float(b)}


CELL_W = 26


def _fmt_cell(m: dict[str, float]) -> str:
    return (f"ev{m['events']:>3.1f} s{m['stuck_frac']:.2f} "
            f"e{m['err_pp_deg']:.2f} ov{m['overshoot_deg']:.2f}")


def _matrix(segs, slow, fast, kp, kd, I, b, args) -> None:
    """Recorded command vs the lever-1 re-timed command, all under the
    open-loop fc. The fast control segment always runs the recorded
    (unwarped) command — only the descend leg is re-timed."""
    durs = list(args.dur)
    cols = list(slow) + [fast]
    labels = {g: f"seg{g}({segs[g][4]})" for g in cols}
    print("\n== re-timed descend matrix (sim; ev | stuck | err_pp | overshoot) ==")
    for fs_p in args.fs_scenarios:
        print(f"\n-- fs_phys={fs_p:.2f} N*m (I={I} b={b}) --")
        print("  {:<18}".format("scheme") +
              "".join(f"{labels[g]:<{CELL_W}}" for g in cols))
        print("  {:<18}".format("real") +
              "".join(f"{_fmt_cell(_real(segs, g)):<{CELL_W}}" for g in cols))
        rows = [("1.5s fc", None)] + [(f"{d:g}s fc", d) for d in durs]
        for name, dur in rows:
            cells = []
            for g in cols:
                d = None if g == fast else dur
                m = _replay(segs, g, kp, kd, I, b, fs_p, "current", dur_s=d)
                cells.append(f"{_fmt_cell(m):<{CELL_W}}")
            print(f"  {name:<18}" + "".join(cells))


def _run(segs, slow, fast, kp, kd, fs_grid, i_grid, fit_flag, args) -> int:
    if fit_flag:
        fit = _fit(segs, slow, kp, kd, fs_grid, i_grid)
    else:
        fit = {"fs_phys": fs_grid[0], "I": i_grid[min(1, len(i_grid) - 1)],
               "b": B_VISCOUS}
    fs_phys, I, b = fit["fs_phys"], fit["I"], fit["b"]
    print(f"model fs_phys={fs_phys} I={I} b={b} stribeck_sv={STRIBECK_SV} "
          f"v_stick={V_STICK_RAD_S} tau_v={TAU_V_EST_S}\n")

    cols = list(slow) + [fast]
    print("== baseline reproduction (open-loop fc) ==")
    base = {}
    for g in cols:
        m = _replay(segs, g, kp, kd, I, b, fs_phys, "current")
        rm = _real(segs, g)
        base[g] = m
        tag = " (fast)" if g == fast else ""
        print(f"  seg{g}{tag}: sim  {_fmt_cell(m)} | real {_fmt_cell(rm)}")

    # gate + verdict target: the slowest segment that actually sticks on the
    # real trace (seg6-class: the horizontal push-in). Micro-move segments
    # with zero measured events never gate the verdict; if nothing sticks
    # anywhere, fall back to the plain slowest.
    def _med(g):
        qdc = segs[g][1]
        return float(np.median(np.abs(qdc))) if qdc.size else 9.0
    sticking = [g for g in slow if _real(segs, g)["events"] > 0]
    g6 = args.gate_seg if args.gate_seg is not None else min(
        sticking or slow, key=_med)
    if not (base[g6]["events"] >= 1.0 and base[g6]["stuck_frac"] >= 0.02):
        print(f"MODEL CANNOT REPRODUCE BASELINE on seg{g6} "
              f"(sim {_fmt_cell(base[g6])} vs real {_fmt_cell(_real(segs, g6))}); "
              "re-fit with --fit or widen --fs-phys/--inertia. stop.")
        return 2
    print()

    off = {g: _replay(segs, g, kp, kd, I, b, fs_phys, "off")
           for g in cols}
    cur = base

    print("== comparison rows ==")
    print("  {:<26}".format("mode") +
          "".join(f"{'seg' + str(g):<{CELL_W}}" for g in cols))
    print("  {:<26}".format("ff off") +
          "".join(f"{_fmt_cell(off[g]):<{CELL_W}}" for g in cols))
    print("  {:<26}".format("current fc") +
          "".join(f"{_fmt_cell(cur[g]):<{CELL_W}}" for g in cols))

    if not args.no_matrix:
        _matrix(segs, slow, fast, kp, kd, I, b, args)
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    global FRIC
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npz", nargs="?", default=str(DEFAULT_NPZ))
    ap.add_argument("--segs", default=None,
                    help="comma list of slow mark-segment indices "
                         "(default: auto = all sdk_move segments except the "
                         "fastest)")
    ap.add_argument("--fast-seg", type=int, default=None,
                    help="mark-segment index of the fast control segment "
                         "(default: sdk_move segment with max |qd_cmd|)")
    ap.add_argument("--fs-phys", default="0.9,1.05,1.2",
                    help="comma list of physical static friction N*m")
    ap.add_argument("--inertia", default="0.01,0.015,0.02,0.04",
                    help="comma list of J1 reflected inertia kg m^2")
    ap.add_argument("--gate-seg", type=int, default=None,
                    help="override the auto-picked baseline-gate segment")
    ap.add_argument("--dur", type=lambda s: [float(x) for x in s.split(",")],
                    default=[0.9, 0.8, 0.7],
                    help="re-timed descend durations for lever 1 (s)")
    ap.add_argument("--fs-scenarios", dest="fs_scenarios",
                    type=lambda s: [float(x) for x in s.split(",")],
                    default=[0.65, 0.85, 1.05],
                    help="physical stiction N*m scenarios for the matrix")
    ap.add_argument("--no-matrix", action="store_true",
                    help="skip the re-timed fs-scenario matrix")
    ap.add_argument("--fit", action="store_true",
                    help="grid-fit fs_phys and I first")
    args = ap.parse_args(argv)

    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    j1 = (cfg.get("robot", {}).get("friction_ff", {}).get("j1") or {})
    fc_pos = float(j1["fc_pos_nm"]); fc_neg = float(j1["fc_neg_nm"])
    fs = float(j1["fs_max_nm"]); vs = float(j1["v_s_rad_s"])
    scale = float(j1.get("scale", 1.0))
    FRIC = (fc_pos, fc_neg, fs, vs, scale)
    kp, kd, _yp = load_joint1_mit()
    print(f"kp={kp} kd={kd}  friction fc+={fc_pos} fc-={fc_neg} "
          f"fs_max={fs} vs={vs} scale={scale}")

    trace = load_trace(args.npz)
    segs = mark_segments(trace)
    moves = move_segs(segs)
    print("segments (mark-indexed):")
    for k in sorted(segs):
        qc, qdc, _qm, dt, label, gen = segs[k]
        n = len(qc)
        print(f"  seg{k:<3} gen{gen:<4} {label:<9} n={n:<5} "
              f"dq={np.degrees(qc[-1] - qc[0]):+6.1f} deg  "
              f"|qd|max={np.max(np.abs(qdc)):.3f} rad/s"
              + ("  <- move" if k in moves else ""))

    if args.fast_seg is not None:
        fast = args.fast_seg
    else:
        fast = max(moves, key=lambda g: float(np.max(np.abs(segs[g][1]))))
    if args.segs is not None:
        slow = [int(x) for x in args.segs.split(",")]
    else:
        slow = [g for g in moves if g != fast]
    slow = [g for g in slow if g in segs and g != fast]
    if fast not in segs:
        print(f"fast seg {fast} not in trace"); return 2
    print(f"slow segs={slow}  fast seg={fast}")

    fs_grid = [float(x) for x in args.fs_phys.split(",")]
    i_grid = [float(x) for x in args.inertia.split(",")]
    return _run(segs, slow, fast, kp, kd, fs_grid, i_grid, args.fit, args)


if __name__ == "__main__":
    raise SystemExit(main())
