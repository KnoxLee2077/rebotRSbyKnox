#!/usr/bin/env python3
"""Identify J1 friction from a motion_trace.npz. Does not move the arm.

Only segments whose label ends with ``/j1`` are used: the other joints are
held, so J1's torque is not mixed with a simultaneous arm move.

Per sample the torque the MIT law was applying at J1 is

    tau_app = kp1*(q_cmd - q_meas) + kd1*(qd_cmd - v_fd) + g1

kp1/kd1 come from ``rebotarm_rs.yaml`` joint1 MIT (not hardcoded). v_fd is a
smoothed finite difference of q_meas — RobStride's reported velocity is not
rad/s (JointGroup.get_velocities). g1 is official compute_generalized_gravity;
J1 is the vertical axis, so g1 should come out near 0. Motor tau_meas is
printed beside this and is not used to set the numbers.

Fc  — median |tau_app| where |qd_cmd| > FC_CMD_PEAK_FRAC of that segment's
      peak |qd_cmd| (the sliding part of the move).
Fs  — median of the per-stick peaks of |tau_app| (the torque just before the
      joint breaks loose). The max of those peaks is printed too.
v_s — lowest |qd_cmd| inside a continuous-motion run. A run qualifies only
      when it is at least VS_MIN_RUN_S long, smoothed measured speed stays
      above STICK_V_MOVING_RAD_S, and it contains no stick event. VS_MIN_RUN_S
      is shorter than the ~0.3 s stick period on the 20261112 rig (2.5–3 Hz)
      and longer than one slip spike, so a single breakaway is not
      "continuous". No such run → v_s is null.

Positive and negative command directions are separate. The json is written
next to the npz. It is not copied into default.yaml; the operator does that
after looking at the numbers.

    python scripts/analysis/j1_friction_identify.py Log/ik/<stamp>/motion_trace.npz
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from utils.camera_utils import load_config  # noqa: E402
from utils.motion_trace import (  # noqa: E402
    STICK_CMD_EPS_RAD_S, STICK_V_MOVING_RAD_S, load_trace, smoothed_velocity,
    stick_slip_events)

# |qd_cmd| above this fraction of the segment peak counts as sliding.
FC_CMD_PEAK_FRAC = 0.5
# See module docstring. Continuous motion must last at least this long.
VS_MIN_RUN_S = 0.20


class NoJ1Segment(RuntimeError):
    """The trace has no J1-only stage, so friction would be contaminated."""


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    x = float(v)
    if not np.isfinite(x):
        return None
    return x


def load_joint1_mit(yaml_path: Optional[Path] = None) -> tuple[float, float, Path]:
    """kp, kd of joint1 from the RS hardware yaml. Runtime code reads the
    same numbers off the motor group; this script has no live group."""
    if yaml_path is None:
        cfg = load_config(PROJECT_ROOT / "config/default.yaml")
        root = Path(cfg.get("robot", {}).get("repo_root", "../reBotArm_control_py"))
        if not root.is_absolute():
            root = (PROJECT_ROOT / root).resolve()
        yaml_path = root / "config" / "rebotarm_rs.yaml"
    hw = load_config(yaml_path)
    for joint in hw.get("joints") or []:
        if joint.get("name") == "joint1":
            mit = joint.get("MIT") or {}
            return float(mit["kp"]), float(mit["kd"]), yaml_path
    raise KeyError(f"joint1 MIT block not in {yaml_path}")


def segment_slices(n: int, marks: list[dict[str, Any]]) -> list[tuple[int, int, dict[str, Any]]]:
    """Same bound rule as motion_trace_report.analyze: sort by tick, drop
    a zero-length piece when two marks share a tick."""
    idx = sorted(((int(m["tick"]), m) for m in marks if 0 <= int(m["tick"]) <= n),
                 key=lambda x: x[0])
    bounds = [(0, {"label": "pre", "meta": {}})] + idx if (not idx or idx[0][0] > 0) else idx
    bounds = bounds + [(n, None)]
    out = []
    for (a, mk), (b, _nxt) in zip(bounds, bounds[1:]):
        if mk is None or b - a < 16:
            continue
        out.append((a, b, mk))
    return out


def applied_torque(q_cmd: np.ndarray, q_meas: np.ndarray, qd_cmd: np.ndarray,
                   v_fd: np.ndarray, kp: float, kd: float, g1: np.ndarray) -> np.ndarray:
    """MIT torque at J1: spring + damper + gravity. v_fd is measured dq/dt."""
    return (kp * (q_cmd - q_meas) + kd * (qd_cmd - v_fd) + g1)


class _Gravity:
    def __init__(self) -> None:
        from reBotArm_control_py.dynamics import compute_generalized_gravity
        from reBotArm_control_py.kinematics import load_robot_model, pad_q_for_model
        self._g = compute_generalized_gravity
        self.model = load_robot_model()
        self.data = self.model.createData()
        self._pad = pad_q_for_model

    def g1(self, q6: np.ndarray) -> np.ndarray:
        out = np.empty(len(q6), dtype=np.float64)
        for i in range(len(q6)):
            q = self._pad(self.model, np.asarray(q6[i], dtype=np.float64), 6)
            out[i] = float(self._g(self.model, q, self.data)[0])
        return out


def _continuous_min_speed(qd: np.ndarray, v_fd: np.ndarray,
                          events: list[tuple[int, int]], dt: float, sign: float) -> Optional[float]:
    stuck = np.zeros(len(qd), dtype=bool)
    for a, b in events:
        stuck[a:b] = True
    want = np.sign(qd) == sign
    moving = (want & (np.abs(v_fd) >= STICK_V_MOVING_RAD_S)
              & (np.abs(qd) > STICK_CMD_EPS_RAD_S) & ~stuck)
    need = max(2, int(round(VS_MIN_RUN_S / dt)))
    best: Optional[float] = None
    i, n = 0, len(moving)
    while i < n:
        if not moving[i]:
            i += 1
            continue
        j = i + 1
        while j < n and moving[j]:
            j += 1
        if j - i >= need:
            m = float(np.min(np.abs(qd[i:j])))
            best = m if best is None else min(best, m)
        i = j
    return best


def _dir_block(qd: np.ndarray, tau: np.ndarray, v_fd: np.ndarray, tau_meas: np.ndarray,
               events: list[tuple[int, int]], dt: float, sign: float,
               peak: float) -> dict[str, Any]:
    sel = (np.sign(qd) == sign) & (np.abs(qd) > FC_CMD_PEAK_FRAC * peak)
    vals = np.abs(tau[sel])
    vals = vals[np.isfinite(vals)]
    tm = np.abs(tau_meas[sel]) if tau_meas is not None else np.array([])
    tm = tm[np.isfinite(tm)] if tm.size else tm
    peaks: list[float] = []
    for a, b in events:
        if b <= a:
            continue
        med = float(np.median(qd[a:b]))
        if np.sign(med) != sign:
            continue
        piece = np.abs(tau[a:b])
        piece = piece[np.isfinite(piece)]
        if piece.size:
            peaks.append(float(np.max(piece)))
    return {
        "fc_nm": float(np.median(vals)) if vals.size else None,
        "n_fc": int(vals.size),
        "fs_nm": float(np.median(peaks)) if peaks else None,
        "fs_max_nm": float(np.max(peaks)) if peaks else None,
        "n_fs": len(peaks),
        "v_s_rad_s": _continuous_min_speed(qd, v_fd, events, dt, sign),
        "tau_meas_median_nm": float(np.median(tm)) if tm.size else None,
        "_fc_samples": vals,
        "_fs_peaks": peaks,
    }


def identify(npz_path: str | Path) -> dict[str, Any]:
    path = Path(npz_path)
    trace = load_trace(path)
    if "q_cmd" not in trace or "q_meas" not in trace or "qd_cmd" not in trace:
        raise RuntimeError(f"{path} is missing q_cmd/q_meas/qd_cmd columns")
    n = len(trace["t"])
    segs = [(a, b, mk) for a, b, mk in segment_slices(n, trace["marks"])
            if str(mk.get("label", "")).endswith("/j1")]
    if not segs:
        raise NoJ1Segment(
            f"{path.name} has no segment whose label ends with /j1; "
            "refusing to mix J1 friction with other joints moving")
    kp, kd, yaml_path = load_joint1_mit()
    grav = _Gravity()
    rows = []
    pool_fc = {"pos": [], "neg": []}
    pool_fs = {"pos": [], "neg": []}
    vs_pool = {"pos": [], "neg": []}
    g_abs: list[float] = []
    for a, b, mk in segs:
        qc = trace["q_cmd"][a:b, 0]
        qm = trace["q_meas"][a:b]
        qd = trace["qd_cmd"][a:b, 0]
        tm = trace["tau_meas"][a:b, 0] if "tau_meas" in trace else np.full(b - a, np.nan)
        tt = trace["t"][a:b]
        dt = float(np.median(np.diff(tt)))
        finite = np.isfinite(qm[:, 0]) & np.isfinite(qc) & np.isfinite(qd)
        if int(np.sum(finite)) < 16 or not (dt > 0.0):
            continue
        # Gravity on the measured pose. Missing samples stay out of the medians.
        g_all = grav.g1(qm)
        v_fd = smoothed_velocity(qm[:, 0], dt)
        tau = applied_torque(qc, qm[:, 0], qd, v_fd, kp, kd, g_all)
        events = stick_slip_events(qm[:, 0], qd, dt)
        peak = float(np.max(np.abs(qd[np.isfinite(qd)]))) if np.any(np.isfinite(qd)) else 0.0
        g_abs.extend(np.abs(g_all[finite]).tolist())
        block = {}
        for name, sign in (("pos", 1.0), ("neg", -1.0)):
            d = _dir_block(qd, tau, v_fd, tm, events, dt, sign, peak if peak > 0 else 0.0)
            pool_fc[name].append(d.pop("_fc_samples"))
            pool_fs[name].append(np.asarray(d.pop("_fs_peaks"), dtype=np.float64))
            if d["v_s_rad_s"] is not None:
                vs_pool[name].append(d["v_s_rad_s"])
            block[name] = d
        rows.append({
            "label": mk.get("label"),
            "ticks": int(b - a),
            "dur_s": float(tt[-1] - tt[0]),
            "dt_s": dt,
            "n_sticks": len(events),
            "g1_abs_median_nm": float(np.median(np.abs(g_all[finite]))),
            "pos": block["pos"],
            "neg": block["neg"],
        })
    if not rows:
        raise NoJ1Segment(f"{path.name}: /j1 segments had no finite J1 samples")

    def _cat(parts: list[np.ndarray]) -> np.ndarray:
        parts = [p for p in parts if len(p)]
        return np.concatenate(parts) if parts else np.array([])

    summary: dict[str, Any] = {}
    for name in ("pos", "neg"):
        fc_s, fs_s = _cat(pool_fc[name]), _cat(pool_fs[name])
        summary[f"fc_{name}_nm"] = float(np.median(fc_s)) if fc_s.size else None
        summary[f"n_fc_{name}"] = int(fc_s.size)
        summary[f"fs_{name}_nm"] = float(np.median(fs_s)) if fs_s.size else None
        summary[f"fs_{name}_max_nm"] = float(np.max(fs_s)) if fs_s.size else None
        summary[f"n_fs_{name}"] = int(fs_s.size)
        summary[f"v_s_{name}_rad_s"] = float(min(vs_pool[name])) if vs_pool[name] else None
    vs_vals = [summary["v_s_pos_rad_s"], summary["v_s_neg_rad_s"]]
    vs_vals = [v for v in vs_vals if v is not None]
    fs_vals = [summary["fs_pos_nm"], summary["fs_neg_nm"]]
    fs_vals = [v for v in fs_vals if v is not None]
    summary["v_s_rad_s"] = float(min(vs_vals)) if vs_vals else None
    summary["fs_max_nm"] = float(max(fs_vals)) if fs_vals else None
    summary["g1_abs_median_nm"] = float(np.median(g_abs)) if g_abs else None
    result = {
        "source_npz": str(path.resolve()),
        "gains_yaml": str(yaml_path),
        "kp_nm_per_rad": kp,
        "kd_nm_s_per_rad": kd,
        "fc_cmd_peak_frac": FC_CMD_PEAK_FRAC,
        "vs_min_run_s": VS_MIN_RUN_S,
        **summary,
        "segments": rows,
    }
    return result


def _fmt(v: Optional[float], spec: str = ".3f") -> str:
    return "n/a" if v is None else format(v, spec)


def write_result(path: Path, result: dict[str, Any]) -> Path:
    out = path.parent / "j1_friction.json"
    # drop nothing; values are plain floats / None / lists of those
    def clean(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    out.write_text(json.dumps(clean(result), indent=2, ensure_ascii=False) + "\n")
    return out


def print_report(result: dict[str, Any]) -> None:
    print(f"source {result['source_npz']}")
    print(f"gains  kp={result['kp_nm_per_rad']} kd={result['kd_nm_s_per_rad']}  "
          f"({result['gains_yaml']})")
    print(f"g1 |median| {_fmt(result['g1_abs_median_nm'])} N·m  "
          "(J1 is the vertical axis; expect near 0)")
    print(f"{'segment':<22} {'dir':<4} {'n_fc':>6} {'Fc':>8} {'n_fs':>5} "
          f"{'Fs':>8} {'Fs_max':>8} {'v_s':>8} {'|tau_meas|':>10}")
    for row in result["segments"]:
        for name, label in (("pos", "+"), ("neg", "-")):
            d = row[name]
            if d["n_fc"] == 0 and d["n_fs"] == 0:
                continue
            print(f"{row['label']:<22} {label:<4} {d['n_fc']:6d} {_fmt(d['fc_nm']):>8} "
                  f"{d['n_fs']:5d} {_fmt(d['fs_nm']):>8} {_fmt(d['fs_max_nm']):>8} "
                  f"{_fmt(d['v_s_rad_s']):>8} {_fmt(d['tau_meas_median_nm']):>10}")
    print("suggested friction_ff.j1  (not written into default.yaml):")
    print(f"  fc_pos_nm: { _fmt(result['fc_pos_nm']) }   n={result['n_fc_pos']}")
    print(f"  fc_neg_nm: { _fmt(result['fc_neg_nm']) }   n={result['n_fc_neg']}")
    print(f"  fs_max_nm: { _fmt(result['fs_max_nm']) }   "
          f"(larger of the two median Fs; peaks were "
          f"+{_fmt(result['fs_pos_max_nm'])} / -{_fmt(result['fs_neg_max_nm'])})")
    print(f"  v_s_rad_s: { _fmt(result['v_s_rad_s']) }   "
          f"(+{_fmt(result['v_s_pos_rad_s'])} / -{_fmt(result['v_s_neg_rad_s'])})")
    print("tau_meas is a cross-check only and is not one of the suggested values.")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npz")
    args = ap.parse_args(argv)
    try:
        result = identify(args.npz)
    except (NoJ1Segment, RuntimeError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print_report(result)
    out = write_result(Path(args.npz), result)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
