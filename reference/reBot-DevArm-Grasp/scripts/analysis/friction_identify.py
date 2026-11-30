#!/usr/bin/env python3
"""Identify J1-J6 joint friction from motion_trace.npz with wrist payload RNEA.

Read-only offline analysis tool (never moves the arm and never writes
``config/default.yaml``).

Unlike ``j1_friction_identify.py`` (which reconstructs MIT spring+damper+gravity
torque on J1-only stages), real grasp runs vary ``friction_ff`` / ``inertia_ff``
settings across trials while only ``tau_ff_extra_0`` is recorded. Therefore this
tool uses motor-reported ``tau_meas`` minus payload-aware RNEA inverse dynamics
on analytic ``qd_cmd`` / ``qdd_cmd``:

    r = tau_meas - RNEA_payload(q_meas, qd_cmd, qdd_cmd)

Measured velocity uses ``smoothed_velocity(q_meas, dt)`` (RobStride's reported
``v_meas`` is not rad/s). Direction is keyed by ``sign(qd_cmd)`` to match
runtime ``friction_ff``.

Usage:
    python scripts/analysis/friction_identify.py Log/trace/*_exit.npz \
        --compare-no-payload
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from reBotArm_control_py.dynamics import (  # noqa: E402
    compute_generalized_gravity, compute_inverse_dynamics)
from reBotArm_control_py.kinematics import (  # noqa: E402
    load_robot_model, pad_q_for_model)
from utils.camera_utils import load_config  # noqa: E402
from utils.motion_trace import (  # noqa: E402
    STICK_CMD_EPS_RAD_S, STICK_V_MOVING_RAD_S, STICK_V_NEAR_ZERO_RAD_S,
    load_trace, smoothed_velocity, stick_slip_events)
from utils.payload import apply_payload, parse_payload  # noqa: E402

FC_CMD_PEAK_FRAC = 0.5
VS_MIN_RUN_S = 0.20


def segment_slices(n: int, marks: list[dict[str, Any]]) -> list[tuple[int, int, dict[str, Any]]]:
    """Sort marks by tick and drop zero-length slices."""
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

N_JOINTS = 6
DEFAULT_LABELS = (
    "reobserve",
    "to_pregrasp",
    "to_pregrasp_ptp",
    "visual_servo",
    "descend",
)
V_MIN_CMD_RAD_S = 0.03
MAX_QDD_CMD_RAD_S2 = 1.5
STATIC_MIN_S = 0.2
LOW_N = 200


class NoSegment(RuntimeError):
    """No trace contains a whitelisted non-contact segment with valid samples."""


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    x = float(v)
    return x if np.isfinite(x) else None


def _fmt(v: Optional[float], spec: str = ".3f") -> str:
    return "n/a" if v is None else format(v, spec)


def _fmt_n(v: Optional[float], n: int, spec: str = ".3f") -> str:
    s = _fmt(v, spec)
    if v is not None and n < LOW_N:
        return f"{s}(low-n)"
    return s


def _cat(parts: list[np.ndarray]) -> np.ndarray:
    non_empty = [p for p in parts if len(p)]
    return np.concatenate(non_empty) if non_empty else np.array([], dtype=np.float64)


def _contiguous_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    idx = np.nonzero(mask)[0]
    if idx.size < min_len:
        return np.array([], dtype=np.int64)
    runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    kept = [r for r in runs if len(r) >= min_len]
    return np.concatenate(kept) if kept else np.array([], dtype=np.int64)


def _current_friction_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    ff = cfg.get("robot", {}).get("friction_ff") or {}
    top_en = bool(ff.get("enabled", False))
    out: dict[str, Any] = {"enabled": top_en}
    for j in range(N_JOINTS):
        key = f"j{j + 1}"
        blk = ff.get(key) or {}
        out[key] = {
            "enabled": top_en and bool(blk.get("enabled", key == "j1")),
            "fc_pos_nm": _num(blk.get("fc_pos_nm")),
            "fc_neg_nm": _num(blk.get("fc_neg_nm")),
            "fs_max_nm": _num(blk.get("fs_max_nm")),
            "v_s_rad_s": _num(blk.get("v_s_rad_s")),
            "scale": _num(blk.get("scale")),
        }
    return out


class _DynamicsHelper:
    """Fresh Pinocchio model (optionally with wrist payload) for RNEA and g(q)."""

    def __init__(self, cfg: dict[str, Any], use_payload: bool) -> None:
        self.model = load_robot_model()
        self.data = self.model.createData()
        if use_payload:
            spec = parse_payload(cfg.get("robot", {}).get("payload"))
            self.payload_info = apply_payload(self.model, spec)
        else:
            self.payload_info = {"applied": False}
        self.nq = int(self.model.nq)
        self.nv = int(self.model.nv)

    def rnea_batch(
        self, q6: np.ndarray, qd6: np.ndarray, qdd6: np.ndarray, valid: np.ndarray
    ) -> np.ndarray:
        n = len(q6)
        out = np.full((n, N_JOINTS), np.nan, dtype=np.float64)
        v_buf = np.zeros(self.nv, dtype=np.float64)
        a_buf = np.zeros(self.nv, dtype=np.float64)
        for i in np.nonzero(valid)[0]:
            q_pad = pad_q_for_model(self.model, q6[i], N_JOINTS)
            v_buf[:N_JOINTS] = qd6[i]
            a_buf[:N_JOINTS] = qdd6[i]
            tau = compute_inverse_dynamics(
                self.model, q_pad, v_buf, a_buf, data=self.data
            )
            out[i] = tau[:N_JOINTS]
        return out

    def gravity_batch(self, q6: np.ndarray) -> np.ndarray:
        out = np.empty((len(q6), N_JOINTS), dtype=np.float64)
        for i in range(len(q6)):
            q_pad = pad_q_for_model(self.model, q6[i], N_JOINTS)
            g = compute_generalized_gravity(self.model, q_pad, self.data)
            out[i] = g[:N_JOINTS]
        return out


def _empty_joint_pools() -> list[dict[str, list[np.ndarray]]]:
    return [{"pos": [], "neg": []} for _ in range(N_JOINTS)]


def _summarize_fc_pair(pos_parts: list[np.ndarray], neg_parts: list[np.ndarray]) -> dict[str, Any]:
    pos = _cat(pos_parts)
    neg = _cat(neg_parts)
    fc_pos = float(np.median(pos)) if pos.size else None
    fc_neg = float(np.median(neg)) if neg.size else None
    return {
        "fc_pos_nm": fc_pos,
        "n_fc_pos": int(pos.size),
        "fc_neg_nm": fc_neg,
        "n_fc_neg": int(neg.size),
    }


def identify(
    npz_paths: str | Path | Iterable[str | Path],
    labels: Iterable[str] = DEFAULT_LABELS,
    use_payload: bool = True,
) -> dict[str, Any]:
    """Identify J1-J6 friction parameters across one or more traces."""
    if isinstance(npz_paths, (str, Path)):
        paths = [Path(npz_paths)]
    else:
        paths = [Path(p) for p in npz_paths]
    if not paths:
        raise ValueError("npz_paths must not be empty")

    label_list = tuple(str(lb) for lb in labels)
    label_set = set(label_list)
    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    dyn = _DynamicsHelper(cfg, use_payload=use_payload)

    fc_pool = _empty_joint_pools()
    fs_pool = _empty_joint_pools()
    vs_pool: list[dict[str, list[float]]] = [{"pos": [], "neg": []} for _ in range(N_JOINTS)]
    static_pool: list[list[np.ndarray]] = [[] for _ in range(N_JOINTS)]
    by_file: dict[str, list[dict[str, list[np.ndarray]]]] = {}
    by_label: dict[str, list[dict[str, list[np.ndarray]]]] = {}

    matched_segs = 0
    for path in paths:
        tr = load_trace(path)
        for req in ("q_cmd", "q_meas", "qd_cmd", "tau_meas"):
            if req not in tr:
                raise KeyError(f"{path} is missing required column group {req!r}")
        t = np.asarray(tr["t"], dtype=np.float64)
        segs = [
            (a, b, mk)
            for a, b, mk in segment_slices(len(t), tr["marks"])
            if str(mk.get("label", "")) in label_set
        ]
        if not segs:
            continue
        file_pools = by_file.setdefault(path.name, _empty_joint_pools())

        for a, b, mk in segs:
            lb = str(mk.get("label", ""))
            tt = t[a:b]
            dt = float(np.median(np.diff(tt)))
            if len(tt) < 16 or not (dt > 0.0):
                continue

            qm = np.asarray(tr["q_meas"][a:b, :N_JOINTS], dtype=np.float64)
            qd = np.asarray(tr["qd_cmd"][a:b, :N_JOINTS], dtype=np.float64)
            tm = np.asarray(tr["tau_meas"][a:b, :N_JOINTS], dtype=np.float64)

            finite_row = (
                np.isfinite(qm).all(axis=1)
                & np.isfinite(qd).all(axis=1)
                & np.isfinite(tm).all(axis=1)
            )
            if int(np.sum(finite_row)) < 16:
                continue

            matched_segs += 1
            lbl_pools = by_label.setdefault(lb, _empty_joint_pools())

            qdd_cmd = np.gradient(qd, dt, axis=0)
            v_fd_all = np.stack(
                [smoothed_velocity(qm[:, j], dt) for j in range(N_JOINTS)], axis=1
            )
            valid_rnea = finite_row & np.isfinite(qdd_cmd).all(axis=1)
            tau_rnea = dyn.rnea_batch(qm, qd, qdd_cmd, valid_rnea)
            resid_all = tm - tau_rnea

            qdd_ok = np.isfinite(qdd_cmd).all(axis=1) & (
                np.max(np.abs(qdd_cmd), axis=1) <= MAX_QDD_CMD_RAD_S2
            )

            static_mask = (
                finite_row
                & np.isfinite(v_fd_all).all(axis=1)
                & (np.max(np.abs(qd), axis=1) < 1e-3)
                & (np.max(np.abs(v_fd_all), axis=1) < 0.01)
            )
            min_static_ticks = max(2, int(round(STATIC_MIN_S / dt)))
            static_idx = _contiguous_runs(static_mask, min_static_ticks)
            if static_idx.size:
                g_static = dyn.gravity_batch(qm[static_idx])
                stat_res = tm[static_idx] - g_static
                for j in range(N_JOINTS):
                    col = stat_res[:, j]
                    col = col[np.isfinite(col)]
                    if col.size:
                        static_pool[j].append(col)

            for j in range(N_JOINTS):
                qd_j = qd[:, j]
                qm_j = qm[:, j]
                tm_j = tm[:, j]
                v_fd_j = v_fd_all[:, j]
                r_j = resid_all[:, j]
                fin_qd = np.isfinite(qd_j)
                peak = float(np.max(np.abs(qd_j[fin_qd]))) if np.any(fin_qd) else 0.0
                cmd_thr = max(FC_CMD_PEAK_FRAC * peak, V_MIN_CMD_RAD_S)
                events = stick_slip_events(qm_j, qd_j, dt)

                for dir_name, sign in (("pos", 1.0), ("neg", -1.0)):
                    sel = (
                        (np.sign(qd_j) == sign)
                        & (np.abs(qd_j) >= cmd_thr)
                        & (np.sign(v_fd_j) == sign)
                        & (np.abs(v_fd_j) >= STICK_V_NEAR_ZERO_RAD_S)
                        & qdd_ok
                        & np.isfinite(r_j)
                    )
                    if np.any(sel):
                        vals = r_j[sel] if sign > 0 else -r_j[sel]
                        fc_pool[j][dir_name].append(vals)
                        file_pools[j][dir_name].append(vals)
                        lbl_pools[j][dir_name].append(vals)

                    blk = _dir_block(qd_j, r_j, v_fd_j, tm_j, events, dt, sign, peak)
                    fs_peaks = np.asarray(blk["_fs_peaks"], dtype=np.float64)
                    if fs_peaks.size:
                        fs_pool[j][dir_name].append(fs_peaks)
                    if blk["v_s_rad_s"] is not None:
                        vs_pool[j][dir_name].append(float(blk["v_s_rad_s"]))

    if matched_segs == 0:
        raise NoSegment(
            f"no whitelisted segment ({', '.join(label_list)}) with valid samples "
            f"found across {len(paths)} trace(s)"
        )

    joints_out: dict[str, Any] = {}
    for j in range(N_JOINTS):
        jname = f"J{j + 1}"
        fc_sum = _summarize_fc_pair(fc_pool[j]["pos"], fc_pool[j]["neg"])
        fc_pos = fc_sum["fc_pos_nm"]
        fc_neg = fc_sum["fc_neg_nm"]
        fc_sym = (
            0.5 * (fc_pos + fc_neg)
            if (fc_pos is not None and fc_neg is not None)
            else None
        )
        fc_off = (
            0.5 * (fc_pos - fc_neg)
            if (fc_pos is not None and fc_neg is not None)
            else None
        )

        fs_pos_arr = _cat(fs_pool[j]["pos"])
        fs_neg_arr = _cat(fs_pool[j]["neg"])
        fs_all = _cat([fs_pos_arr, fs_neg_arr])
        vs_pos_list = vs_pool[j]["pos"]
        vs_neg_list = vs_pool[j]["neg"]
        vs_all = vs_pos_list + vs_neg_list
        st_arr = _cat(static_pool[j])

        joints_out[jname] = {
            **fc_sum,
            "fc_sym_nm": fc_sym,
            "fc_offset_nm": fc_off,
            "fs_pos_nm": float(np.median(fs_pos_arr)) if fs_pos_arr.size else None,
            "fs_pos_max_nm": float(np.max(fs_pos_arr)) if fs_pos_arr.size else None,
            "n_fs_pos": int(fs_pos_arr.size),
            "fs_neg_nm": float(np.median(fs_neg_arr)) if fs_neg_arr.size else None,
            "fs_neg_max_nm": float(np.max(fs_neg_arr)) if fs_neg_arr.size else None,
            "n_fs_neg": int(fs_neg_arr.size),
            "fs_nm": float(np.median(fs_all)) if fs_all.size else None,
            "fs_max_nm": float(np.max(fs_all)) if fs_all.size else None,
            "n_fs": int(fs_all.size),
            "v_s_pos_rad_s": float(min(vs_pos_list)) if vs_pos_list else None,
            "v_s_neg_rad_s": float(min(vs_neg_list)) if vs_neg_list else None,
            "v_s_rad_s": float(min(vs_all)) if vs_all else None,
            "v_s_median_rad_s": float(np.median(vs_all)) if vs_all else None,
            "static_resid_median_nm": float(np.median(st_arr)) if st_arr.size else None,
            "n_static": int(st_arr.size),
        }

    by_file_out = {
        fname: {f"J{j + 1}": _summarize_fc_pair(pools[j]["pos"], pools[j]["neg"]) for j in range(N_JOINTS)}
        for fname, pools in by_file.items()
    }
    by_label_out = {
        lb: {f"J{j + 1}": _summarize_fc_pair(pools[j]["pos"], pools[j]["neg"]) for j in range(N_JOINTS)}
        for lb, pools in by_label.items()
    }

    return {
        "source_npz": [str(p.resolve()) for p in paths],
        "labels": list(label_list),
        "matched_segments": matched_segs,
        "model_nq": dyn.nq,
        "model_nv": dyn.nv,
        "payload": dyn.payload_info,
        "thresholds": {
            "fc_cmd_peak_frac": FC_CMD_PEAK_FRAC,
            "v_min_cmd_rad_s": V_MIN_CMD_RAD_S,
            "v_meas_min_rad_s": STICK_V_NEAR_ZERO_RAD_S,
            "max_qdd_cmd_rad_s2": MAX_QDD_CMD_RAD_S2,
            "static_min_s": STATIC_MIN_S,
            "low_n": LOW_N,
        },
        "current_config": _current_friction_cfg(cfg),
        "joints": joints_out,
        "by_file": by_file_out,
        "by_label": by_label_out,
    }


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _default_json_path(paths: list[Path]) -> Path:
    if len(paths) == 1:
        name = f"friction_identify_{paths[0].stem}.json"
    else:
        name = f"friction_identify_{paths[0].stem}_{paths[-1].stem}.json"
    return paths[0].parent / name


def _print_group_table(title: str, grouped: dict[str, dict[str, Any]]) -> None:
    print(f"\n[{title}]")
    hdr = f"{'group':<30}" + "".join(f" | {'J' + str(j + 1) + ' + / -':<15}" for j in range(N_JOINTS))
    print(hdr)
    for gname, jmap in grouped.items():
        cells = []
        for j in range(N_JOINTS):
            d = jmap[f"J{j + 1}"]
            p = _fmt(d["fc_pos_nm"])
            m = _fmt(d["fc_neg_nm"])
            cells.append(f"{p}/{m:<7}"[:15].ljust(15))
        print(f"{gname:<30}" + "".join(f" | {c}" for c in cells))


def print_report(
    res: dict[str, Any], no_payload_res: Optional[dict[str, Any]] = None
) -> None:
    print(f"model nq={res['model_nq']} nv={res['model_nv']} | payload={res['payload']}")
    print(f"traces={len(res['source_npz'])} matched_segments={res['matched_segments']} labels={res['labels']}")
    print(
        f"{'Joint':<5} | {'cfg(en,sc,fc+/fc-)':<24} | {'fc+ (n)':<17} | {'fc- (n)':<17} | "
        f"{'sym':>6} {'off':>7} | {'Fs(max)':<13} | {'v_s(med)':<13} | {'static(n)'}"
    )
    cfg = res["current_config"]
    for j in range(N_JOINTS):
        jname = f"J{j + 1}"
        d = res["joints"][jname]
        c = cfg[f"j{j + 1}"]
        en = "on" if c["enabled"] else "off"
        sc = _fmt(c["scale"], ".2f")
        cfg_s = f"{en},{sc},{_fmt(c['fc_pos_nm'],'.2f')}/{_fmt(c['fc_neg_nm'],'.2f')}"
        fcp = f"{_fmt_n(d['fc_pos_nm'], d['n_fc_pos'])}({d['n_fc_pos']})"
        fcn = f"{_fmt_n(d['fc_neg_nm'], d['n_fc_neg'])}({d['n_fc_neg']})"
        fs_s = f"{_fmt(d['fs_nm'])}({_fmt(d['fs_max_nm'])})" if d["n_fs"] else "n/a"
        vs_s = f"{_fmt(d['v_s_rad_s'])}({_fmt(d['v_s_median_rad_s'])})" if d["v_s_rad_s"] is not None else "n/a"
        st_s = f"{_fmt(d['static_resid_median_nm'], '+.3f')}({d['n_static']})" if d["n_static"] else "n/a"
        print(
            f"{jname:<5} | {cfg_s:<24} | {fcp:<17} | {fcn:<17} | "
            f"{_fmt(d['fc_sym_nm']):>6} {_fmt(d['fc_offset_nm'],'+.3f'):>7} | {fs_s:<13} | {vs_s:<13} | {st_s}"
        )

    if no_payload_res is not None:
        print("\n[payload delta: with_payload - no_payload (N·m)]")
        print(f"{'Joint':<5} | {'d_fc+':>8} | {'d_fc-':>8} | {'d_static':>9}")
        for j in range(N_JOINTS):
            jname = f"J{j + 1}"
            a = res["joints"][jname]
            b = no_payload_res["joints"][jname]
            dp = (a["fc_pos_nm"] - b["fc_pos_nm"]) if (a["fc_pos_nm"] is not None and b["fc_pos_nm"] is not None) else None
            dn = (a["fc_neg_nm"] - b["fc_neg_nm"]) if (a["fc_neg_nm"] is not None and b["fc_neg_nm"] is not None) else None
            ds = (a["static_resid_median_nm"] - b["static_resid_median_nm"]) if (a["static_resid_median_nm"] is not None and b["static_resid_median_nm"] is not None) else None
            print(f"{jname:<5} | {_fmt(dp, '+.3f'):>8} | {_fmt(dn, '+.3f'):>8} | {_fmt(ds, '+.3f'):>9}")

    _print_group_table("by_file (fc+ / fc-)", res["by_file"])
    _print_group_table("by_label (fc+ / fc-)", res["by_label"])
    print("\nNot written into default.yaml; operator decides.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npz", nargs="+", help="motion_trace.npz path(s)")
    ap.add_argument(
        "--labels",
        default=",".join(DEFAULT_LABELS),
        help="comma-separated segment labels (default: non-contact grasp segments)",
    )
    ap.add_argument("--no-payload", action="store_true", help="disable wrist payload injection")
    ap.add_argument(
        "--compare-no-payload",
        action="store_true",
        help="also run without payload and print delta table",
    )
    ap.add_argument("--json", type=Path, default=None, help="optional JSON output path")
    args = ap.parse_args(argv)

    labels = tuple(s.strip() for s in args.labels.split(",") if s.strip())
    paths = [Path(p) for p in args.npz]
    try:
        res = identify(paths, labels=labels, use_payload=not args.no_payload)
        no_pay = (
            identify(paths, labels=labels, use_payload=False)
            if args.compare_no_payload and not args.no_payload
            else None
        )
    except (NoSegment, FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print_report(res, no_payload_res=no_pay)
    payload_out: dict[str, Any] = dict(res)
    if no_pay is not None:
        payload_out["no_payload_compare"] = {
            jname: {
                "fc_pos_nm": no_pay["joints"][jname]["fc_pos_nm"],
                "fc_neg_nm": no_pay["joints"][jname]["fc_neg_nm"],
                "static_resid_median_nm": no_pay["joints"][jname]["static_resid_median_nm"],
            }
            for jname in (f"J{j + 1}" for j in range(N_JOINTS))
        }
    out_path = args.json if args.json is not None else _default_json_path(paths)
    out_path.write_text(
        json.dumps(_clean_json(payload_out), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
