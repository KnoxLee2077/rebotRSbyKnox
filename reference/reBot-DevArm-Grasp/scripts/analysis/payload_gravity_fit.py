#!/usr/bin/env python3
"""Evaluate wrist payload gravity bias and fit payload mass from motion_trace.npz.

Read-only offline analysis tool (never moves the arm).

Usage:
    python scripts/analysis/payload_gravity_fit.py Log/trace/*_exit.npz \
        --mass 0.12 --com 0.08 -0.003 0.045 --fit-mass
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from utils.camera_utils import load_config  # noqa: E402
from utils.motion_trace import load_trace, smoothed_velocity  # noqa: E402
from utils.payload import payload_gravity_delta_regressor  # noqa: E402

_JOINTS = (1, 2, 3, 4)  # J2..J5 (0-based indices)


def load_joint_mit_all(
    yaml_path: Optional[Path] = None, n_joints: int = 6
) -> tuple[np.ndarray, np.ndarray, Path]:
    """Read (kp, kd) arrays for joint1..jointN from the RS hardware yaml."""
    if yaml_path is None:
        cfg = load_config(PROJECT_ROOT / "config/default.yaml")
        root = Path(cfg.get("robot", {}).get("repo_root", "../reBotArm_control_py"))
        if not root.is_absolute():
            root = (PROJECT_ROOT / root).resolve()
        yaml_path = root / "config" / "rebotarm_rs.yaml"
    hw = load_config(yaml_path)
    by_name = {j.get("name"): j for j in (hw.get("joints") or []) if j.get("name")}
    kp = np.empty(n_joints, dtype=np.float64)
    kd = np.empty(n_joints, dtype=np.float64)
    for idx in range(n_joints):
        name = f"joint{idx + 1}"
        jcfg = by_name.get(name)
        if jcfg is None or "MIT" not in jcfg:
            raise KeyError(f"{name} MIT block not in {yaml_path}")
        mit = jcfg["MIT"]
        kp[idx] = float(mit["kp"])
        kd[idx] = float(mit["kd"])
    return kp, kd, yaml_path


def collect_sliding_samples(
    npz_paths: list[Path],
    kp: np.ndarray,
    kd: np.ndarray,
    parent_joint: str = "joint6",
    *,
    max_err_rad: float = 0.05,
    min_run_ticks: int = 300,
    stride: int = 10,
    max_qdd: float = 0.5,
    min_qd_cmd: float = 0.08,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], int]:
    """Extract steady-sliding samples and gravity-delta regressors across traces."""
    from reBotArm_control_py.kinematics import load_robot_model, pad_q_for_model

    model = load_robot_model()
    data = model.createData()
    jid = int(model.getJointId(parent_joint))
    if jid <= 0 or jid >= int(model.njoints):
        raise ValueError(f"Unknown joint {parent_joint!r}")

    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for path in npz_paths:
        tr = load_trace(path)
        t = np.asarray(tr["t"], dtype=np.float64)
        dt = float(np.median(np.diff(t)))
        qc = np.asarray(tr["q_cmd"], dtype=np.float64)
        qm = np.asarray(tr["q_meas"], dtype=np.float64)
        qdc = np.asarray(tr["qd_cmd"], dtype=np.float64)

        ok = (
            np.isfinite(qm).all(axis=1)
            & np.isfinite(qc).all(axis=1)
            & (np.abs(qc - qm).max(axis=1) < max_err_rad)
        )
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            continue
        runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
        for run in runs:
            if len(run) < min_run_ticks:
                continue
            Qc, Qm, Qd = qc[run], qm[run], qdc[run]
            qdd = np.gradient(Qd, dt, axis=0)
            V = np.stack([smoothed_velocity(Qm[:, j], dt) for j in range(6)], axis=1)
            for i in range(0, len(run), stride):
                if float(np.abs(qdd[i]).max()) >= max_qdd:
                    continue
                q_pad = pad_q_for_model(model, Qm[i], 6)
                A = payload_gravity_delta_regressor(model, data, q_pad, jid)[:6, :]
                y = kp * (Qc[i] - Qm[i]) + kd * (Qd[i] - V[i])
                sl = np.abs(Qd[i]) > min_qd_cmd
                samples.append((A, np.sign(Qd[i]), sl, y))
    return samples, len(samples)


def _solve_fc_only(
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    delta_theta: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Fit per-joint Coulomb friction sign only (optionally after subtracting A @ delta_theta)."""
    X_rows: list[list[float]] = []
    Y_vals: list[float] = []
    J_idx: list[int] = []
    for A, sg, sl, y in samples:
        dg = (A @ delta_theta) if delta_theta is not None else None
        for jj, j in enumerate(_JOINTS):
            if not sl[j]:
                continue
            row = [0.0] * len(_JOINTS)
            row[jj] = float(sg[j])
            X_rows.append(row)
            Y_vals.append(float(y[j] - (dg[j] if dg is not None else 0.0)))
            J_idx.append(jj)
    if not Y_vals:
        raise RuntimeError("No sliding samples found matching filter criteria")
    X = np.asarray(X_rows, dtype=np.float64)
    Y = np.asarray(Y_vals, dtype=np.float64)
    J = np.asarray(J_idx, dtype=np.int64)
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ c
    per_joint = {}
    for jj, j in enumerate(_JOINTS):
        sel = J == jj
        per_joint[f"J{j + 1}"] = {
            "n": int(sel.sum()),
            "rms_nm": float(res[sel].std()) if sel.any() else float("nan"),
            "bias_nm": float(res[sel].mean()) if sel.any() else float("nan"),
            "fc_nm": float(c[jj]),
        }
    return {
        "n_obs": int(len(Y)),
        "rms_nm": float(res.std()),
        "per_joint": per_joint,
    }


def _fit_payload(
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    fixed_com: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Fit payload mass (fixed COM) or 4-param [m, m*com] jointly with J2..J5 Fc."""
    X_rows: list[list[float]] = []
    Y_vals: list[float] = []
    J_idx: list[int] = []
    for A, sg, sl, y in samples:
        for jj, j in enumerate(_JOINTS):
            if not sl[j]:
                continue
            if fixed_com is not None:
                p_cols = [float(A[j, 0] + A[j, 1:] @ fixed_com)]
            else:
                p_cols = [float(v) for v in A[j, :]]
            fc = [0.0] * len(_JOINTS)
            fc[jj] = float(sg[j])
            X_rows.append(p_cols + fc)
            Y_vals.append(float(y[j]))
            J_idx.append(jj)
    X = np.asarray(X_rows, dtype=np.float64)
    Y = np.asarray(Y_vals, dtype=np.float64)
    J = np.asarray(J_idx, dtype=np.int64)
    c, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ c
    n_p = 1 if fixed_com is not None else 4
    mass_kg = float(c[0])
    if fixed_com is not None:
        com_m = [float(v) for v in fixed_com]
    else:
        com_m = (
            [float(v / mass_kg) for v in c[1:4]]
            if abs(mass_kg) > 1e-6
            else [float("nan")] * 3
        )
    per_joint = {}
    for jj, j in enumerate(_JOINTS):
        sel = J == jj
        per_joint[f"J{j + 1}"] = {
            "n": int(sel.sum()),
            "rms_nm": float(res[sel].std()) if sel.any() else float("nan"),
            "bias_nm": float(res[sel].mean()) if sel.any() else float("nan"),
            "fc_nm": float(c[n_p + jj]),
        }
    return {
        "n_obs": int(len(Y)),
        "rms_nm": float(res.std()),
        "mass_kg": mass_kg,
        "com_link6_m": com_m,
        "per_joint": per_joint,
    }


def _fmt_view(title: str, block: dict[str, Any]) -> str:
    pj = block["per_joint"]
    bias = " ".join(f"{k} {pj[k]['bias_nm']:+.3f}" for k in ("J2", "J3", "J4", "J5"))
    rms_j = " ".join(f"{pj[k]['rms_nm']:.3f}" for k in ("J2", "J3", "J4", "J5"))
    fc_j = " ".join(f"{pj[k]['fc_nm']:.3f}" for k in ("J2", "J3", "J4", "J5"))
    lines = [
        f"[{title}] n_obs={block['n_obs']}  overall_rms={block['rms_nm']:.3f} N·m",
        f"  bias (N·m): {bias}",
        f"  rms  (N·m): {rms_j}   | Fc: {fc_j}",
    ]
    if "mass_kg" in block:
        com_mm = [round(v * 1000.0, 1) for v in block["com_link6_m"]]
        lines.append(
            f"  fitted mass: {block['mass_kg'] * 1000.0:.1f} g  COM(link6): {com_mm} mm"
        )
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("npz", nargs="+", help="motion_trace.npz file(s)")
    ap.add_argument("--mass", type=float, default=None, help="candidate payload mass (kg)")
    ap.add_argument(
        "--com", type=float, nargs=3, default=[0.080, -0.003, 0.045],
        metavar=("X", "Y", "Z"), help="COM in link6 frame (m)",
    )
    ap.add_argument("--parent-joint", default="joint6")
    ap.add_argument("--fit-mass", action="store_true", help="fit mass with COM fixed at --com")
    ap.add_argument("--fit-free", action="store_true", help="4-param free fit (mass + COM)")
    ap.add_argument("--json", type=Path, default=None, help="optional JSON output path")
    args = ap.parse_args(argv)

    kp, kd, hw_path = load_joint_mit_all()
    paths = [Path(p) for p in args.npz]
    samples, n_frames = collect_sliding_samples(paths, kp, kd, parent_joint=args.parent_joint)
    print(f"Loaded {len(paths)} trace(s), {n_frames} candidate frames (MIT gains from {hw_path.name})")

    report: dict[str, Any] = {"n_frames": n_frames, "com_m": list(args.com)}

    base = _solve_fc_only(samples)
    report["baseline"] = base
    print(_fmt_view("a: baseline (recorded model)", base))

    com_arr = np.asarray(args.com, dtype=np.float64)
    if args.mass is not None:
        m = float(args.mass)
        theta = np.r_[m, m * com_arr]
        pred = _solve_fc_only(samples, delta_theta=theta)
        report["with_candidate"] = {"mass_kg": m, **pred}
        print(_fmt_view(f"b: +delta_g({m*1000:.0f}g @ {np.round(com_arr*1000,1).tolist()}mm)", pred))
        print("  (Note: b subtracts delta_g from the model active during recording; on a live trace with payload enabled, read a directly.)")

    if args.fit_mass:
        fm = _fit_payload(samples, fixed_com=com_arr)
        report["fit_mass"] = fm
        print(_fmt_view("c: fit_mass (COM fixed)", fm))

    if args.fit_free:
        ff = _fit_payload(samples, fixed_com=None)
        report["fit_free"] = ff
        print(_fmt_view("d: fit_free (4-param)", ff))
        print("  [WARN] Free-fit COM is NOT independently identifiable from moving traces (only mass*lever is constrained); do not deploy free-fit COM without physical geometry.")

    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
