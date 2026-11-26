#!/usr/bin/env python3
"""Offline check for scripts/analysis/friction_identify.py (synthetic data only)."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from reBotArm_control_py.dynamics import compute_inverse_dynamics  # noqa: E402
from reBotArm_control_py.kinematics import (  # noqa: E402
    load_robot_model, pad_q_for_model)
from utils.camera_utils import load_config  # noqa: E402
from utils.motion_trace import _columns  # noqa: E402
from utils.payload import apply_payload, parse_payload  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "friction_identify",
    PROJECT_ROOT / "scripts" / "analysis" / "friction_identify.py",
)
assert _spec is not None and _spec.loader is not None
_idf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_idf)

NoSegment = _idf.NoSegment
identify = _idf.identify
main = _idf.main

RATE_HZ = 500.0
DT = 1.0 / RATE_HZ
TOL = 0.15
FC_POS_TRUE = np.array([0.30, 0.50, 0.40, 0.25, 0.12, 0.11], dtype=np.float64)
FC_NEG_TRUE = np.array([0.22, 0.30, 0.45, 0.15, 0.10, 0.11], dtype=np.float64)

_OK = True


def _check(cond: bool, msg: str) -> None:
    global _OK
    tag = "[PASS]" if cond else "[FAIL]"
    print(f"  {tag} {msg}")
    if not cond:
        _OK = False


def _quintic(t: np.ndarray, t_move: float, amp: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.clip(t / t_move, 0.0, 1.0)
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    sd = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / t_move
    sdd = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (t_move**2)
    return amp * s, amp * sd, amp * sdd


def _build_joint_sweep(q0: np.ndarray, active_joints: tuple[int, ...], amp: float = 0.45) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_move = int(round(1.6 * RATE_HZ))
    n_hold = int(round(0.4 * RATE_HZ))
    t_move = n_move * DT
    t_arr = np.arange(n_move, dtype=np.float64) * DT
    p_fwd, v_fwd, a_fwd = _quintic(t_arr, t_move, amp)
    p_bwd, v_bwd, a_bwd = _quintic(t_arr, t_move, -amp)

    n_tot = n_hold + n_move + n_hold + n_move + n_hold
    q = np.tile(q0, (n_tot, 1))
    qd = np.zeros((n_tot, 6), dtype=np.float64)
    qdd = np.zeros((n_tot, 6), dtype=np.float64)

    i0 = n_hold
    i1 = i0 + n_move
    i2 = i1 + n_hold
    i3 = i2 + n_move
    for j in active_joints:
        q[i0:i1, j] = q0[j] + p_fwd
        qd[i0:i1, j] = v_fwd
        qdd[i0:i1, j] = a_fwd
        q[i1:i2, j] = q0[j] + amp
        q[i2:i3, j] = q0[j] + amp + p_bwd
        qd[i2:i3, j] = v_bwd
        qdd[i2:i3, j] = a_bwd
    return q, qd, qdd


def _write_synthetic_npz(
    path: Path, segments: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]]
) -> None:
    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    model = load_robot_model()
    spec = parse_payload(cfg.get("robot", {}).get("payload"))
    apply_payload(model, spec)
    data = model.createData()
    nv = int(model.nv)
    rng = np.random.default_rng(42)

    q_all, qd_all, qdd_all, tau_all = [], [], [], []
    marks = []
    tick = 0
    for label, q, qd, qdd, bias_nm in segments:
        marks.append({
            "tick": tick,
            "t_mono": tick * DT,
            "t_wall": 1700000000.0 + tick * DT,
            "label": label,
            "meta": {},
        })
        tau = np.zeros((len(q), 6), dtype=np.float64)
        v_buf = np.zeros(nv, dtype=np.float64)
        a_buf = np.zeros(nv, dtype=np.float64)
        for i in range(len(q)):
            q_pad = pad_q_for_model(model, q[i], 6)
            v_buf[:6] = qd[i]
            a_buf[:6] = qdd[i]
            rnea = compute_inverse_dynamics(model, q_pad, v_buf, a_buf, data=data)[:6]
            fc_dir = np.where(qd[i] >= 0.0, FC_POS_TRUE, FC_NEG_TRUE)
            fric = fc_dir * np.tanh(qd[i] / 0.03)
            tau[i] = rnea + fric + bias_nm + rng.normal(0.0, 0.005, size=6)
        q_all.append(q)
        qd_all.append(qd)
        qdd_all.append(qdd)
        tau_all.append(tau)
        tick += len(q)

    Q = np.vstack(q_all)
    QD = np.vstack(qd_all)
    TAU = np.vstack(tau_all)
    n = len(Q)
    cols = _columns(6)
    mat = np.zeros((n, len(cols)), dtype=np.float64)
    cidx = {name: i for i, name in enumerate(cols)}
    mat[:, cidx["gen"]] = 1.0
    for j in range(6):
        mat[:, cidx[f"q_cmd_{j}"]] = Q[:, j]
        mat[:, cidx[f"qd_cmd_{j}"]] = QD[:, j]
        mat[:, cidx[f"q_meas_{j}"]] = Q[:, j]
        mat[:, cidx[f"tau_meas_{j}"]] = TAU[:, j]

    np.savez_compressed(
        str(path),
        t=np.arange(n, dtype=np.float64) * DT,
        data=mat,
        cols=np.asarray(cols),
        marks=np.asarray([json.dumps(marks)]),
        rate_hz=np.asarray([RATE_HZ]),
    )


def main_check() -> int:
    q0 = np.array([0.2, 1.0, -0.8, 0.3, 1.0, -0.4], dtype=np.float64)
    q1, qd1, qdd1 = _build_joint_sweep(q0, (0, 1, 2))
    q2, qd2, qdd2 = _build_joint_sweep(q0, (3, 4, 5))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        npz_clean = tmp / "clean.npz"
        _write_synthetic_npz(
            npz_clean,
            [("to_pregrasp_ptp", q1, qd1, qdd1, 0.0), ("descend", q2, qd2, qdd2, 0.0)],
        )

        # 1. Payload-aware identification within +-15%
        res = identify([npz_clean], use_payload=True)
        for j in range(6):
            jn = f"J{j + 1}"
            d = res["joints"][jn]
            fp, fn = d["fc_pos_nm"], d["fc_neg_nm"]
            ep = abs(fp - FC_POS_TRUE[j]) / FC_POS_TRUE[j]
            en = abs(fn - FC_NEG_TRUE[j]) / FC_NEG_TRUE[j]
            _check(fp > 0 and ep <= TOL, f"{jn} fc_pos={fp:.3f} vs {FC_POS_TRUE[j]:.3f} (err={ep*100:.1f}%)")
            _check(fn > 0 and en <= TOL, f"{jn} fc_neg={fn:.3f} vs {FC_NEG_TRUE[j]:.3f} (err={en*100:.1f}%)")

        # 2. Without payload: at least one joint fails +-15% or offset shifts strongly
        res_np = identify([npz_clean], use_payload=False)
        max_rel_err = 0.0
        max_off_shift = 0.0
        for j in range(6):
            jn = f"J{j + 1}"
            d = res_np["joints"][jn]
            max_rel_err = max(
                max_rel_err,
                abs(d["fc_pos_nm"] - FC_POS_TRUE[j]) / FC_POS_TRUE[j],
                abs(d["fc_neg_nm"] - FC_NEG_TRUE[j]) / FC_NEG_TRUE[j],
            )
            true_off = 0.5 * (FC_POS_TRUE[j] - FC_NEG_TRUE[j])
            max_off_shift = max(max_off_shift, abs(d["fc_offset_nm"] - true_off))
        _check(
            max_rel_err > TOL or max_off_shift > 0.05,
            f"no-payload degrades fit (max_rel_err={max_rel_err*100:.1f}%, max_off_shift={max_off_shift:.3f} N·m)",
        )

        # 3. Whitelist excludes post_grasp_lift with +1.0 N·m bias
        npz_contam = tmp / "contam.npz"
        _write_synthetic_npz(
            npz_contam,
            [
                ("to_pregrasp_ptp", q1, qd1, qdd1, 0.0),
                ("descend", q2, qd2, qdd2, 0.0),
                ("post_grasp_lift", q1, qd1, qdd1, 1.0),
            ],
        )
        res_contam = identify([npz_contam], use_payload=True)
        diffs = [
            max(
                abs(res_contam["joints"][f"J{j+1}"]["fc_pos_nm"] - res["joints"][f"J{j+1}"]["fc_pos_nm"]),
                abs(res_contam["joints"][f"J{j+1}"]["fc_neg_nm"] - res["joints"][f"J{j+1}"]["fc_neg_nm"]),
            )
            for j in range(6)
        ]
        _check(max(diffs) < 0.01, f"whitelist isolates post_grasp_lift (+1.0 N·m): max diff={max(diffs):.4f}")

        # 4. No whitelisted segment -> NoSegment
        npz_bad = tmp / "no_seg.npz"
        _write_synthetic_npz(npz_bad, [("post_grasp_lift", q1, qd1, qdd1, 0.0)])
        got_exc = False
        try:
            identify([npz_bad])
        except NoSegment:
            got_exc = True
        _check(got_exc, "no whitelisted segment raises NoSegment")

        # 5. CLI main() writes valid JSON
        json_out = tmp / "out.json"
        rc = main([str(npz_clean), "--json", str(json_out)])
        _check(rc == 0 and json_out.is_file(), f"CLI main rc={rc} wrote JSON")
        loaded = json.loads(json_out.read_text(encoding="utf-8"))
        has_keys = (
            "payload" in loaded
            and all(f"J{j+1}" in loaded["joints"] for j in range(6))
            and all(
                "fc_pos_nm" in loaded["joints"][f"J{j+1}"]
                and "fc_neg_nm" in loaded["joints"][f"J{j+1}"]
                for j in range(6)
            )
        )
        _check(has_keys, "JSON has payload + J1..J6 fc_pos_nm/fc_neg_nm")

    if _OK:
        print("FRICTION IDENTIFY CHECK PASS")
        return 0
    print("FRICTION IDENTIFY CHECK FAIL", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main_check())
