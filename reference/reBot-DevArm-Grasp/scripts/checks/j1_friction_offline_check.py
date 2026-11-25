#!/usr/bin/env python3
"""Offline check for j1_friction_identify.

A stick-slip trace is built from known Fc/Fs. The identifier must come back
within 15%. A trace with no /j1 segment must fail with that reason.

    python scripts/checks/j1_friction_offline_check.py
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.motion_trace import MotionTrace  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "j1_friction_identify", PROJECT_ROOT / "scripts" / "analysis" / "j1_friction_identify.py")
_idf = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_idf)
NoJ1Segment = _idf.NoJ1Segment
_Gravity = _idf._Gravity
applied_torque = _idf.applied_torque
identify = _idf.identify
load_joint1_mit = _idf.load_joint1_mit

FC = 0.5
FS = 0.9
TOL = 0.15
DT = 0.002
# Slow enough that kd*|qd| plus the sliding Fc is still below Fs, so a short
# hold can grow the spring term up to Fs and not past it. kd comes from the
# yaml (3 N·m·s/rad): Fc + kd*V = 0.5 + 3*0.08 = 0.74, and the extra
# kp*V*t_flat reaches 0.9. This V is also the planted v_s.
V_CMD = 0.08
# True velocity is zero for this long. The 20 ms smoother needs ~10 ms to
# settle, then the spring grows for the rest; see _hold_s.
PERIOD_S = 0.30


class _Mot:
    def __init__(self, pos: float = 0.0) -> None:
        self.pos = pos

    def get_state(self):
        return SimpleNamespace(pos=self.pos, vel=0.0, torq=0.0)


def _sliding(qc: np.ndarray, g: np.ndarray, sign: float, kp: float) -> np.ndarray:
    """q_meas that makes tau_app == sign*Fc when v_fd == qd_cmd and kd term is 0."""
    return qc - (sign * FC - g) / kp


def _hold_s(kp: float, kd: float) -> float:
    """How long true speed stays 0 so the smoothed torque peaks at Fs.

    Once v_fd has fallen to 0, tau = sign*(Fc + |qd|*(kd + kp*t)). Solving
    for Fs gives t = (Fs-Fc)/(|qd|*kp) - kd/kp. Add one smoother width so
    that t is measured after v_fd has actually reached 0.
    """
    from utils.motion_trace import STICK_VEL_SMOOTH_S
    t_flat = (FS - FC) / (V_CMD * kp) - kd / kp
    return t_flat + STICK_VEL_SMOOTH_S


def _plant(sign: float, kp: float, kd: float, grav: _Gravity) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(round(1.8 / DT))
    qc = sign * V_CMD * np.arange(n) * DT
    qd = np.full(n, sign * V_CMD)
    q6 = np.zeros((n, 6))
    q6[:, 0] = qc
    g = grav.g1(q6)
    qm = _sliding(qc, g, sign, kp)
    hold = int(round(_hold_s(kp, kd) / DT))
    for k in range(1, 6):
        i0 = int(round(k * PERIOD_S / DT))
        i1 = i0 + hold
        if i1 >= n - 5:
            break
        qm[i0:i1] = qm[i0 - 1]
        q6[:, 0] = qm
        g = grav.g1(q6)
        qm[i1:] = _sliding(qc[i1:], g[i1:], sign, kp)
    return qc, qm, qd


def _write(path: Path, segments: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    n_j = 6
    ctrl = SimpleNamespace(_q_target=np.zeros(n_j), _qd_target=np.zeros(n_j),
                           _smooth_stream=None)
    mots = [_Mot() for _ in range(n_j)]
    group = SimpleNamespace(
        _jcfgs=[SimpleNamespace(name=f"joint{i + 1}") for i in range(n_j)],
        _mm={f"joint{i + 1}": mots[i] for i in range(n_j)})
    tr = MotionTrace(capacity_s=8.0, rate_hz=1.0 / DT, n=n_j)
    tr.attach(ctrl, group)
    t = 0.0
    for label, qc, qm, qd in segments:
        tr.mark(label, kind="joint")
        for i in range(len(qc)):
            ctrl._q_target[:] = 0.0
            ctrl._q_target[0] = qc[i]
            ctrl._qd_target[:] = 0.0
            ctrl._qd_target[0] = qd[i]
            mots[0].pos = float(qm[i])
            tr.tick(t, 0.2)
            t += DT
    assert tr.dump(path) is not None


def _close(name: str, got: float | None, want: float, ok: list[bool]) -> None:
    if got is None or want == 0.0:
        good = False
    else:
        good = abs(got - want) / abs(want) <= TOL
    ok.append(good)
    print(f"  [{'PASS' if good else 'FAIL'}] {name}  got={got} want={want} tol={TOL:.0%}")


def main() -> int:
    kp, kd, _yaml = load_joint1_mit()
    grav = _Gravity()
    ok: list[bool] = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        pos = _plant(1.0, kp, kd, grav)
        neg = _plant(-1.0, kp, kd, grav)
        npz = td_path / "motion_trace.npz"
        _write(npz, [("to_demo_pose/j1", *pos), ("back_home/j1", *neg)])
        result = identify(npz)
        print(f"kp={kp} kd={kd}  sticks pos segment n={result['segments'][0]['n_sticks']}")
        _close("Fc+", result["fc_pos_nm"], FC, ok)
        _close("Fc-", result["fc_neg_nm"], FC, ok)
        _close("Fs+", result["fs_pos_nm"], FS, ok)
        _close("Fs-", result["fs_neg_nm"], FS, ok)
        _close("v_s+", result["v_s_pos_rad_s"], V_CMD, ok)
        _close("v_s-", result["v_s_neg_rad_s"], V_CMD, ok)

        bare = td_path / "no_j1.npz"
        q = np.linspace(0.0, 0.2, 400)
        _write(bare, [("to_demo_pose", q, q, np.full(len(q), 0.2))])
        try:
            identify(bare)
            ok.append(False)
            print("  [FAIL] missing /j1 should raise")
        except NoJ1Segment as exc:
            good = "/j1" in str(exc)
            ok.append(good)
            print(f"  [{'PASS' if good else 'FAIL'}] missing /j1 raises ({exc})")
    print("J1 FRICTION CHECK", "PASS" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
