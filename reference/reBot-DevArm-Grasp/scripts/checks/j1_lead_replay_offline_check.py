#!/usr/bin/env python3
"""Offline replay: J1-lead vs the recorded ordinary-G segments.

Replays Log/trace/20261118-140055_normal.npz gen5 (to pregrasp), gen9
(descend — J1-lead NOT applied) and gen11 (grasp -> ready) through the SAME
chain _j1_lead uses: measured joints seed -> make_controller_ik_check ->
q1_goal -> joint-space min-jerk at j1_vel_rad_s -> then the unchanged
move_to_traj IK+CLIK track. Reports, per segment:

  * original J1 average speed (recorded q_cmd)
  * J1-lead average / peak speed and added duration
  * residual total J1 change inside the following move_to_traj
  * total duration change

No hardware, no threads: IK/CLIK run on the real RS URDF only.

Run:  python scripts/checks/j1_lead_replay_offline_check.py [npz_path]
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from reBotArm_control_py.kinematics import (  # noqa: E402
    compute_fk, get_end_effector_frame_id, load_robot_model, pad_q_for_model)
from reBotArm_control_py.kinematics.inverse_kinematics import (  # noqa: E402
    IKParams as TrajIKParams, solve_ik)
from reBotArm_control_py.trajectory import (  # noqa: E402
    IKParams as ClikIKParams, TrajPlanParams,
    plan_cartesian_geodesic_trajectory, track_trajectory)

from utils.base_frame_grasp import make_controller_ik_check  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.safe_exit import _minjerk_traj  # noqa: E402

NPZ = ROOT / "Log" / "trace" / "20261118-140055_normal.npz"
CFG = ROOT / "config" / "default.yaml"
RATE_HZ = 500.0
N = 6

# gen -> role. gen9 (descend to grasp) is deliberately excluded from J1-lead.
SEGMENTS = {5: "to_pregrasp", 9: "descend", 11: "return_ready"}
LEAD_GENS = {5, 11}


def _controller_ns(model):
    return types.SimpleNamespace(
        _model=model, _data=model.createData(),
        _end_frame_id=get_end_effector_frame_id(model), _n=N,
        _ik_solver_params=TrajIKParams(max_iter=200, tolerance=1e-4,
                                       step_size=0.5, damping=1e-6))


def _lead_traj(qa, q1_goal, v_peak, max_acc):
    """Same duration law as grasp_flow._j1_lead: min-jerk J1-only, peak
    speed capped at v_peak, accel under max_acc, sampled at 10 ms."""
    qb = qa.copy()
    qb[0] = q1_goal
    dq = abs(float(q1_goal) - float(qa[0]))
    T = max(1.875 * dq / max(v_peak, 1e-6),
            float(np.sqrt(5.77 * dq / max(max_acc, 1e-6))))
    for _ in range(8):
        Q = _minjerk_traj(qa, qb, T)
        vj = float(np.max(np.abs(np.diff(Q[:, 0])) / 0.01)) if len(Q) > 1 else 0.0
        if vj <= v_peak:
            return Q, T
        T *= (vj / v_peak) * 1.03 if vj > 0.0 else 1.5
    return _minjerk_traj(qa, qb, T), T


def _move_traj_j1(ctrl, q_post, T_goal, duration):
    """move_to_traj's IK + CLIK track (no send thread). T_goal is the 4x4
    homogeneous from compute_fk; solve_ik wants a pin.SE3."""
    q_start = pad_q_for_model(ctrl._model, q_post, N)
    T_se3 = pin.SE3(np.asarray(T_goal, dtype=np.float64))
    ik = solve_ik(ctrl._model, ctrl._data, ctrl._end_frame_id, T_se3,
                  q_start, ctrl._ik_solver_params, controlled_joints=N)
    if not ik.success:
        return None
    q_end = pad_q_for_model(ctrl._model, ik.q, N)
    T_start = compute_fk(ctrl._model, q_start)[2]
    T_end = compute_fk(ctrl._model, q_end)[2]
    cart = plan_cartesian_geodesic_trajectory(
        T_start, T_end, duration, ctrl._traj_params)
    jt = track_trajectory(ctrl._model, ctrl._end_frame_id, cart.trajectory,
                          q_start, ctrl._clik_params, null_gain=0.1)
    if not jt:
        return None
    return np.asarray([pt.q[:N] for pt in jt], dtype=np.float64)


def _gen_slice(data, cols, gen):
    idx = np.nonzero(data[:, cols.index("gen")].astype(int) == gen)[0]
    return idx


def main() -> int:
    npz_path = Path(sys.argv[1]) if len(sys.argv) > 1 else NPZ
    cfg = load_config(CFG)
    jl = ((cfg.get("grasp_pipeline") or {}).get("grasp") or {}).get("j1_lead") or {}
    enabled = bool(jl.get("enabled", False))
    min_delta_deg = float(jl.get("min_delta_deg", 3.0))
    v_peak = float(jl.get("j1_vel_rad_s", 0.5))
    mcfg = (((cfg.get("grasp_pipeline") or {}).get("grasp") or {})
            .get("ik_candidates") or {}).get("motion") or {}
    max_acc = float(mcfg.get("max_joint_acc", 4.0))

    d = np.load(npz_path, allow_pickle=True)
    data, cols = d["data"], list(d["cols"])
    qc = np.stack([data[:, cols.index(f"q_cmd_{i}")] for i in range(N)], 1)
    qm = np.stack([data[:, cols.index(f"q_meas_{i}")] for i in range(N)], 1)

    model = load_robot_model()
    ctrl = _controller_ns(model)
    ctrl._traj_params = TrajPlanParams(dt=0.01)
    ctrl._clik_params = ClikIKParams(max_iter=200, tolerance=1e-4,
                                     damping=1e-6, step_size=0.8)
    ik_check = make_controller_ik_check(ctrl)

    print(f"config j1_lead.enabled={enabled}  (replay forces the lead math "
          f"for gen5/gen11 regardless — this is the 'what-if' comparison)")
    print(f"npz={npz_path.name}  min_delta={min_delta_deg} deg  "
          f"v_peak={v_peak} rad/s  max_acc={max_acc}\n")
    hdr = (f"{'gen':<10}{'role':<14}{'dur_s':>7}{'origJ1avg':>10}"
           f"{'lead?':>6}{'leadAvg':>9}{'leadPk':>8}{'leadDur':>8}"
           f"{'residJ1pk':>10}{'resid(net/avg)':>18}{'totDur':>8}")
    print(hdr)
    print("-" * len(hdr))

    total_added = 0.0
    for gen in (5, 9, 11):
        role = SEGMENTS[gen]
        idx = _gen_slice(data, cols, gen)
        i0, i1 = int(idx[0]), int(idx[-1])
        seg_dur = (i1 - i0) / RATE_HZ
        qa = qc[i0].copy()                 # commanded start (_q_target)
        q_seed = qm[i0].copy()             # measured start (IK seed)
        q_end_cmd = qc[i1].copy()
        q_padded = pad_q_for_model(model, q_end_cmd, N)
        T_goal = compute_fk(model, q_padded)[2]   # achieved pose ~ target

        j1_now = float(qa[0])
        orig_avg = abs(float(q_end_cmd[0]) - j1_now) / max(seg_dur, 1e-9)

        lead = gen in LEAD_GENS
        lead_avg = lead_pk = lead_dur = resid = np.nan
        resid_note = ""
        added = 0.0
        note = ""
        if lead:
            q_goal = ik_check(np.asarray(T_goal, dtype=np.float64), q_seed)
            if q_goal is None:
                note = "IK无解->fallback"
            else:
                q1g = float(np.asarray(q_goal)[0])
                dq = q1g - j1_now
                if abs(np.degrees(dq)) < min_delta_deg:
                    note = f"|dJ1|={abs(np.degrees(dq)):.1f}°<min->skip"
                else:
                    Q, T = _lead_traj(qa, q1g, v_peak, max_acc)
                    lead_dur = T
                    lead_avg = abs(dq) / T
                    lead_pk = float(np.max(np.abs(np.diff(Q[:, 0])) / 0.01))
                    added = T
                    # residual J1 inside the following move_to_traj:
                    # post-lead state = commanded start with J1=q1_goal.
                    q_post = qa.copy()
                    q_post[0] = q1g
                    traj = _move_traj_j1(ctrl, q_post, T_goal, seg_dur)
                    if traj is None:
                        resid = np.nan
                        note = "CLIK无解"
                    else:
                        # range = worst mid-path J1 excursion (stick-slip
                        # relevant); net = |end-start| commanded change.
                        resid = float(np.degrees(
                            np.max(traj[:, 0]) - np.min(traj[:, 0])))
                        resid_net = float(np.degrees(traj[-1, 0] - traj[0, 0]))
                        resid_note = (f"net{resid_net:+.2f}"
                                      f"/{resid / max(seg_dur, 1e-9):.2f}°/s")
                    total_added += added
        tot_dur = seg_dur + added
        la = f"{np.degrees(orig_avg):6.2f}°/s"
        row = (f"gen{gen:<6}{role:<14}{seg_dur:7.2f}{la:>10}"
               f"{'Y' if lead else '-':>6}")
        if lead and not np.isnan(lead_avg):
            row += (f"{np.degrees(lead_avg):8.1f}°/s{np.degrees(lead_pk):7.2f}"
                    f"{lead_dur:8.2f}{resid:7.2f}°{resid_note:>16}{tot_dur:7.2f}")
        elif lead:
            row += f"{'--':>9}{'--':>8}{'--':>8}{'--':>9}{'':>16}{tot_dur:7.2f}  {note}"
        else:
            row += f"{'--':>9}{'--':>8}{'--':>8}{'--':>9}{'':>16}{tot_dur:7.2f}"
        print(row)

    print("-" * len(hdr))
    print(f"total added J1-lead duration = {total_added:.2f} s "
          f"(gen5 + gen11 only; gen9 descend excluded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
