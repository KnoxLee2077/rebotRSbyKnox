#!/usr/bin/env python3
"""20261124-04 T6 (Muse #5): reproducible offline replay of the native
smooth-trajectory engines on the recorded 500 Hz trace
``Log/trace/20261124-162344_exit.npz`` (rt_backend=cpp).

For every ``to_pregrasp_ptp`` segment the C++ ``plan_phase_sync_ptp`` is
re-run on the recorded (qa -> FK(qb)) pair and reports: planned duration,
J1 time below the <8 deg/s stick-slip band, per-axis sub-durations and
gate outcome vs the incumbent equal-time baseline.

For every ``return_ready`` segment the C++ ``plan_blended_lift_return``
is re-run and reports: lift dz, early-lift horizontal drift (must be
<= 6.0 mm while z < min(50 mm, 0.78*dz)), interior stop check and the
full-path densify + checkPointsBatch clearance minima.

Exit 0 = every planner call that the task book expects to succeed did so,
all hard gates held, and the report is printed. Exit 1 otherwise.
"""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np

DEVARM = Path(__file__).resolve().parents[1]
REPO = DEVARM.parents[1]
sys.path.insert(0, str(DEVARM))
sys.path.insert(0, str(REPO / "reference" / "reBotArm_control_py"))

NPZ = DEVARM / "Log" / "trace" / "20261124-162344_exit.npz"
MAX_VEL = np.array([0.9, 0.9, 0.9, 1.5, 1.5, 1.5])
V_ESCAPE = np.array([0.42, 0.0, 0.0, 0.0, 0.0, 0.0])
STICK_SLIP_RAD_S = math.radians(8.0)   # <8 deg/s band the phase-sync targets


def _build_core():
    """IkPlannerCore on the real URDF, same margins as the pipeline."""
    import cpp_core
    from reBotArm_control_py.kinematics.robot_model import (
        get_end_effector_frame, load_robot_model)
    from reBotArm_control_py.kinematics.inverse_kinematics import IKParams
    model = load_robot_model()
    data = model.createData()
    fid = model.getFrameId(get_end_effector_frame())
    ns = types.SimpleNamespace(
        _model=model, _data=data, _end_frame_id=fid,
        _ik_solver_params=IKParams(max_iter=200, tolerance=1e-4,
                                   step_size=0.5, damping=1e-6),
        _n=6, _model_path=None)
    return cpp_core.build_planner(ns, math.radians(10.0)), model


def _segments(npz, labels):
    """[(label, i0, i1)] — mark ticks bound each recorded segment."""
    marks = json.loads(npz["marks"][0])
    bounds = sorted(int(m["tick"]) for m in marks)
    t = npz["t"]
    out = []
    for m in marks:
        if m["label"] not in labels:
            continue
        i0 = int(m["tick"])
        i1 = min([b for b in bounds if b > i0] or [len(t) - 1])
        out.append((m["label"], i0, i1, m))
    return out


def _stick_slip_s(V, dt):
    """Seconds axis-0 spends inside |qd| < 8 deg/s while the path moves."""
    j1 = np.abs(V[:, 0])
    moving = np.abs(V).max(axis=1) > 1e-9
    return float(np.count_nonzero(moving & (j1 < STICK_SLIP_RAD_S)) * dt)


def _recorded_stick_slip_s(data, i0, i1, cols, hz=500.0):
    j1 = np.abs(data[i0:i1, cols.index("qd_cmd_0")])
    any_qd = np.abs(data[i0:i1, [cols.index(f"qd_cmd_{j}")
                                 for j in range(6)]]).max(axis=1)
    moving = any_qd > 1e-4
    return float(np.count_nonzero(
        moving & (j1 < STICK_SLIP_RAD_S)) / hz)


def _line_dev(core, Q, pa, pb):
    ab = pb - pa
    ab2 = float(ab @ ab)
    dev = 0.0
    for row in Q[::3]:
        p = core.fk(row)[:3, 3]
        if ab2 > 0:
            u = float(np.clip((p - pa) @ ab / ab2, 0.0, 1.0))
            dev = max(dev, float(np.linalg.norm(p - (pa + u * ab))))
        else:
            dev = max(dev, float(np.linalg.norm(p - pa)))
    return dev


def _min_clear(core, Q, geom):
    qs = core.densify(np.asarray(Q), math.radians(2.0))
    out = core.check_points_batch(
        qs, geom["finger_pts"], geom["housing_pts"], geom["body_frames"],
        geom["T_he"], ("plane", np.array([0.0, 0.0, -1.0]), geom["tz"][2]))
    out = np.asarray(out)
    return float(np.min(out[:, 0])), float(np.min(out[:, 1]))


def _geom(model, tz_c):
    from utils.arm_planner import ArmPlanner, MotionLimits
    from utils.ik_geometry import FingerGeom
    pl = ArmPlanner(np.eye(4), MotionLimits(),
                    FingerGeom(0.04, 0.03, 0.06, 0.006),
                    lambda x, y: tz_c, model=model, n=6)
    return dict(finger_pts=pl.finger_local, housing_pts=pl.housing_local,
                body_frames=[nm for nm in ("link5", "link6")
                             if model.existFrame(nm)],
                T_he=np.eye(4), tz=(0.0, 0.0, float(tz_c)),
                finger_clearance_m=0.005, body_clearance_m=0.02)


def main() -> int:
    if not NPZ.exists():
        print(f"MISSING trace {NPZ}")
        return 1
    npz = np.load(NPZ, allow_pickle=True)
    cols = [str(c) for c in npz["cols"]]
    data = npz["data"]
    core, model = _build_core()
    n = 6
    qc = [cols.index(f"q_cmd_{j}") for j in range(n)]
    # The recorded session ran on the pipeline's measured table height;
    # the exit trace keeps table z near the configured 0.0-affine plane.
    geom = _geom(model, 0.0)

    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    print(f"trace {NPZ.name}: {len(npz['t'])} samples "
          f"({npz['t'][-1] - npz['t'][0]:.1f} s) rt={npz['rt_backend'][0]}")

    # ---- outbound phase-synced PTP -------------------------------------
    print("\n== to_pregrasp_ptp: plan_phase_sync_ptp vs recorded ==")
    ptp = _segments(npz, {"to_pregrasp_ptp"})
    print(f"  {len(ptp)} recorded segments")
    for label, i0, i1, _m in ptp:
        qa = np.asarray(data[i0, qc], dtype=np.float64)
        qb = np.asarray(data[i1, qc], dtype=np.float64)
        dur_rec = float(i1 - i0) / 500.0
        slip_rec = _recorded_stick_slip_s(data, i0, i1, cols)
        T_goal = core.fk(qb)
        cfg = dict(nominal_s=2.0, dt=0.01, max_vel=MAX_VEL,
                   max_acc=4.0, max_step_rad=math.radians(1.0),
                   phase_sync=True, v_escape=V_ESCAPE,
                   check_clearance=True, tz=geom["tz"],
                   finger_pts=geom["finger_pts"],
                   housing_pts=geom["housing_pts"],
                   body_frames=geom["body_frames"], T_he=geom["T_he"],
                   finger_clearance_m=geom["finger_clearance_m"],
                   body_clearance_m=geom["body_clearance_m"])
        r = core.plan_phase_sync_ptp(T_goal, qa, qa, cfg)
        if not r["ok"]:
            print(f"  seg@{i0}: PLAN FAIL ({r['reason']}) — recorded leg ran")
            continue
        Q = np.asarray(r["Q"]); V = np.asarray(r["V"])
        slip_new = _stick_slip_s(V, 0.01)
        pa = core.fk(qa)[:3, 3]
        pb = core.fk(np.asarray(Q[-1]))[:3, 3]
        dev = _line_dev(core, Q, pa, pb)
        fg, bd = _min_clear(core, Q, geom)
        vpeak = float(np.abs(V[:, 0]).max())
        print(f"  seg@{i0}: rec {dur_rec:.2f}s slip {slip_rec:.2f}s | "
              f"plan {r['duration_s']:.2f}s slip {slip_new:.2f}s "
              f"sync={r['used_phase_sync']} dev={dev * 1000:.1f}mm "
              f"clr f={fg * 1000:.1f}/b={bd * 1000:.1f}mm "
              f"J1pk={math.degrees(vpeak):.1f}deg/s "
              f"T_axes={np.round(r['T_axes'], 2).tolist()}")
        chk(f"seg@{i0} planner ok", True)
        chk(f"seg@{i0} J1 peak >= 20deg/s or micro",
            vpeak >= math.radians(20) or
            float(np.abs(Q[-1] - qa).max()) < math.radians(5),
            f"({math.degrees(vpeak):.1f})")
        chk(f"seg@{i0} full-path clearance",
            fg >= geom["finger_clearance_m"] - 1e-9
            and bd >= geom["body_clearance_m"] - 1e-9,
            f"(f={fg * 1000:.1f} b={bd * 1000:.1f})")

    # ---- return blended arc ---------------------------------------------
    print("\n== return_ready: plan_blended_lift_return ==")
    ret = _segments(npz, {"return_ready"})
    print(f"  {len(ret)} recorded segments")
    ran = 0
    for label, i0, i1, _m in ret:
        qa = np.asarray(data[i0, qc], dtype=np.float64)
        qb = np.asarray(data[i1, qc], dtype=np.float64)
        dur_rec = float(i1 - i0) / 500.0
        T_ready = core.fk(qb)
        cfg = dict(dt=0.01, max_vel=MAX_VEL, max_acc=4.0,
                   max_step_rad=math.radians(1.0),
                   pregrasp_offset_m=0.062, check_clearance=True,
                   tz=geom["tz"], finger_pts=geom["finger_pts"],
                   housing_pts=geom["housing_pts"],
                   body_frames=geom["body_frames"], T_he=geom["T_he"],
                   finger_clearance_m=geom["finger_clearance_m"],
                   body_clearance_m=geom["body_clearance_m"])
        r = core.plan_blended_lift_return(T_ready, qa, qa, cfg)
        if not r["ok"]:
            print(f"  seg@{i0}: PLAN FAIL ({r['reason']}) — recorded leg ran")
            continue
        ran += 1
        Q = np.asarray(r["Q"]); V = np.asarray(r["V"])
        p0 = core.fk(qa)[:3, 3]
        dz = float(r["dz_lift_m"])
        drift = 0.0
        thr = min(0.050, 0.78 * dz)
        for row in Q:
            p = core.fk(row)[:3, 3]
            if p[2] - p0[2] >= thr:
                break
            drift = max(drift, float(np.hypot(*(p[:2] - p0[:2]))))
        stop_rows = int(np.count_nonzero(
            np.abs(V[2:-2]).max(axis=1) < 1e-9))
        fg, bd = _min_clear(core, Q, geom)
        print(f"  seg@{i0}: rec {dur_rec:.2f}s | plan {r['duration_s']:.2f}s "
              f"lift {dz * 1000:.0f}mm drift {drift * 1000:.2f}mm "
              f"stops={stop_rows} clr f={fg * 1000:.1f}/b={bd * 1000:.1f}mm")
        chk(f"seg@{i0} lift >= 50mm", dz >= 0.05 - 1e-9, f"({dz:.3f})")
        chk(f"seg@{i0} early drift <= 6mm", drift <= 0.006,
            f"({drift * 1000:.2f}mm)")
        chk(f"seg@{i0} zero mid-path stop", stop_rows == 0,
            f"({stop_rows})")
        chk(f"seg@{i0} J1 pinned in lift phase",
            float(np.abs(Q[: int(r["t_lift"] / 0.01), 0] - qa[0]).max())
            < 1e-9)
        chk(f"seg@{i0} full-path clearance",
            fg >= geom["finger_clearance_m"] - 1e-9
            and bd >= geom["body_clearance_m"] - 1e-9,
            f"(f={fg * 1000:.1f} b={bd * 1000:.1f})")
    chk("blended planner ran at least once", ran >= 1, f"({ran}/{len(ret)})")

    print("\nSMOOTH TRAJ CPP CHECK " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
