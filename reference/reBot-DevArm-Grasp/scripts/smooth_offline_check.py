#!/usr/bin/env python3
"""OFFLINE before/after smoothness check (no arm, no camera).

Runs the REAL streaming code with real threads and a CPU-bound main thread
(stand-in for the camera/vision loop), logs what the 500 Hz control loop
would send to the motors, then replays that command stream through a MIT
motor-dynamics model per joint:
    I*qdd = kp*(q_cmd-q) + kd*(qd_cmd-qd) - b*qd - tau_c*tanh(qd/0.02) + d
(kp/kd from config/rebotarm_rs.yaml; gravity assumed compensated, d = the
residual that makes the measured start differ from the command).

  before: SDK RebotArmEndPose._send_loop (100 Hz, relative sleep) +
          SDK RebotArm._control_loop_impl (relative sleep), vel = 0,
          legacy TrajectoryRunner (100 Hz staircase)
  after : utils.smooth_motion stream (Hermite @ tick time + vel FF, CLIK
          smoothing, start blend) + deadline loop + GIL/GC tuning,
          stream TrajectoryRunner
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
_PREFERRED_LOG = "20261110-191655_orange_rectangular_block"


def _resolve_log() -> Path:
    """Fixture capture dir: prefer the historical 20261110 run; if it was
    purged fall back to the newest Log/stop capture whose info.json carries
    the fields plan_trajs needs (T_hand_eye, final_pregrasp6d)."""
    pref = PROJECT_ROOT / "Log/stop" / _PREFERRED_LOG
    if (pref / "info.json").exists():
        return pref
    cands = sorted((PROJECT_ROOT / "Log/stop").glob("*/info.json"),
                   key=lambda p: p.parent.name, reverse=True)
    for p in cands:
        try:
            info = json.loads(p.read_text())
        except Exception:
            continue
        if "T_hand_eye" in info and "final_pregrasp6d" in info:
            return p.parent
    raise FileNotFoundError(
        "no usable Log/stop capture (needs info.json with T_hand_eye + "
        "final_pregrasp6d); run a grasp first")


LOG = _resolve_log()
KP = np.array([50, 150, 150, 50, 50, 50.0])
KD = np.array([3, 10, 10, 5, 4, 4.0])
INERTIA = np.array([0.05, 0.15, 0.08, 0.01, 0.005, 0.005])
VISC = np.array([0.2, 0.3, 0.3, 0.05, 0.05, 0.05])
COUL = np.array([0.3, 0.4, 0.4, 0.15, 0.1, 0.1])
SAG = np.radians([0.0, 0.5, -0.4, 0.2, 0.0, 0.0])   # measured - command at rest


def _setup():
    from utils.camera_utils import load_config
    from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath
    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))
    return cfg


def plan_trajs(cfg):
    """A: move_to_traj-style CLIK move (ready -> taught side pregrasp, 2 s)
    planned from the MEASURED start; B: IK-runner joint + Cartesian segs."""
    import pinocchio as pin
    from reBotArm_control_py.trajectory import (TrajPlanParams, TrajProfile, IKParams,
                                                plan_cartesian_geodesic_trajectory, track_trajectory)
    from utils.ik_session import build_planner, ready_q_offline
    info = json.loads((LOG / "info.json").read_text())
    gcfg = cfg["grasp_pipeline"]["grasp"]
    ik_cfg = gcfg.get("ik_candidates") or {}
    planner, pp, lim = build_planner(np.asarray(info["T_hand_eye"]), gcfg, ik_cfg, lambda x, y: 0.0)
    seed = np.asarray(info.get("q_cmd_rad", np.zeros(6)), dtype=np.float64)[:6]
    q_home = ready_q_offline(planner, cfg["robot"]["ready_pose"], seed)
    q_meas0 = q_home + SAG
    from reBotArm_control_py.kinematics.inverse_kinematics import pos_rot_to_se3
    x, y, z, rx, ry, rz = info["final_pregrasp6d"]
    T1 = pos_rot_to_se3(np.array([x, y, z]), roll=rx, pitch=ry, yaw=rz)
    T0 = pin.SE3(planner.fk(q_meas0))
    cart = plan_cartesian_geodesic_trajectory(T0, T1, 2.0, TrajPlanParams(dt=0.01, profile=TrajProfile.MIN_JERK))
    jt = track_trajectory(planner.model, planner.fid, cart.trajectory, planner._pad(q_meas0),
                          IKParams(max_iter=200, tolerance=1e-4, damping=1e-6, step_size=0.8))
    A = np.array([p.q[:6] for p in jt])
    qt = np.radians(ik_cfg["templates"][1]["q_taught_deg"])
    j = planner.joint_segment(q_home, qt, lim.exec_joint_vel, lim.exec_joint_acc)
    Tg = planner.fk(qt)
    Tu = Tg.copy(); Tu[2, 3] += 0.04
    c, _ = planner.cart_segment(qt, Tu, lim.lift_lin_vel)
    return {"A": A, "A_q_home": q_home, "B": [j, c], "fk": planner.fk}


class FakeCtrl:
    def __init__(self, q0):
        self._q_target = np.array(q0, dtype=np.float64)
        self._qd_target = np.zeros(6)
        self._traj = []
        self._stop_send = threading.Event()
        self._moving = False
        self._send_thread = None
        self._dt = 0.01


class FakeArm:
    def __init__(self):
        self._ctrl_rate = 500.0
        self._running = False


def _load_main_thread(stop):
    """CPU-bound pure Python + allocations (vision loop stand-in)."""
    junk = []
    while not stop.is_set():
        s = 0
        for i in range(20000):
            s += i * i
        junk.append([object() for _ in range(2000)])
        if len(junk) > 50:
            junk = junk[25:]
        time.sleep(0.004)


try:                                   # GIL-holding C call (PyDLL does not release)
    _usleep = ctypes.PyDLL("libc.so.6").usleep
except Exception:                      # noqa: BLE001 — non-Linux: B_cam degrades to sleep
    _usleep = None


def _cam_like_load(stop, hold_ms: float) -> None:
    """~30 Hz bursts of hold_ms that keep the GIL — stands in for the
    --IK poll path (wait_for_frames + MJPG decode + imshow) without a camera."""
    while not stop.is_set():
        time.sleep(1.0 / 30.0)
        if _usleep is not None:
            _usleep(int(hold_ms * 1000))
        else:
            end = time.perf_counter() + hold_ms / 1e3
            while time.perf_counter() < end:
                pass


def run_mode(mode: str, out: str, holds: str = "3,8,20") -> None:
    cfg = _setup()
    from reBotArm_control_py.controllers.rebotarm_endpose_controller import RebotArmEndPose
    from reBotArm_control_py.actuator.rebotarm import RebotArm
    from utils import smooth_motion as sm
    from utils.ik_session import TrajectoryRunner
    tr = plan_trajs(cfg)
    scfg = {**sm.DEFAULTS, **(cfg["robot"].get("motion_smoothing") or {})}
    results = {}
    # B_join mirrors plain main.py motion (main thread only joins);
    # B_cam_<ms> mirrors --IK's per-frame GIL-holding camera work.
    scens = ["A", "B"] + (["B_join"] + [f"B_cam_{h}" for h in holds.split(",")]
                          if mode == "after" else [])
    for scen in scens:
        q0 = tr["A_q_home"] if scen == "A" else tr["B"][0][0]
        c = FakeCtrl(q0)
        arm = FakeArm()
        log = []
        stream = None
        if mode == "after":
            stream = sm.SetpointStream(6)
            c._smooth_stream = stream
            if scen == "A":
                sm.tune_runtime(scfg)

        def cb(_arm, dt, c=c, stream=stream, log=log):
            now = time.perf_counter()
            if stream is not None:
                stream.tick(c, now, float(scfg["vel_ff_gain"]), float(scfg["vel_ff_max"]))
            log.append((now, c._q_target.copy(), c._qd_target.copy()))

        arm._ctrl_fn = cb
        arm._running = True
        stats: dict = {}
        if mode == "after":
            th = threading.Thread(target=sm.deadline_control_loop, args=(arm, 0, stats), daemon=True)
        else:
            th = threading.Thread(target=RebotArm._control_loop_impl, args=(arm,), daemon=True)
        th.start()
        stop = threading.Event()
        time.sleep(0.2)
        t_start = time.perf_counter()
        if scen == "A":
            c._traj = [p.copy() for p in tr["A"]]
            c._moving = True
            if mode == "after":
                st = {}
                snd = threading.Thread(target=sm.smooth_send_loop, args=(c, stream, 2.0, scfg, tr["fk"], st), daemon=True)
            else:
                snd = threading.Thread(target=RebotArmEndPose._send_loop, args=(c, 2.0), daemon=True)
            snd.start()
            ld = threading.Thread(target=lambda: None)
            # main-thread load while the move runs
            stopper = threading.Timer(2.6, stop.set); stopper.start()
            _load_main_thread(stop)
            snd.join()
        else:
            runner = TrajectoryRunner(c, 0.01, smooth_cfg=scfg, fk=tr["fk"])
            box = {}

            def go():
                for seg in tr["B"]:
                    box.setdefault("res", []).append(runner.run(seg).status)
                stop.set()
            g = threading.Thread(target=go, daemon=True); g.start()
            if scen == "B_join":
                g.join()                       # plain main.py: main thread only joins
            elif scen.startswith("B_cam"):
                _cam_like_load(stop, float(scen.split("_")[2]))
                g.join()
            else:
                _load_main_thread(stop)        # original busy-main-thread variant
                g.join()
        time.sleep(0.3)
        arm._running = False
        th.join()
        results[scen] = {"t": [l[0] - t_start for l in log], "q": [l[1].tolist() for l in log],
                         "qd": [l[2].tolist() for l in log], "stats": stats}
    Path(out).write_text(json.dumps(results))


def simulate(t, q, qd, q_meas0, T_end):
    """Replay the per-tick command (ZOH) through the MIT joint model."""
    t = np.asarray(t); q = np.asarray(q); qd = np.asarray(qd)
    h = 0.0002
    ts = np.arange(max(t[0], -0.1), min(t[-1], T_end), h)
    k = np.searchsorted(t, ts, side="right") - 1
    k = np.clip(k, 0, len(t) - 1)
    d = KP * (q_meas0 - q[0])           # residual load holding the sag
    x = np.array(q_meas0, dtype=np.float64); v = np.zeros(6)
    X = np.empty((len(ts), 6)); Vv = np.empty((len(ts), 6))
    for i, kk in enumerate(k):
        tau = KP * (q[kk] - x) + KD * (qd[kk] - v) - VISC * v - COUL * np.tanh(v / 0.02) + d
        v = v + h * tau / INERTIA
        x = x + h * v
        X[i] = x; Vv[i] = v
    return ts, X, Vv, k


def metrics(res, q_meas0):
    t = np.asarray(res["t"]); q = np.asarray(res["q"]); qd = np.asarray(res["qd"])
    m = {}
    dtk = np.diff(t)
    mov = (t > 0.0)
    m["ctrl_tick_ms_std"] = float(np.std(dtk[mov[1:]]) * 1e3)
    m["ctrl_tick_ms_max"] = float(np.max(dtk[mov[1:]]) * 1e3)
    m["ctrl_rate_hz"] = float(1.0 / np.mean(dtk[mov[1:]]))
    dq = np.abs(np.diff(q, axis=0))
    chg = np.any(dq > 1e-12, axis=1)
    tc = t[1:][chg]
    if len(tc) > 2:
        iv = np.diff(tc)
        m["cmd_update_ms_mean"] = float(np.mean(iv) * 1e3)
        m["cmd_update_ms_std"] = float(np.std(iv) * 1e3)
    m["cmd_step_max_deg"] = float(np.degrees(np.max(dq)))
    T_end = t[-1]
    ts, X, V, k = simulate(t, q, qd, q_meas0, T_end)
    dec = 5   # 1 kHz analysis
    ts, X, V = ts[::dec], X[::dec], V[::dec]
    h = 0.001
    A = np.gradient(V, h, axis=0)
    J = np.gradient(A, h, axis=0)
    act = np.any(np.abs(V) > 0.01, axis=1)
    from numpy.lib.stride_tricks import sliding_window_view
    w = 51
    pad = np.pad(V, ((w // 2, w // 2), (0, 0)), mode="edge")
    Vs = sliding_window_view(pad, w, axis=0).mean(axis=-1)
    rip = V - Vs
    m["vel_ripple_rms_mrad_s"] = float(np.max(np.sqrt(np.mean(rip[act] ** 2, axis=0))) * 1e3)
    m["acc_peak_rad_s2"] = float(np.max(np.abs(A[act])))
    m["jerk_rms_rad_s3"] = float(np.max(np.sqrt(np.mean(J[act] ** 2, axis=0))))
    kk = np.clip(np.searchsorted(t, ts, side="right") - 1, 0, len(t) - 1)
    errv = X - q[kk]                          # signed tracking error (not |.| —
    m["track_err_max_deg"] = float(np.degrees(np.max(np.abs(errv[act]))))   # band needs phase)
    vmax = float(np.max(np.abs(V)))
    m["peak_joint_vel_rad_s"] = vmax
    m["duration_s"] = float(ts[act][-1] - ts[act][0]) if act.any() else 0.0
    # shared 2-20 Hz tremor metric — identical function to the on-robot report.
    # On the TRACKING ERROR: absolute band RMS is swamped by the intended
    # motion's own 2-20 Hz content; err band = motion the command never asked for.
    from utils.motion_trace import band_tremor
    tr2 = band_tremor(errv, ts)
    j = int(np.argmax(tr2["rms_mrad"]))
    m["tremor_err_rms_mrad"] = float(tr2["rms_mrad"][j])
    m["tremor_err_fpeak_hz"] = float(tr2["f_peak_hz"][j])
    m["tremor_err_joint"] = float(j + 1)
    tra = band_tremor(X, ts)                  # absolute (spec metric, hold-seg use)
    m["tremor_abs_rms_mrad"] = float(max(tra["rms_mrad"]))
    for k2 in ("gap_lt_2p5ms", "gap_2p5_6ms", "gap_gt_6ms", "overruns", "cb_ms_max"):
        if res.get("stats") and k2 in res["stats"]:
            m[k2] = float(res["stats"][k2])
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["before", "after"])
    ap.add_argument("--out")
    ap.add_argument("--holds", default="3,8,20", help="B_cam GIL-hold ms, csv")
    a = ap.parse_args()
    if a.mode:
        run_mode(a.mode, a.out, a.holds)
        return 0
    outdir = Path("/tmp/grasp_ana/smooth"); outdir.mkdir(parents=True, exist_ok=True)
    for md in ("before", "after"):
        subprocess.run([sys.executable, __file__, "--mode", md, "--out", str(outdir / f"{md}.json"),
                        "--holds", a.holds], check=True)
    cfg = _setup()
    tr = plan_trajs(cfg)
    rows = {}
    for md in ("before", "after"):
        r = json.loads((outdir / f"{md}.json").read_text())
        rows[md] = {sc: metrics(r[sc], tr["A_q_home"] + SAG if sc == "A" else tr["B"][0][0])
                    for sc in r}
    titles = {"A": "A: move_to_traj CLIK move (G mode), 2.0 s",
              "B": "B: --IK runner joint seg + 4 cm Cartesian lift (busy main)",
              "B_join": "B_join: same B segs, main thread only join()s (plain main.py)",
              "B_cam": "B_cam_<ms>: same B segs, ~30 Hz GIL-holds of <ms> (camera stand-in)"}
    for sc in rows["after"]:
        title = titles.get(sc) or titles["B_cam"]
        if sc.startswith("B_cam"):
            title += f" hold={sc.split('_')[2]} ms"
        print(f"\n{title}")
        print(f"  {'metric':28s} {'before':>10s} {'after':>10s}")
        for kx in rows["after"][sc]:
            b = rows["before"].get(sc, {}).get(kx, float("nan"))
            af = rows["after"][sc].get(kx, float("nan"))
            print(f"  {kx:28s} {b:10.3f} {af:10.3f}")
    bj = rows["after"].get("B_join", {}).get("tremor_err_rms_mrad")
    print("\nhold ms -> tremor_err_rms_mrad (B_cam vs B_join):")
    if bj is not None:
        print(f"    join    {bj:8.3f}")
    for sc in sorted(s for s in rows["after"] if s.startswith("B_cam")):
        print(f"  {sc.split('_')[2]:>7s} {rows['after'][sc]['tremor_err_rms_mrad']:8.3f}"
              f"   (gaps>2.5ms: {rows['after'][sc].get('gap_2p5_6ms',0)+rows['after'][sc].get('gap_gt_6ms',0):.0f})")
        if bj is not None and rows["after"][sc]["tremor_err_rms_mrad"] <= bj:
            print("    [warn] no tremor increase vs B_join — GIL-stall hypothesis weakens at this hold")
    (outdir / "metrics.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
