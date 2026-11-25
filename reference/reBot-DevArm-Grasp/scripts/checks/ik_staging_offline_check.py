#!/usr/bin/env python3
"""Offline check for joint_staging (ik_candidates.motion) — the j1_first
tremor fix (20261112). Replays the real Log/ik/20261112-102100 block frame
and q_home through plan_all under both modes:

  none      — every staged-eligible segment is byte-identical to a plain
              planner.joint_segment call (zero behaviour change).
  j1_first  — demo_in/demo_out/to_raised/to_home are split into a J1-only
              stage and a J2..J6 stage sharing an at-rest junction row;
              stage marks recorded; whole path still verified.

Then a real IKSession._run_sequence + real TrajectoryRunner + fake 500 Hz
control loop run a staged demo: sub-segment marks appear in the trace, an
Esc mid-'arm'-stage aborts and the retreat pieces split exactly on the
junction (each retimed rest->rest, each re-verified).

    python scripts/checks/ik_staging_offline_check.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.camera_utils import load_config  # noqa: E402
from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402

CFG = load_config(PROJECT_ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

import cv2  # noqa: E402

from utils import ik_candidates as ikc  # noqa: E402
from utils import ik_session as iks  # noqa: E402
from utils.motion_trace import MotionTrace  # noqa: E402
from utils.smooth_motion import (DEFAULTS as SM_DEFAULTS, SetpointStream,  # noqa: E402
                                 deadline_control_loop, tune_runtime)

LOG_DIR = PROJECT_ROOT / "Log/ik/20261112-102100_orange_rectangular_block"


class FakeMotor:
    def __init__(self, pos=0.02):
        self.pos = pos
        self.alive = True

    def get_state(self):
        return SimpleNamespace(pos=self.pos, vel=0.0, torq=0.0) if self.alive else None


class FakeGroup:
    def __init__(self, n=6, pos=0.02):
        self.num_joints = n
        self._jcfgs = [SimpleNamespace(name=f"j{i+1}", vendor="robstride") for i in range(n)]
        self._mm = {jc.name: FakeMotor(pos) for jc in self._jcfgs}
        self._mit_kp = np.zeros(n)
        self._mit_kd = np.zeros(n)
        self._pv_vlim = np.ones(n)


class FakeCtrl:
    def __init__(self, n=6):
        self._n = n
        self._q_target = np.zeros(n)
        self._qd_target = np.zeros(n)
        self._stop_send = threading.Event()
        self._send_thread = None
        self._moving = False
        self._traj = []
        self._dt = 0.01
        self.sent: list = []

    def _loop_cb(self, _arm, _dt):
        self.sent.append((self._q_target.copy(), self._qd_target.copy()))


def load_case():
    info = json.loads((LOG_DIR / "info.json").read_text())
    gcfg = CFG["grasp_pipeline"]["grasp"]
    ik_cfg = gcfg.get("ik_candidates") or {}
    table_z = float(gcfg.get("table_z_m", 0.0))
    planner, pp, lim = iks.build_planner(np.asarray(info["T_hand_eye"]), gcfg, ik_cfg,
                                       lambda x, y: table_z)
    frame = info["block_frame"]
    q_home = np.asarray(info["q_home_rad"], dtype=np.float64)
    templates = ikc.load_templates(ik_cfg)
    return planner, pp, lim, frame, q_home, templates


def check_planning():
    planner, pp, lim, frame, q_home, templates = load_case()
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    by_mode: dict[str, list] = {}
    for mode in ("none", "j1_first"):
        planner.lim.joint_staging = mode
        by_mode[mode] = ikc.plan_all(planner, templates, frame, q_home, pp)
        chk(f"{mode}: candidates feasible",
            all(c["feasible"] for c in by_mode[mode]),
            f"({[c['feasible'] for c in by_mode[mode]]})")

    # -- none: identical to the plain joint_segment calls it replaces.
    # q_demo_deg round-trips through degrees (~1 ulp), so reconstruct from
    # the stored end row and compare at 1e-12 rad (any real change is
    # >> 1e-9; encoder noise is ~1e-4).
    for c in [c for c in by_mode["none"] if c["feasible"]]:
        tr = c["_traj"]
        q_r = tr["demo_in"][-1]
        chk(f"#{c['index']} none demo_in == joint_segment",
            np.allclose(tr["demo_in"],
                        planner.joint_segment(q_home, q_r, lim.demo_joint_vel, lim.demo_joint_acc),
                        atol=1e-12, rtol=0))
        chk(f"#{c['index']} none to_raised == joint_segment",
            np.allclose(tr["to_raised"],
                        planner.joint_segment(q_home, q_r, lim.exec_joint_vel, lim.exec_joint_acc),
                        atol=1e-12, rtol=0))
        chk(f"#{c['index']} none to_home == joint_segment",
            np.allclose(tr["to_home"],
                        planner.joint_segment(tr["lift"][-1], q_home,
                                              lim.exec_joint_vel, lim.exec_joint_acc),
                        atol=1e-12, rtol=0))
        chk(f"#{c['index']} none records no stages", not tr.get("_stages")
            and "stages" not in c["segments"]["demo_in"])

    # -- j1_first: stage invariants on every staged segment ---------------
    print("\nstaged segments (stage: rows / duration):")
    for c in [c for c in by_mode["j1_first"] if c["feasible"]]:
        tr = c["_traj"]
        stg = tr.get("_stages") or {}
        for seg in ("demo_in", "demo_out", "to_raised", "to_home"):
            pts = tr[seg]
            stages = stg.get(seg) or []
            if not stages:
                continue
            bounds = [s for _, s in stages] + [len(pts)]
            desc = " + ".join(f"{nm}[{bounds[i + 1] - s} rows/{(bounds[i + 1] - s) * lim.dt:.1f}s]"
                              for i, (nm, s) in enumerate(stages))
            print(f"  #{c['index']} {c['name']:<11s} {seg:<10s} {desc}")
            for i, (nm, s) in enumerate(stages):
                sub = pts[s: bounds[i + 1] + 1]
                # "constant" = sub-ulp static (the junction row can differ
                # from the stage's interior by ~1e-16 rad of fp rounding).
                if nm == "j1":
                    chk(f"#{c['index']} {seg}/j1: J2-6 constant",
                        bool(np.all(np.abs(sub[:, 1:] - sub[0, 1:]) < 1e-9)))
                elif nm == "arm":
                    chk(f"#{c['index']} {seg}/arm: J1 constant",
                        bool(np.all(np.abs(sub[:, 0] - sub[0, 0]) < 1e-9)))
            for _, s in stages[1:]:
                # junction row is shared; min-jerk ends at rest so the last
                # discrete step into (and first out of) it is ~O(dt^3) rad.
                step_in = float(np.max(np.abs(pts[s] - pts[s - 1])))
                step_out = float(np.max(np.abs(pts[s + 1] - pts[s]))) if s + 1 < len(pts) else 0.0
                chk(f"#{c['index']} {seg} junction at rest",
                    step_in < 1e-4 and step_out < 1e-4,
                    f"(in {math.degrees(step_in):.1e}deg / out {math.degrees(step_out):.1e}deg)")
            okv, stv = planner.verify(pts)
            chk(f"#{c['index']} {seg} verify", okv, stv.get("reason", ""))
        chk(f"#{c['index']} demo_out == reverse(demo_in)",
            np.array_equal(tr["demo_out"], tr["demo_in"][::-1]))
        chk(f"#{c['index']} demo_out stages remapped",
            list(stg["demo_out"]) == ikc._reverse_stage_marks(list(stg["demo_in"]),
                                                            len(tr["demo_in"])))
        chk(f"#{c['index']} stage indices in record",
            "stages" in c["segments"]["demo_in"]
            and c["segments"]["demo_in"]["stages"][0] == ["j1", 0])

    # peak joint velocity per stage vs the single-segment baseline (demo):
    print("\ndemo_in peak joint vel (rad/s), none vs j1_first:")
    for i, c in enumerate([c for c in by_mode["none"] if c["feasible"]]):
        cs = [x for x in by_mode["j1_first"] if x["feasible"]][i]
        vn = np.max(np.abs(np.diff(c["_traj"]["demo_in"], axis=0)) / lim.dt, axis=0)
        vs = np.max(np.abs(np.diff(cs["_traj"]["demo_in"], axis=0)) / lim.dt, axis=0)
        print(f"  #{c['index']} {c['name']:<11s} none {np.round(vn, 2).tolist()}")
        print(f"           {'':<11s} j1st {np.round(vs, 2).tolist()}")
    # J1's stage is timed by the whole-segment T, so its vel/acc profile is
    # the same as unstaged — assert it never exceeds the none profile.
    for i, c in enumerate([c for c in by_mode["none"] if c["feasible"]]):
        cs = [x for x in by_mode["j1_first"] if x["feasible"]][i]
        pn = c["_traj"]["demo_in"][:, 0]
        ps = cs["_traj"]["demo_in"][:, 0]
        vn = float(np.max(np.abs(np.diff(pn)))) / lim.dt
        vs = float(np.max(np.abs(np.diff(ps)))) / lim.dt
        an = float(np.max(np.abs(np.diff(pn, 2)))) / lim.dt ** 2 if len(pn) > 2 else 0.0
        asx = float(np.max(np.abs(np.diff(ps, 2)))) / lim.dt ** 2 if len(ps) > 2 else 0.0
        chk(f"#{c['index']} J1 peak vel staged <= none",
            vs <= vn + 1e-9, f"({vs:.3f} vs {vn:.3f} rad/s)")
        chk(f"#{c['index']} J1 peak acc staged <= none",
            asx <= an + 1e-9, f"({asx:.3f} vs {an:.3f} rad/s^2)")
    print("PLAN CHECK", "PASS" if ok else "FAIL")
    return (0 if ok else 1), planner, lim, q_home, by_mode


def make_session(planner, lim):
    """Real IKSession (via __new__ like motion_trace_offline_check) with a
    real TrajectoryRunner streaming through a real SetpointStream."""
    sess = iks.IKSession.__new__(iks.IKSession)
    stream = SetpointStream(6)
    ctrl = FakeCtrl()
    ctrl._smooth_stream = stream
    ctrl.rebotarm = SimpleNamespace(
        get_state=lambda request_feedback=False: (ctrl._q_target.copy(), None))
    stats: dict = {}
    tr = MotionTrace(capacity_s=60.0, rate_hz=500.0)
    tr.attach(ctrl, FakeGroup(), SimpleNamespace(
        _last_gripper_state=None, _target_pos=0.0, _state="idle", _grip_locked=None))

    sess.c = ctrl
    sess.gd = SimpleNamespace(_trace=tr, _smooth_stats=stats)
    sess.runner = iks.TrajectoryRunner(ctrl, lim.dt, smooth_cfg=dict(SM_DEFAULTS), fk=None)
    sess.cam = SimpleNamespace(get_frame=lambda: (np.zeros((60, 80, 3), np.uint8), None))
    sess._motion_view = "static"
    sess._mv_period = 0.1
    sess._live_t = 0.0
    sess._seg = None
    sess._seg_t0 = 0.0
    sess._seg_stats0 = {}
    sess._seg_dirty = True
    sess._cam_stats = {}
    sess.last_frame = None
    sess.snap_display = np.zeros((60, 80, 3), np.uint8)
    sess.snap_color = sess.snap_display
    sess.status = "T"
    sess.win = "stg_e2e"
    sess.quit = False
    sess.cands = []
    sess.T_c2b = None
    sess.K = None
    sess.scale = 0.5
    sess.hint = ""
    sess.hint_until = 0.0
    sess.record = {"events": [], "candidates": []}
    sess.out_dir = None
    sess.project_root = PROJECT_ROOT
    sess.planner = planner
    sess.lim = lim
    return sess, ctrl, stream, tr, stats


def run_sequence(planner, lim, segs, abort_at):
    """Drive _run_sequence on the fake loop; abort_at=(seg_name, frac_idx)
    fires one Esc once the named sub-segment passes that fractional index.
    Returns (result, mark labels, every pts array handed to runner.run)."""
    sess, ctrl, stream, tr, stats = make_session(planner, lim)
    ctrl._q_target[:] = np.asarray(segs[0][1][0])   # arm sits at the path start (q_home)
    fired = [False]

    def wait_key(ms=1):
        name, frac = abort_at
        if (sess._seg == name and not fired[0]
                and float(sess.runner._state.get("idx", 0.0)) > frac):
            fired[0] = True
            return 27                      # Esc -> smooth stop
        return -1

    orig = (cv2.imshow, cv2.waitKey, cv2.getWindowProperty)
    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = wait_key
    cv2.getWindowProperty = lambda *a, **k: 1
    arm = SimpleNamespace(_ctrl_rate=500.0, _running=True)
    arm._ctrl_fn = lambda _a, _dt: stream.tick(ctrl, time.perf_counter(), 1.0, 1.5)
    tune_runtime(SM_DEFAULTS)
    th = threading.Thread(target=deadline_control_loop, args=(arm, 0, stats), daemon=True)
    th.start()
    seen: list[np.ndarray] = []
    orig_run = sess.runner.run
    sess.runner.run = lambda pts, poll=None: (seen.append(np.asarray(pts).copy()),
                                            orig_run(pts, poll))[1]
    try:
        with tempfile.TemporaryDirectory() as td:
            sess.out_dir = Path(td)         # real _event -> info.json writes
            res = sess._run_sequence(segs, "reverse", "demo")
    finally:
        sess.runner.run = orig_run
        arm._running = False
        th.join(timeout=2.0)
        cv2.imshow, cv2.waitKey, cv2.getWindowProperty = orig
    return res, [m["label"] for m in tr._marks], seen


def check_execution(planner, lim, by_mode):
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    c = next(c for c in by_mode["j1_first"]
             if c["feasible"] and len((c["_traj"].get("_stages") or {}).get("demo_in") or []) > 1)
    tr = c["_traj"]
    stg = tr["_stages"]
    print(f"execution on candidate #{c['index']} {c['name']} staged demo_in/demo_out")

    # 1) clean staged run: sub-segment marks for both directions
    res, marks, seen = run_sequence(
        planner, lim,
        [("to_demo_pose", tr["demo_in"], stg["demo_in"]),
         ("back_home", tr["demo_out"], stg["demo_out"])],
        abort_at=("", 1e9))
    chk("staged sequence done", res["status"] == "done", f"({res['status']})")
    want = ["to_demo_pose/j1", "to_demo_pose/arm", "back_home/arm", "back_home/j1"]
    chk("sub-seg marks", marks[:4] == want and marks[-1] == "idle", f"({marks})")
    # every handed-off run starts where the previous ended (junction shared)
    ok_cont = all(np.allclose(seen[i][0], seen[i - 1][-1]) for i in range(1, len(seen)))
    chk("junction continuity at handoff", ok_cont)

    # 2) Esc mid-'arm' stage -> aborted; retreat split on the junction
    k_arm = stg["demo_in"][1][1]
    res, marks, seen = run_sequence(
        planner, lim,
        [("to_demo_pose", tr["demo_in"], stg["demo_in"])],
        abort_at=("to_demo_pose/arm", 0.4 * (len(tr["demo_in"]) - 1 - k_arm)))
    chk("abort mid-arm -> aborted", res["status"] == "aborted", f"({res['status']})")
    retreat_pts = seen[2:]
    chk("two retreat pieces (j1 junction split)", len(retreat_pts) == 2,
        f"({len(retreat_pts)} runs, marks={marks})")
    if len(retreat_pts) == 2:
        p1, p2 = retreat_pts
        q_mid = tr["demo_in"][k_arm]
        chk("piece1 ends at junction", np.allclose(p1[-1], q_mid, atol=1e-6))
        chk("piece2 starts at junction -> home",
            np.allclose(p2[0], q_mid, atol=1e-6) and np.allclose(p2[-1], tr["demo_in"][0], atol=1e-6))
        for i, p in enumerate((p1, p2)):
            okv, stv = planner.verify(p)
            chk(f"retreat piece{i + 1} verify (rest->rest, no corner spike)",
                okv, stv.get("reason", ""))
    print("EXECUTION CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def check_config_paths():
    """Config surface: default.yaml parses, build_planner maps joint_staging,
    rejects unknown values, and info.json's motion_limits carries the key."""
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    gcfg = CFG["grasp_pipeline"]["grasp"]
    ik_cfg = gcfg.get("ik_candidates") or {}
    chk("default.yaml joint_staging present",
        (ik_cfg.get("motion") or {}).get("joint_staging") == "none")
    planner, pp, lim, *_ = load_case()
    chk("build_planner default -> none", lim.joint_staging == "none")
    bad = dict(ik_cfg)
    bad["motion"] = dict(ik_cfg.get("motion") or {}, joint_staging="bogus")
    try:
        iks.build_planner(np.asarray(json.loads((LOG_DIR / "info.json").read_text())["T_hand_eye"]),
                          gcfg, bad, lambda x, y: 0.0)
        chk("bogus joint_staging rejected", False)
    except ValueError:
        chk("bogus joint_staging rejected", True)
    print("CONFIG CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    rc, planner, lim, q_home, by_mode = check_planning()
    rc |= check_execution(planner, lim, by_mode)
    rc |= check_config_paths()
    raise SystemExit(rc)
