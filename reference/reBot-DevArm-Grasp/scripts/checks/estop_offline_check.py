"""Offline verification of the Ctrl+Space E-STOP — FAKE arm/gripper/camera.

Never opens the real arm, gripper, camera or any GUI window, and never
touches the desktop's GNOME shortcuts. The real code runs on top of
the fakes: RebotArmEndPose (CLIK move_to_traj), GraspDriver (500 Hz loop
callback + gripper state machine), TeachLock, the IK session and the
main.py motion functions.

    python scripts/checks/estop_offline_check.py            # all scenarios
    python scripts/checks/estop_offline_check.py --only ik  # subset (normal|startup|teach|ik|exit|same)
    python scripts/checks/estop_offline_check.py --rust-guard [--real-evdev]  # 20261129-03 T3 Stage B
"""
from __future__ import annotations

import argparse
import builtins
import importlib.util
import json
import math
import os
import select
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402

# ---- no GUI at all -----------------------------------------------------------
_KEYQ: list = []          # scripted keys: (t_monotonic, keycode)
cv2.imshow = lambda *a, **k: None
cv2.namedWindow = lambda *a, **k: None
cv2.destroyAllWindows = lambda *a, **k: None
cv2.getWindowProperty = lambda *a, **k: 1.0


def _fake_waitkey(delay=0):
    time.sleep(max(delay, 1) / 1000.0)
    now = time.monotonic()
    for i, (t, k) in enumerate(_KEYQ):
        if now >= t:
            _KEYQ.pop(i)
            return k
    return -1


cv2.waitKey = _fake_waitkey

from utils.camera_utils import load_config  # noqa: E402
from drivers.robot.grasp_driver import GraspDriver, ensure_rebot_sdk_in_syspath  # noqa: E402

CFG = load_config(ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))
from reBotArm_control_py.controllers import RebotArmEndPose  # noqa: E402
from utils import estop as ES  # noqa: E402

READY = CFG["robot"]["ready_pose"]
N = 6


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
class St:
    def __init__(self, pos=0.0):
        self.pos, self.vel, self.torq, self.t_mos, self.status_code = pos, 0.0, 0.0, 30.0, 0


class Motor:
    def __init__(self):
        self.st = St()

    def get_state(self):
        return self.st

    def request_feedback(self):
        pass


class Group:
    def __init__(self, names, kp, kd, log, kind):
        self._jcfgs = [SimpleNamespace(name=n) for n in names]
        self._mm = {n: Motor() for n in names}
        self._mit_kp = np.array(kp, float)
        self._mit_kd = np.array(kd, float)
        self._pv_vlim = np.full(len(names), 5.0)
        self.log = log
        self.kind = kind
        self.cmd = None

    @property
    def num_joints(self):
        return len(self._jcfgs)

    def mode_mit(self, kp=None, kd=None):
        return True

    def mode_pos_vel(self, vlim=None):
        return True

    def enable(self):
        pass

    def disable(self):
        pass

    def _poll_feedback(self):
        pass

    def _request_feedback(self):
        pass

    def send_mit(self, pos, vel=None, kp=None, kd=None, tau=None):
        self.cmd = (np.array(pos, float).copy(), None if kp is None else np.array(kp, float).copy(),
                    None if tau is None else np.array(tau, float).copy())
        self.log.append((time.perf_counter(), self.cmd[0].copy()))

    def send_pos_vel(self, pos, vlim=None):
        self.send_mit(pos)

    def get_positions(self, request_feedback=True):
        return np.array([self._mm[j.name].st.pos for j in self._jcfgs])


class FakeArm:
    """500 Hz loop + first-order joint tracking; `hand` overrides the arm
    pose while a teach session is compliant (operator moving it)."""

    def __init__(self, q0):
        self.arm_log, self.grip_log = [], []
        self.arm = Group([f"j{i+1}" for i in range(N)], [50, 150, 150, 30, 30, 20], [3, 10, 10, 1.5, 1.5, 1], self.arm_log, "arm")
        self.grip = Group(["gripper"], [0], [0], self.grip_log, "grip")
        for i, m in enumerate(self.arm._mm.values()):
            m.st.pos = float(q0[i])
        self.grip._mm["gripper"].st.pos = 0.02
        self.groups = {"arm": self.arm, "gripper": self.grip}
        self.has_gripper = True
        self.arm_control_mode = "mit"
        self._running = False
        self.hand = None              # callable(t) -> q, or None
        self.obj_pos = 1.2            # gripper contact angle (object width)
        self.disconnects = []
        self.rng = np.random.default_rng(1)

    def connect(self):
        pass

    def start_control_loop(self, fn, rate=None):
        self._running = True
        self._fn = fn
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        dt = 0.002
        nxt = time.perf_counter()
        while self._running:
            self._fn(self, dt)
            self._physics(dt)
            nxt += dt
            s = nxt - time.perf_counter()
            if s > 0:
                time.sleep(s)
            else:
                nxt = time.perf_counter()

    def _physics(self, dt):
        ms = list(self.arm._mm.values())
        q = np.array([m.st.pos for m in ms])
        if self.hand is not None:
            qn = np.asarray(self.hand(time.perf_counter()), float)
        elif self.arm.cmd is not None:
            qn = q + (self.arm.cmd[0] - q) * (1 - math.exp(-dt / 0.03))
        else:
            qn = q
        qn = qn + self.rng.normal(0, 2e-6, N)
        for m, a, b in zip(ms, q, qn):
            m.st.vel = (b - a) / dt
            m.st.pos = float(b)
        g = self.grip._mm["gripper"].st
        if self.grip.cmd is not None:
            pos, kp, tau = self.grip.cmd
            if kp is not None and kp[0] > 0:
                g.vel = (pos[0] - g.pos) * 15.0
            elif tau is not None and abs(tau[0]) > 0:
                g.vel = -2.0 if g.pos > self.obj_pos else 0.0
            else:
                g.vel = 0.0
            g.pos += g.vel * dt

    def get_state(self, request_feedback=True):
        ms = list(self.arm._mm.values()) + [self.grip._mm["gripper"]]
        return (np.array([m.st.pos for m in ms]), np.array([m.st.vel for m in ms]), np.zeros(N + 1))

    def stop_control_loop(self):
        self._running = False

    def disconnect(self):
        es = ES.get_active()
        self.disconnects.append({"t": time.perf_counter(), "estop_latched": bool(es is not None and es.latched),
                                 "q": self.get_state()[0][:N].tolist()})
        self.stop_control_loop()

    def disable_all(self):
        pass


class FakeCam:
    def __init__(self, color=None, depth=None):
        self.color = color if color is not None else np.zeros((720, 1280, 3), np.uint8)
        self.depth = depth if depth is not None else np.zeros((720, 1280), np.uint16)

    def get_frame(self):
        time.sleep(0.01)
        return self.color.copy(), self.depth.copy()

    def open(self):
        pass

    def warm_up(self, n):
        pass

    def close(self):
        pass

    K = np.array([[600, 0, 640], [0, 600, 360], [0, 0, 1]], float)


def load_main():
    spec = importlib.util.spec_from_file_location("main_mod", ROOT / "scripts/main.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = load_main()
_GF = sys.modules["utils.grasp_flow"]  # moved helpers resolve names here now
_TF = sys.modules["utils.teach_flow"]


def make_rig(q0, estop=True, gripper_calls=None):
    ES._ACTIVE = None
    arm = FakeArm(q0)
    ctrl = RebotArmEndPose(arm, arm_control_mode="mit")
    gd = GraspDriver(arm, ctrl, gripper_config=CFG["robot"].get("gripper"), repo_root=CFG["robot"].get("repo_root"))
    gd.start()
    calls = gripper_calls if gripper_calls is not None else []
    for name in ("open_gripper", "grasp", "release_gripper", "rest_gripper"):
        f = getattr(gd, name)

        def w(*a, _f=f, _n=name, **k):
            es = ES.get_active()
            rec = {"t": time.perf_counter(), "call": _n, "latched": bool(es is not None and es.latched)}
            calls.append(rec)
            try:
                return _f(*a, **k)
            except BaseException as exc:
                rec["raised"] = type(exc).__name__
                raise
        setattr(gd, name, w)
    gstates = []
    tick = gd.gripper_tick

    def gt(dt=0.0):
        tick(dt)
        gstates.append((time.perf_counter(), gd._state, float(gd._target_pos)))
    gd.gripper_tick = gt
    es = hk = None
    if estop:
        cfg = dict(CFG.get("estop") or {})
        cfg.update(gnome_shortcut="never", backends=["udp", "evdev"])   # never touch the desktop
        es, hk = ES.install(cfg, ctrl, gd, Path(tempfile.mkdtemp(prefix="estop_sim_")))
    time.sleep(0.05)
    return SimpleNamespace(arm=arm, ctrl=ctrl, gd=gd, es=es, hk=hk, calls=calls, gstates=gstates)


def stop_rig(r):
    if r.hk is not None:
        r.hk.stop()
    r.arm.stop_control_loop()
    time.sleep(0.02)


def trig_when(r, cond, delay=0.0, via="udp", timeout=120.0):
    """Background trigger once cond() is true; returns dict with trigger time."""
    out = {}

    def run():
        t_end = time.monotonic() + timeout
        while not cond():
            if time.monotonic() > t_end:
                out["timeout"] = True
                return
            time.sleep(0.002)
        time.sleep(delay)
        out["t"] = time.perf_counter()
        if via == "udp":
            ES.send_udp_trigger(int(r.es.cfg["udp_port"]), "sim-udp")
        elif via == "window":
            _KEYQ.append((0.0, ord("e")))
        elif via == "evdev":
            fake_evdev_press(r)
        else:
            r.es.trigger("sim-direct")
    threading.Thread(target=run, daemon=True).start()
    return out


_EVDEV = {}


def fake_evdev_press(r):
    """Drive the REAL evdev reader through a FIFO with kernel input_event structs."""
    st = _EVDEV.get(id(r))
    if st is None:
        fifo = tempfile.mktemp(prefix="estop_kbd_")
        os.mkfifo(fifo)
        ch = ES.EvdevChord(r.es.trigger, node_fn=lambda: [fifo])
        th = threading.Thread(target=lambda: _EVDEV.__setitem__("w", os.open(fifo, os.O_WRONLY)))
        th.start()
        ch.start()
        th.join()
        st = _EVDEV[id(r)] = (ch, _EVDEV.pop("w"))
    ch, w = st
    ev = lambda c, v: struct.pack(ES._EV_FMT, 0, 0, 1, c, v) + struct.pack(ES._EV_FMT, 0, 0, 0, 0, 0)
    os.write(w, ev(29, 1) + ev(57, 1) + ev(57, 0) + ev(29, 0))


def analyse(r, trig, t_release, name, q_rest=None):
    if "t" not in trig:
        print(f"!! {name}: scripted trigger never fired (timeout={trig.get('timeout')}) — skipping analysis")
        return {"scenario": name, "gripper_states_while_latched": [], "gripper_calls_while_latched": [],
                "trigger_timeout": True}
    log = list(r.arm.arm_log)          # one snapshot (control thread keeps appending)
    T = np.array([a[0] for a in log])
    Q = np.array([a[1] for a in log])
    sl = list(r.es.sent_log)
    rep = r.es.report
    t_first = sl[0][0] if sl else float("nan")
    k = int(np.searchsorted(T, t_first))
    jump = float(np.max(np.abs(Q[k] - Q[k - 1]))) if 0 < k < len(Q) else float("nan")
    seg = (T >= T[k - 1]) & (T <= t_release)
    Ts, Qs = T[seg], Q[seg]
    tt = np.arange(Ts[0], Ts[-1], 0.01)
    Qr = np.stack([np.interp(tt, Ts, Qs[:, j]) for j in range(N)], 1)
    v = np.diff(Qr, axis=0) / 0.01
    vs = (Qr[5:] - Qr[:-5]) / 0.05
    a = (vs[5:] - vs[:-5]) / 0.05 if len(vs) > 10 else np.zeros((1, N))
    st_ret = [s for s in sl if s[2] == "RETRACE"]
    if st_ret:
        tr0 = st_ret[0][0]
        segr = (T >= tr0) & (T <= t_release)
        Tr, Qrr = T[segr], Q[segr]
        tt2 = np.arange(Tr[0], Tr[-1], 0.01)
        Q2 = np.stack([np.interp(tt2, Tr, Qrr[:, j]) for j in range(N)], 1)
        v2 = np.max(np.abs(np.diff(Q2, axis=0) / 0.01)) if len(Q2) > 1 else 0.0
        vs2 = (Q2[5:] - Q2[:-5]) / 0.05
        a2 = np.max(np.abs((vs2[5:] - vs2[:-5]) / 0.05)) if len(vs2) > 10 else 0.0
        st2 = math.degrees(np.max(np.abs(np.diff(Q2, axis=0)))) if len(Q2) > 1 else 0.0
    else:
        v2 = a2 = st2 = 0.0
    tick_step = math.degrees(float(np.max(np.abs(np.diff(Qs, axis=0))))) if len(Qs) > 1 else 0.0
    q_end = Q[T <= t_release][-1]
    # gripper: state/target must not change while latched (except freeze-in-place)
    gs = [g for g in r.gstates if trig["t"] <= g[0] <= t_release]
    g_changes = sorted({(g[1], round(g[2], 3)) for g in gs})
    grip_calls = [c for c in r.calls if c["latched"]]
    res = {
        "scenario": name, "context": rep.get("context"), "source": rep.get("trigger_source"),
        "latency_ms": 1000 * (t_first - trig["t"]),
        "freeze_jump_deg": math.degrees(jump), "v_at_trigger": rep.get("v_cmd_max"),
        "ramp_ms": 1000 * rep.get("ramp_s", 0), "ramp_travel_deg": rep.get("ramp_travel_deg"),
        "max_tick_step_deg(2ms)": tick_step, "max_vel_all": float(np.max(np.abs(v))), "max_acc_all": float(np.max(np.abs(a))),
        "retrace_step_deg(10ms)": st2, "retrace_vel": float(v2), "retrace_acc": float(a2),
        "retrace_s": (rep.get("verify") or {}).get("duration_s"), "pieces": (rep.get("plan") or {}).get("segments"),
        "end_kind": rep.get("end_kind"),
        "end_vs_rest_deg": None if q_rest is None else math.degrees(float(np.max(np.abs(q_end - q_rest)))),
        "gripper_states_while_latched": g_changes, "gripper_calls_while_latched": [(c["call"], c.get("raised")) for c in grip_calls],
        "events": [e["event"] for e in rep.get("events", [])],
    }
    return res


def pr(res):
    if res.get("trigger_timeout"):
        print(f"\n### {res['scenario']}  [trigger timeout — analysis skipped]")
        return
    print(f"\n### {res['scenario']}  [{res['source']} during '{res['context']}']")
    print(f"  freeze: latency {res['latency_ms']:.1f} ms, command jump {res['freeze_jump_deg']:.4f} deg, "
          f"v@trigger {res['v_at_trigger']:.2f} rad/s -> ramp {res['ramp_ms']:.0f} ms / {res['ramp_travel_deg']:.2f} deg")
    print(f"  whole e-stop stream: max 2ms-step {res['max_tick_step_deg(2ms)']:.3f} deg, vel {res['max_vel_all']:.3f} rad/s, acc {res['max_acc_all']:.2f} rad/s^2")
    print(f"  retrace: {res['retrace_s']} s, {res['pieces']} piece(s), step {res['retrace_step_deg(10ms)']:.3f} deg/10ms, "
          f"vel {res['retrace_vel']:.3f} rad/s, acc {res['retrace_acc']:.2f} rad/s^2")
    print(f"  end: {res['end_kind']}  |end - rest| = {res['end_vs_rest_deg']}")
    print(f"  gripper (state,target) while latched: {res['gripper_states_while_latched']}  calls: {res['gripper_calls_while_latched']}")
    print(f"  events: {res['events']}")
    if "teach_stiffen_after_trigger_ms" in res:
        print(f"  teach: TeachLock entered STIFFEN {res['teach_stiffen_after_trigger_ms']:.1f} ms after the key "
              f"(this IS the freeze; the e-stop takes the arm at the hand-over pose {res['latency_ms']:.0f} ms later)")


ALL = []


def recover(r, cam):
    M._estop_recover(r.es, r.ctrl, cam, "sim", 0.5)
    return time.perf_counter()


def q_of(r):
    return np.array(r.ctrl._q_target, float)


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------
def stop_log():
    d = ROOT / "Log/stop/20261110-191655_orange_rectangular_block"
    if not (d / "info.json").is_file():
        return None  # fixture purged 2026-11-16; callers skip
    return json.loads((d / "info.json").read_text())


def sc_startup():
    r = make_rig(np.zeros(N))
    r.es.sent_log = []
    cam = FakeCam()
    tr = trig_when(r, lambda: r.ctrl._send_thread is not None and r.ctrl._send_thread.is_alive(), 1.4, "evdev")
    try:
        M._move_ready(r.ctrl, READY)
        print("!! startup move finished without e-stop")
    except ES.EStopAbort:
        pass
    t_rel = recover(r, cam)
    res = analyse(r, tr, t_rel, "startup: Ctrl+Space(evdev) during the first move to ready", q_rest=np.zeros(N))
    pr(res); ALL.append(res)
    stop_rig(r)


def ready_rig():
    r = make_rig(np.zeros(N))
    M._move_ready(r.ctrl, READY)
    time.sleep(0.4)
    return r


def sc_normal():
    info = stop_log()
    if info is None:
        print("### normal: SKIP (Log/stop/20261110-191655 fixture purged 2026-11-16)")
        return
    g6, p6 = tuple(info["final_grasp6d"]), tuple(info["final_pregrasp6d"])
    cases = [
        ("normal: mid pregrasp move", lambda r, n: n["traj"] >= 1, 1.0, "udp"),
        ("normal: mid grasp descend", lambda r, n: n["traj"] >= 2, 0.7, "udp"),
        ("normal: while the gripper is closing", lambda r, n: r.gd._state == "closing", 0.1, "udp"),
        ("normal: after close, during the return to ready", lambda r, n: n["traj"] >= 3, 1.2, "udp"),
    ]
    for name, cond, delay, via in cases:
        r = ready_rig()
        q_rest = q_of(r).copy()
        r.arm.obj_pos = 1.2
        n = {"traj": 0}
        orig = r.ctrl.move_to_traj

        def mt(*a, _o=orig, **k):
            n["traj"] += 1
            return _o(*a, **k)
        r.ctrl.move_to_traj = mt
        r.es.sent_log = []
        tr = trig_when(r, lambda: cond(r, n), delay, via)
        cam = FakeCam()
        try:
            M._execute_grasp(r.ctrl, r.gd, g6, p6, READY, dry_run=False, table_z_m=0.0,
                             finger_half_span_m=0.0, pregrasp_offset_m=0.08,
                             tabletop_rpy=(g6[3], g6[4], g6[5]))
            print(f"!! {name}: grasp finished without e-stop")
            stop_rig(r)
            continue
        except ES.EStopAbort:
            pass
        t_rel = recover(r, cam)
        res = analyse(r, tr, t_rel, name, q_rest)
        pr(res); ALL.append(res)
        stop_rig(r)


_SIDE_POSES = {}


def _side_grasp_poses():
    """A REAL feasible lateral (non-top) grasp6d/pre6d for the fake rig —
    the Log/stop fixture the other scenarios read was purged, so this
    synthesizes one through the same scored selection the --side flow
    uses (synthetic block -> select_attitude_grasp -> winner poses)."""
    if _SIDE_POSES:
        return _SIDE_POSES["g6"], _SIDE_POSES["p6"]
    import math as _m
    from utils.attitude_candidates import (
        AttitudeConfig, kinematics_for, select_attitude_grasp)
    from utils.grasp_flow import _ik_chain_for_plan
    from scripts.checks.ik_steepest_offline_check import _make_block_detection

    gcfg = dict(CFG["grasp_pipeline"]["grasp"])
    ik_cfg = dict(gcfg.get("ik_candidates") or {})
    ik, qs = _ik_chain_for_plan(None, READY, min_joint_margin_rad=_m.radians(10.0))
    kin = kinematics_for()
    reach, az = 0.45, 0.0
    p = np.array([reach * _m.cos(_m.radians(az)),
                  reach * _m.sin(_m.radians(az)), 0.035])
    azr = _m.radians(az)
    psi = _m.atan2(_m.cos(azr), -_m.sin(azr))
    short = np.array([_m.cos(psi), _m.sin(psi), 0.0])
    grasp, depth, K, T_cb = _make_block_detection(
        p, short_dir_xy=short, jaw_width_m=0.035, object_length_m=0.067)
    w_side = {"tilt_pref": -1.0, "wrist_twist": 0.2, "branch": 0.3,
              "path": 0.1, "margin_pen": 0.3, "sing_pen": 0.2, "clear_pen": 0.1,
              "opening_pen": 0.3, "radial_align": -0.25}
    att = AttitudeConfig(
        mode="scored", side_min_tilt_deg=60.0, ik_margin_deg=10.0,
        weights=w_side, presets={}, finger_half_thickness_m=0.010,
        servo_non_top=False, failed_mode="penalize", failed_penalty=5.0,
        sv_ref=0.15, top_k_report=4, post_grasp_lift=True,
        side_extra_clearance_m=None, side_confirm=False, side_fallback="top")
    g6, p6, info = select_attitude_grasp(
        grasp, depth, K, T_cb,
        table_z_fn=lambda x, y: 0.0, ik_check=ik, q_seed=qs, kin=kin,
        att_cfg=att, grasp_cfg=gcfg, ik_cfg=ik_cfg, max_joint_vel=0.9,
        log=lambda *a, **k: None, measure_mode="center_pixel",
        pregrasp_offset_m=0.08, insertion_depth_m=0.026,
        table_z_m=0.0, min_base_z_m=-0.01, fingertip_clearance_m=0.005,
        top_band_m=0.008, erode_px=3, min_cloud_points=30,
        steepest_max_tilt_deg=40.0, steepest_step_deg=5.0,
        steepest_square_ratio=1.3, steepest_max_open_m=0.075,
        fingertip_beyond_tcp_m=0.0, max_reach_m=0.0)
    sel = (info.get("attitude_select") or {})
    assert g6 is not None and sel.get("family") in ("oblique", "side"), \
        f"side scenario needs a non-top winner, got {sel}"
    _SIDE_POSES.update(g6=tuple(g6), p6=tuple(p6))
    return _SIDE_POSES["g6"], _SIDE_POSES["p6"]


def sc_side():
    """--side post-grasp lift (GRASP_SIDE_FLAG_SWE §8): the same
    _execute_grasp with post_grasp_lift=True — the lateral family's
    straight-up lift before the diagonal return-ready leg. E-stop injected
    during approach / insertion / the lift leg must freeze smoothly and
    retrace through the existing safe_exit path, leaving no dirty state."""
    g6, p6 = _side_grasp_poses()
    cases = [
        ("side: mid pregrasp move", lambda r, n: n["traj"] >= 1, 1.0, "udp"),
        ("side: mid grasp descend", lambda r, n: n["traj"] >= 2, 0.7, "udp"),
        ("side: during post-grasp straight lift", lambda r, n: n["traj"] >= 3, 0.5, "udp"),
    ]
    for name, cond, delay, via in cases:
        r = ready_rig()
        q_rest = q_of(r).copy()
        r.arm.obj_pos = 1.2
        n = {"traj": 0}
        orig = r.ctrl.move_to_traj

        def mt(*a, _o=orig, **k):
            n["traj"] += 1
            return _o(*a, **k)
        r.ctrl.move_to_traj = mt
        r.es.sent_log = []
        tr = trig_when(r, lambda: cond(r, n), delay, via)
        cam = FakeCam()
        try:
            M._execute_grasp(r.ctrl, r.gd, g6, p6, READY, dry_run=False, table_z_m=0.0,
                             finger_half_span_m=0.0, pregrasp_offset_m=0.08,
                             tabletop_rpy=(g6[3], g6[4], g6[5]),
                             post_grasp_lift=True)
            print(f"!! {name}: grasp finished without e-stop")
            stop_rig(r)
            continue
        except ES.EStopAbort:
            pass
        t_rel = recover(r, cam)
        res = analyse(r, tr, t_rel, name, q_rest)
        pr(res); ALL.append(res)
        stop_rig(r)


def sc_teach():
    info = stop_log()
    if info is None:
        print("### teach: SKIP (Log/stop/20261110-191655 fixture purged 2026-11-16)")
        return
    g6, p6 = tuple(info["final_grasp6d"]), tuple(info["final_pregrasp6d"])
    r = ready_rig()
    q_rest = q_of(r).copy()
    from reBotArm_control_py.actuator import load_gravity_compensation_config
    from utils.teach_lock import TeachKinematics
    ctx = {
        "kin": TeachKinematics.for_arm(r.gd._model, N),
        "params": load_gravity_compensation_config("velocity_lock"),
        "mask": [True] * N, "joint_names": tuple(f"j{i+1}" for i in range(N)),
        "joint_lo": r.gd._model.lowerPositionLimit[:N], "joint_hi": r.gd._model.upperPositionLimit[:N],
        "fingertip_beyond_tcp_m": 0.0, "jaw_half_span_m": 0.0, "table_z_fn": lambda x, y: -1.0,
        "timeout_s": 120.0, "pregrasp_offset_m": 0.08,
    }
    out_dir = Path(tempfile.mkdtemp(prefix="estop_stop_"))
    hand = {}

    def stop_hook(gg, pp):
        # Enter → SOFTEN/ACTIVE; then the operator pushes the arm by hand
        _KEYQ.append((time.monotonic() + 0.8, 13))

        def mover():
            tl = None
            while tl is None or tl.state != "ACTIVE":
                tl = r.gd._teach_lock
                time.sleep(0.005)
            q_a = np.asarray(r.arm.get_state()[0][:N], float)
            q_b = q_a + np.radians([8, -6, 5, 10, 0, -15])
            t0 = time.perf_counter()
            Th = 2.5

            def path(t):
                s = min(1.0, max(0.0, (t - t0) / Th))
                s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
                return q_a + s * (q_b - q_a)
            r.arm.hand = path
            hand["t0"] = t0
            while r.gd._teach_lock is not None and r.gd._teach_lock.state in ("SOFTEN", "ACTIVE"):
                time.sleep(0.002)
            # STIFFEN: the motors hold again → the hand lets go
            r.arm.hand = None
        threading.Thread(target=mover, daemon=True).start()
        return M._stop_inspection(FakeCam(), r.ctrl, r.gd, "sim", 0.5, {}, out_dir, gg, pp, teach_ctx=ctx)

    r.es.sent_log = []
    tr = trig_when(r, lambda: "t0" in hand and time.perf_counter() - hand["t0"] > 1.3, 0.0, "window")
    stiff = {}

    def watch_stiffen():
        while "t" not in tr:
            time.sleep(0.001)
        while True:
            tl = r.gd._teach_lock
            if tl is not None and tl.state == "STIFFEN":
                stiff["t"] = time.perf_counter()
                return
            time.sleep(0.0005)
    threading.Thread(target=watch_stiffen, daemon=True).start()
    try:
        M._execute_grasp(r.ctrl, r.gd, g6, p6, READY, dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                         tabletop_rpy=(g6[3], g6[4], g6[5]), stop_hook=stop_hook)
        print("!! teach finished without e-stop")
    except ES.EStopAbort:
        pass
    t_rel = recover(r, FakeCam())
    res = analyse(r, tr, t_rel, "--stop --teach: E key while hand-guiding (compliant)", q_rest)
    res["teach_stiffen_after_trigger_ms"] = 1000 * (stiff.get("t", float("nan")) - tr["t"])
    tl_hist = [s for s in r.es.sent_log[:1]]
    res["teach_note"] = "freeze = TeachLock STIFFEN blend, then e-stop owns the arm at the handover pose"
    pr(res); ALL.append(res)
    stop_rig(r)


def sc_exit():
    """Full main() on fakes: startup, idle e-stop in live view, Q → shutdown,
    Ctrl+Space during the shutdown homing → retrace to ready, no power-off
    while latched, then (Enter) the normal shutdown continues."""
    arm_holder = {}

    def fake_rebotarm():
        a = FakeArm(np.zeros(N))
        arm_holder["arm"] = a
        return a
    M.RebotArm = fake_rebotarm
    M.make_camera = lambda cfg: FakeCam()
    M.load_yolo = lambda cfg, project_root=None: (SimpleNamespace(predict=lambda *a, **k: []), {})
    M.estimate_grasps = lambda *a, **k: []
    _GF.estimate_grasps = M.estimate_grasps
    _TF.estimate_grasps = M.estimate_grasps
    base_load = M.load_config

    def lc(p):
        c = base_load(p)
        c.setdefault("estop", {})
        c["estop"] = {**(c.get("estop") or {}), "gnome_shortcut": "never", "backends": ["udp", "evdev"]}
        return c
    M.load_config = lc
    # 20261129-03: fake rig has no C++ RT plumbing (_cm) — pin the supported
    # python backend explicitly instead of inheriting the fused cpp default.
    sys.argv = ["main.py", "--legacy", "--rt-backend", "python"]
    marks = {}
    t0 = time.monotonic()
    _KEYQ.clear()
    DEADLINE = t0 + 300.0   # bounded sync: never let a scripted wait hang forever

    def driver():
        try:
            _driver_body()
        except BaseException as exc:  # daemon thread: record, never vanish silently
            import traceback
            marks["driver_error"] = "".join(traceback.format_exception(exc))[-2000:]

    def _driver_body():
        # wait for the LIVE-VIEW idle context specifically — the initial
        # context is also "idle", and firing then lands the trigger inside the
        # startup move (different retrace end_kind, shutdown ctx may never set)
        while ES.get_active() is None or "idle (live view)" not in ES.get_active().context:
            if time.monotonic() > DEADLINE:
                marks["timeout"] = "wait-idle"
                return
            time.sleep(0.05)
        es = ES.get_active()
        es.sent_log = []
        time.sleep(1.0)
        marks["idle_trig"] = time.perf_counter()
        ES.send_udp_trigger(int(es.cfg["udp_port"]), "sim idle")
        while es.latched or "idle" not in es.context:
            if time.monotonic() > DEADLINE:
                marks["timeout"] = "wait-idle-event"
                return
            time.sleep(0.05)
        # report["events"] is stamped at release finalize — give it a bounded
        # beat so the snapshot reflects the completed event, not a mid-write dict
        t_rep = time.monotonic()
        while not es.report.get("events") and time.monotonic() - t_rep < 3.0:
            time.sleep(0.02)
        marks["idle_report"] = dict(es.report)
        time.sleep(0.5)
        _KEYQ.append((0.0, ord("q")))
        t_q = time.monotonic()
        while "shutdown" not in es.context:
            if time.monotonic() > DEADLINE:
                marks["timeout"] = "wait-shutdown"
                return
            # a stray waitKey() inside the recover path can eat the scripted
            # key — keep re-arming until the shutdown phase actually starts
            if not _KEYQ and time.monotonic() - t_q > 0.5:
                _KEYQ.append((0.0, ord("q")))
                t_q = time.monotonic()
            time.sleep(0.01)
        # fire the shutdown trigger a fixed beat into the homing stream —
        # arm.cmd presence/10 deg heuristics race short fake homings; the
        # verified rest fold streams for ~3 s so 1.0 s lands mid-motion.
        a = arm_holder["arm"]
        if a.arm.cmd is not None:
            marks["q_ready"] = a.arm.cmd[0].copy()
        time.sleep(1.0)
        es.sent_log = []
        marks["home_trig"] = time.perf_counter()
        ES.send_udp_trigger(int(es.cfg["udp_port"]), "sim shutdown")
    threading.Thread(target=driver, daemon=True).start()
    old_in = builtins.input
    builtins.input = lambda prompt="": (print(prompt + "<simulated Enter>"), "")[1]
    try:
        rc = M.main()
    finally:
        builtins.input = old_in
    a = arm_holder["arm"]
    es = ES.get_active()
    # 20261129-03: both scripted e-stop events must actually have landed —
    # a timeout or a report captured before the latch is a scenario failure,
    # not a pass. Assert rather than print-and-continue.
    assert "timeout" not in marks, f"sc_exit driver timed out: {marks.get('timeout')}"
    assert "driver_error" not in marks, f"sc_exit driver crashed:\n{marks.get('driver_error')}"
    assert "idle_trig" in marks and "idle_report" in marks, \
        f"sc_exit: idle e-stop event never landed (marks={sorted(marks)})"
    assert "home_trig" in marks, \
        f"sc_exit: shutdown e-stop event never landed (marks={sorted(marks)})"
    ir = marks.get("idle_report", {})
    assert ir.get("events"), "sc_exit: idle report captured before any e-stop event"
    print(f"\n### main() end-to-end: idle e-stop in live view -> plan {ir.get('plan')} end={ir.get('end_kind')} "
          f"events={[e['event'] for e in ir.get('events', [])]}")
    rep = es.report
    print(f"### main() end-to-end: Ctrl+Space during shutdown homing -> context '{rep.get('context')}', "
          f"ramp {1000 * rep.get('ramp_s', 0):.0f} ms, retrace {(rep.get('verify') or {}).get('duration_s')} s "
          f"(vel {(rep.get('verify') or {}).get('max_vel', 0):.3f}, acc {(rep.get('verify') or {}).get('max_acc', 0):.2f}), end={rep.get('end_kind')}")
    T = np.array([x[0] for x in a.arm_log]); Q = np.array([x[1] for x in a.arm_log])
    home_trig = marks.get("home_trig")
    print(f"   disconnect calls: {[(d['estop_latched'], round(math.degrees(max(abs(v) for v in d['q'])), 2)) for d in a.disconnects]} "
          f"(latched?, max|q| deg at power-off; normal shutdown homes to 0)")
    if home_trig is None:
        # The scripted shutdown trigger races main()'s key handling — when it
        # never lands the scenario still reports both end-to-end e-stop
        # reports above; there is simply no post-trigger window to analyse.
        print(f"   [SKIP] post-trigger stream analysis (scripted shutdown trigger never landed), rc={rc}")
        return
    held = Q[(T > home_trig)]
    # stream continuity over the whole run
    tt = np.arange(T[0], T[-1], 0.01)
    Qr = np.stack([np.interp(tt, T, Q[:, j]) for j in range(N)], 1)
    i0 = np.searchsorted(tt, home_trig)
    # New shutdown contract: a latched e-stop mid-descent holds and asks the
    # operator (sim Enter is instant) — the window after home_trig may be
    # shorter than one 10 ms sample, in which case there is nothing to
    # differentiate. The old code always ran the resumed homing for seconds.
    if Qr.shape[0] - i0 >= 2:
        v = np.max(np.abs(np.diff(Qr[i0:], axis=0) / 0.01))
        print(f"   from the shutdown trigger to power-off: max vel {v:.3f} rad/s (includes the resumed normal homing at 0.5 rad/s), rc={rc}")
    else:
        print(f"   shutdown powered off within one 10 ms sample of the trigger "
              f"(hold+operator-confirm contract, no resumed homing), rc={rc}")


def sc_same():
    """Without pressing Ctrl+Space the commanded stream must be the same as
    with the e-stop disabled; guarded safe_home == SDK safe_home."""
    info = stop_log()
    if info is None:
        print("### same: SKIP (Log/stop/20261110-191655 fixture purged 2026-11-16)")
        return
    g6, p6 = tuple(info["final_grasp6d"]), tuple(info["final_pregrasp6d"])
    streams = {}
    calls = {}
    for on in (False, True):
        cl = []
        r = make_rig(np.zeros(N), estop=on, gripper_calls=cl)
        M._move_ready(r.ctrl, READY)
        M._execute_grasp(r.ctrl, r.gd, g6, p6, READY, dry_run=False, table_z_m=0.0, pregrasp_offset_m=0.08,
                         tabletop_rpy=(g6[3], g6[4], g6[5]))
        # distinct commanded targets in order (timing-independent)
        Q = [x[1] for x in r.arm.arm_log]
        dist = [Q[0]]
        for q in Q[1:]:
            if np.max(np.abs(q - dist[-1])) > 1e-9:
                dist.append(q)
        streams[on] = np.array(dist)
        calls[on] = [c["call"] for c in cl]
        stop_rig(r)
    a, b = streams[False], streams[True]
    n = min(len(a), len(b))
    print(f"\n### unchanged without Ctrl+Space: distinct targets {len(a)} vs {len(b)}, "
          f"max diff over the shared prefix {math.degrees(float(np.max(np.abs(a[:n] - b[:n])))):.4f} deg, "
          f"final {math.degrees(float(np.max(np.abs(a[-1] - b[-1])))):.4f} deg; gripper calls equal: {calls[False] == calls[True]} {calls[True]}")
    # safe_home equivalence
    outs = []
    for guarded in (False, True):
        q0 = np.radians([30, 100, 70, 10, -50, 20])
        arm = FakeArm(q0)
        ctrl = RebotArmEndPose(arm, arm_control_mode="mit")
        ctrl._running = True
        es = ES.EStop({})
        if guarded:
            ES._guard_controller(es, ctrl)
        seq = []

        class Rec(np.ndarray):
            pass
        tgt = ctrl._q_target

        def sampler(stop=[False]):
            last = None
            while not stop[0]:
                q = tgt.copy()
                if last is None or np.max(np.abs(q - last)) > 0:
                    seq.append(q)
                    last = q
                time.sleep(0.0005)
        st = [False]
        th = threading.Thread(target=sampler, args=(st,), daemon=True)
        th.start()
        for m in arm.arm._mm.values():
            pass
        arm.start_control_loop(lambda a, dt: a.arm.send_mit(ctrl._q_target))
        ctrl.safe_home(max_vel=3.0, timeout=5.0)
        st[0] = True
        th.join()
        arm.stop_control_loop()
        outs.append(np.array(seq))
    k = min(len(outs[0]), len(outs[1]))
    print(f"### guarded safe_home vs SDK safe_home: {len(outs[0])} vs {len(outs[1])} targets, "
          f"max diff {math.degrees(float(np.max(np.abs(outs[0][:k] - outs[1][:k])))):.6f} deg, ends {outs[0][-1].tolist()} / {outs[1][-1].tolist()}")


# ---- 20261129-03 T3: rebot-estop-guard offline scenario (Stage B) ----------
GUARD_BIN_CANDIDATES = (
    ROOT / "rust_core" / "bin" / "rebot-estop-guard",
    ROOT / "rust_core" / "target" / "release" / "rebot-estop-guard",
)
GUARD_UDP_MSG = b"REBOT_ESTOP:Ctrl+Space(rust-evdev)"
_KEY_LEFTCTRL, _KEY_RIGHTCTRL, _KEY_SPACE = 29, 97, 57
_EV_KEY = 0x01


def _guard_bin() -> Path:
    for p in GUARD_BIN_CANDIDATES:
        if p.is_file():
            return p
    raise RuntimeError("rebot-estop-guard binary missing — build rust_core first")


def _ev_inject(code: int, value: int) -> bytes:
    # linux input_event: "llHHi" little-endian, EV_KEY type=1 (same as tests/).
    return struct.pack("<qqHHi", 0, 0, _EV_KEY, code, value)


def sc_rust_guard(real_evdev: bool = False) -> None:
    """Stage B offline check: the Rust guard forwards ONE chord per press to a
    loopback UdpTrigger wired to a no-hardware EStop; heartbeat loss only
    diagnoses — no UDP retry, no signals, child reaped by this checker.

    --real-evdev drops --inject so the guard scans real /dev/input keyboards
    (manual Stage B run; skipped cleanly when no usable device/permission)."""
    es = ES.EStop({**(CFG.get("estop") or {}), "udp_port": 0}, n=6,
                  joint_lo=np.full(6, -1.0), joint_hi=np.full(6, 1.0),
                  log_root=Path(tempfile.mkdtemp(prefix="estop_guard_")))
    es.sent_log = []
    triggers: list[str] = []

    def on_udp(src: str) -> None:
        triggers.append(src)
        es.trigger(src)

    # free loopback port for the test UdpTrigger (never the production 47811)
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    udp = ES.UdpTrigger(on_udp, port)
    udp.start()

    parent, child = socket.socketpair()
    tmp = tempfile.TemporaryDirectory()
    fifo = os.path.join(tmp.name, "inject.fifo")
    os.mkfifo(fifo)
    args = [str(_guard_bin()), "--udp-host", "127.0.0.1", "--udp-port", str(port),
            "--hb-fd", str(child.fileno()), "--heartbeat-ms", "50",
            "--scan-interval-ms", "100"]
    if not real_evdev:
        args += ["--inject", fifo]
    proc = subprocess.Popen(args, pass_fds=(child.fileno(),),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    child.close()
    reader = parent.makefile("rb")
    parent.settimeout(5.0)

    def read_line(timeout: float = 5.0) -> str:
        fd = parent.fileno()
        r, _, _ = select.select([fd], [], [], timeout)
        if not r:
            raise TimeoutError("guard heartbeat line timeout")
        line = reader.readline()
        if not line:
            raise EOFError("guard closed heartbeat")
        return line.decode("ascii", "replace").strip()

    try:
        # versioned, timed handshake before any chord is accepted
        line = read_line()
        assert line.startswith("GUARD_READY v"), f"bad handshake: {line!r}"
        hb = read_line(timeout=3.0)
        assert hb.startswith("HB "), f"expected heartbeat, got {hb!r}"

        def inject(ev: bytes) -> None:
            fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            try:
                os.write(fd, ev)
            finally:
                os.close(fd)

        def drain_udp(timeout: float = 0.8) -> list[bytes]:
            sock_msgs: list[bytes] = []
            end = time.monotonic() + timeout
            # the UdpTrigger consumed the datagrams; count via `triggers`.
            while time.monotonic() < end:
                time.sleep(0.05)
            return sock_msgs

        if not real_evdev:
            # one physical press (incl. autorepeat) -> exactly one forward
            inject(_ev_inject(_KEY_LEFTCTRL, 1) + _ev_inject(_KEY_SPACE, 1)
                   + _ev_inject(_KEY_SPACE, 2) + _ev_inject(_KEY_SPACE, 2)
                   + _ev_inject(_KEY_SPACE, 0) + _ev_inject(_KEY_LEFTCTRL, 0))
            t_end = time.monotonic() + 3.0
            while len(triggers) < 1 and time.monotonic() < t_end:
                time.sleep(0.02)
            assert len(triggers) == 1, f"expected 1 chord forward, got {triggers}"
            assert triggers[0] == "Ctrl+Space(rust-evdev)", triggers
            # autorepeat inside the press must not produce a second datagram
            time.sleep(0.4)
            assert len(triggers) == 1, f"autorepeat re-forwarded: {triggers}"
            inject(_ev_inject(_KEY_RIGHTCTRL, 1) + _ev_inject(_KEY_SPACE, 1)
                   + _ev_inject(_KEY_SPACE, 0) + _ev_inject(_KEY_RIGHTCTRL, 0))
            t_end = time.monotonic() + 3.0
            while len(triggers) < 2 and time.monotonic() < t_end:
                time.sleep(0.02)
            assert len(triggers) == 2, f"second press did not forward: {triggers}"
            # space without ctrl -> nothing
            inject(_ev_inject(_KEY_SPACE, 1) + _ev_inject(_KEY_SPACE, 0))
            time.sleep(0.5)
            assert len(triggers) == 2, f"bare space forwarded: {triggers}"
            # heartbeat loss: closing the parent end must stop the child with
            # rc 0, no extra UDP, no signals — bounded wait + reap here only.
            reader.close()
            parent.close()
            rc = proc.wait(timeout=5.0)
            assert rc == 0, f"guard exit code {rc}"
            time.sleep(0.3)
            assert len(triggers) == 2, "UDP forwarded after heartbeat loss"
            print(f"### rust-guard: 2 presses -> 2 forwards, source={triggers[0]!r}, "
                  f"clean exit rc={rc}, EStop state={es.state}")
        else:
            # real-evdev Stage B: no injection; operator presses Ctrl+Space.
            # Wait bounded for the first forward; heartbeat still monitored.
            print("### rust-guard --real-evdev: press Ctrl+Space on a real keyboard "
                  "(bounded 60 s wait)")
            t_end = time.monotonic() + 60.0
            while not triggers and time.monotonic() < t_end:
                line = ""
                try:
                    line = read_line(timeout=0.5)
                except (TimeoutError, EOFError):
                    pass
                if "DIAG" in line:
                    print(f"   guard diag: {line}")
            assert triggers, "no chord received within 60 s (--real-evdev)"
            assert triggers[0] == "Ctrl+Space(rust-evdev)", triggers
            print(f"### rust-guard --real-evdev: chord forwarded once, source={triggers[0]!r}")
            reader.close()
            parent.close()
            rc = proc.wait(timeout=5.0)
    finally:
        try:
            udp.stop()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            reader.close()
        except Exception:
            pass
        try:
            parent.close()
        except Exception:
            pass
        tmp.cleanup()


def sc_golden():
    """plan_retrace regression: the recorded golden (pre-S-curve estop.py)
    must reproduce bit-identically — _time_segment's default min-jerk
    profile is the contract the retrace depends on."""
    golden = ROOT / "scripts" / "estop_retrace_golden.npz"
    if not golden.exists():
        print("### golden: SKIP (estop_retrace_golden.npz missing)")
        return
    d = np.load(golden)
    P, T, M, q_hold = d["P"], d["T"], d["M"], d["q_hold"]
    Q_ref, info_ref = d["Q"], d["info"]
    Q, info = ES.plan_retrace(P, T, M, q_hold,
                              vel=0.25, acc=0.5, corner_deg=30.0,
                              smooth_window_s=0.06)
    same = bool(np.array_equal(Q, Q_ref))
    print(f"### golden plan_retrace: shape {Q.shape} vs {Q_ref.shape}, "
          f"bit-identical={same}, info={info}")
    if not same:
        diff = float(np.max(np.abs(Q - Q_ref))) if Q.shape == Q_ref.shape else float("nan")
        print(f"    !!! retrace output changed: max|dQ|={diff:.3e} rad")
        ALL.append({"scenario": "golden", "note": f"plan_retrace changed max|dQ|={diff:.3e}"})
    else:
        print("    plan_retrace output bit-identical to pre-change golden")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--rust-guard", action="store_true",
                    help="20261129-03 T3 Stage B: run the rebot-estop-guard "
                         "offline scenario (loopback UdpTrigger + no-hardware "
                         "EStop + synthetic evdev inject; no CAN/motors)")
    ap.add_argument("--real-evdev", action="store_true",
                    help="with --rust-guard: scan real /dev/input keyboards "
                         "instead of FIFO injection (manual Stage B only)")
    a = ap.parse_args()
    if a.rust_guard:
        sc_rust_guard(real_evdev=a.real_evdev)
        return 0
    sel = set(a.only or ["same", "startup", "normal", "side", "teach", "exit"])
    if "golden" in sel:
        sc_golden()
    if "same" in sel:
        sc_same()
    if "startup" in sel:
        sc_startup()
    if "normal" in sel:
        sc_normal()
    if "side" in sel:
        sc_side()
    if "teach" in sel:
        sc_teach()
    if "exit" in sel:
        sc_exit()
    if ALL:
        w = {k: max(float(x[k]) for x in ALL) for k in ("latency_ms", "freeze_jump_deg", "retrace_vel", "retrace_acc", "retrace_step_deg(10ms)", "max_tick_step_deg(2ms)")}
        print("\n=== worst over the triggered scenarios:", json.dumps({k: round(v, 4) for k, v in w.items()}))
        bad_grip = [x["scenario"] for x in ALL if any(r is None for _, r in x["gripper_calls_while_latched"])]
        print("=== gripper commands executed while latched:", bad_grip or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
