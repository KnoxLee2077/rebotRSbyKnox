"""Offline check: the rewritten safe_exit descent — measured path -> folded
rest -> verified fade/poweroff, and every failure mode holding the arm.

Fake arm/controller only. Never opens CAN, camera, or a GUI.

    python scripts/checks/safe_rest_offline_check.py            # all scenarios
    python scripts/checks/safe_rest_offline_check.py --only 11  # subset
"""
from __future__ import annotations

import builtins
import copy
import math
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.camera_utils import load_config  # noqa: E402
from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402

CFG = load_config(ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from utils import estop as ES  # noqa: E402
import utils.safe_exit as SE  # noqa: E402
from utils.lift_path import (dedupe_poses, load_lift_path, plan_fold_descent,  # noqa: E402
                             rest_is_folded)
from utils.touch_test import make_teach_lock  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402

import estop_offline_check as H  # noqa: E402

READY = CFG["robot"]["ready_pose"]
N = 6
REST_RAD, POINTS_RAD, HOME_RAD = load_lift_path(ROOT.parent.parent / "config" / "rs_lift_path.json")
REST_RAD = np.asarray(REST_RAD, dtype=np.float64)
HOME_RAD = np.asarray(HOME_RAD, dtype=np.float64)
FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAIL.append(name)


def exit_cfg(still_deg=None, confirm=True, track_err_deg=12.0, max_vel=1.0, window_s=0.3,
             fold_mode=None):
    cfg = copy.deepcopy(CFG)
    rs = cfg["robot"].setdefault("rest_settle", {})
    rs["still_deg"] = still_deg
    rs["confirm_before_poweroff"] = bool(confirm)
    rs["max_vel_rad_s"] = float(max_vel)
    rs["window_s"] = float(window_s)
    if fold_mode is not None:
        rs["mode"] = str(fold_mode)
    mon = cfg.setdefault("estop", {}).setdefault("monitor", {})
    mon["track_err_deg"] = float(track_err_deg)
    mon["track_hold_s"] = 0.25
    return cfg


def make_exit_rig(q0=None, estop=False):
    """Real GraspDriver + RebotArmEndPose + 500 Hz fake physics, sitting at
    the measured-path 'home' so safe_exit goes straight into the descent."""
    ES._ACTIVE = None
    q0 = np.asarray(HOME_RAD if q0 is None else q0, dtype=np.float64)
    r = H.make_rig(q0, estop=estop)
    # TCP high above ready-z -> the lift leg is skipped deterministically.
    T = np.eye(4)
    T[2, 3] = float(READY["z"]) + 0.2
    r.gd.get_tcp_pose = lambda: T
    time.sleep(0.05)
    return r


def stop(r):
    try:
        H.stop_rig(r)
    except Exception:
        pass
    ES._ACTIVE = None


def patch_move_ready(order=None):
    """_move_ready is covered by touch_exit_offline_check; here it just
    burns time on the real CLIK path. Stub it, record calls. The real
    signature gained (watch, stop_s) kwargs for the shutdown watchdog —
    the stub returns None = success."""
    orig = SE._move_ready
    calls = [] if order is None else order
    SE._move_ready = lambda c, rc, **k: calls.append("move_ready")
    return calls, orig


class _FakeExitEstop:
    """Minimal estop stand-in for the exit path: a ``latched`` flag plus an
    instant retrace to a fixed end pose. (The real freeze/retrace mechanics
    are covered end-to-end in estop_offline_check.)"""
    def __init__(self, q_end):
        self.latched = False
        self._q_end = np.asarray(q_end, dtype=np.float64)
        self.released = False

    def wait_finished(self, *a, **k):
        return True

    def force_finish(self, *a, **k):
        pass

    def release(self, controller):
        # _estop_exit_hold clears the aborted stream BEFORE release — a stale
        # stream would otherwise resume the old descent for a tick.
        st = getattr(controller, "_smooth_stream", None)
        self.stream_cleared = st is None or getattr(st, "last_q", "unset") is None
        controller._q_target[: len(self._q_end)] = self._q_end
        if getattr(controller, "_qd_target", None) is not None:
            controller._qd_target[: len(self._q_end)] = 0.0
        self.latched = False
        self.released = True
        return {"end_kind": "fake-retrace-end"}


def record_mit(r):
    """Wrap the fake arm group's send_mit: record (kp, tau) per call so the
    fade can be checked on both — kp/kd live in the arrays, tau_ff must be
    scaled by the send_mit wrapper."""
    rec = []
    orig = r.arm.arm.send_mit

    def w(pos, vel=None, kp=None, kd=None, tau=None):
        rec.append((None if kp is None else np.asarray(kp, float).copy(),
                    None if tau is None else np.asarray(tau, float).copy()))
        return orig(pos, vel=vel, kp=kp, kd=kd, tau=tau)

    r.arm.arm.send_mit = w
    return rec


def script_input(events):
    """Scripted console for _wait_operator_poweroff.

    events: list of "enter" | "ctrlc" | "eof" | "text:<line>" (any other
    input() answer, e.g. "text:r" for the r/h prompt). Returns the patch
    target."""
    seq = list(events)

    def fake_input(prompt=""):
        print(prompt, end="")
        if not seq:
            print("<no more scripted input -> EOF>")
            raise EOFError
        ev = seq.pop(0)
        if ev == "enter":
            print("<Enter>")
            return ""
        if ev == "ctrlc":
            print("<Ctrl-C>")
            raise KeyboardInterrupt
        if ev.startswith("text:"):
            print(f"<{ev[5:]}>")
            return ev[5:]
        print("<EOF>")
        raise EOFError

    return fake_input


class Recorders:
    """Count SDO / feedback-request calls per thread on every arm motor."""

    def __init__(self, r):
        self.calls: list[tuple[str, str]] = []
        self._restore = []
        group = r.arm.arm
        for nm, m in group._mm.items():
            orig_req = getattr(m, "request_feedback", None)
            if callable(orig_req):
                def req(_o=orig_req, _nm=nm):
                    self.calls.append((threading.current_thread().name, f"{_nm}.request_feedback"))
                    return _o()
                m.request_feedback = req
                self._restore.append((m, "request_feedback", orig_req))
            if not hasattr(m, "robstride_get_param_f32"):
                def sdo(*_a, _nm=nm, **_k):
                    self.calls.append((threading.current_thread().name, f"{_nm}.sdo"))
                    return 0.0
                m.robstride_get_param_f32 = sdo
                self._restore.append((m, "robstride_get_param_f32", None))
            else:
                orig_sdo = m.robstride_get_param_f32

                def sdo2(*a, _o=orig_sdo, _nm=nm, **k):
                    self.calls.append((threading.current_thread().name, f"{_nm}.sdo"))
                    return _o(*a, **k)
                m.robstride_get_param_f32 = sdo2
                self._restore.append((m, "robstride_get_param_f32", orig_sdo))
        for grp in (r.arm.arm, r.arm.grip):
            for meth in ("_poll_feedback", "_request_feedback"):
                orig = getattr(grp, meth, None)
                if callable(orig):
                    def wrap(_o=orig, _m=meth):
                        def f():
                            self.calls.append((threading.current_thread().name, _m))
                            return _o()
                        return f
                    setattr(grp, meth, wrap())
                    self._restore.append((grp, meth, orig))

    def main_thread_calls(self) -> list[str]:
        return [c for t, c in self.calls if t == "MainThread"]

    def restore(self):
        for obj, attr, orig in self._restore:
            if orig is None:
                try:
                    delattr(obj, attr)
                except Exception:
                    pass
            else:
                setattr(obj, attr, orig)


def no_power_checks(name, r, r_disconnected, kp0):
    ok = len(r.arm.disconnects) == 0 and not r_disconnected[0]
    check(f"{name}: no disconnect/poweroff", ok,
          f"disconnects={len(r.arm.disconnects)}")
    kp_now = np.asarray(r.arm.arm._mit_kp, dtype=np.float64)
    check(f"{name}: _mit_kp unchanged", bool(np.array_equal(kp_now, kp0)),
          f"kp={np.round(kp_now, 1).tolist()}")


# ---------------------------------------------------------------------------
# failure scenarios (disconnect/disable calls must stay 0, _mit_kp untouched)
# ---------------------------------------------------------------------------

def case1_missing_snapshot():
    print("\n=== 1. joint snapshot None -> held, no power cut ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    r.arm.arm._mm["j2"].get_state = lambda: None
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("1", r, r_disconnected, kp0)
    stop(r)


def case2_stream_replaced():
    print("\n=== 2. stream cleared mid-descent -> held ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    stream = r.ctrl._smooth_stream
    fired = {}

    def killer():
        gen0 = stream.gen
        t_end = time.monotonic() + 20.0
        while time.monotonic() < t_end:
            if stream.active and stream.gen > gen0:
                time.sleep(0.2)
                stream.clear()
                fired["cleared"] = stream.gen
                return
            time.sleep(0.005)
        fired["timeout"] = True
    threading.Thread(target=killer, daemon=True).start()
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("stream got cleared", bool(fired.get("cleared")), f"fired={fired}")
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("2", r, r_disconnected, kp0)
    stop(r)


def case3_tracking_error():
    print("\n=== 3. sustained tracking error -> held ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    # j3 reports a frozen snapshot: the command moves on, measured stays.
    m = r.arm.arm._mm["j3"]
    frozen = SimpleNamespace(pos=float(m.st.pos), vel=0.0, torq=0.0,
                             t_mos=30.0, status_code=0)
    m.get_state = lambda: frozen
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("3", r, r_disconnected, kp0)
    stop(r)


def case4_teach_owns_arm():
    print("\n=== 4. TeachLock still owns the arm -> held ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    sess = SimpleNamespace(
        active=False, wants_arm=True, state="ACTIVE",
        _transition_duration=0.0,
        request_stiffen=lambda: None,
        take_handover=lambda: None,
        set_deep_check_fn=lambda *a, **k: None,
        set_deep_check_period=lambda *a, **k: None,
        tick=lambda snaps, now, dt: {
            "status": "OFF", "pos": np.zeros(N), "vel": np.zeros(N),
            "kp": np.zeros(N), "kd": np.zeros(N), "tau": np.zeros(N)},
    )
    r.gd.attach_teach_lock(sess)
    # attach_teach_lock(None) must not actually detach for this scenario.
    orig_attach = r.gd.attach_teach_lock
    r.gd.attach_teach_lock = lambda s: None if s is None else orig_attach(s)
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        r.gd.attach_teach_lock = orig_attach
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("4", r, r_disconnected, kp0)
    r.gd._teach_lock = None
    stop(r)


def case5_estop_mid_move():
    print("\n=== 5. e-stop latches mid-descent -> retrace; operator declines retry -> held ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    es = _FakeExitEstop(HOME_RAD)      # retrace lands back at descent start
    stream = r.ctrl._smooth_stream
    fired = {}

    def killer():
        gen0 = stream.gen
        t_end = time.monotonic() + 20.0
        while time.monotonic() < t_end:
            if stream.active and stream.gen > gen0:
                time.sleep(0.3)
                es.latched = True
                fired["latched"] = True
                return
            time.sleep(0.005)
        fired["timeout"] = True
    threading.Thread(target=killer, daemon=True).start()
    # EOF at the estop prompt -> operator takes over -> _wait_operator_poweroff,
    # EOF again there -> held (no power cut, kp untouched).
    old_in = builtins.input
    builtins.input = script_input(["eof", "eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, es, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("e-stop latched during descent", bool(fired.get("latched")), f"fired={fired}")
    check("estop retrace was awaited + released", bool(es.released), "")
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("5", r, r_disconnected, kp0)
    stop(r)


def case18_fake_estop_retry_enter():
    print("\n=== 18. fake e-stop mid-descent -> Enter -> retry -> verified fold -> off ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    es = _FakeExitEstop(HOME_RAD)
    stream = r.ctrl._smooth_stream
    fired = {}

    def killer():
        gen0 = stream.gen
        t_end = time.monotonic() + 20.0
        while time.monotonic() < t_end:
            if stream.active and stream.gen > gen0:
                time.sleep(0.3)
                es.latched = True
                fired["latched"] = True
                return
            time.sleep(0.005)
        fired["timeout"] = True
    threading.Thread(target=killer, daemon=True).start()
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, es,
                            exit_cfg(still_deg=[5.0] * N, confirm=False))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("e-stop latched during descent", bool(fired.get("latched")), f"fired={fired}")
    check("estop released before retry", bool(es.released), "")
    check("aborted stream cleared before release (no stale resume)",
          bool(getattr(es, "stream_cleared", False)), "")
    check("returns ended", kind == "ended", f"kind={kind}")
    check("disconnect called exactly once", len(r.arm.disconnects) == 1,
          f"disconnects={len(r.arm.disconnects)}")
    check("kp faded to ~0 before poweroff",
          float(np.max(np.asarray(r.arm.arm._mit_kp, float))) < 1e-6,
          f"kp={np.round(np.asarray(r.arm.arm._mit_kp, float), 4).tolist()}")
    check("_q_target ended at measured rest",
          float(np.max(np.abs(np.asarray(r.ctrl._q_target[:N]) - REST_RAD))) < 1e-6,
          f"q_deg={np.round(np.degrees(r.ctrl._q_target[:N]), 1).tolist()}")
    stop(r)


def case19_estop_during_ready_retry():
    print("\n=== 19. e-stop during ready move -> Enter -> retry -> ended ===")
    r = make_exit_rig()
    es = _FakeExitEstop(HOME_RAD)
    orig_mr = SE._move_ready
    fired = {}

    def mr(c, rc, **k):
        if "latched" not in fired:
            es.latched = True      # latch inside the ready move — once only
            fired["latched"] = True
        return orig_mr(c, rc, **k)
    SE._move_ready = mr
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, es,
                            exit_cfg(still_deg=[5.0] * N, confirm=False))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("estop released before retry", bool(es.released), "")
    check("returns ended", kind == "ended", f"kind={kind}")
    check("disconnect called exactly once", len(r.arm.disconnects) == 1,
          f"disconnects={len(r.arm.disconnects)}")
    stop(r)


def case6_single_ctrlc():
    print("\n=== 6. one Ctrl-C at the confirm prompt -> still held ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    old_in = builtins.input
    builtins.input = script_input(["ctrlc", "eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=True))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("6", r, r_disconnected, kp0)
    stop(r)


def case7_still_null_manual_confirm():
    print("\n=== 7. still_deg null -> manual confirm required; Enter at rest -> ended ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=None, confirm=False))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("returns ended", kind == "ended", f"kind={kind}")
    check("disconnect called once (operator confirmed)",
          len(r.arm.disconnects) == 1, f"disconnects={len(r.arm.disconnects)}")
    stop(r)


def case8_blind_reject():
    print("\n=== 8. measured pose >30 deg from home -> reject blind descent ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    # j1 reports a constant 40 deg offset: tracking gate raised so the
    # home-distance check is what fires.
    m = r.arm.arm._mm["j1"]
    orig_state = m.get_state
    off = math.radians(40.0)

    def biased():
        st = orig_state()
        return SimpleNamespace(pos=float(st.pos) + off, vel=float(st.vel),
                               torq=float(st.torq), t_mos=float(st.t_mos),
                               status_code=int(st.status_code))
    m.get_state = biased
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(track_err_deg=90.0, fold_mode="continuous"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("8", r, r_disconnected, kp0)
    stop(r)


def case9_status_code():
    print("\n=== 9. status_code != 0 -> held ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    r.arm.arm._mm["j4"].st.status_code = 0x20
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("9", r, r_disconnected, kp0)
    stop(r)


def case10_deep_check_fail():
    print("\n=== 10. deep-check SDO exception / NaN -> TeachLock fails closed ===")
    for label, fn in (
        ("exception", lambda i: (_ for _ in ()).throw(TimeoutError("sdo timeout"))),
        ("nan", lambda i: float("nan")),
    ):
        r = make_exit_rig()
        session = make_teach_lock(r.gd, r.ctrl, table_z_m=0.0)
        session.set_deep_check_period(5)
        r.gd.attach_teach_lock(session)
        session.request_begin()
        t_end = time.monotonic() + 4.0
        while session.state != "ACTIVE" and time.monotonic() < t_end:
            time.sleep(0.01)
        check(f"10({label}): session ACTIVE", session.state == "ACTIVE",
              f"state={session.state}")
        session.set_deep_check_fn(fn)
        t_end = time.monotonic() + 3.0
        while session.state not in ("STIFFEN", "OFF") and time.monotonic() < t_end:
            time.sleep(0.01)
        reason = str(getattr(session, "_abort_reason", ""))
        check(f"10({label}): STIFFEN/OFF + abort recorded",
              session.state in ("STIFFEN", "OFF") and len(getattr(session, "_aborts", [])) >= 1,
              f"state={session.state} reason={reason!r}")
        # session hands back a hold target — never treats bad SDO as valid
        r.gd.attach_teach_lock(None)
        stop(r)


def case11_normal_full_pass():
    print("\n=== 11. normal: verified fold, smooth fade, single disconnect ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    kd0 = np.asarray(r.arm.arm._mit_kd, float).copy()
    disc_kp = []
    orig_disc = r.arm.disconnect

    def disc():
        disc_kp.append(np.asarray(r.arm.arm._mit_kp, float).copy())
        return orig_disc()
    r.arm.disconnect = disc
    disables = []
    orig_dis = r.arm.disable_all
    r.arm.disable_all = lambda: disables.append(time.monotonic())
    # kp sampled during the fade
    kp_track = []
    sampling = {"on": True}

    def sampler():
        stream = r.ctrl._smooth_stream
        last = None
        while sampling["on"]:
            kp_track.append(float(np.max(np.asarray(r.arm.arm._mit_kp, float))))
            lq = getattr(stream, "last_q", None)
            if lq is not None:
                qt = np.asarray(r.ctrl._q_target[:N], dtype=np.float64)
                # the tick's (qt := q ; last_q := qt) pair is not atomic —
                # allow one-tick slew, flag a real foreign write (>2e-3 rad)
                if float(np.max(np.abs(qt - lq))) > 2e-3:
                    last = ("diverged", float(np.max(np.abs(qt - lq))))
            time.sleep(0.005)
        sampling["last"] = last
    threading.Thread(target=sampler, daemon=True).start()
    rec = Recorders(r)
    old_in = builtins.input
    builtins.input = lambda prompt="": (_ for _ in ()).throw(
        AssertionError("unexpected input prompt in confirm=false run"))
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=False))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        sampling["on"] = False
    check("returns ended", kind == "ended", f"kind={kind}")
    check("disconnect called exactly once", len(r.arm.disconnects) == 1,
          f"disconnects={len(r.arm.disconnects)}")
    check("_q_target ended at measured rest",
          float(np.max(np.abs(np.asarray(r.ctrl._q_target[:N]) - REST_RAD))) < 1e-6,
          f"q_deg={np.round(np.degrees(r.ctrl._q_target[:N]), 1).tolist()}")
    qm, why = SE._measured_q(r.gd)
    check("measured pose is folded+supported rest",
          qm is not None and rest_is_folded(qm) and
          float(np.max(np.abs(qm - REST_RAD))) < math.radians(5.0),
          f"why={why} q_deg={None if qm is None else np.round(np.degrees(qm), 1).tolist()}")
    if kp_track:
        diffs = np.diff(kp_track)
        check("kp fades monotonically", bool(np.all(diffs <= 1e-9)),
              f"start={kp_track[0]:.1f} end={kp_track[-1]:.3f}")
        check("kp reached ~0", kp_track[-1] <= 1e-6,
              f"end={kp_track[-1]:.4f}")
    if disc_kp:
        check("kp ~0 at disconnect (fade before poweroff)",
          float(np.max(disc_kp[0])) <= 1e-6,
          f"kp_at_disconnect={np.round(disc_kp[0], 4).tolist()}")
    check("stream wrote _q_target cleanly (no foreign-write divergence)",
          sampling.get("last") is None, f"last={sampling.get('last')}")
    check("exit thread made 0 SDO/request_feedback calls",
          len(rec.main_thread_calls()) == 0,
          f"calls={rec.main_thread_calls()[:8]}")
    rec.restore()
    r.arm.disable_all = orig_dis
    stop(r)


def case12_no_bus_io():
    print("\n=== 12. dedicated: exit thread issues zero SDO/request_feedback ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    rec = Recorders(r)
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=None, confirm=False))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("exit thread made 0 SDO/request_feedback calls",
          len(rec.main_thread_calls()) == 0,
          f"calls={rec.main_thread_calls()[:8]}")
    check("returns ended (manual confirm path)", kind == "ended", f"kind={kind}")
    rec.restore()
    stop(r)


def case13_stream_owns_target():
    print("\n=== 13. only the stream writes _q_target during descent ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    stream = r.ctrl._smooth_stream
    samples = []
    sampling = {"on": True}

    def sampler():
        while sampling["on"]:
            lq = getattr(stream, "last_q", None)
            if lq is not None and stream.active:
                samples.append((np.asarray(lq, float).copy(),
                                np.asarray(r.ctrl._q_target[:N], float).copy()))
            time.sleep(0.003)
    threading.Thread(target=sampler, daemon=True).start()
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=None, confirm=False))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        sampling["on"] = False
    worst = max((float(np.max(np.abs(a - b))) for a, b in samples), default=0.0)
    check("stream loaded and wrote (samples taken)", len(samples) > 10,
          f"samples={len(samples)}")
    check("last_q == _q_target while streaming (one-tick skew allowed)",
          worst <= 2e-3, f"worst={worst:.2e}")
    check("descent completed (foreign writes would drop the stream)",
          kind == "ended", f"kind={kind}")
    stop(r)


def case14_move_ready_failure():
    print("\n=== 14. _move_ready reports failure -> held, no power cut ===")
    r = make_exit_rig()
    orig = SE._move_ready
    SE._move_ready = lambda c, rc, **k: "测试故障"
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("14", r, r_disconnected, kp0)
    stop(r)


def case15_unexpected_exception():
    print("\n=== 15. unexpected exception mid-exit -> held via operator path ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    orig_pl = SE._exit_clearance_planner
    SE._exit_clearance_planner = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("测试异常"))
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        SE._exit_clearance_planner = orig_pl
    check("returns held", kind == "held", f"kind={kind}")
    no_power_checks("15", r, r_disconnected, kp0)
    stop(r)


def case16_legs_fallback_mode():
    print("\n=== 16. mode=legs + continuous-verify-failure -> per-segment descent ===")
    # mode=legs: the old per-segment replay still works end to end.
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=None, confirm=False, fold_mode="legs"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("mode=legs returns ended", kind == "ended", f"kind={kind}")
    qm, why = SE._measured_q(r.gd)
    check("legs landed folded at rest",
          qm is not None and rest_is_folded(qm) and
          float(np.max(np.abs(qm - REST_RAD))) < math.radians(5.0),
          f"why={why}")
    stop(r)
    # mode=continuous but the planned trajectory fails verify_traj -> the
    # proven per-segment replay runs instead.
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    orig_plan = SE.plan_fold_descent
    SE.plan_fold_descent = lambda *a, **k: (np.zeros((3, N)), 0.0)
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=None, confirm=False, fold_mode="continuous"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        SE.plan_fold_descent = orig_plan
    check("bad continuous plan falls back to legs, ended", kind == "ended", f"kind={kind}")
    qm, why = SE._measured_q(r.gd)
    check("fallback landed folded at rest",
          qm is not None and rest_is_folded(qm) and
          float(np.max(np.abs(qm - REST_RAD))) < math.radians(5.0),
          f"why={why}")
    stop(r)


def case17_home_leg_clearance_unit():
    print("\n=== 17. ready->home clearance check (unit, real model) ===")
    try:
        from reBotArm_control_py.kinematics.inverse_kinematics import (
            IKParams, pos_rot_to_se3, solve_ik)
        from reBotArm_control_py.kinematics.robot_model import (
            get_end_effector_frame, load_robot_model)
        model = load_robot_model()
        data = model.createData()
        fid = model.getFrameId(get_end_effector_frame())
        T = pos_rot_to_se3(
            np.array([READY["x"], READY["y"], READY["z"]], dtype=np.float64),
            roll=float(READY["roll"]), pitch=float(READY["pitch"]), yaw=float(READY["yaw"]))
        res = solve_ik(model, data, fid, T, np.zeros(6),
                       IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6),
                       controlled_joints=6)
        check("ready IK solvable", bool(res.success), "")
        q_ready = np.asarray(res.q[:6], dtype=np.float64)

        class _C:
            pass
        c = _C()
        c._model, c._n = model, 6
        planner = SE._exit_clearance_planner(c, CFG)
        check("clearance planner built", planner is not None, "")
        why = SE._home_leg_clearance(planner, q_ready, HOME_RAD)
        check("ready->home sweep clears (worst body ~0.27 m)", why is None,
              f"why={why}")
        # refusal gate: any checked frame under its limit anywhere on the
        # sweep must refuse (frames stay ~0.2 m up even folded, so stub
        # check_points to exercise the gate itself).
        orig_cp = planner.check_points
        try:
            planner.check_points = lambda q: {"finger": 0.001, "body": 0.30}
            why = SE._home_leg_clearance(planner, q_ready, HOME_RAD)
            check("low finger refuses", why is not None and "指尖" in why, f"why={why}")
            planner.check_points = lambda q: {"finger": 0.30, "body": 0.005}
            why = SE._home_leg_clearance(planner, q_ready, HOME_RAD)
            check("low body refuses", why is not None and "腕部" in why, f"why={why}")
            planner.check_points = lambda q: {"finger": 0.30, "body": 0.30, "camera": 0.005}
            why = SE._home_leg_clearance(planner, q_ready, HOME_RAD)
            check("low camera refuses", why is not None and "相机" in why, f"why={why}")
        finally:
            planner.check_points = orig_cp
    except Exception as exc:
        check("clearance unit check", False, f"exc={exc}")


def case20_real_estop_retry():
    print("\n=== 20. REAL estop mid-descent -> freeze/retrace -> Enter -> retry -> off ===")
    r = make_exit_rig(estop=True)
    calls, orig_mr = patch_move_ready()
    stream = r.ctrl._smooth_stream
    fired = {}

    def killer():
        gen0 = stream.gen
        t_end = time.monotonic() + 30.0
        while time.monotonic() < t_end:
            if stream.active and stream.gen > gen0:
                time.sleep(0.5)          # a bit into the descent
                r.es.trigger("sim-direct")
                fired["latched"] = True
                return
            time.sleep(0.005)
        fired["timeout"] = True
    threading.Thread(target=killer, daemon=True).start()
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, r.es,
                            exit_cfg(still_deg=[5.0] * N, confirm=False))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("real e-stop latched during descent", bool(fired.get("latched")), f"fired={fired}")
    check("estop unlatched after release", not r.es.latched, f"state={r.es._state}")
    check("returns ended", kind == "ended", f"kind={kind}")
    check("disconnect called exactly once", len(r.arm.disconnects) == 1,
          f"disconnects={len(r.arm.disconnects)}")
    check("_q_target ended at measured rest",
          float(np.max(np.abs(np.asarray(r.ctrl._q_target[:N]) - REST_RAD))) < 1e-6,
          f"q_deg={np.round(np.degrees(r.ctrl._q_target[:N]), 1).tolist()}")
    stop(r)


def case21_enter_not_folded_fades():
    print("\n=== 21. non-folded Enter -> D1 default holds (r/h); opt-in fades ===")
    # D1 default: Enter at a non-folded pose must NOT cut power — the
    # prompt offers r=re-run homing / h=keep holding; EOF/eof also holds.
    r = make_exit_rig()                # arm sits at HOME — NOT folded
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    old_in = builtins.input
    builtins.input = script_input(["enter", "h", "eof"])
    try:
        kind = SE._wait_operator_poweroff("[test] mid-air hold", r.ctrl, r.gd)
    finally:
        builtins.input = old_in
    check("default: non-folded Enter -> held, no fade, no disconnect",
          kind == "held" and not r_disconnected[0],
          f"kind={kind} disconnects={len(r.arm.disconnects)}")
    check("default: kp untouched",
          bool(np.array_equal(np.asarray(r.arm.arm._mit_kp, float), kp0)), "")
    stop(r)

    # r -> "retry" lets safe_exit re-run the homing (same retry cap).
    r = make_exit_rig()
    old_in = builtins.input
    builtins.input = script_input(["enter", "text:r"])
    try:
        kind = SE._wait_operator_poweroff("[test] mid-air hold", r.ctrl, r.gd)
    finally:
        builtins.input = old_in
    check("non-folded 'r' returns retry marker", kind == "retry", f"kind={kind}")
    stop(r)

    # opt-in: allow_unfolded_poweroff=True restores the operator-confirmed
    # fade+disconnect from a non-folded pose.
    r = make_exit_rig()
    rec = record_mit(r)
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE._wait_operator_poweroff(
            "[test] mid-air hold", r.ctrl, r.gd, allow_unfolded_poweroff=True)
    finally:
        builtins.input = old_in
    check("opt-in: non-folded Enter -> ended (fade+disconnect)",
          kind == "ended" and len(r.arm.disconnects) == 1,
          f"kind={kind} disconnects={len(r.arm.disconnects)}")
    check("opt-in: kp faded to ~0", float(np.max(np.asarray(r.arm.arm._mit_kp, float))) < 1e-6,
          f"kp={np.round(np.asarray(r.arm.arm._mit_kp, float), 4).tolist()}")
    kps = [float(np.max(k)) for k, _t in rec if k is not None]
    check("opt-in: kp ramped down monotonically (fade, not a step)",
          len(kps) > 5 and kps[-1] < 1e-3 and all(b <= a + 1e-9 for a, b in zip(kps, kps[1:])),
          f"first={kps[0] if kps else None:.1f} last={kps[-1] if kps else None:.4f}" if kps else "no frames")
    tau_seq = [float(np.max(np.abs(t))) for _k, t in rec]
    n_t = len(tau_seq)
    early_tau = max(tau_seq[: max(1, n_t // 2)]) if n_t else 0.0
    late_tau = max(tau_seq[-5:]) if n_t else 0.0
    check("opt-in: tau_ff ramped to ~0 at disconnect (no full-tau step)",
          early_tau > 1e-3 and late_tau < 1e-6,
          f"early={early_tau:.3f} late={late_tau:.6f}")
    stop(r)


def case22_keep_j1():
    print("\n=== 22. keep_j1 in-range: descend folded at current J1 ===")
    q0 = HOME_RAD.copy()
    q0[0] += math.radians(30.0)        # current J1 30 deg off the taught 86 deg
    r = make_exit_rig(q0=q0)
    calls, orig_mr = patch_move_ready()
    loaded = []
    orig_load = r.ctrl._smooth_stream.load
    r.ctrl._smooth_stream.load = lambda Q, dt, **k: (loaded.append(np.asarray(Q).copy()),
                                                     orig_load(Q, dt, **k))[1]
    cfg = exit_cfg(still_deg=[5.0] * N, confirm=False, fold_mode="continuous")
    cfg["robot"]["rest_settle"]["keep_j1"] = True
    # D2: the range must explicitly cover the measured J1 for keep_j1 to
    # take effect (null = never skip the J1 return).
    cfg["robot"]["rest_settle"]["keep_j1_range_deg"] = [
        math.degrees(float(q0[0])) - 5.0, math.degrees(float(q0[0])) + 5.0]
    kind = SE.safe_exit(r.ctrl, r.gd, READY, None, cfg)
    SE._move_ready = orig_mr
    check("returns ended", kind == "ended", f"kind={kind}")
    check("stream loaded trajectories", len(loaded) > 0, f"n={len(loaded)}")
    if loaded:
        j1 = np.concatenate([Q[:, 0] for Q in loaded])
        check("every waypoint keeps J1 at the current angle (no sweep)",
              float(np.max(np.abs(j1 - q0[0]))) < 1e-6,
              f"j1 range {np.degrees(j1.min()):.1f}..{np.degrees(j1.max()):.1f} vs current {np.degrees(q0[0]):.1f}")
    check("_q_target J1 unchanged at rest",
          abs(float(r.ctrl._q_target[0]) - float(q0[0])) < 1e-6,
          f"j1={math.degrees(float(r.ctrl._q_target[0])):.1f}")
    stop(r)


def case23_keep_j1_range_gate():
    print("\n=== 23. keep_j1 range: null / out-of-range -> J1 returns to taught ===")
    q0 = HOME_RAD.copy()
    q0[0] += math.radians(30.0)
    j1_taught = float(REST_RAD[0])   # folded rest keeps the taught J1

    def run(range_cfg):
        r = make_exit_rig(q0=q0)
        calls, orig_mr = patch_move_ready()
        loaded = []
        orig_load = r.ctrl._smooth_stream.load
        r.ctrl._smooth_stream.load = lambda Q, dt, **k: (loaded.append(np.asarray(Q).copy()),
                                                         orig_load(Q, dt, **k))[1]
        cfg = exit_cfg(still_deg=[5.0] * N, confirm=False, fold_mode="continuous")
        cfg["robot"]["rest_settle"]["keep_j1"] = True
        cfg["robot"]["rest_settle"]["keep_j1_range_deg"] = range_cfg
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, cfg)
        SE._move_ready = orig_mr
        j1s = []
        if loaded:
            j1s = np.concatenate([Q[:, 0] for Q in loaded])
        stop(r)
        return kind, j1s

    # null range -> J1 must sweep back to the taught angle: the played
    # trajectories span from the off-taught start down to ~taught J1.
    kind, j1s = run(None)
    check("null range: ended", kind == "ended", f"kind={kind}")
    check("null range: J1 swept back (range spans >10 deg, ends at taught)",
          len(j1s) and float(np.ptp(j1s)) > math.radians(10.0) and
          float(np.max(np.abs(j1s[-1] - j1_taught))) < 1e-6,
          f"j1 ptp={math.degrees(float(np.ptp(j1s))) if len(j1s) else 0:.1f} "
          f"last={math.degrees(float(j1s[-1])) if len(j1s) else 0:.1f} "
          f"vs taught {math.degrees(j1_taught):.1f}")

    # configured range NOT covering q0[0] -> same sweep back
    kind, j1s = run([math.degrees(j1_taught) - 10.0, math.degrees(j1_taught) + 10.0])
    check("out-of-range: ended", kind == "ended", f"kind={kind}")
    check("out-of-range: J1 swept back (range spans >10 deg, ends at taught)",
          len(j1s) and float(np.ptp(j1s)) > math.radians(10.0) and
          float(np.max(np.abs(j1s[-1] - j1_taught))) < 1e-6,
          f"j1 ptp={math.degrees(float(np.ptp(j1s))) if len(j1s) else 0:.1f} "
          f"last={math.degrees(float(j1s[-1])) if len(j1s) else 0:.1f}")


def case24_estop_during_operator_prompt():
    print("\n=== 24. B2: e-stop owns arm at Enter -> retrace, Enter void, re-prompt ===")
    r = make_exit_rig()                # at HOME — non-folded
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    es = _FakeExitEstop(HOME_RAD)
    es.latched = True                  # e-stop already owns the arm
    # Enter#1 lands while latched -> void, retrace awaited, prompt re-shown;
    # Enter#2 -> non-folded r/h -> 'h' holds -> EOF exits held.
    old_in = builtins.input
    builtins.input = script_input(["enter", "enter", "text:h", "eof"])
    try:
        kind = SE._wait_operator_poweroff("[test] prompt", r.ctrl, r.gd, es=es)
    finally:
        builtins.input = old_in
    check("retrace was awaited + released", bool(es.released), "")
    check("returns held (no fade/disconnect)",
          kind == "held" and len(r.arm.disconnects) == 0,
          f"kind={kind} disconnects={len(r.arm.disconnects)}")
    check("kp untouched",
          bool(np.array_equal(np.asarray(r.arm.arm._mit_kp, float), kp0)), "")
    stop(r)


def case25_estop_during_fade():
    print("\n=== 25. B2: e-stop mid-fade -> gains restored, EStopAbort propagates ===")
    r = make_exit_rig()
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    es = _FakeExitEstop(HOME_RAD)
    # latch ~0.2 s into the 0.6 s fade
    def latch():
        time.sleep(0.2)
        es.latched = True
    threading.Thread(target=latch, daemon=True).start()
    try:
        SE._fade_and_disable(r.ctrl, r.gd, check_folded=False, es=es)
        aborted = False
    except ES.EStopAbort:
        aborted = True
    except BaseException:
        aborted = False
    check("EStopAbort raised mid-fade", aborted, "")
    check("gains restored after abort",
          bool(np.array_equal(np.asarray(r.arm.arm._mit_kp, float), kp0)),
          f"kp={np.round(np.asarray(r.arm.arm._mit_kp, float), 3).tolist()}")
    check("no disconnect during aborted fade", len(r.arm.disconnects) == 0,
          f"disconnects={len(r.arm.disconnects)}")
    stop(r)


def case26_measured_divergence_before_home():
    print("\n=== 26. B5: measured != commanded before ready->home -> held ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    # measured j1 reads 15 deg off the command — above track_err_deg=12
    m = r.arm.arm._mm["j1"]
    orig_state = m.get_state
    off = math.radians(15.0)

    def biased():
        st = orig_state()
        return SimpleNamespace(pos=float(st.pos) + off, vel=float(st.vel),
                               torq=float(st.torq), t_mos=float(st.t_mos),
                               status_code=int(st.status_code))
    m.get_state = biased
    home_streamed = []
    orig_load = r.ctrl._smooth_stream.load
    r.ctrl._smooth_stream.load = lambda Q, dt, **k: (home_streamed.append(1),
                                                     orig_load(Q, dt, **k))[1]
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(fold_mode="continuous"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("returns held", kind == "held", f"kind={kind}")
    check("home leg never streamed (no blind motion)", len(home_streamed) == 0,
          f"streams={len(home_streamed)}")
    no_power_checks("26", r, [False], kp0)
    stop(r)


def case27_fold_descent_deviation():
    print("\n=== 27. B6: plan_fold_descent reports deviation; cap forces legs ===")
    route = dedupe_poses([list(HOME_RAD)] + [list(p) for p in reversed(POINTS_RAD)]
                         + [list(REST_RAD)])
    vel, acc = 0.2, 1.0

    # smoothing off (w=0): deviation must be ~0 — taught path untouched
    Q0, dev0 = plan_fold_descent(route, vel, acc, smooth_w=0)
    check("w=0 plan produced", Q0 is not None and len(Q0) > 10,
          f"n={None if Q0 is None else len(Q0)}")
    check("w=0 deviation ~0 (taught path verbatim)", dev0 < 0.5, f"dev={dev0:.3f} deg")

    # smoothing on: deviation must be reported and match the ~7 deg scale
    Q1, dev1 = plan_fold_descent(route, vel, acc, smooth_w=1)
    check("w=1 plan produced", Q1 is not None and len(Q1) > 10, "")
    check("w=1 deviation positive and bounded (<15 deg)",
          0.5 < dev1 < 15.0, f"dev={dev1:.2f} deg")

    # default config: fold_max_dev_deg=null -> smoothing OFF -> dev ~0 path
    # (pinned to the corridor — mode=direct would skip plan_fold_descent)
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=False,
                                     fold_mode="continuous"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("default (dev cap null): ended via verified fold", kind == "ended",
          f"kind={kind}")
    qm, why = SE._measured_q(r.gd)
    check("default landed folded at rest",
          qm is not None and rest_is_folded(qm) and
          float(np.max(np.abs(qm - REST_RAD))) < math.radians(5.0), f"why={why}")
    stop(r)

    # fold_max_dev_deg below the measured deviation -> legs fallback:
    # the descent then runs one _run_leg per route segment (>5 calls).
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    leg_calls = [0]
    orig_leg = SE._run_leg
    SE._run_leg = lambda *a, **k: (leg_calls.__setitem__(0, leg_calls[0] + 1),
                                   orig_leg(*a, **k))[1]
    cfg = exit_cfg(still_deg=[5.0] * N, confirm=False)
    cfg["robot"]["rest_settle"]["mode"] = "continuous"
    cfg["robot"]["rest_settle"]["fold_max_dev_deg"] = 0.1   # << dev1
    cfg["robot"]["rest_settle"]["fold_smooth_w"] = 1
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None, cfg)
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        SE._run_leg = orig_leg
    check("over-cap deviation -> legs fallback -> ended", kind == "ended",
          f"kind={kind}")
    check("legs fallback ran per-segment descent", leg_calls[0] > 5,
          f"leg_calls={leg_calls[0]}")
    qm, why = SE._measured_q(r.gd)
    check("fallback landed folded at rest",
          qm is not None and rest_is_folded(qm) and
          float(np.max(np.abs(qm - REST_RAD))) < math.radians(5.0), f"why={why}")
    stop(r)


def case28_scurve_home_and_descent():
    print("\n=== 28. B8: S-curve speeds + durations within caps ===")
    from utils.estop import _time_segment, _vel_acc, verify_traj
    from utils.lift_path import scurve_time_scale
    # unit: the S-curve arc profile respects vel/acc/jerk on a long leg
    L, m1 = 1.9, 1.0
    V, A, J = 0.2, 1.0, 1.0 / 0.3      # J = acc/start_blend_s estimate
    T, su = scurve_time_scale(L, m1, V, A, J)
    check("scurve finishes the leg", float(su[-1]) >= L - 1e-6,
          f"su[-1]={float(su[-1]):.3f} L={L}")
    check("scurve has cruise (faster than pure ramp)", T < 1.875 * L * m1 / V,
          f"T={T:.2f}s vs minjerk-est={1.875 * L * m1 / V:.2f}s")
    # joint-space trajectory through _time_segment: v/a within caps, jerk ~J
    qa = np.asarray(HOME_RAD, dtype=np.float64)
    qb = np.asarray(REST_RAD, dtype=np.float64)
    Qs = _time_segment(np.array([qa, qb]), V, A, profile="scurve", jerk=J)
    Qm = _time_segment(np.array([qa, qb]), V, A, profile="minjerk")
    vpk, apk = _vel_acc(Qs)
    check("scurve traj peak vel <= cap", vpk <= V + 1e-6, f"vpk={vpk:.3f}")
    check("scurve traj peak acc <= cap", apk <= A + 1e-6, f"apk={apk:.3f}")
    st = 5
    vs = (Qs[st:] - Qs[:-st]) / (st * 0.01)
    ac = (vs[st:] - vs[:-st]) / (st * 0.01)
    jk = (ac[st:] - ac[:-st]) / (st * 0.01)
    jpk = float(np.max(np.abs(jk))) if len(jk) else 0.0
    check("scurve traj jerk bounded (~J, 50 ms window underestimates)",
          jpk <= J * m1 * 1.5 + 1e-6, f"jpk={jpk:.2f} J={J:.2f}")
    tm, ts_ = (len(Qm) - 1) * 0.01, (len(Qs) - 1) * 0.01
    check("scurve faster than min-jerk on the home->rest leg", ts_ < tm,
          f"scurve={ts_:.1f}s minjerk={tm:.1f}s")
    # default profile is unchanged — bit-identical min-jerk regression
    Qd = _time_segment(np.array([qa, qb]), V, A)
    check("default profile == minjerk (bit-identical)",
          bool(np.array_equal(Qd, Qm)), "")
    ok, why, stt = verify_traj(Qs, qa, max_step_rad=math.radians(0.5),
                               max_vel=V, max_acc=A, lo=None, hi=None)
    check("scurve trajectory passes verify_traj", ok, f"why={why} {stt}")
    # full-pipeline timing on the real taught route (home->rest corridor)
    route = dedupe_poses([list(qa)] + [list(p) for p in reversed(POINTS_RAD)]
                         + [list(REST_RAD)])
    Qc, devc = plan_fold_descent(route, V, A, smooth_w=0, profile="scurve", jerk=J)
    ok, why, stt = verify_traj(np.asarray(Qc), qa, max_step_rad=math.radians(0.5),
                               max_vel=V, max_acc=A, lo=None, hi=None)
    check("full descent S-curve verifies", ok,
          f"why={why} dur={stt.get('duration_s', 0):.1f}s stops={stt.get('samples', 0)}")
    print(f"    [info] descent S-curve: {stt.get('duration_s', 0):.1f}s, "
          f"{stt.get('samples', 0)} samples, dev={devc:.2f} deg")


def case29_four_estops_wait_retrace():
    print("\n=== 29. B1: 4th e-stop -> retrace finishes BEFORE operator prompt ===")
    r = make_exit_rig(estop=True)
    calls, orig_mr = patch_move_ready()
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    stream = r.ctrl._smooth_stream
    events = []
    orig_hold = SE._estop_exit_hold
    orig_wop = SE._wait_operator_poweroff

    def hold_spy(es, controller, prompt=True):
        events.append(("hold", bool(prompt), time.monotonic()))
        return orig_hold(es, controller, prompt=prompt)

    def wop_spy(*a, **k):
        events.append(("prompt", None, time.monotonic()))
        return orig_wop(*a, **k)

    SE._estop_exit_hold = hold_spy
    SE._wait_operator_poweroff = wop_spy
    seen_gen = [0]
    stop_flag = {"on": True}

    def killer():
        # trigger the real e-stop once per descent attempt, 4 times total
        for _ in range(4):
            t_end = time.monotonic() + 120.0
            while time.monotonic() < t_end:
                if stop_flag["on"] and stream.active and stream.gen > seen_gen[0]:
                    seen_gen[0] = stream.gen
                    time.sleep(0.3)
                    if stop_flag["on"]:
                        r.es.trigger("sim-direct")
                    break
                time.sleep(0.005)
            # wait until the retrace+release finished before next trigger —
            # release() refreshes _last_trigger_t, so also outwait the 0.4 s
            # debounce or the next trigger() returns "debounced".
            t_end = time.monotonic() + 120.0
            while time.monotonic() < t_end and stop_flag["on"]:
                if not getattr(r.es, "latched", False) and not getattr(r.es, "owns_arm", False):
                    break
                time.sleep(0.02)
            time.sleep(0.5)

    threading.Thread(target=killer, daemon=True).start()
    old_in = builtins.input
    # 3 prompted holds -> Enter=retry; the 4th abort holds silently then
    # hands to _wait_operator_poweroff -> EOF keeps the arm held.
    builtins.input = script_input(["enter", "enter", "enter", "eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, r.es, exit_cfg())
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        SE._estop_exit_hold = orig_hold
        SE._wait_operator_poweroff = orig_wop
        stop_flag["on"] = False
    check("returns held after 4th estop", kind == "held", f"kind={kind}")
    check("no disconnect / kp untouched",
          len(r.arm.disconnects) == 0 and
          bool(np.array_equal(np.asarray(r.arm.arm._mit_kp, float), kp0)),
          f"disconnects={len(r.arm.disconnects)}")
    holds = [e for e in events if e[0] == "hold"]
    prompts = [e for e in events if e[0] == "prompt"]
    check("4 estop holds awaited", len(holds) >= 4, f"holds={len(holds)}")
    check("silent (prompt=False) hold ran before final operator prompt",
          any(p is False for _t, p, _ in holds) and
          (not prompts or holds[-1][2] < prompts[-1][2]),
          f"events={[(e[0], e[1]) for e in events]}")
    stop(r)


def case30_idle_write_after_finished_stream():
    print("\n=== 30. Free-J1 idle write after a finished stream -> real ready + fold ===")
    r = make_exit_rig()
    stream = r.ctrl._smooth_stream
    q0 = np.asarray(r.ctrl._q_target[:N], float).copy()
    gen = stream.load(np.vstack([q0, q0]), 0.01)
    stream.wait_gen_end(gen, 1.0)
    time.sleep(0.05)
    check("finished stream leaves no stale last_q", stream.last_q is None,
          f"last_q={None if stream.last_q is None else np.round(np.degrees(stream.last_q), 1).tolist()}")
    q_new = q0.copy()
    q_new[0] += math.radians(17.0)          # operator swung J1 by hand
    r.ctrl._q_target[:N] = q_new            # TeachLock handover (stream idle)
    time.sleep(0.4)
    wd = SE._make_watchdog(r.ctrl, r.gd, None, math.radians(12.0), 0.25, stream)
    why = wd()
    check("watchdog: idle handover is not a foreign writer", why is None, f"why={why}")
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=False))
    finally:
        builtins.input = old_in
    check("real _move_ready + fold completes", kind == "ended", f"kind={kind}")
    check("disconnect called exactly once", len(r.arm.disconnects) == 1,
          f"disconnects={len(r.arm.disconnects)}")
    stop(r)


def _capture_print():
    """Redirect builtins.print into a list; returns (out_list, restore_fn)."""
    out = []
    old = builtins.print
    builtins.print = lambda *a, **k: out.append(" ".join(str(x) for x in a))
    return out, lambda: setattr(builtins, "print", old)


def case31_direct_normal():
    print("\n=== 31. mode=direct: one S-curve current->rest, no intermediate stops ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    out, restore_print = _capture_print()
    samples = []
    sampling = {"on": True}

    def sampler():
        while sampling["on"]:
            samples.append((time.perf_counter(),
                            np.asarray(r.ctrl._q_target[:N], float).copy()))
            time.sleep(0.003)
    threading.Thread(target=sampler, daemon=True).start()
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=False,
                                     fold_mode="direct"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        sampling["on"] = False
        restore_print()
    text = "\n".join(out)
    check("returns ended", kind == "ended", f"kind={kind}")
    check("final _q_target == measured rest",
          float(np.max(np.abs(np.asarray(r.ctrl._q_target[:N]) - REST_RAD))) < 1e-6,
          f"q_deg={np.round(np.degrees(r.ctrl._q_target[:N]), 1).tolist()}")
    check("direct plan verified print", "直接回位已验证" in text, "")
    check("no corridor/home-leg prints",
          "连续回落" not in text and "home 段" not in text, "")
    check("disconnect called exactly once", len(r.arm.disconnects) == 1,
          f"disconnects={len(r.arm.disconnects)}")
    # ONE moving interval: underway = clearly left the start pose AND clearly
    # not yet at rest; inside it no ~50 ms window may show ~0 joint travel
    # (the S-curve's own accel/decel ends fall outside the underway mask).
    if len(samples) > 10:
        ts = np.array([s[0] for s in samples])
        Qs = np.stack([s[1] for s in samples])
        dev0 = np.max(np.abs(Qs - Qs[0]), axis=1)
        devr = np.max(np.abs(Qs - REST_RAD), axis=1)
        mask = (dev0 > 0.01) & (devr > 0.01)
        idx = np.nonzero(mask)[0]
        groups = [g for g in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
                  if len(g)] if len(idx) else []
        check("exactly one moving interval", len(groups) == 1,
              f"groups={len(groups)} sizes={[len(g) for g in groups][:8]}")
        n_stops = 0
        worst_d = float("inf")
        dur = vpk = 0.0
        if groups:
            i0, i1 = int(groups[0][0]), int(groups[0][-1])
            dur = float(ts[i1] - ts[i0])
            for i in range(i0, i1):
                j = int(np.searchsorted(ts, ts[i] + 0.05, side="right")) - 1
                j = min(j, len(ts) - 1)
                if j <= i or ts[j] - ts[i] < 0.045 or not mask[j]:
                    continue
                d = float(np.max(np.abs(Qs[j] - Qs[i])))
                worst_d = min(worst_d, d)
                if d < 3e-4:
                    n_stops += 1
                j2 = int(np.searchsorted(ts, ts[i] + 0.04, side="right")) - 1
                j2 = min(j2, len(ts) - 1)
                if j2 > i:
                    vpk = max(vpk, float(np.max(np.abs(Qs[j2] - Qs[i])))
                              / float(ts[j2] - ts[i]))
            print(f"    [info] direct move: {dur:.2f}s underway, "
                  f"peak joint speed {vpk:.2f} rad/s, "
                  f"min 50ms-window travel {worst_d:.4f} rad")
        check("no >50 ms stop inside the move", n_stops == 0, f"stops={n_stops}")
    stop(r)


def case32_direct_planning_fallback():
    print("\n=== 32. mode=direct clearance fail -> continuous corridor fallback ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    out, restore_print = _capture_print()
    orig_clear = SE._home_leg_clearance
    rest_arr = np.asarray(REST_RAD, dtype=np.float64)

    def clear_spy(planner, q_from, q_to, **k):
        # fail ONLY the direct check (q_to == rest); the corridor's own
        # ready->home sweep (q_to == home) delegates to the real check.
        if np.allclose(np.asarray(q_to, dtype=np.float64), rest_arr, atol=1e-9):
            return "测试间隙"
        return orig_clear(planner, q_from, q_to, **k)
    SE._home_leg_clearance = clear_spy
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=False,
                                     fold_mode="direct"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        SE._home_leg_clearance = orig_clear
        restore_print()
    text = "\n".join(out)
    check("planning fallback printed", "退回示教走廊" in text, "")
    check("continuous corridor ran", "连续回落" in text, "")
    check("returns ended", kind == "ended", f"kind={kind}")
    stop(r)


def case33_direct_motion_failure_holds():
    print("\n=== 33. mode=direct motion failure mid-move -> held, no corridor ===")
    r = make_exit_rig()
    calls, orig_mr = patch_move_ready()
    out, restore_print = _capture_print()
    stream = r.ctrl._smooth_stream
    fired = {}

    def killer():
        gen0 = stream.gen
        t_end = time.monotonic() + 20.0
        while time.monotonic() < t_end:
            if stream.active and stream.gen > gen0:
                time.sleep(0.2)
                stream.clear()
                fired["cleared"] = stream.gen
                return
            time.sleep(0.005)
        fired["timeout"] = True
    threading.Thread(target=killer, daemon=True).start()
    kp0 = np.asarray(r.arm.arm._mit_kp, float).copy()
    r_disconnected = [False]
    orig_disc = r.arm.disconnect
    r.arm.disconnect = lambda: (r_disconnected.__setitem__(0, True), orig_disc())[1]
    old_in = builtins.input
    builtins.input = script_input(["eof"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=False,
                                     fold_mode="direct"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
        restore_print()
    text = "\n".join(out)
    check("stream got cleared mid-direct", bool(fired.get("cleared")), f"fired={fired}")
    check("returns held", kind == "held", f"kind={kind}")
    check("direct failure reported", "直接回位失败" in text, "")
    check("no corridor fallback after a motion failure",
          "退回示教走廊" not in text and "连续回落" not in text, "")
    no_power_checks("33", r, r_disconnected, kp0)
    stop(r)


def case34_ready_skip():
    print("\n=== 34. ready-leg skip: at ready pose -> _move_ready not called ===")
    orig_mr = SE._move_ready
    mr_calls = [0]

    def mr_count(c, rc, **k):
        mr_calls[0] += 1
        return orig_mr(c, rc, **k)
    # (a) TCP reports exactly the ready pose -> the ~3 s move is a no-op.
    r = make_exit_rig()
    SE._move_ready = mr_count
    r.gd.get_tcp_pose = lambda: pose6d_to_mat4(
        float(READY["x"]), float(READY["y"]), float(READY["z"]),
        float(READY["roll"]), float(READY["pitch"]), float(READY["yaw"]))
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=False,
                                     fold_mode="direct"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("at-ready: returns ended", kind == "ended", f"kind={kind}")
    check("at-ready: _move_ready NOT called", mr_calls[0] == 0, f"calls={mr_calls[0]}")
    stop(r)
    # (b) default rig TCP sits at ready_z+0.2 (far) -> the real move runs once.
    r = make_exit_rig()
    mr_calls[0] = 0
    SE._move_ready = mr_count
    old_in = builtins.input
    builtins.input = script_input(["enter"])
    try:
        kind = SE.safe_exit(r.ctrl, r.gd, READY, None,
                            exit_cfg(still_deg=[5.0] * N, confirm=False,
                                     fold_mode="direct"))
    finally:
        builtins.input = old_in
        SE._move_ready = orig_mr
    check("far-from-ready: returns ended", kind == "ended", f"kind={kind}")
    check("far-from-ready: _move_ready called once", mr_calls[0] == 1,
          f"calls={mr_calls[0]}")
    stop(r)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset: 1..34")
    a = ap.parse_args()
    sel = set(a.only or [str(i) for i in range(1, 35)])
    cases = {
        "1": case1_missing_snapshot,
        "2": case2_stream_replaced,
        "3": case3_tracking_error,
        "4": case4_teach_owns_arm,
        "5": case5_estop_mid_move,
        "6": case6_single_ctrlc,
        "7": case7_still_null_manual_confirm,
        "8": case8_blind_reject,
        "9": case9_status_code,
        "10": case10_deep_check_fail,
        "11": case11_normal_full_pass,
        "12": case12_no_bus_io,
        "13": case13_stream_owns_target,
        "14": case14_move_ready_failure,
        "15": case15_unexpected_exception,
        "16": case16_legs_fallback_mode,
        "17": case17_home_leg_clearance_unit,
        "18": case18_fake_estop_retry_enter,
        "19": case19_estop_during_ready_retry,
        "20": case20_real_estop_retry,
        "21": case21_enter_not_folded_fades,
        "22": case22_keep_j1,
        "23": case23_keep_j1_range_gate,
        "24": case24_estop_during_operator_prompt,
        "25": case25_estop_during_fade,
        "26": case26_measured_divergence_before_home,
        "27": case27_fold_descent_deviation,
        "28": case28_scurve_home_and_descent,
        "29": case29_four_estops_wait_retrace,
        "30": case30_idle_write_after_finished_stream,
        "31": case31_direct_normal,
        "32": case32_direct_planning_fallback,
        "33": case33_direct_motion_failure_holds,
        "34": case34_ready_skip,
    }
    for k in sorted(sel, key=int):
        cases[k]()
    print("\n=== summary ===")
    if FAIL:
        print("FAIL:", ", ".join(FAIL))
        return 1
    print("SAFE REST OFFLINE CHECK PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
