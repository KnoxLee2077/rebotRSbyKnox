"""Offline check: Q-exit of the touch scripts must lift → ready → end.

Fake arm/controller only. Never opens CAN, camera, or a GUI.

    python scripts/checks/touch_exit_offline_check.py
"""
from __future__ import annotations

import builtins
import math
import os
import subprocess
import sys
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
from utils.lift_path import load_lift_path  # noqa: E402
from utils.safe_exit import (  # noqa: E402
    safe_exit,
    wait_teach_handover,
)
from utils.touch_test import make_teach_lock  # noqa: E402
from utils.transforms import mat4_to_pose6d  # noqa: E402

import estop_offline_check as H  # noqa: E402

READY = CFG["robot"]["ready_pose"]
N = 6
Q_TOUCH = np.radians([47.0, 117.9, 89.6, -51.2, -0.5, -0.6])
STEP_DEG = float((CFG.get("estop") or {}).get("max_joint_step_deg", 0.5))
PY = "/home/knox/miniforge3/envs/rebot/bin/python"
FAIL: list[str] = []

# Folded rest now comes from the measured lift path, not a yaml list.
_REST_RAD, _POINTS_RAD, _HOME_RAD = load_lift_path(
    ROOT.parent.parent / "config" / "rs_lift_path.json")
REST_RAD = np.asarray(_REST_RAD, dtype=np.float64)


def exit_cfg(**over):
    """CFG tuned so a verified fold powers off without a console prompt —
    the offline rig has nobody to press Enter."""
    import copy
    cfg = copy.deepcopy(CFG)
    rs = cfg["robot"].setdefault("rest_settle", {})
    rs["still_deg"] = over.pop("still_deg", [5.0] * N)
    rs["confirm_before_poweroff"] = over.pop("confirm", False)
    rs["max_vel_rad_s"] = over.pop("max_vel", 1.0)
    rs["window_s"] = over.pop("window_s", 0.2)
    for k, v in over.items():
        rs[k] = v
    return cfg


def no_console_input(prompt=""):
    raise EOFError("offline check: no console")



def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAIL.append(name)


def wrap_ctrl(ctrl):
    seq: list = []
    orig_mt = ctrl.move_to_traj
    orig_end = ctrl.end
    orig_disc = ctrl.rebotarm.disconnect

    def mt(x, y, z, roll=0.0, pitch=0.0, yaw=0.0, duration=2.0):
        seq.append(("move_to_traj", (float(x), float(y), float(z),
                                     float(roll), float(pitch), float(yaw)),
                    float(duration)))
        return orig_mt(x, y, z, roll, pitch, yaw, duration=duration)

    def end():
        seq.append(("end", np.asarray(ctrl._q_target, float).copy(), None))
        return orig_end()

    def disc():
        seq.append(("end", np.asarray(ctrl._q_target, float).copy(), None))
        return orig_disc()

    ctrl.move_to_traj = mt
    ctrl.end = end
    ctrl.rebotarm.disconnect = disc
    return seq


def make_low_rig(q0=None, estop=False):
    ES._ACTIVE = None
    r = H.make_rig(np.asarray(q0 if q0 is not None else Q_TOUCH, float), estop=estop)
    time.sleep(0.05)
    return r


def stop(r):
    try:
        H.stop_rig(r)
    except Exception:
        pass
    ES._ACTIVE = None


def tcp6(r):
    return tuple(float(v) for v in mat4_to_pose6d(r.gd.get_tcp_pose()))


def case1_low_q_order():
    print("\n=== 1. low-pose Q: lift → ready → end ===")
    r = make_low_rig(Q_TOUCH)
    seq = wrap_ctrl(r.ctrl)
    start = tcp6(r)
    kind = safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    q_at_end = None
    for item in seq:
        if item[0] == "end":
            q_at_end = item[1]
    moves = [m for m in seq if m[0] == "move_to_traj"]
    names = [m[0] for m in seq]
    check("returns ended", kind == "ended", f"kind={kind}")
    check("lift then ready then end",
          len(moves) >= 2 and names[-1] == "end" and names[0] == "move_to_traj",
          f"seq={[s[0] for s in seq]}")
    if moves:
        lift = moves[0][1]
        check("first move is +Z lift, same xy/rpy",
              abs(lift[0] - start[0]) < 1e-5 and abs(lift[1] - start[1]) < 1e-5
              and lift[2] > start[2] + 0.019
              and abs(lift[3] - start[3]) < 1e-5,
              f"start_z={start[2]:.3f} lift_z={lift[2]:.3f}")
        ready_m = moves[-1][1]
        check("last cartesian move is ready",
              abs(ready_m[0] - float(READY["x"])) < 1e-5
              and abs(ready_m[2] - float(READY["z"])) < 1e-5,
              f"ready_move={ready_m[:3]}")
    if q_at_end is not None:
        rest_err = float(np.max(np.abs(q_at_end - REST_RAD)))
        check("disconnect() called after settling at measured rest",
              rest_err <= 0.1,
              f"max_err={math.degrees(rest_err):.2f} deg  q_deg={np.round(np.degrees(q_at_end), 1).tolist()}")
    stop(r)


def case2_teach_detach_step():
    print("\n=== 2. SOFTEN/ACTIVE Q: detach step ≤ max_joint_step_deg ===")
    r = make_low_rig(Q_TOUCH)
    session = make_teach_lock(r.gd, r.ctrl, table_z_m=0.0)
    r.gd.attach_teach_lock(session)
    session.request_begin()
    t_end = time.monotonic() + 3.0
    while session.state not in ("SOFTEN", "ACTIVE") and time.monotonic() < t_end:
        time.sleep(0.02)
    check("session entered SOFTEN/ACTIVE",
          session.state in ("SOFTEN", "ACTIVE"), f"state={session.state}")
    session.request_abort("quit")
    n0 = max(0, len(r.arm.arm_log) - 1)
    q_before = np.asarray(r.ctrl._q_target, float).copy()
    wait_teach_handover(session, r.gd, r.ctrl)
    time.sleep(0.05)
    q_after = np.asarray(r.ctrl._q_target, float).copy()
    cmds = [q for _, q in r.arm.arm_log[n0:]]
    step = 0.0
    if len(cmds) >= 2:
        step = math.degrees(float(np.max(np.abs(np.diff(np.stack(cmds), axis=0)))))
    tgt_step = math.degrees(float(np.max(np.abs(q_after - q_before))))
    # Handover may rewrite _q_target onto the freeze pose during the wait
    # (that is the intended correction). The motor command stream at detach
    # must not jump more than the e-stop step limit.
    check("detach command step ≤ max_joint_step_deg",
          step <= STEP_DEG + 1e-6,
          f"stream_step={step:.3f} deg  tgt_delta={tgt_step:.3f} deg  limit={STEP_DEG}")
    check("session OFF after wait", session.state == "OFF", f"state={session.state}")
    stop(r)


def case3_handover_timeout():
    print("\n=== 3. handover timeout: target = last valid measured, not old ===")
    r = make_low_rig(Q_TOUCH)
    q_meas = np.asarray(r.ctrl._q_target, float).copy()
    q_old = np.radians([10.0, 20.0, 30.0, 0.0, 0.0, 0.0])
    r.ctrl._q_target[:] = q_old
    session = SimpleNamespace(
        active=True,
        _transition_duration=0.0,
        _last_valid_q=q_meas.copy(),
        _q_freeze=q_meas.copy(),
        take_handover=lambda: None,
    )
    t0 = time.monotonic()
    wait_teach_handover(session, r.gd, r.ctrl)
    dt = time.monotonic() - t0
    q_now = np.asarray(r.ctrl._q_target, float)
    check("waited the main.py deadline", dt >= 1.4, f"dt={dt:.2f}s")
    check("target is last valid measured",
          float(np.max(np.abs(q_now - q_meas))) < 1e-9,
          f"q={np.round(np.degrees(q_now), 2).tolist()}")
    check("target is not the old ready/sample",
          float(np.max(np.abs(q_now - q_old))) > 0.1)
    check("teach lock detached", r.gd._teach_lock is None)
    stop(r)


def case4_missing_feedback():
    print("\n=== 4. missing joint feedback: no 0.0 target, no end, held ===")
    r = make_low_rig(Q_TOUCH)
    seq = wrap_ctrl(r.ctrl)
    n0 = len(r.arm.arm_log)
    # Official JointGroup.get_positions fills 0.0 when get_state() is None.
    orig_arm_state = r.arm.get_state

    def get_state(request_feedback=True):
        qs, vs, ts = [], [], []
        for m in list(r.arm.arm._mm.values()) + [r.arm.grip._mm["gripper"]]:
            st = m.get_state()
            qs.append(0.0 if st is None else float(st.pos))
            vs.append(0.0 if st is None else float(st.vel))
            ts.append(0.0)
        return np.array(qs), np.array(vs), np.array(ts)

    r.arm.get_state = get_state
    r.arm.arm._mm["j2"].get_state = lambda: None
    old_in = builtins.input
    builtins.input = no_console_input
    try:
        kind = safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        builtins.input = old_in
    cmds = [q for _, q in r.arm.arm_log[n0:]]
    sent_zero = any(float(np.max(np.abs(q[:N]))) < 1e-9 for q in cmds)
    q_now = np.asarray(r.ctrl._q_target, float)
    check("returns held", kind == "held", f"kind={kind}")
    check("end() not called", not any(s[0] == "end" for s in seq), f"seq={[s[0] for s in seq]}")
    check("never commanded a 0.0 pose", not sent_zero,
          f"n_cmds={len(cmds)}  q_target={np.round(np.degrees(q_now), 1).tolist()}")
    check("target stays at last valid (touch) pose",
          float(np.max(np.abs(q_now - Q_TOUCH))) < math.radians(2.0),
          f"|dq|={math.degrees(float(np.max(np.abs(q_now - Q_TOUCH)))):.2f} deg")
    r.arm.get_state = orig_arm_state
    stop(r)


def case5_lift_ik_fail():
    print("\n=== 5. lift IK all fail: hold, no end, no home ===")
    import utils.safe_exit as SE
    r = make_low_rig(Q_TOUCH)
    seq = wrap_ctrl(r.ctrl)
    orig = SE._feasible_lift6d
    SE._feasible_lift6d = lambda *a, **k: None
    n0 = len(r.arm.arm_log)
    old_in = builtins.input
    builtins.input = no_console_input
    try:
        kind = safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    finally:
        SE._feasible_lift6d = orig
        builtins.input = old_in
    cmds = [q for _, q in r.arm.arm_log[n0:]]
    went_home = any(float(np.max(np.abs(q[:N]))) < math.radians(5.0) for q in cmds)
    check("returns held", kind == "held", f"kind={kind}")
    check("end() not called", not any(s[0] == "end" for s in seq))
    check("did not command home/zero", not went_home, f"n_cmds={len(cmds)}")
    stop(r)


def case6_estop_latched():
    print("\n=== 6. e-stop latched: Enter=release+retry -> ended | EOF=takeover held ===")
    for sub, scripted, want_kind, want_disc in (
        ("6a Enter after release retries to the fold", "enter", "ended", 1),
        ("6b EOF -> operator takeover -> held", "eof", "held", 0),
    ):
        r = make_low_rig(Q_TOUCH, estop=False)
        seq = wrap_ctrl(r.ctrl)
        disc = []
        orig_disc = r.arm.disconnect

        def disconnect():
            disc.append(True)
            return orig_disc()

        r.arm.disconnect = disconnect

        class FakeES:
            context = "idle"

            def __init__(self):
                self.latched = True

            def check(self):
                if self.latched:
                    raise ES.EStopAbort("latched")

            def mark_rest(self, q):
                return None

            def wait_finished(self, poll=None):
                return None

            def force_finish(self, reason=""):
                return None

            def release(self, controller):
                self.latched = False
                return {"end_kind": "hold"}

        es = FakeES()
        ES._ACTIVE = es
        old_in = builtins.input
        if scripted == "enter":
            builtins.input = lambda prompt="": (print(prompt + "<sim Enter>"), "")[1]
        else:
            def _eof(prompt=""):
                print(prompt + "<sim EOF>")
                raise EOFError
            builtins.input = _eof
        try:
            kind = safe_exit(r.ctrl, r.gd, READY, es, CFG)
        finally:
            builtins.input = old_in
            ES._ACTIVE = None
        check(f"{sub}: returns {want_kind}", kind == want_kind, f"kind={kind}")
        check(f"{sub}: disconnect count", len(disc) == want_disc, f"disconnects={disc}")
        stop(r)


def case7_already_ready():
    print("\n=== 7. already at ready: skip lift, then end ===")
    r = make_low_rig(np.zeros(N))
    H.M._move_ready(r.ctrl, READY)
    time.sleep(0.2)
    for i, m in enumerate(r.arm.arm._mm.values()):
        m.st.pos = float(r.ctrl._q_target[i])
    start = tcp6(r)
    seq = wrap_ctrl(r.ctrl)
    kind = safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    moves = [m for m in seq if m[0] == "move_to_traj"]
    lifts = [m for m in moves if m[1][2] > float(READY["z"]) + 0.015
             and abs(m[1][0] - start[0]) < 1e-4 and abs(m[1][1] - start[1]) < 1e-4]
    check("returns ended", kind == "ended", f"kind={kind}")
    check("skipped straight-up lift", not lifts, f"moves={[m[1][:3] for m in moves]}")
    check("end() called", any(s[0] == "end" for s in seq), f"seq={[s[0] for s in seq]}")
    stop(r)


def case8_regression():
    print("\n=== 8. regression: estop + fault (serial) + both --selftest ===")
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    jobs = [
        ("estop_offline_check", [PY, "scripts/checks/estop_offline_check.py"]),
        ("fault_offline_check", [PY, "scripts/checks/fault_offline_check.py"]),
        ("tcp_touch_calib --selftest", [PY, "scripts/calib/tcp_touch_calib.py", "--selftest"]),
        ("tcp_touch_marker --selftest", [PY, "scripts/calib/tcp_touch_marker.py", "--selftest"]),
    ]
    for name, cmd in jobs:
        print(f"  running {name} ...")
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
        tail = (p.stdout or "")[-1500:]
        if tail.strip():
            print(tail)
        if p.stderr and p.returncode != 0:
            print(p.stderr[-800:])
        check(name, p.returncode == 0, f"rc={p.returncode}")


def case9_scatter_pose_exit():
    print("\n=== 9. last scatter pose exit: ready → end ===")
    from scripts.collect_handeye_eih import CALIB_POSES_XYZ
    last = CALIB_POSES_XYZ[::3][-1]
    r = make_low_rig(np.zeros(N))
    H.M._move_ready(r.ctrl, READY)
    time.sleep(0.2)
    for i, m in enumerate(r.arm.arm._mm.values()):
        m.st.pos = float(r.ctrl._q_target[i])
    ok = r.ctrl.move_to_traj(*last, duration=1.0)
    th = getattr(r.ctrl, "_send_thread", None)
    if th is not None and th.is_alive():
        th.join(timeout=4.0)
    for i, m in enumerate(r.arm.arm._mm.values()):
        m.st.pos = float(r.ctrl._q_target[i])
    start = tcp6(r)
    seq = wrap_ctrl(r.ctrl)
    kind = safe_exit(r.ctrl, r.gd, READY, None, exit_cfg())
    names = [s[0] for s in seq]
    moves = [m for m in seq if m[0] == "move_to_traj"]
    check("reached last scatter pose", bool(ok), f"move_ok={ok} last={last[:3]}")
    check("start TCP near last scatter",
          abs(start[0] - last[0]) < 0.04 and abs(start[1] - last[1]) < 0.04
          and abs(start[2] - last[2]) < 0.04,
          f"tcp={tuple(round(v, 3) for v in start[:3])} last={last[:3]}")
    check("returns ended", kind == "ended", f"kind={kind}")
    check("end() called after a cartesian move",
          names and names[-1] == "end" and "move_to_traj" in names,
          f"seq={names}")
    if moves:
        ready_m = moves[-1][1]
        check("last cartesian move is ready",
              abs(ready_m[0] - float(READY["x"])) < 1e-5
              and abs(ready_m[1] - float(READY["y"])) < 1e-5
              and abs(ready_m[2] - float(READY["z"])) < 1e-5,
              f"ready_move={ready_m[:3]}")
        lifts = [m for m in moves if m[1][2] > start[2] + 0.015
                 and abs(m[1][0] - start[0]) < 1e-4
                 and abs(m[1][1] - start[1]) < 1e-4]
        check("no snapback: did not end() from scatter",
              names[0] != "end", f"first={names[0]}")
        # Last scatter z=0.35 > ready z=0.3, so safe_exit skips the +Z lift.
        check("order is ready → end (no +Z lift from scatter)",
              not lifts and names[-1] == "end",
              f"lifts={[m[1][:3] for m in lifts]} seq={names}")
    stop(r)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset: 1 2 3 4 5 6 7 8 9")
    a = ap.parse_args()
    sel = set(a.only or ["1", "2", "3", "4", "5", "6", "7", "8", "9"])
    if "1" in sel:
        case1_low_q_order()
    if "2" in sel:
        case2_teach_detach_step()
    if "3" in sel:
        case3_handover_timeout()
    if "4" in sel:
        case4_missing_feedback()
    if "5" in sel:
        case5_lift_ik_fail()
    if "6" in sel:
        case6_estop_latched()
    if "7" in sel:
        case7_already_ready()
    if "8" in sel:
        case8_regression()
    if "9" in sel:
        case9_scatter_pose_exit()
    print("\n=== summary ===")
    if FAIL:
        print("FAIL:", ", ".join(FAIL))
        return 1
    print("TOUCH EXIT OFFLINE CHECK PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
