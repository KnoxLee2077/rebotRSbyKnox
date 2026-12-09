#!/usr/bin/env python3
"""OFFLINE regression for the 20261110 22:00 real-arm faults (fakes only):
  1) power-on pose slightly outside the URDF limits (J2 = -1 deg ...):
     startup -> ready -> idle -> Ctrl-C must NOT auto-e-stop and must exit;
     Ctrl-C twice (second one during shutdown homing) must exit promptly;
     e-stop during that startup move: retrace must be accepted.
  2) runtime monitor: real run-away / tracking fault -> exactly ONE trigger.
  3) gripper encoder wrap (-6.255 rad) / out-of-range start: never commanded
     beyond the calibrated open range; before (backup driver) vs after.
    python scripts/checks/fault_offline_check.py [--only startup exit2 retrace monitor gripper]
"""
from __future__ import annotations

import _thread
import argparse
import builtins
import importlib.util
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estop_offline_check as H  # noqa: E402  (fakes + patched cv2, never real hw)

ES, M, N = H.ES, H.M, H.N
D2R = math.radians
Q_OFF = np.array([0.0, D2R(-1.0), D2R(-0.8), D2R(-90.6), 0.0, 0.0])   # beyond lo on J2/J3/J4
FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAIL.append(name)


def run_main(q0, script, inputs):
    """main() on fakes; `script(holder)` runs in a thread (keys, Ctrl-C...)."""
    holder = {}

    def fake_rebotarm():
        a = H.FakeArm(q0)
        holder["arm"] = a
        return a
    M.RebotArm = fake_rebotarm
    M.make_camera = lambda cfg: H.FakeCam()
    M.load_yolo = lambda cfg, project_root=None: (H.SimpleNamespace(predict=lambda *a, **k: []), {})
    M.estimate_grasps = lambda *a, **k: []
    H._GF.estimate_grasps = M.estimate_grasps
    H._TF.estimate_grasps = M.estimate_grasps
    base = H.ES  # noqa
    lc0 = M.load_config if not hasattr(M, "_lc0") else M._lc0
    M._lc0 = lc0

    def lc(p):
        c = lc0(p)
        c["estop"] = {**(c.get("estop") or {}), "gnome_shortcut": "never", "backends": ["udp"], "udp_port": 0, "allow_sim_udp": True}
        # New shutdown contract: give the settle check a measured still_deg
        # and skip operator confirmation — these scenarios assert 'clean exit,
        # no Enter prompt', i.e. the verified-fold auto-poweroff path.
        c["robot"] = dict(c.get("robot") or {})
        c["robot"]["rest_settle"] = {
            **(c["robot"].get("rest_settle") or {}),
            "still_deg": [5.0] * 6,
            "confirm_before_poweroff": False,
            "max_vel_rad_s": 1.0,
            "window_s": 0.2,
            # round-3 D1: fault scenarios may be unable to reach the fold
            # (e.g. a joint held off-limit) — opt in to the operator-
            # confirmed non-folded fade so the scripted Enter still ends
            # the run instead of looping on the r/h prompt. The default-
            # deny policy itself is covered by safe_rest case21.
            "allow_unfolded_poweroff": True,
        }
        return c
    M.load_config = lc
    sys.argv = ["main.py"]
    H._KEYQ.clear()
    old_in = builtins.input

    def fake_input(prompt=""):
        inputs.append(prompt)
        print(prompt + "<simulated Enter>")
        return ""
    builtins.input = fake_input
    ES._ACTIVE = None   # never pick up the previous run's e-stop
    th = threading.Thread(target=script, args=(holder,), daemon=True)
    th.start()
    done = threading.Event()

    def watchdog():   # a hung scenario is a FAIL, never a hang of this script
        if not done.wait(90.0):
            holder["watchdog"] = True
            for _ in range(5):
                _thread.interrupt_main(); time.sleep(2.0)
                if done.is_set():
                    break
    threading.Thread(target=watchdog, daemon=True).start()
    t0 = time.monotonic()
    rc = "?"
    try:
        rc = M.main()
    except KeyboardInterrupt:
        rc = "KeyboardInterrupt (main wrapper -> 'Interrupted.', exit 130)"
    except SystemExit as e:
        rc = f"SystemExit {e.code}"
    finally:
        done.set()
        builtins.input = old_in
    if holder.get("watchdog"):
        check("scenario finished without the 90 s watchdog", False)
    return holder, rc, time.monotonic() - t0


def wait_ctx(word, timeout=60):
    t = time.monotonic() + timeout
    while time.monotonic() < t:
        es = ES.get_active()
        if es is not None and word in (es.context or ""):
            return es
        time.sleep(0.02)
    return None


def events(es):
    return [e.get("event") for e in (es.events if es else [])]


def sc_startup():
    print("\n=== startup from J2=-1, J3=-0.8, J4=-90.6 deg -> ready -> idle 3 s -> Ctrl-C")
    marks = {}

    def script(h):
        es = wait_ctx("idle")
        marks["idle"] = es is not None
        time.sleep(3.0)
        marks["latched_idle"] = bool(es and es.latched)
        marks["trig_idle"] = [e for e in (es.events if es else []) if e.get("event") == "trigger"]
        _thread.interrupt_main()
    inputs = []
    h, rc, dt = run_main(Q_OFF.copy(), script, inputs)
    a = h["arm"]
    gd_log = []
    print(f"  rc={rc}  wall {dt:.1f}s  disconnects={len(a.disconnects)}  prompts={len(inputs)}")
    check("reached idle", marks.get("idle"))
    check("no auto e-stop at startup/idle", not marks.get("trig_idle") and not marks.get("latched_idle"),
          str(marks.get("trig_idle")))
    check("clean exit: homed + motors off once", len(a.disconnects) == 1 and not a.disconnects[0]["estop_latched"])
    check("no Enter prompt", len(inputs) == 0)


def sc_exit2():
    print("\n=== Ctrl-C in idle, then Ctrl-C again during the shutdown homing")
    marks = {}

    def script(h):
        es = wait_ctx("idle")
        time.sleep(1.0)
        _thread.interrupt_main()
        wait_ctx("shutdown")
        time.sleep(0.8)
        marks["t2"] = time.monotonic()
        _thread.interrupt_main()
    inputs = []
    h, rc, dt = run_main(Q_OFF.copy(), script, inputs)
    print(f"  rc={rc}  exit {time.monotonic() - marks.get('t2', time.monotonic()):.2f}s after 2nd Ctrl-C, prompts={len(inputs)}")
    check("second Ctrl-C exits within 2 s", "t2" in marks and time.monotonic() - marks["t2"] < 2.0)
    check("no Enter prompt", len(inputs) == 0)


def sc_retrace():
    print("\n=== e-stop (UDP) during the startup move from the off-limit pose; then Ctrl-C (twice) at exit")
    marks = {}

    def script(h):
        es = wait_ctx("startup", 30)
        if es is None:
            marks["no_startup"] = True
            return
        time.sleep(1.2)
        ES.send_udp_trigger(int(es.cfg["udp_port"]), "sim startup")
        t = time.monotonic() + 30
        while time.monotonic() < t and not es.finished and es.latched is not False:
            time.sleep(0.05)
        wait_ctx("idle", 40)
        time.sleep(1.5)
        marks["report"] = dict(es.report)
        marks["retrig"] = sum(1 for e in es.events if e.get("event") == "trigger")
        _thread.interrupt_main()
    inputs = []
    h, rc, dt = run_main(Q_OFF.copy(), script, inputs)
    rep = marks.get("report", {})
    print(f"  rc={rc}  plan={rep.get('plan')}  verify={(rep.get('verify') or {}).get('reason', rep.get('verify'))} "
          f"end={rep.get('end_kind')} error={rep.get('error')}")
    check("retrace accepted + executed", bool(rep) and rep.get("error") is None and rep.get("verified") is not False
          and (rep.get("verify") or {}).get("max_step_deg", 99) < 0.6,
          str(rep.get("error")))
    check("no repeated auto/idle triggers", marks.get("retrig", 0) == 1, str(marks.get("retrig")))
    check("clean exit (homed + motors off once)", len(h["arm"].disconnects) == 1, f"prompts={len(inputs)}")


def sc_monitor():
    print("\n=== runtime monitor unit cases (driver loop on fakes)")
    # (a) start pose beyond limit, commanded motion inward -> no trigger
    r = H.make_rig(Q_OFF.copy())
    M._move_ready(r.ctrl, H.READY); time.sleep(1.0)
    check("off-limit start -> ready: no trigger", not r.es.latched and not r.gd.monitor_log, str(r.gd.monitor_log))
    # (b) arm runs away outward on J2 during a motion -> one trigger
    q_r = np.array(r.ctrl._q_target, float)
    q_t = q_r.copy(); q_t[0] += D2R(20)
    pts = np.linspace(q_r, q_t, 300)
    r.ctrl._traj = list(pts); r.ctrl._stop_send.clear()
    th = threading.Thread(target=r.ctrl._send_loop, args=(3.0,), daemon=True); th.start()
    t0 = time.perf_counter()
    q_hand0 = np.array([m.st.pos for m in r.arm.arm._mm.values()])
    def hand(t):
        q = q_hand0.copy(); q[1] = -D2R(8) * min(1.0, (t - t0) / 0.5); return q   # J2 pushed to -8 deg
    r.arm.hand = hand
    time.sleep(1.5)
    r.arm.hand = None
    n1 = len(r.gd.monitor_log)
    check("J2 forced to -8 deg while moving: exactly one auto e-stop", n1 == 1 and r.es.latched, str(r.gd.monitor_log))
    r.es.wait_finished(timeout=30)
    try:
        r.es.release(r.ctrl)
    except Exception:
        pass
    time.sleep(2.0)
    check("no re-trigger in idle after release", len(r.gd.monitor_log) == n1 and not r.es.latched)
    H.stop_rig(r)


def gripper_case(raw0, driver_path=None):
    """Return (max physical opening reached, min, locked?, exception)."""
    ES._ACTIVE = None
    if driver_path is None:
        GD = H.GraspDriver
    else:
        from importlib.machinery import SourceFileLoader
        spec = importlib.util.spec_from_loader("gd_old", SourceFileLoader("gd_old", driver_path))
        mod = importlib.util.module_from_spec(spec); sys.modules["gd_old"] = mod; spec.loader.exec_module(mod)
        GD = mod.GraspDriver
    two_pi = 2 * math.pi
    k = round((raw0 - 2.3) / two_pi)
    phys_off = -k * two_pi                 # physical = raw + phys_off
    arm = H.FakeArm(np.zeros(N))
    arm.grip._mm["gripper"].st.pos = raw0
    arm.obj_pos = 1.2 - phys_off           # object (physical 1.2 rad) in the raw frame
    ctrl = H.RebotArmEndPose(arm, arm_control_mode="mit")
    gd = GD(arm, ctrl, gripper_config=H.CFG["robot"].get("gripper"), repo_root=H.CFG["robot"].get("repo_root"))
    gd.start()
    err = None
    try:
        gd.open_gripper(timeout=4.0)
        gd.grasp(timeout=4.0)
        gd.release_gripper(timeout=4.0)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"[:90]
    time.sleep(0.2)
    arm.stop_control_loop(); time.sleep(0.02)
    cmds = np.array([c[1][0] for c in arm.grip_log]) if arm.grip_log else np.zeros(1)
    phys_cmd = cmds + phys_off
    return float(np.max(phys_cmd)), float(np.min(phys_cmd)), getattr(gd, "gripper_locked", None), err


def sc_gripper():
    # Physical open ceiling follows the LIVE config the driver resolves:
    # commands stop at _open_soft_limit = 0.98 * angle_open (rs re-zeroed
    # 2026-11-19 -> 4.8, so 4.70 — below official 5.0). The old hardcoded
    # 4.51 bound was the pre-recalibration limit.
    from drivers.robot.grasp_driver import selected_arm_config
    sel = selected_arm_config(H.CFG["robot"].get("repo_root"))
    open_hi = 0.98 * abs(float(H.CFG["robot"]["gripper"][sel.arm_type]["angle_open"]))
    print(f"\n=== gripper start positions (open range 0..{open_hi:.2f} rad physical) — max physical COMMAND over open/grasp/release")
    old = str(H.ROOT / "drivers/robot/grasp_driver.py.bak-20261110-smooth")
    have_old = Path(old).is_file()
    if not have_old:
        # Pre-11-10 driver snapshot was never committed and is unrecoverable;
        # the BEFORE column is cosmetic — the AFTER assertions below are the
        # actual 2pi-wrap protection checks and still run on the live driver.
        print("  [SKIP] BEFORE column: grasp_driver.py.bak-20261110-smooth fixture purged")
    for raw0 in (-6.255, 0.0, 4.51, 4.62, -0.10, -0.40, 5.30):
        b = gripper_case(raw0, old) if have_old else None
        a = gripper_case(raw0)
        before = f"BEFORE max {b[0]:+.2f} min {b[1]:+.2f}" if b else "BEFORE n/a"
        print(f"  raw start {raw0:+.3f}: {before} | AFTER max {a[0]:+.2f} min {a[1]:+.2f}"
              f" locked={'yes' if a[2] else 'no'} err={a[3]}")
        check(f"start {raw0:+.3f}: never beyond {open_hi:.2f}+0.01 physical",
              a[0] <= open_hi + 0.01 and a[1] >= -0.16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    sel = set(ap.parse_args().only or ["startup", "exit2", "retrace", "monitor", "gripper"])
    for nm in ("startup", "exit2", "retrace", "monitor", "gripper"):
        if nm in sel:
            globals()[f"sc_{nm}"]()
    print("\n=== FAILURES:", FAIL or "none")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
