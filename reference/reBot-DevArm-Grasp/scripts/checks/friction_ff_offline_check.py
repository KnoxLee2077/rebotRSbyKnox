#!/usr/bin/env python3
"""Offline check for J1 friction feedforward.

enabled false: 400 MIT frames from GraspDriver match RebotArmEndPose._loop_cb
field for field. enabled true: compensation follows the tanh law, only on
J1, only while the stream is moving, clipped to fs_max; e-stop and teach
add none. A null gain with the switch on refuses to construct the driver.

    python scripts/checks/friction_ff_offline_check.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.camera_utils import load_config  # noqa: E402
from drivers.robot.grasp_driver import GraspDriver, ensure_rebot_sdk_in_syspath  # noqa: E402

CFG = load_config(PROJECT_ROOT / "config/default.yaml")
ensure_rebot_sdk_in_syspath(CFG.get("robot", {}).get("repo_root"))

from reBotArm_control_py.controllers.rebotarm_endpose_controller import RebotArmEndPose  # noqa: E402
from utils.motion_trace import load_trace  # noqa: E402
from utils.smooth_motion import SetpointStream  # noqa: E402


class _Mot:
    def __init__(self, pos: float = 0.0) -> None:
        self.pos = pos

    def get_state(self):
        return SimpleNamespace(pos=self.pos, vel=0.0, torq=0.0)


class RecGroup:
    def __init__(self) -> None:
        self.num_joints = 6
        self._mit_kp = np.array([50.0, 150.0, 150.0, 40.0, 40.0, 40.0])
        self._mit_kd = np.array([3.0, 10.0, 10.0, 1.0, 1.0, 1.0])
        self._pv_vlim = np.ones(6)
        self._q = np.array([0.30, -0.40, 0.80, -0.50, 0.20, -0.10])
        self.frames: list[tuple] = []
        self._jcfgs = [SimpleNamespace(name=f"joint{i + 1}", vendor="robstride") for i in range(6)]
        self._mm = {jc.name: _Mot(float(self._q[i])) for i, jc in enumerate(self._jcfgs)}

    def get_positions(self, request_feedback: bool = False) -> np.ndarray:
        return self._q.copy()

    def send_mit(self, pos, vel=None, kp=None, kd=None, tau=None, **_k) -> None:
        def arr(x):
            return None if x is None else np.array(x, dtype=np.float64, copy=True)
        self.frames.append((arr(pos), arr(vel), arr(kp), arr(kd), arr(tau)))

    def send_pos_vel(self, pos, vlim=None) -> None:
        self.frames.append(("pv", np.array(pos, copy=True),
                            None if vlim is None else np.array(vlim, copy=True)))

    def _poll_feedback(self) -> None:
        return None


class _Arm:
    def __init__(self, arm: RecGroup, grip) -> None:
        self.groups = {"arm": arm, "gripper": grip}
        self.has_gripper = True
        self.arm_control_mode = "mit"


def _same(a: tuple, b: tuple) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
            continue
        if not np.array_equal(x, y):
            return False
    return True


def _build(friction: dict | None):
    arm = RecGroup()
    grip = SimpleNamespace(num_joints=1,
                           _jcfgs=[SimpleNamespace(name="gripper", vendor="robstride")],
                           _mm={"gripper": _Mot(0.02)})
    robot = _Arm(arm, grip)
    ctrl = RebotArmEndPose(robot, arm_control_mode="mit", use_gravity_ff=True)
    ctrl._has_gripper = False          # what GraspDriver.start() does
    gd = GraspDriver(robot, ctrl,
                     gripper_config=CFG["robot"].get("gripper"),
                     repo_root=CFG["robot"].get("repo_root"),
                     friction_ff=friction)
    gd._mon_cfg["enabled"] = False
    return gd, ctrl, arm


def _expect(qd: float, fc_pos: float, fc_neg: float, vs: float, scale: float, fs: float) -> float:
    if qd == 0.0:
        return 0.0
    fc = fc_pos if qd > 0.0 else fc_neg
    raw = scale * fc * float(np.tanh(qd / vs))
    return float(min(fs, max(-fs, raw)))


def main() -> int:
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    # -- null config refuses to start ------------------------------------
    try:
        _build({"enabled": True, "j1": {
            "fc_pos_nm": None, "fc_neg_nm": 0.4, "fs_max_nm": 0.9,
            "v_s_rad_s": 0.1, "scale": 1.0}})
        chk("null fc with enabled raises", False)
    except ValueError as exc:
        chk("null fc with enabled raises", "null" in str(exc), f"({exc})")

    # -- enabled false is the SDK callback, byte for byte ----------------
    gd, ctrl, arm = _build({"enabled": False})
    calls = {"n": 0}
    orig = ctrl._loop_cb

    def wrapped(r, dt):
        calls["n"] += 1
        return orig(r, dt)

    ctrl._loop_cb = wrapped
    rng = np.random.default_rng(0)
    q_seq = rng.normal(0.0, 0.05, (400, 6))
    qd_seq = rng.normal(0.0, 0.05, (400, 6))
    arm.frames.clear()
    for i in range(400):
        ctrl._q_target[:] = q_seq[i]
        ctrl._qd_target[:] = qd_seq[i]
        gd._loop_cb_impl(None, 0.002)
    via_driver = list(arm.frames)
    chk("disabled path calls _loop_cb", calls["n"] == 400, f"({calls['n']})")
    arm.frames.clear()
    for i in range(400):
        ctrl._q_target[:] = q_seq[i]
        ctrl._qd_target[:] = qd_seq[i]
        orig(None, 0.002)
    via_sdk = list(arm.frames)
    chk("400 frames match _loop_cb",
        len(via_driver) == 400 and all(_same(a, b) for a, b in zip(via_driver, via_sdk)))
    ctrl._loop_cb = orig

    # -- enabled: law, direction, clip, other joints, rest ---------------
    fc_pos, fc_neg, fs, vs, scale = 0.40, 0.30, 0.50, 0.15, 1.0
    gd._fric_on = True
    gd._fric_fc_pos = fc_pos
    gd._fric_fc_neg = fc_neg
    gd._fric_fs = fs
    gd._fric_vs = vs
    gd._fric_scale = scale

    def one(qd0: float, active: bool) -> tuple[tuple, tuple]:
        arm.frames.clear()
        ctrl._q_target[:] = q_seq[0]
        ctrl._qd_target[:] = 0.0
        ctrl._qd_target[0] = qd0
        if active:
            # Hold the stream active without letting tick overwrite qd.
            # tick() is skipped when we call _j1_friction_extra + _send directly
            # after setting the flag the loop itself checks.
            gd._stream.load(np.repeat(ctrl._q_target[None, :], 4, axis=0), 0.01,
                            t0=time.perf_counter() + 10.0)
        else:
            gd._stream.clear()
        gd._tau_ff_extra[:] = 0.0
        if active:
            gd._j1_friction_extra()
        gd._send_arm_frame(ctrl._q_target, ctrl._qd_target,
                           gd._tau_ff_extra if gd._fric_on else None)
        sent = arm.frames[-1]
        arm.frames.clear()
        orig(None, 0.002)
        ref = arm.frames[-1]
        return sent, ref

    # The helper above bypasses _loop_cb_impl. Also drive the real branch
    # once so the stream tick and the switch are both on the path.
    ramp = np.zeros((20, 6))
    ramp[:, 0] = np.linspace(0.0, 0.40, 20)
    gd._stream.load(ramp, 0.05, t0=time.perf_counter(), rest_ends=False)
    arm.frames.clear()
    calls["n"] = 0
    ctrl._loop_cb = wrapped
    gd._loop_cb_impl(None, 0.002)
    chk("enabled path does not call _loop_cb", calls["n"] == 0, f"({calls['n']})")
    ctrl._loop_cb = orig
    live = arm.frames[-1]
    arm.frames.clear()
    orig(None, 0.002)
    live_ref = arm.frames[-1]
    qd_live = float(live[1][0])
    extra_live = float(live[4][0] - live_ref[4][0])
    want_live = _expect(qd_live, fc_pos, fc_neg, vs, scale, fs)
    chk("live branch matches formula", abs(extra_live - want_live) < 1e-9,
        f"(qd={qd_live:.4f} extra={extra_live:.4f} want={want_live:.4f})")
    chk("live branch J2-J6 tau unchanged", np.array_equal(live[4][1:], live_ref[4][1:]))
    chk("live branch pos/vel/kp/kd unchanged",
        _same(live[:4], live_ref[:4]))

    cases = [
        (0.0, True, "qd 0", 1.0),
        (0.25, False, "stream idle", 1.0),
        (0.25, True, "moving +", 1.0),
        (-0.25, True, "moving -", 1.0),
        # scale 4 pushes fc*tanh past fs_max so the clip is what gets sent.
        (0.25, True, "clipped +", 4.0),
        (-0.25, True, "clipped -", 4.0),
    ]
    for qd0, active, label, sc in cases:
        gd._fric_scale = sc
        sent, ref = one(qd0, active)
        extra = float(sent[4][0] - ref[4][0])
        # one() sets qd on the controller and does not run stream.tick.
        # An idle stream must contribute 0 even when qd is nonzero.
        if not active or qd0 == 0.0:
            want = 0.0
        else:
            want = _expect(qd0, gd._fric_fc_pos, gd._fric_fc_neg, gd._fric_vs, sc, gd._fric_fs)
        chk(f"{label} tau extra", abs(extra - want) < 1e-9, f"(extra={extra:.4f} want={want:.4f})")
        chk(f"{label} J2-J6 unchanged", np.array_equal(sent[4][1:], ref[4][1:]))
        if want != 0.0:
            chk(f"{label} sign follows qd", extra * qd0 > 0.0)
            chk(f"{label} within fs_max", abs(extra) <= fs + 1e-12)

    # -- e-stop: next tick has no compensation ---------------------------
    class _Es:
        latched = True
        owns_arm = True
        qd_out = np.array([0.30, 0.0, 0.0, 0.0, 0.0, 0.0])

        def control_tick(self, q, now):
            return np.array(q, dtype=np.float64)

        def record(self, *a, **k):
            return None

    gd._estop = _Es()
    arm.frames.clear()
    gd._loop_cb_impl(None, 0.002)
    estop_sent = arm.frames[-1]
    arm.frames.clear()
    gd._send_arm_frame(ctrl._q_target, _Es.qd_out, None)
    estop_ref = arm.frames[-1]
    chk("e-stop tau has no feedforward", _same(estop_sent, estop_ref))
    would = _expect(0.30, fc_pos, fc_neg, vs, scale, fs)
    chk("e-stop check is not vacuous", abs(would) > 1e-3)

    # -- teach branch does not add it either ------------------------------
    class _Teach:
        wants_arm = True
        active = True

        def tick(self, snaps, now, dt):
            return {"status": "ON", "pos": np.zeros(6), "vel": np.zeros(6),
                    "kp": np.ones(6), "kd": np.ones(6), "tau": np.full(6, 0.02)}

        def request_abort(self, *a):
            return None

        def take_handover(self):
            return None

    gd._estop = None
    gd._teach_lock = _Teach()
    arm.frames.clear()
    gd._loop_cb_impl(None, 0.002)
    teach = arm.frames[-1]
    chk("teach tau is the session tau", np.allclose(teach[4], 0.02))
    chk("teach did not add J1 friction", abs(float(teach[4][0]) - 0.02) < 1e-12)

    # -- old npz still loads without the new column -----------------------
    old = PROJECT_ROOT / "Log/ik/20261112-123635_orange_rectangular_block/motion_trace.npz"
    if old.is_file():
        tr = load_trace(old)
        chk("old npz loads", tr["q_meas"].shape[1] == 6 and "tau_ff_extra_0" not in tr,
            f"(cols has tau_ff={ 'tau_ff_extra_0' in tr })")
    else:
        # Log/ik fixture purged 2026-11-16 and never committed — column-
        # compatibility for old npz is covered by load_trace's name lookup.
        print("  [SKIP] old npz loads (Log/ik fixture purged)")

    # -- demo: J1 min-jerk, print qd and tau_extra ------------------------
    from utils.ik_candidates import _min_jerk
    q0 = np.zeros(6)
    q1 = np.zeros(6)
    q1[0] = 0.60
    pts = _min_jerk(q0, q1, 2.0, 0.01)
    gd._teach_lock = None
    gd._estop = None
    gd._fric_on = True
    gd._fric_scale = 1.0
    gd._stream = SetpointStream(6)
    # _loop_cb_impl uses self._stream. Replace the one GraspDriver built.
    t0 = time.perf_counter()
    gd._stream.load(pts, 0.01, t0=t0)
    qd_s, ex_s = [], []
    now = t0
    while gd._stream.active and len(qd_s) < 5000:
        now += 0.01
        gd._stream.tick(ctrl, now, 1.0, 1.5)
        gd._j1_friction_extra()
        qd_s.append(float(ctrl._qd_target[0]))
        ex_s.append(float(gd._tau_ff_extra[0]))
    qd_s = np.asarray(qd_s)
    ex_s = np.asarray(ex_s)
    print("demo J1 min-jerk 0 -> 0.60 rad in 2.0 s")
    print(f"  samples {len(qd_s)}  qd_cmd [{qd_s.min():+.3f}, {qd_s.max():+.3f}] rad/s"
          f"  tau_extra [{ex_s.min():+.3f}, {ex_s.max():+.3f}] N·m")
    mid = int(np.argmax(qd_s))
    want = _expect(float(qd_s[mid]), fc_pos, fc_neg, vs, 1.0, fs)
    chk("demo peak matches formula", abs(float(ex_s[mid]) - want) < 1e-9,
        f"(qd={qd_s[mid]:+.3f} tau={ex_s[mid]:+.3f})")
    chk("demo ends at rest with zero extra", abs(float(qd_s[-1])) < 1e-6 and abs(float(ex_s[-1])) < 1e-12)

    # -- 2026-11-22-06 T5: J1 overshoot latch (deceleration half only) -----
    # Once the measured J1 runs AHEAD of the command by > overshoot_latch_deg
    # inside prog >= 0.5, friction_ff latches OFF for the rest of THIS
    # stream.gen (one-way — no 500 Hz relay chatter); the next stream.load
    # auto-clears it. prog < 0.5 overshoots (legit reverse-start static
    # friction) must NOT latch.
    lat_cfg = {
        "enabled": True,
        "j1": {"fc_pos_nm": 0.354, "fc_neg_nm": 0.270, "fs_max_nm": 0.750,
               "v_s_rad_s": 0.0287, "scale": 1.0,
               "overshoot_latch_deg": 0.05},
    }
    gdL, ctrlL, armL = _build(lat_cfg)
    chk("T5 overshoot_latch_deg parses",
        gdL._fric_overshoot_rad is not None
        and abs(gdL._fric_overshoot_rad - math.radians(0.05)) < 1e-12)
    gdL._fric_on = True
    gdL._stream = SetpointStream(6)
    Q5 = np.zeros((5, 6))
    Q5[:, 0] = np.linspace(0.0, 0.5, 5)          # 4 intervals -> prog=index/4
    t0L = time.perf_counter() + 50.0
    gdL._stream.load(Q5, 0.05, t0=t0L)
    gen0 = int(gdL._stream.gen)
    ctrlL._q_target[0] = 0.30
    ctrlL._qd_target[0] = 0.25                    # commanded + direction
    armL._mm["joint1"].pos = 0.30 + math.radians(0.08)  # measured 0.08 deg AHEAD
    want_ff = _expect(0.25, 0.354, 0.270, 0.0287, 1.0, 0.750)

    # prog = 0.10 (< 0.5): overshoot present but the latch must NOT arm.
    gdL._j1_friction_extra(now=t0L + 0.4 * 0.05)
    chk("T5 prog<0.5 overshoot not latched",
        abs(float(gdL._tau_ff_extra[0]) - want_ff) < 1e-9
        and gdL._fric_latched_gen != gen0,
        f"(extra={float(gdL._tau_ff_extra[0]):.4f} want={want_ff:.4f})")

    # prog = 0.75 (>= 0.5) with qm ahead by 0.08 deg > 0.05 -> latch NOW.
    gdL._j1_friction_extra(now=t0L + 3.0 * 0.05)
    chk("T5 prog>=0.5 overshoot latches zero",
        float(gdL._tau_ff_extra[0]) == 0.0
        and gdL._fric_latched_gen == gen0)

    # Same gen, measured back at the command -> still 0.0 (one-way latch).
    armL._mm["joint1"].pos = 0.30
    gdL._j1_friction_extra(now=t0L + 3.5 * 0.05)
    chk("T5 latch holds within gen", float(gdL._tau_ff_extra[0]) == 0.0)

    # New stream.load() -> gen+1 -> latch auto-clears, ff resumes.
    gdL._stream.load(Q5, 0.05, t0=t0L + 100.0)
    gen1 = int(gdL._stream.gen)
    chk("T5 new gen increments", gen1 != gen0)
    gdL._j1_friction_extra(now=t0L + 100.0 + 0.4 * 0.05)
    chk("T5 new gen restores feedforward",
        abs(float(gdL._tau_ff_extra[0]) - want_ff) < 1e-9
        and gdL._fric_latched_gen != gen1,
        f"(extra={float(gdL._tau_ff_extra[0]):.4f})")

    # -- overshoot_latch_deg validation -----------------------------------
    for bad in (0.0, -0.1, "x", True):
        try:
            _build({"enabled": True, "j1": {
                "fc_pos_nm": 0.4, "fc_neg_nm": 0.3, "fs_max_nm": 0.5,
                "v_s_rad_s": 0.1, "scale": 1.0,
                "overshoot_latch_deg": bad}})
            chk(f"bad overshoot_latch_deg {bad!r} raises", False)
        except ValueError:
            chk(f"bad overshoot_latch_deg {bad!r} raises", True)
    gd_off, _c, _a = _build({"enabled": True, "j1": {
        "fc_pos_nm": 0.4, "fc_neg_nm": 0.3, "fs_max_nm": 0.5,
        "v_s_rad_s": 0.1, "scale": 1.0}})
    chk("overshoot_latch_deg omitted stays off",
        gd_off._fric_overshoot_rad is None)

    print("FRICTION FF CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
