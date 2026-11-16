#!/usr/bin/env python3
"""Offline check for utils/motion_trace.py wired into GraspDriver._loop_cb.

Drives the REAL _loop_cb under a patched perf_counter, so the 'enabled' and
'disabled' runs see an identical clock and the recorded command sequences
must match byte-for-byte (requirement: disabled = same commands as today).

Covers: ring fields, segment marks, npz dump/load, NaN (never 0.0) on a
missing motor snapshot, and transparency of the trace wrapper."""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.motion_trace import MotionTrace, load_trace  # noqa: E402
from utils.smooth_motion import SetpointStream, DEFAULTS as SM_DEFAULTS  # noqa: E402
from drivers.robot.grasp_driver import GraspDriver  # noqa: E402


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
        self.sent: list[tuple[np.ndarray, np.ndarray]] = []

    def _loop_cb(self, _arm, _dt):
        self.sent.append((self._q_target.copy(), self._qd_target.copy()))


def make_gd(trace: MotionTrace | None, arm_group: FakeGroup, ctrl: FakeCtrl,
            stream: SetpointStream) -> GraspDriver:
    gd = object.__new__(GraspDriver)
    gd._trace = trace
    gd._teach_lock = None
    gd._estop = None
    gd._estop_after_teach = False
    gd._stream = stream
    gd._controller = ctrl
    gd._arm_group = arm_group
    gd._n = arm_group.num_joints
    gd._mon_cfg = {"enabled": False}
    gd._mon_bad_since = None
    gd._mon_active_until = 0.0
    gd._mon_fired = False
    gd._mon_gen = -1
    gd._mon_done_gen = None
    gd._smooth_cfg = dict(SM_DEFAULTS)
    gd._state_lock = threading.Lock()
    gd._state = "idle"
    gd._target_pos = 0.0
    gd._position_reached = True
    gd._grasp_result = None
    gd._grip_cmd_pos = None
    gd._grip_locked = None
    gd._grip_offset = 0.0
    gd._grip_wrap_fix = True
    gd._gripper_primed = True
    gd._open_sign = 1.0
    gd._grip_win_lo = -0.15
    gd._grip_win_hi = 6.0
    gd._gripper_motor = FakeMotor(0.02)
    gd._last_gripper_state = None
    return gd


def drive(gd: GraspDriver, ticks: int, clock: list[float]) -> None:
    for _ in range(ticks):
        clock[0] += 0.002
        gd._loop_cb(None, 0.002)


def main() -> int:
    ok = True
    ticks = 400
    arm_group, ctrl, stream = FakeGroup(), FakeCtrl(), SetpointStream(6)
    ctrl._smooth_stream = stream          # what GraspDriver.__init__ does
    Q = np.linspace(0, 0.5, 40)[:, None] * np.ones((40, 6))

    # --- identical-clock runs: trace off vs on ---
    sent_by_mode: dict[str, list] = {}
    for mode in ("off", "on"):
        arm_group._mm["j4"].alive = True               # reset shared motor
        tr = MotionTrace(capacity_s=2.0, rate_hz=500.0) if mode == "on" else None
        if tr is not None:
            tr.attach(ctrl, arm_group, SimpleNamespace(
                _last_gripper_state=(0.02, 0.0, 0.0), _target_pos=0.02,
                _state="position", _grip_locked=None))
        gd = make_gd(tr, arm_group, ctrl, stream)
        ctrl.sent.clear()
        clock = [time.perf_counter()]
        orig = time.perf_counter
        try:
            time.perf_counter = lambda: clock[0]
            stream.load(Q, 0.01, t0=clock[0] + 0.002)   # anchored to the fake clock
            if tr is not None:
                tr.mark("boot")
            drive(gd, ticks // 2, clock)
            arm_group._mm["j4"].alive = False          # feedback gap mid-run
            if tr is not None:
                tr.mark("segA", kind="joint")
            drive(gd, ticks - ticks // 2, clock)
        finally:
            time.perf_counter = orig
        sent_by_mode[mode] = list(ctrl.sent)
        if mode == "on":
            gd._trace_obj = tr

    a, b = sent_by_mode["off"], sent_by_mode["on"]
    same = len(a) == len(b) and all(
        np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    print(f"commands identical off vs on: {same} ({len(a)} ticks)")
    ok &= same

    tr = gd._trace_obj
    t, d = tr._ordered()
    assert len(t) == ticks and np.all(np.isfinite(d[:, 1]))
    gen = d[:, tr.cols.index("gen")]
    print(f"gen col: min={np.nanmin(gen):.0f} max={np.nanmax(gen):.0f} (gen++ on load/clear)")
    ok &= np.nanmin(gen) >= 0.0
    qm = d[:, tr.cols.index("q_meas_3")]
    nan_n = int(np.isnan(qm).sum())
    zero_n = int((qm == 0.0).sum())
    print(f"q_meas_3 NaN rows={nan_n} (expected {ticks - ticks//2}), zero rows={zero_n}")
    ok &= nan_n == ticks - ticks // 2 and zero_n == 0
    assert tr._marks[0]["label"] == "boot" and tr._marks[1]["label"] == "segA"
    assert 0 < tr._marks[1]["tick"] < ticks
    gm = d[:, tr.cols.index("grip_state")]
    assert np.all(gm == 1.0), "grip_state 'position' -> 1.0"
    qc = d[:, tr.cols.index("q_cmd_0")]
    assert np.nanmax(qc) > 0.2, "q_cmd streamed"

    with tempfile.TemporaryDirectory() as td:
        p = tr.dump(Path(td) / "t.npz")
        assert p is not None and p.is_file()
        z = load_trace(p)
        assert z["q_meas"].shape == (ticks, 6) and z["q_cmd"].shape == (ticks, 6)
        assert len(z["marks"]) == 2 and z["marks"][1]["meta"]["kind"] == "joint"
        print(f"npz: {z['q_meas'].shape}, marks={[m['label'] for m in z['marks']]}")

    # --- stream generation wait (wait_gen_end) ---
    stream2 = SetpointStream(6)
    stream2.load(np.zeros((4, 6)), 0.005, t0=time.perf_counter())
    c2 = FakeCtrl()
    c2._smooth_stream = stream2
    done = threading.Event()

    def _tick():
        while not done.is_set():
            stream2.tick(c2, time.perf_counter(), 1.0, 1.5)
            if stream2.gen != 1:
                done.set()
            time.sleep(0.001)

    th = threading.Thread(target=_tick, daemon=True); th.start()
    t_w = time.perf_counter()
    ended = stream2.wait_gen_end(1, 0.5)
    print(f"wait_gen_end returned {ended} after {(time.perf_counter()-t_w)*1e3:.1f} ms "
          f"(stream len 20 ms)")
    ok &= ended and (time.perf_counter() - t_w) < 0.4
    done.set(); th.join()

    print("MOTION TRACE CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def segment_marks_e2e() -> int:
    """Real IKSession._run_sequence on fakes: per-seg _mark -> MotionTrace and
    _seg_end -> info.json events must carry the same segments, and the npz
    marks must include the trajectory kind metadata."""
    import cv2
    import json
    import utils.ik_session as iks
    from utils.smooth_motion import deadline_control_loop, tune_runtime

    sess = iks.IKSession.__new__(iks.IKSession)
    stream = SetpointStream(6)
    ctrl = FakeCtrl()
    ctrl._smooth_stream = stream
    ctrl.rebotarm = SimpleNamespace(
        get_state=lambda request_feedback=False: (ctrl._q_target.copy(), None))
    stats: dict = {}
    tr = MotionTrace(capacity_s=30.0, rate_hz=500.0)
    tr.attach(ctrl, FakeGroup(), SimpleNamespace(
        _last_gripper_state=None, _target_pos=0.0, _state="idle", _grip_locked=None))

    sess.c = ctrl
    sess.gd = SimpleNamespace(_trace=tr, _smooth_stats=stats)
    sess.runner = iks.TrajectoryRunner(ctrl, 0.01, smooth_cfg=dict(SM_DEFAULTS), fk=None)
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
    sess.win = "mt_e2e"
    sess.quit = False
    sess.cands = []
    sess.T_c2b = None
    sess.K = None
    sess.scale = 0.5
    sess.hint = ""
    sess.hint_until = 0.0
    sess.record = {"events": [], "candidates": []}

    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    orig = (cv2.imshow, cv2.waitKey, cv2.getWindowProperty)
    cv2.imshow = lambda *a, **k: None
    cv2.waitKey = lambda ms=1: -1
    cv2.getWindowProperty = lambda *a, **k: 1
    arm = SimpleNamespace(_ctrl_rate=500.0, _running=True)

    def cb(_a, _dt):
        stream.tick(ctrl, time.perf_counter(), 1.0, 1.5)

    arm._ctrl_fn = cb
    tune_runtime(SM_DEFAULTS)
    th = threading.Thread(target=deadline_control_loop, args=(arm, 0, stats), daemon=True)
    th.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            sess.out_dir = Path(td)
            sess.project_root = Path(td)
            s = np.linspace(0.0, 1.0, 30)
            b = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            q1 = np.zeros((30, 6)); q1[:, 0] = 0.15 * b
            q2 = q1[-1] + np.zeros((30, 6)); q2[:, 1] = q1[-1, 1] + 0.1 * b
            res = sess._run_sequence([("demo_in", q1), ("descend", q2)], "reverse", "T")
            chk("sequence done", res.get("status") == "done", f"({res.get('status')})")
            p = tr.dump(sess.out_dir / "motion_trace.npz")
            chk("npz dumped", p is not None and p.is_file())
            z = load_trace(p)
            labels = [m["label"] for m in z["marks"]]
            chk("marks == segs + settle + idle",
                labels == ["demo_in", "descend", "settle", "idle"], f"({labels})")
            kinds = {m["label"]: (m.get("meta") or {}).get("kind") for m in z["marks"]}
            chk("kind metadata", kinds.get("descend") == "cartesian_clik"
                and kinds.get("demo_in") == "joint", f"({kinds})")
            info = json.loads((sess.out_dir / "info.json").read_text())
            sev = [e for e in info["events"] if e.get("kind") == "segment"]
            names = [e["seg"] for e in sev]
            chk("info.json segment events == segs", names == ["demo_in", "descend"], f"({names})")
            chk("tick_gaps + smooth state recorded",
                all("tick_gaps" in e for e in sev) and any(e.get("smooth") for e in sev),
                f"(events={len(sev)})")
    finally:
        arm._running = False
        th.join(timeout=2.0)
        cv2.imshow, cv2.waitKey, cv2.getWindowProperty = orig
    print("SEGMENT MARKS E2E", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def real_init_gen() -> int:
    """Regression for the init-order bug: GraspDriver.__init__ used to call
    trace.attach() BEFORE creating _smooth_stream, so the snapshot was None
    and every recorded gen was -1. Build the driver through the REAL
    constructor (not object.__new__) and drive the real _loop_cb."""
    from utils.camera_utils import load_config
    from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath
    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))

    arm_group, ctrl = FakeGroup(), FakeCtrl()
    grip = SimpleNamespace(num_joints=1,
                           _jcfgs=[SimpleNamespace(name="gripper", vendor="robstride")],
                           _mm={"gripper": FakeMotor(0.02)})
    arm = SimpleNamespace(groups={"arm": arm_group, "gripper": grip},
                          has_gripper=True)
    gd = GraspDriver(arm, ctrl,
                     gripper_config=cfg["robot"].get("gripper"),
                     repo_root=cfg["robot"].get("repo_root"),
                     trace_config={"enabled": True, "capacity_s": 2.0})
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    tr = gd._trace
    chk("trace created", tr is not None)
    chk("controller wired", ctrl._smooth_stream is gd._stream)
    chk("attach saw the stream", tr._stream is gd._stream)
    gd._stream.load(np.zeros((4, 6)), 0.005, t0=time.perf_counter())
    for _ in range(30):
        gd._loop_cb(arm, 0.002)
        time.sleep(0.001)
    t, d = tr._ordered()
    g = d[:, tr.cols.index("gen")]
    chk("gen never -1", np.nanmin(g) >= 0.0 and np.nanmax(g) >= 1.0,
        f"(uniq={sorted(set(g.tolist()))})")
    print("REAL-INIT GEN", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def deferred_motors() -> int:
    """attach() before RebotArm.connect() used to raise KeyError('joint1'):
    the joint configs exist, the shared _mm map is still empty. The first
    ticks must record NaN (never 0.0); once connect() fills that same dict,
    the next tick binds the motors and records their cached positions."""
    ok = True

    def chk(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

    n = 6
    mm: dict = {}
    group = SimpleNamespace(
        _jcfgs=[SimpleNamespace(name=f"joint{i + 1}") for i in range(n)],
        _mm=mm)
    ctrl = SimpleNamespace(_q_target=np.zeros(n), _qd_target=np.zeros(n),
                           _smooth_stream=SimpleNamespace(gen=3))
    tr = MotionTrace(capacity_s=1.0, rate_hz=500.0, n=n)
    tr.attach(ctrl, group)
    chk("attach before connect does not bind", tr._mm == [])
    tr.tick(1.0, 0.2)
    t, d = tr._ordered()
    qm = d[0, tr._s_qm]
    chk("pre-connect q_meas is NaN, not 0", bool(np.all(np.isnan(qm))), f"({qm.tolist()})")
    for i, jc in enumerate(group._jcfgs):
        mm[jc.name] = FakeMotor(pos=0.1 * (i + 1))
    tr.tick(1.002, 0.2)
    _, d = tr._ordered()
    got = d[1, tr._s_qm]
    want = np.array([0.1 * (i + 1) for i in range(n)], dtype=np.float32)
    chk("post-connect q_meas matches motors", np.allclose(got, want), f"({got.tolist()})")
    chk("motors stay bound", len(tr._mm) == n)
    print("DEFERRED MOTORS", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main() or segment_marks_e2e() or real_init_gen() or deferred_motors())
