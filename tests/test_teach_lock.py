"""Phase-3 offline tests: --stop teach branch (TeachLock + driver routing +
main.py helpers).

Coverage per task book §4:
* ported example-10 control law parity <1e-9 (velocity estimate, lock
  hysteresis, integral, per-tick command frame) — needs pinocchio;
* SOFTEN/STIFFEN gain ramps monotonic, gravity joints never below kp=8;
* no command jump on enter/exit, seamless controller handover;
* every §2 guardrail → STIFFEN at the last valid pose, never a 0.0 command;
* zero enable/disable/mode_mit calls while teaching (fake driver level);
* Enter semantics (FOLLOW rejected / LOCKED accepted), Esc abort, no record;
* re-teach overwrites → teach_history; retreat along taught tool-x;
* delta decomposition; --teach-joints parsing.

Snapshots carry a deterministic 1e-7 rad jitter — real encoders are never
bit-identical across ticks and the frozen-feedback guardrail is supposed to
catch a dead stream, so tests must model honest jitter.
"""
import importlib
import math
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GRASP = REPO / "reference" / "reBot-DevArm-Grasp"
SDK = REPO / "reference" / "reBotArm_control_py"
sys.path.insert(0, str(GRASP))
sys.path.insert(0, str(SDK))

from utils.teach_lock import (  # noqa: E402
    ACTIVE,
    OFF,
    SOFTEN,
    STIFFEN,
    TeachKinematics,
    TeachLock,
)

try:
    import pinocchio as pin  # noqa: F401
    from reBotArm_control_py.kinematics.robot_model import load_robot_model
    from reBotArm_control_py.kinematics import get_end_effector_frame_id
    from reBotArm_control_py.actuator import load_gravity_compensation_config

    HAS_PIN = True
except Exception:
    HAS_PIN = False

N = 6
HOLD_KP = np.array([50.0, 150.0, 150.0, 50.0, 50.0, 50.0])
HOLD_KD = np.array([3.0, 10.0, 10.0, 5.0, 4.0, 4.0])
NAMES = tuple(f"joint{i+1}" for i in range(N))
PARAMS = {
    "kp": 8.0, "kd": 1.0, "ki": 1.0, "integral_limit": 0.3,
    "tau_scale": [1.0, 0.98, 0.98, 1.0, 1.0, 1.0],
    "transition_duration": 0.5,
    "linear_release_threshold": 0.04, "angular_release_threshold": 0.08,
    "linear_lock_threshold": 0.02, "angular_lock_threshold": 0.04,
    "lock_settle_duration": 0.15,
    "velocity_filter_time_constant": 0.03,
    "max_valid_sample_dt": 0.1,
}
LIMIT_LO, LIMIT_HI = np.radians(-160.0), np.radians(160.0)


def _snap(q, status=0, t_mos=40.0):
    return SimpleNamespace(pos=float(q), vel=0.0, torq=0.0,
                           status_code=status, t_mos=t_mos)


def _snaps(q):
    return [_snap(v) for v in q]


def _jitter(i, j):
    """Slow-varying deterministic 'encoder noise' ±1e-6 rad — changes every
    tick (so the frozen-stream check is legitimately not triggered) but the
    per-tick delta is tiny (so the lock quiet thresholds still apply)."""
    return 1e-6 * math.sin(i * 0.31 + j * 1.7)


def add_jitter(q, i):
    return np.asarray(q, dtype=float) + np.array([_jitter(i, j) for j in range(len(q))])


class FakeKin:
    """Stand-in for TeachKinematics: controllable speeds / FK / gravity."""

    def __init__(self, ee_z=0.30, scale=10.0):
        self.ee_z = ee_z
        self.scale = scale
        self.g = np.full(N, 0.05)
        self.boom = False

    def ee_speed(self, q, qd):
        if self.boom:
            self.boom = False
            raise RuntimeError("kin boom")
        n = float(np.linalg.norm(qd)) * self.scale
        return n, n * 0.5

    def gravity_unscaled(self, q):
        if self.boom:
            self.boom = False
            raise RuntimeError("grav boom")
        return self.g * np.sign(np.asarray(q) + 1e-9)

    def fk(self, q):
        return np.array([0.30, 0.0, self.ee_z]), np.eye(3)


def make_session(kin=None, mask=None, table_z=-1.0, timeout=120.0):
    kin = kin or FakeKin()
    return TeachLock(
        n_joints=N, kin=kin,
        hold_kp=HOLD_KP, hold_kd=HOLD_KD,
        params=dict(PARAMS),
        teach_mask=np.ones(N, bool) if mask is None else np.asarray(mask, bool),
        joint_names=NAMES,
        joint_lo=np.full(N, LIMIT_LO), joint_hi=np.full(N, LIMIT_HI),
        table_z_fn=(lambda x, y: table_z) if table_z is not None else None,
        timeout_s=timeout,
        log=lambda *a, **k: None,
    )


def run_ticks(s, q_fn, t0, n, dt=0.002):
    """Feed n ticks; q_fn(i) → q array (jitter added) or None (dead feedback).
    Returns (cmds, fed) where fed[i] is the q actually delivered."""
    cmds, fed = [], []
    for i in range(n):
        q = q_fn(i)
        if q is not None:
            q = add_jitter(q, i)
        fed.append(q)
        cmds.append(s.tick(None if q is None else _snaps(q), t0 + i * dt, dt))
    return cmds, fed


def reach_locked(s, q0, t0=0.0, max_ticks=700):
    """Drive begin → SOFTEN → ACTIVE → LOCKED at a still pose.
    Returns (t_after, fed) of the arming run."""
    s.request_begin()
    cmds, fed = run_ticks(s, lambda i: q0, t0, max_ticks)
    assert s.state == ACTIVE and s.lock_status == "LOCKED", \
        f"failed to reach LOCKED (state={s.state}/{s.lock_status}, aborts={s.aborts})"
    return t0 + max_ticks * 0.002, fed


class TestStateMachine(unittest.TestCase):
    def setUp(self):
        self.q0 = np.array([0.05, 0.30, 0.40, 0.10, -0.20, 0.15])

    def test_full_cycle_enter_records_and_stiffens(self):
        s = make_session()
        t, fed = reach_locked(s, self.q0)
        self.assertEqual(s.request_finish(), "accepted")
        cmds2, fed2 = run_ticks(s, lambda i: self.q0, t, 400)
        self.assertEqual(s.state, OFF)
        res = s.result
        self.assertIsNotNone(res)
        np.testing.assert_allclose(res["q_taught_rad"], fed2[0], atol=1e-9)
        self.assertIn("T_taught", res)
        self.assertIn("q_stiff_rad", res)
        np.testing.assert_allclose(res["q_stiff_rad"], self.q0, atol=1e-5)
        ev = [k for k, _ in s.pop_events()]
        self.assertEqual(ev, ["begin", "active", "finish", "stiffen_done"])
        np.testing.assert_allclose(s.take_handover(), fed2[0], atol=1e-9)

    def test_enter_rejected_in_follow(self):
        s = make_session()
        t, _ = reach_locked(s, self.q0)
        # 0.003 rad/2ms tick = 1.5 rad/s ≈ 86°/s — a firm but legal hand push
        # (<120°/s bound); enough to release the lock into FOLLOW.
        run_ticks(s, lambda i: self.q0 + np.array([i * 0.003, 0, 0, 0, 0, 0]), t, 20)
        self.assertEqual(s.lock_status, "FOLLOW")
        self.assertEqual(s.request_finish(), "not_locked")
        self.assertIsNone(s.result)
        # continuous timeline: no >10ms gaps (the velocity validator is real)
        run_ticks(s, lambda i: self.q0 + np.array([0.06, 0, 0, 0, 0, 0]), t + 0.04, 400)
        self.assertEqual(s.lock_status, "LOCKED")
        self.assertEqual(s.request_finish(), "accepted")

    def test_esc_aborts_without_record(self):
        s = make_session()
        t, _ = reach_locked(s, self.q0)
        s.request_abort("esc")
        run_ticks(s, lambda i: self.q0, t, 400)
        self.assertEqual(s.state, OFF)
        self.assertIsNone(s.result)
        self.assertEqual(len(s.aborts), 1)
        self.assertEqual(s.aborts[0]["reason"], "esc")

    def test_reteach_moves_result_to_history(self):
        s = make_session()
        t, _ = reach_locked(s, self.q0)
        s.request_finish()
        run_ticks(s, lambda i: self.q0, t, 400)
        self.assertEqual(s.state, OFF)
        t, _ = reach_locked(s, self.q0 + 0.05, t0=t + 1.0)
        s.request_finish()
        run_ticks(s, lambda i: self.q0 + 0.05, t + 1.0, 400)
        self.assertEqual(len(s.history), 1)
        self.assertEqual(s.n_attempts, 2)
        self.assertIsNotNone(s.result)


class TestGainsAndHandover(unittest.TestCase):
    def setUp(self):
        self.q0 = np.array([0.05, 0.30, 0.40, 0.10, -0.20, 0.15])

    def test_gain_ramps_monotonic_and_floor_8(self):
        s = make_session()
        s.request_begin()
        cmds, fed = run_ticks(s, lambda i: self.q0, 0.0, 700)
        kp2 = [c["kp"][1] for c in cmds]
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(kp2, kp2[1:])))
        self.assertTrue(all(c["kp"][i] >= 8.0 - 1e-9 for c in cmds for i in (1, 2, 4)))
        s.request_finish()
        cmds2, _ = run_ticks(s, lambda i: self.q0, 2.0, 400)
        kp2b = [c["kp"][1] for c in cmds2]
        self.assertTrue(all(a <= b + 1e-9 for a, b in zip(kp2b, kp2b[1:])))
        self.assertAlmostEqual(cmds2[-1]["kp"][1], 150.0, places=6)

    def test_no_jump_on_begin_and_handover(self):
        s = make_session()
        s.request_begin()
        cmds, fed = run_ticks(s, lambda i: self.q0, 0.0, 400)
        # first command target == measured q at that tick (blend 0 → hold q).
        np.testing.assert_allclose(cmds[0]["pos"], fed[0], atol=1e-12)
        s.request_finish()
        cmds2, fed2 = run_ticks(s, lambda i: self.q0, 2.0, 400)
        # frozen target throughout STIFFEN == q at the consume tick.
        for c in cmds2:
            np.testing.assert_allclose(c["pos"], fed2[0], atol=1e-12)
        np.testing.assert_allclose(s.take_handover(), fed2[0], atol=1e-12)


class TestGuardrails(unittest.TestCase):
    def setUp(self):
        self.q0 = np.array([0.05, 0.30, 0.40, 0.10, -0.20, 0.15])

    def _armed(self, **kw):
        s = make_session(**kw)
        t, fed = reach_locked(s, self.q0)
        return s, t, fed

    def _assert_stiffened(self, s):
        self.assertEqual(s.state, STIFFEN)
        self.assertTrue(len(s.aborts) >= 1)

    def test_feedback_loss(self):
        s, t, fed = self._armed()
        q_last = fed[-1]
        cmds, _ = run_ticks(s, lambda i: None, t, 300)
        self._assert_stiffened(s)
        for c in cmds:
            np.testing.assert_allclose(c["pos"], q_last, atol=1e-12)
            self.assertFalse(np.allclose(c["pos"], 0.0))

    def test_overspeed_sustained(self):
        """Teach bound: sustained ≥120°/s on the worst joint. 0.005 rad/tick
        ≈ 143°/s — the 0.03 s EMA needs ~30 ticks to converge, then 0.05 s of
        sustain before the trip."""
        s, t, _ = self._armed()
        run_ticks(s, lambda i: self.q0 + np.array([0, i * 0.005, 0, 0, 0, 0]), t, 120)
        self._assert_stiffened(s)
        self.assertIn("超速", s.aborts[-1]["reason"])

    def test_hand_push_speed_allowed(self):
        """~57°/s hand-guiding on J2 (1 rad/s) must NOT abort — the passive
        30°/s drop criterion would have killed every real push."""
        s, t, _ = self._armed()
        cmds, _ = run_ticks(s, lambda i: self.q0 + np.array([0, i * 0.002, 0, 0, 0, 0]), t, 150)
        self.assertEqual(s.state, ACTIVE)
        self.assertEqual(len(s.aborts), 0)

    def test_temp_warn_only_no_abort(self):
        """t_mos ≥70°C warns but never gates; status_code faults still abort."""
        s = make_session()
        s.request_begin()
        for i in range(400):  # SOFTEN→ACTIVE→LOCKED with a hot J2
            q = add_jitter(self.q0, i)
            snaps = [_snap(v) for v in q]
            snaps[1] = _snap(q[1], t_mos=75.0)
            s.tick(snaps, i * 0.002, 0.002)
        self.assertEqual(s.state, ACTIVE)
        self.assertEqual(len(s.aborts), 0)
        self.assertIsNotNone(s.temp_warn)

    def test_status_fault_aborts(self):
        """Mid-session fault bit → STIFFEN at the last valid pose."""
        s, t, _ = self._armed()
        q = add_jitter(self.q0, 0)
        snaps = [_snap(v) for v in q]
        snaps[0] = _snap(q[0], status=1)
        s.tick(snaps, t, 0.002)
        self._assert_stiffened(s)
        self.assertIn("故障", s.aborts[-1]["reason"])

    def test_first_tick_fault_no_zero_command(self):
        """Fault BEFORE any valid feedback: session stays OFF and the command
        frame is marked OFF (driver must not send it — would be a zero pose)."""
        s = make_session()
        s.request_begin()
        q = add_jitter(self.q0, 0)
        snaps = [_snap(v) for v in q]
        snaps[0] = _snap(q[0], status=1)
        cmd = s.tick(snaps, 0.0, 0.002)
        self.assertEqual(cmd["status"], "OFF")
        self.assertEqual(s.state, OFF)

    def test_near_limit_warns_only(self):
        """Joint-limit proximity is warn-only: extreme configs are legal teach
        territory (multi-IK testing); the session must NOT abort."""
        s = make_session()
        q_near = self.q0.copy()
        q_near[3] = LIMIT_LO + np.radians(3.0)
        s.request_begin()
        run_ticks(s, lambda i: q_near, 0.0, 10)
        self.assertEqual(s.state, SOFTEN)
        self.assertEqual(len(s.aborts), 0)
        self.assertIsNotNone(s.limit_warn)
        self.assertIn("近限位", s.warn_text)

    def test_fingertip_low_warns_only(self):
        kin = FakeKin(ee_z=0.30)
        s, t, _ = self._armed(kin=kin, table_z=0.05)
        kin.ee_z = 0.03  # below table 0.05 - 5mm margin
        run_ticks(s, lambda i: self.q0, t, 5)
        self.assertEqual(s.state, ACTIVE)
        self.assertEqual(len(s.aborts), 0)
        self.assertTrue(s.warn_low)
        self.assertIn("FINGERTIP", s.warn_text)

    def test_timeout_warns_only(self):
        s, t, _ = self._armed()  # default 120 s budget
        run_ticks(s, lambda i: self.q0, t + 200.0, 5)  # jump the clock past it
        self.assertEqual(s.state, ACTIVE)
        self.assertEqual(len(s.aborts), 0)
        self.assertTrue(s.timeout_warn)
        self.assertIn("OVERTIME", s.warn_text)

    def test_exception_degrades_to_stiffen(self):
        kin = FakeKin()
        s, t, _ = self._armed(kin=kin)
        kin.boom = True
        cmd = s.tick(_snaps(self.q0), t + 1.0, 0.002)
        self.assertIn(cmd["status"], ("STIFFEN", "FROZEN"))
        self.assertFalse(np.allclose(cmd["pos"], 0.0))
        cmds, _ = run_ticks(s, lambda i: self.q0, t + 1.01, 400)
        self.assertEqual(s.state, OFF)
        self.assertIn("控制循环异常", s.aborts[-1]["reason"])

    def test_masked_joint_holds_gains_and_target(self):
        mask = [True] * N
        mask[1] = False  # J2 stays rigid — operator cannot move it
        s = make_session(mask=mask)
        t, fed = reach_locked(s, self.q0)
        q_hold_j2 = fed[0][1]
        # push J1 only; J2 physically stays put.
        run_ticks(s, lambda i: self.q0 + np.array([i * 0.017, 0, 0, 0, 0, 0]), t, 20)
        cmds, _ = run_ticks(s, lambda i: self.q0 + np.array([0.4, 0, 0, 0, 0, 0]), t + 0.04, 5)
        for c in cmds:
            self.assertEqual(c["kp"][1], 150.0)
            self.assertAlmostEqual(c["pos"][1], q_hold_j2, places=6)


class FakeArmGroup:
    """Records send_mit; enable/disable/mode_mit explode if ever called."""

    def __init__(self, motors):
        self._mm = {f"joint{i+1}": m for i, m in enumerate(motors)}
        self._jcfgs = [SimpleNamespace(name=f"joint{i+1}") for i in range(N)]
        self.sent = []

    def _poll_feedback(self):
        pass

    def send_mit(self, **kw):
        self.sent.append(kw)

    def enable(self):
        raise AssertionError("enable called during teach")

    def disable(self):
        raise AssertionError("disable called during teach")

    def mode_mit(self, *a, **k):
        raise AssertionError("mode_mit called during teach")


class FakeMotor:
    """get_state() → live snapshot with encoder jitter; state=None simulates
    a dead feedback stream."""

    def __init__(self, pos):
        self._pos = pos
        self._tick = 0
        self.dead = False

    def get_state(self):
        if self.dead:
            return None
        self._tick += 1
        return _snap(self._pos + _jitter(self._tick, 0))

    def robstride_get_param_f32(self, idx):
        return self._pos


class TestDriverRouting(unittest.TestCase):
    q0 = np.array([0.05, 0.30, 0.40, 0.10, -0.20, 0.15])

    def _driver(self, session):
        from drivers.robot.grasp_driver import GraspDriver

        d = GraspDriver.__new__(GraspDriver)
        d._teach_lock = session
        d._n = N
        d._arm_group = FakeArmGroup([FakeMotor(v) for v in self.q0])
        d._controller = SimpleNamespace(
            _q_target=np.zeros(N), _qd_target=np.zeros(N),
            _loop_cb=lambda r, dt: None,
        )
        d._trace = None
        d._estop = None
        d._stream = None
        d._mon_cfg = {}
        d.gripper_tick = lambda dt=0.0: None
        return d

    def _clock(self):
        """Virtual perf_counter — the driver uses wall-clock time, so ticks
        must advance the clock for SOFTEN/STIFFEN ramps to progress."""
        clock = {"t": 1000.0}

        def _now():
            clock["t"] += 0.002
            return clock["t"]

        return mock.patch("time.perf_counter", side_effect=_now)

    def test_teaching_never_calls_enable_disable_mode_mit(self):
        s = make_session()
        d = self._driver(s)
        s.request_begin()
        with self._clock():
            for _ in range(700):
                d._loop_cb(None, 0.002)
            s.request_finish()
            for _ in range(400):
                d._loop_cb(None, 0.002)
        self.assertEqual(s.state, OFF)
        # handover wrote the frozen pose into the normal controller's target
        q_hand = np.asarray(d._arm_group.sent[-1]["pos"])
        np.testing.assert_allclose(d._controller._q_target, q_hand, atol=1e-9)
        self.assertTrue(len(d._arm_group.sent) > 0)

    def test_feedback_none_sends_last_valid_not_zero(self):
        s = make_session()
        d = self._driver(s)
        s.request_begin()
        with self._clock():
            for _ in range(400):
                d._loop_cb(None, 0.002)
            for m in d._arm_group._mm.values():
                m.dead = True
            for _ in range(20):
                d._loop_cb(None, 0.002)
        last = d._arm_group.sent[-1]
        self.assertFalse(np.allclose(last["pos"], 0.0))


@unittest.skipUnless(HAS_PIN, "pinocchio/SDK not available")
class TestEx10Parity(unittest.TestCase):
    """Bit-for-bit parity vs official example 10 on the same q sequence."""

    def test_tick_parity(self):
        import time as _time

        sys.path.insert(0, str(SDK / "example"))
        ex10 = importlib.import_module("10_gravity_compensation_lock")
        V = ex10.VelocityLockGravityCompensation

        model = load_robot_model()
        data = model.createData()
        robot = mock.MagicMock()
        robot.arm.num_joints = N
        robot.arm._mit_kp = HOLD_KP.copy()
        robot.arm._mit_kd = HOLD_KD.copy()
        robot.has_gripper = False
        ex = V(robot)
        ex._log_every = 0  # silence example-10's own console output
        ex._resolve_params(N)
        ex._ee_frame_id = get_end_effector_frame_id(ex._gc_model)
        ex._integral = np.zeros(N)
        ex._transition_started_at = -100.0  # blend == 1 → straight ACTIVE
        ex._transition_q_hold = None

        kin = TeachKinematics.for_arm(model, N)
        tl = TeachLock(
            n_joints=N, kin=kin,
            hold_kp=HOLD_KP, hold_kd=HOLD_KD,
            params=load_gravity_compensation_config("velocity_lock"),
            teach_mask=np.ones(N, bool), joint_names=NAMES,
            joint_lo=model.lowerPositionLimit[:N],
            joint_hi=model.upperPositionLimit[:N],
            table_z_fn=None, timeout_s=1e9, log=lambda *a, **k: None,
        )
        q0 = np.array([0.05, 0.30, 0.40, 0.10, -0.20, 0.15])

        # still → push j1 → still (LOCK→FOLLOW→LOCK) → push j3
        qs = [q0] * 30
        qs += [q0 + np.array([i * 0.004, 0, 0, 0, 0, 0]) for i in range(1, 60)]
        qs += [q0 + np.array([0.24, 0, 0, 0, 0, 0])] * 200
        qs += [q0 + np.array([0.24, 0, -i * 0.0006, 0, 0, 0]) for i in range(1, 40)]
        qs = [add_jitter(q, i) for i, q in enumerate(qs)]  # both sides see it

        tl._state = ACTIVE
        tl._masked_hold_q = qs[0].copy()
        tl._last_valid_q = qs[0].copy()
        tl._q_target = qs[0].copy()
        tl._t_begin = -100.0
        ex._q_target = qs[0].copy()

        q_iter = iter(qs)
        robot.arm.get_positions.side_effect = lambda: np.asarray(next(q_iter))
        sent = []
        robot.arm.send_mit.side_effect = lambda **kw: sent.append(kw)

        t0, dt = 1000.0, 0.002
        max_err = 0.0
        worst = None
        with mock.patch.object(_time, "perf_counter") as pc:
            for i, q in enumerate(qs):
                pc.return_value = t0 + i * dt
                ex._loop_cb(robot, dt)
                cmd = tl.tick(_snaps(q), t0 + i * dt, dt)
                me = sent[-1]
                for key in ("pos", "vel", "kp", "kd", "tau"):
                    d = float(np.max(np.abs(np.asarray(me[key]) - np.asarray(cmd[key]))))
                    if d > max_err:
                        max_err = d
                        worst = (i, key, ex._lock_status, tl.lock_status, cmd["status"],
                                 np.asarray(me[key]).tolist(), np.asarray(cmd[key]).tolist())
        self.assertLess(max_err, 1e-9, f"worst tick/key: {worst}")


class TestMainHelpers(unittest.TestCase):
    """Pure helpers extracted from utils/teach_flow.py source (avoids
    importing cv2/ultralytics in the test env)."""

    def _load_fn(self, start_marker, end_marker):
        src = (GRASP / "utils" / "teach_flow.py").read_text()
        start = src.index(start_marker)
        end = src.index(end_marker)
        ns: dict = {}
        exec(
            "import math\nimport numpy as np\nfrom typing import Any, Callable, Optional\n"
            "from utils.teach_lock import TeachLock\n"
            + src[start:end], ns)
        return ns

    def test_parse_teach_joints(self):
        f = self._load_fn("def _parse_teach_joints", "def _decompose_teach_delta")["_parse_teach_joints"]
        self.assertEqual(f("j1,j2,j4"), [True, True, False, True, False, False])
        self.assertEqual(f("joint2,joint6"), [False, True, False, False, False, True])
        self.assertEqual(f("2,5"), [False, True, False, False, True, False])
        self.assertEqual(f("j1,j2,j3,j4,j5,j6"), [True] * 6)
        for bad in ("", "j2,bogus", "j7", "joint"):
            with self.assertRaises(ValueError, msg=bad):
                f(bad)

    def test_delta_decomposition_radial(self):
        f = self._load_fn("def _decompose_teach_delta", "def _teach_retreat6d")["_decompose_teach_delta"]
        T0 = np.eye(4)
        T0[:3, 0] = [0, 0, -1]; T0[:3, 1] = [1, 0, 0]; T0[:3, 2] = [0, -1, 0]
        T0[:3, 3] = [0.40, 0.0, 0.05]
        T1 = T0.copy(); T1[:3, 3] += np.array([0.005, 0, 0])
        out = f(T1, T0, (0.40, 0.0))
        self.assertAlmostEqual(out["radial_mm"], 5.0, places=6)
        self.assertAlmostEqual(out["tangential_mm"], 0.0, places=6)
        self.assertAlmostEqual(out["vertical_mm"], 0.0, places=6)

    def test_retreat_along_taught_tool_x(self):
        sys.path.insert(0, str(GRASP / "utils"))
        src = (GRASP / "utils" / "teach_flow.py").read_text()
        start = src.index("def _teach_retreat6d")
        end = src.index("def _write_stop_info")
        ns: dict = {}
        exec("import numpy as np\nfrom transforms import mat4_to_pose6d\n" + src[start:end], ns)
        f = ns["_teach_retreat6d"]
        T = np.eye(4)
        T[:3, 0] = [0, 0, -1]  # tool-x straight down
        T[:3, 1] = [1, 0, 0]
        T[:3, 2] = [0, -1, 0]
        T[:3, 3] = [0.40, 0.10, 0.05]
        r = f(T, 0.08)
        self.assertAlmostEqual(r[0], 0.40, places=9)
        self.assertAlmostEqual(r[1], 0.10, places=9)
        self.assertAlmostEqual(r[2], 0.13, places=9)  # backed UP along -tool_x


if __name__ == "__main__":
    unittest.main(verbosity=2)
