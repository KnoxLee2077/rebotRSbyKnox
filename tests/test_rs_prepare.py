"""Offline checks for rs_prepare: cameras + recorded path + free base yaw.

Both hardware modules are replaced before loading; no test opens CAN,
imports the real scanner/SDK, or spawns a real camera process.
"""

from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import signal
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
PREP_SCRIPT = ROOT / "scripts" / "rs_prepare.py"
BRINGUP_SCRIPT = ROOT / "scripts" / "rs_bringup.py"
JOINT_TUPLES = tuple(
    (number, "rs-06" if number <= 3 else "rs-00", f"joint{number}")
    for number in range(1, 7)
) + ((7, "rs-00", "gripper"),)

REST = [1.5, 0.0, 0.0, 0.0, 0.03, 0.0]
P1 = [1.5, 0.0, 0.18, -0.18, 0.03, 0.0]
P2 = [1.5, 0.0, 0.39, -0.36, 0.03, 0.0]
P3 = [1.5, 0.19, 0.38, -0.62, 0.03, 0.0]
HOME = [1.5, 0.37, 0.52, -0.65, 0.02, 0.0]
POINTS = [P1, P2, P3, HOME]
MID_AIR = [1.5, 0.5, 0.0, 0.0, 0.0, 0.0]  # joint2 ~29 deg off rest: neither end


class Abort(Exception):
    """Test-side escape hatch: raises out of run_motors like an abnormal exit."""


class FakeArmMotor:
    """Offline drive model: tracks MIT targets only while enabled with kp > 0."""

    def __init__(self, name, pos, events, **kw):
        self.name, self.pos, self.events = name, pos, events
        self.mode = None
        self.enabled = False
        self.seq = 0
        self.stall = False
        self.stalled_seq = 0
        self.status = kw.get("status", 0)
        self.t_mos = kw.get("t_mos", 30.0)
        self.age = kw.get("age", 0.0)
        self.held = False
        self.load = kw.get("load", 0.0)
        self.send_fails = kw.get("send_fails")
        self.enable_fails = kw.get("enable_fails")

    def robstride_get_param_f32_host_id(self, param_id, host_id, timeout_ms):
        assert param_id == 0x7019
        return self.pos

    def ensure_mode(self, mode, timeout_ms):
        assert not self.enabled
        self.mode = int(mode)
        self.events.append(("mode", self.name, self.mode))

    def enable(self):
        assert self.mode == 1, f"{self.name} enabled before MIT mode was confirmed"
        if self.enable_fails:
            raise RuntimeError(self.enable_fails)
        self.enabled = True
        self.events.append(("enable", self.name))

    def disable(self):
        self.enabled = False
        self.events.append(("disable", self.name, self.pos))

    def send_mit(self, pos, vel, kp, kd, tau):
        self.events.append(("mit", self.name, pos, kp, kd, self.enabled))
        if self.send_fails:
            raise RuntimeError(self.send_fails)
        if self.enabled and kp > 0.0 and not self.held:
            self.pos += (pos + self.load - self.pos) * 0.5
        self.seq += 1

    def get_state_snapshot(self):
        state = types.SimpleNamespace(
            pos=self.pos, status_code=self.status, t_mos=self.t_mos, vel=0.0
        )
        if self.stall:
            return types.SimpleNamespace(
                state=state, feedback_sequence=self.stalled_seq, feedback_age_s=10.0
            )
        return types.SimpleNamespace(
            state=state, feedback_sequence=self.seq, feedback_age_s=self.age
        )

    def close(self):
        pass


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclass annotations resolve via sys.modules
    spec.loader.exec_module(module)
    return module


def jtargets(events, joint):
    return [e[2] for e in events if e[0] == "mit" and e[1] == joint]


def jkps(events, joint):
    return [e[3] for e in events if e[0] == "mit" and e[1] == joint]


def last_targets(events):
    latest = {}
    for e in events:
        if e[0] == "mit":
            latest[e[1]] = e[2]
    names = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    if all(n in latest for n in names):
        return [latest[n] for n in names]
    return None


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)

        scanner = types.ModuleType("scan_rs_motors")
        scanner.JOINTS = JOINT_TUPLES
        scanner.BusDownError = RuntimeError
        scanner.default_channel = mock.Mock(return_value="offline-can")
        scanner.raise_if_bus_down = mock.Mock()
        scanner.scan = mock.Mock(return_value=len(JOINT_TUPLES))

        self.sdk = types.ModuleType("motorbridge")
        self.sdk.Controller = mock.Mock(
            side_effect=AssertionError("A locked command attempted SDK access")
        )
        self.sdk.Mode = types.SimpleNamespace(MIT=1)

        module_map = {"scan_rs_motors": scanner, "motorbridge": self.sdk}
        self.patches.enter_context(mock.patch.dict(sys.modules, module_map))
        self.legacy = load_module(BRINGUP_SCRIPT, "rs_bringup")
        self.prep = load_module(PREP_SCRIPT, "rs_prepare")
        self.patches.enter_context(
            mock.patch.dict(sys.modules, {"rs_bringup": self.legacy})
        )
        # run_motors builds the policy internally; keep a handle so tests can
        # watch the real phase instead of inferring it from motor events.
        self.policy_obj = None
        real_policy = self.prep.Preparation

        def capture(*a, **k):
            self.policy_obj = real_policy(*a, **k)
            return self.policy_obj

        self.patches.enter_context(
            mock.patch.object(self.prep, "Preparation", capture))

    def in_hold(self):
        """The policy reached the hold phase (and stays there)."""
        return self.policy_obj is not None and self.policy_obj.phase == "hold"

    def fast(self):
        for name, value in (
            ("RAMP_S", 0.03),
            ("TICK_S", 0.0005),
            ("SETTLE_S", 0.02),
            ("SETTLE_TIMEOUT_S", 0.5),
            ("RELOCK_S", 0.02),
            ("FADE_S", 0.02),
            ("PREARM_FRESH_S", 0.05),
            ("SEGMENT_MIN_S", 0.02),
            ("SPEED_LIMIT_RAD_S", math.radians(400.0)),
            ("CAMERA_STALE_S", 0.5),
            ("FF_SETTLE_S", 0.02),
            ("HAND_TRIP_S", 0.02),
        ):
            self.patches.enter_context(mock.patch.object(self.prep, name, value))

    def write_path(self, rest=REST, points=POINTS, **extra):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        data = {
            "format": "rebotrs-lift-path-1",
            "joints": list(self.prep.JOINTS),
            "rest": rest,
            "points": points,
            "home": list(points[-1]),
        }
        data.update(extra)
        path.write_text(json.dumps(data))
        return path

    def arm(self, events, positions=REST, **extra):
        return [
            FakeArmMotor(name, q, events, **extra.get(name, {}))
            for name, q in zip(self.prep.JOINTS, positions)
        ]

    def run_prepare(self, motors, script, cam=None, answer="START",
                    rest=REST, points=POINTS, speed=200.0, allow_any_start=False,
                    hand_adjust="base", hand_gripper=False, gripper=None):
        """script() runs once per loop tick: None, a line, 'ctrl-c', or 'abort'."""
        controller = mock.Mock(name="offline_controller")
        if gripper is not None:
            controller.add_robstride_motor = lambda *a, **k: gripper
        opened = {}

        def open_arm(channel, feedback_id, joints):
            opened["joints"] = joints
            return controller, [(m.name, m) for m in motors]

        cam = cam or types.SimpleNamespace(healthy=True, stop_key=None)
        args = types.SimpleNamespace(channel="off", speed=speed, base_range=15.0,
                                     allow_any_start=allow_any_start,
                                     hand_adjust=hand_adjust,
                                     hand_gripper=hand_gripper)
        calls = {"n": 0}

        def line():
            calls["n"] += 1
            if calls["n"] > 100000:
                raise Abort()
            action = script()
            if action == "ctrl-c":
                signal.raise_signal(signal.SIGINT)
                return None
            if action == "abort":
                raise Abort()
            return action

        out = io.StringIO()
        error = None
        try:
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.object(self.legacy, "_open_arm", open_arm))
                stack.enter_context(mock.patch.object(
                    self.legacy, "_read_raw_positions",
                    lambda mots, fid, timeout: [m.pos for _, m in mots]))
                stack.enter_context(
                    mock.patch.object(self.prep, "_console_line", line))
                stack.enter_context(
                    mock.patch("builtins.input", return_value=answer))
                stack.enter_context(redirect_stdout(out))
                self.prep.run_motors(
                    args, list(rest), [list(p) for p in points], lambda: cam)
        except Abort:
            pass
        except Exception as exc:  # noqa: BLE001 - surfaced to the test
            error = exc
        return out.getvalue(), error, opened


    # ---------- pure validation ----------

    def test_load_path_rejects_non_object_top_level(self):
        for text in ("[]", "5", '"x"', "null"):
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            bad = Path(directory.name) / "p.json"
            bad.write_text(text)
            with self.assertRaises(ValueError):
                self.prep.load_path(bad)

    def test_load_path_rejects_bad_content(self):
        with self.assertRaises(ValueError):
            self.prep.load_path(self.write_path(format="other"))
        with self.assertRaises(ValueError):
            self.prep.load_path(self.write_path(joints=["x"] * 6))
        with self.assertRaises(ValueError):
            self.prep.load_path(self.write_path(rest=[0.0] * 5))
        with self.assertRaises(ValueError):
            self.prep.load_path(self.write_path(points="nope"))
        with self.assertRaises(ValueError):  # a >20 deg jump between points
            self.prep.load_path(self.write_path(points=[P1, [1.5, 0.0, 1.0, 0.0, 0.0, 0.0]]))
        with self.assertRaises(ValueError):  # home disagrees with last point
            self.prep.load_path(self.write_path(home=list(P1)))
        with self.assertRaises(ValueError):  # home pose too close to rest
            self.prep.load_path(self.write_path(points=[list(REST)]))
        rest, points = self.prep.load_path(self.write_path())
        self.assertEqual(len(points), len(POINTS))

    def test_plan_route_gates_the_start_pose(self):
        near_rest = list(REST)
        near_rest[2] += math.radians(1)
        route, slow, join = self.prep.plan_route(near_rest, REST, POINTS)
        self.assertEqual((route[0], route[1]), (near_rest, REST))
        self.assertEqual(route[2:], POINTS)
        self.assertEqual((slow, join), (0, 0))
        at_home = list(HOME)
        at_home[0] += math.radians(1)
        route, slow, join = self.prep.plan_route(at_home, REST, POINTS)
        self.assertEqual((route, slow, join), ([at_home], 0, len(POINTS) - 1))
        with self.assertRaises(ValueError):
            self.prep.plan_route(MID_AIR, REST, POINTS)

    def test_plan_route_merges_near_and_anywhere(self):
        # Within 4 deg of taught point 3: merge onto the path there, no flag needed.
        near_mid = list(POINTS[2])
        near_mid[1] += math.radians(2)
        route, slow, join = self.prep.plan_route(near_mid, REST, POINTS)
        self.assertEqual((route[0], route[1:]), (near_mid, POINTS[2:]))
        self.assertEqual((slow, join), (0, 2))
        # Far from every point: rejected without the flag, allowed with it.
        far = list(MID_AIR)
        with self.assertRaises(ValueError) as ctx:
            self.prep.plan_route(far, REST, POINTS)
        self.assertIn('allow-any-start', str(ctx.exception))
        route, slow, join = self.prep.plan_route(far, REST, POINTS, allow_any_start=True)
        nearest = min(range(len(POINTS)), key=lambda i: self.prep.span(far, POINTS[i]))
        self.assertEqual((route[0], route[1:]), (far, POINTS[nearest:]))
        self.assertEqual((slow, join), (1, nearest))
        # Flag does not change rest/home plans.
        self.assertEqual(self.prep.plan_route(list(REST), REST, POINTS,
                                              allow_any_start=True)[1], 0)

    def test_policy_slows_the_unverified_entry_leg(self):
        # 10 deg legs: normal speed finishes leg 1 in ~5 s of travel, the
        # forced 1 deg/s entry needs ~15 s and must still be mid-leg.
        route = [[0.0] * 6, [math.radians(10)] * 6, [math.radians(20)] * 6]
        fast = self.policy(route)
        slow = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                     slow_legs=1)
        positions = [0.0] * 6
        cmd_fast = self.drive(fast, list(positions), 700, start=0.0)   # 2 s ramp + 5 s
        cmd_slow = self.drive(slow, list(positions), 700, start=0.0)
        self.assertGreaterEqual(cmd_fast.target[0], route[1][0] - 1e-9)
        self.assertLess(cmd_slow.target[0], route[1][0] - 1e-9)
        # After the entry leg the taught-path speed resumes.
        cmd_slow = self.drive(slow, list(cmd_slow.target), 1200, start=7.0)
        self.assertGreaterEqual(cmd_slow.target[0], route[1][0] - 1e-9)

    def test_camera_status_flags(self):
        proc = types.SimpleNamespace(poll=lambda: None)
        dead = types.SimpleNamespace(poll=lambda: 1)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        health = Path(directory.name) / "h.json"
        now = 1000.0
        good = {"updated": now, "global_frame": now, "rgb_depth_frame": now,
                "pairs": 40, "global_error": None}
        health.write_text(json.dumps(good))
        self.assertTrue(self.prep.camera_status(health, proc, now + 0.2).healthy)
        self.assertFalse(self.prep.camera_status(health, dead, now + 0.2).healthy)
        stale = dict(good, global_frame=now - 5)
        health.write_text(json.dumps(stale))
        self.assertFalse(self.prep.camera_status(health, proc, now).healthy)
        health.write_text(json.dumps(dict(good, pairs=3)))
        self.assertFalse(self.prep.camera_status(health, proc, now).healthy)
        health.write_text(json.dumps(dict(good, global_error="read failed")))
        self.assertFalse(self.prep.camera_status(health, proc, now).healthy)
        health.write_text(json.dumps(dict(good, stop_key="enter")))
        status = self.prep.camera_status(health, proc, now)
        self.assertTrue(status.healthy)
        self.assertEqual(status.stop_key, "enter")
        health.write_text("not json")
        self.assertFalse(self.prep.camera_status(health, proc, now).healthy)
        missing = Path(directory.name) / "missing.json"
        self.assertFalse(self.prep.camera_status(missing, proc, now).healthy)

    # ---------- Preparation policy ----------

    def policy(self, route, speed=math.radians(3), rng=math.radians(15)):
        return self.prep.Preparation(route, speed, rng, 0.0)

    def drive(self, p, positions, ticks, dt=0.01, start=0.0):
        cmd = None
        for k in range(ticks):
            cmd = p.step(start + (k + 1) * dt, positions)
            positions[:] = list(cmd.target)
        return cmd

    def test_policy_walks_every_taught_point_then_holds(self):
        route = [list(REST)] + [list(p) for p in POINTS]
        p = self.policy(route)
        positions = list(REST)
        seen = []
        t = 0.0
        for k in range(8000):
            t += 0.01
            cmd = p.step(t, positions)
            positions[:] = list(cmd.target)
            seen.append((list(cmd.target), cmd.phase))
            if cmd.phase == "hold":
                break
        self.assertEqual(p.phase, "hold")
        for point in route:  # every route point was a commanded target
            self.assertTrue(any(s == point for s, _ in seen), point)
        self.assertEqual(p.adjust, {"joint1"})  # default: only the base is pushable

    def test_policy_pause_freezes_at_measured_and_latches(self):
        route = [list(REST), list(P2), list(HOME)]
        p = self.policy(route)
        positions = list(REST)
        # finish the ramp so travel starts
        self.drive(p, positions, 250, start=0.0)
        self.assertEqual(p.phase, "travel")
        # the arm only reached partway: pause must hold there, not chase ahead
        frozen = list(positions)
        cmd = p.step(3.0, positions, stop=True)
        self.assertEqual(p.phase, "paused")
        self.assertEqual(cmd.target, frozen)
        for k in range(50):  # cameras fine, no stop: still latched
            cmd = p.step(3.05 + k * 0.01, positions, cameras_ok=True)
        self.assertEqual(p.phase, "paused")
        self.assertEqual(cmd.target, frozen)
        cmd = p.step(4.0, positions, stop=True)  # pressing Enter again changes nothing
        self.assertEqual(p.phase, "paused")

    def test_policy_pause_with_bad_feedback_keeps_target(self):
        route = [list(REST), list(P2)]
        p = self.policy(route)
        positions = list(REST)
        self.drive(p, positions, 250)
        old_target = list(p.target)
        cmd = p.step(3.0, [float("nan")] * 6, fault="无效关节反馈")
        self.assertEqual(p.phase, "paused")
        self.assertEqual(cmd.target, old_target)

    def to_hold(self, p, positions, gpos=None):
        """Drive a policy to the hold phase, then leave positions alone."""
        t = [0.0]
        for k in range(20000):
            t[0] += 0.01
            cmd = p.step(t[0], positions, gripper_pos=gpos)
            positions[:] = list(cmd.target)
            if cmd.phase == "hold":
                break
        self.assertEqual(p.phase, "hold")
        return t

    def test_policy_pushed_base_follows_and_freezes_at_measured(self):
        route = [list(REST), list(HOME)]
        p = self.policy(route)
        positions = list(REST)
        t = self.to_hold(p, positions)
        # a hand drags the base at ~10 deg/s; the target follows it
        for k in range(110):
            t[0] += 0.01
            positions[0] += math.radians(0.1)
            cmd = p.step(t[0], positions)
        self.assertGreater(p.target[0], HOME[0] + math.radians(4))
        cmd = p.step(t[0] + 0.01, positions, stop=True)
        self.assertEqual(p.phase, "paused")
        self.assertAlmostEqual(cmd.target[0], positions[0], places=9)
        for k in range(300):  # latched: no resume, stiffness climbs back to 1
            cmd = p.step(t[0] + 0.02 + k * 0.01, positions)
        self.assertAlmostEqual(cmd.target[0], positions[0], places=9)
        self.assertEqual(cmd.scale, 1.0)

    def test_policy_base_range_fault_pauses(self):
        route = [list(REST), list(HOME)]
        p = self.policy(route)
        positions = list(REST)
        t = self.to_hold(p, positions)
        positions[0] += math.radians(20)  # past the +-15 deg wall + 3 deg
        cmd = p.step(t[0] + 0.01, positions)
        self.assertEqual(p.phase, "paused")
        self.assertIn("超出保持范围", p.reason)
        self.assertAlmostEqual(cmd.target[0], positions[0], places=9)

    def test_policy_settle_timeout_pauses(self):
        route = [list(REST), list(HOME)]
        p = self.policy(route)
        positions = list(REST)
        t = 0.0
        for k in range(8000):
            t += 0.01
            cmd = p.step(t, positions)
            if cmd.phase == "settle":
                positions[:] = list(cmd.target)
                positions[2] += math.radians(1.5)  # stuck short, below the tracking trip
            else:
                positions[:] = list(cmd.target)
            if p.phase == "paused":
                break
        self.assertEqual(p.phase, "paused")
        self.assertIn("未稳定", p.reason)

    def test_policy_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            self.policy([])
        with self.assertRaises(ValueError):
            self.policy([list(REST)], speed=math.radians(5))
        with self.assertRaises(ValueError):
            self.policy([list(REST)], rng=math.radians(30))

    def test_parse_hand_adjust(self):
        parse = self.prep.parse_hand_adjust
        self.assertEqual(parse("base"), {"joint1"})
        self.assertEqual(parse("all"), set(self.prep.JOINTS))
        self.assertEqual(parse("j1,j4,j5"), {"joint1", "joint4", "joint5"})
        self.assertEqual(parse("joint2"), {"joint2"})
        with self.assertRaises(ValueError):
            parse("j7")
        with self.assertRaises(ValueError):
            parse("gripper")
        with self.assertRaises(ValueError):
            parse("foo")

    # ---------- hand-push hold policy ----------

    def test_policy_hold_target_ignores_constant_sag(self):
        """Regression: a steady gravity-droop error must never drag the target."""
        route = [list(REST), list(HOME)]
        p = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                  adjust=("joint2",))
        positions = list(REST)
        t = self.to_hold(p, positions)
        for k in range(200):  # settle so the hold load is learned
            t[0] += 0.01
            cmd = p.step(t[0], positions)
        # gravity pulls joint2 ~3 deg below target over 6 s — a real sag rate
        for k in range(600):
            t[0] += 0.01
            positions[1] -= math.radians(0.005)
            cmd = p.step(t[0], positions)
        self.assertAlmostEqual(p.target[1], HOME[1], places=9)
        for k in range(6000):  # 60 s of steady droop: still no drift
            t[0] += 0.01
            cmd = p.step(t[0], positions)
        self.assertEqual(p.phase, "hold")
        self.assertAlmostEqual(p.target[1], HOME[1], places=9)
        self.assertEqual(p.follow_dir[1], 0)
        self.assertGreater(p.bias[1], 3.0)  # the hold load was learned, not chased

    def test_policy_hold_fast_sag_onset_is_bounded(self):
        """A sag that develops fast looks like a push while it grows: the drift
        is bounded, then the target locks and the load is learned."""
        route = [list(REST), list(HOME)]
        p = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                  adjust=("joint4",))
        positions = list(REST)
        t = self.to_hold(p, positions)
        for k in range(100):
            t[0] += 0.01
            positions[3] -= math.radians(0.03)  # 3 deg of droop inside 1 s
            cmd = p.step(t[0], positions)
        for k in range(6000):  # then 60 s perfectly still
            t[0] += 0.01
            cmd = p.step(t[0], positions)
        self.assertEqual(p.phase, "hold")
        drift = abs(p.target[3] - HOME[3])
        self.assertLess(drift, math.radians(2.5))
        self.assertEqual(p.follow_dir[3], 0)  # locked after the onset

    def test_policy_hold_push_threshold_and_rate(self):
        route = [list(REST), list(HOME)]
        p = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                  adjust=("joint4",))
        positions = list(REST)
        t = self.to_hold(p, positions)
        # below the breakaway band (~0.9 deg error at joint4 gains): no motion
        for k in range(60):
            t[0] += 0.01
            positions[3] -= math.radians(0.01)
            cmd = p.step(t[0], positions)
        self.assertAlmostEqual(p.target[3], HOME[3], places=9)
        # a firm push: target follows, but no faster than the 10 deg/s cap
        start_target = p.target[3]
        start_t = t[0]
        for k in range(80):  # ~12 deg/s hand — faster than the cap
            t[0] += 0.01
            positions[3] -= math.radians(0.12)
            cmd = p.step(t[0], positions)
        self.assertEqual(p.phase, "hold")
        moved = start_target - p.target[3]
        elapsed = t[0] - start_t
        self.assertGreater(moved, math.radians(4))
        vmax = self.prep.HAND_VMAX_RAD_S["joint4"]
        self.assertLessEqual(moved / elapsed, vmax * 1.05)

    def test_policy_hold_release_stops_and_stays(self):
        route = [list(REST), list(HOME)]
        p = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                  adjust=("joint4",))
        positions = list(REST)
        t = self.to_hold(p, positions)
        for k in range(60):  # push joint4 down ~7 deg at ~8 deg/s
            t[0] += 0.01
            positions[3] -= math.radians(0.08)
            cmd = p.step(t[0], positions)
        self.assertEqual(p.follow_dir[3], 1)
        frozen_target = p.target[3]
        for k in range(20):  # let go: the arm recoils toward the frozen target
            t[0] += 0.01
            positions[3] += min((p.target[3] - positions[3]) * 0.4, math.radians(0.3))
            cmd = p.step(t[0], positions)
        self.assertEqual(p.follow_dir[3], 0)
        settled = p.target[3]
        self.assertLess(abs(settled - frozen_target), math.radians(1.0))
        for k in range(1000):  # then 10 s of no contact: no drift
            t[0] += 0.01
            cmd = p.step(t[0], positions)
        self.assertAlmostEqual(p.target[3], settled, delta=math.radians(0.5))
        self.assertEqual(p.phase, "hold")

    def test_policy_hold_paused_push_stalls_then_freezes(self):
        # Pushed hard against the wall and held there: the target clamps so
        # the error cannot change — the stall timer must release the follow
        # instead of letting residual push walk the target forever.
        route = [list(REST), list(HOME)]
        p = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                  adjust=("joint4",))
        positions = list(REST)
        t = self.to_hold(p, positions)
        wall = HOME[3] - self.prep.HAND_RANGE_RAD
        for k in range(300):  # push joint4 down onto the wall
            t[0] += 0.01
            positions[3] -= math.radians(0.1)
            p.step(t[0], positions)
            if positions[3] < wall - math.radians(2.0):
                break
        positions[3] = wall - math.radians(2.0)  # held 2 deg past the wall (< escape)
        self.assertEqual(p.follow_dir[3], 1)
        released_t = None
        for k in range(60):
            t[0] += 0.01
            p.step(t[0], positions)
            if p.follow_dir[3] == 0 and released_t is None:
                released_t = k * 0.01
        self.assertIsNotNone(released_t)
        self.assertLess(released_t, self.prep.HAND_STALL_S + 0.35)
        self.assertEqual(p.phase, "hold")
        self.assertAlmostEqual(p.target[3], wall, delta=math.radians(0.01))

    def test_policy_hold_wall_then_measured_escape_latches(self):
        route = [list(REST), list(HOME)]
        p = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                  adjust=("joint4",))
        positions = list(REST)
        t = self.to_hold(p, positions)
        wall = HOME[3] - self.prep.HAND_RANGE_RAD
        held_target = None
        for k in range(400):  # keep pushing past the soft wall
            t[0] += 0.01
            positions[3] -= math.radians(0.08)
            cmd = p.step(t[0], positions)
            if p.phase == "paused":
                break
            held_target = p.target[3]
        self.assertEqual(p.phase, "paused")
        self.assertAlmostEqual(held_target, wall, delta=math.radians(0.1))
        self.assertIn("超出保持范围", p.reason)
        self.assertLess(positions[3], wall - self.prep.HAND_OVER_RAD)
        self.assertAlmostEqual(p.target[3], positions[3], places=9)  # froze at measured

    def test_policy_hold_fall_speed_latches_at_measured(self):
        route = [list(REST), list(HOME)]
        p = self.policy(route)
        positions = list(REST)
        t = self.to_hold(p, positions)
        for k in range(10):  # settle a few ticks so speed has a baseline
            t[0] += 0.01
            p.step(t[0], positions)
        positions[0] += math.radians(10)  # a reading this fast is a fall/jump
        cmd = p.step(t[0] + 0.01, positions)
        self.assertEqual(p.phase, "paused")
        self.assertIn("过快", p.reason)
        self.assertAlmostEqual(cmd.target[0], positions[0], places=9)

    def test_policy_hold_stop_mid_push_freezes_at_measured(self):
        route = [list(REST), list(HOME)]
        p = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                  adjust=("joint4",))
        positions = list(REST)
        t = self.to_hold(p, positions)
        for k in range(40):
            t[0] += 0.01
            positions[3] -= math.radians(0.08)
            cmd = p.step(t[0], positions)
        self.assertNotAlmostEqual(p.target[3], HOME[3], places=2)
        cmd = p.step(t[0] + 0.01, positions, stop=True)
        self.assertEqual(p.phase, "paused")
        self.assertAlmostEqual(cmd.target[3], positions[3], places=9)
        for k in range(100):  # stays frozen at the released pose
            cmd = p.step(t[0] + 0.02 + k * 0.01, positions)
        self.assertAlmostEqual(cmd.target[3], positions[3], places=9)

    def test_policy_rigid_joint_still_trips_at_two_deg(self):
        route = [list(REST), list(HOME)]
        p = self.policy(route)  # default base: only joint1 is pushable
        positions = list(REST)
        t = self.to_hold(p, positions)
        for k in range(40):  # force a non-adjustable joint past the 2 deg trip
            t[0] += 0.01
            positions[1] += math.radians(0.1)
            cmd = p.step(t[0], positions)
            if p.phase == "paused":
                break
        self.assertEqual(p.phase, "paused")
        self.assertIn("跟踪误差", p.reason)

    def test_policy_gripper_follows_and_faults_alone(self):
        route = [list(REST), list(HOME)]
        p = self.prep.Preparation(route, math.radians(3), math.radians(15), 0.0,
                                  gripper=True)
        positions = list(REST)
        gpos = 0.5
        t = self.to_hold(p, positions, gpos=gpos)
        self.assertAlmostEqual(p.gtarget, gpos, places=9)
        for k in range(80):  # hand opens it at ~11 deg/s; the target follows
            t[0] += 0.01
            gpos += math.radians(0.2)
            cmd = p.step(t[0], positions, gripper_pos=gpos)
        self.assertGreater(p.gtarget, 0.5 + math.radians(6))
        self.assertEqual(p.phase, "hold")
        # keep opening at ~15 deg/s; the target clamps at the open bound
        while gpos < math.radians(131):
            t[0] += 0.01
            gpos += math.radians(0.15)
            cmd = p.step(t[0], positions, gripper_pos=gpos)
        for k in range(30):
            t[0] += 0.01
            cmd = p.step(t[0], positions, gripper_pos=gpos)
        self.assertLessEqual(p.gtarget, self.prep.GRIPPER_OPEN_RAD + 1e-9)
        self.assertFalse(cmd.gripper_fault)  # still inside measured +3 deg
        gpos = math.radians(200)  # shoved past the open bound: gripper drops out
        cmd = p.step(t[0] + 0.01, positions, gripper_pos=gpos)
        self.assertTrue(cmd.gripper_fault)
        self.assertEqual(p.phase, "hold")  # the arm keeps holding

    # ---------- feedback helpers ----------

    def snap(self, pos=0.0, seq=1, age=0.0, status=0, t_mos=30.0):
        return types.SimpleNamespace(
            state=types.SimpleNamespace(pos=pos, status_code=status, t_mos=t_mos, vel=0.0),
            feedback_sequence=seq, feedback_age_s=age)

    def test_read_feedback_reports_each_problem(self):
        now = 10.0

        def run(snap=None):
            motor = types.SimpleNamespace(get_state_snapshot=lambda: snap)
            seen, received, positions = [0], [now - 0.02], [0.0]
            if snap is not None:
                snap.feedback_sequence = 2  # a new frame arrived since `seen`
            else:
                received[0] = now - 1.0     # nothing heard for a while
            return self.prep.read_feedback(
                [("joint2", motor)], seen, received, positions, now)

        self.assertIn("超时", run(self.snap(age=5.0)))
        self.assertIn("没有新反馈", run(None))
        self.assertIn("故障", run(self.snap(status=8)))
        self.assertIn("温度", run(self.snap(t_mos=80.0)))
        self.assertIn("角度无效", run(self.snap(pos=float("nan"))))
        self.assertIn("过快", run(self.snap(pos=0.5)))
        self.assertEqual(run(self.snap(pos=0.001)), "")

    def test_precheck_feedback_rejects_unhealthy_motors(self):
        motors = [("joint1", m) for m in self.arm([], positions=REST)]
        ok = self.prep.precheck_feedback(motors, list(REST))
        self.assertEqual(len(ok), 6)
        motors[3][1].status = 4
        with self.assertRaises(RuntimeError):
            self.prep.precheck_feedback(motors, list(REST))
        motors[3][1].status = 0
        motors[3][1].feedback = None
        motors[2][1].stall = True
        motors[2][1].stalled_seq = 0
        with self.assertRaises(RuntimeError):
            self.prep.precheck_feedback(motors, list(REST))

    # ---------- CLI gates ----------

    def call_main(self, arguments):
        with (
            mock.patch.object(sys, "argv", [str(PREP_SCRIPT), *arguments]),
            redirect_stdout(io.StringIO()) as out,
        ):
            return self.prep.main(), out.getvalue()

    def test_offline_plan_never_touches_hardware(self):
        path = self.write_path()
        self.patches.enter_context(mock.patch.object(
            self.prep.subprocess, "run",
            mock.Mock(side_effect=AssertionError("subprocess used"))))
        self.patches.enter_context(mock.patch.object(
            self.prep.subprocess, "Popen",
            mock.Mock(side_effect=AssertionError("camera spawned"))))
        code, out = self.call_main(["--path", str(path)])
        self.assertEqual(code, 0)
        self.assertIn("离线预览", out)
        self.sdk.Controller.assert_not_called()

    def test_motion_flags_and_tty_gate(self):
        path = self.write_path()
        with mock.patch.object(sys, "stdin", mock.Mock(isatty=lambda: False)):
            with self.assertRaises(SystemExit):
                self.call_main(["--path", str(path), "--allow-motion"])
            with self.assertRaises(SystemExit):
                self.call_main(["--path", str(path), "--allow-motion", "--supported"])
        self.sdk.Controller.assert_not_called()

    def test_bad_speed_and_range_rejected_before_anything(self):
        path = self.write_path()
        for args in (["--speed", "0"], ["--speed", "9"], ["--base-range", "40"]):
            with self.assertRaises(SystemExit):
                self.call_main(["--path", str(path), *args])
        self.sdk.Controller.assert_not_called()

    # ---------- run_motors flow ----------

    def test_full_flow_holds_frees_base_and_releases_supported(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"released": False, "wait": 0}

        def script():
            if state["released"]:
                return None
            if self.in_hold():
                state["wait"] += 1
                if state["wait"] > 30:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, opened = self.run_prepare(motors, script)
        self.assertIsNone(err)
        self.assertEqual([j[2] for j in opened["joints"]], list(self.prep.JOINTS))
        for motor in motors:  # MIT confirmed, then enabled, then faded, then off
            mine = [e for e in events if e[1] == motor.name]
            kinds = [e[0] for e in mine]
            self.assertLess(kinds.index("mode"), kinds.index("enable"))
            self.assertEqual(kinds[-1], "disable")
            powered = [e for e in mine if e[0] == "mit" and e[5]]
            self.assertEqual(powered[0][3], 0.0)   # precheck is all-zero
            self.assertEqual(powered[-1][3], 0.0)  # fade ends at zero gain
            self.assertAlmostEqual(mine[-1][2], HOME[int(motor.name[-1]) - 1],
                                   delta=math.radians(2))
        route = [REST, REST] + POINTS
        for point in route:  # every taught point commanded exactly
            for i, name in enumerate(self.prep.JOINTS):
                targets = jtargets(events, name)
                self.assertTrue(any(abs(t - point[i]) < 1e-9 for t in targets),
                                (name, point[i]))
        self.assertIn("已失能", out)
        self.assertNotIn("gripper", [m.name for m in motors])

    def test_enter_latches_pause_then_release_disables_at_frozen_pose(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"entered": False, "again": 0, "released": False}

        def script():
            j3 = [e[2] for e in events if e[0] == "mit" and e[1] == "joint3"]
            if not state["entered"] and j3 and j3[-1] > REST[2] + math.radians(3):
                state["entered"] = True
                return "\n"
            if state["entered"]:
                state["again"] += 1
                if state["again"] == 60:
                    return "\n"          # a second Enter must NOT resume
                if state["again"] > 120 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)
        self.assertIn("已锁存停止", out)
        self.assertNotIn("到位并保持", out)  # paused before arriving
        j3 = jtargets(events, "joint3")
        frozen = j3[-60:]
        self.assertAlmostEqual(max(frozen), min(frozen), places=9)
        disable = [e for e in events if e[0] == "disable"]
        self.assertEqual(len(disable), 6)
        self.assertAlmostEqual(motors[2].pos, frozen[-1], delta=math.radians(1))

    def test_ctrl_c_is_the_same_latched_stop(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"stopped": False, "wait": 0, "released": False}

        def script():
            j3 = [e[2] for e in events if e[0] == "mit" and e[1] == "joint3"]
            if not state["stopped"] and j3 and j3[-1] > REST[2] + math.radians(3):
                state["stopped"] = True
                return "ctrl-c"
            if state["stopped"]:
                state["wait"] += 1
                if state["wait"] > 80 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)
        self.assertIn("已锁存停止", out)
        self.assertEqual(len([e for e in events if e[0] == "disable"]), 6)

    def test_camera_window_stop_key_latches_the_same_pause(self):
        self.fast()
        events = []
        motors = self.arm(events)
        cam = types.SimpleNamespace(healthy=True, stop_key=None)
        state = {"flagged": False, "wait": 0, "released": False}

        def script():
            j3 = [e[2] for e in events if e[0] == "mit" and e[1] == "joint3"]
            if not state["flagged"] and j3 and j3[-1] > REST[2] + math.radians(2):
                cam.stop_key = "enter"
                state["flagged"] = True
            if state["flagged"]:
                state["wait"] += 1
                if state["wait"] > 60 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script, cam=cam)
        self.assertIsNone(err)
        self.assertIn("已锁存停止", out)
        self.assertIn("相机窗口", out)

    def test_camera_loss_pauses_and_recovery_does_not_resume(self):
        self.fast()
        events = []
        motors = self.arm(events)
        cam = types.SimpleNamespace(healthy=True, stop_key=None)
        state = {"dropped": False, "wait": 0, "released": False}

        def script():
            j3 = [e[2] for e in events if e[0] == "mit" and e[1] == "joint3"]
            if not state["dropped"] and j3 and j3[-1] > REST[2] + math.radians(2):
                cam.healthy = False
                state["dropped"] = True
            if state["dropped"]:
                state["wait"] += 1
                if state["wait"] == 40:
                    cam.healthy = True     # recovery must not resume motion
                if state["wait"] > 100 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script, cam=cam)
        self.assertIsNone(err)
        self.assertIn("已锁存停止", out)
        j3 = jtargets(events, "joint3")
        self.assertAlmostEqual(max(j3[-60:]), min(j3[-60:]), places=9)

    def test_console_eof_latches_stop_and_abnormal_exit_never_disables(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"eof": False, "wait": 0}

        def script():
            if not state["eof"]:
                state["eof"] = True
                return ""                 # terminal went away mid-run
            state["wait"] += 1
            return "abort" if state["wait"] > 60 else None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)  # Abort is how the test escapes the latched hold
        self.assertIn("终端输入结束", out)
        self.assertIn("已锁存停止", out)
        self.assertNotIn("到位并保持", out)
        self.assertFalse([e for e in events if e[0] == "disable"])

    def test_stalled_feedback_pauses_without_chasing(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"stalled": False, "wait": 0, "released": False}

        def script():
            if not state["stalled"] and self.in_hold():
                motors[3].stalled_seq = motors[3].seq
                motors[3].stall = True
                state["stalled"] = True
            if state["stalled"]:
                state["wait"] += 1
                if state["wait"] > 80 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)
        self.assertIn("已锁存停止", out)

    def test_temperature_fault_pauses(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"hot": False, "wait": 0, "released": False}

        def script():
            if not state["hot"] and jtargets(events, "joint3"):
                motors[2].t_mos = 80.0
                state["hot"] = True
            if state["hot"]:
                state["wait"] += 1
                if state["wait"] > 60 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)
        self.assertIn("已锁存停止", out)
        self.assertIn("温度", out)

    def test_send_failure_latches_pause(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"failed": False, "wait": 0, "released": False}

        def script():
            if not state["failed"] and jtargets(events, "joint3"):
                motors[4].send_fails = "CAN write failed"
                state["failed"] = True
            if state["failed"]:
                state["wait"] += 1
                if state["wait"] > 60 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)
        self.assertIn("已锁存停止", out)

    def test_stop_during_ramp_never_enters_travel(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"ticks": 0, "released": False}

        def script():
            state["ticks"] += 1
            if state["ticks"] == 3:
                return "\n"               # stop while stiffness is still ramping
            if state["ticks"] > 100 and not state["released"]:
                state["released"] = True
                return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)
        self.assertIn("已锁存停止", out)
        self.assertNotIn("travel", out)
        self.assertAlmostEqual(motors[2].pos, REST[2], delta=math.radians(1))

    def test_hand_turned_base_relocks_where_it_was_left(self):
        self.fast()
        events = []
        motors = self.arm(events)
        moved = REST[0] + math.radians(10)
        state = {"turned": False, "entered": False, "wait": 0, "released": False}

        def script():
            if self.in_hold() and not state["turned"]:
                motors[0].held = True  # a turning hand physically holds the joint
                state["turned"] = True
            if state["turned"] and not state["entered"]:
                if motors[0].pos < moved:
                    motors[0].pos += math.radians(0.006)  # ~12 deg/s hand push
                    return None
                state["propagate"] = state.get("propagate", 0) + 1
                if state["propagate"] > 10:
                    state["entered"] = True
                    return "\n"
            if state["entered"]:
                state["wait"] += 1
                if state["wait"] > 80 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)
        j1 = jtargets(events, "joint1")
        # after the stop the base holds the measured angle, not the taught one
        self.assertAlmostEqual(j1[-1], moved, delta=math.radians(1))
        self.assertGreater(max(jkps(events, "joint1")[-120:]), 40.0)  # relocked pre-fade
        disable = [e for e in events if e[0] == "disable" and e[1] == "joint1"]
        self.assertAlmostEqual(disable[0][2], moved, delta=math.radians(1))

    def test_partial_enable_failure_disables_everything_attempted(self):
        self.fast()
        events = []
        motors = self.arm(events, joint4={"enable_fails": "no ack"})
        out, err, _ = self.run_prepare(motors, lambda: None)
        self.assertIsInstance(err, RuntimeError)
        enables = [e for e in events if e[0] == "enable"]
        disables = [e for e in events if e[0] == "disable"]
        self.assertEqual(len(enables), 3)
        self.assertEqual(len(disables), 4)  # all attempted joints switched off

    def test_precheck_fault_disables_at_rest(self):
        self.fast()
        events = []
        motors = self.arm(events, joint2={"status": 4})
        out, err, _ = self.run_prepare(motors, lambda: None)
        self.assertIsInstance(err, RuntimeError)
        self.assertIn("状态", str(err))
        self.assertEqual(len([e for e in events if e[0] == "disable"]), 6)
        self.assertAlmostEqual(motors[1].pos, REST[1], delta=math.radians(1))

    def test_camera_gate_refuses_before_modes(self):
        self.fast()
        events = []
        motors = self.arm(events)
        cam = types.SimpleNamespace(healthy=False, stop_key=None)
        out, err, _ = self.run_prepare(motors, lambda: None, cam=cam)
        self.assertIsInstance(err, RuntimeError)
        self.assertFalse([e for e in events if e[0] in ("mode", "enable", "mit")])

    def test_wrong_answer_enables_nothing(self):
        self.fast()
        events = []
        motors = self.arm(events)
        out, err, _ = self.run_prepare(motors, lambda: None, answer="no")
        self.assertIsNone(err)
        self.assertIn("已取消", out)
        self.assertFalse(events)

    def test_mid_air_start_refuses_before_enabling(self):
        self.fast()
        events = []
        motors = self.arm(events, positions=MID_AIR)
        out, err, _ = self.run_prepare(motors, lambda: None)
        self.assertIsInstance(err, ValueError)
        self.assertFalse([e for e in events if e[0] in ("mode", "enable")])

    def test_already_at_home_holds_and_releases_base(self):
        self.fast()
        events = []
        motors = self.arm(events, positions=HOME)
        state = {"released": False, "wait": 0}

        def script():
            if state["released"]:
                return None
            if self.in_hold():
                state["wait"] += 1
                if state["wait"] > 20:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script, rest=REST, points=POINTS)
        self.assertIsNone(err)
        self.assertNotIn("travel", out)
        for i, motor in enumerate(motors):
            self.assertAlmostEqual(motor.pos, HOME[i], delta=math.radians(2))

    def test_hand_adjust_base_swaps_only_base_damping(self):
        self.fast()
        events = []
        motors = self.arm(events)
        state = {"released": False, "wait": 0}

        def script():
            if state["released"]:
                return None
            if self.in_hold():
                state["wait"] += 1
                if state["wait"] == 15:  # snapshot damping while holding
                    for name in ("joint1", "joint4"):
                        ks = [e[4] for e in events
                              if e[0] == "mit" and e[1] == name]
                        state[name] = ks[-1]
                if state["wait"] > 20:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script)
        self.assertIsNone(err)
        # During hold the pushable base gets the teach-hold kd; rigid joints
        # keep the yaml MIT damping.
        self.assertAlmostEqual(state["joint1"], self.prep.HAND_KD["joint1"], places=6)
        self.assertAlmostEqual(state["joint4"], 5.0, places=6)

    def test_gripper_enabled_at_measured_pose_and_faults_alone(self):
        self.fast()
        events = []
        motors = self.arm(events)
        gripper = FakeArmMotor("gripper", 0.5, events)
        state = {"stalled": False, "wait": 0, "released": False}

        def script():
            if self.in_hold() and not state["stalled"]:
                gripper.stalled_seq = gripper.seq
                gripper.stall = True
                state["stalled"] = True
            if state["stalled"]:
                state["wait"] += 1
                if state["wait"] > 80 and not state["released"]:
                    state["released"] = True
                    return "RELEASE_SUPPORTED\n"
            return None

        out, err, _ = self.run_prepare(motors, script,
                                       hand_gripper=True, gripper=gripper)
        self.assertIsNone(err)
        self.assertIn(("enable", "gripper"), events)
        powered = [e for e in events
                   if e[0] == "mit" and e[1] == "gripper" and e[5]]
        self.assertTrue(powered)
        self.assertAlmostEqual(powered[0][2], 0.5, delta=math.radians(0.5))
        self.assertIn("夹爪失能", out)
        self.assertNotIn("已锁存停止", out)  # the gripper fault did not latch the arm
        disables = [e[1] for e in events if e[0] == "disable"]
        self.assertIn("gripper", disables)
        self.assertEqual(set(disables), set(self.prep.JOINTS) | {"gripper"})


if __name__ == "__main__":
    unittest.main()
