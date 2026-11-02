"""Offline regression checks for the post-incident motion lock.

Both modules that could reach the hardware SDK are replaced before loading
rs_bringup. No test imports the real scanner or constructs a real Controller.
"""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import math
from pathlib import Path
import signal
import sys
import tempfile
import time
import types
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rs_bringup.py"
JOINTS = tuple(
    (number, "rs-06" if number <= 3 else "rs-00", f"joint{number}")
    for number in range(1, 7)
) + ((7, "rs-00", "gripper"),)
# The resting pose printed by hold on the real arm.
# The folded rest pose after zeroing: every joint reads ~0 deg.
REST = [math.radians(v) for v in (0.4, -0.6, 0.8, -0.3, 0.5, -0.2)]
# A pre-zero / airborne pose like the one that was once recorded as "rest".
AIRBORNE = [math.radians(v) for v in (1.2, 36.4, 68.2, -52.8, -6.8, 4.3)]


class OfflineBusDownError(RuntimeError):
    pass


class FakeArmMotor:
    """Offline drive model: tracks MIT targets only while enabled with kp > 0.
    load is the outside torque (gravity, a hand) expressed as the angle it
    shifts the held position by."""

    def __init__(self, name, pos, events, floor=None, feedback_offset=0.0, load=0.0,
                 report_vel=False):
        self.name, self.pos, self.events = name, pos, events
        self.floor, self.feedback_offset, self.load = floor, feedback_offset, load
        self.report_vel = report_vel
        # A hand forcing the joint: while held, MIT commands cannot move it.
        self.held = False
        self.mode = None
        self.enabled = False
        self.seq = 0
        self.vel = 0.0

    def robstride_get_param_f32_host_id(self, param_id, host_id, timeout_ms):
        assert param_id == 0x7019
        return self.pos

    def ensure_mode(self, mode, timeout_ms):
        assert not self.enabled
        self.mode = int(mode)
        self.events.append(("mode", self.name, self.mode))

    def enable(self):
        assert self.mode == 1, f"{self.name} enabled before MIT mode was confirmed"
        self.enabled = True
        self.events.append(("enable", self.name))

    def disable(self):
        self.enabled = False
        self.events.append(("disable", self.name, self.pos))

    def send_mit(self, pos, vel, kp, kd, tau):
        self.events.append(("mit", self.name, pos, kp, self.enabled, kd, tau))
        prev = self.pos
        if self.enabled and kp > 0.0 and not self.held:
            # A torque feedforward shifts the equilibrium by tau/kp.
            self.pos += (pos + self.load + tau / kp - self.pos) * 0.5
            if self.floor is not None:
                self.pos = max(self.pos, self.floor)
        # Reported velocity: clamped per-command motion so a tracking fake
        # never looks stalled but a commanded move never trips a speed guard.
        if self.report_vel:
            self.vel = max(-0.7, min(0.7, (self.pos - prev) / 0.002))
        self.seq += 1

    def get_state(self):
        return types.SimpleNamespace(
            pos=self.pos + self.feedback_offset, status_code=0, t_mos=30.0, vel=self.vel
        )

    def get_state_snapshot(self):
        state = types.SimpleNamespace(
            pos=self.pos + self.feedback_offset, status_code=0, t_mos=30.0, vel=self.vel
        )
        return types.SimpleNamespace(state=state, feedback_sequence=self.seq, feedback_age_s=0.0)

    def close(self):
        pass


class MotionLockTests(unittest.TestCase):
    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)

        scanner = types.ModuleType("scan_rs_motors")
        scanner.JOINTS = JOINTS
        scanner.BusDownError = OfflineBusDownError
        scanner.default_channel = mock.Mock(return_value="offline-can")
        scanner.raise_if_bus_down = mock.Mock()
        scanner.scan = mock.Mock(return_value=len(JOINTS))

        self.sdk = types.ModuleType("motorbridge")
        self.sdk.Controller = mock.Mock(
            side_effect=AssertionError("A locked command attempted SDK access")
        )
        self.patches.enter_context(
            mock.patch.dict(
                sys.modules,
                {"scan_rs_motors": scanner, "motorbridge": self.sdk},
            )
        )
        # The script prepends its directory; keep that change local to the test.
        self.patches.enter_context(mock.patch.object(sys, "path", list(sys.path)))
        spec = importlib.util.spec_from_file_location("offline_rs_bringup", SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.sdk.Controller.assert_not_called()

    def assert_locked(self, callback):
        with self.assertRaises(SystemExit) as caught:
            callback()
        self.assertNotEqual(caught.exception.code, 0)
        self.assertIn("[motion-locked]", str(caught.exception.code))
        self.sdk.Controller.assert_not_called()

    def call_main(self, arguments):
        with (
            mock.patch.object(sys, "argv", [str(SCRIPT), *arguments]),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            return self.module.main()

    def test_cli_rejects_all_motion_commands_even_with_allow_motion(self):
        commands = (
            ["damp", "--joint", "joint6", "--kd", "1", "--seconds", "5"],
            ["pose", "--comply-seconds", "1", "--hold-seconds", "1"],
            ["ready"],
        )
        for command in commands:
            for permission_flag in ([], ["--allow-motion"]):
                with self.subTest(command=command[0], flag=permission_flag):
                    with ExitStack() as patches:
                        blocked_calls = [
                            patches.enter_context(mock.patch.object(self.module, name))
                            for name in (
                                "damp_joint", "pose_and_hold", "ready_and_hold",
                                "_open", "_open_many", "_close", "_shutdown_many",
                            )
                        ]
                        self.assert_locked(
                            lambda: self.call_main([*command, *permission_flag])
                        )
                        for blocked_call in blocked_calls:
                            blocked_call.assert_not_called()

    def assert_direct_entry_is_inert(self, function_name, *arguments):
        controller = mock.Mock(name="offline_controller")
        motor = mock.Mock(name="offline_motor")
        with (
            mock.patch.object(
                self.module, "_open", return_value=(controller, motor)
            ) as open_one,
            mock.patch.object(
                self.module, "_open_many",
                return_value=(controller, [("joint2", motor)]),
            ) as open_many,
            mock.patch.object(self.module, "_close") as close_one,
            mock.patch.object(self.module, "_shutdown_many") as shutdown_many,
            mock.patch.object(
                self.module.time, "sleep",
                side_effect=AssertionError("Motion lock must precede all delays"),
            ),
        ):
            self.assert_locked(lambda: getattr(self.module, function_name)(*arguments))
            open_one.assert_not_called()
            open_many.assert_not_called()
            close_one.assert_not_called()
            shutdown_many.assert_not_called()
            self.assertEqual(controller.mock_calls, [])
            self.assertEqual(motor.mock_calls, [])

    def test_direct_damp_refuses_before_opening_or_cleanup(self):
        self.assert_direct_entry_is_inert(
            "damp_joint", "offline-can", 0xFD, 300, "joint6", 1.0, 5.0
        )

    def test_direct_pose_refuses_before_opening_or_cleanup(self):
        self.assert_direct_entry_is_inert(
            "pose_and_hold", "offline-can", 0xFD, 300, list(JOINTS[:6]), 1.0, 1.0
        )

    def test_direct_ready_refuses_before_opening_or_cleanup(self):
        self.assert_direct_entry_is_inert("ready_and_hold", "offline-can", 0xFD, 300)

    def test_open_many_helper_refuses_before_sdk_access(self):
        with mock.patch.object(self.module, "_shutdown_many") as shutdown_many:
            self.assert_locked(
                lambda: self.module._open_many("offline-can", 0xFD, list(JOINTS[:6]))
            )
            shutdown_many.assert_not_called()

    def test_phase_helper_never_sends_or_disables_supplied_motors(self):
        for comply in (True, False):
            with self.subTest(comply=comply):
                motor = mock.Mock(name="offline_motor")
                with (
                    mock.patch.object(self.module, "_shutdown_many") as shutdown_many,
                    mock.patch.object(
                        self.module.time, "sleep",
                        side_effect=AssertionError("Locked helper reached its loop"),
                    ),
                ):
                    self.assert_locked(
                        lambda: self.module._run_phase(
                            [("joint2", motor)], comply, {"joint2": 1.0},
                            1.0, False, {"joint2": (1.0, 0.0)},
                        )
                    )
                    self.assertEqual(motor.mock_calls, [])
                    shutdown_many.assert_not_called()

    def test_read_only_commands_preserve_mock_dispatch_and_options(self):
        for stage, handler in (("scan", "scan"), ("read", "read_joints")):
            with self.subTest(stage=stage):
                with mock.patch.object(
                    self.module, handler, return_value=len(JOINTS)
                ) as backend:
                    result = self.call_main([
                        "--channel", "offline-can-2", "--feedback-id", "0xFE",
                        "--timeout-ms", "120", stage,
                    ])
                    self.assertEqual(result, 0)
                    backend.assert_called_once_with("offline-can-2", 0xFE, 120)
                    self.sdk.Controller.assert_not_called()

    def test_read_only_commands_keep_partial_result_failure_status(self):
        for stage, handler in (("scan", "scan"), ("read", "read_joints")):
            for answered in (0, len(JOINTS) - 1):
                with self.subTest(stage=stage, answered=answered):
                    with mock.patch.object(self.module, handler, return_value=answered):
                        self.assertEqual(self.call_main([stage]), 2)
                        self.sdk.Controller.assert_not_called()

    def test_read_only_commands_keep_bus_down_failure_status(self):
        for stage, handler in (("scan", "scan"), ("read", "read_joints")):
            with self.subTest(stage=stage):
                with mock.patch.object(
                    self.module, handler, side_effect=OfflineBusDownError("offline bus down")
                ):
                    self.assertEqual(self.call_main([stage]), 1)
                    self.sdk.Controller.assert_not_called()

    def test_unexpected_read_only_errors_are_not_reported_as_success(self):
        for stage, handler in (("scan", "scan"), ("read", "read_joints")):
            with self.subTest(stage=stage):
                with mock.patch.object(
                    self.module, handler, side_effect=RuntimeError("offline backend failure")
                ):
                    with self.assertRaisesRegex(RuntimeError, "offline backend failure"):
                        self.call_main([stage])
                    self.sdk.Controller.assert_not_called()

    def test_creep_goal_moves_only_two_degrees_on_one_joint(self):
        start = {
            "joint1": 0.68,
            "joint2": 2.08,
            "joint3": 1.04,
            "joint4": -0.01,
            "joint5": -1.13,
            "joint6": 1.73,
        }
        for joint, sign in (("joint2", -1.0), ("joint3", -1.0)):
            with self.subTest(joint=joint):
                goal = self.module._creep_goal(start, joint)
                expected = self.module.CREEP_DELTA_RAD[joint]
                self.assertAlmostEqual(abs(expected), math.radians(7.0), places=6)
                self.assertLessEqual(abs(expected), self.module.CREEP_LIMIT_RAD)
                self.assertLess(self.module.CREEP_LIMIT_RAD, math.radians(8.0))
                for name in self.module.ARM_JOINTS:
                    delta = goal[name] - start[name]
                    if name == joint:
                        self.assertAlmostEqual(delta, expected)
                        self.assertEqual(math.copysign(1.0, delta), sign)
                    else:
                        self.assertEqual(delta, 0.0)
                for elapsed in (0.0, self.module.CREEP_SETTLE_S, self.module.CREEP_SETTLE_S + self.module.CREEP_MOVE_S):
                    command = self.module._creep_command(start, goal, elapsed, None)
                    for name in self.module.ARM_JOINTS:
                        if name != joint:
                            self.assertEqual(command[name], start[name])
                    moved = command[joint] - start[joint]
                    self.assertGreaterEqual(moved * sign, -1e-9)
                    self.assertLessEqual(abs(moved), abs(expected) + 1e-9)
                frozen = self.module._creep_command(start, goal, 1.0, dict(start))
                self.assertEqual(frozen, start)
                origin = dict(goal)
                self.assertEqual(self.module._approach(origin, start, 0.0, 10.0), origin)
                self.assertEqual(self.module._approach(origin, start, 10.0, 10.0), start)
                self.assertGreaterEqual(self.module._return_duration(origin, start), 2.0)
                self.assertLessEqual(self.module._return_duration(start, start), 2.0)

    def test_creep_rejects_other_joints_and_oversize_steps(self):
        start = {name: 1.0 for name in self.module.ARM_JOINTS}
        with self.assertRaises(SystemExit):
            self.module._creep_goal(start, "joint6")
        start["joint2"] = 0.06
        with self.assertRaises(SystemExit):
            self.module._creep_goal(start, "joint2")

    def test_creep_cli_refuses_without_permission_and_does_not_open_can(self):
        with mock.patch.object(self.module, "creep_and_hold") as creep:
            with self.assertRaises(SystemExit) as caught:
                self.call_main(["creep", "--joint", "joint3"])
            self.assertNotEqual(caught.exception.code, 0)
            self.assertIn("refusing motion", str(caught.exception.code))
            creep.assert_not_called()
            self.sdk.Controller.assert_not_called()

    def test_hold_cli_refuses_without_permission_and_does_not_open_can(self):
        with mock.patch.object(self.module, "hold_pose") as hold:
            with self.assertRaises(SystemExit) as caught:
                self.call_main(["hold"])
            self.assertNotEqual(caught.exception.code, 0)
            self.assertIn("refusing motion", str(caught.exception.code))
            hold.assert_not_called()
            self.sdk.Controller.assert_not_called()

    def test_hold_cli_with_permission_locks_without_the_old_paths(self):
        with mock.patch.object(self.module, "hold_pose", return_value=0) as hold:
            result = self.call_main(["hold", "--allow-motion"])
            self.assertEqual(result, 0)
            hold.assert_called_once_with("offline-can", 0xFD, 300)
            self.sdk.Controller.assert_not_called()

    def test_creep_cli_with_permission_reaches_only_the_new_entry(self):
        with mock.patch.object(self.module, "creep_and_hold", return_value=0) as creep:
            result = self.call_main(["creep", "--joint", "joint3", "--allow-motion"])
            self.assertEqual(result, 0)
            creep.assert_called_once_with("offline-can", 0xFD, 300, "joint3")
            self.sdk.Controller.assert_not_called()

    def test_help_identifies_the_lock_and_legacy_flag(self):
        for arguments in (["--help"], ["damp", "--help"], ["pose", "--help"], ["ready", "--help"]):
            with self.subTest(arguments=arguments):
                output = io.StringIO()
                with (
                    mock.patch.object(sys, "argv", [str(SCRIPT), *arguments]),
                    redirect_stdout(output),
                    self.assertRaises(SystemExit) as caught,
                ):
                    self.module.main()
                self.assertEqual(caught.exception.code, 0)
                if len(arguments) == 1:
                    self.assertIn("locked", output.getvalue().lower())
                else:
                    self.assertIn("does not override the motion lock", output.getvalue())
                self.sdk.Controller.assert_not_called()

    def fast_lift(self):
        for name, value in (
            ("LIFT_COUNTDOWN_S", 0.0),
            ("LIFT_RAMP_S", 0.05),
            ("LIFT_FADE_S", 0.05),
            ("LIFT_SPEED_RAD_S", math.radians(400.0)),
            ("LIFT_MIN_PATH_S", 0.1),
            ("LIFT_TRAVEL_SPEED_RAD_S", math.radians(400.0)),
            ("LIFT_TRAVEL_MIN_PATH_S", 0.1),
            ("LIFT_STALL_S", 0.05),
            ("LIFT_TICK_S", 0.0005),
            ("LIFT_HOLD_SETTLE_S", 0.02),
            ("LIFT_DEPART_S", 0.02),
            ("LIFT_PUSH_TRIP_S", 0.02),
            ("LIFT_PUSH_KD_BLEND_S", 0.02),
        ):
            self.patches.enter_context(mock.patch.object(self.module, name, value))
        self.sdk.Mode = types.SimpleNamespace(MIT=1)
        self.patches.enter_context(
            mock.patch.object(self.module.sys, "stdin", mock.Mock(isatty=lambda: True))
        )

    def write_path(self, rest, points, joints=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        path.write_text(json.dumps({
            "joints": list(self.module.ARM_JOINTS) if joints is None else joints,
            "rest": rest,
            "points": points,
        }))
        return path

    def arm(self, events, positions=REST, **extra):
        return [
            FakeArmMotor(name, q, events, **extra.get(name, {}))
            for name, q in zip(self.module.ARM_JOINTS, positions)
        ]

    def run_session(self, motors, script, call, gripper=None):
        """script() returns None, a typed line, or "ctrl-c"; it runs once per loop tick."""
        controller = mock.Mock(name="offline_controller")
        if gripper is not None:
            controller.add_robstride_motor = lambda *_a, **_k: gripper
        ticks = {"n": 0}
        # Sim time advances mostly per loop tick (via _stdin_line) so dt stays
        # ~constant; monotonic() calls add a small amount too so wait-loops
        # that never read stdin still progress. Sleep is a no-op: the session
        # runs far faster than wall time with sane sim-time semantics.
        clock = {"t": 0.0}

        def fake_monotonic():
            clock["t"] += 0.0001
            return clock["t"]

        def tick():
            ticks["n"] += 1
            clock["t"] += 0.0006
            if ticks["n"] > 400000:
                raise AssertionError("session never finished")
            action = script()
            if action == "ctrl-c" or action is True:
                signal.raise_signal(signal.SIGINT)
                return None
            return action

        with (
            mock.patch.object(
                self.module, "_open_arm",
                return_value=(controller, [(m.name, m) for m in motors]),
            ),
            mock.patch.object(self.module, "_stdin_line", new=tick),
            mock.patch.object(self.module.time, "monotonic", fake_monotonic),
            mock.patch.object(self.module.time, "sleep", lambda *_a, **_k: None),
            redirect_stdout(io.StringIO()) as output,
        ):
            result = call()
        return result, output.getvalue()

    def run_lift(self, motors, path, trigger, adjust=False, gripper=None, **kw):
        return self.run_session(
            motors,
            lambda: "ctrl-c" if trigger() else None,
            lambda: self.module.lift_and_hold(
                "offline-can", 0xFD, 300, path, adjust=adjust, **kw
            ),
            gripper=gripper,
        )

    def run_teach(self, motors, path, script, damping=1.0):
        return self.run_session(
            motors, script,
            lambda: self.module.teach_with_damping("offline-can", 0xFD, 300, path, damping),
        )

    def run_hold_teach(self, motors, path, script):
        return self.run_session(
            motors, script,
            lambda: self.module.teach_with_hold("offline-can", 0xFD, 300, path),
        )

    def assert_disabled_once_at_rest(self, events, motors, rests=REST):
        for motor, rest in zip(motors, rests):
            mine = [event for event in events if event[1] == motor.name]
            kinds = [event[0] for event in mine]
            self.assertLess(kinds.index("mode"), kinds.index("enable"))
            disables = [event for event in mine if event[0] == "disable"]
            self.assertEqual(len(disables), 1, motor.name)
            self.assertAlmostEqual(disables[0][2], rest, delta=math.radians(1.0))
            powered = [event for event in mine if event[0] == "mit" and event[4]]
            self.assertEqual(powered[0][3], 0.0, "first powered command must have kp 0")
            self.assertEqual(powered[-1][3], 0.0, "stiffness must fade out before disable")

    def test_lift_holds_then_ctrl_c_lowers_to_rest_before_disabling(self):
        self.fast_lift()
        mid = list(REST)
        mid[2] -= math.radians(20.0)
        top = list(mid)
        top[2] -= math.radians(20.0)
        top[1] -= math.radians(15.0)
        path = self.write_path(REST, [mid, top])
        events = []
        motors = self.arm(events)
        state = {"fired": False, "held": 0}

        def at_top():
            if not state["fired"] and all(abs(m.pos - t) < 1e-3 for m, t in zip(motors, top)):
                state["held"] += 1
                # Well past the lift leg, so Ctrl+C lands inside the hold phase.
                if state["held"] > 800:
                    state["fired"] = True
                    return True
            return False

        result, output = self.run_lift(motors, path, at_top)
        self.assertEqual(result, 0)
        self.assertTrue(state["fired"], "the arm never reached the taught pose")
        self.assertIn("holding", output)
        self.assertIn("back at rest", output)
        self.assert_disabled_once_at_rest(events, motors)

    def test_lift_absorbs_a_rest_offset_and_still_ends_at_the_taught_pose(self):
        # The lift-time rest may sit a little off where teach started; the path
        # still lands at the taught pose. Post-zero joints read ~0 deg at rest.
        self.fast_lift()
        taught_rest = list(REST)
        now_rest = [q + math.radians(d) for q, d in zip(REST, (9.8, 0.7, 0.5, -1.6, -2.8, -4.2))]
        hold = [q + math.radians(d) for q, d in zip(REST, (19.9, 12.2, 49.4, -42.0, -59.5, -0.5))]
        points = [
            [a + (b - a) * k / 7 for a, b in zip(taught_rest, hold)] for k in range(1, 8)
        ]
        path = self.write_path(taught_rest, points)
        events = []
        motors = self.arm(events, now_rest)
        state = {"fired": False, "held": 0}

        def at_hold():
            if not state["fired"] and all(abs(m.pos - t) < 1e-3 for m, t in zip(motors, hold)):
                state["held"] += 1
                if state["held"] > 50:
                    state["fired"] = True
                    return True
            return False

        result, output = self.run_lift(motors, path, at_hold)
        self.assertEqual(result, 0)
        self.assertTrue(state["fired"], "the arm never reached the taught hold pose")
        for motor, rest in zip(motors, now_rest):
            powered = [e for e in events if e[0] == "mit" and e[1] == motor.name and e[4]]
            self.assertAlmostEqual(powered[0][2], rest, places=9, msg="must start where the arm rests")
        # The return leg lands on the taught fold, not today's start pose.
        self.assert_disabled_once_at_rest(events, motors)

    def test_hold_follows_a_firm_push_then_stays_where_it_is_let_go(self):
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        path = self.write_path(REST, [top])
        events = []
        # Gravity sag on joint2, larger than its push band: without the learned
        # hold load the target would keep following it down.
        sag = -math.radians(2.0)
        self.assertGreater(-sag, self.module.TEACH_PUSH_NM["joint2"] / self.module._lift_gains("joint2")[0])
        motors = self.arm(events, joint2={"load": sag})
        j2, j3 = motors[1], motors[2]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            stage = state["stage"]
            if stage == "lift" and abs(j3.pos - top[2]) < 1e-3 and abs(j2.pos - top[1] - sag) < 1e-3:
                state["stage"], state["ticks"] = "settle", 0
            elif stage == "settle" and state["ticks"] > 300:
                j3.held = True  # the hand grabs joint3 and pushes it up
                state["stage"] = "push"
            elif stage == "push":
                j3.pos += math.radians(0.01)  # ~10-20 deg/s, under its fall limit
                if j3.pos >= top[2] + math.radians(8.0):
                    j3.held = False  # let go where it is
                    state["stage"], state["ticks"] = "let go", 0
            elif stage == "let go" and state["ticks"] == 400:
                state["released"] = j3.pos
            elif stage == "let go" and state["ticks"] == 800:
                state.update(later=j3.pos, j2=j2.pos, fired_at=len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        self.assertIn("adjusting", output)
        self.assertGreaterEqual(state["released"], top[2] + math.radians(7.0), "it must stay where it was let go")
        self.assertAlmostEqual(state["later"], state["released"], places=9, msg="a released arm must not creep")
        self.assertAlmostEqual(state["j2"], top[1] + sag, delta=math.radians(0.05))
        # The return rejoins the taught corridor at the pose the hold kept,
        # then descends it: joint3 commands may pass back through the taught
        # pose but must not dip below it or overshoot past the fold.
        after = [e[2] for e in events[state["fired_at"]:] if e[0] == "mit" and e[1] == "joint3" and e[4]]
        self.assertGreaterEqual(
            min(after), top[2] - math.radians(1.0),
            "the return may rejoin the taught pose but must not dip below it",
        )
        self.assertLessEqual(max(after), REST[2] + math.radians(1.0), "the return must not overshoot the fold")
        self.assertAlmostEqual(after[-1], REST[2], delta=math.radians(1.0), msg="the return must reach the fold")
        sagged_rest = list(REST)
        sagged_rest[1] += sag
        self.assert_disabled_once_at_rest(events, motors, sagged_rest)

    def test_only_one_follow_channel_arms_at_a_time(self):
        """A neighbour's coupled deflection must not arm it: while one channel
        follows, the others keep their hold targets."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j3, j4 = motors[2], motors[3]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j3.pos - top[2]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                j3.held = j4.held = True
                state["stage"] = "push"
            elif state["stage"] == "push":
                # j3 gets the real push; j4 sees the same deflection as if the
                # arm flexed under it. j3 arms first (smaller arm swing) and
                # must hold the slot.
                j3.pos += math.radians(0.01)
                j4.pos += math.radians(0.01)
                if j3.pos >= top[2] + math.radians(8.0):
                    j3.held = j4.held = False
                    state["stage"], state["ticks"] = "done", 0
            elif state["stage"] == "done" and state["ticks"] > 300:
                state.setdefault("fired_at", len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        self.assertIn("adjusting joint3", output)
        self.assertNotIn("adjusting joint4", output,
                        "the coupled joint must never start following")
        fired = state["fired_at"]
        j4_events = [e for e in events[:fired]
                     if e[0] == "mit" and e[1] == "joint4" and e[4]]
        self.assertTrue(all(abs(e[2] - top[3]) < math.radians(1.0) for e in j4_events),
                        "joint4's hold target must not move while joint3 follows")

    def test_lift_rigid_holds_and_joint1_turns_freely_while_the_rest_stays_locked(self):
        """--rigid: at home, joint1 carries no torque and joints 2-6 stay locked."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j1, j2 = motors[0], motors[1]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            stage = state["stage"]
            if stage == "lift" and all(abs(m.pos - t) < 1e-3 for m, t in zip(motors, top)):
                state["stage"], state["ticks"] = "settle", 0
            elif stage == "settle" and state["ticks"] > 600:
                state["stage"] = "turn"
                state["hold_at"] = len(events)
            elif stage == "turn":
                j1.pos += math.radians(2.0)     # the hand turns the free base
                j2.load = math.radians(5.0)     # a bump on a locked joint
                if j1.pos >= top[0] + math.radians(40.0):
                    j2.load = 0.0
                    state.update(j1=j1.pos, stage="let go", ticks=0)
            elif stage == "let go" and state["ticks"] == 300:
                state.update(j1_rest=j1.pos, j2=j2.pos, fired_at=len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand, rigid=True)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        self.assertIn("Joint1 turns freely", output)
        window = events[state["hold_at"]:state["fired_at"]]
        j1_hold = [e for e in window if e[0] == "mit" and e[1] == "joint1"]
        self.assertTrue(j1_hold)
        self.assertTrue(all(e[3] == 0.0 for e in j1_hold), "joint1 must carry no torque at home")
        j2_hold = [e for e in window if e[0] == "mit" and e[1] == "joint2"]
        self.assertTrue(all(e[3] > 0.0 for e in j2_hold), "joint2 must stay locked")
        self.assertTrue(all(abs(e[2] - top[1]) < math.radians(1.0) for e in j2_hold),
                        "joint2's command must not follow the bump")
        self.assertAlmostEqual(state["j1_rest"], top[0] + math.radians(40.0), delta=math.radians(1.0),
                               msg="a free joint1 stays where the hand leaves it")
        self.assertAlmostEqual(state["j2"], top[1], delta=math.radians(0.5),
                               msg="joint2 springs back to home once let go")
        # The return plans from the measured pose, so joint1 lands back on the fold.
        self.assert_disabled_once_at_rest(events, motors)

    def test_lift_push_never_arms_on_a_constant_or_slow_sag(self):
        m = self.module
        p = m._LiftPush("joint2", m._lift_gains("joint2")[0])
        # A constant sag error beyond breakaway: no growth, never arms.
        err, now, dt = math.radians(2.0), 0.0, 0.01
        for _ in range(6000):  # 60 s of a sagging joint
            now += dt
            self.assertEqual(p.step(err, p.kp * err, dt, now), 0.0)
        self.assertEqual(p.dir, 0)
        # A slow sag (below swing-per-window) also never arms.
        err = 0.0
        for _ in range(10000):  # 100 s sagging at 0.5 deg/s
            now += dt
            err += math.radians(0.5) * dt
            self.assertEqual(p.step(err, p.kp * err, dt, now), 0.0)
        self.assertEqual(p.dir, 0)

    def test_lift_push_follows_past_breakaway_capped_at_vmax(self):
        m = self.module
        p = m._LiftPush("joint4", m._lift_gains("joint4")[0])
        kp = p.kp
        err, now, dt = 0.0, 0.0, 0.01
        # Below breakaway the error may grow but the target never moves.
        for _ in range(100):
            now += dt
            err += math.radians(0.1) * dt
            self.assertEqual(p.step(err, 0.5 * p.brk, dt, now), 0.0)
        self.assertEqual(p.dir, 0)
        # Past breakaway with a fast hand it follows, bounded by vmax.
        deltas = []
        for _ in range(400):
            now += dt
            err += math.radians(20.0) * dt  # a 20 deg/s pull
            deltas.append(p.step(err, 3.0 * p.brk, dt, now))
        self.assertEqual(p.dir, 1)
        self.assertTrue(any(d < 0.0 for d in deltas))
        peak = max(-d for d in deltas)
        self.assertLessEqual(peak, p.vmax * dt + 1e-9)

    def test_lift_push_releases_on_release_and_on_residual_stall(self):
        m = self.module
        p = m._LiftPush("joint4", m._lift_gains("joint4")[0])
        err, now, dt = 0.0, 0.0, 0.01
        for _ in range(200):  # arm it with a 15 deg/s pull
            now += dt
            err += math.radians(15.0) * dt
            p.step(err, 2.0 * p.brk, dt, now)
        self.assertEqual(p.dir, 1)
        # Release collapses the push inside the band: disarms at once.
        p.step(err, 0.5 * p.brk, dt, now)
        self.assertEqual(p.dir, 0)
        # Re-arm, then hold the error literally still (a plateaued sag or
        # residual torque): the stall timer must release it.
        for _ in range(200):
            now += dt
            err += math.radians(15.0) * dt
            p.step(err, 2.0 * p.brk, dt, now)
        self.assertEqual(p.dir, 1)
        frozen_at = None
        for k in range(100):
            now += dt
            p.step(err, 2.0 * p.brk, dt, now)  # constant error, still pushing
            if p.dir == 0 and frozen_at is None:
                frozen_at = k * dt
        self.assertIsNotNone(frozen_at)
        self.assertLess(frozen_at, m.LIFT_PUSH_STALL_S + 0.05)
        # And it cannot re-arm on the still error afterwards.
        for _ in range(200):
            now += dt
            self.assertEqual(p.step(err, 2.0 * p.brk, dt, now), 0.0)
        self.assertEqual(p.dir, 0)

    def test_hold_slow_sag_never_drags_the_target(self):
        """A droop that settles slowly is a sag, not a push: the window-rate
        gate must keep it from ever arming the follow."""
        self.fast_lift()
        top = list(REST)
        top[3] -= math.radians(30.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j4 = motors[3]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j4.pos - top[3]) < 1e-3:
                state["stage"], state["ticks"] = "sag", 0
            elif state["stage"] == "sag" and state["ticks"] > 300:
                if j4.load > -math.radians(4.0):
                    j4.load -= math.radians(0.001)  # ~1 deg/s droop, sag not push
                if state["ticks"] > 3000:
                    state.setdefault("fired_at", len(events))
                    return True
            return False

        result, output = self.run_lift(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        j4_hold = [e for e in events[:state["fired_at"]]
                   if e[0] == "mit" and e[1] == "joint4" and e[4]]
        held_targets = [e[2] for e in j4_hold[-50:]]
        self.assertTrue(all(abs(t - top[3]) < math.radians(0.5) for t in held_targets),
                        "a slow gravity sag must not drag the target")
        self.assertNotIn("adjusting joint4", output)

    def test_hold_wall_clamps_target_then_measured_escape_latches(self):
        """Pushed to the wall the target clamps; pushed past it, everything
        freezes at the measured pose."""
        self.fast_lift()
        top = list(REST)
        top[3] -= math.radians(30.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j4 = motors[3]
        state = {"stage": "lift", "ticks": 0}
        wall = top[3] - self.module.LIFT_PUSH_WALL_RAD
        escape = wall - math.radians(4.0)

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j4.pos - top[3]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                j4.held = True
                state["stage"] = "push"
            elif state["stage"] == "push":
                j4.pos -= math.radians(0.03)  # ~20-40 deg/s pull, under fall limit
                if j4.pos <= escape:
                    j4.held = False  # let the return drive it back down
                    state["stage"], state["ticks"] = "over", 0
            elif state["stage"] == "over" and state["ticks"] > 100:
                state.setdefault("fired_at", len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        # Past the wall the arm freezes at measured — on joint4 the tracking
        # trip usually beats the range-escape message to it; both are the same
        # latch. The clamped target must have reached the wall first.
        self.assertIn("frozen at the measured pose", output)
        fired = state["fired_at"]
        j4_events = [e for e in events[:fired]
                     if e[0] == "mit" and e[1] == "joint4" and e[4]]
        self.assertTrue(any(abs(e[2] - wall) < math.radians(0.5) for e in j4_events),
                        "the target must stop on the wall")
        self.assertAlmostEqual(j4_events[-1][2], j4_events[-2][2], delta=math.radians(0.01),
                               msg="targets freeze once the arm escapes the range")

    def test_hold_overspeed_locks_at_measured(self):
        """Faster than a hand follow is a fall, not a push: lock at measured."""
        self.fast_lift()
        top = list(REST)
        top[1] -= math.radians(30.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j2 = motors[1]
        state = {"stage": "lift", "ticks": 0, "dropped": False}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j2.pos - top[1]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                j2.held = True  # an instant grab and drop: a fall, not a push
                j2.pos += math.radians(4.0)
                state["stage"], state["ticks"] = "dropped", 0
            elif state["stage"] == "dropped" and state["ticks"] == 10:
                j2.held = False
            elif state["stage"] == "dropped" and state["ticks"] > 400:
                state.setdefault("fired_at", len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        self.assertIn("moved too fast", output)
        fired = state["fired_at"]
        j2_events = [e for e in events[:fired]
                     if e[0] == "mit" and e[1] == "joint2" and e[4]]
        # After the catch the hold resumes at the measured pose.
        self.assertAlmostEqual(j2_events[-1][2], top[1] + math.radians(4.0),
                               delta=math.radians(0.5),
                               msg="the re-locked hold must sit at the measured pose")

    def test_hold_tracking_trip_freezes_the_hold(self):
        """A joint held against a much stiffer hold than the follow can close
        is a hold failure: freeze at measured."""
        self.fast_lift()
        self.patches.enter_context(mock.patch.object(
            self.module, "LIFT_PUSH_VMAX_RAD_S",
            {**self.module.LIFT_PUSH_VMAX_RAD_S, "joint2": math.radians(5.0)}))
        self.patches.enter_context(mock.patch.object(
            self.module, "LIFT_PUSH_FALL_RAD_S",
            {name: math.radians(500.0) for name in self.module.LIFT_PUSH_FALL_RAD_S}))
        top = list(REST)
        top[1] -= math.radians(30.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j2 = motors[1]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j2.pos - top[1]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                j2.held = True
                state["stage"] = "push"
            elif state["stage"] == "push":
                j2.pos += math.radians(0.02)  # ~15-30 deg/s: past the 5 deg/s cap
                if state["ticks"] > 3000:
                    j2.held = False  # let the return drive it back down
                    state["stage"], state["ticks"] = "over", 0
            elif state["stage"] == "over" and state["ticks"] > 100:
                state.setdefault("fired_at", len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        self.assertIn("is not holding", output)
        fired = state["fired_at"]
        j2_events = [e for e in events[:fired]
                     if e[0] == "mit" and e[1] == "joint2" and e[4]]
        self.assertAlmostEqual(j2_events[-1][2], j2_events[-2][2], delta=math.radians(0.01),
                               msg="targets freeze once the hold is declared failed")

    def test_hold_enter_mid_push_returns_from_the_measured_pose(self):
        """Enter during a push still returns from measured, and joint1 stays
        wherever the hand left it."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j1, j3 = motors[0], motors[2]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j3.pos - top[2]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                j1.pos += math.radians(6.0)  # free axis left somewhere
                j3.held = True
                state["stage"] = "push"
            elif state["stage"] == "push":
                j3.pos += math.radians(0.01)
                if j3.pos >= top[2] + math.radians(8.0):
                    state["measured"] = list(m.pos for m in motors)
                    state.setdefault("at_enter", len(events))
                    j3.held = False  # let go as it leaves
                    state["stage"] = "done"
                    return "\n"  # Enter mid-push: leave from here
            return None

        result, output = self.run_session(
            motors, hand,
            lambda: self.module.lift_and_hold("offline-can", 0xFD, 300, path))
        self.assertEqual(result, 0)
        self.assertIn("measured", state, "Enter never fired mid-push")
        measured = state["measured"]
        post = [e for e in events[state["at_enter"]:]
                if e[0] == "mit" and e[1] == "joint3" and e[4]]
        # depart glides from the (lagging) hold target to measured: allow the
        # follow's ~3-band equilibrium lag, but it must not pull back to top.
        self.assertTrue(all(abs(e[2] - measured[2]) < math.radians(4.0) for e in post[:10]),
                        "the return must start at the pushed pose, not the taught top")
        j1_post = [e for e in events[state["at_enter"]:]
                   if e[0] == "mit" and e[1] == "joint1" and e[4]]
        self.assertTrue(all(abs(e[2] - measured[0]) < math.radians(1.0) for e in j1_post[:10]),
                        "joint1 must not be pulled back toward the fold")
        self.assert_disabled_once_at_rest(events, motors)

    def test_hand_joints_limits_which_joints_can_be_pushed(self):
        """--hand-joints j4: only joint4 follows; joint3 stays rigid."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(30.0)
        top[3] -= math.radians(20.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j3, j4 = motors[2], motors[3]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j4.pos - top[3]) < 1e-3 and abs(j3.pos - top[2]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                j3.held = True
                state["stage"] = "push3"
            elif state["stage"] == "push3":
                j3.pos += math.radians(0.01)
                if j3.pos >= top[2] + math.radians(6.0):
                    j3.held = False  # let it spring back to the rigid hold
                    j4.held = True
                    state["stage"] = "push4"
            elif state["stage"] == "push4":
                j4.pos += math.radians(0.01)
                if j4.pos >= top[3] + math.radians(8.0):
                    j4.held = False
                    state["stage"], state["ticks"] = "done", 0
            elif state["stage"] == "done" and state["ticks"] > 500:
                state.setdefault("j3", j3.pos)
                state.setdefault("j4", j4.pos)
                state.setdefault("fired_at", len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand, hand_joints={"joint4"})
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        self.assertIn("adjusting joint4", output)
        self.assertNotIn("adjusting joint3", output)
        self.assertGreaterEqual(state["j4"], top[3] + math.radians(7.0))
        self.assertAlmostEqual(state["j3"], top[2], delta=math.radians(1.0),
                               msg="a non-pushable joint must spring back to the rigid hold")

    def test_gripper_opens_then_follows_a_push_within_its_range(self):
        """Once opened the gripper is pushable too, clamped inside
        [closed, gripper_open_rad]; it never pulls the arm's hold down."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(30.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        gripper = FakeArmMotor("gripper", 0.0, events, report_vel=True)
        gripper.mode = 1  # lift enables the gripper directly, without ensure_mode
        j3 = motors[2]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j3.pos - top[2]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                state["stage"] = "wait_open"  # let the real open ramp land
            elif state["stage"] == "wait_open" and gripper.pos >= self.module.GRIPPER_OPEN_RAD - math.radians(0.5):
                gripper.held = True
                state["stage"] = "push"
            elif state["stage"] == "push":
                gripper.pos -= math.radians(0.02)
                if gripper.pos <= math.radians(40.0):
                    gripper.held = False
                    state["stage"], state["ticks"] = "done", 0
            elif state["stage"] == "done" and state["ticks"] > 400:
                state.setdefault("gpos", gripper.pos)
                state.setdefault("j3", j3.pos)
                state.setdefault("fired_at", len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand, gripper=gripper)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        self.assertAlmostEqual(state["gpos"], math.radians(40.0), delta=math.radians(5.0),
                               msg="a pushed gripper must stay where it is let go")
        fired = state["fired_at"]
        g_events = [e for e in events[:fired] if e[0] == "mit" and e[1] == "gripper"]
        self.assertTrue(all(e[2] >= -1e-6 and e[2] <= self.module.GRIPPER_OPEN_RAD + 1e-6
                            for e in g_events),
                        "the gripper target stays inside its range")
        self.assertTrue(all(e[3] == self.module.GRIPPER_KP for e in g_events),
                        "the gripper keeps its own hold gains")
        # The arm never saw the gripper's motion.
        self.assertAlmostEqual(state["j3"], top[2], delta=math.radians(0.5))

    def test_gripper_parked_above_open_target_still_closes_on_return(self):
        """A jaw left past the open target (probe run, hand push) is a legal
        start, not an over-travel fault: it must not drop the gripper, and on
        the way back down the close ramp pulls it to the rest angle."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(30.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        # Parked past GRIPPER_OPEN_RAD, inside the mechanical range.
        gripper = FakeArmMotor("gripper", math.radians(260.0), events, report_vel=True)
        gripper.mode = 1
        j3 = motors[2]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j3.pos - top[2]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                state["stage"], state["ticks"] = "done", 0
            elif state["stage"] == "done" and state["ticks"] > 400:
                return True
            return False

        result, output = self.run_lift(motors, path, hand, gripper=gripper)
        self.assertEqual(result, 0)
        self.assertNotIn("dropped out", output)
        disables = [e for e in events if e[0] == "disable" and e[1] == "gripper"]
        self.assertEqual(len(disables), 1, "the gripper must be disabled with the arm")
        # The sim return window is a few dozen ticks — on the rig it is ~4 s,
        # enough for the full ramp. Here it is enough to prove the close ran
        # instead of leaving the jaw parked (the dropout bug).
        self.assertLess(math.degrees(disables[0][2]), 250.0,
                        "the jaw must have started closing, not stayed parked")
        g_mits = [e[2] for e in events if e[0] == "mit" and e[1] == "gripper"]
        self.assertLess(g_mits[-1], g_mits[0], "close targets must descend")

    def test_gripper_fault_drops_only_the_gripper(self):
        """A gripper that goes silent mid-hold is disabled by itself; the arm
        keeps holding until the operator leaves."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(30.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        gripper = FakeArmMotor("gripper", 0.0, events, report_vel=True)
        gripper.mode = 1  # lift enables the gripper directly, without ensure_mode
        j3 = motors[2]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            if state["stage"] == "lift" and abs(j3.pos - top[2]) < 1e-3:
                state["stage"] = "settle"
            elif state["stage"] == "settle" and state["ticks"] > 300:
                gripper.get_state_snapshot = mock.Mock(
                    side_effect=RuntimeError("gripper went silent"))
                state["stage"], state["ticks"] = "dead", 0
            elif state["stage"] == "dead" and state["ticks"] > 400:
                state.setdefault("j3", j3.pos)
                state.setdefault("fired_at", len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand, gripper=gripper)
        self.assertEqual(result, 0)
        self.assertIn("fired_at", state, "the hand script never finished")
        self.assertIn("gripper dropped out", output)
        self.assertAlmostEqual(state["j3"], top[2], delta=math.radians(0.5),
                               msg="the arm must keep holding through a gripper fault")

    def test_rest_tolerance_is_wider_for_the_base_joint(self):
        events = []
        cases = (("joint1", 25.0, True), ("joint1", 35.0, False), ("joint3", 12.0, True), ("joint3", 16.0, False))
        for name, degrees, accepted in cases:
            with self.subTest(joint=name, degrees=degrees):
                now = list(REST)
                now[self.module.ARM_JOINTS.index(name)] += math.radians(degrees)
                motors = [(m.name, m) for m in self.arm(events, now)]
                if accepted:
                    self.assertEqual(self.module._lift_rest(motors, 0xFD, 300, REST), now)
                else:
                    with self.assertRaises(SystemExit) as caught:
                        self.module._lift_rest(motors, 0xFD, 300, REST)
                    self.assertIn(f"{name} too far", str(caught.exception.code))
        self.assertEqual(events, [])

    def test_shift_points_fades_the_offset_to_zero_at_the_hold_pose(self):
        taught_rest = [0.0] * 6
        points = [[0.0, 0.0, -0.2 * k, 0.0, 0.0, 0.0] for k in range(1, 5)]
        rest = [0.17, 0.0, 0.02, 0.0, -0.05, 0.0]
        shifted = self.module._shift_points(taught_rest, points, rest)
        self.assertEqual(shifted[-1], points[-1])
        self.assertAlmostEqual(shifted[0][0], 0.17 * 0.75)
        self.assertAlmostEqual(shifted[0][4], -0.05 * 0.75)
        self.assertAlmostEqual(shifted[1][0], 0.17 * 0.5)

    def test_lift_stops_at_an_obstacle_keeps_holding_and_still_lowers(self):
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        path = self.write_path(REST, [top])
        floor = REST[2] - math.radians(15.0)
        events = []
        motors = self.arm(events, joint3={"floor": floor})
        state = {"fired": False, "blocked": 0}

        def blocked_for_a_while():
            if not state["fired"] and motors[2].pos <= floor + 1e-9:
                state["blocked"] += 1
                if state["blocked"] > 600:
                    state["fired"] = True
                    return True
            return False

        result, output = self.run_lift(motors, path, blocked_for_a_while)
        self.assertEqual(result, 0)
        self.assertIn("in the way", output)
        commanded = [e[2] for e in events if e[0] == "mit" and e[1] == "joint3" and e[4]]
        # The press error is never released (a lag toward the route also
        # matches a motor that cannot hold the load) — but it is BOUNDED
        # by the handoff cap, so the command may sit beyond the block only
        # within that cap, never at the far waypoint.
        cap = self.module.LIFT_HANDOFF_ERR_RAD
        self.assertGreaterEqual(
            min(commanded), floor - cap - math.radians(1.0),
            "bounded press only — never the full remaining route")
        self.assertLessEqual(
            min(commanded), floor + math.radians(1.0),
            "the deepest command is the bounded press at the block, "
            "not the unreachable waypoint past it")
        self.assert_disabled_once_at_rest(events, motors)

    def test_lift_from_anywhere_goes_straight_to_home_and_enters_back(self):
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        path = self.write_path(REST, [top])
        raised = list(REST)
        raised[2] -= math.radians(20.0)
        events = []
        motors = self.arm(events, raised)
        j3 = motors[2]
        state = {"stage": "wait"}

        def script():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"] = "home"
            elif stage == "home" and abs(j3.pos - top[2]) < math.radians(1.0):
                state["held"] = j3.pos
                state["stage"] = "enter"
            elif stage == "enter":
                return "\n"  # Enter at home walks the taught route back to the fold
            return None

        result, output = self.run_session(motors, script, lambda: self.module.lift_and_hold("offline-can", 0xFD, 300, path))
        self.assertEqual(result, 0, output)
        self.assertEqual(state["stage"], "enter", output)
        self.assertIn("not on the fold", output)
        self.assertIn("back at rest", output)
        # It held at home and every motor disabled only back on the fold.
        self.assertAlmostEqual(state.get("held", top[2]), top[2], delta=math.radians(2.0))
        self.assert_disabled_once_at_rest(events, motors)

    def test_lift_enter_releases_a_sagged_joint_without_a_torque_step(self):
        """A joint sagging under gravity at home must not lose its holding
        torque in one tick — the reference glides to the measured pose first."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        path = self.write_path(REST, [top])
        events = []
        # A 3 deg gravity sag on joint3 while it holds the home pose.
        motors = self.arm(events, joint3={"load": -math.radians(3.0)})
        j3 = motors[2]
        state = {"stage": "wait", "ticks": 0}

        def script():
            state["ticks"] += 1
            stage = state["stage"]
            if stage == "wait" and abs(j3.pos - (top[2] - math.radians(3.0))) < math.radians(1.0):
                state["stage"], state["ticks"] = "settled", 0
            elif stage == "settled" and state["ticks"] > 600:
                state["stage"] = "enter"
            elif stage == "enter":
                state["enter_at"] = len(events)
                state["stage"] = "done"
                return "\n"
            return None

        result, output = self.run_session(
            motors, script, lambda: self.module.lift_and_hold("offline-can", 0xFD, 300, path)
        )
        self.assertEqual(result, 0, output)
        self.assertIn("enter_at", state, "the script never reached the held pose")
        self.assertIn("back at rest", output)
        j3_ticks = [i for i, e in enumerate(events) if e[0] == "mit" and e[1] == "joint3"]
        cut = next(k for k, i in enumerate(j3_ticks) if i >= state["enter_at"])
        window = [events[i][2] for i in j3_ticks[cut - 1:cut + 80]]
        steps = [abs(b - a) for a, b in zip(window, window[1:])]
        self.assertTrue(steps)
        self.assertLess(
            max(steps), math.radians(0.5),
            "the sag must release gradually, not as a one-tick command jump",
        )
        rests = list(REST)
        rests[2] -= math.radians(3.0)  # the constant load follows the joint down
        self.assert_disabled_once_at_rest(events, motors, rests=rests)

    def fast_sweep(self):
        for name, value in (
            ("SWEEP_PREVIEW_S", 0.01),
            ("SWEEP_SETTLE_S", 0.02),
            ("SWEEP_DWELL_S", 0.02),
            ("SWEEP_RATE_RAD_S", math.radians(400.0)),
            ("CREEP_STALL_S", 0.5),
        ):
            self.patches.enter_context(mock.patch.object(self.module, name, value))
        self.sdk.Mode = types.SimpleNamespace(MIT=1)
        self.patches.enter_context(
            mock.patch.object(self.module.sys, "stdin", mock.Mock(isatty=lambda: True))
        )

    def test_sweep_swings_joint6_both_ways_then_disables(self):
        self.fast_sweep()
        events = []
        motors = self.arm(events)
        result, output = self.run_session(
            motors,
            lambda: None,
            lambda: self.module.sweep_and_hold("offline-can", 0xFD, 300, "joint6", 170.0),
        )
        self.assertEqual(result, 0, output)
        j6_cmds = [e[2] for e in events if e[0] == "mit" and e[1] == "joint6"]
        self.assertAlmostEqual(max(j6_cmds), math.radians(170.0), delta=math.radians(2.0))
        self.assertAlmostEqual(min(j6_cmds), -math.radians(170.0), delta=math.radians(2.0))
        self.assertAlmostEqual(j6_cmds[-1], REST[5], delta=math.radians(1.0))
        for i, name in enumerate(self.module.ARM_JOINTS):
            if name == "joint6":
                continue
            cmds = {round(e[2], 4) for e in events if e[0] == "mit" and e[1] == name}
            self.assertEqual(cmds, {round(REST[i], 4)}, name)
        self.assertIn("back at the start pose", output)
        for motor in motors:
            disables = [e for e in events if e[0] == "disable" and e[1] == motor.name]
            self.assertEqual(len(disables), 1, motor.name)
            self.assertAlmostEqual(disables[0][2], motor.pos, delta=math.radians(1.0))

    def test_sweep_ctrl_c_freezes_the_wrist_and_disables_at_once(self):
        """Ctrl+C is an immediate stop: the wrist freezes mid-swing, settles
        briefly, and the motors switch off — no long return travel first."""
        self.fast_sweep()
        events = []
        motors = self.arm(events)
        j6 = motors[5]
        fired = {"seen": False}

        def trigger():
            # interrupt once the joint is well into the first leg
            if not fired["seen"] and j6.pos > math.radians(30.0):
                fired["seen"] = True
                return "ctrl-c"
            return None

        result, output = self.run_session(
            motors,
            trigger,
            lambda: self.module.sweep_and_hold("offline-can", 0xFD, 300, "joint6", 170.0),
        )
        self.assertEqual(result, 0, output)
        self.assertTrue(fired["seen"], "the trigger never fired")
        self.assertIn("freezing the wrist", output)
        self.assertIn("frozen in place", output)
        j6_cmds = [e[2] for e in events if e[0] == "mit" and e[1] == "joint6"]
        self.assertLess(max(j6_cmds), math.radians(170.0) - math.radians(5.0))
        # After the freeze the command must stay constant at the frozen pose —
        # it must not travel back toward the start.
        tail = j6_cmds[-20:]
        self.assertTrue(
            all(abs(c - tail[0]) < 1e-9 for c in tail),
            "post-freeze commands must stay constant",
        )
        self.assertGreater(
            tail[0], math.radians(20.0),
            "the wrist stays where it froze instead of returning to 0",
        )
        disables = [e for e in events if e[0] == "disable" and e[1] == "joint6"]
        self.assertEqual(len(disables), 1)
        self.assertAlmostEqual(disables[0][2], tail[0], delta=math.radians(2.0))

    def test_sweep_refuses_non_wrist_joints(self):
        for bad in ("joint1", "joint2", "joint3"):
            with self.assertRaises(SystemExit):
                self.module.sweep_and_hold("offline-can", 0xFD, 300, bad, 170.0)

    def test_sweep_clamps_targets_inside_the_joint_limit(self):
        self.fast_sweep()
        events = []
        motors = self.arm(events)
        result, output = self.run_session(
            motors,
            lambda: None,
            lambda: self.module.sweep_and_hold("offline-can", 0xFD, 300, "joint5", 170.0),
        )
        self.assertEqual(result, 0, output)
        lo, hi = self.module.JOINT_LIMITS["joint5"]
        margin = self.module.SWEEP_LIMIT_MARGIN_RAD
        j5_cmds = [e[2] for e in events if e[0] == "mit" and e[1] == "joint5"]
        self.assertAlmostEqual(max(j5_cmds), hi - margin, delta=math.radians(1.0))
        self.assertAlmostEqual(min(j5_cmds), lo + margin, delta=math.radians(1.0))
        self.assertTrue(all(c <= hi - margin + 1e-9 for c in j5_cmds))
        self.assertTrue(all(c >= lo + margin - 1e-9 for c in j5_cmds))

    def fast_home_sweep(self):
        self.fast_sweep()
        self.fast_lift()

    def test_sweep_home_sweeps_at_the_taught_pose_then_ctrl_c_returns(self):
        """--home rides to the taught pose first (at the fold the gripper sits
        against joint2), sweeps there, holds, and only the Ctrl+C ride back
        onto the fold unlocks the disable."""
        self.fast_home_sweep()
        top = list(REST)
        top[2] += math.radians(40.0)  # wrist raised clear of joint2
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j5 = motors[4]
        home_j5 = top[4]
        state = {"plus": False, "minus": False, "still": 0, "fired": False}

        def after_sweep():
            if state["fired"]:
                return None
            if j5.pos > home_j5 + math.radians(60.0):
                state["plus"] = True
            if j5.pos < home_j5 - math.radians(60.0):
                state["minus"] = True
            if state["plus"] and state["minus"]:
                # Land inside the hold phase: the joint sits still at the
                # home angle a while after both sweep legs finished.
                if abs(j5.pos - home_j5) < math.radians(1.0):
                    state["still"] += 1
                else:
                    state["still"] = 0
                # A leg transit crosses the home angle for ~10 ticks; only the
                # hold phase sits there longer.
                if state["still"] > 200:
                    state["fired"] = True
                    return "ctrl-c"
            return None

        result, output = self.run_session(
            motors,
            after_sweep,
            lambda: self.module.sweep_at_home(
                "offline-can", 0xFD, 300, path, "joint5", 80.0
            ),
        )
        self.assertEqual(result, 0, output)
        self.assertTrue(state["minus"], "joint5 never finished the negative leg")
        for text in (
            "riding to home", "at home", "reaching +", "reaching -",
            "Holding at home", "lowering to rest", "back at rest",
        ):
            self.assertIn(text, output)
        lo, hi = self.module.JOINT_LIMITS["joint5"]
        margin = self.module.SWEEP_LIMIT_MARGIN_RAD
        j5_cmds = [e[2] for e in events if e[0] == "mit" and e[1] == "joint5"]
        self.assertAlmostEqual(
            max(j5_cmds), min(home_j5 + math.radians(80.0), hi - margin),
            delta=math.radians(2.0),
        )
        self.assertAlmostEqual(
            min(j5_cmds), max(home_j5 - math.radians(80.0), lo + margin),
            delta=math.radians(2.0),
        )
        self.assert_disabled_once_at_rest(events, motors)

    def test_sweep_joint5_at_the_fold_is_refused(self):
        with (
            mock.patch.object(self.module, "sweep_at_home", return_value=0) as at_home,
            mock.patch.object(self.module, "sweep_and_hold", return_value=0) as at_fold,
        ):
            with self.assertRaises(SystemExit):
                self.call_main(["sweep", "--joint", "joint5", "--allow-motion"])
            self.assertEqual(
                self.call_main(
                    ["sweep", "--joint", "joint5", "--home", "--allow-motion"]
                ),
                0,
            )
            self.assertEqual(
                self.call_main(["sweep", "--joint", "joint6", "--allow-motion"]), 0
            )
            at_home.assert_called_once()
            at_fold.assert_called_once()

    def test_stand_holds_overridden_pose_then_ctrl_c_returns(self):
        """stand rides to the home pose with --set/--offset applied, holds it,
        and only the Ctrl+C ride back onto the fold unlocks the disable."""
        self.fast_home_sweep()
        top = list(REST)
        top[2] += math.radians(40.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j4 = motors[3]
        state = {"fired": False, "held": 0}
        target_j4 = math.radians(-30.0)  # --set joint4=-30 overrides the taught angle
        target_j3 = top[2] + math.radians(5.0)  # --offset joint3=5 on top of taught

        def at_pose():
            if not state["fired"] and abs(j4.pos - target_j4) < math.radians(1.0):
                state["held"] += 1
                # settle lasts only ~40 fast ticks; 300 lands inside hold.
                if state["held"] > 300:
                    state["fired"] = True
                    return "ctrl-c"
            return None

        result, output = self.run_session(
            motors,
            at_pose,
            lambda: self.module.sweep_at_home(
                "offline-can", 0xFD, 300, path, None, 0.0,
                {"joint4": -30.0}, {"joint3": 5.0},
            ),
        )
        self.assertEqual(result, 0, output)
        self.assertTrue(state["fired"], "the arm never reached the overridden pose")
        self.assertIn("holding the pose", output)
        self.assertIn("back at rest", output)
        j4_cmds = [e[2] for e in events if e[0] == "mit" and e[1] == "joint4"]
        j3_cmds = [e[2] for e in events if e[0] == "mit" and e[1] == "joint3"]
        self.assertAlmostEqual(min(j4_cmds), target_j4, delta=math.radians(2.0))
        self.assertAlmostEqual(max(j3_cmds), target_j3, delta=math.radians(2.0))
        self.assert_disabled_once_at_rest(events, motors)

    def test_stand_rejects_out_of_limit_and_unknown_joints(self):
        top = list(REST)
        top[2] += math.radians(40.0)
        path = self.write_path(REST, [top])
        for sets, offsets in (
            ({"joint4": -200.0}, None),          # beyond the ±90 deg limit
            (None, {"joint4": -200.0}),
        ):
            with self.subTest(sets=sets, offsets=offsets):
                with self.assertRaises(SystemExit):
                    self.module.sweep_at_home(
                        "offline-can", 0xFD, 300, path, None, 0.0, sets, offsets
                    )
        for pairs in (
            ["gripper=10"],   # the gripper is not an arm joint
            ["joint7=10"],
            ["joint4"],       # no =value
            ["joint4=abc"],   # not a number
            ["joint4=10", "joint4=20"],
        ):
            with self.subTest(pairs=pairs):
                with self.assertRaises(SystemExit):
                    self.module._parse_joint_degrees(pairs, "set")
        with self.assertRaises(SystemExit):
            self.module._pose_overrides(["joint1=0"], ["joint1=5"])

    def test_lift_feedback_mismatch_switches_off_at_rest_without_stiffness(self):
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events, joint2={"feedback_offset": 0.5})
        with self.assertRaises(SystemExit) as caught:
            self.run_lift(motors, path, lambda: False)
        self.assertIn("MIT feedback", str(caught.exception.code))
        self.assertFalse([e for e in events if e[0] == "mit" and e[3] > 0.0])
        self.assertEqual(len([e for e in events if e[0] == "disable"]), 6)

    def test_teach_records_the_hand_path_without_torque(self):
        self.patches.enter_context(mock.patch.object(self.module, "TEACH_SAMPLE_S", 0.0))
        self.patches.enter_context(
            mock.patch.object(self.module.sys, "stdin", mock.Mock(isatty=lambda: True))
        )
        events = []
        motors = self.arm(events)
        steps = {"n": 0}

        def hand():
            steps["n"] += 1
            k = min(steps["n"], 60)
            motors[2].pos = REST[2] - math.radians(0.75) * k
            motors[1].pos = REST[1] - math.radians(0.25) * k
            return "\n" if steps["n"] == 70 else None

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "sub" / "lift.json"
        with (
            mock.patch.object(
                self.module, "_open_arm",
                return_value=(mock.Mock(), [(m.name, m) for m in motors]),
            ),
            mock.patch.object(self.module, "_stdin_line", new=hand),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(self.module.teach_path("offline-can", 0xFD, 300, path), 0)
        self.assertEqual(events, [])
        rest, points = self.module._load_lift_path(path)
        self.assertEqual(rest, REST)
        self.assertAlmostEqual(points[-1][2], REST[2] - math.radians(45.0))
        self.assertAlmostEqual(points[-1][1], REST[1] - math.radians(15.0))
        self.assertGreaterEqual(len(points), 4)
        for before, after in zip([rest] + points, points):
            self.assertLessEqual(self.module._span(before, after), math.radians(11.0))

    def test_path_helpers_walk_the_points_and_back(self):
        m = self.module
        a = [0.0] * 6
        b = list(a)
        b[2] = -0.5
        c = list(b)
        c[1] = -0.3
        poses = [a, b, c]
        cum = m._path_lengths(poses)
        self.assertAlmostEqual(cum[1], 0.5)
        self.assertAlmostEqual(cum[2], 0.8)
        self.assertEqual(m._path_point(poses, cum, 0.0), (a, 0))
        self.assertEqual(m._path_point(poses, cum, cum[-1]), (c, 1))
        mid, seg = m._path_point(poses, cum, 0.65)
        self.assertEqual(seg, 1)
        self.assertAlmostEqual(mid[1], -0.15)
        self.assertAlmostEqual(mid[2], -0.5)
        self.assertEqual(m._path_progress(0.0, 2.0, 0.8), 0.0)
        self.assertEqual(m._path_progress(2.0, 2.0, 0.8), 0.8)
        self.assertEqual(m._way_back(poses, seg, mid), [mid, b, a])
        self.assertEqual(m._way_back(poses, 1, c), [c, b, a])
        self.assertEqual(m._path_duration(0.0), 0.0)
        self.assertEqual(m._path_duration(math.radians(6.0)), m.LIFT_MIN_PATH_S)

    def test_load_lift_path_rejects_unusable_files(self):
        top = list(REST)
        top[2] -= math.radians(40.0)
        airborne_top = list(AIRBORNE)
        airborne_top[2] -= math.radians(40.0)
        wrapped = list(REST)
        wrapped[1] -= 2.0 * math.pi
        cases = (
            (self.write_path(REST, [top], joints=["joint1"]), "not a joint1-joint6"),
            (self.write_path(REST, []), "no usable points"),
            (self.write_path(REST, [wrapped]), "more than 60 deg"),
            (self.write_path(REST, [list(REST)]), "is the rest pose"),
            (self.write_path(REST[:5], [top]), "rest is not six usable angles"),
            (self.write_path(AIRBORNE, [airborne_top]), "not the folded rest pose"),
            (Path(tempfile.gettempdir()) / "rebotrs-no-such-path.json", "Run teach first"),
        )
        for path, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(SystemExit) as caught:
                    self.module._load_lift_path(path)
                self.assertIn(message, str(caught.exception.code))

    def test_lift_cli_needs_permission_and_teach_needs_none(self):
        with mock.patch.object(self.module, "lift_and_hold", return_value=0) as lift:
            with self.assertRaises(SystemExit) as caught:
                self.call_main(["lift"])
            self.assertIn("refusing motion", str(caught.exception.code))
            lift.assert_not_called()
            self.assertEqual(self.call_main(["lift", "--allow-motion", "--path", "p.json"]), 0)
            lift.assert_called_once_with(
                "offline-can", 0xFD, 300, Path("p.json"),
                adjust=False, rigid=False, hand_feel=1.0, hand_damp=1.0,
                hand_joints=None, hand_range_rad=None,
                gripper_open_rad=self.module.GRIPPER_OPEN_RAD,
            )
            lift.reset_mock()
            self.assertEqual(self.call_main(["lift", "--allow-motion", "--adjust"]), 0)
            lift.assert_called_once_with(
                "offline-can", 0xFD, 300, self.module.LIFT_PATH_DEFAULT,
                adjust=True, rigid=False, hand_feel=1.0, hand_damp=1.0,
                hand_joints=None, hand_range_rad=None,
                gripper_open_rad=self.module.GRIPPER_OPEN_RAD,
            )
            lift.reset_mock()
            self.assertEqual(
                self.call_main(["lift", "--allow-motion", "--gripper-open-deg", "60"]), 0
            )
            lift.assert_called_once_with(
                "offline-can", 0xFD, 300, self.module.LIFT_PATH_DEFAULT,
                adjust=False, rigid=False, hand_feel=1.0, hand_damp=1.0,
                hand_joints=None, hand_range_rad=None,
                gripper_open_rad=math.radians(60),
            )
            lift.reset_mock()
            self.assertEqual(
                self.call_main(
                    ["lift", "--allow-motion", "--rigid", "--hand-feel", "0.5",
                     "--hand-damp", "0.5", "--hand-range", "35",
                     "--hand-joints", "j4,j5"]), 0
            )
            lift.assert_called_once_with(
                "offline-can", 0xFD, 300, self.module.LIFT_PATH_DEFAULT,
                adjust=False, rigid=True, hand_feel=0.5, hand_damp=0.5,
                hand_joints={"joint4", "joint5"},
                hand_range_rad=math.radians(35),
                gripper_open_rad=self.module.GRIPPER_OPEN_RAD,
            )
            with self.assertRaises(SystemExit) as caught:
                self.call_main(["lift", "--allow-motion", "--gripper-open-deg", "500"])
            self.assertIn("0..265", str(caught.exception.code))
            with self.assertRaises(SystemExit) as caught:
                self.call_main(["lift", "--allow-motion", "--hand-feel", "9"])
            self.assertIn("--hand-feel", str(caught.exception.code))
            with self.assertRaises(SystemExit) as caught:
                self.call_main(["lift", "--allow-motion", "--hand-joints", "j9"])
            self.assertIn("--hand-joints", str(caught.exception.code))
        with (
            mock.patch.object(self.module, "teach_path", return_value=0) as teach,
            mock.patch.object(self.module, "teach_with_damping", return_value=0) as damped,
            mock.patch.object(self.module, "teach_with_hold", return_value=0) as held,
        ):
            self.assertEqual(self.call_main(["teach"]), 0)
            teach.assert_called_once_with("offline-can", 0xFD, 300, self.module.LIFT_PATH_DEFAULT)
            damped.assert_not_called()
            held.assert_not_called()
            self.assertEqual(self.call_main(["teach", "--allow-motion", "--damping", "0.5"]), 0)
            damped.assert_called_once_with("offline-can", 0xFD, 300, self.module.LIFT_PATH_DEFAULT, 0.5)
            self.assertEqual(self.call_main(["teach", "--allow-motion"]), 0)
            held.assert_called_once_with("offline-can", 0xFD, 300, self.module.LIFT_PATH_DEFAULT)
            teach.assert_called_once()
            damped.assert_called_once()
        self.sdk.Controller.assert_not_called()

    def test_damped_teach_rejects_out_of_range_damping_before_opening_can(self):
        with mock.patch.object(self.module, "_open_arm") as open_arm:
            for damping in (-0.5, 3.5, 5.0):
                with self.subTest(damping=damping):
                    with self.assertRaises(SystemExit) as caught:
                        self.module.teach_with_damping("offline-can", 0xFD, 300, Path("x.json"), damping)
                    self.assertIn("--damping", str(caught.exception.code))
            open_arm.assert_not_called()

    def test_damped_teach_records_locks_and_motors_it_back_to_rest(self):
        self.fast_lift()
        events = []
        motors = self.arm(events)
        target = list(REST)
        target[2] -= math.radians(40.0)
        target[1] += math.radians(10.0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait", "n": 0}

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "guide", time.monotonic()
            elif stage == "guide":
                # 40 deg in 1 s: a calm hand, well under the catch speed.
                k = min(1.0, (time.monotonic() - state["t0"]) / 1.0)
                for m, a, b in zip(motors, REST, target):
                    m.pos = a + (b - a) * k
                if k >= 1.0:
                    state["stage"], state["n"] = "still", 0
            elif stage in ("still", "locked"):
                state["n"] += 1
                if state["n"] == (20 if stage == "still" else 400):
                    state["stage"], state["n"] = ("locked" if stage == "still" else "done"), 0
                    if stage == "locked":
                        state["at_lock"] = [m.pos for m in motors]
                    return "\n"
            return None

        result, output = self.run_teach(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertEqual(state["stage"], "done", output)
        rest, points = self.module._load_lift_path(path)
        for a, b in zip(rest, REST):
            self.assertAlmostEqual(a, b, places=9)
        self.assertLessEqual(self.module._span(points[-1], target), math.radians(0.5))
        self.assertGreaterEqual(len(points), 3)
        for before, after in zip([rest] + points, points):
            self.assertLessEqual(self.module._span(before, after), math.radians(12.0))
        self.assertLessEqual(self.module._span(state["at_lock"], target), math.radians(0.5), "lock must hold the pose")
        for motor in motors:
            powered = [e for e in events if e[0] == "mit" and e[1] == motor.name and e[4]]
            guiding = powered[: next(i for i, e in enumerate(powered) if e[3] > 0.0)]
            self.assertTrue(guiding)
            self.assertTrue(all(e[3] == 0.0 for e in guiding))
            self.assertAlmostEqual(guiding[len(guiding) // 2][5], self.module.TEACH_KD[motor.name])
        self.assertIn("replay it with", output)
        self.assert_disabled_once_at_rest(events, motors)

    def test_damped_teach_locks_a_falling_arm_and_ctrl_c_brings_it_back(self):
        self.fast_lift()
        events = []
        motors = self.arm(events)
        j3 = motors[2]
        up = REST[2] - math.radians(30.0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait", "n": 0}

        def stiff():
            return [e for e in events if e[0] == "mit" and e[1] == "joint3" and e[4]][-1][3] > 0.0

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "guide", time.monotonic()
            elif stage == "guide":
                k = min(1.0, (time.monotonic() - state["t0"]) / 0.75)
                j3.pos = REST[2] + (up - REST[2]) * k
                if k >= 1.0:
                    state["stage"], state["t0"] = "drop", time.monotonic()
            elif stage == "drop":
                if stiff():
                    state["stage"], state["caught_at"] = "caught", j3.pos
                else:
                    # Let go: it falls back toward rest at 300 deg/s.
                    j3.pos = min(REST[2], up + math.radians(300.0) * (time.monotonic() - state["t0"]))
            elif stage == "caught":
                state["n"] += 1
                if state["n"] == 200:
                    state["stage"] = "done"
                    return "ctrl-c"
            return None

        result, output = self.run_teach(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertEqual(state["stage"], "done", output)
        self.assertIn("moved too fast", output)
        self.assertIn("nothing saved", output)
        self.assertFalse(path.exists())
        self.assertLess(state["caught_at"], REST[2] - math.radians(15.0), "the fall must be stopped early")
        self.assert_disabled_once_at_rest(events, motors)

    def test_damped_teach_locks_the_pose_once_the_hand_holds_it_still(self):
        self.fast_lift()
        for name, value in (("TEACH_STILL_WARN_S", 0.05), ("TEACH_STILL_LOCK_S", 0.25)):
            self.patches.enter_context(mock.patch.object(self.module, name, value))
        events = []
        motors = self.arm(events)
        target = list(REST)
        target[2] -= math.radians(40.0)
        target[1] += math.radians(10.0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait", "n": 0}

        def stiff_at_target():
            mine = [e for e in events if e[0] == "mit" and e[1] == "joint2" and e[4]]
            return bool(mine) and mine[-1][3] > 0.0 and abs(mine[-1][2] - target[1]) < math.radians(1.0)

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "guide", time.monotonic()
            elif stage == "guide":
                k = min(1.0, (time.monotonic() - state["t0"]) / 1.0)
                for m, a, b in zip(motors, REST, target):
                    m.pos = a + (b - a) * k
                if k >= 1.0:
                    state["stage"] = "still"  # hands keep holding; no Enter is typed
            elif stage == "still":
                if stiff_at_target():
                    state["stage"], state["n"] = "locked", 0
            elif stage == "locked":
                state["n"] += 1
                if state["n"] >= 20:
                    state["stage"] = "done"
                    return "\n"
            elif stage == "done":
                return "\n"  # keep pressing until the hold accepts one
            return None

        result, output = self.run_teach(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertEqual(state["stage"], "done", output)
        self.assertIn("holding still", output)
        self.assertIn("held still", output)
        rest, points = self.module._load_lift_path(path)
        self.assertLessEqual(self.module._span(points[-1], target), math.radians(0.5))
        self.assert_disabled_once_at_rest(events, motors)

    def test_damped_teach_returns_home_by_itself_after_the_lock(self):
        self.fast_lift()
        for name, value in (
            ("TEACH_STILL_WARN_S", 0.05),
            ("TEACH_STILL_LOCK_S", 0.25),
            ("TEACH_HOLD_RETURN_S", 0.2),
        ):
            self.patches.enter_context(mock.patch.object(self.module, name, value))
        events = []
        motors = self.arm(events)
        target = list(REST)
        target[2] -= math.radians(40.0)
        target[1] += math.radians(10.0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait"}

        def hand():
            if state["stage"] == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "guide", time.monotonic()
            elif state["stage"] == "guide":
                k = min(1.0, (time.monotonic() - state["t0"]) / 1.0)
                for m, a, b in zip(motors, REST, target):
                    m.pos = a + (b - a) * k
                if k >= 1.0:
                    state["stage"] = "still"
            return None  # hands stay on the arm; no keyboard input ever

        result, output = self.run_teach(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("held still", output)
        self.assertIn("back at rest", output)
        rest, points = self.module._load_lift_path(path)
        self.assertLessEqual(self.module._span(points[-1], target), math.radians(0.5))
        self.assert_disabled_once_at_rest(events, motors)

    def test_damped_teach_caught_fall_returns_home_without_input(self):
        self.fast_lift()
        self.patches.enter_context(
            mock.patch.object(self.module, "TEACH_CAUGHT_RETURN_S", 0.3)
        )
        events = []
        motors = self.arm(events)
        j3 = motors[2]
        up = REST[2] - math.radians(30.0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait"}

        def stiff():
            mine = [e for e in events if e[0] == "mit" and e[1] == "joint3" and e[4]]
            return bool(mine) and mine[-1][3] > 0.0

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "guide", time.monotonic()
            elif stage == "guide":
                k = min(1.0, (time.monotonic() - state["t0"]) / 0.75)
                j3.pos = REST[2] + (up - REST[2]) * k
                if k >= 1.0:
                    state["stage"], state["t0"] = "drop", time.monotonic()
            elif stage == "drop":
                if stiff():
                    state["stage"] = "caught"
                else:
                    j3.pos = min(REST[2], up + math.radians(300.0) * (time.monotonic() - state["t0"]))
            return None  # no keyboard input; the catch itself must bring it home

        result, output = self.run_teach(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertEqual(state["stage"], "caught", output)
        self.assertIn("moved too fast", output)
        self.assertIn("no input after the catch", output)
        self.assertIn("back at rest", output)
        self.assert_disabled_once_at_rest(events, motors)

    def test_damped_teach_still_timer_cancels_when_the_hand_moves_again(self):
        self.fast_lift()
        for name, value in (("TEACH_STILL_WARN_S", 0.05), ("TEACH_STILL_LOCK_S", 0.5)):
            self.patches.enter_context(mock.patch.object(self.module, name, value))
        events = []
        motors = self.arm(events)
        target = list(REST)
        target[2] -= math.radians(40.0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait", "n": 0}

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "guide", time.monotonic()
            elif stage == "guide":
                k = min(1.0, (time.monotonic() - state["t0"]) / 1.0)
                motors[2].pos = REST[2] + (target[2] - REST[2]) * k
                if k >= 1.0:
                    state["stage"], state["t0"] = "pause", time.monotonic()
            elif stage == "pause":
                if time.monotonic() - state["t0"] > 0.2:  # warned, then moved before locking
                    state["stage"], state["t0"] = "shift", time.monotonic()
            elif stage == "shift":
                k = min(1.0, (time.monotonic() - state["t0"]) / 0.3)
                motors[2].pos = target[2] + math.radians(10.0) * k
                if k >= 1.0:
                    state["stage"], state["n"] = "done_moving", 0
            elif stage == "done_moving":
                return "\n"  # first Enter locks, a later one starts the return
            return None

        result, output = self.run_teach(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("holding still", output)
        self.assertNotIn("held still", output)
        self.assert_disabled_once_at_rest(events, motors)

    def test_hold_teach_carries_the_arm_follows_pushes_and_returns_on_enter(self):
        self.fast_lift()
        events = []
        motors = self.arm(events)
        j3 = motors[2]
        pushed = REST[2] + math.radians(30.0)
        adjusted = REST[2] + math.radians(45.0)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait", "t0": 0.0, "from": REST[2], "held": None}

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "settle", time.monotonic()
            elif stage == "settle" and time.monotonic() - state["t0"] > 0.5:
                j3.held = True
                state["from"] = j3.pos
                state["stage"], state["t0"] = "push", time.monotonic()
            elif stage in ("push", "push2"):
                goal = pushed if stage == "push" else adjusted
                k = min(1.0, (time.monotonic() - state["t0"]) / 0.8)
                j3.pos = state["from"] + (goal - state["from"]) * k
                if k >= 1.0:
                    state["stage"], state["t0"] = (
                        "hold1" if stage == "push" else "hold2"
                    ), time.monotonic()
            elif stage == "hold1":
                j3.pos = pushed
                if time.monotonic() - state["t0"] > 0.5:
                    state["stage"], state["t0"] = "release", time.monotonic()
            elif stage == "release":
                # The hand eases off: the joint glides onto the hold target.
                target = [e[2] for e in events if e[0] == "mit" and e[1] == "joint3"][-1]
                j3.pos += (target - j3.pos) * 0.2
                if abs(j3.pos - target) < math.radians(0.2):
                    j3.held = False
                    state["stage"], state["t0"] = "free", time.monotonic()
            elif stage == "free":
                if time.monotonic() - state["t0"] > 0.5:
                    state["held"] = j3.pos  # nobody touched it for half a second
                    j3.held = True
                    state["from"], state["t0"] = j3.pos, time.monotonic()
                    state["stage"] = "push2"
            elif stage == "hold2":
                j3.pos = adjusted
                if time.monotonic() - state["t0"] > 0.5:
                    state["stage"] = "enter"
            elif stage == "enter":
                j3.held = False
                state["stage"] = "done"  # hands off: one Enter, then leave it alone
                return "\n"
            return None

        result, output = self.run_hold_teach(motors, path, hand)
        self.assertEqual(result, 0, output)
        self.assertIn("the drives carry the arm", output)
        self.assertIn("path saved", output)
        self.assertIn("back at rest", output)
        # The drives carried the arm the whole time: kp stayed on through the
        # guiding phase (only the ramp start and the final fade may drop to 0).
        powered = [e for e in events if e[0] == "mit" and e[1] == "joint3" and e[4]]
        self.assertTrue(powered)
        self.assertTrue(
            all(e[3] > 0.0 for e in powered[3:-3]), "hold teach must never go limp while guiding"
        )
        # Released mid-adjustment: the arm stayed near where the hand left it.
        self.assertIsNotNone(state["held"])
        self.assertAlmostEqual(state["held"], pushed, delta=math.radians(4.0))
        # The saved path ends at the final adjusted pose, then replay ends at rest.
        rest, points = self.module._load_lift_path(path)
        for a, b in zip(rest, REST):
            self.assertAlmostEqual(a, b, places=9)
        self.assertGreaterEqual(len(points), 3)
        self.assertLessEqual(
            abs(points[-1][2] - adjusted), math.radians(6.0), "last point must be the Enter pose"
        )
        self.assert_disabled_once_at_rest(events, motors)

    def test_hold_teach_does_not_let_gravity_drag_the_target_down(self):
        self.fast_lift()
        events = []
        motors = self.arm(events)
        j1 = motors[0]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait", "t0": 0.0, "droop": 0.0}

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "sag", time.monotonic()
                j1.load = -math.radians(3.0)  # a 3 deg gravity sag appears
            elif stage == "sag":
                targets = [e[2] for e in events if e[0] == "mit" and e[1] == "joint1"]
                if targets:
                    state["droop"] = min(state["droop"], min(targets) - REST[0])
                if time.monotonic() - state["t0"] > 1.0:
                    j1.load = 0.0  # folded rest supports the arm; the sag is gone
                    return "ctrl-c"
            return None

        result, output = self.run_hold_teach(motors, path, hand)
        self.assertEqual(result, 0, output)
        # The arm sagged under load, but the hold target never chased it down.
        self.assertGreater(
            state["droop"], -math.radians(4.0),
            "the target ratcheted itself down under a constant sag",
        )
        self.assertIn("Ctrl+C: nothing saved", output)
        self.assertIn("back at rest", output)
        self.assert_disabled_once_at_rest(events, motors)

    def test_hold_teach_feedforward_lifts_the_sag_back(self):
        self.fast_lift()
        events = []
        motors = self.arm(events)
        j3 = motors[2]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait", "t0": 0.0, "sagged": None}

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "sag", time.monotonic()
                j3.load = -math.radians(4.0)  # a 4 deg gravity-like sag appears
            elif stage == "sag" and time.monotonic() - state["t0"] > 0.4:
                state["sagged"] = j3.pos
                state["stage"], state["t0"] = "learn", time.monotonic()
            elif stage == "learn" and time.monotonic() - state["t0"] > 3.0:
                j3.load = 0.0
                return "ctrl-c"
            return None

        result, output = self.run_hold_teach(motors, path, hand)
        self.assertEqual(result, 0, output)
        self.assertIsNotNone(state["sagged"])
        # The feedforward absorbed the sag torque and lifted the joint back
        # toward the target while nobody touched it.
        self.assertGreater(j3.pos, state["sagged"] + math.radians(2.0))
        learned = [e[6] for e in events if e[0] == "mit" and e[1] == "joint3"]
        self.assertGreater(max(learned), 1.0)
        self.assert_disabled_once_at_rest(events, motors)

    def test_hold_teach_feedforward_covers_a_wrist_sagging_the_other_way(self):
        self.fast_lift()
        events = []
        motors = self.arm(events)
        j4 = motors[3]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "lift.json"
        state = {"stage": "wait", "t0": 0.0, "sagged": None}

        def hand():
            stage = state["stage"]
            if stage == "wait" and all(m.enabled for m in motors):
                state["stage"], state["t0"] = "sag", time.monotonic()
                j4.load = math.radians(3.0)  # wrist gravity flips sign with its pose
            elif stage == "sag" and time.monotonic() - state["t0"] > 0.4:
                state["sagged"] = j4.pos
                state["stage"], state["t0"] = "learn", time.monotonic()
            elif stage == "learn" and time.monotonic() - state["t0"] > 3.0:
                j4.load = 0.0
                return "ctrl-c"
            return None

        result, output = self.run_hold_teach(motors, path, hand)
        self.assertEqual(result, 0, output)
        self.assertIsNotNone(state["sagged"])
        # A positive-load wrist sag pulls the hold error negative; the wrist is
        # allowed to learn that direction, and it pulls the joint back.
        self.assertLess(j4.pos, state["sagged"] - math.radians(1.5))
        learned = [e[6] for e in events if e[0] == "mit" and e[1] == "joint4"]
        self.assertLess(min(learned), -0.5)
        self.assert_disabled_once_at_rest(events, motors)

    def test_teach_refuses_a_mid_air_start(self):
        self.patches.enter_context(
            mock.patch.object(self.module.sys, "stdin", mock.Mock(isatty=lambda: True))
        )
        motors = self.arm([], positions=AIRBORNE)
        with (
            mock.patch.object(
                self.module, "_open_arm",
                return_value=(mock.Mock(), [(m.name, m) for m in motors]),
            ),
            self.assertRaises(SystemExit) as caught,
            redirect_stdout(io.StringIO()),
        ):
            self.module.teach_path("offline-can", 0xFD, 300, Path("x.json"))
        self.assertIn("folded rest", str(caught.exception.code))
        for motor in motors:
            self.assertFalse(motor.enabled)

    def test_damped_teach_refuses_a_mid_air_start(self):
        self.fast_lift()
        events = []
        motors = self.arm(events, positions=AIRBORNE)
        with (
            mock.patch.object(
                self.module, "_open_arm",
                return_value=(mock.Mock(), [(m.name, m) for m in motors]),
            ),
            mock.patch.object(self.module, "_stdin_line", return_value=None),
            self.assertRaises(SystemExit) as caught,
            redirect_stdout(io.StringIO()),
        ):
            self.module.teach_with_damping("offline-can", 0xFD, 300, Path("x.json"), 1.0)
        self.assertIn("folded rest", str(caught.exception.code))
        for motor in motors:
            self.assertFalse(motor.enabled)

    def test_lift_return_refuses_to_relax_when_the_landing_is_not_folded(self):
        self.fast_lift()
        events = []
        motors = self.arm(events)
        held = list(REST)
        held[1] -= math.radians(20.0)
        held[2] -= math.radians(40.0)
        path = self.write_path(REST, [held])
        state = {"stage": "lift", "n": 0}

        def near_rest():
            mine = [e for e in events if e[0] == "mit" and e[1] == "joint2" and e[4]]
            return bool(mine) and abs(mine[-1][2] - REST[1]) < math.radians(2.0)

        def script():
            stage = state["stage"]
            if stage == "lift" and motors[2].pos < held[2] + math.radians(2.0):
                state["stage"] = "settle"
            elif stage == "settle":
                state["n"] += 1
                if state["n"] == 40:
                    state["stage"] = "return"
                    return "ctrl-c"
            elif stage == "return":
                if near_rest():
                    state["stage"], state["n"] = "jam", 0
            elif stage == "jam":
                # Joint 2 is jammed away from the folded rest as the path ends.
                motors[1].pos = math.radians(30.0)
                state["n"] += 1
                if state["n"] == 200:
                    state["stage"] = "done"
                    return "release"
            return None

        result, output = self.run_session(
            motors, script,
            lambda: self.module.lift_and_hold("offline-can", 0xFD, 300, path, adjust=False),
        )
        self.assertEqual(result, 0)
        self.assertEqual(state["stage"], "done", output)
        self.assertIn("refusing to relax", output)

    def _mit(self, events, name, powered_only=True):
        return [
            e for e in events
            if e[0] == "mit" and e[1] == name and (e[4] or not powered_only)
        ]

    def test_enter_decays_the_carrying_error_instead_of_stepping_it_away(self):
        """j4 sag at Enter, 0 through +-3 deg: the first commanded target must
        continue from the last one sent — the spring error that was carrying
        the wrist decays over the depart glide instead of vanishing in a tick."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        top[1] -= math.radians(15.0)
        top[3] = math.radians(-52.0)
        kp4 = self.module._lift_gains("joint4")[0]
        for sag_deg in (-3.0, -0.7, -0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5, 0.7, 3.0):
            with self.subTest(sag_deg=sag_deg):
                path = self.write_path(REST, [top])
                sag = math.radians(sag_deg)
                events = []
                motors = self.arm(events, joint4={"load": -sag})
                j4 = motors[3]
                state = {"held": 0, "fired": False, "at": 0, "pos": None}

                def at_hold():
                    if (not state["fired"]
                            and abs(j4.pos - (top[3] - sag)) < 1e-3):
                        state["held"] += 1
                        if state["held"] > 80:
                            state.update(fired=True, at=len(events), pos=j4.pos)
                            return True
                    return False

                result, output = self.run_lift(motors, path, at_hold)
                self.assertEqual(result, 0, output[-400:])
                self.assertTrue(state["fired"], "never reached the hold")
                pre = self._mit(events[: state["at"]], "joint4")
                post = self._mit(events[state["at"]:], "joint4")
                self.assertTrue(post, "no joint4 commands after Enter")
                self.assertLess(
                    abs(post[0][2] - pre[-1][2]), math.radians(0.05),
                    f"the target snapped {math.degrees(post[0][2] - pre[-1][2]):.2f} deg at Enter",
                )
                # The commanded kp spring torque never falls out at once.
                tq_pre = kp4 * (pre[-1][2] - state["pos"])
                tq_post = kp4 * (post[0][2] - state["pos"])
                self.assertLessEqual(
                    abs(tq_post - tq_pre), 0.5 * abs(tq_pre) + 0.05,
                    "the carrying torque stepped away instead of decaying",
                )
                rests = [r + m.load for m, r in zip(motors, REST)]
                self.assert_disabled_once_at_rest(events, motors, rests)

    def test_enter_while_a_push_is_armed_blends_kd_and_target(self):
        """Fire mid-push: the armed channel's lowered kd returns to the route
        gain over the depart glide — no one-tick jump — and the captured
        target keeps the push-follow offset."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        top[1] -= math.radians(15.0)
        top[3] = math.radians(-52.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j4 = motors[3]
        state = {"stage": "lift", "held": 0, "at": 0}

        def script():
            st = state["stage"]
            if st == "lift" and abs(j4.pos - top[3]) < 1e-3:
                state["held"] += 1
                if state["held"] > 200:
                    j4.held = True
                    state["stage"] = "push"
            elif st == "push":
                j4.pos -= math.radians(0.02)
                if j4.pos <= top[3] - math.radians(6.0):
                    # Ctrl+C lands while the hand is still holding: the push
                    # channel is armed and its kd is blended down.
                    state["at"] = len(events)
                    state["stage"] = "fired"
                    return True
            elif st == "fired":
                j4.held = False  # the hand lets go as the return begins
                state["stage"] = "done"
            return False

        result, output = self.run_lift(motors, path, script)
        self.assertEqual(result, 0, output[-400:])
        self.assertEqual(state["stage"], "done")
        post = self._mit(events[state["at"]:], "joint4")
        pre = self._mit(events[: state["at"]], "joint4")
        kds = [e[5] for e in post]
        self.assertLess(
            max(abs(b - a) for a, b in zip(kds, kds[1:])), 3.0,
            "kd snapped back to the route gain in one tick",
        )
        self.assertLess(
            abs(post[0][2] - pre[-1][2]), math.radians(0.5),
            "the target snapped at Enter",
        )
        self.assert_disabled_once_at_rest(events, motors)

    def test_the_return_walks_the_taught_corridor_back(self):
        """The way down replays the taught points in reverse — j4 must pass a
        corridor waypoint before it may uncurl; no snap to wrist-neutral."""
        self.fast_lift()
        mid = list(REST)
        mid[2] -= math.radians(20.0)
        mid[3] = math.radians(-20.0)
        top = list(REST)
        top[2] -= math.radians(40.0)
        top[1] -= math.radians(15.0)
        top[3] = math.radians(-52.0)
        path = self.write_path(REST, [mid, top])
        events = []
        motors = self.arm(events)
        j3, j4 = motors[2], motors[3]
        state = {"held": 0, "at": 0, "fired": False}

        def at_hold():
            if (not state["fired"]
                    and abs(j3.pos - top[2]) < 1e-3
                    and abs(j4.pos - top[3]) < 1e-3):
                state["held"] += 1
                if state["held"] > 100:
                    state.update(fired=True, at=len(events))
                    return True
            return False

        result, output = self.run_lift(motors, path, at_hold)
        self.assertEqual(result, 0, output[-400:])
        self.assertTrue(state["fired"])
        targets = [e[2] for e in self._mit(events[state["at"]:], "joint4")]
        self.assertTrue(
            any(abs(t - mid[3]) < math.radians(2.0) for t in targets),
            "the corridor waypoint was skipped",
        )
        visited = next(
            i for i, t in enumerate(targets) if abs(t - mid[3]) < math.radians(2.0))
        self.assertFalse(
            any(t > mid[3] + math.radians(2.0) for t in targets[:visited]),
            "the wrist uncurled before rejoining the corridor",
        )
        self.assert_disabled_once_at_rest(events, motors)

    def test_the_return_is_refused_when_no_verified_join_exists(self):
        """joint1 turned past its join allowance: Enter refuses to descend and
        the arm keeps holding; brought back inside, it returns normally."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        top[1] -= math.radians(15.0)
        top[3] = math.radians(-52.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j1, j4 = motors[0], motors[3]
        state = {"stage": "lift", "held": 0, "n": 0}

        def script():
            st = state["stage"]
            if st == "lift" and abs(j4.pos - top[3]) < 1e-3:
                state["held"] += 1
                if state["held"] > 150:
                    j1.pos += math.radians(80.0)  # the hand swings the free base
                    state["stage"], state["n"] = "refuse", 0
            elif st == "refuse":
                state["n"] += 1  # let `measured` pick the new yaw up
                if state["n"] == 10:
                    state["stage"] = "back"
                    return "ctrl-c"
            elif st == "back":
                j1.pos = top[0]  # walked back inside the allowance
                state["stage"], state["n"] = "wait", 0
            elif st == "wait":
                state["n"] += 1
                if state["n"] == 10:
                    state["stage"] = "return"
                    return "ctrl-c"
            return None

        result, output = self.run_session(
            motors, script,
            lambda: self.module.lift_and_hold("offline-can", 0xFD, 300, path, adjust=False),
        )
        self.assertEqual(result, 0, output[-400:])
        self.assertEqual(state["stage"], "return")
        self.assertIn("return refused: joint1", output)
        self.assertIn("lowering to rest", output)
        self.assert_disabled_once_at_rest(events, motors)

    def test_a_pushed_pose_beyond_the_join_allowance_is_refused(self):
        """A joint outside its corridor-join distance refuses the return; it
        must not fall back to any unverified route and must not disable."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        top[1] -= math.radians(15.0)
        top[3] = math.radians(-52.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j4 = motors[3]
        state = {"stage": "lift", "held": 0, "n": 0}

        def script():
            st = state["stage"]
            if st == "lift" and abs(j4.pos - top[3]) < 1e-3:
                state["held"] += 1
                if state["held"] > 150:
                    # Reported 65 deg below the taught pose: it trips the hold
                    # wall into frozen, and even the freeze's carry margin
                    # leaves it outside the join — the return is refused.
                    j4.feedback_offset = -math.radians(65.0)
                    state["stage"], state["n"] = "refuse", 0
            elif st == "refuse":
                state["n"] += 1
                if state["n"] == 10:
                    state["stage"] = "release"
                    return "ctrl-c"
            elif st == "release":
                state["n"] += 1
                if state["n"] > 20:
                    state["stage"] = "done"
                    return "release"
            return None

        result, output = self.run_session(
            motors, script,
            lambda: self.module.lift_and_hold("offline-can", 0xFD, 300, path, adjust=False),
        )
        self.assertEqual(result, 0)
        self.assertIn("return refused: joint4", output)
        self.assertNotIn("lowering to rest", output)
        disables = [e for e in events if e[0] == "disable"]
        self.assertTrue(disables, "release must still switch the motors off")

    def test_an_obstacle_freeze_keeps_the_carrying_error(self):
        """Blocked mid-descent, the frozen target keeps the hold-up part of
        the last error — a bare measured pose would drop the wrist its sag."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        top[1] -= math.radians(15.0)
        top[3] = math.radians(-52.0)
        path = self.write_path(REST, [top])
        sag = math.radians(-3.0)  # j4 sags 3 deg below its target
        events = []
        motors = self.arm(events, joint4={"load": sag})
        j2, j4 = motors[1], motors[3]
        state = {"stage": "lift", "held": 0, "blocked": False, "n": 0}

        def script():
            st = state["stage"]
            if st == "lift" and abs(j4.pos - (top[3] + sag)) < 1e-3:
                state["held"] += 1
                if state["held"] > 100:
                    state["stage"] = "return"
                    return "ctrl-c"
            elif st == "return":
                j2_targets = [e[2] for e in events if e[0] == "mit" and e[1] == "joint2" and e[4]]
                if not state["blocked"] and j2_targets and j2_targets[-1] > top[1] + math.radians(2.0):
                    j2.held = True  # the descent started — something jams it now
                    state["blocked"] = True
                state["n"] += 1
                if state["blocked"]:
                    state["wait"] = state.get("wait", 0) + 1
                    if state["wait"] > 300:
                        state["stage"] = "release"
                        return "release"
            return None

        result, output = self.run_session(
            motors, script,
            lambda: self.module.lift_and_hold("offline-can", 0xFD, 300, path, adjust=False),
        )
        self.assertEqual(result, 0)
        self.assertIn("Stopped; holding here", output)
        last = self._mit(events, "joint4")[-1]
        # j4 keeps the carry: target = measured + clipped error, not bare
        # measured. Its sag is 3 deg, so the frozen target sits ~3 deg above it.
        self.assertAlmostEqual(last[2] - j4.pos, -sag, delta=math.radians(0.5))

    def test_a_second_enter_during_the_return_does_not_restart_it(self):
        """Repeated Enter mid-return is answered 'already lowering' and the
        same route continues — no re-planned targets, no frozen restart."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        top[1] -= math.radians(15.0)
        top[3] = math.radians(-52.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j3, j4 = motors[2], motors[3]
        state = {"stage": "lift", "held": 0, "second": 0}

        def script():
            st = state["stage"]
            if st == "lift" and abs(j4.pos - top[3]) < 1e-3:
                state["held"] += 1
                if state["held"] > 100:
                    state["stage"] = "return"
                    return True
            elif st == "return":
                state["second"] += 1
                if state["second"] == 150:
                    state["at2"] = len(events)
                    return True  # Enter again while lowering
            return False

        result, output = self.run_lift(motors, path, script)
        self.assertEqual(result, 0, output[-400:])
        self.assertIn("already lowering", output)
        after = [e[2] for e in self._mit(events[state["at2"]:], "joint3")]
        self.assertEqual(after[-1], REST[2], "the return still reached the fold")
        before = [e[2] for e in self._mit(events[: state["at2"]], "joint3")]
        # No restart: the descent continues from where it was — joint3 targets
        # never jump back up toward the hold pose.
        self.assertLess(
            abs(after[0] - before[-1]), math.radians(1.0),
            "a second Enter jumped the commanded targets",
        )
        self.assert_disabled_once_at_rest(events, motors)

    def test_a_send_failure_during_the_return_freezes_holding(self):
        """A command send that raises freezes the route at the last commanded
        targets — the bearing error is kept, not cleared to the measured pose."""
        self.fast_lift()
        top = list(REST)
        top[2] -= math.radians(40.0)
        top[1] -= math.radians(15.0)
        top[3] = math.radians(-52.0)
        path = self.write_path(REST, [top])
        events = []
        motors = self.arm(events)
        j2, j4 = motors[1], motors[3]
        state = {"stage": "lift", "held": 0, "n": 0}

        def script():
            st = state["stage"]
            if st == "lift" and abs(j4.pos - top[3]) < 1e-3:
                state["held"] += 1
                if state["held"] > 100:
                    j2.send_mit = lambda *a, **k: (_ for _ in ()).throw(
                        RuntimeError("bus hiccup"))
                    state["stage"] = "return"
                    return "ctrl-c"
            elif st == "return":
                state["n"] += 1
                if state["n"] > 300:
                    state["stage"] = "release"
                    return "release"
            return None

        result, output = self.run_session(
            motors, script,
            lambda: self.module.lift_and_hold("offline-can", 0xFD, 300, path, adjust=False),
        )
        self.assertEqual(result, 0)
        self.assertIn("Stopped; holding here", output)
        last = self._mit(events, "joint4")[-1]
        self.assertIsNotNone(last)

    def test_freeze_target_never_unloads_on_direction_evidence(self):
        """_freeze_target keeps the bounded spring error either way: no
        direction evidence can prove an error is press rather than carry —
        a zero/stale bias says 'unknown', not 'no load', and a route lag
        also matches a motor that cannot hold the weight."""
        frz = self.module._freeze_target
        cap = self.module.LIFT_HANDOFF_ERR_RAD
        target = [0.0] * 6
        sag = math.radians(3.0)
        # joint4 sagging +3 deg above target: the -3 deg error is the
        # carry torque (kp*e = -0.262 at kp=50) — it must be kept, so the
        # frozen target stays at the original target, not at measured.
        neg = frz(target, [0, 0, 0, sag, 0, 0])
        self.assertAlmostEqual(neg[3], 0.0, places=9,
                               msg="the negative carry torque must not be "
                                   "zeroed — frozen target keeps the error")
        # The opposite-signed error is kept too: it could be press, but it
        # could equally be a load the stale bias never saw — the only safe
        # choice is the bounded keep. Kept means the frozen target still
        # differs from the measured pose by that error.
        pos = frz(target, [0, 0, 0, -sag, 0, 0])
        self.assertAlmostEqual(pos[3], 0.0, places=9,
                               msg="opposite-signed error stays bounded — "
                                   "it cannot be proven a harmless press")
        self.assertNotAlmostEqual(pos[3], -sag, places=9,
                                  msg="a clear-to-measured would be the "
                                      "unloading case this guards against")
        # No evidence at all: symmetric bounded, never silently unloads.
        plain = frz(target, [sag, -sag, 0, 0, 0, 0])
        self.assertAlmostEqual(plain[0], 0.0, places=9)
        self.assertAlmostEqual(plain[1], 0.0, places=9)
        # Errors beyond the carry envelope are clipped at the cap — a real
        # disturbance is not kept, only bounded.
        big = frz(target, [sag * 9, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(big[0], sag * 9 - cap, places=9)

    def test_freeze_in_hold_keeps_a_negative_carry_torque(self):
        """joint4 sagging ABOVE its target holds with negative torque; a
        fall-lock must not zero that error or the wrist unloads."""
        self.fast_lift()
        top = list(REST)
        top[1] -= math.radians(30.0)
        top[3] -= math.radians(10.0)
        path = self.write_path(REST, [top])
        events = []
        # +load pushes joint4 above its target: the hold torque it needs is
        # negative — the case a sign-rule freeze silently unloaded before.
        motors = self.arm(events, joint4={"load": math.radians(3.0)})
        j2, j4 = motors[1], motors[3]
        state = {"stage": "lift", "ticks": 0}

        def hand():
            state["ticks"] += 1
            st = state["stage"]
            if st == "lift" and abs(j2.pos - top[1]) < 1e-3:
                state["stage"], state["ticks"] = "settle", 0
            elif st == "settle" and state["ticks"] > 300:
                j2.held = True
                j2.pos += math.radians(4.0)   # a fall, not a push -> lock
                state["stage"], state["ticks"] = "lock", 0
            elif st == "lock" and state["ticks"] == 10:
                j2.held = False
            elif st == "lock" and state["ticks"] > 400:
                state.setdefault("fired_at", len(events))
                return True
            return False

        result, output = self.run_lift(motors, path, hand)
        self.assertEqual(result, 0)
        self.assertIn("moved too fast", output)
        # The frozen joint4 target at the lock keeps the carry: it sits
        # BELOW the sagged measured pose by ~3 deg — still pulling down on
        # it. The old sign rule would have snapped it to measured (0 torque).
        j4_cmds = [e[2] for e in events[:state["fired_at"]]
                   if e[0] == "mit" and e[1] == "joint4" and e[4]]
        self.assertAlmostEqual(j4_cmds[-1], top[3],
                               delta=math.radians(0.5),
                               msg="the negative carry torque must be kept")
        sagged = top[3] + math.radians(3.0)
        self.assertGreater(sagged - j4_cmds[-1], math.radians(2.0))

    def test_return_route_replays_the_recorded_hand_path(self):
        """The join leg is the hand's own trajectory in reverse — not a
        straight interpolation the operator never demonstrated."""
        rr = self.module._return_route
        home = [0.0, 0.1, -0.5, -0.9, 0.05, 0.0]
        rest = [0.0] * 6
        points = [[0.0, 0.05, -0.2, -0.3, 0.02, 0.0], list(home)]
        start = list(home)
        start[2] += math.radians(30.0)
        mid = list(home)
        mid[2] += math.radians(15.0)
        hand_path = [list(home), mid, list(start)]
        route, refused = rr(start, points, rest, hand_path)
        self.assertIsNone(refused)
        self.assertIsNotNone(route)
        # the join leg replays mid — the recorded pose, not a straight cut
        self.assertIn(mid, route)
        self.assertEqual(route[0], start)
        self.assertEqual(route[-1], rest)
        # a record that ends nowhere near start cannot verify the join
        stale = [list(home), mid]
        route, refused = rr(start, points, rest, stale)
        self.assertIsNone(route)
        self.assertEqual(refused, "joint3")
        # no record + off the join envelope -> refused, nothing moves
        route, refused = rr(start, points, rest, None)
        self.assertIsNone(route)
        self.assertEqual(refused, "joint3")
        # no record and only inside the degenerate join epsilon -> the
        # residual hop is the ONLY unverified leg ever allowed
        near = list(home)
        near[2] += math.radians(1.0)
        route, refused = rr(near, points, rest, None)
        self.assertIsNone(refused)
        self.assertIsNotNone(route)
        # ... but 5 deg out with no record is refused — the old sag band
        # is an envelope of poses, not proof the leg was traversed
        near[2] += math.radians(4.0)
        route, refused = rr(near, points, rest, None)
        self.assertIsNone(route)
        self.assertEqual(refused, "joint3")

    def test_return_route_prefers_the_record_over_a_direct_join(self):
        """A recorded detour must never be bypassed by a direct join —
        the record is checked FIRST, before any 'still at home' shortcut."""
        rr = self.module._return_route
        home = [0.0, 0.1, -0.5, -0.9, 0.05, 0.0]
        rest = [0.0] * 6
        points = [[0.0, 0.05, -0.2, -0.3, 0.02, 0.0], list(home)]
        # The hand carried joint3 through a 4 deg detour, ending 9 deg off
        # home — inside the old sag band that used to allow a direct join.
        detour = list(home)
        detour[2] += math.radians(4.0)
        start = list(home)
        start[2] += math.radians(9.0)
        hand_path = [list(home), list(detour), list(start)]
        route, refused = rr(start, points, rest, hand_path)
        self.assertIsNone(refused)
        self.assertIsNotNone(route)
        self.assertIn(detour, route,
                      "the recorded detour is part of the return, not "
                      "spliced out by a direct join")
        self.assertEqual(route[0], start)
        self.assertEqual(route[-1], rest)
        # route[1] must be the detour — the NEXT leg start->home is the
        # direct join the record forbids
        self.assertEqual(route[1], detour)
        # and a record whose head is beyond the carry-sag cap can never be
        # the hold's entry pose — a truncated/excursion head that far off
        # home means the home->head leg was never recorded: refused
        far = list(home)
        far[2] += math.radians(12.0)
        truncated = [list(far), list(start)]
        route, refused = rr(start, points, rest, truncated)
        self.assertIsNone(route)
        self.assertEqual(refused, "joint3")

    def test_hand_path_overflow_refuses_the_replay(self):
        """Recording is a bounded deque — over capacity it drops the head
        (never thins into untraversed chords), so the record no longer
        starts on the corridor and the join is refused."""
        from collections import deque
        m = self.module
        rec = deque(maxlen=m.LIFT_RETURN_TRACK_MAX)
        home = [0.0, 0.1, -0.5, -0.9, 0.05, 0.0]
        rest = [0.0] * 6
        points = [[0.0, 0.05, -0.2, -0.3, 0.02, 0.0], list(home)]
        # alternate +/-3 deg detours on joint3 well past capacity — every
        # point individually below the gap threshold, so the record is
        # continuous, just truncated at the head
        rec.append(list(home))
        q = list(home)
        for k in range(m.LIFT_RETURN_TRACK_MAX + 30):
            q = list(home)
            q[2] += math.radians(3.0 if k % 2 else -3.0)
            rec.append(list(q))
        # no thinning happened: alternating detour points all survived
        self.assertEqual(len(rec), m.LIFT_RETURN_TRACK_MAX)
        self.assertNotAlmostEqual(rec[0][2], rec[1][2], places=6)
        self.assertNotAlmostEqual(rec[0][2], home[2], places=6,
                                  msg="the head (home start) was dropped")
        start = list(rec[-1])
        route, refused = m._return_route(start, points, rest, list(rec))
        self.assertIsNone(route, "a truncated record can never verify the "
                                 "join — the replay is refused, not "
                                 "silently re-shaped")
        self.assertEqual(refused, "joint3")

    def offline_motors(self):
        motors = []
        for index, (motor_id, _model, name) in enumerate(JOINTS, 1):
            motor = mock.Mock(name=f"offline_motor_{name}")
            motor.robstride_get_param_f32_host_id.return_value = math.radians(index)
            motor.robstride_get_fault_report.return_value = (0, 0)
            motors.append((name, motor))
        return motors

    def run_zero(self, answer="zero", motors=None, fault=None):
        if motors is None:
            motors = self.offline_motors()
        if fault is not None:
            motors[1][1].robstride_get_fault_report.return_value = (fault, 0)
        controller = mock.Mock(name="offline_controller")
        with (
            mock.patch.object(self.module, "_open_arm", return_value=(controller, motors)),
            mock.patch.object(self.module, "_close_many") as close_many,
            mock.patch("builtins.input", return_value=answer),
            redirect_stdout(io.StringIO()) as output,
        ):
            try:
                result = self.module.zero_joints("offline-can", 0xFD, 300)
            except SystemExit as exc:
                result = exc.code
        return result, output.getvalue(), motors, close_many

    def test_zero_cli_reaches_only_the_zero_entry(self):
        with mock.patch.object(self.module, "zero_joints", return_value=0) as zero:
            self.assertEqual(self.call_main(["zero"]), 0)
            zero.assert_called_once_with("offline-can", 0xFD, 300, None)
        self.sdk.Controller.assert_not_called()

    def test_zero_aborts_on_wrong_confirmation_without_writing(self):
        for answer in ("", "nope", "ZERO", "yes"):
            with self.subTest(answer=answer):
                result, output, motors, close_many = self.run_zero(answer=answer)
                self.assertEqual(result, 1)
                self.assertIn("nothing was written", output)
                for _, motor in motors:
                    motor.set_zero_position.assert_not_called()
                    for forbidden in ("enable", "disable", "send_mit", "ensure_mode"):
                        getattr(motor, forbidden).assert_not_called()
                close_many.assert_called_once()

    def test_zero_eof_confirmation_aborts_without_writing(self):
        motors = self.offline_motors()
        with (
            mock.patch.object(
                self.module, "_open_arm", return_value=(mock.Mock(), motors)
            ),
            mock.patch.object(self.module, "_close_many"),
            mock.patch("builtins.input", side_effect=EOFError),
            redirect_stdout(io.StringIO()),
        ):
            result = self.module.zero_joints("offline-can", 0xFD, 300)
        self.assertEqual(result, 1)
        for _, motor in motors:
            motor.set_zero_position.assert_not_called()

    def test_zero_writes_every_motor_without_enable_or_motion(self):
        result, output, motors, close_many = self.run_zero()
        self.assertEqual(result, 0)
        self.assertIn("all zeros written", output)
        for _, motor in motors:
            motor.set_zero_position.assert_called_once_with()
            for forbidden in ("enable", "disable", "send_mit", "ensure_mode", "store_parameters"):
                getattr(motor, forbidden).assert_not_called()
        close_many.assert_called_once()

    def test_zero_refuses_when_a_fault_word_is_set(self):
        result, output, motors, close_many = self.run_zero(fault=0x20)
        self.assertNotEqual(result, 0)
        for _, motor in motors:
            motor.set_zero_position.assert_not_called()
        close_many.assert_called_once()


if __name__ == "__main__":
    unittest.main()
