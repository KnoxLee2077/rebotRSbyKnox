"""Gripper command tests — official state machine semantics.

The driver keeps the official open/close state machine; retained safety
additions are angle_open = the MEASURED jaw travel so commands stay
inside the physical end-stop, the 20261110 frame safety (_grip_locked /
_grip_offset wrap fix, exercised via _send_gripper_mit here), and the
position-target slew limit (_grip_rate rad/s). These tests cover:
POSITION ramps the command toward the clipped target, the MIT egress
clips pos to [_open_lo, _open_hi], and the CLOSING state transitions
hold/empty as specified.
"""

import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference" / "reBot-DevArm-Grasp"))

from drivers.robot.grasp_driver import GraspDriver  # noqa: E402


def _driver():
    """Bare driver carrying only the fields gripper_tick touches."""
    d = GraspDriver.__new__(GraspDriver)
    d._state_lock = threading.Lock()
    d._state = d._STATE_POSITION
    d._target_pos = 0.0
    d._start_pos = 0.0
    d._contact_pos = 0.0
    d._position_reached = False
    d._grasp_result = None
    d._open_lo = 0.0
    d._open_hi = 2.21        # 0.98 * 2.255 measured
    d._kp_move = 5.0
    d._kd_move = 1.0
    d._arrive_tol = 0.12
    d._kd_close = 0.5
    d._close_torque = -1.5
    d._hold_torque = -0.3
    d._startup_dist = 0.3
    d._stall_vel = 0.05
    d._hard_stop_angle = 0.05
    d._open_sign = 1.0
    d._close_sign = -1.0
    d._last_gripper_state = None
    d._grip_cmd_pos = None
    d._grip_rate = 3.0
    d._grip_locked = None
    d._grip_offset = 0.0
    d.sent = []
    d._send_gripper_mit = lambda pos, vel=0.0, kp=0.0, kd=0.0, tau=0.0: d.sent.append(
        (pos, vel, kp, kd, tau))
    d._meas = [0.0, 0.0]
    d._read_gripper_state_cached = lambda: (d._meas[0], d._meas[1], 0.0)
    return d


class TestGripperSafety(unittest.TestCase):
    def test_position_command_slews_to_target(self):
        """POSITION ramps at _grip_rate, then sits on the clipped target."""
        d = _driver()
        d._set_position_target(2.0)
        d.gripper_tick(0.002)
        self.assertLess(d.sent[-1][0], 2.0)   # slew: first step is small
        for _ in range(2000):
            d.gripper_tick(0.002)
            if d.sent[-1][0] == 2.0:
                break
        self.assertAlmostEqual(d.sent[-1][0], 2.0)

    def test_egress_clip(self):
        """The real _send_gripper_mit clips pos to [_open_lo, _open_hi]."""
        d = _driver()
        del d._send_gripper_mit  # restore the real method
        d._tau_max = 1.5
        wire = []
        d._gripper_group = SimpleNamespace(
            send_mit=lambda pos, vel, kp, kd, tau: wire.append(float(pos[0])))
        d._send_gripper_mit(9.9)
        d._send_gripper_mit(-9.9)
        self.assertEqual(wire[0], 2.21)
        self.assertEqual(wire[1], 0.0)

    def test_close_contact_enters_holding(self):
        """CLOSING: moved + stall vel -> HOLDING at contact pos."""
        d = _driver()
        d._meas[0] = 2.0
        d._state = d._STATE_CLOSING
        d._start_pos = 2.0
        d._meas[0] = 1.0   # moved 1.0 rad
        d._meas[1] = 0.01  # stalled
        d.gripper_tick(0.002)
        self.assertEqual(d._state, d._STATE_HOLDING)
        self.assertTrue(d._grasp_result)
        self.assertEqual(d._target_pos, 1.0)

    def test_close_hard_stop_is_empty(self):
        """CLOSING: moved + pos below closed stop -> POSITION + empty."""
        d = _driver()
        d._state = d._STATE_CLOSING
        d._start_pos = 2.0
        d._meas[0] = 0.01  # below hard_stop 0.05
        d._meas[1] = 0.01
        d.gripper_tick(0.002)
        self.assertEqual(d._state, d._STATE_POSITION)
        self.assertFalse(d._grasp_result)
        self.assertEqual(d._target_pos, 0.0)


if __name__ == "__main__":
    unittest.main()
