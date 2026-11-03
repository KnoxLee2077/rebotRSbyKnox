#!/usr/bin/env python3
"""Bring-up checks for the reBot B601-RS arm.

damp, pose, and ready stay locked after the 2026-10-25 collision and drop.
hold locks joints 1-6 at the pose you are supporting and does not move.
creep still moves either joint 2 or joint 3 by 7 degrees. Joint 3 up is an
encoder decrease.
Disable happens only after the operator types release. See
docs/运动保护-20261025.md. This does not stop already-running processes.

teach and lift replace the old URDF-planned unfolding. The zero points of
this arm were never calibrated, so no direction or path is computed here:
teach  Starting from rest, guide the arm by hand along the way it should go;
       points are recorded as it moves. Saved to config/rs_lift_path.json.
       Without --allow-motion the motors stay off. With --allow-motion the
       drives carry the arm: push a joint past its hold band and the target
       follows, let go and it stays. Enter saves the path and walks back to
       rest before disabling; a learned gravity feedforward keeps pushes light.
       --damping selects the older limp mode instead (kp 0, kd only).
lift   From the fold it follows the taught points slowly up to home and
       holds; started anywhere else it goes straight to home in one slow move.
       At home the hold is pushable: joint1 stays torque-free, joints 2-6
       and the opened gripper follow a firm push at a bounded rate and hold
       where you let go. --rigid keeps the old locked hold, --hand-feel
       scales the effort, --hand-joints limits which joints can be pushed.
       Enter or Ctrl+C walks the taught route back to the fold from the
       measured pose, relaxes, and only then disables. The path stops (and
       keeps holding) if a joint falls behind. Typing release disables at
       once. Requires --allow-motion.

The same commands run on Windows PCAN and Linux SocketCAN. The channel is
can0@1000000 on Windows and can0 on Linux. Bring Linux up with
scripts/can_up_linux.sh first.

Original stages (3-5 are now locked):

1. scan   Ping IDs 1-7. No torque.
2. read   Read bus voltage, position, velocity, loop gains, the damper
          switch, and the fault word. No torque.
3. damp   One joint only. Enables that motor in MIT mode with kp=0 and a
          small kd, so the joint can be moved by hand and should feel
          viscous. Requires --allow-motion.
4. pose   Joints 1-6. First kp=0 so the arm can be posed by hand, then
          lock that pose with the MIT gains in config/rebotarm_rs.yaml.
          Requires --allow-motion. The gripper stays disabled.
5. ready  From the folded start, lift joint 3 until the wrist is clear of
          the table, then ease joint 2. Joints 1, 4, 5, and 6 stay put.
          Requires --allow-motion. The gripper stays disabled.

zero writes the encoder zero of all 7 motors at the folded rest pose (q=0 in
the RS URDF). It asks for a typed confirmation, writes with the motors
disabled, reads each position back, and never enters free-drive. After
zeroing, re-run teach: the saved lift path no longer matches.

Saving parameters and applying a default template are not included.
"""

from __future__ import annotations

import argparse
import json
import math
import select
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import NoReturn

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scan_rs_motors import JOINTS, BusDownError, default_channel, raise_if_bus_down, scan

import bringup.api as _api
from bringup.bus import *
from bringup.cli import *
from bringup.constants import *
from bringup.kinematics import *
from bringup.lock import *
from bringup.motion_latch import *
from bringup.path import *
from bringup.session import *
from bringup.viewers import *

# The split modules resolve former module-level names through api.G — this
# module's own namespace, so patching names here works as it always did.
_api.G = globals()


if __name__ == "__main__":
    raise SystemExit(main())
