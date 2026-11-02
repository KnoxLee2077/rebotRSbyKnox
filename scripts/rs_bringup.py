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

READ_F32 = (
    (0x701C, "VBUS_V"),
    (0x7019, "position_rad"),
    (0x701B, "velocity_rad_s"),
    (0x701E, "loc_kp"),
    (0x701F, "spd_kp"),
    (0x7020, "spd_ki"),
)
DAMPER_PARAM = 0x702A
# comply_kd, hold_kp, hold_kd. Hold gains are the MIT values in config/rebotarm_rs.yaml.
POSE_GAINS = {
    "joint1": (2.0, 50.0, 3.0),
    "joint2": (3.0, 150.0, 10.0),
    "joint3": (3.0, 150.0, 10.0),
    "joint4": (0.8, 50.0, 5.0),
    "joint5": (0.6, 50.0, 4.0),
    "joint6": (0.6, 50.0, 4.0),
    "gripper": (0.4, 50.0, 4.0),
}
ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
JOINT_LIMITS = {
    "joint1": (-2.8, 2.8),
    "joint2": (0.0, 3.14),
    "joint3": (0.0, 3.14),
    "joint4": (-1.57, 1.57),
    "joint5": (-1.57, 1.57),
    "joint6": (-3.14, 3.14),
}
# Wrist origin height that counts as clear of the folded arm and the table.
_WRIST_CLEAR_M = 0.30
# 7 degrees is the whole move; the CLI cannot raise it.
# Joint 3 up on this arm is a decrease in the encoder angle. Do not make it positive.
_CREEP_STEP_RAD = math.radians(7.0)
CREEP_DELTA_RAD = {
    "joint2": -_CREEP_STEP_RAD,
    "joint3": -_CREEP_STEP_RAD,
}
CREEP_LIMIT_RAD = math.radians(7.5)
CREEP_PREVIEW_S = 2.0
CREEP_SETTLE_S = 3.0
CREEP_MOVE_S = 10.0
CREEP_ERROR_RAD = 0.04
# The setpoint stays at most this far ahead of the measured angle, so a slow
# joint is pulled instead of being abandoned when a clock-based target runs off.
CREEP_LEAD_RAD = math.radians(2.0)
CREEP_RATE_RAD_S = math.radians(7.0) / CREEP_MOVE_S
CREEP_STALL_S = 4.0
# Extra stiffness on the one moving joint. At a 2° lead this is about 14 Nm,
# under the RS06 peak, and it does not change the other joints.
CREEP_MOVE_KP = 400.0
# Sweep: one wrist joint swings ±deg around its start pose so range and
# direction can be checked by eye. Wrist axes only — they carry little load
# and their limits are symmetric about zero.
SWEEP_JOINTS = ("joint4", "joint5", "joint6")
SWEEP_DEG = 170.0
SWEEP_LIMIT_MARGIN_RAD = math.radians(1.0)
SWEEP_MIN_SPAN_RAD = math.radians(5.0)
SWEEP_RATE_RAD_S = math.radians(20.0)
SWEEP_SETTLE_S = 2.0
SWEEP_DWELL_S = 1.5
SWEEP_PREVIEW_S = 2.0
# The swept joint fights its own wrist load. With the hold kd 4 and a 2 deg
# command lead, the drive keeps only ~0.35 Nm of push at sweep rate — fine for
# the roll axes but a pitch axis stalls within a few degrees. kp stays at the
# official rs-00 value of 50 (proven fault-free); the lead widens to 6 deg and
# the damping drops to 2, giving ~4.5 Nm of authority and a bounded obstacle
# push before the stall guard trips.
SWEEP_MOVE_KD = 2.0
SWEEP_MOVE_LEAD_RAD = math.radians(6.0)
# Overspeed guard during the sweep phases. Commanded rate is 20 deg/s
# (~0.35 rad/s); 0.4 was too close and tripped on the velocity spike when the
# leg starts. 1.0 rad/s still catches a genuinely runaway joint.
SWEEP_FAULT_VEL_RAD_S = 1.0

LIFT_PATH_DEFAULT = Path(__file__).resolve().parents[1] / "config" / "rs_lift_path.json"
# Readings beyond this are not trusted as MIT targets (MIT encodes ±4π).
_POSITION_LIMIT_RAD = 3.0 * math.pi
TEACH_SAMPLE_S = 0.1
TEACH_STEP_RAD = math.radians(10.0)
# No hand moves a joint this far between two samples or two taught points;
# a jump like this is an encoder wrap or a bad read.
TEACH_JUMP_RAD = math.radians(60.0)
LIFT_MAX_POINTS = 200
LIFT_MIN_TARGET_RAD = math.radians(3.0)
# How far today's rest may be from where teach started. Joint 1 only turns the
# whole arm about the base, so it may differ more than the others.
LIFT_REST_TOL_RAD = math.radians(15.0)
LIFT_REST_TOL_JOINT1_RAD = math.radians(30.0)
LIFT_FEEDBACK_TOL_RAD = math.radians(3.0)
LIFT_COUNTDOWN_S = 3.0
LIFT_RAMP_S = 1.0
LIFT_FADE_S = 1.5
# Average speed of the fastest joint; smoothstep peaks at 1.5x this.
LIFT_SPEED_RAD_S = math.radians(6.0)
LIFT_MIN_PATH_S = 4.0
# The path only advances while every joint is within this of its command.
# Under the 400 kp on joints 2 and 3 this caps pushing at about 28 Nm.
LIFT_LEAD_RAD = math.radians(4.0)
LIFT_STALL_S = 1.5
LIFT_LAND_RAD = math.radians(6.0)
LIFT_STALE_S = 0.3
LIFT_TEMP_C = 70.0
LIFT_TICK_S = 0.005
# Travel legs are sequenced joint-space moves, not taught-path replays: the
# wrist tucks to neutral first, the body swings, the wrist articulates last —
# a tucked wrist cannot swing into the arm. ~3x the old imitation speed.
LIFT_TRAVEL_SPEED_RAD_S = math.radians(20.0)
LIFT_TRAVEL_MIN_PATH_S = 1.0
# Leaving the hold pose, the command glides from the held target to where the
# arm actually rests over this many seconds. Joints sag off their target under
# gravity, so jumping the command to the measured pose in one tick would drop
# the holding torque instantly and the joints would twitch.
LIFT_DEPART_S = 0.6
# The depart glide may stretch past LIFT_DEPART_S when the held pose sagged a
# lot: releasing gravity torque faster than this rate lurches the wrist.
LIFT_DEPART_RATE_RAD_S = math.radians(8.0)
# Handoff continuity: snapping the reference to the measured pose would kill
# the spring error that was carrying the joint — the bearing torque falls out
# in one tick and the arm drops by its sag before the new plan catches it.
# Every switch (depart, freeze, lock) therefore starts from the last
# commanded error and decays it, never from a bare measured pose. The
# preserved error is bounded: beyond this it is a real disturbance, not a
# load worth keeping.
LIFT_HANDOFF_ERR_RAD = math.radians(10.0)
# The way back joins the taught corridor only at its end — the pose the hold
# was just keeping. A connecting segment is verified ONLY one way: the hold
# loop records the hand's actual trajectory (`hand_path`), and the return
# replays that record in reverse — poses a hand physically carried the arm
# through, the same class of evidence as the taught corridor. An angle
# difference inside any allowance never certified a segment, so the old
# per-joint join allowance is gone.
#   JOIN_EPS  — the only unverified join ever allowed: inside it the arm
#               already IS at the point (there is no leg left to verify).
#               Same envelope as the record spacing — nothing farther out
#               joins without a complete record. A sag band is an
#               envelope of poses, not proof a leg was traversed.
#   GAP_RAD   — max continuous per-tick measured motion. A larger jump is a
#               teleport/sensor artifact, not a hand traversal — it voids
#               the record.
#   TRACK_RAD — record spacing; MAX — record length. Over capacity the
#               deque drops its HEAD: the record then no longer starts on
#               the corridor and the join is refused outright — the path
#               is never silently re-shaped into chords nobody traversed.
LIFT_JOIN_EPS_RAD = math.radians(2.0)
LIFT_RETURN_GAP_RAD = math.radians(10.0)
LIFT_RETURN_TRACK_RAD = math.radians(2.0)
LIFT_RETURN_TRACK_MAX = 128
# The gripper opens on reaching home. RS opens toward positive angles and the
# range ends near 270 deg — keep the default far short of that: at the wide end
# the fingers reach past the printed part beside the gripper. Tune per rig with
# --gripper-open-deg. A stalled motor (blocked, or at the stop) holds where it
# is instead of pushing. The target ramps up slowly — a step command would slam
# the fingers — and a gripper already open wider than the target is left alone.
# 2026-11-02: encoder zero re-written via MotorBridge Studio (jaw closed -> 0).
# Probed on-rig after re-zero: jaw reaches 264+ deg without stalling; 245 is a
# visually full, comfortable opening (checked on-rig).
GRIPPER_OPEN_RAD = math.radians(245.0)
GRIPPER_CLOSED_RAD = math.radians(0.0)
# Mechanical travel limit observed on-rig (matches the CLI upper bound). The
# jaw may legitimately sit above OPEN_RAD — left there by a probe run or a
# hand push — so over-travel is judged against MAX, not the soft open target.
GRIPPER_MAX_RAD = math.radians(265.0)
# Descent parking: just off the closed stop so the jaw rests, not pressing.
GRIPPER_REST_RAD = math.radians(6.0)
GRIPPER_OPEN_SPEED_RAD_S = math.radians(45.0)
# Descent close is faster: the return+fade window is only ~5s and the jaw must
# be shut before the motors switch off.
GRIPPER_CLOSE_SPEED_RAD_S = math.radians(90.0)
GRIPPER_KP = 12.0
GRIPPER_KD = 0.05
GRIPPER_OPEN_ERR_RAD = math.radians(3.0)
GRIPPER_STALL_VEL_RAD_S = 0.25
GRIPPER_STALL_TICKS = 40
# Consecutive transient (non-RuntimeError) gripper failures before it is
# dropped; mechanical faults (RuntimeError) still drop it at once.
GRIPPER_ERR_TICKS = 40
LIFT_HOLD_SETTLE_S = 1.0
# Adjustments stay this close to the taught pose. That bounds how far the gravity
# load can drift from the one measured there, so a released arm does not creep.
# Joint1 is exempt: yaw carries no gravity load, so it roams its full joint limit.
# The soft wall a push may wander from the taught pose: +-50 deg is where the
# operator capped it; --hand-range re-bounds it. The trip and fall checks still
# latch a joint that cannot keep up.
ADJUST_RANGE_RAD = math.radians(25.0)
LIFT_PUSH_WALL_RAD = math.radians(50.0)
# Hand-push follow while the lift holds: joints 2-6 (and the gripper once it has
# opened) get a breakaway + rate-limited target — the same state machine as
# rs_prepare's hold. Thresholds are TEACH_PUSH_NM, the lightest that still beat
# the hold-load estimate's error. B = 2*breakaway/vmax: a 2x push reaches half
# the cap, so the joint feels like a heavy damper instead of a servo chase.
LIFT_PUSH_VMAX_RAD_S = {
    "joint2": math.radians(20.0), "joint3": math.radians(25.0),
    "joint4": math.radians(45.0), "joint5": math.radians(45.0),
    "joint6": math.radians(45.0), "gripper": math.radians(30.0),
}
LIFT_PUSH_GRIPPER_NM = 0.3
# The error must gain this much inside a sliding window to arm a follow — a
# rate threshold. A slow sag (< ~swing/window per second) can never arm; a
# constant error gains nothing, so it can never arm either.
LIFT_PUSH_ARM_RAD = math.radians(0.5)
LIFT_PUSH_ARM_WINDOW_S = 0.15
# Once armed, an error that sits still is a plateaued sag or residual torque:
# release instead of walking. Only a change past MOVE_RAD counts as a live
# push — encoder jitter and slow drift must NOT keep an armed channel alive,
# or a mislearned hold load turns into an endless creep.
LIFT_PUSH_STALL_S = 0.25
LIFT_PUSH_MOVE_RAD = math.radians(0.3)
# Arming needs this much extra over breakaway: a bias learned a little wrong
# leaves a residual near the threshold, and that must never open the gate —
# only a deliberate push clears it. Disarming still happens at breakaway.
LIFT_PUSH_ARM_FACTOR = 1.2
# A follow that never dies is a runaway: the arm's own motion shifts the
# gravity load, which manufactures fresh error, which keeps the channel alive.
# Cap continuous arming; a real push re-arms at once because the hand is still
# pressing error into the joint. Residual load cannot.
LIFT_PUSH_DWELL_S = 2.0
# While one channel follows it owns the slot; for this long after it releases,
# only it may re-arm. Pushing a wrist flexes the arm it hangs from, and a
# stall hiccup must not hand the slot to a coupled neighbour.
LIFT_PUSH_SLOT_GRACE_S = 1.0
# Hold-failure trip: at vmax the steady-state follow error is already ~3 bands,
# so a flat 2 deg trip would latch every firm push. The wrist axes get a wider
# margin: a quick flick outruns the 45 deg/s cap and briefly stacks several
# degrees of follow lag without meaning the joint is out of control.
LIFT_PUSH_TRIP_MARGIN_RAD = {
    "joint2": math.radians(3.0), "joint3": math.radians(3.0),
    "joint4": math.radians(8.0), "joint5": math.radians(8.0),
    "joint6": math.radians(8.0), "gripper": math.radians(6.0),
}
LIFT_PUSH_TRIP_S = 0.2
# Measured this far beyond the wall -> latch at the measured pose.
LIFT_PUSH_OVER_RAD = math.radians(3.0)
LIFT_PUSH_FALL_WINDOW_S = 0.05
# Faster than a hand follow is a fall, not a push. 30 deg/s guards the loaded
# axes; a wrist flick is much faster while being harmless, so the wrist axes
# allow 120 deg/s before the same check calls it a fall.
LIFT_PUSH_FALL_RAD_S = {
    "joint2": math.radians(30.0), "joint3": math.radians(30.0),
    "joint4": math.radians(120.0), "joint5": math.radians(120.0),
    "joint6": math.radians(120.0), "gripper": math.radians(60.0),
}
# On entering pushable hold the arm kd glides down to TEACH_HOLD_KD over this
# window: lift's 10 on joints 2/3 is what made pushing feel heavy, and the
# firmware's misscaled velocity readback twitches under big kd anyway.
LIFT_PUSH_KD_BLEND_S = 0.5
LIFT_HAND_FEEL_RANGE = (0.3, 3.0)
# Separate scales on the same feel: breakaway decides hold-vs-push robustness
# (too low and a mislearned load creeps); damping only decides how heavy a
# moving push feels; the wall radius bounds how far a push may wander.
LIFT_HAND_DAMP_RANGE = (0.2, 3.0)
LIFT_HAND_RANGE_LIMIT_DEG = (10.0, 120.0)
# Damped teach: kp 0, only this kd, so the arm is light to guide. --damping scales it.
TEACH_KD = {
    "joint1": 0.8, "joint2": 1.5, "joint3": 1.2,
    "joint4": 0.3, "joint5": 0.2, "joint6": 0.2,
}
# 0 disables the kd term entirely: the arm is limp while guiding, and the
# position-history fall catch below is what protects it. Nonzero kd rides on
# the drives' velocity estimate, which this firmware reports misscaled — if the
# arm twitches while guiding, lower the damping toward 0.
TEACH_DAMPING_RANGE = (0.0, 3.0)
# Faster than this on any joint but the base is a fall, not a hand: lock there.
TEACH_CATCH_RAD_S = 1.2
TEACH_SPEED_WINDOW_S = 0.05
# Hands-free lock: while guiding, holding the arm still this long, this far from
# rest, locks the pose like Enter does. Both hands can stay on the arm; moving
# more than the drift radius restarts the timer.
TEACH_STILL_DRIFT_RAD = math.radians(1.5)
TEACH_STILL_MIN_RAD = math.radians(12.0)
TEACH_STILL_WARN_S = 1.5
TEACH_STILL_LOCK_S = 3.5
# Nothing after the lock waits for the keyboard: the locked pose is held this
# long, then the arm returns to rest by itself. A fall catch without any input
# returns by itself a few seconds later too. Enter just starts the return early.
TEACH_HOLD_RETURN_S = 2.5
TEACH_CAUGHT_RETURN_S = 6.0
# Hold teach (teach --allow-motion without --damping): the drives carry the arm
# from the start, so a released arm stays where it is. A joint re-anchors only
# while pushed harder than this torque past the measured hold load.
TEACH_PUSH_NM = {
    "joint1": 0.8, "joint2": 3.0, "joint3": 2.0,
    "joint4": 0.4, "joint5": 0.4, "joint6": 0.4,
}
# Target-follow: a joint re-anchors only while its hold error keeps growing —
# the error must gain at least one push band within this sliding window. A
# sagging arm holds a constant error, so gravity can never drag the target
# down; a paused hand holds a constant error too, so the arm stays put.
TEACH_FOLLOW_WINDOW_S = 0.15
# Lower kd while pushing: this firmware's velocity readback is misscaled, so
# big damping terms turn velocity noise into twitching.
TEACH_HOLD_KD = {
    "joint1": 0.6, "joint2": 1.0, "joint3": 1.0,
    "joint4": 0.5, "joint5": 0.4, "joint6": 0.4,
}
# Gravity feedforward learned while the arm sits untouched: a sagging joint's
# residual error is exactly the torque gravity asks for. Only a positive error
# (arm pulled below its target) counts as gravity — a pause mid-push is the
# hand — and the estimate decays every settle so a mistake unlearns itself.
TEACH_FF_SETTLE_S = 0.4
TEACH_FF_DRIFT_RAD = math.radians(0.3)
TEACH_FF_LEARN_RAD = math.radians(6.0)
TEACH_FF_RATE = 0.5
TEACH_FF_DECAY = 0.9
# Shoulder/elbow only learn the downward-sag sign: a wrong-sign feedforward
# there is a slam hazard and the caps are large. The wrist's gravity direction
# flips with its pose, and the 2-2.5 Nm caps cannot shove, so it learns both.
TEACH_FF_ANY_SIGN = {"joint1", "joint4", "joint5", "joint6"}
TEACH_FF_MAX_NM = {
    "joint1": 4.0, "joint2": 14.0, "joint3": 12.0,
    "joint4": 2.5, "joint5": 2.0, "joint6": 2.0,
}
# After zeroing, the folded rest pose reads ~0 deg on every joint. teach/lift
# assumes that pose is where the arm is physically supported; a "rest" recorded
# mid-air is one the arm later relaxes into unsupported and drops.
TEACH_REST_ZERO_RAD = math.radians(10.0)


def _rest_is_folded(pose) -> bool:
    # Only the pitch joints decide whether the fold is supporting the arm:
    # joints 2/3 lift the whole arm, joints 4/5 lift the wrist. The yaw/roll
    # joints 1 and 6 may sit anywhere — the arm is still folded.
    limits = {
        "joint1": math.pi,
        "joint2": TEACH_REST_ZERO_RAD,
        "joint3": TEACH_REST_ZERO_RAD,
        "joint4": LIFT_REST_TOL_JOINT1_RAD,
        "joint5": LIFT_REST_TOL_JOINT1_RAD,
        "joint6": math.pi,
    }
    return all(abs(q) <= limits[name] for q, name in zip(pose, ARM_JOINTS))


def _landed_supported(measured) -> bool:
    # Support at rest comes from the folded links: joints 2 and 3 back near ~0
    # deg means the arm is down on its fold. Yaw and wrist angles do not hold it up.
    return abs(measured[1]) <= TEACH_REST_ZERO_RAD and abs(measured[2]) <= TEACH_REST_ZERO_RAD
TEACH_CATCH_RAMP_S = 0.15
TEACH_RESUME_S = 0.3

# Read-back tolerance for the zero write; beyond this the joint did not take its new zero.
ZERO_READBACK_RAD = math.radians(2.0)


def _refuse_unverified_motion(stage: str) -> NoReturn:
    # Keep this unconditional and outside the old try/finally blocks: rejecting
    # a command must neither open CAN nor run cleanup that disables motors.
    raise SystemExit(
        f"[motion-locked] {stage}: 已报告关节碰撞和臂杆跌落，运动入口已锁定。"
        "必须先核实机械支撑、关节映射/零点/方向，以及持位和失能流程。"
        "--allow-motion 不能解除此保护；请参阅 docs/运动保护-20261025.md。"
        "本次拒绝不会打开 CAN 或使能/失能电机，也不会停止已运行的其他控制程序。"
    )


def _lookup(name: str) -> tuple[int, str, str]:
    for joint in JOINTS:
        if name == joint[2] or name == str(joint[0]):
            return joint
    known = ", ".join(joint[2] for joint in JOINTS)
    raise SystemExit(f"unknown joint {name!r}; choose one of: {known}")


def _parse_joint_degrees(pairs, what: str) -> dict:
    """Parse ['joint4=-40', ...] into {name: degrees} for the arm joints only."""
    out: dict[str, float] = {}
    for item in pairs or ():
        name, sep, value = str(item).partition("=")
        name = name.strip()
        if sep != "=" or name not in ARM_JOINTS:
            raise SystemExit(f"--{what} takes jointN=deg (joint1..joint6), got {item!r}")
        try:
            deg = float(value)
        except ValueError:
            raise SystemExit(f"--{what}: {item!r} has no degree value") from None
        if not math.isfinite(deg):
            raise SystemExit(f"--{what}: {item!r} is not a finite angle")
        if name in out:
            raise SystemExit(f"--{what}: {name} given twice")
        out[name] = deg
    return out


def _pose_overrides(set_pairs, offset_pairs) -> tuple[dict, dict]:
    sets = _parse_joint_degrees(set_pairs, "set")
    offsets = _parse_joint_degrees(offset_pairs, "offset")
    clash = sorted(set(sets) & set(offsets))
    if clash:
        raise SystemExit(f"{', '.join(clash)} given in both --set and --offset")
    return sets, offsets


def _launch_cam_viewer() -> "subprocess.Popen | None":
    """Pop the Gemini 305 RGB+depth windows. Failure never blocks the arm."""
    script = Path(__file__).with_name("rs_cam_view.py")
    if not script.exists():
        print("[cam] rs_cam_view.py not found; continuing without camera.", flush=True)
        return None
    try:
        return subprocess.Popen([sys.executable, str(script)])
    except Exception as exc:
        print(f"[cam] viewer failed to start ({exc}); continuing without camera.", flush=True)
        return None


def _launch_three_viewer() -> "subprocess.Popen | None":
    """Pop the wrist RGB + depth + Insta360 global view. Failure never blocks the arm."""
    return _launch_script_viewer("rs_three_view.py")


def _launch_object_viewer() -> "subprocess.Popen | None":
    """Pop the object/depth three-panel viewer instead. Same failure policy."""
    return _launch_script_viewer("rs_object_view.py")


def _launch_script_viewer(name: str) -> "subprocess.Popen | None":
    script = Path(__file__).with_name(name)
    if not script.exists():
        print(f"[cam] {name} not found; continuing without camera.", flush=True)
        return None
    # pyorbbecsdk lives in the rebot env; fall back to the current interpreter.
    env_python = Path("/home/knox/miniforge3/envs/rebot/bin/python")
    interpreter = str(env_python) if env_python.exists() else sys.executable
    try:
        return subprocess.Popen([interpreter, str(script)])
    except Exception as exc:
        print(f"[cam] viewer failed to start ({exc}); continuing without camera.", flush=True)
        return None


def _open(channel: str, motor_id: int, feedback_id: int, model: str):
    from motorbridge import Controller

    controller = Controller(channel)
    try:
        motor = controller.add_robstride_motor(motor_id, feedback_id, model)
    except Exception:
        controller.close()
        raise
    return controller, motor


def _close(controller, motor) -> None:
    try:
        if motor is not None:
            motor.close()
    finally:
        try:
            controller.close_bus()
        except Exception as exc:
            print(f"[warn] close_bus: {exc}", flush=True)
        controller.close()


def read_joints(channel: str, feedback_id: int, timeout_ms: int) -> int:
    ok = 0
    for motor_id, model, name in JOINTS:
        controller, motor = _open(channel, motor_id, feedback_id, model)
        try:
            values = []
            for param_id, label in READ_F32:
                try:
                    value = motor.robstride_get_param_f32_host_id(
                        param_id, feedback_id, timeout_ms
                    )
                except Exception as exc:
                    raise_if_bus_down(exc)
                    values.append(f"{label}=ERR({exc})")
                else:
                    values.append(f"{label}={value:.5g}")
            try:
                damper = motor.robstride_get_param_u8(DAMPER_PARAM, timeout_ms)
                values.append(f"damper={damper}")
            except Exception as exc:
                raise_if_bus_down(exc)
                values.append(f"damper=ERR({exc})")
            try:
                fault, warning = motor.robstride_get_fault_report()
                values.append(f"fault=0x{fault:X} warning=0x{warning:X}")
            except Exception as exc:
                raise_if_bus_down(exc)
                values.append(f"fault=ERR({exc})")
        finally:
            _close(controller, motor)
        answered = any("=ERR(" not in item for item in values)
        mark = "ok" if answered else "miss"
        if answered:
            ok += 1
        print(f"[{mark}] {name} id={motor_id} model={model} " + " ".join(values), flush=True)
    print(f"read done: {ok}/{len(JOINTS)}", flush=True)
    return ok


def damp_joint(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    joint_name: str,
    kd: float,
    seconds: float,
) -> int:
    _refuse_unverified_motion("damp")
    if kd <= 0.0:
        raise SystemExit("damping kd must be greater than 0")
    if seconds <= 0.0 or seconds > 20.0:
        raise SystemExit("damping duration must be within 0-20 seconds")
    motor_id, model, name = _lookup(joint_name)
    controller, motor = _open(channel, motor_id, feedback_id, model)
    try:
        try:
            position = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
        except Exception as exc:
            raise_if_bus_down(exc)
            raise
        print(
            f"[damp] {name} hold position={position:.5f} rad kp=0 kd={kd} tau=0 "
            f"for {seconds:.1f}s",
            flush=True,
        )
        print("[damp] enabling this joint only; move it slowly by hand, then it will disable", flush=True)
        motor.enable()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            motor.send_mit(position, 0.0, 0.0, kd, 0.0)
            state = motor.get_state()
            if state is None:
                print(f"[damp] {name} no feedback yet", flush=True)
            else:
                print(
                    f"[damp] {name} pos={state.pos:.5f} vel={state.vel:.5f} "
                    f"torq={state.torq:.5f} t_mos={state.t_mos:.1f}",
                    flush=True,
                )
            time.sleep(0.02)
    finally:
        try:
            motor.disable()
            print(f"[damp] {name} disabled", flush=True)
        except Exception as exc:
            print(f"[warn] disable failed: {exc}", flush=True)
        _close(controller, motor)
    return 0


def _open_many(channel: str, feedback_id: int, joints: list[tuple[int, str, str]]):
    _refuse_unverified_motion("multi-joint controller")
    from motorbridge import Controller

    controller = Controller(channel)
    opened = []
    try:
        for motor_id, model, name in joints:
            opened.append((name, controller.add_robstride_motor(motor_id, feedback_id, model)))
    except Exception:
        for _, motor in opened:
            try:
                motor.close()
            except Exception:
                pass
        controller.close()
        raise
    return controller, opened


def _shutdown_many(controller, motors, tag: str = "pose") -> None:
    print(f"[{tag}] support the arm; disabling", flush=True)
    for name, motor in motors:
        try:
            motor.disable()
            print(f"[{tag}] {name} disabled", flush=True)
        except Exception as exc:
            print(f"[warn] disable {name}: {exc}", flush=True)
    for _, motor in motors:
        try:
            motor.close()
        except Exception as exc:
            print(f"[warn] motor close: {exc}", flush=True)
    try:
        controller.close_bus()
    except Exception as exc:
        print(f"[warn] close_bus: {exc}", flush=True)
    controller.close()


def _dump_lift_diag(tag: str, diag, meta: dict) -> None:
    """Write the bounded postmortem ring to <path_file>/logs/<tag>-<ts>.jsonl —
    one meta line, then one row per tick. Runs once at session end; a write
    failure must never reach the motor shutdown path."""
    try:
        path_file = Path(meta.get("path_file", "."))
        log_dir = path_file.parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        name = log_dir / f"{tag}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        meta = dict(meta, dumped_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    joints=list(ARM_JOINTS), rows=len(diag))
        with name.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"meta": meta}) + "\n")
            for row in diag:
                fh.write(json.dumps(row) + "\n")
        print(f"[{tag}] diagnostics written to {name}", flush=True)
    except Exception as exc:
        print(f"[{tag}] diagnostics dump failed ({exc}); continuing.", flush=True)


def _enter_pressed() -> bool:
    if sys.platform == "win32":
        import msvcrt

        if not msvcrt.kbhit():
            return False
        while msvcrt.kbhit():
            msvcrt.getwch()
        return True
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return False
    sys.stdin.readline()
    return True


def _selected_pose_joints(text: str | None, with_gripper: bool) -> list[tuple[int, str, str]]:
    if text:
        names = [item.strip() for item in text.split(",") if item.strip()]
    else:
        names = list(ARM_JOINTS)
        if with_gripper:
            names.append("gripper")
    if not names:
        raise SystemExit("select at least one joint")
    seen = set()
    selected = []
    for name in names:
        joint = _lookup(name)
        if joint[2] in seen:
            raise SystemExit(f"duplicate joint {joint[2]}")
        if joint[2] not in POSE_GAINS:
            raise SystemExit(f"no pose gains for {joint[2]}")
        seen.add(joint[2])
        selected.append(joint)
    return selected


def pose_and_hold(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    joints: list[tuple[int, str, str]],
    comply_seconds: float | None,
    hold_seconds: float | None,
) -> int:
    _refuse_unverified_motion("pose")
    if (comply_seconds is None) != (hold_seconds is None):
        raise SystemExit("set both --comply-seconds and --hold-seconds, or neither")
    timed = comply_seconds is not None and hold_seconds is not None
    if timed and (comply_seconds <= 0.0 or comply_seconds > 60.0 or hold_seconds <= 0.0 or hold_seconds > 120.0):
        raise SystemExit("comply time must be within 0-60s and hold time within 0-120s")
    if not timed and not sys.stdin.isatty():
        raise SystemExit("stdin is not a terminal; pass --comply-seconds and --hold-seconds")

    controller, motors = _open_many(channel, feedback_id, joints)
    names = ", ".join(name for name, _motor in motors)
    print(
        f"[pose] enabling {names}. Phase 1 has kp=0: support the arm and pose it. "
        "Phase 2 locks that pose. Ctrl+C disables every selected joint.",
        flush=True,
    )
    try:
        seeded: dict[str, tuple[float, float]] = {}
        for name, motor in motors:
            try:
                position = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
            except Exception as exc:
                raise_if_bus_down(exc)
                raise
            motor.enable()
            comply_kd = POSE_GAINS[name][0]
            motor.send_mit(position, 0.0, 0.0, comply_kd, 0.0)
            seeded[name] = (position, time.monotonic())
            print(f"[pose] {name} compliant at {position:+.4f} rad", flush=True)

        if timed:
            print(f"[pose] compliant for {comply_seconds:.1f}s; keep supporting the arm", flush=True)
        else:
            print("[pose] pose the arm, then press Enter to lock it", flush=True)
        targets = _run_phase(
            motors,
            comply=True,
            targets=None,
            seconds=comply_seconds,
            wait_for_enter=not timed,
            seen=seeded,
        )
        print("[pose] locked targets: " + _format_positions(targets), flush=True)
        if timed:
            print(f"[pose] holding for {hold_seconds:.1f}s", flush=True)
        else:
            print("[pose] holding. Press Enter to disable", flush=True)
        _run_phase(
            motors,
            comply=False,
            targets=targets,
            seconds=hold_seconds,
            wait_for_enter=not timed,
        )
    finally:
        _shutdown_many(controller, motors)
    return 0


def _format_positions(targets: dict[str, float]) -> str:
    return " ".join(f"{name}={targets[name]:+.4f}" for name in targets)


def _run_phase(
    motors,
    comply: bool,
    targets: dict[str, float] | None,
    seconds: float | None,
    wait_for_enter: bool,
    seen: dict[str, tuple[float, float]] | None = None,
):
    _refuse_unverified_motion("pose phase")
    started = time.monotonic()
    next_log = started
    positions = {} if seen is None else dict(seen)
    ignore_enter_until = started + 0.3
    while True:
        now = time.monotonic()
        if seconds is not None and now - started >= seconds:
            break
        if wait_for_enter and now >= ignore_enter_until and _enter_pressed():
            break
        line = []
        for name, motor in motors:
            comply_kd, hold_kp, hold_kd = POSE_GAINS[name]
            if comply:
                position = positions[name][0]
                motor.send_mit(position, 0.0, 0.0, comply_kd, 0.0)
            else:
                if targets is None:
                    raise SystemExit("internal error: hold phase has no targets")
                position = targets[name]
                motor.send_mit(position, 0.0, hold_kp, hold_kd, 0.0)
            state = motor.get_state()
            if state is not None:
                positions[name] = (state.pos, now)
                line.append(f"{name}={state.pos:+.3f}/{state.vel:+.3f}")
                if state.t_mos > 75.0:
                    raise SystemExit(f"{name} MOS temperature {state.t_mos:.1f}C; stopping")
        if now >= next_log and line:
            label = "comply" if comply else "hold"
            print(f"[pose] {label} " + " ".join(line), flush=True)
            next_log = now + 0.5
        time.sleep(0.01)
    if not comply:
        return targets
    fresh_after = time.monotonic() - 0.25
    stale = []
    for name, _motor in motors:
        sample = positions.get(name)
        if sample is None or sample[1] < fresh_after:
            stale.append(name)
    if stale:
        raise SystemExit("no fresh feedback for " + ", ".join(stale) + "; not locking")
    return {name: positions[name][0] for name, _motor in motors}


def _rpy(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _matvec(a: list[list[float]], v: tuple[float, float, float]) -> list[float]:
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def _rot_z(angle: float, axis: tuple[float, float, float]) -> list[list[float]]:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    one = 1.0 - c
    return [
        [c + x * x * one, x * y * one - z * s, x * z * one + y * s],
        [y * x * one + z * s, c + y * y * one, y * z * one - x * s],
        [z * x * one - y * s, z * y * one + x * s, c + z * z * one],
    ]


_CHAIN = (
    ((-0.00034283, -0.00098683, 0.075), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.020343, 0.027237, 0.07), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((-0.236, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.228, -0.072746, 0.0045), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.087, -0.048, -0.03075), (-1.5708, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.0365, 0.0, 0.048), (0.0, 1.5708, 0.0), (0.0, 0.0, -1.0)),
)


def _points(q: tuple[float, ...]) -> dict[str, tuple[float, float, float]]:
    rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    point = [0.0, 0.0, 0.0]
    out = {}
    for (xyz, rpy, axis), angle, name in zip(_CHAIN, q, ARM_JOINTS):
        point = [point[i] + _matvec(rotation, xyz)[i] for i in range(3)]
        rotation = _matmul(rotation, _rpy(*rpy))
        rotation = _matmul(rotation, _rot_z(angle, axis))
        out[name] = (point[0], point[1], point[2])
    tip = [point[i] + _matvec(rotation, (0.0, 0.0, 0.16621))[i] for i in range(3)]
    out["tip"] = (tip[0], tip[1], tip[2])
    return out


def _inside_limits(name: str, angle: float) -> bool:
    lower, upper = JOINT_LIMITS[name]
    return lower + 0.05 <= angle <= upper - 0.05


def _clamp_joint(name: str, angle: float) -> float:
    lower, upper = JOINT_LIMITS[name]
    return min(max(angle, lower + 0.05), upper - 0.05)


def _q_of(pose: dict[str, float]) -> tuple[float, ...]:
    return tuple(pose[name] for name in ARM_JOINTS)


def _ready_stages(start: dict[str, float]) -> list[tuple[str, dict[str, float]]]:
    """Lift joint 3 first, then ease joint 2. Joints 1, 4, 5, and 6 stay put.

    From the folded pose in the photo, joint 6 sits just above the table.
    Moving the shoulder or the wrist before the elbow lifts swings joint 6
    into the base and the tabletop.
    """
    wrist = _points(_q_of(start))["joint6"][2]
    if wrist >= _WRIST_CLEAR_M:
        raise SystemExit(
            f"wrist is already {wrist:.3f} m up; not moving"
        )

    def wrist_at(name: str, angle: float, base: dict[str, float]) -> float:
        pose = dict(base)
        pose[name] = angle
        return _points(_q_of(pose))["joint6"][2]

    q3 = start["joint3"]
    higher = wrist_at("joint3", _clamp_joint("joint3", q3 + 0.12), start)
    lower = wrist_at("joint3", _clamp_joint("joint3", q3 - 0.12), start)
    direction = 1.0 if higher >= lower else -1.0
    lifted = q3
    for _ in range(40):
        if abs(lifted - q3) >= 0.95:
            break
        nxt = _clamp_joint("joint3", lifted + direction * 0.05)
        if abs(nxt - lifted) < 1e-6:
            break
        lifted = nxt
        if wrist_at("joint3", lifted, start) >= _WRIST_CLEAR_M:
            break
    if wrist_at("joint3", lifted, start) < wrist + 0.08:
        raise SystemExit(
            f"joint 3 cannot lift the wrist clear of the table (now {wrist:.3f} m); not moving"
        )
    elbow = dict(start)
    elbow["joint3"] = lifted

    q2 = start["joint2"]
    plus = wrist_at("joint2", _clamp_joint("joint2", q2 + 0.12), elbow)
    minus = wrist_at("joint2", _clamp_joint("joint2", q2 - 0.12), elbow)
    q2_goal = q2
    if max(plus, minus) >= wrist_at("joint2", q2, elbow) - 0.01:
        q2_dir = 1.0 if plus >= minus else -1.0
        q2_goal = _clamp_joint("joint2", q2 + q2_dir * 0.22)
    shoulder = dict(elbow)
    shoulder["joint2"] = q2_goal

    stages: list[tuple[str, dict[str, float]]] = [("joint3", elbow)]
    if abs(q2_goal - q2) > 1e-3:
        stages.append(("joint2", shoulder))
    for _label, pose in stages:
        for name in ("joint1", "joint4", "joint5", "joint6"):
            if abs(pose[name] - start[name]) > 1e-6:
                raise SystemExit(f"ready plan tried to move {name}; not moving")
        if not _inside_limits("joint2", pose["joint2"]) or not _inside_limits("joint3", pose["joint3"]):
            raise SystemExit("ready target is outside a joint limit")
    return stages


def _segment_drops_wrist(before: dict[str, float], after: dict[str, float]) -> bool:
    qa, qb = _q_of(before), _q_of(after)
    start_wrist = _points(qa)["joint6"][2]
    for i in range(21):
        blend = i / 20
        smooth = blend * blend * (3.0 - 2.0 * blend)
        q = tuple(qa[k] + (qb[k] - qa[k]) * smooth for k in range(6))
        pts = _points(q)
        if pts["joint6"][2] < start_wrist - 0.015 or pts["tip"][2] < 0.02:
            return True
    return False


def ready_and_hold(channel: str, feedback_id: int, timeout_ms: int) -> int:
    _refuse_unverified_motion("ready")
    joints = [_lookup(name) for name in ARM_JOINTS]
    controller, motors = _open_many(channel, feedback_id, joints)
    try:
        start = {}
        for name, motor in motors:
            try:
                start[name] = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
            except Exception as exc:
                raise_if_bus_down(exc)
                raise
            if not _inside_limits(name, start[name]):
                raise SystemExit(f"{name} feedback {start[name]:+.3f} rad is outside the joint limit")
        stages = _ready_stages(start)
        poses = [start] + [pose for _label, pose in stages]
        for before, after in zip(poses, poses[1:]):
            if _segment_drops_wrist(before, after):
                raise SystemExit("the path would drop the wrist; not moving")
        durations = []
        for index, ((_label, _pose), before, after) in enumerate(zip(stages, poses, poses[1:])):
            largest = max(abs(after[name] - before[name]) for name in ARM_JOINTS)
            rate = 0.16 if index == 0 else 0.12
            durations.append(max(4.0 if index == 0 else 3.0, largest / rate))
        wrist_now = _points(_q_of(start))["joint6"][2]
        print(
            f"[ready] wrist is {wrist_now:.3f} m up. Joint 3 lifts first; joints 1, 4, 5, 6 stay put.",
            flush=True,
        )
        for index, (label, pose) in enumerate(stages, start=1):
            print(
                f"[ready] stage {index}/{len(stages)} {label} "
                f"{math.degrees(start[label] if index == 1 else poses[index - 1][label]):+.1f} deg -> "
                f"{math.degrees(pose[label]):+.1f} deg",
                flush=True,
            )
        print("[ready] motion starts in 3 seconds; Ctrl+C cancels. Support the arm before Enter.", flush=True)
        time.sleep(3.0)
        for name, motor in motors:
            motor.enable()
            _kp, hold_kp, hold_kd = POSE_GAINS[name]
            motor.send_mit(start[name], 0.0, hold_kp, hold_kd, 0.0)
        begun = time.monotonic()
        seg = 0
        seg_t0 = begun
        announced = False
        while True:
            now = time.monotonic()
            elapsed = now - begun
            seg_elapsed = now - seg_t0
            duration = durations[seg]
            fraction = min(1.0, seg_elapsed / duration)
            smooth = fraction * fraction * (3.0 - 2.0 * fraction)
            before, after = poses[seg], poses[seg + 1]
            commanded = {
                name: before[name] + (after[name] - before[name]) * smooth for name in ARM_JOINTS
            }
            line = []
            for name, motor in motors:
                _kp, hold_kp, hold_kd = POSE_GAINS[name]
                motor.send_mit(commanded[name], 0.0, hold_kp, hold_kd, 0.0)
                state = motor.get_state()
                if state is not None:
                    if abs(state.pos - commanded[name]) > 0.55 and elapsed > 0.5:
                        raise SystemExit(f"{name} lagged the command by more than 0.55 rad; stopping")
                    if state.t_mos > 75.0:
                        raise SystemExit(f"{name} MOS temperature {state.t_mos:.1f}C; stopping")
                    line.append(f"{name}={math.degrees(state.pos):+.1f}")
            if fraction >= 1.0 and seg < len(durations) - 1:
                seg += 1
                seg_t0 = time.monotonic()
                print(f"[ready] stage {seg + 1}/{len(stages)}", flush=True)
                continue
            if line and int(elapsed * 2) != int((elapsed - 0.01) * 2):
                label = "moving" if not announced else "holding"
                print(f"[ready] {label} " + " ".join(line), flush=True)
            if fraction >= 1.0 and seg == len(durations) - 1 and not announced:
                print("[ready] holding this pose. Press Enter to disable; support the arm first.", flush=True)
                announced = True
            if announced and seg_elapsed > duration + 0.6:
                if sys.stdin.isatty() and _enter_pressed():
                    break
                if not sys.stdin.isatty() and seg_elapsed > duration + 20.0:
                    break
            time.sleep(0.01)
    finally:
        _shutdown_many(controller, motors)
    return 0


def _creep_goal(start: dict[str, float], joint: str) -> dict[str, float]:
    if joint not in CREEP_DELTA_RAD:
        raise SystemExit("creep only moves joint2 or joint3, one at a time")
    delta = CREEP_DELTA_RAD[joint]
    if not 0.0 < abs(delta) <= CREEP_LIMIT_RAD:
        raise SystemExit("creep step exceeds the 7.5 deg cap")
    goal = {name: start[name] for name in ARM_JOINTS}
    goal[joint] = start[joint] + delta
    if not _inside_limits(joint, goal[joint]):
        raise SystemExit(f"{joint} creep target is outside the joint limit; not moving")
    return goal


def _approach(
    origin: dict[str, float],
    home: dict[str, float],
    elapsed: float,
    duration: float,
) -> dict[str, float]:
    if duration <= 0.0 or elapsed >= duration:
        return {name: home[name] for name in ARM_JOINTS}
    if elapsed <= 0.0:
        return {name: origin[name] for name in ARM_JOINTS}
    blend = elapsed / duration
    smooth = blend * blend * (3.0 - 2.0 * blend)
    return {
        name: origin[name] + (home[name] - origin[name]) * smooth for name in ARM_JOINTS
    }


def _return_duration(origin: dict[str, float], home: dict[str, float]) -> float:
    span = max(abs(origin[name] - home[name]) for name in ARM_JOINTS)
    return max(2.0, min(CREEP_MOVE_S, span / math.radians(0.7)))


def _limited_step(
    command: float,
    measured: float,
    goal: float,
    dt: float,
    rate: float = CREEP_RATE_RAD_S,
    lead_rad: float = CREEP_LEAD_RAD,
) -> float:
    if abs(goal - command) <= 1e-5:
        return goal
    direction = 1.0 if goal > command else -1.0
    stepped = command + direction * rate * max(0.0, dt)
    lead = measured + direction * lead_rad
    if direction > 0.0:
        return min(stepped, lead, goal)
    return max(stepped, lead, goal)


def _creep_command(
    start: dict[str, float],
    goal: dict[str, float],
    elapsed: float,
    frozen: dict[str, float] | None,
) -> dict[str, float]:
    if frozen is not None:
        return frozen
    if elapsed <= CREEP_SETTLE_S:
        return dict(start)
    move = elapsed - CREEP_SETTLE_S
    if move >= CREEP_MOVE_S:
        return dict(goal)
    blend = move / CREEP_MOVE_S
    smooth = blend * blend * (3.0 - 2.0 * blend)
    return {
        name: start[name] + (goal[name] - start[name]) * smooth for name in ARM_JOINTS
    }


def _read_arm_positions(motors, feedback_id: int, timeout_ms: int) -> dict[str, float]:
    start = {}
    for name, motor in motors:
        try:
            start[name] = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
        except Exception as exc:
            raise_if_bus_down(exc)
            raise
        lo, hi = JOINT_LIMITS[name]
        # Feedback only needs to look plausible — a joint resting a degree or
        # two past a soft limit is normal; a wildly wrong read is not.
        if not lo - 0.5 <= start[name] <= hi + 0.5:
            raise SystemExit(f"{name} feedback {start[name]:+.3f} rad is outside the joint limit")
    return start


def _open_arm(channel: str, feedback_id: int, joints: list[tuple[int, str, str]]):
    from motorbridge import Controller

    controller = Controller(channel)
    opened = []
    try:
        for motor_id, model, name in joints:
            opened.append((name, controller.add_robstride_motor(motor_id, feedback_id, model)))
    except Exception:
        for _, motor in opened:
            try:
                motor.close()
            except Exception:
                pass
        controller.close()
        raise
    return controller, opened


def _close_many(controller, motors) -> None:
    for _, motor in motors:
        try:
            motor.close()
        except Exception as exc:
            print(f"[warn] motor close: {exc}", flush=True)
    try:
        controller.close_bus()
    except Exception as exc:
        print(f"[warn] close_bus: {exc}", flush=True)
    controller.close()


def _stdin_line() -> str | None:
    if not sys.stdin.isatty():
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return None
    return sys.stdin.readline()


def creep_and_hold(channel: str, feedback_id: int, timeout_ms: int, joint: str) -> int:
    if joint not in CREEP_DELTA_RAD:
        raise SystemExit("creep only moves joint2 or joint3, one at a time")
    if not sys.stdin.isatty():
        raise SystemExit("creep needs a terminal so the arm can keep holding until you type release")
    joints = [_lookup(name) for name in ARM_JOINTS]
    controller, motors = _open_arm(channel, feedback_id, joints)
    enabled = False
    release = False
    interrupted = {"flag": False}

    def _interrupt(_signum, _frame) -> None:
        interrupted["flag"] = True

    previous_handler = signal.signal(signal.SIGINT, _interrupt)
    try:
        preview = _read_arm_positions(motors, feedback_id, timeout_ms)
        goal = _creep_goal(preview, joint)
        delta_deg = math.degrees(goal[joint] - preview[joint])
        print(
            f"[creep] {joint} {'up, ' if joint == 'joint3' else ''}{delta_deg:+.1f} deg over {CREEP_MOVE_S:.0f}s, then hold. "
            "Every other arm joint stays at the angle read just before enable. Gripper stays off.",
            flush=True,
        )
        for name in ARM_JOINTS:
            mark = "move" if name == joint else "hold"
            print(f"[creep] {mark} {name} {math.degrees(preview[name]):+.1f} deg", flush=True)
        print("[creep] enable in 2 seconds. Ctrl+C now cancels before enable.", flush=True)
        preview_deadline = time.monotonic() + CREEP_PREVIEW_S
        while time.monotonic() < preview_deadline:
            if interrupted["flag"]:
                print("[creep] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            _stdin_line()
            time.sleep(0.05)
        start = _read_arm_positions(motors, feedback_id, timeout_ms)
        goal = _creep_goal(start, joint)
        for name, motor in motors:
            _comply, hold_kp, hold_kd = POSE_GAINS[name]
            motor.enable()
            motor.send_mit(start[name], 0.0, hold_kp, hold_kd, 0.0)
        enabled = True
        print(
            f"[creep] holding the initial position for {CREEP_SETTLE_S:.0f}s. "
            "Ctrl+C returns to this pose and then disables. Enter only freezes.",
            flush=True,
        )
        begun = time.monotonic()
        last_tick = begun
        frozen: dict[str, float] | None = None
        announced = False
        warned = False
        returning = False
        pose = dict(start)
        measured = dict(start)
        progress_mark = start[joint]
        progress_t = begun
        while not release:
            now = time.monotonic()
            dt = min(0.05, max(0.0, now - last_tick))
            last_tick = now
            elapsed = now - begun
            if interrupted["flag"]:
                interrupted["flag"] = False
                if not returning:
                    returning = True
                    frozen = None
                    announced = False
                    progress_mark = measured[joint]
                    progress_t = now
                    print("[creep] Ctrl+C: returning to the start pose, then disabling.", flush=True)
                else:
                    print("[creep] still returning to the start pose.", flush=True)
            typed = _stdin_line()
            if typed is not None:
                word = typed.strip().lower()
                if word == "release":
                    release = True
                    break
                if not returning and frozen is None:
                    frozen = dict(pose)
                    print("[creep] target frozen. Motors stay enabled.", flush=True)
            target = start if returning else goal
            if frozen is not None:
                pose = dict(frozen)
            elif elapsed <= CREEP_SETTLE_S and not returning:
                pose = dict(start)
            else:
                pose[joint] = _limited_step(pose[joint], measured[joint], target[joint], dt)
                for name in ARM_JOINTS:
                    if name != joint:
                        pose[name] = start[name]
                moved = abs(measured[joint] - progress_mark)
                if moved >= math.radians(0.3):
                    progress_mark = measured[joint]
                    progress_t = now
                stalled = now - progress_t > CREEP_STALL_S and abs(target[joint] - measured[joint]) > CREEP_LEAD_RAD
                if stalled:
                    frozen = dict(pose)
                    print(
                        f"[creep] {joint} did not follow for {CREEP_STALL_S:.0f}s. Target frozen; still holding.",
                        flush=True,
                    )
            if returning and abs(measured[joint] - start[joint]) <= CREEP_LEAD_RAD and elapsed > 0.5:
                print("[creep] back at the start pose. Disabling.", flush=True)
                release = True
                break
            line = []
            for name, motor in motors:
                _comply, hold_kp, hold_kd = POSE_GAINS[name]
                kp = CREEP_MOVE_KP if name == joint else hold_kp
                try:
                    motor.send_mit(pose[name], 0.0, kp, hold_kd, 0.0)
                    state = motor.get_state()
                except Exception as exc:
                    if frozen is None:
                        frozen = dict(pose)
                    if not warned:
                        warned = True
                        print(f"[creep] {name} command failed ({exc}). Target frozen; still holding.", flush=True)
                    continue
                if state is None:
                    if not warned and elapsed > 0.5:
                        frozen = dict(pose)
                        warned = True
                        print(f"[creep] {name} has no feedback. Target frozen; still holding.", flush=True)
                    continue
                measured[name] = state.pos
                if state.t_mos > 75.0 or state.status_code != 0 or abs(state.vel) > 0.4:
                    if frozen is None:
                        frozen = dict(pose)
                        print(
                            f"[creep] {name} fault, speed, or temperature. Target frozen; still holding.",
                            flush=True,
                        )
                elif name != joint and abs(state.pos - pose[name]) > CREEP_ERROR_RAD:
                    if frozen is None:
                        frozen = dict(pose)
                        print(
                            f"[creep] {name} left the command by more than "
                            f"{math.degrees(CREEP_ERROR_RAD):.1f} deg. Target frozen; still holding.",
                            flush=True,
                        )
                text = f"{name}={math.degrees(state.pos):+.1f}"
                if name == joint:
                    text += f" cmd={math.degrees(pose[name]):+.1f}"
                line.append(text)
            arrived = abs(pose[joint] - goal[joint]) <= 1e-4 and abs(measured[joint] - goal[joint]) <= CREEP_LEAD_RAD
            if returning:
                label = "returning"
            elif frozen is not None or (elapsed > CREEP_SETTLE_S and arrived):
                label = "holding"
            elif elapsed <= CREEP_SETTLE_S:
                label = "settling"
            else:
                label = "moving"
            if line and int(elapsed * 2) != int((elapsed - 0.01) * 2):
                print(f"[creep] {label} " + " ".join(line), flush=True)
            if label == "holding" and not announced and not returning:
                print(
                    "[creep] holding. Ctrl+C returns to the start pose and then disables.",
                    flush=True,
                )
                announced = True
            time.sleep(0.01)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if release and enabled:
            print("[creep] release accepted. Support the arm; disabling.", flush=True)
            _shutdown_many(controller, motors)
        else:
            _close_many(controller, motors)
            if enabled:
                print(
                    "[creep] exited while motors were still enabled. Support the arm now.",
                    flush=True,
                )
    return 0


def sweep_and_hold(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    joint: str,
    degrees: float,
) -> int:
    """Swing one wrist joint ±degrees around its start pose, then disable.

    Every other joint holds the pose read just before enable; the gripper
    stays off. The cycle is +deg, dwell, -deg, dwell, back to start —
    Ctrl+C at any point returns to the start pose and disables.
    """
    if joint not in SWEEP_JOINTS:
        raise SystemExit("sweep only moves joint4, joint5, or joint6 — the wrist axes")
    if not sys.stdin.isatty():
        raise SystemExit("sweep needs a terminal so Ctrl+C can return the joint before disabling")
    joints = [_lookup(name) for name in ARM_JOINTS]
    controller, motors = _open_arm(channel, feedback_id, joints)
    enabled = False
    release = False
    interrupted = {"flag": False}

    def _interrupt(_signum, _frame) -> None:
        interrupted["flag"] = True

    previous_handler = signal.signal(signal.SIGINT, _interrupt)
    try:
        preview = _read_arm_positions(motors, feedback_id, timeout_ms)
        lo, hi = JOINT_LIMITS[joint]
        lo_t = max(preview[joint] - math.radians(degrees), lo + SWEEP_LIMIT_MARGIN_RAD)
        hi_t = min(preview[joint] + math.radians(degrees), hi - SWEEP_LIMIT_MARGIN_RAD)
        if (
            hi_t - preview[joint] < SWEEP_MIN_SPAN_RAD
            and preview[joint] - lo_t < SWEEP_MIN_SPAN_RAD
        ):
            raise SystemExit(
                f"{joint} is at {math.degrees(preview[joint]):+.1f} deg, too near its limits to sweep; "
                "rotate it toward mid-range first"
            )
        print(
            f"[sweep] {joint} swings to {math.degrees(hi_t):+.0f} then {math.degrees(lo_t):+.0f} deg at "
            f"{math.degrees(SWEEP_RATE_RAD_S):.0f} deg/s, dwelling {SWEEP_DWELL_S:.1f}s at each end. "
            "Every other arm joint holds the pose read just before enable. Gripper stays off.",
            flush=True,
        )
        for name in ARM_JOINTS:
            mark = "sweep" if name == joint else "hold "
            print(f"[sweep] {mark} {name} {math.degrees(preview[name]):+.1f} deg", flush=True)
        print("[sweep] enable in 2 seconds. Ctrl+C now cancels before enable.", flush=True)
        preview_deadline = time.monotonic() + SWEEP_PREVIEW_S
        while time.monotonic() < preview_deadline:
            if interrupted["flag"]:
                print("[sweep] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            _stdin_line()
            time.sleep(0.05)
        start = _read_arm_positions(motors, feedback_id, timeout_ms)
        lo_t = max(start[joint] - math.radians(degrees), lo + SWEEP_LIMIT_MARGIN_RAD)
        hi_t = min(start[joint] + math.radians(degrees), hi - SWEEP_LIMIT_MARGIN_RAD)
        legs = [hi_t, lo_t, start[joint]]
        leg_names = ["reaching +", "reaching -", "back to "]
        from motorbridge import Mode
        for name, motor in motors:
            motor.ensure_mode(Mode.MIT, 1000)
        for name, motor in motors:
            # Overwrite any setpoint a previous program left in the drive.
            motor.send_mit(start[name], 0.0, 0.0, 0.0, 0.0)
        for name, motor in motors:
            _comply, hold_kp, hold_kd = POSE_GAINS[name]
            motor.enable()
            motor.send_mit(start[name], 0.0, hold_kp, hold_kd, 0.0)
        enabled = True
        print(
            f"[sweep] holding the start pose for {SWEEP_SETTLE_S:.0f}s, then sweeping. "
            "Ctrl+C returns to the start pose and disables.",
            flush=True,
        )
        begun = time.monotonic()
        last_tick = begun
        frozen: dict[str, float] | None = None
        warned = False
        returning = False
        return_t = 0.0
        leg_i = -1
        dwell_until = 0.0
        pose = dict(start)
        measured = dict(start)
        progress_mark = start[joint]
        progress_t = begun
        while not release:
            now = time.monotonic()
            dt = min(0.05, max(0.0, now - last_tick))
            last_tick = now
            elapsed = now - begun
            if interrupted["flag"]:
                interrupted["flag"] = False
                if not returning:
                    # The wrist axes carry no gravity load — freezing mid-swing
                    # is safe and immediate; no need to travel back first.
                    returning = True
                    return_t = now
                    frozen = dict(measured)
                    print(
                        "[sweep] Ctrl+C: freezing the wrist where it is; disabling in a moment. "
                        "Ctrl+C again forces an immediate stop.",
                        flush=True,
                    )
                else:
                    release = True
                    break
            typed = _stdin_line()
            if typed is not None:
                if typed.strip().lower() == "release":
                    release = True
                    break
                if not returning and frozen is None:
                    frozen = dict(pose)
                    print("[sweep] target frozen. Motors stay enabled. Ctrl+C returns.", flush=True)
            if frozen is not None:
                pose = dict(frozen)
            elif leg_i == 2:
                pose[joint] = _limited_step(
                    pose[joint], measured[joint], start[joint], dt, SWEEP_RATE_RAD_S,
                    SWEEP_MOVE_LEAD_RAD,
                )
                for name in ARM_JOINTS:
                    if name != joint:
                        pose[name] = start[name]
            elif elapsed <= SWEEP_SETTLE_S:
                pose = dict(start)
            else:
                if leg_i < 0:
                    leg_i = 0
                    print(f"[sweep] >>> {leg_names[leg_i]}{math.degrees(legs[leg_i]):+.0f} deg", flush=True)
                pose[joint] = _limited_step(
                    pose[joint], measured[joint], legs[leg_i], dt, SWEEP_RATE_RAD_S,
                    SWEEP_MOVE_LEAD_RAD,
                )
                for name in ARM_JOINTS:
                    if name != joint:
                        pose[name] = start[name]
                arrived = (
                    abs(measured[joint] - legs[leg_i]) <= CREEP_LEAD_RAD
                    and abs(pose[joint] - legs[leg_i]) <= 1e-4
                )
                if arrived:
                    if dwell_until <= 0.0:
                        dwell_until = now + SWEEP_DWELL_S
                    elif now >= dwell_until:
                        dwell_until = 0.0
                        leg_i += 1
                        if leg_i < 3:
                            print(
                                f"[sweep] >>> {leg_names[leg_i]}{math.degrees(legs[leg_i]):+.0f} deg",
                                flush=True,
                            )
            target_j = start[joint] if (returning or leg_i == 2) else legs[max(leg_i, 0)]
            moved = abs(measured[joint] - progress_mark)
            if moved >= math.radians(0.3):
                progress_mark = measured[joint]
                progress_t = now
            if (
                frozen is None
                and elapsed > SWEEP_SETTLE_S
                and now - progress_t > CREEP_STALL_S
                and abs(target_j - measured[joint]) > CREEP_LEAD_RAD
            ):
                frozen = dict(pose)
                print(
                    f"[sweep] {joint} did not follow for {CREEP_STALL_S:.0f}s. Target frozen; still holding.",
                    flush=True,
                )
            if returning and now - return_t >= 0.5:
                print("[sweep] frozen in place. Disabling.", flush=True)
                release = True
                break
            if leg_i == 2 and not returning:
                if (
                    abs(measured[joint] - start[joint]) <= CREEP_LEAD_RAD
                    and abs(pose[joint] - start[joint]) <= 1e-4
                ):
                    print("[sweep] back at the start pose. Disabling.", flush=True)
                    release = True
                    break
            line = []
            for name, motor in motors:
                _comply, hold_kp, hold_kd = POSE_GAINS[name]
                if name == joint and leg_i >= 0 and frozen is None and not returning:
                    hold_kd = SWEEP_MOVE_KD
                try:
                    motor.send_mit(pose[name], 0.0, hold_kp, hold_kd, 0.0)
                    state = motor.get_state()
                except Exception as exc:
                    if frozen is None:
                        frozen = dict(pose)
                    if not warned:
                        warned = True
                        print(f"[sweep] {name} command failed ({exc}). Target frozen; still holding.", flush=True)
                    continue
                if state is None:
                    if not warned and elapsed > 0.5:
                        frozen = dict(pose)
                        warned = True
                        print(f"[sweep] {name} has no feedback. Target frozen; still holding.", flush=True)
                    continue
                measured[name] = state.pos
                if state.t_mos > 75.0:
                    reason = f"{name} temperature {state.t_mos:.0f}C"
                elif state.status_code != 0:
                    reason = f"{name} fault 0x{state.status_code:X}"
                elif abs(state.vel) > SWEEP_FAULT_VEL_RAD_S:
                    reason = f"{name} speed {state.vel:+.2f} rad/s"
                else:
                    reason = None
                if reason is not None:
                    if frozen is None:
                        frozen = dict(pose)
                        print(
                            f"[sweep] {reason}. Target frozen; still holding.",
                            flush=True,
                        )
                elif name != joint and abs(state.pos - pose[name]) > CREEP_ERROR_RAD:
                    if frozen is None:
                        frozen = dict(pose)
                        print(
                            f"[sweep] {name} left the command by more than "
                            f"{math.degrees(CREEP_ERROR_RAD):.1f} deg. Target frozen; still holding.",
                            flush=True,
                        )
                text = f"{name}={math.degrees(state.pos):+.1f}"
                if name == joint:
                    text += f" cmd={math.degrees(pose[name]):+.1f}"
                line.append(text)
            if line and int(elapsed * 2) != int((elapsed - 0.01) * 2):
                label = (
                    "frozen" if frozen is not None
                    else "returning" if returning
                    else "settling" if elapsed <= SWEEP_SETTLE_S
                    else "dwelling" if dwell_until > 0.0
                    else "sweeping"
                )
                print(f"[sweep] {label} " + " ".join(line), flush=True)
            time.sleep(0.01)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if release and enabled:
            print("[sweep] release accepted. Support the arm; disabling.", flush=True)
            _shutdown_many(controller, motors)
        else:
            _close_many(controller, motors)
            if enabled:
                print(
                    "[sweep] exited while motors were still enabled. Support the arm now.",
                    flush=True,
                )
    return 0


def sweep_at_home(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    path_file: Path,
    joint: str | None = None,
    degrees: float = 0.0,
    sets: dict | None = None,
    offsets: dict | None = None,
) -> int:
    """Ride to the taught home pose (with optional per-joint overrides),
    sweep one wrist joint there, then hold until Ctrl+C lowers to rest.

    At the fold the gripper sits against joint2, so swinging a wrist axis
    there can collide. The arm rides the same wrist-tucked route lift uses;
    the return lands on the fold and relaxes before disabling — it never
    powers down mid-air. sets/offsets take degrees and only touch this run's
    target — the saved path file is not modified. With joint=None there is
    no sweep: it just stands at the (possibly overridden) home pose.
    """
    if joint is not None and joint not in SWEEP_JOINTS:
        raise SystemExit("sweep only moves joint4, joint5, or joint6 — the wrist axes")
    if not sys.stdin.isatty():
        raise SystemExit("sweep needs a terminal so Ctrl+C can lower the arm before disabling")
    rest_raw, points = _load_lift_path(path_file)
    home = dict(zip(ARM_JOINTS, points[-1]))
    rest = dict(zip(ARM_JOINTS, rest_raw))
    overridden = set(sets or {}) | set(offsets or {})
    for name, deg in (sets or {}).items():
        home[name] = math.radians(deg)
    for name, deg in (offsets or {}).items():
        home[name] += math.radians(deg)
    for name in overridden:
        lo, hi = JOINT_LIMITS[name]
        if not lo < home[name] < hi:
            raise SystemExit(
                f"{name} target {math.degrees(home[name]):+.1f} deg is outside its "
                f"{math.degrees(lo):.0f}..{math.degrees(hi):.0f} deg limit"
            )
    if sets or offsets:
        print("[sweep] adjusted pose " + _deg_line(_q_of(home)), flush=True)
    joints = [_lookup(name) for name in ARM_JOINTS]
    controller, motors = _open_arm(channel, feedback_id, joints)
    enabled = release = done = False
    interrupted, previous_handler = _install_interrupt()
    try:
        preview = _read_arm_positions(motors, feedback_id, timeout_ms)
        legs: list[float] = []
        if joint is not None:
            lo, hi = JOINT_LIMITS[joint]
            lo_t = max(home[joint] - math.radians(degrees), lo + SWEEP_LIMIT_MARGIN_RAD)
            hi_t = min(home[joint] + math.radians(degrees), hi - SWEEP_LIMIT_MARGIN_RAD)
            if (
                hi_t - home[joint] < SWEEP_MIN_SPAN_RAD
                and home[joint] - lo_t < SWEEP_MIN_SPAN_RAD
            ):
                raise SystemExit(
                    f"{joint} sits at {math.degrees(home[joint]):+.1f} deg in the taught home, "
                    "too near its limits to sweep; teach a home with it nearer mid-range"
                )
            legs = [hi_t, lo_t, home[joint]]
        outbound = _travel_route(list(_q_of(preview)), list(_q_of(home)))
        out_s = _path_duration(
            _path_lengths(outbound)[-1], LIFT_TRAVEL_SPEED_RAD_S, LIFT_TRAVEL_MIN_PATH_S
        )
        if joint is not None:
            print(
                f"[sweep] rides to the pose first (~{out_s:.0f}s), then {joint} "
                f"swings to {math.degrees(legs[0]):+.0f} then {math.degrees(legs[1]):+.0f} deg at "
                f"{math.degrees(SWEEP_RATE_RAD_S):.0f} deg/s, dwelling {SWEEP_DWELL_S:.1f}s each end. "
                "It keeps holding until Ctrl+C, which rides back to rest and disables. "
                "Gripper stays off.",
                flush=True,
            )
        else:
            print(
                f"[sweep] rides to the pose (~{out_s:.0f}s) and holds it. "
                "Ctrl+C rides back to rest and disables. Gripper stays off.",
                flush=True,
            )
        print("[sweep] home " + _deg_line(_q_of(home)), flush=True)
        print("[sweep] enable in 2 seconds. Ctrl+C now cancels before enable.", flush=True)
        preview_deadline = time.monotonic() + SWEEP_PREVIEW_S
        while time.monotonic() < preview_deadline:
            if interrupted["flag"]:
                print("[sweep] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            _stdin_line()
            time.sleep(0.05)
        start = _read_arm_positions(motors, feedback_id, timeout_ms)
        path = _travel_route(list(_q_of(start)), list(_q_of(home)))
        cum = _path_lengths(path)
        seconds = _path_duration(cum[-1], LIFT_TRAVEL_SPEED_RAD_S, LIFT_TRAVEL_MIN_PATH_S)
        leg_names = ["reaching +", "reaching -", "back to "]
        from motorbridge import Mode
        for name, motor in motors:
            motor.ensure_mode(Mode.MIT, 1000)
        for name, motor in motors:
            # Overwrite any setpoint a previous program left in the drive.
            motor.send_mit(start[name], 0.0, 0.0, 0.0, 0.0)
        for name, motor in motors:
            _comply, hold_kp, hold_kd = POSE_GAINS[name]
            motor.enable()
            # kp stays 0 for the first tick; the ramp phase raises it gradually.
            motor.send_mit(start[name], 0.0, 0.0, hold_kd, 0.0)
        enabled = True
        print(
            "[sweep] riding to home. Ctrl+C at any point lowers to rest and disables; "
            "during the descent it is ignored — type release to force off.",
            flush=True,
        )
        begun = time.monotonic()
        last_tick = begun
        phase, phase_t0 = "ramp", begun
        tau = 0.0
        stall_since: float | None = None
        frozen: dict[str, float] | None = None
        depart_from: list[float] | None = None
        depart_to: list[float] | None = None
        fade_from = 1.0
        fade_target: list[float] | None = None
        kp_scale = 1.0
        warned = False
        why = ""
        leg_i = -1
        dwell_until = 0.0
        progress_mark = start[joint] if joint is not None else 0.0
        progress_t = begun
        pose = dict(start)
        measured = dict(start)
        next_log = begun
        while not release and not done:
            now = time.monotonic()
            dt = min(0.05, max(0.0, now - last_tick))
            last_tick = now
            if interrupted["flag"]:
                interrupted["flag"] = False
                if phase in ("depart", "return", "fade"):
                    print("[sweep] already lowering; wait for it.", flush=True)
                else:
                    # Ride back from the measured pose, never from a stale target.
                    path = _travel_route(list(_q_of(measured)), list(_q_of(rest)))
                    cum = _path_lengths(path)
                    seconds = _path_duration(
                        cum[-1], LIFT_TRAVEL_SPEED_RAD_S, LIFT_TRAVEL_MIN_PATH_S
                    )
                    tau, stall_since = 0.0, None
                    depart_from = list(_q_of(pose))
                    depart_to = list(_q_of(measured))
                    frozen = None
                    why = ""
                    if _span(depart_from, depart_to) > math.radians(0.5):
                        phase, phase_t0 = "depart", now
                    else:
                        depart_from = depart_to = None
                        phase = "return"
                    print(
                        f"[sweep] Ctrl+C: lowering to rest over about {seconds:.0f}s, "
                        "then switching off.",
                        flush=True,
                    )
            typed = _stdin_line()
            if typed is not None:
                if typed.strip().lower() == "release":
                    release = True
                    break
                if frozen is None and phase not in ("depart", "return", "fade"):
                    why = "typed"
                    frozen = dict(pose)
                    print(
                        "[sweep] target frozen. Motors stay enabled. Ctrl+C lowers to rest.",
                        flush=True,
                    )
            if frozen is not None:
                pose = dict(frozen)
            elif phase == "ramp":
                # Stiffen gradually after enable so a stale setpoint cannot
                # snap the arm — same ramp lift uses.
                kp_scale = _smooth((now - phase_t0) / LIFT_RAMP_S)
                pose = dict(start)
            elif phase in ("travel", "return"):
                pose = dict(zip(ARM_JOINTS, _path_point(path, cum, _path_progress(tau, seconds, cum[-1]))[0]))
            elif phase == "depart" and depart_from is not None and depart_to is not None:
                blend = _smooth((now - phase_t0) / LIFT_DEPART_S)
                pose = dict(
                    zip(ARM_JOINTS, (a + (b - a) * blend for a, b in zip(depart_from, depart_to)))
                )
            elif phase == "fade" and fade_target is not None:
                kp_scale = fade_from * (1.0 - _smooth((now - phase_t0) / LIFT_FADE_S))
                pose = dict(zip(ARM_JOINTS, fade_target))
            elif phase == "sweep":
                pose[joint] = _limited_step(
                    pose[joint], measured[joint], legs[leg_i], dt, SWEEP_RATE_RAD_S,
                    SWEEP_MOVE_LEAD_RAD,
                )
                for name in ARM_JOINTS:
                    if name != joint:
                        pose[name] = home[name]
            else:
                pose = dict(home)
            fault = None
            line = []
            for name, motor in motors:
                _comply, hold_kp, hold_kd = POSE_GAINS[name]
                if phase == "sweep" and name == joint and frozen is None:
                    hold_kd = SWEEP_MOVE_KD
                try:
                    motor.send_mit(pose[name], 0.0, hold_kp * kp_scale, hold_kd * kp_scale, 0.0)
                    state = motor.get_state()
                except Exception as exc:
                    if frozen is None:
                        why = f"{name} send failed"
                        frozen = dict(pose)
                    if not warned:
                        warned = True
                        print(
                            f"[sweep] {name} command failed ({exc}). Target frozen; still holding.",
                            flush=True,
                        )
                    continue
                if state is None:
                    if not warned:
                        why = f"{name} no feedback"
                        frozen = dict(pose)
                        warned = True
                        print(
                            f"[sweep] {name} has no feedback. Target frozen; still holding.",
                            flush=True,
                        )
                    continue
                measured[name] = state.pos
                if state.t_mos > 75.0:
                    fault = f"{name} temperature {state.t_mos:.0f}C"
                elif state.status_code != 0:
                    fault = f"{name} fault 0x{state.status_code:X}"
                elif phase in ("settle", "sweep", "hold"):
                    if abs(state.vel) > SWEEP_FAULT_VEL_RAD_S:
                        fault = f"{name} speed {state.vel:+.2f} rad/s"
                    elif name != joint and abs(state.pos - pose[name]) > LIFT_LEAD_RAD:
                        if frozen is None:
                            why = f"{name} off pose"
                            frozen = dict(pose)
                            print(
                                f"[sweep] {name} left the command by more than "
                                f"{math.degrees(LIFT_LEAD_RAD):.1f} deg. Target frozen; still holding.",
                                flush=True,
                            )
                text = f"{name}={math.degrees(state.pos):+.1f}"
                if joint is not None and name == joint:
                    text += f" cmd={math.degrees(pose[name]):+.1f}"
                line.append(text)
            if fault is not None and frozen is None:
                why = fault
                frozen = dict(pose)
                print(
                    f"[sweep] {fault}. Target frozen; still holding.",
                    flush=True,
                )
            if phase in ("travel", "return") and frozen is None:
                worst = max(abs(measured[n] - pose[n]) for n in ARM_JOINTS)
                if worst <= LIFT_LEAD_RAD:
                    stall_since = None
                    tau += dt
                elif stall_since is None:
                    stall_since = now
                elif now - stall_since > LIFT_STALL_S:
                    landed = phase == "return" and _span(_q_of(pose), path[-1]) <= LIFT_LAND_RAD
                    if landed and _landed_supported(_q_of(measured)):
                        phase, phase_t0, fade_from = "fade", now, 1.0
                        fade_target = list(_q_of(measured))
                        print("[sweep] resting on the fold near the rest pose; relaxing.", flush=True)
                    else:
                        why = "off path"
                        frozen = dict(measured)
                        print(
                            f"[sweep] a joint is {math.degrees(worst):.1f} deg off the path; "
                            "something may be in the way. Stopped; holding here. "
                            "Ctrl+C lowers to rest, or type release to switch off.",
                            flush=True,
                        )
            if phase == "sweep" and frozen is None:
                if abs(measured[joint] - progress_mark) >= math.radians(0.3):
                    progress_mark, progress_t = measured[joint], now
                if (
                    now - progress_t > CREEP_STALL_S
                    and abs(legs[leg_i] - measured[joint]) > CREEP_LEAD_RAD
                ):
                    why = f"{joint} stalled"
                    frozen = dict(pose)
                    print(
                        f"[sweep] {joint} did not follow for {CREEP_STALL_S:.0f}s. "
                        "Target frozen; still holding. Ctrl+C lowers to rest.",
                        flush=True,
                    )
                arrived = (
                    abs(measured[joint] - legs[leg_i]) <= CREEP_LEAD_RAD
                    and abs(pose[joint] - legs[leg_i]) <= 1e-4
                )
                if arrived:
                    if dwell_until <= 0.0:
                        dwell_until = now + SWEEP_DWELL_S
                    elif now >= dwell_until:
                        dwell_until = 0.0
                        leg_i += 1
                        if leg_i < 3:
                            print(
                                f"[sweep] >>> {leg_names[leg_i]}{math.degrees(legs[leg_i]):+.0f} deg",
                                flush=True,
                            )
                        else:
                            phase = "hold"
                            print(
                                "[sweep] sweep done. Holding at home; Ctrl+C lowers to rest.",
                                flush=True,
                            )
            if phase == "ramp" and now - phase_t0 >= LIFT_RAMP_S:
                phase, phase_t0, kp_scale = "travel", now, 1.0
            elif phase == "travel" and frozen is None and tau >= seconds:
                phase, phase_t0, leg_i = "settle", now, -1
                print(f"[sweep] at home; settling {SWEEP_SETTLE_S:.0f}s.", flush=True)
            elif phase == "settle" and now - phase_t0 >= SWEEP_SETTLE_S:
                if joint is None:
                    phase = "hold"
                    print("[sweep] holding the pose; Ctrl+C lowers to rest.", flush=True)
                else:
                    phase, leg_i = "sweep", 0
                    progress_mark, progress_t = measured[joint], now
                    print(f"[sweep] >>> {leg_names[0]}{math.degrees(legs[0]):+.0f} deg", flush=True)
            elif phase == "depart" and now - phase_t0 >= LIFT_DEPART_S:
                depart_from = depart_to = None
                phase = "return"
            elif phase == "return" and frozen is None and tau >= seconds:
                if _landed_supported(_q_of(measured)):
                    phase, phase_t0, fade_from = "fade", now, 1.0
                    fade_target = list(_q_of(pose))
                    print("[sweep] back at rest; relaxing, then switching off.", flush=True)
                else:
                    why = "not landed"
                    frozen = dict(measured)
                    print(
                        "[sweep] the path ended off the fold (joints 2/3 ~0 deg); refusing to "
                        "relax mid-air. Hold the arm, then type release to switch off, "
                        "or Ctrl+C to try the return again.",
                        flush=True,
                    )
            elif phase == "fade" and now - phase_t0 >= LIFT_FADE_S:
                done = True
                break
            if now >= next_log:
                next_log = now + 0.5
                label = (
                    f"stopped({why})" if frozen is not None
                    else "dwelling" if phase == "sweep" and dwell_until > 0.0
                    else {
                        "ramp": "stiffening", "travel": "to home", "settle": "settling",
                        "sweep": "sweeping", "hold": "at home", "depart": "leaving",
                        "return": "lowering", "fade": "relaxing",
                    }[phase]
                )
                if phase in ("travel", "return") and frozen is None and seconds > 0.0:
                    label += f" {100.0 * min(1.0, tau / seconds):3.0f}%"
                print(f"[sweep] {label} " + " ".join(line), flush=True)
            time.sleep(LIFT_TICK_S)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if enabled and (release or done):
            print("[sweep] disabling. Support the arm if it is not on the fold.", flush=True)
            _shutdown_many(controller, motors, "sweep")
            if done:
                print("[sweep] motors off; the arm is back at rest.", flush=True)
        else:
            _close_many(controller, motors)
            if enabled:
                print(
                    "[sweep] exited while motors were still enabled. Support the arm now.",
                    flush=True,
                )
    return 0


def hold_pose(channel: str, feedback_id: int, timeout_ms: int) -> int:
    """Lock whatever pose the arm is in. No joint is commanded to a new angle."""
    if not sys.stdin.isatty():
        raise SystemExit("hold needs a terminal so you can type release after supporting the arm")
    joints = [_lookup(name) for name in ARM_JOINTS]
    controller, motors = _open_arm(channel, feedback_id, joints)
    enabled = False
    release = False
    interrupted = {"flag": False}

    def _interrupt(_signum, _frame) -> None:
        interrupted["flag"] = True

    previous_handler = signal.signal(signal.SIGINT, _interrupt)
    try:
        print(
            "[hold] support the arm in the raised pose. Enable in 2 seconds. Ctrl+C now cancels.",
            flush=True,
        )
        deadline = time.monotonic() + CREEP_PREVIEW_S
        while time.monotonic() < deadline:
            if interrupted["flag"]:
                print("[hold] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            time.sleep(0.05)
        start = _read_arm_positions(motors, feedback_id, timeout_ms)
        for name, motor in motors:
            _comply, hold_kp, hold_kd = POSE_GAINS[name]
            kp = CREEP_MOVE_KP if name in ("joint2", "joint3") else hold_kp
            motor.enable()
            motor.send_mit(start[name], 0.0, kp, hold_kd, 0.0)
            print(f"[hold] {name} {math.degrees(start[name]):+.1f} deg", flush=True)
        enabled = True
        print(
            "[hold] holding this pose. Ease your hand off. Ctrl+C keeps holding. "
            "Support the arm, then type release to disable.",
            flush=True,
        )
        begun = time.monotonic()
        while not release:
            if interrupted["flag"]:
                interrupted["flag"] = False
                print(
                    "[hold] Ctrl+C does not disable. Motors stay on. Support the arm, then type release.",
                    flush=True,
                )
            typed = _stdin_line()
            if typed is not None and typed.strip().lower() == "release":
                print("[hold] release accepted. Support the arm; disabling.", flush=True)
                release = True
                break
            elapsed = time.monotonic() - begun
            line = []
            for name, motor in motors:
                _comply, hold_kp, hold_kd = POSE_GAINS[name]
                kp = CREEP_MOVE_KP if name in ("joint2", "joint3") else hold_kp
                try:
                    motor.send_mit(start[name], 0.0, kp, hold_kd, 0.0)
                    state = motor.get_state()
                except Exception as exc:
                    print(f"[hold] {name} command failed ({exc}). Still trying to hold.", flush=True)
                    continue
                if state is not None:
                    line.append(f"{name}={math.degrees(state.pos):+.1f}")
            if line and int(elapsed * 2) != int((elapsed - 0.01) * 2):
                print("[hold] " + " ".join(line), flush=True)
            time.sleep(0.01)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if release and enabled:
            _shutdown_many(controller, motors)
        else:
            _close_many(controller, motors)
            if enabled:
                print("[hold] exited while motors were still enabled. Support the arm now.", flush=True)
    return 0


def _span(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _deg_line(pose) -> str:
    return " ".join(f"{name}={math.degrees(value):+.1f}" for name, value in zip(ARM_JOINTS, pose))


def _lift_gains(name: str) -> tuple[float, float]:
    """The gains hold already held this arm with: kp 400 on joints 2 and 3."""
    _comply, hold_kp, hold_kd = POSE_GAINS[name]
    return (CREEP_MOVE_KP if name in ("joint2", "joint3") else hold_kp), hold_kd


def _read_raw_positions(motors, feedback_id: int, timeout_ms: int) -> list[float]:
    """Read 0x7019 without the URDF limits; this arm's zero points are not calibrated."""
    out = []
    for name, motor in motors:
        for _attempt in range(3):
            try:
                value = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
                break
            except Exception as exc:
                raise_if_bus_down(exc)
                last_exc = exc
        else:
            raise SystemExit(
                f"{name} did not answer the position read 3 times in a row ({last_exc}); "
                "check the CAN wiring and USB2CAN adapter before moving"
            )
        if not math.isfinite(value) or abs(value) > _POSITION_LIMIT_RAD:
            raise SystemExit(f"{name} reads {value} rad, which is not a usable angle; not moving")
        out.append(float(value))
    return out


def _path_lengths(poses) -> list[float]:
    """Cumulative path length, measured by the joint that moves most."""
    cum = [0.0]
    for a, b in zip(poses, poses[1:]):
        cum.append(cum[-1] + _span(a, b))
    return cum


def _path_duration(length: float, speed: float = LIFT_SPEED_RAD_S, floor: float = LIFT_MIN_PATH_S) -> float:
    """Travel time so the SMOOTHSTEP PEAK path rate equals `speed` (rad/s of
    path length): sigma peaks at 1.5x its average, so T = 1.5L/v. Each joint
    covers at most a segment's span inside that segment, so no joint peaks
    past `speed`. Direction changes at segment joins still swap joint
    velocities at once — bounded, not smoothed."""
    if length <= 1e-6:
        return 0.0
    return max(floor, 1.5 * length / speed)


def _path_progress(tau: float, duration: float, length: float) -> float:
    if duration <= 0.0:
        return length
    return length * _smooth(tau / duration)


def _path_point(poses, cum, sigma: float) -> tuple[list[float], int]:
    """The pose at path length sigma, and the segment it lies on."""
    last = len(poses) - 2
    if last < 0:
        return list(poses[0]), 0
    sigma = min(max(sigma, 0.0), cum[-1])
    for seg in range(last + 1):
        if sigma <= cum[seg + 1] or seg == last:
            span = cum[seg + 1] - cum[seg]
            blend = 1.0 if span <= 0.0 else min(max((sigma - cum[seg]) / span, 0.0), 1.0)
            a, b = poses[seg], poses[seg + 1]
            return [x + (y - x) * blend for x, y in zip(a, b)], seg
    return list(poses[-1]), last


def _dedupe_poses(poses) -> list[list[float]]:
    out = [list(poses[0])]
    for pose in poses[1:]:
        if _span(pose, out[-1]) > 1e-4:
            out.append(list(pose))
    return out


def _way_back(poses, seg: int, start, measured=None) -> list[list[float]] | None:
    """From start, back through the points already passed, to poses[0].

    With `measured` given, the anchor is the projection of the ARM's
    actual pose onto the reached segments — never deeper than where it
    actually is. `seg` counts the commanded position: past an obstacle
    that stopped the arm the command index has run ahead of it, so poses
    the arm never traversed sit inside poses[:seg+1]; replaying them
    splices an unverified leg into the route (and drives straight into
    the block). None when measured projects off every reached segment
    beyond tracking + carry bounds — an unexplained pose is not a
    route."""
    if measured is not None:
        bound = LIFT_LEAD_RAD + LIFT_HANDOFF_ERR_RAD
        best_k, best_p, best_d = None, None, None
        for k in range(min(seg, len(poses) - 2) + 1):
            a, b = poses[k], poses[k + 1]
            span2 = sum((x - y) ** 2 for x, y in zip(b, a))
            t = 0.0 if span2 <= 0.0 else min(max(
                sum((x - y) * (z - y)
                    for x, y, z in zip(measured, a, b)) / span2,
                0.0), 1.0)
            p = [x + (y - x) * t for x, y in zip(a, b)]
            d = _span(p, measured)
            if best_d is None or d < best_d:
                best_k, best_p, best_d = k, p, d
        if best_d is None or best_d > bound:
            return None
        return _dedupe_poses(
            [list(start), best_p]
            + list(reversed(poses[: best_k + 1])))
    return _dedupe_poses([start] + list(reversed(poses[: seg + 1])))


def _travel_route(start, goal) -> list[list[float]]:
    """The efficient joint-space leg between two poses. The wrist (joints
    4/5/6) tucks to neutral before the body swings and articulates only after
    the body is at the goal. The tuck is a shortcut, not a verified-clear
    route — the way down joins the taught corridor instead (see
    _return_route)."""
    tuck = [0.0, 0.0, 0.0]
    return _dedupe_poses([
        list(start),
        list(start[:3]) + tuck,
        list(goal[:3]) + tuck,
        list(goal),
    ])


def _return_route(start, points, rest, hand_path=None, measured=None):
    """The way down: rejoin the taught corridor at its last point (the pose
    the hold just kept), then replay every taught point backwards to rest.

    Returns (route, refused_joint).

    A complete hand record is checked FIRST. `hand_path` is the measured
    poses the hold loop recorded while the hand carried the arm — the same
    class of evidence as the corridor. Reversed replay is valid only when
    the record still spans the excursion: the arm's MEASURED pose sits on
    the record — inside LIFT_JOIN_EPS_RAD of some recorded point, whose
    prefix is replayed (tail points beyond it are dropped, they are not
    where the arm is; `measured` defaults to `start` for callers without
    a separate reading); first pose on the
    corridor endpoint within LIFT_HANDOFF_ERR_RAD — the head of a
    complete record is the hold's entry pose, and home->entry is the
    carry-sag offset the same spring cap already bounds everywhere in
    hold (the arm demonstrably occupies it whenever loaded; it is not an
    arbitrary route segment). A full deque means the head was dropped —
    the record is incomplete by construction and is refused, never
    auto-replayed into chords nobody traversed. When `start` is a frozen
    target it can sit up to the handoff cap off `measured`: the first leg
    start->record[-1] is that same bounded spring pull-back, not a new
    chord.

    The ONLY unverified join is the degenerate one: the arm's measured
    pose already sits on the corridor endpoint within LIFT_JOIN_EPS_RAD
    — inside the hold's own tracking noise there is no leg left to
    verify. Anything farther out with no valid record is refused: an
    envelope of poses is not proof the leg between them was ever
    traversed.

    Every corridor point stays on the route: they encode coupled
    articulation (the wrist curls deeper first to clear the folding body),
    and skipping any of them would splice in a straight segment nobody
    demonstrated — the same unverified shortcut as tuck-to-zero."""
    home = list(points[-1])
    anchor = list(measured) if measured is not None else list(start)
    if hand_path and len(hand_path) < LIFT_RETURN_TRACK_MAX:
        # The arm must sit ON the record: the latest point inside the join
        # noise of the measured pose anchors the replay. Tail points past
        # it were traversed beyond where the arm now is, so only the
        # verified prefix is replayed; a pose off the record entirely is
        # not a covered leg.
        tail = None
        for k in range(len(hand_path) - 1, -1, -1):
            if _span(hand_path[k], anchor) <= LIFT_JOIN_EPS_RAD:
                tail = k
                break
        head_ok = all(abs(hand_path[0][i] - home[i]) <= LIFT_HANDOFF_ERR_RAD
                      for i in range(len(ARM_JOINTS)))
        if tail is not None and head_ok:
            return _dedupe_poses(
                [list(start)]
                + [list(q) for q in reversed(list(hand_path)[: tail + 1])]
                + list(reversed(points)) + [list(rest)]), None
    refused, ratio = None, 0.0
    for i, name in enumerate(ARM_JOINTS):
        r = abs(anchor[i] - home[i]) / LIFT_JOIN_EPS_RAD
        if r > ratio:
            ratio, refused = r, name
    if ratio <= 1.0:
        return _dedupe_poses([list(start)] + list(reversed(points))
                             + [list(rest)]), None
    return None, refused


def _freeze_target(target, measured):
    """Freeze without dumping the load: keep each joint's spring error,
    capped at LIFT_HANDOFF_ERR_RAD — that error IS the kp torque holding
    the pose, so stepping it to zero can drop the joint.

    No evidence available at freeze time can prove an error is a harmless
    press rather than the carry. The learned hold bias is sampled once at
    the settled pose — stale the moment a push moves the arm — a ~zero
    bias reads 'unknown', not 'no load', and a lag pointing along the
    remaining route is equally consistent with a motor that simply cannot
    hold the weight. Unknown, stale, and confirmed-unloaded cannot be told
    apart by an error direction, so NOTHING is ever released on direction
    grounds: the bounded error stays either way. The cap bounds how hard
    a pressed joint keeps pressing; a dropped carry torque is a fall."""
    out = []
    for t, m in zip(target, measured):
        e = t - m
        out.append(m + min(max(e, -LIFT_HANDOFF_ERR_RAD),
                           LIFT_HANDOFF_ERR_RAD))
    return out


def _load_lift_path(path_file: Path) -> tuple[list[float], list[list[float]]]:
    try:
        data = json.loads(Path(path_file).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(
            f"no taught path at {path_file}. Run teach first: python3 scripts/rs_bringup.py teach"
        ) from None
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read the taught path {path_file}: {exc}") from None
    if not isinstance(data, dict) or data.get("joints") != list(ARM_JOINTS):
        raise SystemExit(f"{path_file} is not a joint1-joint6 lift path; run teach again")

    def pose(value, label: str) -> list[float]:
        usable = (
            isinstance(value, list)
            and len(value) == len(ARM_JOINTS)
            and all(
                isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and abs(v) <= _POSITION_LIMIT_RAD
                for v in value
            )
        )
        if not usable:
            raise SystemExit(f"{path_file}: {label} is not six usable angles; run teach again")
        return [float(v) for v in value]

    rest = pose(data.get("rest"), "rest")
    if not _rest_is_folded(rest):
        raise SystemExit(
            f"{path_file}: the taught rest {_deg_line(rest)} is not the folded rest pose "
            "(joints 2/3 ~0 deg, 4/5 ~30 deg after zeroing). The arm would relax mid-air "
            "at the end; run teach again starting from the zeroed rest pose"
        )
    raw = data.get("points")
    if not isinstance(raw, list) or not raw or len(raw) > LIFT_MAX_POINTS:
        raise SystemExit(f"{path_file} has no usable points; run teach again")
    points = [pose(item, f"point {index}") for index, item in enumerate(raw, start=1)]
    for index, (before, after) in enumerate(zip([rest] + points, points), start=1):
        if _span(before, after) > TEACH_JUMP_RAD:
            raise SystemExit(
                f"{path_file}: point {index} is more than {math.degrees(TEACH_JUMP_RAD):.0f} deg "
                "from the one before it; run teach again"
            )
    if _span(points[-1], rest) < LIFT_MIN_TARGET_RAD:
        raise SystemExit(f"{path_file}: the taught pose is the rest pose; run teach again")
    # "home" is the grasping initial position — the pose Enter locked. Older
    # files lack it; a present one must agree with the last path point.
    if "home" in data and _span(pose(data["home"], "home"), points[-1]) > math.radians(1.0):
        raise SystemExit(f"{path_file}: home does not match the last point; run teach again")
    return rest, points


def _install_interrupt() -> tuple[dict, object]:
    interrupted = {"flag": False}

    def _interrupt(_signum, _frame) -> None:
        interrupted["flag"] = True

    return interrupted, signal.signal(signal.SIGINT, _interrupt)


def _save_lift_path(path_file: Path, rest, points) -> None:
    data = {
        "format": "rebotrs-lift-path-1",
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "joints": list(ARM_JOINTS),
        "rest": list(rest),
        "points": [list(point) for point in points],
        # The grasping stage starts from here: the last pose Enter locked.
        "home": list(points[-1]),
    }
    path_file = Path(path_file)
    path_file.parent.mkdir(parents=True, exist_ok=True)
    path_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    _load_lift_path(path_file)
    print(f"[teach] saved {len(points)} points to {path_file}", flush=True)
    print("[teach] home pose " + _deg_line(points[-1]), flush=True)


def teach_path(channel: str, feedback_id: int, timeout_ms: int, path_file: Path) -> int:
    """Motors stay off. Record the path while the operator lifts the arm by hand."""
    if not sys.stdin.isatty():
        raise SystemExit("teach needs a terminal so you can press Enter at the pose to hold")
    joints = [_lookup(name) for name in ARM_JOINTS]
    controller, motors = _open_arm(channel, feedback_id, joints)
    interrupted, previous_handler = _install_interrupt()
    try:
        rest = _read_raw_positions(motors, feedback_id, timeout_ms)
        print("[teach] motors stay off (teach --allow-motion adds light damping). rest " + _deg_line(rest), flush=True)
        if not _rest_is_folded(rest):
            raise SystemExit(
                "[teach] that rest is not the folded rest pose (joints 2/3 ~0 deg, 4/5 "
                "~30 deg after zeroing). Fold the arm back to the pose the zeros were "
                "written at first; starting mid-air would record a floating 'rest' "
                "the arm later relaxes into unsupported."
            )
        print(
            "[teach] lift the arm slowly by hand the way it should go; points are recorded as it "
            "moves. Hold it still at the pose to keep and press Enter. Ctrl+C discards.",
            flush=True,
        )
        points: list[list[float]] = []
        last = previous = rest
        next_sample = next_log = time.monotonic()
        while True:
            if interrupted["flag"]:
                print("[teach] discarded; nothing saved.", flush=True)
                return 1
            typed = _stdin_line()
            now = time.monotonic()
            if typed is None and now < next_sample:
                time.sleep(0.02)
                continue
            next_sample = now + TEACH_SAMPLE_S
            try:
                pose = _read_raw_positions(motors, feedback_id, timeout_ms)
            except BusDownError:
                raise
            except Exception as exc:
                hint = " Press Enter again." if typed is not None else ""
                print(f"[teach] read failed ({exc}); still recording.{hint}", flush=True)
                continue
            if _span(pose, previous) > TEACH_JUMP_RAD:
                raise SystemExit("[teach] a joint reading jumped (encoder wrap or bad read); nothing saved")
            previous = pose
            if typed is not None:
                if _span(pose, rest) < LIFT_MIN_TARGET_RAD:
                    print("[teach] the arm is still at rest. Lift it first, then press Enter.", flush=True)
                    continue
                if _span(pose, last) > math.radians(0.5):
                    points.append(pose)
                break
            if _span(pose, last) >= TEACH_STEP_RAD:
                points.append(pose)
                last = pose
                print(f"[teach] point {len(points)} " + _deg_line(pose), flush=True)
            elif now >= next_log:
                print("[teach] now " + _deg_line(pose), flush=True)
            if now >= next_log:
                next_log = now + 1.0
        _save_lift_path(path_file, rest, points)
        print(
            "[teach] motors are off: lower the arm back to rest by hand now. "
            "Then run: python3 scripts/rs_bringup.py lift --allow-motion",
            flush=True,
        )
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        _close_many(controller, motors)
    return 0


def _lift_rest(motors, feedback_id: int, timeout_ms: int, taught_rest=None, rest=None) -> list[float]:
    """Read the start pose; with taught_rest given, refuse starts far from it."""
    if rest is None:
        rest = _read_raw_positions(motors, feedback_id, timeout_ms)
    if taught_rest is None:
        return rest
    over = [
        name
        for name, now, taught in zip(ARM_JOINTS, rest, taught_rest)
        if abs(now - taught) > (LIFT_REST_TOL_JOINT1_RAD if name == "joint1" else LIFT_REST_TOL_RAD)
    ]
    if over:
        raise SystemExit(
            "[lift] the arm is not resting where teach started:\n"
            f"  now    {_deg_line(rest)}\n  taught {_deg_line(taught_rest)}\n"
            f"{', '.join(over)} too far (joint1 may differ {math.degrees(LIFT_REST_TOL_JOINT1_RAD):.0f} deg, "
            f"the others {math.degrees(LIFT_REST_TOL_RAD):.0f} deg). "
            "Let it rest there, or run teach again. No motor was enabled."
        )
    return rest


def _shift_points(taught_rest, points, rest) -> list[list[float]]:
    """Start the taught path at today's rest. The offset shrinks along the path
    and is zero at the hold pose, so the arm still ends where it was taught."""
    offset = [now - taught for now, taught in zip(rest, taught_rest)]
    cum = _path_lengths([taught_rest] + points)
    total = cum[-1]
    return [
        [q + d * (1.0 - s / total) for q, d in zip(point, offset)]
        for point, s in zip(points, cum[1:])
    ]


class _LiftPush:
    """Breakaway + rate-limited follow for one held channel (arm joint or gripper).

    Arms only while the hold error gains a swing inside a short window — a
    rate threshold, like teach-hold's band-per-window rule: a slow gravity
    sag can never open it, and a constant one gains nothing. Once armed it
    releases on |push| <= half the breakaway (the hand let go or the target
    caught up), or when the error sits literally still — a plateaued sag or
    residual torque that would otherwise walk the target while the arm
    tracks it. Any error change counts as alive, so steady pushes follow
    smoothly instead of stuttering on a reversal margin."""

    __slots__ = ("name", "kp", "brk", "arm_push", "vmax", "damp", "band",
                 "swing", "dir", "arm_t", "move_t", "last_err", "hist")

    def __init__(self, name, kp, feel=1.0, damp_scale=1.0):
        self.name = name
        self.kp = kp
        self.brk = (LIFT_PUSH_GRIPPER_NM if name == "gripper" else TEACH_PUSH_NM[name]) * feel
        self.arm_push = LIFT_PUSH_ARM_FACTOR * self.brk
        self.vmax = LIFT_PUSH_VMAX_RAD_S[name]
        self.damp = 2.0 * self.brk * damp_scale / self.vmax
        self.band = self.brk / kp
        self.swing = min(LIFT_PUSH_ARM_RAD, 0.5 * self.band)
        self.dir = 0
        self.arm_t = 0.0
        self.move_t = 0.0
        self.last_err = 0.0
        self.hist = deque()

    def reset(self):
        self.dir = 0
        self.hist.clear()

    def fall_limit(self):
        return max(LIFT_PUSH_FALL_RAD_S[self.name], 1.5 * self.vmax)

    def step(self, err, push, dt, now):
        """One tick of arm/disarm; returns the target delta to apply."""
        self.hist.append((now, err))
        while len(self.hist) > 1 and now - self.hist[0][0] > LIFT_PUSH_ARM_WINDOW_S:
            self.hist.popleft()
        if self.dir == 0:
            win_lo = min(e for _t, e in self.hist)
            win_hi = max(e for _t, e in self.hist)
            if push > self.arm_push and err - win_lo > self.swing:
                self.dir = 1
            elif push < -self.arm_push and win_hi - err > self.swing:
                self.dir = -1
            if self.dir:
                self.arm_t, self.move_t, self.last_err = now, now, err
        else:
            if abs(err - self.last_err) > LIFT_PUSH_MOVE_RAD:
                self.move_t, self.last_err = now, err
            if (abs(push) <= 0.5 * self.brk
                    or now - self.move_t > LIFT_PUSH_STALL_S
                    or now - self.arm_t > LIFT_PUSH_DWELL_S):
                self.dir = 0
        if self.dir == 0:
            return 0.0
        v = min(max(abs(push) - self.brk, 0.0) / self.damp, self.vmax)
        return -v * dt if self.dir > 0 else v * dt


def _sequence(motor) -> int:
    snap = motor.get_state_snapshot()
    return -1 if snap is None else snap.feedback_sequence


def _lift_check_feedback(motors, gains, rest, tag: str = "lift") -> list[float]:
    """Before any stiffness, fresh MIT status frames must agree with the parameter read."""
    start = [_sequence(motor) for _name, motor in motors]
    fresh = [None] * len(motors)
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline and any(state is None for state in fresh):
        for index, ((_name, motor), target, (_kp, kd)) in enumerate(zip(motors, rest, gains)):
            motor.send_mit(target, 0.0, 0.0, kd, 0.0)
            snap = motor.get_state_snapshot()
            if snap is not None and snap.feedback_sequence > start[index]:
                fresh[index] = snap.state
        time.sleep(0.01)
    problems = []
    for (name, _motor), target, state in zip(motors, rest, fresh):
        if state is None:
            problems.append(f"{name} sent no feedback")
        elif state.status_code != 0:
            problems.append(f"{name} reports status 0x{state.status_code:X}")
        elif abs(state.pos - target) > LIFT_FEEDBACK_TOL_RAD:
            problems.append(
                f"{name} MIT feedback {math.degrees(state.pos):+.1f} deg but read "
                f"{math.degrees(target):+.1f} deg"
            )
    if problems:
        raise SystemExit(f"[{tag}] " + "; ".join(problems) + ". The arm is still at rest; switching off.")
    return [state.pos for state in fresh]


def _arm_session(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    path_file: Path,
    *,
    teach_kd: dict[str, float] | None = None,
    teach_hold: bool = False,
    adjust: bool = False,
    rigid: bool = False,
    hand_feel: float = 1.0,
    hand_damp: float = 1.0,
    hand_joints: set[str] | None = None,
    hand_range_rad: float | None = None,
    gripper_open_rad: float = GRIPPER_OPEN_RAD,
) -> int:
    """One powered session; the motors are only disabled at rest, after the
    stiffness has faded out.

    lift (teach_kd None): from the fold along the wrist-tuck travel leg to
    home and hold; on Enter or Ctrl+C the taught corridor — joined only at
    the pose the hold kept, refused when no verified join exists — walks it
    back down to the fold. At home joint1 stays free while joints 2-6 (and
    the opened gripper) follow a firm push, damped — let go and they stay
    (rigid restores the old locked hold; adjust is a kept-for-compat no-op
    since pushing is the default).
    teach (teach_kd set): kp 0 and light damping while the operator guides the
    arm. Enter, or simply holding the arm still for a few seconds, saves the
    points and locks the pose; the next Enter or Ctrl+C walks the recorded
    points back to rest.
    teach (teach_hold set): the drives carry the arm while the operator pushes
    each joint past its band; the target follows and the arm stays where it is
    left. Enter saves the path and walks back to rest.
    """
    teaching = teach_kd is not None or teach_hold
    tag = "teach" if teaching else "lift"
    if not sys.stdin.isatty():
        raise SystemExit(f"{tag} needs a terminal so Enter, Ctrl+C and release reach it")
    home = None
    if teaching:
        taught_rest, points = None, []
    else:
        taught_rest, points = _load_lift_path(path_file)
    from motorbridge import Mode

    joints = [_lookup(name) for name in ARM_JOINTS]
    controller, motors = _open_arm(channel, feedback_id, joints)
    gripper = None
    if not teaching:
        try:
            _gid, _gmodel, _gname = _lookup("gripper")
            gripper = controller.add_robstride_motor(_gid, feedback_id, _gmodel)
        except Exception as exc:
            print(f"[lift] no gripper on the bus ({exc}); continuing without it", flush=True)
    gains = [_lift_gains(name) for name, _motor in motors]
    start_kd = [teach_kd[name] if teach_kd is not None else kd for (name, _motor), (_kp, kd) in zip(motors, gains)]
    interrupted, previous_handler = _install_interrupt()
    enabled = airborne = done = released = False
    phase = "start"
    measured: list[float] | None = None
    diag: deque[dict] = deque(maxlen=1800)
    try:
        if teaching:
            rest = _read_raw_positions(motors, feedback_id, timeout_ms)
            print("[teach] rest   " + _deg_line(rest), flush=True)
            if not _rest_is_folded(rest):
                raise SystemExit(
                    "[teach] that rest is not the folded rest pose (joints 2/3 ~0 deg, 4/5 "
                    "~30 deg after zeroing). Fold the arm back to the pose the zeros were "
                    "written at first; starting mid-air would record a floating 'rest' "
                    "the arm later relaxes into unsupported."
                )
            print(
                "[teach] the arm should be resting. "
                + (
                    "The drives carry it from the start."
                    if teach_hold else
                    "Motors come on with light damping only; they do not carry the arm, "
                    "your hand does."
                ),
                flush=True,
            )
        else:
            rest = _lift_rest(motors, feedback_id, timeout_ms)
            home = list(points[-1])
            route = _travel_route(rest, home)
            seconds = _path_duration(
                _path_lengths(route)[-1], LIFT_TRAVEL_SPEED_RAD_S, LIFT_TRAVEL_MIN_PATH_S
            )
            print("[lift] start  " + _deg_line(rest), flush=True)
            print("[lift] home   " + _deg_line(home), flush=True)
            if not _rest_is_folded(rest):
                print("[lift] not on the fold; that is fine, it still goes to home.", flush=True)
            print(
                f"[lift] straight to home in about {seconds:.0f}s: the wrist tucks in "
                "before the body swings and articulates only at the top. The gripper "
                f"opens to {math.degrees(gripper_open_rad):.0f} deg at home; Enter or "
                "Ctrl+C there comes back along the taught route and switches off.",
                flush=True,
            )
        print(f"[{tag}] enable in {LIFT_COUNTDOWN_S:.0f}s. Ctrl+C now cancels.", flush=True)
        deadline = time.monotonic() + LIFT_COUNTDOWN_S
        while time.monotonic() < deadline:
            if interrupted["flag"]:
                print(f"[{tag}] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            _stdin_line()
            time.sleep(0.05)
        for _name, motor in motors:
            motor.ensure_mode(Mode.MIT, 1000)
        if teaching:
            rest = _read_raw_positions(motors, feedback_id, timeout_ms)
        else:
            rest = _lift_rest(motors, feedback_id, timeout_ms)
        # Overwrite any setpoint a previous program left in the drive before torque is on.
        for (_name, motor), target in zip(motors, rest):
            motor.send_mit(target, 0.0, 0.0, 0.0, 0.0)
        enabled = True
        for (_name, motor), target, kd in zip(motors, rest, start_kd):
            motor.enable()
            motor.send_mit(target, 0.0, 0.0, kd, 0.0)
        rest = _lift_check_feedback(motors, [(0.0, kd) for kd in start_kd], rest, tag)

        path = [rest] if teaching else _travel_route(rest, home)
        cum = _path_lengths(path)
        seconds = _path_duration(
            cum[-1],
            LIFT_SPEED_RAD_S if teaching else LIFT_TRAVEL_SPEED_RAD_S,
            LIFT_MIN_PATH_S if teaching else LIFT_TRAVEL_MIN_PATH_S,
        )
        phase = "teach" if (teaching and not teach_hold) else "ramp"
        airborne = teaching
        phase_t0 = time.monotonic()
        scale = 0.0
        fade_from = 1.0
        fade_target = list(rest)
        resume_from = 0.0
        lock_from = 0.0
        lock_target = list(rest)
        after_lock = "hold"
        tau = 0.0
        seg = 0
        frozen: list[float] | None = None
        stall_since: float | None = None
        depart_from: list[float] | None = None
        depart_to: list[float] | None = None
        depart_kd: list[float] | None = None
        depart_secs = LIFT_DEPART_S
        cmd = list(rest)
        # Last MIT targets/gains actually handed to the drives — the handoff
        # baseline for every switch (depart, freeze, lock). `cmd` is what we
        # intend next; these are what the motors last agreed to.
        sent_cmd = list(rest)
        sent_kd = [kd for _kp, kd in gains]
        measured = list(rest)
        d_kp = [0.0] * len(motors)
        d_kd = [0.0] * len(motors)
        d_vel = [0.0] * len(motors)
        d_g = [None, None, None, False]  # gripper: pos, window vel est, target, opened
        last_point = list(rest)
        previous_sample = list(rest)
        history: deque[tuple[float, list[float]]] = deque()
        still_since: float | None = None
        still_pose: list[float] | None = None
        still_announced = False
        hold_target, hold_top = list(path[-1]), list(path[-1])
        hold_t0 = phase_t0
        bias: list[float] | None = None
        err_hist: deque[tuple[float, list[float]]] = deque()
        tau_ff = [0.0] * len(motors)
        ff_pose = list(rest)
        ff_since = phase_t0
        ff_armed = True
        adjusted_at = 0.0
        adjusting_name = ""
        gripper_open = False
        gripper_target = gripper_open_rad
        gripper_stall = 0
        gripper_close_stall = 0
        # Hand-push hold: joints 2-6 pushable by default, plus the gripper once
        # it has opened; --rigid restores the old locked hold and --hand-joints
        # narrows the set. joint1 never needs a channel: it is already free.
        if teaching or rigid:
            pushable: set[str] = set()
        elif hand_joints is None:
            pushable = set(ARM_JOINTS[1:]) | {"gripper"}
        else:
            pushable = set(hand_joints)
        # joint1 never gets a channel: it is already a free axis at hold, so a
        # follow target would only grow error into a trip.
        pushes = {
            name: _LiftPush(name, gains[index][0], hand_feel, hand_damp)
            for index, name in enumerate(ARM_JOINTS)
            if name in pushable and name != "joint1"
        }
        # +-50 deg soft wall by default; --hand-range re-bounds it.
        push_wall = {
            name: (LIFT_PUSH_WALL_RAD if hand_range_rad is None else hand_range_rad)
            for name in pushes
        }
        push_grace: dict[str, float] = {}
        slot: set[str] = set()
        gripper_push = (
            _LiftPush("gripper", GRIPPER_KP, hand_feel, hand_damp)
            if gripper is not None and "gripper" in pushable else None
        )
        hold_trip_since = [None] * len(motors)
        hold_pos_hist: deque[tuple[float, list[float]]] = deque()
        # The return's verified join: poses the hand actually carried the arm
        # through, recorded while it deviates from the taught top. None means
        # the record was voided by a non-traversal jump — never re-armed.
        hand_path = []
        hold_prev = None
        gripper_closed = None
        gripper_opened = False
        gripper_peak = 0.0
        gripper_trip_since = None
        # Firmware velocity readback is misscaled on this rig, so stall/fall
        # checks derive speed from a position window like the arm joints do.
        gripper_pos_hist: deque[tuple[float, float]] = deque()
        gripper_errs = 0
        seen = [_sequence(motor) for _name, motor in motors]
        fresh_at = [phase_t0] * len(motors)
        warned: set[str] = set()
        last_tick = next_log = phase_t0
        if teach_hold:
            print(
                "[teach] the drives carry the arm. Push a joint past its holding band and the "
                "target follows; let go and it stays where it is. Adjust as long as you like, "
                "then press Enter once: it saves the path and walks back to rest by itself. "
                "Ctrl+C: nothing saved, straight back to rest.",
                flush=True,
            )
        elif teaching:
            print(
                "[teach] guide the arm slowly by hand the way it should go; points are recorded as "
                "it moves. Hold the pose still for a few seconds and it locks by itself (or press "
                "Enter), holds briefly, then walks back to rest and switches off — no keyboard "
                "needed. Ctrl+C: nothing saved, it locks and goes back to rest.",
                flush=True,
            )
        else:
            print("[lift] motors on at rest; stiffening.", flush=True)
        while True:
            now = time.monotonic()
            dt = min(0.05, max(0.0, now - last_tick))
            last_tick = now
            typed = _stdin_line()
            if typed is not None:
                if typed.strip().lower() == "release":
                    released = True
                    print(f"[{tag}] release: switching off now. An unsupported arm drops.", flush=True)
                    break
                if phase == "teach":
                    if _span(measured, rest) < LIFT_MIN_TARGET_RAD:
                        print("[teach] the arm is still at rest. Guide it up first, then press Enter.", flush=True)
                    else:
                        if _span(measured, last_point) > math.radians(0.5):
                            points.append(list(measured))
                        path = [rest] + points
                        try:
                            _save_lift_path(path_file, rest, points)
                        except SystemExit as exc:
                            print(f"[teach] not saved: {exc.code}", flush=True)
                        phase, phase_t0, lock_from, after_lock = (
                            "lock", now, scale, "return" if teach_hold else "hold"
                        )
                        lock_target = list(hold_target) if teach_hold else list(measured)
                        print(
                            "[teach] path saved; going back to rest and switching off."
                            if teach_hold else
                            "[teach] locking this pose; keep holding it for a moment.",
                            flush=True,
                        )
                elif phase == "caught":
                    phase, phase_t0, resume_from = "teach", now, scale
                    history.clear()
                    err_hist.clear()
                    if teach_hold:
                        hold_target = list(measured)
                    still_since, still_pose, still_announced = None, None, False
                    print(
                        "[teach] holding again; keep adjusting." if teach_hold
                        else "[teach] damping only again; keep guiding.",
                        flush=True,
                    )
                elif phase == "hold":
                    # Enter at the held pose is the same safe return as Ctrl+C:
                    # teach walks its points back, lift follows the taught route.
                    interrupted["flag"] = True
                elif phase == "lock" and teaching:
                    after_lock = "return"
                    print("[teach] going back to rest once it is locked.", flush=True)
                else:
                    print(
                        f"[{tag}] Ctrl+C lowers the arm to rest and switches off. "
                        "Type release only while you hold the arm.",
                        flush=True,
                    )
            if interrupted["flag"]:
                interrupted["flag"] = False
                if phase == "ramp":
                    phase, phase_t0, fade_from = "fade", now, scale
                    print("[lift] Ctrl+C at rest: switching off.", flush=True)
                elif phase in ("teach", "caught"):
                    lock_target = (
                        list(hold_target) if (phase == "teach" and teach_hold)
                        else list(measured) if phase == "teach" else lock_target
                    )
                    path = [rest] + points
                    phase, phase_t0, lock_from, after_lock = "lock", now, scale, "return"
                    print("[teach] Ctrl+C: nothing saved. Locking here, then back to rest.", flush=True)
                elif phase == "lock":
                    after_lock = "return"
                    print(f"[{tag}] going back to rest once it is locked.", flush=True)
                elif phase in ("lift", "hold") or (phase == "return" and frozen is not None):
                    # The route starts at the MEASURED pose. From hold the
                    # command is stale (joint1 free); from a freeze the
                    # frozen target sits a bounded spring error off the
                    # arm, and a sweep that begins at an unreachable
                    # command stalls before it moves — tau only advances
                    # while the error is inside LIFT_LEAD_RAD.
                    start = list(measured) if (
                        frozen is not None or phase == "hold") else list(cmd)
                    refused = None
                    if phase == "return":
                        # Frozen mid-return: continue the route already
                        # qualified — never plan a new one.
                        path = _dedupe_poses([start] + path[seg + 1:])
                    elif phase == "hold":
                        if teaching:
                            # Undo any hand adjustment, then the points back down.
                            path = _dedupe_poses([start] + list(reversed(path)))
                        else:
                            # The way down is the taught corridor reversed,
                            # joined only at the pose the hold just kept. No
                            # qualified join -> keep holding, do not move.
                            route, refused = _return_route(
                                start, points, taught_rest, hand_path,
                                measured)
                            if route is not None:
                                path = route
                    else:
                        # Aborting the outbound leg walks back through the
                        # points the ARM already travelled — anchored on
                        # measured, not the command index: past an obstacle
                        # the command ran ahead of the arm, and replaying
                        # those points would splice in a leg nobody
                        # traversed (and drive straight into the block).
                        route = _way_back(path, seg, start, measured)
                        if route is None:
                            print(
                                f"[{tag}] return refused: the measured pose is "
                                "off the taught corridor beyond tracking "
                                "bounds — support the arm and type release.",
                                flush=True,
                            )
                            continue
                        path = route
                    if refused is not None:
                        i = ARM_JOINTS.index(refused)
                        print(
                            f"[{tag}] return refused: {refused} leaves a "
                            f"{math.degrees(abs(start[i] - points[-1][i])):.0f} deg gap "
                            "from the taught pose no recorded hand path covers — "
                            "only traversed segments may be replayed. Move it back "
                            "toward home by hand and press Enter again, or support "
                            "the arm and type release.",
                            flush=True,
                        )
                        continue
                    cum = _path_lengths(path)
                    seconds = _path_duration(
                        cum[-1],
                        LIFT_SPEED_RAD_S if teaching else LIFT_TRAVEL_SPEED_RAD_S,
                        LIFT_MIN_PATH_S if teaching else LIFT_TRAVEL_MIN_PATH_S,
                    )
                    tau, seg, frozen, stall_since = 0.0, 0, None, None
                    if phase == "hold":
                        # Hand off from the last MIT targets actually sent —
                        # the spring error against the measured pose is the
                        # torque carrying the joints, so it decays over the
                        # depart glide instead of stepping away in one tick.
                        # Small spans glide the same way; there is no "close
                        # enough to just snap".
                        depart_from = list(sent_cmd)
                        depart_to = list(start)
                        depart_kd = list(sent_kd)
                        if not teaching:
                            # joint1 was free: its held target is stale, the arm
                            # is wherever the hand left it — start there so the
                            # blend never pulls the base back toward home.
                            for i, (name, _m) in enumerate(motors):
                                if name == "joint1":
                                    depart_from[i] = depart_to[i]
                        depart_secs = max(
                            LIFT_DEPART_S,
                            _span(depart_from, depart_to) / LIFT_DEPART_RATE_RAD_S,
                        )
                        phase, phase_t0 = "depart", now
                    else:
                        phase = "return"
                    print(f"[{tag}] lowering to rest over about {seconds:.0f}s, then switching off.", flush=True)
                else:
                    print(f"[{tag}] already lowering; wait for it.", flush=True)

            if phase == "ramp":
                scale = _smooth((now - phase_t0) / LIFT_RAMP_S)
                cmd = list(rest)
            elif phase == "fade":
                scale = fade_from * (1.0 - _smooth((now - phase_t0) / LIFT_FADE_S))
                cmd = list(fade_target)
            elif phase == "teach":
                if teach_hold:
                    scale = 1.0
                    cmd = list(hold_target)
                else:
                    scale = resume_from * (1.0 - _smooth((now - phase_t0) / TEACH_RESUME_S))
                    cmd = list(measured)
            elif phase in ("caught", "lock"):
                ramp = TEACH_CATCH_RAMP_S if phase == "caught" else LIFT_RAMP_S
                scale = lock_from + (1.0 - lock_from) * _smooth((now - phase_t0) / ramp)
                cmd = list(lock_target)
            elif (phase == "depart" and frozen is None
                  and depart_from is not None and depart_to is not None):
                scale = 1.0
                blend = _smooth((now - phase_t0) / depart_secs)
                cmd = [a + (b - a) * blend for a, b in zip(depart_from, depart_to)]
            else:
                scale = 1.0
                if frozen is not None:
                    cmd = list(frozen)
                elif phase == "hold":
                    cmd = list(hold_target)
                else:
                    cmd, seg = _path_point(path, cum, _path_progress(tau, seconds, cum[-1]))

            fault = None
            for index, ((name, motor), (kp, kd)) in enumerate(zip(motors, gains)):
                kp_cmd = kp * scale
                d_kp[index] = kp_cmd
                kd_cmd = (
                    TEACH_HOLD_KD[name] if (phase == "teach" and teach_hold)
                    else teach_kd[name] if (phase == "teach" and teach_kd is not None)
                    else kd
                )
                if phase == "hold" and not teaching and name == "joint1":
                    # At the grasp pose the base yaw is free: no stiffness, no
                    # damping — it turns like an unpowered axis and rests where
                    # left. Yaw carries no gravity load, so nothing can fall.
                    kp_cmd = kd_cmd = 0.0
                elif (phase == "hold" and not teaching and name in pushes
                      and pushes[name].dir):
                    # Only the joint actually being pushed glides into the
                    # teach-hold kd band — everyone else keeps lift kd. Dropping
                    # all pushable joints' kd the whole hold left joints 2/3
                    # underdamped at kp 400 and they rang on their own.
                    blend = _smooth(min(
                        1.0, (now - pushes[name].arm_t) / LIFT_PUSH_KD_BLEND_S))
                    kd_cmd = kd + (TEACH_HOLD_KD[name] - kd) * blend
                elif phase == "depart" and depart_kd is not None:
                    # A channel armed mid-push had its kd blended down; step it
                    # back to the route gains across the same glide instead of
                    # snapping it the tick Enter lands.
                    blend = _smooth(min(1.0, (now - phase_t0) / depart_secs))
                    kd_cmd = kd + (depart_kd[index] - kd) * (1.0 - blend)
                d_kd[index] = kd_cmd
                try:
                    motor.send_mit(
                        cmd[index], 0.0, kp_cmd, kd_cmd,
                        tau_ff[index] if (phase == "teach" and teach_hold) else 0.0,
                    )
                    sent_cmd[index], sent_kd[index] = cmd[index], kd_cmd
                    snap = motor.get_state_snapshot()
                except Exception as exc:
                    fault = fault or f"{name} command failed ({exc})"
                    continue
                if snap is None or snap.feedback_sequence == seen[index]:
                    continue
                seen[index] = snap.feedback_sequence
                fresh_at[index] = now
                measured[index] = snap.state.pos
                d_vel[index] = snap.state.vel
                if snap.state.status_code != 0:
                    fault = fault or f"{name} reports status 0x{snap.state.status_code:X}"
                if snap.state.t_mos > LIFT_TEMP_C and phase in ("teach", "lift", "hold") and "hot" not in warned:
                    warned.add("hot")
                    interrupted["flag"] = True
                    print(f"[{tag}] {name} is at {snap.state.t_mos:.0f} C; lowering to rest.", flush=True)
            stale = [name for (name, _motor), seen_at in zip(motors, fresh_at) if now - seen_at > LIFT_STALE_S]
            if stale and fault is None:
                fault = "no feedback from " + ", ".join(stale)

            # The gripper ramps toward open through hold; once Enter starts the
            # descent (depart/return/fade) it ramps back to the probed closed
            # stop so the jaw is shut when the motors switch off. A stall
            # (blocked, or at the mechanical stop) holds where it is — a step
            # into a held object would crush it. Once opened (or stalled) the
            # same breakaway follow lets a hand push it either way during hold;
            # a gripper fault drops only the gripper, never the arm.
            if gripper_open and gripper is not None:
                try:
                    gsnap = gripper.get_state_snapshot()
                    gpos = gsnap.state.pos if gsnap is not None else None
                    gvel = gsnap.state.vel if gsnap is not None else None
                    if isinstance(gpos, (int, float)) and isinstance(gvel, (int, float)):
                        if gripper_closed is None:
                            gripper_closed = GRIPPER_CLOSED_RAD
                            # The jaw may sit anywhere in its mechanical range
                            # (a probe run or a hand push parked it there) —
                            # start the command at the jaw, not the open target.
                            gripper_target = min(
                                max(gpos, gripper_target), GRIPPER_MAX_RAD)
                        gripper_pos_hist.append((now, gpos))
                        while (len(gripper_pos_hist) > 1
                               and now - gripper_pos_hist[0][0] > LIFT_PUSH_FALL_WINDOW_S):
                            gripper_pos_hist.popleft()
                        gt0, gq0 = gripper_pos_hist[0]
                        gvel_est = (abs(gpos - gq0) / (now - gt0)
                                    if now - gt0 > LIFT_PUSH_FALL_WINDOW_S * 0.5 else 0.0)
                        # Opened latches on arrival, on a stall — or on a
                        # downward shove past the peak: a jaw pushed away while
                        # still short of the target is a hand, not a stall, and
                        # belongs to the push branch so it stays where let go.
                        gripper_peak = max(gripper_peak, gpos)
                        gripper_opened = gripper_opened or (
                            gripper_stall >= GRIPPER_STALL_TICKS
                            or gpos >= gripper_open_rad
                            or gpos < gripper_peak - GRIPPER_OPEN_ERR_RAD
                        )
                        if phase in ("depart", "return", "fade"):
                            # Enter/lowering: ramp the target back to the rest
                            # angle (just off the closed stop, jaw relaxed). It
                            # starts at most at the jaw position, then
                            # leads the jaw downward. A real stall is the jaw
                            # lagging the target by >ERR with no motion — latch
                            # it so a held object is never crushed.
                            lag = gpos - gripper_target
                            if lag > GRIPPER_OPEN_ERR_RAD and gvel_est < GRIPPER_STALL_VEL_RAD_S:
                                gripper_close_stall += 1
                                if gripper_close_stall == GRIPPER_STALL_TICKS:
                                    print(
                                        f"[lift] gripper close stalled at {math.degrees(gpos):.0f} deg; holding there.",
                                        flush=True,
                                    )
                            elif gripper_close_stall < GRIPPER_STALL_TICKS:
                                gripper_close_stall = 0
                            if gripper_close_stall >= GRIPPER_STALL_TICKS or gpos <= GRIPPER_REST_RAD:
                                gripper_target = gpos
                            else:
                                gripper_target = max(
                                    GRIPPER_REST_RAD,
                                    min(gpos, gripper_target) - GRIPPER_CLOSE_SPEED_RAD_S * dt,
                                )
                            if "gripper_close_log" not in warned:
                                warned.add("gripper_close_log")
                                print(
                                    f"[lift] gripper closing from {math.degrees(gpos):.0f} deg.",
                                    flush=True,
                                )
                        elif not gripper_opened:
                            if gripper_open_rad - gpos > GRIPPER_OPEN_ERR_RAD and gvel_est < GRIPPER_STALL_VEL_RAD_S:
                                gripper_stall += 1
                                if gripper_stall == GRIPPER_STALL_TICKS:
                                    print(
                                        f"[lift] gripper stalled at {math.degrees(gpos):.0f} deg; holding there.",
                                        flush=True,
                                    )
                            else:
                                gripper_stall = 0
                            if gripper_stall >= GRIPPER_STALL_TICKS or gpos >= gripper_open_rad:
                                gripper_target = gpos
                            else:
                                gripper_target = max(
                                    gpos,
                                    min(gripper_target + GRIPPER_OPEN_SPEED_RAD_S * dt, gripper_open_rad),
                                )
                        elif gripper_push is not None and not (slot - {"gripper"}):
                            gerr = gripper_target - gpos
                            gdelta = gripper_push.step(gerr, GRIPPER_KP * gerr, dt, now)
                            gripper_target = min(max(
                                gripper_target + gdelta, gripper_closed), GRIPPER_MAX_RAD)
                            if gripper_push.dir:
                                adjusting_name, adjusted_at = "gripper", now
                                # A hand can flick the light jaw faster than the
                                # follow cap; slide the target along inside one
                                # band or a released jaw springs all the way back.
                                gripper_target = min(
                                    max(gripper_target, gpos - gripper_push.band),
                                    min(gpos + gripper_push.band, GRIPPER_MAX_RAD))
                            # The jaw cannot fall on its own (lead screw) and a
                            # hand push shows the same speed signature as a
                            # fault, so out-of-range is judged by position
                            # alone; sustained divergence trips "not holding".
                            if (gpos < gripper_closed - LIFT_PUSH_OVER_RAD
                                    or gpos > GRIPPER_MAX_RAD + LIFT_PUSH_OVER_RAD):
                                raise RuntimeError("pushed out of range")
                            gthr = 3 * gripper_push.band + LIFT_PUSH_TRIP_MARGIN_RAD["gripper"]
                            if abs(gerr) > gthr:
                                if gripper_trip_since is None:
                                    gripper_trip_since = now
                                elif now - gripper_trip_since >= LIFT_PUSH_TRIP_S:
                                    raise RuntimeError("not holding")
                            else:
                                gripper_trip_since = None
                        gripper.send_mit(gripper_target, 0.0, GRIPPER_KP, GRIPPER_KD, 0.0)
                        d_g = [gpos, gvel_est, gripper_target, gripper_opened]
                        gripper_errs = 0
                except Exception as exc:
                    # RuntimeError = a real mechanical fault (over-travel, not
                    # holding): drop at once. Anything else is likely a CAN
                    # hiccup — tolerate a short run of them before dropping.
                    gripper_errs = gripper_errs + 1 if not isinstance(exc, RuntimeError) else GRIPPER_ERR_TICKS
                    if gripper_errs >= GRIPPER_ERR_TICKS:
                        print(f"[{tag}] gripper dropped out ({exc}); the arm keeps holding.", flush=True)
                        try:
                            gripper.disable()
                        except Exception:
                            pass
                        gripper = None

            if phase == "teach":
                history.append((now, list(measured)))
                while len(history) > 1 and now - history[1][0] >= TEACH_SPEED_WINDOW_S:
                    history.popleft()
                then_t, then_q = history[0]
                fast = []
                # The fall catch matters only in limp mode: under hold kp a slip
                # pulls back against the spring, it cannot run away.
                if not teach_hold and now - then_t >= TEACH_SPEED_WINDOW_S / 2:
                    fast = [
                        name for name, a, b in zip(ARM_JOINTS, measured, then_q)
                        if name != "joint1" and abs(a - b) / (now - then_t) > TEACH_CATCH_RAD_S
                    ]
                jumped = _span(measured, previous_sample) > TEACH_JUMP_RAD
                if fault is not None or fast or jumped:
                    reason = fault or (
                        "a reading jumped" if jumped else ", ".join(fast) + " moved too fast (falling?)"
                    )
                    phase, phase_t0, lock_from = "caught", now, scale
                    lock_target = list(previous_sample if jumped else measured)
                    print(
                        f"[teach] {reason}; locked here. Press Enter to keep guiding, or leave it "
                        f"be — it returns to rest by itself in {TEACH_CAUGHT_RETURN_S:.0f} s.",
                        flush=True,
                    )
                elif teach_hold:
                    previous_sample = list(measured)
                    # A joint re-anchors only while its hold error keeps growing:
                    # a pushed joint gains error inside the window, a sagging or
                    # paused one holds a constant error and never re-triggers.
                    errs = [t - m for t, m in zip(hold_target, measured)]
                    err_hist.append((now, errs))
                    while len(err_hist) > 1 and now - err_hist[0][0] > TEACH_FOLLOW_WINDOW_S:
                        err_hist.popleft()
                    for index, name in enumerate(ARM_JOINTS):
                        band = TEACH_PUSH_NM[name] / gains[index][0]
                        lo = min(h[index] for _t, h in err_hist)
                        hi = max(h[index] for _t, h in err_hist)
                        if errs[index] > band and errs[index] - lo > band:
                            hold_target[index] = measured[index] + band
                        elif errs[index] < -band and hi - errs[index] > band:
                            hold_target[index] = measured[index] - band
                        lower, upper = JOINT_LIMITS[name]
                        hold_target[index] = min(max(hold_target[index], lower), upper)
                    # Gravity feedforward: once the arm sits untouched for a
                    # moment, absorb the downward sag torque so the next push
                    # fights only the band. One update per settle, sign-gated,
                    # decaying — a hand-held pause cannot run it away.
                    if _span(measured, ff_pose) > TEACH_FF_DRIFT_RAD:
                        ff_pose, ff_since, ff_armed = list(measured), now, True
                    elif ff_armed and now - ff_since >= TEACH_FF_SETTLE_S:
                        ff_armed = False
                        for index, name in enumerate(ARM_JOINTS):
                            cap = TEACH_FF_MAX_NM[name]
                            lo_err = -TEACH_FF_LEARN_RAD if name in TEACH_FF_ANY_SIGN else 0.0
                            lo_cap = -cap if name in TEACH_FF_ANY_SIGN else 0.0
                            if lo_err < errs[index] < TEACH_FF_LEARN_RAD:
                                # EMA toward kp*err — the actual sag torque.
                                # DECAY*ff + RATE*kp*err overshoots it 5x.
                                learned = tau_ff[index] + TEACH_FF_RATE * (
                                    gains[index][0] * errs[index] - tau_ff[index]
                                )
                                tau_ff[index] = min(max(learned, lo_cap), cap)
                    if _span(hold_target, last_point) >= TEACH_STEP_RAD and len(points) < LIFT_MAX_POINTS - 1:
                        points.append(list(measured))
                        last_point = list(hold_target)
                        print(f"[teach] point {len(points)} " + _deg_line(hold_target), flush=True)
                else:
                    previous_sample = list(measured)
                    if _span(measured, last_point) >= TEACH_STEP_RAD and len(points) < LIFT_MAX_POINTS - 1:
                        points.append(list(measured))
                        last_point = list(measured)
                        print(f"[teach] point {len(points)} " + _deg_line(measured), flush=True)
                    if _span(measured, rest) >= TEACH_STILL_MIN_RAD:
                        if still_pose is None or _span(measured, still_pose) > TEACH_STILL_DRIFT_RAD:
                            still_since, still_pose, still_announced = now, list(measured), False
                        elif now - still_since >= TEACH_STILL_LOCK_S:
                            if _span(measured, last_point) > math.radians(0.5):
                                points.append(list(measured))
                            path = [rest] + points
                            try:
                                _save_lift_path(path_file, rest, points)
                            except SystemExit as exc:
                                print(f"[teach] not saved: {exc.code}", flush=True)
                            phase, phase_t0, lock_from, after_lock = "lock", now, scale, "hold"
                            lock_target = list(measured)
                            print(
                                "[teach] held still: this pose is locked. "
                                "Enter goes back to rest.",
                                flush=True,
                            )
                        elif now - still_since >= TEACH_STILL_WARN_S and not still_announced:
                            still_announced = True
                            print(
                                f"[teach] holding still; locks in "
                                f"{TEACH_STILL_LOCK_S - TEACH_STILL_WARN_S:.1f} s. Move to cancel.",
                                flush=True,
                            )
                    else:
                        still_since, still_pose, still_announced = None, None, False
            elif phase in ("lift", "return", "depart") and frozen is None:
                if fault is not None:
                    frozen = list(cmd)
                    print(f"[{tag}] {fault}. Stopped; holding here. Ctrl+C lowers it to rest.", flush=True)
                else:
                    errors = [abs(m - c) for m, c in zip(measured, cmd)]
                    worst = max(range(len(errors)), key=errors.__getitem__)
                    if errors[worst] <= LIFT_LEAD_RAD:
                        stall_since = None
                        if phase != "depart":
                            tau += dt
                    elif stall_since is None:
                        stall_since = now
                    elif now - stall_since > LIFT_STALL_S:
                        landed = phase == "return" and _span(cmd, path[-1]) <= LIFT_LAND_RAD
                        if landed and _landed_supported(measured):
                            phase, phase_t0, fade_from = "fade", now, 1.0
                            fade_target = list(measured)
                            airborne = False
                            print(f"[{tag}] resting on its support near the start pose; relaxing.", flush=True)
                        else:
                            # Stop advancing, keep the bounded error on
                            # EVERY joint. A lag pointing along the route
                            # is equally consistent with a motor that
                            # cannot hold the load — it never proves a
                            # supporting block, so nothing is released.
                            frozen = _freeze_target(cmd, measured)
                            if landed:
                                print(
                                    f"[{tag}] {_deg_line(measured)} is not down on the fold "
                                    "(joints 2/3 ~0 deg); refusing to relax mid-air. Hold the "
                                    "arm, then type release to switch off, or Ctrl+C to try "
                                    "the return again.",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[{tag}] {ARM_JOINTS[worst]} is {math.degrees(errors[worst]):.1f} deg off the "
                                    "path; something may be in the way. Stopped; holding here. "
                                    "Ctrl+C lowers it to rest.",
                                    flush=True,
                                )
                    if phase == "lift" and tau >= seconds:
                        phase, hold_t0, bias = "hold", now, None
                        hold_target, hold_top = list(path[-1]), list(path[-1])
                        for _p in pushes.values():
                            _p.reset()
                        if gripper_push is not None:
                            gripper_push.reset()
                        push_grace.clear()
                        hold_pos_hist.clear()
                        hand_path = deque(maxlen=LIFT_RETURN_TRACK_MAX)
                        hold_prev = None
                        if gripper is not None:
                            try:
                                gripper.enable()
                                gsnap = gripper.get_state_snapshot()
                                gpos = getattr(getattr(gsnap, "state", None), "pos", None)
                                if isinstance(gpos, (int, float)):
                                    # Start the slow open ramp where the gripper
                                    # actually is; wider than the target holds.
                                    gripper_target = gpos
                                gripper.send_mit(gripper_target, 0.0, GRIPPER_KP, GRIPPER_KD, 0.0)
                                gripper_open = True
                                print("[lift] home reached; gripper opening.", flush=True)
                            except Exception as exc:
                                print(f"[lift] gripper did not respond ({exc}); holding anyway.", flush=True)
                        print("[lift] holding. Hands off for a second while it settles.", flush=True)
                    elif phase == "return" and tau >= seconds:
                        if _landed_supported(measured):
                            phase, phase_t0, fade_from = "fade", now, 1.0
                            fade_target = list(path[-1])
                            airborne = False
                            print(f"[{tag}] back at rest; relaxing, then switching off.", flush=True)
                        else:
                            frozen = _freeze_target(cmd, measured)
                            print(
                                f"[{tag}] the path ended at {_deg_line(measured)}, not down on "
                                "the fold (joints 2/3 ~0 deg); refusing to relax mid-air. Hold "
                                "the arm, then type release to switch off, or Ctrl+C to try "
                                "the return again.",
                                flush=True,
                            )
            elif fault is not None and phase == "ramp":
                phase, phase_t0, fade_from = "fade", now, scale
                print(f"[lift] {fault} at rest; switching off.", flush=True)
            elif fault is not None and fault not in warned:
                warned.add(fault)
                print(f"[{tag}] {fault}. Still holding.", flush=True)
            elif phase == "hold" and not teaching and fault is None:
                # Record the hand's own trajectory for the return's verified
                # join: only poses reached by CONTINUOUS measured motion
                # count. A jump wider than a hand can move per tick is a
                # teleport/sensor artifact — it voids the record for good.
                # Over capacity the deque drops its HEAD: the record no
                # longer starts on the corridor so _return_route refuses the
                # leg outright — never silently re-shaped into chords nobody
                # traversed.
                if frozen is None and hand_path is not None:
                    if (hold_prev is not None
                            and _span(measured, hold_prev) > LIFT_RETURN_GAP_RAD):
                        hand_path = None
                    elif not hand_path:
                        hand_path.append(list(measured))
                    elif _span(measured, hand_path[-1]) > LIFT_RETURN_TRACK_RAD:
                        hand_path.append(list(measured))
                    hold_prev = list(measured)
                if bias is None:
                    if now - hold_t0 >= LIFT_HOLD_SETTLE_S:
                        # The hold load at the taught pose, with nobody touching the arm.
                        bias = [t - m for t, m in zip(hold_target, measured)]
                        if pushable:
                            print(
                                "[lift] holding. Joint1 turns freely; joints 2-6"
                                + (" and the gripper" if gripper_push is not None else "")
                                + " follow a firm push, damped — let go and they stay. "
                                "Enter or Ctrl+C lowers it to rest and switches off.",
                                flush=True,
                            )
                        else:
                            print(
                                "[lift] holding. Joint1 turns freely by hand; the other joints "
                                "stay locked. Enter or Ctrl+C lowers it to rest and switches off.",
                                flush=True,
                            )
                elif frozen is None:
                    errs = [t - m for t, m in zip(hold_target, measured)]
                    moved = list(hold_target)
                    # One follow channel at a time: pushing a wrist joint also
                    # deflects the arm it hangs from, and that coupled spring
                    # deflection must not open a neighbour's gate. The first
                    # channel to arm holds the slot until release, plus a short
                    # grace so a stall hiccup cannot hand it off.
                    active = {n for n in ARM_JOINTS
                              if pushes.get(n) is not None and pushes[n].dir}
                    if gripper_push is not None and gripper_push.dir:
                        active.add("gripper")
                    for n in active:
                        push_grace[n] = now
                    slot = active | {n for n, t in push_grace.items()
                                     if now - t < LIFT_PUSH_SLOT_GRACE_S}
                    for index, name in enumerate(ARM_JOINTS):
                        push_ch = pushes.get(name)
                        if push_ch is None:
                            continue
                        if not push_ch.dir and (slot - {name}):
                            continue
                        push = gains[index][0] * (errs[index] - bias[index])
                        delta = push_ch.step(errs[index], push, dt, now)
                        if push_ch.dir:
                            adjusting_name, adjusted_at = name, now
                        if delta:
                            wall = push_wall[name]
                            clamped = moved[index] + delta if wall is None else min(max(
                                moved[index] + delta,
                                hold_top[index] - wall,
                            ), hold_top[index] + wall)
                            if clamped != moved[index] + delta and f"limit {name}" not in warned:
                                warned.add(f"limit {name}")
                                print(
                                    f"[lift] {name} is at its limit; it will not go further.",
                                    flush=True,
                                )
                            moved[index] = clamped
                    hold_target = moved
                    # A push that never converges, or the arm shoved out of its
                    # range, is a hold failure: freeze every target where it is
                    # measured. Faster than a hand follow is a fall: lock there.
                    for index, name in enumerate(ARM_JOINTS):
                        push_ch = pushes.get(name)
                        if push_ch is None:
                            continue
                        if (push_wall[name] is not None
                                and abs(measured[index] - hold_top[index])
                                > push_wall[name] + LIFT_PUSH_OVER_RAD):
                            # The escaped joint latches at measured — do
                            # not fight whatever pushed it out. Other
                            # joints keep their bounded carry error: their
                            # spring error is still the load they hold.
                            frozen = _freeze_target(hold_target, measured)
                            frozen[index] = measured[index]
                            print(
                                f"[{tag}] {name} went past the hold range; frozen at the "
                                "measured pose. Ctrl+C lowers it to rest.",
                                flush=True,
                            )
                            break
                        thr = 3 * push_ch.band + LIFT_PUSH_TRIP_MARGIN_RAD[name]
                        if abs(errs[index]) > thr:
                            if hold_trip_since[index] is None:
                                hold_trip_since[index] = now
                            elif now - hold_trip_since[index] >= LIFT_PUSH_TRIP_S:
                                # Same split as the wall escape: the
                                # tripped joint latches at measured, the
                                # rest keep their bounded carry error.
                                frozen = _freeze_target(hold_target, measured)
                                frozen[index] = measured[index]
                                print(
                                    f"[{tag}] {name} is not holding; frozen at the measured "
                                    "pose. Ctrl+C lowers it to rest.",
                                    flush=True,
                                )
                                break
                        else:
                            hold_trip_since[index] = None
                    if frozen is None:
                        hold_pos_hist.append((now, list(measured)))
                        while (len(hold_pos_hist) > 1
                               and now - hold_pos_hist[0][0] > LIFT_PUSH_FALL_WINDOW_S):
                            hold_pos_hist.popleft()
                        t0, q0 = hold_pos_hist[0]
                        for index, name in enumerate(ARM_JOINTS):
                            push_ch = pushes.get(name)
                            if (push_ch is None
                                    or now - t0 < LIFT_PUSH_FALL_WINDOW_S * 0.5):
                                continue
                            # A fall carries the joint AWAY from its hold
                            # target; motion back toward it is a released
                            # spring returning, not a fall. Armed channels are
                            # still checked — the direction test already spares
                            # a real push, whose motion tracks the target.
                            drift = measured[index] - q0[index]
                            off = measured[index] - hold_target[index]
                            if (drift * off > 0
                                    and abs(drift) / (now - t0) > push_ch.fall_limit()):
                                # The FALLING joint locks at measured —
                                # hauling it back toward the target it
                                # just left is unverified motion. Other
                                # joints keep their bounded carry error:
                                # their sag is still load, not fall.
                                lock_target = _freeze_target(hold_target, measured)
                                lock_target[index] = measured[index]
                                phase, phase_t0, lock_from, after_lock = "lock", now, scale, "hold"
                                print(
                                    f"[{tag}] {name} moved too fast — a fall, not a push; "
                                    "locked here.",
                                    flush=True,
                                )
                                break
                        # Hold-load re-learning: once the arm sits untouched for
                        # a moment, absorb the sag torque so the next push fights
                        # only the band. TEACH_FF rules, applied to the error bias.
                        if frozen is None and (
                            _span(measured, ff_pose) > TEACH_FF_DRIFT_RAD
                        ):
                            ff_pose, ff_since, ff_armed = list(measured), now, True
                        elif ff_armed and now - ff_since >= TEACH_FF_SETTLE_S:
                            ff_armed = False
                            for index, name in enumerate(ARM_JOINTS):
                                if name not in pushes:
                                    continue
                                cap = TEACH_FF_MAX_NM[name] / gains[index][0]
                                lo_err = -TEACH_FF_LEARN_RAD if name in TEACH_FF_ANY_SIGN else 0.0
                                lo_cap = -cap if name in TEACH_FF_ANY_SIGN else 0.0
                                if lo_err < errs[index] < TEACH_FF_LEARN_RAD:
                                    # EMA toward the error: DECAY*bias + RATE*err
                                    # converges to 5x err, which overshoots the
                                    # sag and turns into a self-arming push.
                                    learned = bias[index] + TEACH_FF_RATE * (
                                        errs[index] - bias[index]
                                    )
                                    bias[index] = min(max(learned, lo_cap), cap)

            if phase == "ramp" and now - phase_t0 >= LIFT_RAMP_S:
                if teach_hold:
                    phase = "teach"
                    hold_target = list(rest)
                    err_hist.clear()
                    print("[teach] holding. Push a joint to move it; let go and it stays.", flush=True)
                else:
                    phase, tau, airborne = "lift", 0.0, True
                    print("[lift] lifting.", flush=True)
            elif phase == "caught" and now - phase_t0 >= TEACH_CAUGHT_RETURN_S:
                lock_target = list(measured)
                path = [rest] + points
                phase, phase_t0, lock_from, after_lock = "lock", now, scale, "return"
                print("[teach] no input after the catch; returning to rest by itself.", flush=True)
            elif phase == "hold" and teaching and now - hold_t0 >= TEACH_HOLD_RETURN_S:
                interrupted["flag"] = True
            elif phase == "depart" and now - phase_t0 >= depart_secs:
                phase = "return"
            elif phase == "lock" and now - phase_t0 >= LIFT_RAMP_S:
                phase, hold_t0, bias = "hold", now, None
                hold_target, hold_top = list(lock_target), list(lock_target)
                for _p in pushes.values():
                    _p.reset()
                if gripper_push is not None:
                    gripper_push.reset()
                push_grace.clear()
                hold_pos_hist.clear()
                hand_path = deque(maxlen=LIFT_RETURN_TRACK_MAX)
                hold_prev = None
                if after_lock == "return":
                    interrupted["flag"] = True
                else:
                    print(
                        f"[teach] locked. Let go — it returns to rest by itself in "
                        f"{TEACH_HOLD_RETURN_S:.0f} s, or press Enter to go now.",
                        flush=True,
                    )
            elif phase == "fade" and now - phase_t0 >= LIFT_FADE_S:
                done = True
                break
            # Ring-buffered postmortem row — in-memory only, dumped at session
            # end. `tq` is the commanded k_p spring torque ESTIMATE (Nm, model
            # value, not a measured motor torque); `vel` is the raw firmware
            # readback, known misscaled.
            diag.append({
                "t": round(now, 4), "dt": round(dt, 4), "ph": phase, "seg": seg,
                "tau": round(tau, 3),
                "des": [round(x, 4) for x in cmd],
                "pos": [round(x, 4) for x in measured],
                "age": [round(now - t0, 4) for t0 in fresh_at],
                "vel": [round(x, 4) for x in d_vel],
                "kp": [round(x, 3) for x in d_kp],
                "kd": [round(x, 3) for x in d_kd],
                "ff": [round(x, 3) for x in tau_ff],
                "err": [round(c - m, 4) for c, m in zip(cmd, measured)],
                "tq": [round(kp_cmd * (c - m), 4) for kp_cmd, c, m in zip(d_kp, cmd, measured)],
                "push": [pushes[n].dir if n in pushes else 0 for n in ARM_JOINTS],
                "slot": sorted(slot) if slot else [],
                "frozen": frozen is not None,
                "fault": fault,
                "g": [round(x, 4) if isinstance(x, float) else x for x in d_g],
            })
            if now >= next_log:
                next_log = now + 0.5
                label = "stopped" if frozen is not None else {
                    "ramp": "stiffening", "lift": "lifting", "hold": "holding",
                    "return": "lowering", "fade": "relaxing", "depart": "leaving",
                    "teach": "guiding", "caught": "locked", "lock": "locking",
                }[phase]
                if phase in ("lift", "return") and frozen is None and seconds > 0.0:
                    label += f" {100.0 * min(1.0, tau / seconds):3.0f}%"
                elif phase == "hold" and frozen is None and now - adjusted_at < 0.5:
                    label = f"adjusting {adjusting_name}".rstrip()
                print(f"[{tag}] {label} " + _deg_line(measured), flush=True)
            time.sleep(LIFT_TICK_S)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if diag:
            _dump_lift_diag(tag, diag, {
                "script": Path(__file__).name,
                "path_file": str(path_file),
                "params": {
                    "hand_feel": hand_feel, "hand_damp": hand_damp,
                    "gripper_open_deg": math.degrees(gripper_open_rad),
                    "rigid": rigid, "hand_joints": sorted(hand_joints) if hand_joints else None,
                    "hand_range_deg": math.degrees(hand_range_rad) if hand_range_rad else None,
                },
                "constants": {
                    "depart_s": LIFT_DEPART_S,
                    "depart_rate_deg_s": math.degrees(LIFT_DEPART_RATE_RAD_S),
                    "handoff_err_deg": math.degrees(LIFT_HANDOFF_ERR_RAD),
                    "return_join_eps_deg": math.degrees(LIFT_JOIN_EPS_RAD),
                    "return_gap_deg": math.degrees(LIFT_RETURN_GAP_RAD),
                    "travel_speed_deg_s": math.degrees(LIFT_TRAVEL_SPEED_RAD_S),
                    "note": "travel_speed is the SMOOTHSTEP PEAK path rate; "
                            "tq = kp*(q_des-q) commanded-spring estimate (Nm), not measured torque; "
                            "vel = raw firmware readback (misscaled); "
                            "ph = phase after this tick's transitions",
                },
            })
        if enabled and (done or released or not airborne):
            _shutdown_many(
                controller,
                motors + ([("gripper", gripper)] if gripper is not None else []),
                tag,
            )
            if done:
                print(f"[{tag}] motors off; the arm is back at rest.", flush=True)
                if teaching and len(points) > 0:
                    print("[teach] replay it with: python3 scripts/rs_bringup.py lift --allow-motion", flush=True)
        else:
            if enabled and phase == "teach" and measured is not None:
                # kp is 0 while guiding; leave the drives holding where the arm is instead.
                for (_name, motor), target, (kp, kd) in zip(motors, measured, gains):
                    try:
                        motor.send_mit(target, 0.0, kp, kd, 0.0)
                    except Exception:
                        pass
            _close_many(controller, motors)
            if enabled:
                print(
                    f"[{tag}] exited with the arm up; the drives hold the last command only "
                    "until their own watchdog or power loss — that is not a hold guarantee. "
                    "Support the arm before cutting power.",
                    flush=True,
                )
    return 0


def lift_and_hold(
    channel: str,
    feedback_id: int,
    timeout_ms: int,
    path_file: Path,
    adjust: bool = False,
    rigid: bool = False,
    hand_feel: float = 1.0,
    hand_damp: float = 1.0,
    hand_joints: set[str] | None = None,
    hand_range_rad: float | None = None,
    gripper_open_rad: float = GRIPPER_OPEN_RAD,
) -> int:
    """Lift along the taught path and hold. At home joint1 turns freely by
    hand and joints 2-6 (plus the opened gripper) follow a firm push, damped,
    and stay where they are let go. --rigid restores the old locked hold;
    --hand-feel scales the breakaway, --hand-damp the push-vs-speed damping,
    --hand-range the soft wall radius, and --hand-joints limits which joints
    may be pushed. Ctrl+C lowers it back to rest, then switches off."""
    return _arm_session(
        channel, feedback_id, timeout_ms, path_file,
        adjust=adjust, rigid=rigid, hand_feel=hand_feel,
        hand_damp=hand_damp, hand_joints=hand_joints,
        hand_range_rad=hand_range_rad, gripper_open_rad=gripper_open_rad,
    )


def teach_with_damping(
    channel: str, feedback_id: int, timeout_ms: int, path_file: Path, damping: float = 1.0
) -> int:
    """Teach with light damping instead of free motors, then go back to rest by motor."""
    low, high = TEACH_DAMPING_RANGE
    if not low <= damping <= high:
        raise SystemExit(f"--damping must be within {low}-{high}")
    teach_kd = {name: TEACH_KD[name] * damping for name in ARM_JOINTS}
    print("[teach] damping kd " + " ".join(f"{name}={teach_kd[name]:.2f}" for name in ARM_JOINTS), flush=True)
    return _arm_session(channel, feedback_id, timeout_ms, path_file, teach_kd=teach_kd)


def teach_with_hold(channel: str, feedback_id: int, timeout_ms: int, path_file: Path) -> int:
    """Powered teach: the drives carry the arm from the start, a pushed joint
    re-anchors its target, and the arm stays wherever it is left. Enter saves
    the path and returns to rest."""
    return _arm_session(channel, feedback_id, timeout_ms, path_file, teach_hold=True)


def zero_joints(channel: str, feedback_id: int, timeout_ms: int, joint: str | None = None) -> int:
    """Write encoder zeros at the current pose — all motors, or just `joint`.

    Permanent write with the motors disabled; nothing moves and nothing is
    enabled. Unlike upstream example/2_zero_and_read.py this never enters
    free-drive: it reads mechPos back after each write, then closes the bus.
    """
    if joint is None:
        controller, motors = _open_arm(channel, feedback_id, list(JOINTS))
    else:
        controller, motors = _open_arm(channel, feedback_id, [_lookup(joint)])
    try:
        before = {}
        for name, motor in motors:
            try:
                before[name] = motor.robstride_get_param_f32_host_id(
                    0x7019, feedback_id, timeout_ms
                )
            except Exception as exc:
                raise_if_bus_down(exc)
                raise SystemExit(f"[zero] {name} position read failed: {exc}") from exc
        blocked = []
        for name, motor in motors:
            try:
                fault, _warning = motor.robstride_get_fault_report()
            except Exception as exc:
                raise_if_bus_down(exc)
                raise SystemExit(f"[zero] {name} fault read failed: {exc}") from exc
            if fault:
                blocked.append(f"{name} fault=0x{fault:X}")
        if blocked:
            raise SystemExit("[zero] refusing to write: " + "; ".join(blocked))
        print(
            "[zero] current position (deg): "
            + "  ".join(f"{name}={math.degrees(before[name]):+.1f}" for name, _ in motors),
            flush=True,
        )
        if joint is None:
            print(
                "[zero] This writes the encoder zero of all 7 motors to flash at the CURRENT pose.\n"
                "       Required: arm at the folded rest pose, gripper fully closed (official zero photo).\n"
                "       A wrong pose means a wrong angle map for everything that follows.\n"
                "       Type 'zero' and press Enter to write; anything else aborts.",
                flush=True,
            )
        else:
            print(
                f"[zero] This writes the encoder zero of {joint} ONLY to flash at its CURRENT\n"
                "       position — that angle becomes the new 0 deg for this joint.\n"
                "       Everything stored under the old map (taught path, IK targets) shifts by\n"
                "       the same offset. Type 'zero' and press Enter to write; anything else aborts.",
                flush=True,
            )
        try:
            answer = input("[zero] confirm: ")
        except EOFError:
            answer = ""
        if answer.strip() != "zero":
            print("[zero] aborted; nothing was written.", flush=True)
            return 1
        failed = 0
        for name, motor in motors:
            try:
                motor.set_zero_position()
            except Exception as exc:
                failed += 1
                print(f"[zero] {name}: set_zero_position failed: {exc}", flush=True)
                continue
            time.sleep(0.2)
            try:
                pos = motor.robstride_get_param_f32_host_id(0x7019, feedback_id, timeout_ms)
            except Exception as exc:
                failed += 1
                print(f"[zero] {name}: written; read-back failed: {exc}", flush=True)
                continue
            deg = math.degrees(pos)
            flag = "" if abs(deg) <= math.degrees(ZERO_READBACK_RAD) else "  <-- not ~0, check this joint"
            print(f"[zero] {name}: {deg:+.2f} deg{flag}", flush=True)
        if failed:
            print(
                f"[zero] {failed} motor(s) not confirmed; re-run before trusting the zeros.",
                flush=True,
            )
            return 2
        print(
            "[zero] all zeros written. Next:\n"
            "  1. power the arm off and on, run `read` at the folded rest pose: every joint\n"
            "     should stay near 0 deg (not ~360 deg). Report any wrap or drift.\n"
            "  2. the saved lift path no longer matches: run `teach` again before `lift`.\n"
            "  3. upstream gravity-comp example stays off-limits until zeros and signs are\n"
            "     verified, e.g. tools/gravity_calibration/phase_a_sign_probe.py by hand.",
            flush=True,
        )
        return 0
    finally:
        _close_many(controller, motors)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "B601-RS checks. scan/read/teach never enable a motor; zero writes encoder zeros. "
            "hold locks the current pose. lift follows the taught path. damp/pose/ready stay locked."
        )
    )
    parser.add_argument("--channel", default=default_channel())
    parser.add_argument("--feedback-id", type=lambda text: int(text, 0), default=0xFD)
    parser.add_argument("--timeout-ms", type=int, default=300)
    sub = parser.add_subparsers(dest="stage", required=True)

    sub.add_parser("scan", help="ping motors 1-7")
    sub.add_parser("read", help="read voltage, position, gains, damper switch, and faults")
    zero = sub.add_parser(
        "zero",
        help="write the encoder zero of all motors at the folded rest pose (permanent, typed confirmation)",
    )
    zero.add_argument(
        "--joint",
        choices=[name for _id, _model, name in JOINTS],
        default=None,
        help="write only this joint's zero at its current position instead of all 7",
    )
    damp = sub.add_parser("damp", help="LOCKED: single-joint damping is unavailable")
    damp.add_argument("--joint", required=True, help="joint1..joint6 or gripper")
    damp.add_argument("--kd", type=float, default=1.0, help="MIT kd; kp and torque stay 0")
    damp.add_argument("--seconds", type=float, default=5.0)
    damp.add_argument(
        "--allow-motion",
        action="store_true",
        help="legacy option; does not override the motion lock",
    )
    pose = sub.add_parser("pose", help="LOCKED: hand posing and powered hold are unavailable")
    pose.add_argument("--joints", help="comma-separated joint names; default joint1..joint6")
    pose.add_argument("--with-gripper", action="store_true", help="include the gripper")
    pose.add_argument("--comply-seconds", type=float, help="pose time; use with --hold-seconds")
    pose.add_argument("--hold-seconds", type=float, help="lock time; use with --comply-seconds")
    pose.add_argument(
        "--allow-motion",
        action="store_true",
        help="legacy option; does not override the motion lock",
    )
    ready = sub.add_parser("ready", help="LOCKED: automatic unfolding is unavailable")
    ready.add_argument(
        "--allow-motion",
        action="store_true",
        help="legacy option; does not override the motion lock",
    )
    hold = sub.add_parser("hold", help="lock joints 1-6 at the pose you are supporting")
    hold.add_argument(
        "--allow-motion",
        action="store_true",
        help="required. The arm holds its current pose. Type release to disable.",
    )
    creep = sub.add_parser("creep", help="hold every arm joint, then move joint2 or joint3 by 7 degrees")
    creep.add_argument("--joint", required=True, choices=("joint2", "joint3"))
    creep.add_argument(
        "--allow-motion",
        action="store_true",
        help="required. One joint moves 7 degrees; the others hold. Type release to disable.",
    )
    sweep = sub.add_parser(
        "sweep",
        help="swing one wrist joint ±deg around its start pose for a range/direction check",
    )
    sweep.add_argument("--joint", required=True, choices=SWEEP_JOINTS)
    sweep.add_argument(
        "--deg",
        type=float,
        default=SWEEP_DEG,
        metavar="DEG",
        help="degrees each way from the start pose (default %(default).0f); clamped inside the joint limit",
    )
    sweep.add_argument(
        "--home",
        action="store_true",
        help="ride to the taught home pose first, sweep there, and hold until Ctrl+C lowers "
        "to rest — required for joint5, whose swing at the fold hits joint2",
    )
    sweep.add_argument(
        "--j4-offset",
        type=float,
        default=0.0,
        metavar="DEG",
        help="with --home: hold joint4 this many degrees above the taught angle "
        "so the gripper clears joint2 while another wrist joint sweeps",
    )
    sweep.add_argument(
        "--set", nargs="+", metavar="J=DEG", default=[],
        help="with --home: absolute joint angles, e.g. --set joint4=-40 joint3=30",
    )
    sweep.add_argument(
        "--offset", nargs="+", metavar="J=DEG", default=[],
        help="with --home: degrees added to the taught angles, e.g. --offset joint4=+25",
    )
    sweep.add_argument(
        "--path", type=Path, default=LIFT_PATH_DEFAULT, help="taught path for --home"
    )
    sweep.add_argument(
        "--cam", action="store_true",
        help="with --home: pop the Gemini 305 RGB+depth windows during the run",
    )
    sweep.add_argument(
        "--allow-motion",
        action="store_true",
        help="required. One wrist joint sweeps ±deg; the others hold. Ctrl+C returns and disables.",
    )
    teach = sub.add_parser(
        "teach",
        help="record the lift path while the drives carry the arm and you push it by hand",
    )
    teach.add_argument("--path", type=Path, default=LIFT_PATH_DEFAULT, help="where to save the path")
    teach.add_argument(
        "--allow-motion",
        action="store_true",
        help="motors hold the arm while you push each joint; Enter saves and returns to rest",
    )
    teach.add_argument(
        "--damping",
        type=float,
        default=None,
        help=f"limp mode instead: only damping ({TEACH_DAMPING_RANGE[0]}-{TEACH_DAMPING_RANGE[1]}), your hand carries the arm",
    )
    lift = sub.add_parser(
        "lift",
        help="go to the taught home pose and hold (from the fold by the taught path, from "
        "anywhere else in one slow move); Enter or Ctrl+C returns to the fold and switches off",
    )
    lift.add_argument("--path", type=Path, default=LIFT_PATH_DEFAULT, help="path saved by teach")
    lift.add_argument(
        "--allow-motion",
        action="store_true",
        help="required. Ctrl+C lowers the arm to rest, then disables. Type release to disable at once.",
    )
    lift.add_argument(
        "--adjust",
        action="store_true",
        help="compat flag: pushing is now the default while holding (same effect)",
    )
    lift.add_argument(
        "--rigid",
        action="store_true",
        help="restore the old locked hold: joints 2-6 cannot be pushed (joint1 stays free)",
    )
    lift.add_argument(
        "--hand-feel",
        type=float,
        default=1.0,
        metavar="F",
        help="scale push breakaway, %.1f..%.1f (default 1.0; higher holds harder "
             "against creep but needs a firmer push)"
        % LIFT_HAND_FEEL_RANGE,
    )
    lift.add_argument(
        "--hand-damp",
        type=float,
        default=1.0,
        metavar="F",
        help="scale only the push-vs-speed damping, %.1f..%.1f (default 1.0; "
             "lower makes a moving push lighter without loosening the hold)"
        % LIFT_HAND_DAMP_RANGE,
    )
    lift.add_argument(
        "--hand-range",
        type=float,
        default=None,
        metavar="DEG",
        help="soft-wall radius around the taught pose, %.0f..%.0f deg "
             "(default %.0f — a push may not wander further)"
        % (LIFT_HAND_RANGE_LIMIT_DEG[0], LIFT_HAND_RANGE_LIMIT_DEG[1],
           math.degrees(LIFT_PUSH_WALL_RAD)),
    )
    lift.add_argument(
        "--hand-joints",
        type=str,
        default=None,
        metavar="LIST",
        help="comma list of pushable joints, e.g. j2,j4 or j2,j4,gripper "
             "(default: joints 2-6 plus the gripper once opened)",
    )
    lift.add_argument(
        "--gripper-open-deg",
        type=float,
        metavar="DEG",
        default=None,
        help="gripper motor angle to open to at home (default 245, "
        "verified full opening on-rig)",
    )
    lift.add_argument(
        "--cam", "--cameras",
        action="store_true",
        help="pop the wrist RGB + depth + Insta360 three-view window during the run",
    )
    lift.add_argument(
        "--cam-view", choices=("three", "object"), default="three",
        help="which viewer --cam pops: three (raw feeds) or object "
             "(segmentation/ROI/lock UI)",
    )
    stand = sub.add_parser(
        "stand",
        help="ride to the taught home pose — optionally with per-joint overrides — "
        "and hold it until Ctrl+C lowers to rest",
    )
    stand.add_argument(
        "--set", nargs="+", metavar="J=DEG", default=[],
        help="absolute joint angles, e.g. --set joint4=-40 joint3=30",
    )
    stand.add_argument(
        "--offset", nargs="+", metavar="J=DEG", default=[],
        help="degrees added to the taught angles, e.g. --offset joint4=+25",
    )
    stand.add_argument("--path", type=Path, default=LIFT_PATH_DEFAULT, help="taught path")
    stand.add_argument(
        "--cam", action="store_true",
        help="pop the Gemini 305 RGB+depth windows during the hold",
    )
    stand.add_argument(
        "--allow-motion",
        action="store_true",
        help="required. Holds the pose; Ctrl+C lowers to rest and disables.",
    )
    cam = sub.add_parser(
        "cam",
        help="Gemini 305 RGB + RGB-aligned depth live view; click a pixel for its XYZ mm (no arm motion)",
    )
    cam.add_argument("--once", metavar="PREFIX", help="grab one frame pair, save PNGs, exit")
    cam.add_argument("--near", type=float, help="depth colormap near mm")
    cam.add_argument("--far", type=float, help="depth colormap far mm")
    cam.add_argument("--scale", type=float, help="window scale")
    cam.add_argument("--stack", action="store_true", help="stack RGB above depth")
    cam.add_argument("--mode", choices=("depth", "height"), help="right panel at start")
    args = parser.parse_args()
    if args.stage not in {"scan", "read", "zero", "creep", "sweep", "hold", "teach", "lift", "stand", "cam"}:
        _refuse_unverified_motion(args.stage)
    if args.stage in {"creep", "sweep", "hold", "lift", "stand"} and not args.allow_motion:
        raise SystemExit("refusing motion without --allow-motion")
    print(
        f"stage={args.stage} channel={args.channel} feedback_id=0x{args.feedback_id:X}",
        flush=True,
    )

    try:
        if args.stage == "scan":
            found = scan(args.channel, args.feedback_id, args.timeout_ms)
            return 0 if found == len(JOINTS) else 2
        if args.stage == "read":
            found = read_joints(args.channel, args.feedback_id, args.timeout_ms)
            return 0 if found == len(JOINTS) else 2
        if args.stage == "zero":
            return zero_joints(args.channel, args.feedback_id, args.timeout_ms, args.joint)
        if args.stage == "hold":
            return hold_pose(args.channel, args.feedback_id, args.timeout_ms)
        if args.stage == "teach":
            if args.allow_motion:
                if args.damping is None:
                    return teach_with_hold(args.channel, args.feedback_id, args.timeout_ms, args.path)
                return teach_with_damping(
                    args.channel, args.feedback_id, args.timeout_ms, args.path, args.damping
                )
            return teach_path(args.channel, args.feedback_id, args.timeout_ms, args.path)
        if args.stage == "lift":
            if args.gripper_open_deg is not None and not 0.0 < args.gripper_open_deg <= 265.0:
                raise SystemExit("--gripper-open-deg must be within 0..265 (the RS gripper range)")
            low, high = LIFT_HAND_FEEL_RANGE
            if not low <= args.hand_feel <= high:
                raise SystemExit(f"--hand-feel must be within {low}..{high}")
            low, high = LIFT_HAND_DAMP_RANGE
            if not low <= args.hand_damp <= high:
                raise SystemExit(f"--hand-damp must be within {low}..{high}")
            hand_range = args.hand_range
            if hand_range is not None:
                low, high = LIFT_HAND_RANGE_LIMIT_DEG
                if not low <= hand_range <= high:
                    raise SystemExit(f"--hand-range must be within {low}..{high} deg")
            hand_joints = None
            if args.hand_joints is not None:
                hand_joints = set()
                for part in args.hand_joints.split(","):
                    part = part.strip().lower()
                    if not part:
                        continue
                    name = part if part in ("gripper", *ARM_JOINTS) else f"joint{part.removeprefix('j')}"
                    if name not in ARM_JOINTS and name != "gripper":
                        raise SystemExit(
                            f"--hand-joints: {part!r} is not a joint (use j1..j6 or gripper)"
                        )
                    hand_joints.add(name)
                if not hand_joints:
                    raise SystemExit("--hand-joints list is empty")
            viewer = None
            if args.cam:
                viewer = (_launch_object_viewer()
                          if getattr(args, 'cam_view', 'three') == 'object'
                          else _launch_three_viewer())
            try:
                return lift_and_hold(
                    args.channel, args.feedback_id, args.timeout_ms, args.path,
                    adjust=args.adjust, rigid=args.rigid, hand_feel=args.hand_feel,
                    hand_damp=args.hand_damp, hand_joints=hand_joints,
                    hand_range_rad=(None if hand_range is None
                                    else math.radians(hand_range)),
                    gripper_open_rad=(GRIPPER_OPEN_RAD if args.gripper_open_deg is None
                                      else math.radians(args.gripper_open_deg)),
                )
            finally:
                if viewer is not None:
                    viewer.terminate()
        if args.stage == "creep":
            return creep_and_hold(args.channel, args.feedback_id, args.timeout_ms, args.joint)
        if args.stage == "sweep":
            if not args.deg > 0.0:
                raise SystemExit("--deg must be positive")
            sets, offsets = _pose_overrides(args.set, args.offset)
            if args.j4_offset:
                if "joint4" in sets:
                    raise SystemExit("--j4-offset and --set joint4= cannot both set joint4")
                offsets["joint4"] = offsets.get("joint4", 0.0) + args.j4_offset
            if not args.home and (sets or offsets or args.j4_offset):
                raise SystemExit("--set/--offset/--j4-offset only apply with --home")
            if args.home:
                viewer = _launch_cam_viewer() if args.cam else None
                try:
                    return sweep_at_home(
                        args.channel, args.feedback_id, args.timeout_ms,
                        args.path, args.joint, args.deg, sets, offsets,
                    )
                finally:
                    if viewer is not None:
                        viewer.terminate()
            if args.joint == "joint5":
                raise SystemExit(
                    "joint5 sweeps only from --home: at the fold the gripper sits "
                    "against joint2 and its swing would collide"
                )
            return sweep_and_hold(
                args.channel, args.feedback_id, args.timeout_ms, args.joint, args.deg
            )
        if args.stage == "stand":
            sets, offsets = _pose_overrides(args.set, args.offset)
            viewer = _launch_cam_viewer() if args.cam else None
            try:
                return sweep_at_home(
                    args.channel, args.feedback_id, args.timeout_ms,
                    args.path, None, 0.0, sets, offsets,
                )
            finally:
                if viewer is not None:
                    viewer.terminate()
        if args.stage == "cam":
            script = Path(__file__).with_name("rs_cam_view.py")
            if not script.exists():
                raise SystemExit("rs_cam_view.py not found next to rs_bringup.py")
            cmd = [sys.executable, str(script)]
            if args.once:
                cmd += ["--once", args.once]
            for flag in ("--near", "--far", "--scale", "--mode"):
                val = getattr(args, flag[2:])
                if val is not None:
                    cmd += [flag, str(val)]
            if args.stack:
                cmd += ["--stack"]
            return subprocess.call(cmd)
        if not args.allow_motion:
            raise SystemExit("refusing motion without --allow-motion")
        if args.stage == "damp":
            return damp_joint(
                args.channel,
                args.feedback_id,
                args.timeout_ms,
                args.joint,
                args.kd,
                args.seconds,
            )
        if args.stage == "ready":
            return ready_and_hold(args.channel, args.feedback_id, args.timeout_ms)
        return pose_and_hold(
            args.channel,
            args.feedback_id,
            args.timeout_ms,
            _selected_pose_joints(args.joints, args.with_gripper),
            args.comply_seconds,
            args.hold_seconds,
        )
    except BusDownError as exc:
        print(f"{args.stage} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
