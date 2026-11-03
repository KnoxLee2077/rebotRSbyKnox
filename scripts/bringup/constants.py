"""constants — Moved verbatim from rs_bringup.py — the single source for every
gain table, joint limit, and timing constant.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

import math
from pathlib import Path

__all__ = (
    "READ_F32",
    "DAMPER_PARAM",
    "POSE_GAINS",
    "ARM_JOINTS",
    "JOINT_LIMITS",
    "_WRIST_CLEAR_M",
    "_CREEP_STEP_RAD",
    "CREEP_DELTA_RAD",
    "CREEP_LIMIT_RAD",
    "CREEP_PREVIEW_S",
    "CREEP_SETTLE_S",
    "CREEP_MOVE_S",
    "CREEP_ERROR_RAD",
    "CREEP_LEAD_RAD",
    "CREEP_RATE_RAD_S",
    "CREEP_STALL_S",
    "CREEP_MOVE_KP",
    "SWEEP_JOINTS",
    "SWEEP_DEG",
    "SWEEP_LIMIT_MARGIN_RAD",
    "SWEEP_MIN_SPAN_RAD",
    "SWEEP_RATE_RAD_S",
    "SWEEP_SETTLE_S",
    "SWEEP_DWELL_S",
    "SWEEP_PREVIEW_S",
    "SWEEP_MOVE_KD",
    "SWEEP_MOVE_LEAD_RAD",
    "SWEEP_FAULT_VEL_RAD_S",
    "LIFT_PATH_DEFAULT",
    "_POSITION_LIMIT_RAD",
    "TEACH_SAMPLE_S",
    "TEACH_STEP_RAD",
    "TEACH_JUMP_RAD",
    "LIFT_MAX_POINTS",
    "LIFT_MIN_TARGET_RAD",
    "LIFT_REST_TOL_RAD",
    "LIFT_REST_TOL_JOINT1_RAD",
    "LIFT_FEEDBACK_TOL_RAD",
    "LIFT_COUNTDOWN_S",
    "LIFT_RAMP_S",
    "LIFT_FADE_S",
    "LIFT_SPEED_RAD_S",
    "LIFT_MIN_PATH_S",
    "LIFT_LEAD_RAD",
    "LIFT_STALL_S",
    "LIFT_LAND_RAD",
    "LIFT_STALE_S",
    "LIFT_TEMP_C",
    "LIFT_TICK_S",
    "LIFT_TRAVEL_SPEED_RAD_S",
    "LIFT_TRAVEL_MIN_PATH_S",
    "LIFT_DEPART_S",
    "LIFT_DEPART_RATE_RAD_S",
    "LIFT_HANDOFF_ERR_RAD",
    "LIFT_JOIN_EPS_RAD",
    "LIFT_RETURN_GAP_RAD",
    "LIFT_RETURN_TRACK_RAD",
    "LIFT_RETURN_TRACK_MAX",
    "GRIPPER_OPEN_RAD",
    "GRIPPER_CLOSED_RAD",
    "GRIPPER_MAX_RAD",
    "GRIPPER_REST_RAD",
    "GRIPPER_OPEN_SPEED_RAD_S",
    "GRIPPER_CLOSE_SPEED_RAD_S",
    "GRIPPER_KP",
    "GRIPPER_KD",
    "GRIPPER_OPEN_ERR_RAD",
    "GRIPPER_STALL_VEL_RAD_S",
    "GRIPPER_STALL_TICKS",
    "GRIPPER_ERR_TICKS",
    "LIFT_HOLD_SETTLE_S",
    "ADJUST_RANGE_RAD",
    "LIFT_PUSH_WALL_RAD",
    "LIFT_PUSH_VMAX_RAD_S",
    "LIFT_PUSH_GRIPPER_NM",
    "LIFT_PUSH_ARM_RAD",
    "LIFT_PUSH_ARM_WINDOW_S",
    "LIFT_PUSH_STALL_S",
    "LIFT_PUSH_MOVE_RAD",
    "LIFT_PUSH_ARM_FACTOR",
    "LIFT_PUSH_DWELL_S",
    "LIFT_PUSH_SLOT_GRACE_S",
    "LIFT_PUSH_TRIP_MARGIN_RAD",
    "LIFT_PUSH_TRIP_S",
    "LIFT_PUSH_OVER_RAD",
    "LIFT_PUSH_FALL_WINDOW_S",
    "LIFT_PUSH_FALL_RAD_S",
    "LIFT_PUSH_KD_BLEND_S",
    "LIFT_HAND_FEEL_RANGE",
    "LIFT_HAND_DAMP_RANGE",
    "LIFT_HAND_RANGE_LIMIT_DEG",
    "TEACH_KD",
    "TEACH_DAMPING_RANGE",
    "TEACH_CATCH_RAD_S",
    "TEACH_SPEED_WINDOW_S",
    "TEACH_STILL_DRIFT_RAD",
    "TEACH_STILL_MIN_RAD",
    "TEACH_STILL_WARN_S",
    "TEACH_STILL_LOCK_S",
    "TEACH_HOLD_RETURN_S",
    "TEACH_CAUGHT_RETURN_S",
    "TEACH_PUSH_NM",
    "TEACH_FOLLOW_WINDOW_S",
    "TEACH_HOLD_KD",
    "TEACH_FF_SETTLE_S",
    "TEACH_FF_DRIFT_RAD",
    "TEACH_FF_LEARN_RAD",
    "TEACH_FF_RATE",
    "TEACH_FF_DECAY",
    "TEACH_FF_ANY_SIGN",
    "TEACH_FF_MAX_NM",
    "TEACH_REST_ZERO_RAD",
    "TEACH_CATCH_RAMP_S",
    "TEACH_RESUME_S",
    "ZERO_READBACK_RAD",
    "_CHAIN",
)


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

LIFT_PATH_DEFAULT = Path(__file__).resolve().parents[2] / "config" / "rs_lift_path.json"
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


TEACH_CATCH_RAMP_S = 0.15
TEACH_RESUME_S = 0.3

# Read-back tolerance for the zero write; beyond this the joint did not take its new zero.
ZERO_READBACK_RAD = math.radians(2.0)


_CHAIN = (
    ((-0.00034283, -0.00098683, 0.075), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.020343, 0.027237, 0.07), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((-0.236, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.228, -0.072746, 0.0045), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.087, -0.048, -0.03075), (-1.5708, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ((0.0365, 0.0, 0.048), (0.0, 1.5708, 0.0), (0.0, 0.0, -1.0)),
)
