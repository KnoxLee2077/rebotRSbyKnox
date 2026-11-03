"""cli — argparse front end; dispatch resolves entries through ``api.G``.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

from . import api

__all__ = (
    "main",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "B601-RS checks. scan/read/teach never enable a motor; zero writes encoder zeros. "
            "hold locks the current pose. lift follows the taught path. damp/pose/ready stay locked."
        )
    )
    parser.add_argument("--channel", default=api.G["default_channel"]())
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
        choices=[name for _id, _model, name in api.G["JOINTS"]],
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
    sweep.add_argument("--joint", required=True, choices=api.G["SWEEP_JOINTS"])
    sweep.add_argument(
        "--deg",
        type=float,
        default=api.G["SWEEP_DEG"],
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
        "--path", type=Path, default=api.G["LIFT_PATH_DEFAULT"], help="taught path for --home"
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
    teach.add_argument("--path", type=Path, default=api.G["LIFT_PATH_DEFAULT"], help="where to save the path")
    teach.add_argument(
        "--allow-motion",
        action="store_true",
        help="motors hold the arm while you push each joint; Enter saves and returns to rest",
    )
    teach.add_argument(
        "--damping",
        type=float,
        default=None,
        help=f"limp mode instead: only damping ({api.G["TEACH_DAMPING_RANGE"][0]}-{api.G["TEACH_DAMPING_RANGE"][1]}), your hand carries the arm",
    )
    lift = sub.add_parser(
        "lift",
        help="go to the taught home pose and hold (from the fold by the taught path, from "
        "anywhere else in one slow move); Enter or Ctrl+C returns to the fold and switches off",
    )
    lift.add_argument("--path", type=Path, default=api.G["LIFT_PATH_DEFAULT"], help="path saved by teach")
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
        % api.G["LIFT_HAND_FEEL_RANGE"],
    )
    lift.add_argument(
        "--hand-damp",
        type=float,
        default=1.0,
        metavar="F",
        help="scale only the push-vs-speed damping, %.1f..%.1f (default 1.0; "
             "lower makes a moving push lighter without loosening the hold)"
        % api.G["LIFT_HAND_DAMP_RANGE"],
    )
    lift.add_argument(
        "--hand-range",
        type=float,
        default=None,
        metavar="DEG",
        help="soft-wall radius around the taught pose, %.0f..%.0f deg "
             "(default %.0f — a push may not wander further)"
        % (api.G["LIFT_HAND_RANGE_LIMIT_DEG"][0], api.G["LIFT_HAND_RANGE_LIMIT_DEG"][1],
           math.degrees(api.G["LIFT_PUSH_WALL_RAD"])),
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
    stand.add_argument("--path", type=Path, default=api.G["LIFT_PATH_DEFAULT"], help="taught path")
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
        api.G["_refuse_unverified_motion"](args.stage)
    if args.stage in {"creep", "sweep", "hold", "lift", "stand"} and not args.allow_motion:
        raise SystemExit("refusing motion without --allow-motion")
    print(
        f"stage={args.stage} channel={args.channel} feedback_id=0x{args.feedback_id:X}",
        flush=True,
    )

    try:
        if args.stage == "scan":
            found = api.G["scan"](args.channel, args.feedback_id, args.timeout_ms)
            return 0 if found == len(api.G["JOINTS"]) else 2
        if args.stage == "read":
            found = api.G["read_joints"](args.channel, args.feedback_id, args.timeout_ms)
            return 0 if found == len(api.G["JOINTS"]) else 2
        if args.stage == "zero":
            return api.G["zero_joints"](args.channel, args.feedback_id, args.timeout_ms, args.joint)
        if args.stage == "hold":
            return api.G["hold_pose"](args.channel, args.feedback_id, args.timeout_ms)
        if args.stage == "teach":
            if args.allow_motion:
                if args.damping is None:
                    return api.G["teach_with_hold"](args.channel, args.feedback_id, args.timeout_ms, args.path)
                return api.G["teach_with_damping"](
                    args.channel, args.feedback_id, args.timeout_ms, args.path, args.damping
                )
            return api.G["teach_path"](args.channel, args.feedback_id, args.timeout_ms, args.path)
        if args.stage == "lift":
            if args.gripper_open_deg is not None and not 0.0 < args.gripper_open_deg <= 265.0:
                raise SystemExit("--gripper-open-deg must be within 0..265 (the RS gripper range)")
            low, high = api.G["LIFT_HAND_FEEL_RANGE"]
            if not low <= args.hand_feel <= high:
                raise SystemExit(f"--hand-feel must be within {low}..{high}")
            low, high = api.G["LIFT_HAND_DAMP_RANGE"]
            if not low <= args.hand_damp <= high:
                raise SystemExit(f"--hand-damp must be within {low}..{high}")
            hand_range = args.hand_range
            if hand_range is not None:
                low, high = api.G["LIFT_HAND_RANGE_LIMIT_DEG"]
                if not low <= hand_range <= high:
                    raise SystemExit(f"--hand-range must be within {low}..{high} deg")
            hand_joints = None
            if args.hand_joints is not None:
                hand_joints = set()
                for part in args.hand_joints.split(","):
                    part = part.strip().lower()
                    if not part:
                        continue
                    name = part if part in ("gripper", *api.G["ARM_JOINTS"]) else f"joint{part.removeprefix('j')}"
                    if name not in api.G["ARM_JOINTS"] and name != "gripper":
                        raise SystemExit(
                            f"--hand-joints: {part!r} is not a joint (use j1..j6 or gripper)"
                        )
                    hand_joints.add(name)
                if not hand_joints:
                    raise SystemExit("--hand-joints list is empty")
            viewer = None
            if args.cam:
                viewer = (api.G["_launch_object_viewer"]()
                          if getattr(args, 'cam_view', 'three') == 'object'
                          else api.G["_launch_three_viewer"]())
            try:
                return api.G["lift_and_hold"](
                    args.channel, args.feedback_id, args.timeout_ms, args.path,
                    adjust=args.adjust, rigid=args.rigid, hand_feel=args.hand_feel,
                    hand_damp=args.hand_damp, hand_joints=hand_joints,
                    hand_range_rad=(None if hand_range is None
                                    else math.radians(hand_range)),
                    gripper_open_rad=(api.G["GRIPPER_OPEN_RAD"] if args.gripper_open_deg is None
                                      else math.radians(args.gripper_open_deg)),
                )
            finally:
                if viewer is not None:
                    viewer.terminate()
        if args.stage == "creep":
            return api.G["creep_and_hold"](args.channel, args.feedback_id, args.timeout_ms, args.joint)
        if args.stage == "sweep":
            if not args.deg > 0.0:
                raise SystemExit("--deg must be positive")
            sets, offsets = api.G["_pose_overrides"](args.set, args.offset)
            if args.j4_offset:
                if "joint4" in sets:
                    raise SystemExit("--j4-offset and --set joint4= cannot both set joint4")
                offsets["joint4"] = offsets.get("joint4", 0.0) + args.j4_offset
            if not args.home and (sets or offsets or args.j4_offset):
                raise SystemExit("--set/--offset/--j4-offset only apply with --home")
            if args.home:
                viewer = api.G["_launch_cam_viewer"]() if args.cam else None
                try:
                    return api.G["sweep_at_home"](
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
            return api.G["sweep_and_hold"](
                args.channel, args.feedback_id, args.timeout_ms, args.joint, args.deg
            )
        if args.stage == "stand":
            sets, offsets = api.G["_pose_overrides"](args.set, args.offset)
            viewer = api.G["_launch_cam_viewer"]() if args.cam else None
            try:
                return api.G["sweep_at_home"](
                    args.channel, args.feedback_id, args.timeout_ms,
                    args.path, None, 0.0, sets, offsets,
                )
            finally:
                if viewer is not None:
                    viewer.terminate()
        if args.stage == "cam":
            script = Path(api.G["__file__"]).with_name("rs_cam_view.py")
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
            return api.G["damp_joint"](
                args.channel,
                args.feedback_id,
                args.timeout_ms,
                args.joint,
                args.kd,
                args.seconds,
            )
        if args.stage == "ready":
            return api.G["ready_and_hold"](args.channel, args.feedback_id, args.timeout_ms)
        return api.G["pose_and_hold"](
            args.channel,
            args.feedback_id,
            args.timeout_ms,
            api.G["_selected_pose_joints"](args.joints, args.with_gripper),
            args.comply_seconds,
            args.hold_seconds,
        )
    except api.G["BusDownError"] as exc:
        print(f"{args.stage} failed: {exc}", file=sys.stderr)
        return 1
