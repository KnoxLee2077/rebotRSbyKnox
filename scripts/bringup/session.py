"""session — The powered arm session shared by teach and lift.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

from __future__ import annotations

import json
import math
import signal
import sys
import time
from collections import deque
from pathlib import Path

from . import api
from .constants import GRIPPER_OPEN_RAD

__all__ = (
    "_dump_lift_diag",
    "teach_path",
    "_LiftPush",
    "_arm_session",
    "lift_and_hold",
    "teach_with_damping",
    "teach_with_hold",
)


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
                    joints=list(api.G["ARM_JOINTS"]), rows=len(diag))
        with name.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"meta": meta}) + "\n")
            for row in diag:
                fh.write(json.dumps(row) + "\n")
        print(f"[{tag}] diagnostics written to {name}", flush=True)
    except Exception as exc:
        print(f"[{tag}] diagnostics dump failed ({exc}); continuing.", flush=True)


def teach_path(channel: str, feedback_id: int, timeout_ms: int, path_file: Path) -> int:
    """Motors stay off. Record the path while the operator lifts the arm by hand."""
    if not sys.stdin.isatty():
        raise SystemExit("teach needs a terminal so you can press Enter at the pose to hold")
    joints = [api.G["_lookup"](name) for name in api.G["ARM_JOINTS"]]
    controller, motors = api.G["_open_arm"](channel, feedback_id, joints)
    interrupted, previous_handler = api.G["_install_interrupt"]()
    try:
        rest = api.G["_read_raw_positions"](motors, feedback_id, timeout_ms)
        print("[teach] motors stay off (teach --allow-motion adds light damping). rest " + api.G["_deg_line"](rest), flush=True)
        if not api.G["_rest_is_folded"](rest):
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
            typed = api.G["_stdin_line"]()
            now = time.monotonic()
            if typed is None and now < next_sample:
                time.sleep(0.02)
                continue
            next_sample = now + api.G["TEACH_SAMPLE_S"]
            try:
                pose = api.G["_read_raw_positions"](motors, feedback_id, timeout_ms)
            except api.G["BusDownError"]:
                raise
            except Exception as exc:
                hint = " Press Enter again." if typed is not None else ""
                print(f"[teach] read failed ({exc}); still recording.{hint}", flush=True)
                continue
            if api.G["_span"](pose, previous) > api.G["TEACH_JUMP_RAD"]:
                raise SystemExit("[teach] a joint reading jumped (encoder wrap or bad read); nothing saved")
            previous = pose
            if typed is not None:
                if api.G["_span"](pose, rest) < api.G["LIFT_MIN_TARGET_RAD"]:
                    print("[teach] the arm is still at rest. Lift it first, then press Enter.", flush=True)
                    continue
                if api.G["_span"](pose, last) > math.radians(0.5):
                    points.append(pose)
                break
            if api.G["_span"](pose, last) >= api.G["TEACH_STEP_RAD"]:
                points.append(pose)
                last = pose
                print(f"[teach] point {len(points)} " + api.G["_deg_line"](pose), flush=True)
            elif now >= next_log:
                print("[teach] now " + api.G["_deg_line"](pose), flush=True)
            if now >= next_log:
                next_log = now + 1.0
        api.G["_save_lift_path"](path_file, rest, points)
        print(
            "[teach] motors are off: lower the arm back to rest by hand now. "
            "Then run: python3 scripts/rs_bringup.py lift --allow-motion",
            flush=True,
        )
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        api.G["_close_many"](controller, motors)
    return 0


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
        self.brk = (api.G["LIFT_PUSH_GRIPPER_NM"] if name == "gripper" else api.G["TEACH_PUSH_NM"][name]) * feel
        self.arm_push = api.G["LIFT_PUSH_ARM_FACTOR"] * self.brk
        self.vmax = api.G["LIFT_PUSH_VMAX_RAD_S"][name]
        self.damp = 2.0 * self.brk * damp_scale / self.vmax
        self.band = self.brk / kp
        self.swing = min(api.G["LIFT_PUSH_ARM_RAD"], 0.5 * self.band)
        self.dir = 0
        self.arm_t = 0.0
        self.move_t = 0.0
        self.last_err = 0.0
        self.hist = deque()

    def reset(self):
        self.dir = 0
        self.hist.clear()

    def fall_limit(self):
        return max(api.G["LIFT_PUSH_FALL_RAD_S"][self.name], 1.5 * self.vmax)

    def step(self, err, push, dt, now):
        """One tick of arm/disarm; returns the target delta to apply."""
        self.hist.append((now, err))
        while len(self.hist) > 1 and now - self.hist[0][0] > api.G["LIFT_PUSH_ARM_WINDOW_S"]:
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
            if abs(err - self.last_err) > api.G["LIFT_PUSH_MOVE_RAD"]:
                self.move_t, self.last_err = now, err
            if (abs(push) <= 0.5 * self.brk
                    or now - self.move_t > api.G["LIFT_PUSH_STALL_S"]
                    or now - self.arm_t > api.G["LIFT_PUSH_DWELL_S"]):
                self.dir = 0
        if self.dir == 0:
            return 0.0
        v = min(max(abs(push) - self.brk, 0.0) / self.damp, self.vmax)
        return -v * dt if self.dir > 0 else v * dt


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
        taught_rest, points = api.G["_load_lift_path"](path_file)
    from motorbridge import Mode

    joints = [api.G["_lookup"](name) for name in api.G["ARM_JOINTS"]]
    controller, motors = api.G["_open_arm"](channel, feedback_id, joints)
    gripper = None
    if not teaching:
        try:
            _gid, _gmodel, _gname = api.G["_lookup"]("gripper")
            gripper = controller.add_robstride_motor(_gid, feedback_id, _gmodel)
        except Exception as exc:
            print(f"[lift] no gripper on the bus ({exc}); continuing without it", flush=True)
    gains = [api.G["_lift_gains"](name) for name, _motor in motors]
    start_kd = [teach_kd[name] if teach_kd is not None else kd for (name, _motor), (_kp, kd) in zip(motors, gains)]
    interrupted, previous_handler = api.G["_install_interrupt"]()
    enabled = airborne = done = released = False
    phase = "start"
    measured: list[float] | None = None
    diag: deque[dict] = deque(maxlen=1800)
    try:
        if teaching:
            rest = api.G["_read_raw_positions"](motors, feedback_id, timeout_ms)
            print("[teach] rest   " + api.G["_deg_line"](rest), flush=True)
            if not api.G["_rest_is_folded"](rest):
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
            rest = api.G["_lift_rest"](motors, feedback_id, timeout_ms)
            home = list(points[-1])
            route = api.G["_travel_route"](rest, home)
            seconds = api.G["_path_duration"](
                api.G["_path_lengths"](route)[-1], api.G["LIFT_TRAVEL_SPEED_RAD_S"], api.G["LIFT_TRAVEL_MIN_PATH_S"]
            )
            print("[lift] start  " + api.G["_deg_line"](rest), flush=True)
            print("[lift] home   " + api.G["_deg_line"](home), flush=True)
            if not api.G["_rest_is_folded"](rest):
                print("[lift] not on the fold; that is fine, it still goes to home.", flush=True)
            print(
                f"[lift] straight to home in about {seconds:.0f}s: the wrist tucks in "
                "before the body swings and articulates only at the top. The gripper "
                f"opens to {math.degrees(gripper_open_rad):.0f} deg at home; Enter or "
                "Ctrl+C there comes back along the taught route and switches off.",
                flush=True,
            )
        print(f"[{tag}] enable in {api.G["LIFT_COUNTDOWN_S"]:.0f}s. Ctrl+C now cancels.", flush=True)
        deadline = time.monotonic() + api.G["LIFT_COUNTDOWN_S"]
        while time.monotonic() < deadline:
            if interrupted["flag"]:
                print(f"[{tag}] cancelled before enable. No motor was enabled.", flush=True)
                return 0
            api.G["_stdin_line"]()
            time.sleep(0.05)
        for _name, motor in motors:
            motor.ensure_mode(Mode.MIT, 1000)
        if teaching:
            rest = api.G["_read_raw_positions"](motors, feedback_id, timeout_ms)
        else:
            rest = api.G["_lift_rest"](motors, feedback_id, timeout_ms)
        # Overwrite any setpoint a previous program left in the drive before torque is on.
        for (_name, motor), target in zip(motors, rest):
            motor.send_mit(target, 0.0, 0.0, 0.0, 0.0)
        enabled = True
        for (_name, motor), target, kd in zip(motors, rest, start_kd):
            motor.enable()
            motor.send_mit(target, 0.0, 0.0, kd, 0.0)
        rest = api.G["_lift_check_feedback"](motors, [(0.0, kd) for kd in start_kd], rest, tag)

        path = [rest] if teaching else api.G["_travel_route"](rest, home)
        cum = api.G["_path_lengths"](path)
        seconds = api.G["_path_duration"](
            cum[-1],
            api.G["LIFT_SPEED_RAD_S"] if teaching else api.G["LIFT_TRAVEL_SPEED_RAD_S"],
            api.G["LIFT_MIN_PATH_S"] if teaching else api.G["LIFT_TRAVEL_MIN_PATH_S"],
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
        depart_secs = api.G["LIFT_DEPART_S"]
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
            pushable = set(api.G["ARM_JOINTS"][1:]) | {"gripper"}
        else:
            pushable = set(hand_joints)
        # joint1 never gets a channel: it is already a free axis at hold, so a
        # follow target would only grow error into a trip.
        pushes = {
            name: api.G["_LiftPush"](name, gains[index][0], hand_feel, hand_damp)
            for index, name in enumerate(api.G["ARM_JOINTS"])
            if name in pushable and name != "joint1"
        }
        # +-50 deg soft wall by default; --hand-range re-bounds it.
        push_wall = {
            name: (api.G["LIFT_PUSH_WALL_RAD"] if hand_range_rad is None else hand_range_rad)
            for name in pushes
        }
        push_grace: dict[str, float] = {}
        slot: set[str] = set()
        gripper_push = (
            api.G["_LiftPush"]("gripper", api.G["GRIPPER_KP"], hand_feel, hand_damp)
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
        seen = [api.G["_sequence"](motor) for _name, motor in motors]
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
            typed = api.G["_stdin_line"]()
            if typed is not None:
                if typed.strip().lower() == "release":
                    released = True
                    print(f"[{tag}] release: switching off now. An unsupported arm drops.", flush=True)
                    break
                if phase == "teach":
                    if api.G["_span"](measured, rest) < api.G["LIFT_MIN_TARGET_RAD"]:
                        print("[teach] the arm is still at rest. Guide it up first, then press Enter.", flush=True)
                    else:
                        if api.G["_span"](measured, last_point) > math.radians(0.5):
                            points.append(list(measured))
                        path = [rest] + points
                        try:
                            api.G["_save_lift_path"](path_file, rest, points)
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
                        path = api.G["_dedupe_poses"]([start] + path[seg + 1:])
                    elif phase == "hold":
                        if teaching:
                            # Undo any hand adjustment, then the points back down.
                            path = api.G["_dedupe_poses"]([start] + list(reversed(path)))
                        else:
                            # The way down is the taught corridor reversed,
                            # joined only at the pose the hold just kept. No
                            # qualified join -> keep holding, do not move.
                            route, refused = api.G["_return_route"](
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
                        route = api.G["_way_back"](path, seg, start, measured)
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
                        i = api.G["ARM_JOINTS"].index(refused)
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
                    cum = api.G["_path_lengths"](path)
                    seconds = api.G["_path_duration"](
                        cum[-1],
                        api.G["LIFT_SPEED_RAD_S"] if teaching else api.G["LIFT_TRAVEL_SPEED_RAD_S"],
                        api.G["LIFT_MIN_PATH_S"] if teaching else api.G["LIFT_TRAVEL_MIN_PATH_S"],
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
                            api.G["LIFT_DEPART_S"],
                            api.G["_span"](depart_from, depart_to) / api.G["LIFT_DEPART_RATE_RAD_S"],
                        )
                        phase, phase_t0 = "depart", now
                    else:
                        phase = "return"
                    print(f"[{tag}] lowering to rest over about {seconds:.0f}s, then switching off.", flush=True)
                else:
                    print(f"[{tag}] already lowering; wait for it.", flush=True)

            if phase == "ramp":
                scale = api.G["_smooth"]((now - phase_t0) / api.G["LIFT_RAMP_S"])
                cmd = list(rest)
            elif phase == "fade":
                scale = fade_from * (1.0 - api.G["_smooth"]((now - phase_t0) / api.G["LIFT_FADE_S"]))
                cmd = list(fade_target)
            elif phase == "teach":
                if teach_hold:
                    scale = 1.0
                    cmd = list(hold_target)
                else:
                    scale = resume_from * (1.0 - api.G["_smooth"]((now - phase_t0) / api.G["TEACH_RESUME_S"]))
                    cmd = list(measured)
            elif phase in ("caught", "lock"):
                ramp = api.G["TEACH_CATCH_RAMP_S"] if phase == "caught" else api.G["LIFT_RAMP_S"]
                scale = lock_from + (1.0 - lock_from) * api.G["_smooth"]((now - phase_t0) / ramp)
                cmd = list(lock_target)
            elif (phase == "depart" and frozen is None
                  and depart_from is not None and depart_to is not None):
                scale = 1.0
                blend = api.G["_smooth"]((now - phase_t0) / depart_secs)
                cmd = [a + (b - a) * blend for a, b in zip(depart_from, depart_to)]
            else:
                scale = 1.0
                if frozen is not None:
                    cmd = list(frozen)
                elif phase == "hold":
                    cmd = list(hold_target)
                else:
                    cmd, seg = api.G["_path_point"](path, cum, api.G["_path_progress"](tau, seconds, cum[-1]))

            fault = None
            for index, ((name, motor), (kp, kd)) in enumerate(zip(motors, gains)):
                kp_cmd = kp * scale
                d_kp[index] = kp_cmd
                kd_cmd = (
                    api.G["TEACH_HOLD_KD"][name] if (phase == "teach" and teach_hold)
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
                    blend = api.G["_smooth"](min(
                        1.0, (now - pushes[name].arm_t) / api.G["LIFT_PUSH_KD_BLEND_S"]))
                    kd_cmd = kd + (api.G["TEACH_HOLD_KD"][name] - kd) * blend
                elif phase == "depart" and depart_kd is not None:
                    # A channel armed mid-push had its kd blended down; step it
                    # back to the route gains across the same glide instead of
                    # snapping it the tick Enter lands.
                    blend = api.G["_smooth"](min(1.0, (now - phase_t0) / depart_secs))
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
                if snap.state.t_mos > api.G["LIFT_TEMP_C"] and phase in ("teach", "lift", "hold") and "hot" not in warned:
                    warned.add("hot")
                    interrupted["flag"] = True
                    print(f"[{tag}] {name} is at {snap.state.t_mos:.0f} C; lowering to rest.", flush=True)
            stale = [name for (name, _motor), seen_at in zip(motors, fresh_at) if now - seen_at > api.G["LIFT_STALE_S"]]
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
                            gripper_closed = api.G["GRIPPER_CLOSED_RAD"]
                            # The jaw may sit anywhere in its mechanical range
                            # (a probe run or a hand push parked it there) —
                            # start the command at the jaw, not the open target.
                            gripper_target = min(
                                max(gpos, gripper_target), api.G["GRIPPER_MAX_RAD"])
                        gripper_pos_hist.append((now, gpos))
                        while (len(gripper_pos_hist) > 1
                               and now - gripper_pos_hist[0][0] > api.G["LIFT_PUSH_FALL_WINDOW_S"]):
                            gripper_pos_hist.popleft()
                        gt0, gq0 = gripper_pos_hist[0]
                        gvel_est = (abs(gpos - gq0) / (now - gt0)
                                    if now - gt0 > api.G["LIFT_PUSH_FALL_WINDOW_S"] * 0.5 else 0.0)
                        # Opened latches on arrival, on a stall — or on a
                        # downward shove past the peak: a jaw pushed away while
                        # still short of the target is a hand, not a stall, and
                        # belongs to the push branch so it stays where let go.
                        gripper_peak = max(gripper_peak, gpos)
                        gripper_opened = gripper_opened or (
                            gripper_stall >= api.G["GRIPPER_STALL_TICKS"]
                            or gpos >= gripper_open_rad
                            or gpos < gripper_peak - api.G["GRIPPER_OPEN_ERR_RAD"]
                        )
                        if phase in ("depart", "return", "fade"):
                            # Enter/lowering: ramp the target back to the rest
                            # angle (just off the closed stop, jaw relaxed). It
                            # starts at most at the jaw position, then
                            # leads the jaw downward. A real stall is the jaw
                            # lagging the target by >ERR with no motion — latch
                            # it so a held object is never crushed.
                            lag = gpos - gripper_target
                            if lag > api.G["GRIPPER_OPEN_ERR_RAD"] and gvel_est < api.G["GRIPPER_STALL_VEL_RAD_S"]:
                                gripper_close_stall += 1
                                if gripper_close_stall == api.G["GRIPPER_STALL_TICKS"]:
                                    print(
                                        f"[lift] gripper close stalled at {math.degrees(gpos):.0f} deg; holding there.",
                                        flush=True,
                                    )
                            elif gripper_close_stall < api.G["GRIPPER_STALL_TICKS"]:
                                gripper_close_stall = 0
                            if gripper_close_stall >= api.G["GRIPPER_STALL_TICKS"] or gpos <= api.G["GRIPPER_REST_RAD"]:
                                gripper_target = gpos
                            else:
                                gripper_target = max(
                                    api.G["GRIPPER_REST_RAD"],
                                    min(gpos, gripper_target) - api.G["GRIPPER_CLOSE_SPEED_RAD_S"] * dt,
                                )
                            if "gripper_close_log" not in warned:
                                warned.add("gripper_close_log")
                                print(
                                    f"[lift] gripper closing from {math.degrees(gpos):.0f} deg.",
                                    flush=True,
                                )
                        elif not gripper_opened:
                            if gripper_open_rad - gpos > api.G["GRIPPER_OPEN_ERR_RAD"] and gvel_est < api.G["GRIPPER_STALL_VEL_RAD_S"]:
                                gripper_stall += 1
                                if gripper_stall == api.G["GRIPPER_STALL_TICKS"]:
                                    print(
                                        f"[lift] gripper stalled at {math.degrees(gpos):.0f} deg; holding there.",
                                        flush=True,
                                    )
                            else:
                                gripper_stall = 0
                            if gripper_stall >= api.G["GRIPPER_STALL_TICKS"] or gpos >= gripper_open_rad:
                                gripper_target = gpos
                            else:
                                gripper_target = max(
                                    gpos,
                                    min(gripper_target + api.G["GRIPPER_OPEN_SPEED_RAD_S"] * dt, gripper_open_rad),
                                )
                        elif gripper_push is not None and not (slot - {"gripper"}):
                            gerr = gripper_target - gpos
                            gdelta = gripper_push.step(gerr, api.G["GRIPPER_KP"] * gerr, dt, now)
                            gripper_target = min(max(
                                gripper_target + gdelta, gripper_closed), api.G["GRIPPER_MAX_RAD"])
                            if gripper_push.dir:
                                adjusting_name, adjusted_at = "gripper", now
                                # A hand can flick the light jaw faster than the
                                # follow cap; slide the target along inside one
                                # band or a released jaw springs all the way back.
                                gripper_target = min(
                                    max(gripper_target, gpos - gripper_push.band),
                                    min(gpos + gripper_push.band, api.G["GRIPPER_MAX_RAD"]))
                            # The jaw cannot fall on its own (lead screw) and a
                            # hand push shows the same speed signature as a
                            # fault, so out-of-range is judged by position
                            # alone; sustained divergence trips "not holding".
                            if (gpos < gripper_closed - api.G["LIFT_PUSH_OVER_RAD"]
                                    or gpos > api.G["GRIPPER_MAX_RAD"] + api.G["LIFT_PUSH_OVER_RAD"]):
                                raise RuntimeError("pushed out of range")
                            gthr = 3 * gripper_push.band + api.G["LIFT_PUSH_TRIP_MARGIN_RAD"]["gripper"]
                            if abs(gerr) > gthr:
                                if gripper_trip_since is None:
                                    gripper_trip_since = now
                                elif now - gripper_trip_since >= api.G["LIFT_PUSH_TRIP_S"]:
                                    raise RuntimeError("not holding")
                            else:
                                gripper_trip_since = None
                        gripper.send_mit(gripper_target, 0.0, api.G["GRIPPER_KP"], api.G["GRIPPER_KD"], 0.0)
                        d_g = [gpos, gvel_est, gripper_target, gripper_opened]
                        gripper_errs = 0
                except Exception as exc:
                    # RuntimeError = a real mechanical fault (over-travel, not
                    # holding): drop at once. Anything else is likely a CAN
                    # hiccup — tolerate a short run of them before dropping.
                    gripper_errs = gripper_errs + 1 if not isinstance(exc, RuntimeError) else api.G["GRIPPER_ERR_TICKS"]
                    if gripper_errs >= api.G["GRIPPER_ERR_TICKS"]:
                        print(f"[{tag}] gripper dropped out ({exc}); the arm keeps holding.", flush=True)
                        try:
                            gripper.disable()
                        except Exception:
                            pass
                        gripper = None

            if phase == "teach":
                history.append((now, list(measured)))
                while len(history) > 1 and now - history[1][0] >= api.G["TEACH_SPEED_WINDOW_S"]:
                    history.popleft()
                then_t, then_q = history[0]
                fast = []
                # The fall catch matters only in limp mode: under hold kp a slip
                # pulls back against the spring, it cannot run away.
                if not teach_hold and now - then_t >= api.G["TEACH_SPEED_WINDOW_S"] / 2:
                    fast = [
                        name for name, a, b in zip(api.G["ARM_JOINTS"], measured, then_q)
                        if name != "joint1" and abs(a - b) / (now - then_t) > api.G["TEACH_CATCH_RAD_S"]
                    ]
                jumped = api.G["_span"](measured, previous_sample) > api.G["TEACH_JUMP_RAD"]
                if fault is not None or fast or jumped:
                    reason = fault or (
                        "a reading jumped" if jumped else ", ".join(fast) + " moved too fast (falling?)"
                    )
                    phase, phase_t0, lock_from = "caught", now, scale
                    lock_target = list(previous_sample if jumped else measured)
                    print(
                        f"[teach] {reason}; locked here. Press Enter to keep guiding, or leave it "
                        f"be — it returns to rest by itself in {api.G["TEACH_CAUGHT_RETURN_S"]:.0f} s.",
                        flush=True,
                    )
                elif teach_hold:
                    previous_sample = list(measured)
                    # A joint re-anchors only while its hold error keeps growing:
                    # a pushed joint gains error inside the window, a sagging or
                    # paused one holds a constant error and never re-triggers.
                    errs = [t - m for t, m in zip(hold_target, measured)]
                    err_hist.append((now, errs))
                    while len(err_hist) > 1 and now - err_hist[0][0] > api.G["TEACH_FOLLOW_WINDOW_S"]:
                        err_hist.popleft()
                    for index, name in enumerate(api.G["ARM_JOINTS"]):
                        band = api.G["TEACH_PUSH_NM"][name] / gains[index][0]
                        lo = min(h[index] for _t, h in err_hist)
                        hi = max(h[index] for _t, h in err_hist)
                        if errs[index] > band and errs[index] - lo > band:
                            hold_target[index] = measured[index] + band
                        elif errs[index] < -band and hi - errs[index] > band:
                            hold_target[index] = measured[index] - band
                        lower, upper = api.G["JOINT_LIMITS"][name]
                        hold_target[index] = min(max(hold_target[index], lower), upper)
                    # Gravity feedforward: once the arm sits untouched for a
                    # moment, absorb the downward sag torque so the next push
                    # fights only the band. One update per settle, sign-gated,
                    # decaying — a hand-held pause cannot run it away.
                    if api.G["_span"](measured, ff_pose) > api.G["TEACH_FF_DRIFT_RAD"]:
                        ff_pose, ff_since, ff_armed = list(measured), now, True
                    elif ff_armed and now - ff_since >= api.G["TEACH_FF_SETTLE_S"]:
                        ff_armed = False
                        for index, name in enumerate(api.G["ARM_JOINTS"]):
                            cap = api.G["TEACH_FF_MAX_NM"][name]
                            lo_err = -api.G["TEACH_FF_LEARN_RAD"] if name in api.G["TEACH_FF_ANY_SIGN"] else 0.0
                            lo_cap = -cap if name in api.G["TEACH_FF_ANY_SIGN"] else 0.0
                            if lo_err < errs[index] < api.G["TEACH_FF_LEARN_RAD"]:
                                # EMA toward kp*err — the actual sag torque.
                                # DECAY*ff + RATE*kp*err overshoots it 5x.
                                learned = tau_ff[index] + api.G["TEACH_FF_RATE"] * (
                                    gains[index][0] * errs[index] - tau_ff[index]
                                )
                                tau_ff[index] = min(max(learned, lo_cap), cap)
                    if api.G["_span"](hold_target, last_point) >= api.G["TEACH_STEP_RAD"] and len(points) < api.G["LIFT_MAX_POINTS"] - 1:
                        points.append(list(measured))
                        last_point = list(hold_target)
                        print(f"[teach] point {len(points)} " + api.G["_deg_line"](hold_target), flush=True)
                else:
                    previous_sample = list(measured)
                    if api.G["_span"](measured, last_point) >= api.G["TEACH_STEP_RAD"] and len(points) < api.G["LIFT_MAX_POINTS"] - 1:
                        points.append(list(measured))
                        last_point = list(measured)
                        print(f"[teach] point {len(points)} " + api.G["_deg_line"](measured), flush=True)
                    if api.G["_span"](measured, rest) >= api.G["TEACH_STILL_MIN_RAD"]:
                        if still_pose is None or api.G["_span"](measured, still_pose) > api.G["TEACH_STILL_DRIFT_RAD"]:
                            still_since, still_pose, still_announced = now, list(measured), False
                        elif now - still_since >= api.G["TEACH_STILL_LOCK_S"]:
                            if api.G["_span"](measured, last_point) > math.radians(0.5):
                                points.append(list(measured))
                            path = [rest] + points
                            try:
                                api.G["_save_lift_path"](path_file, rest, points)
                            except SystemExit as exc:
                                print(f"[teach] not saved: {exc.code}", flush=True)
                            phase, phase_t0, lock_from, after_lock = "lock", now, scale, "hold"
                            lock_target = list(measured)
                            print(
                                "[teach] held still: this pose is locked. "
                                "Enter goes back to rest.",
                                flush=True,
                            )
                        elif now - still_since >= api.G["TEACH_STILL_WARN_S"] and not still_announced:
                            still_announced = True
                            print(
                                f"[teach] holding still; locks in "
                                f"{api.G["TEACH_STILL_LOCK_S"] - api.G["TEACH_STILL_WARN_S"]:.1f} s. Move to cancel.",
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
                    if errors[worst] <= api.G["LIFT_LEAD_RAD"]:
                        stall_since = None
                        if phase != "depart":
                            tau += dt
                    elif stall_since is None:
                        stall_since = now
                    elif now - stall_since > api.G["LIFT_STALL_S"]:
                        landed = phase == "return" and api.G["_span"](cmd, path[-1]) <= api.G["LIFT_LAND_RAD"]
                        if landed and api.G["_landed_supported"](measured):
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
                            frozen = api.G["_freeze_target"](cmd, measured)
                            if landed:
                                print(
                                    f"[{tag}] {api.G["_deg_line"](measured)} is not down on the fold "
                                    "(joints 2/3 ~0 deg); refusing to relax mid-air. Hold the "
                                    "arm, then type release to switch off, or Ctrl+C to try "
                                    "the return again.",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[{tag}] {api.G["ARM_JOINTS"][worst]} is {math.degrees(errors[worst]):.1f} deg off the "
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
                        hand_path = deque(maxlen=api.G["LIFT_RETURN_TRACK_MAX"])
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
                                gripper.send_mit(gripper_target, 0.0, api.G["GRIPPER_KP"], api.G["GRIPPER_KD"], 0.0)
                                gripper_open = True
                                print("[lift] home reached; gripper opening.", flush=True)
                            except Exception as exc:
                                print(f"[lift] gripper did not respond ({exc}); holding anyway.", flush=True)
                        print("[lift] holding. Hands off for a second while it settles.", flush=True)
                    elif phase == "return" and tau >= seconds:
                        if api.G["_landed_supported"](measured):
                            phase, phase_t0, fade_from = "fade", now, 1.0
                            fade_target = list(path[-1])
                            airborne = False
                            print(f"[{tag}] back at rest; relaxing, then switching off.", flush=True)
                        else:
                            frozen = api.G["_freeze_target"](cmd, measured)
                            print(
                                f"[{tag}] the path ended at {api.G["_deg_line"](measured)}, not down on "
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
                            and api.G["_span"](measured, hold_prev) > api.G["LIFT_RETURN_GAP_RAD"]):
                        hand_path = None
                    elif not hand_path:
                        hand_path.append(list(measured))
                    elif api.G["_span"](measured, hand_path[-1]) > api.G["LIFT_RETURN_TRACK_RAD"]:
                        hand_path.append(list(measured))
                    hold_prev = list(measured)
                if bias is None:
                    if now - hold_t0 >= api.G["LIFT_HOLD_SETTLE_S"]:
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
                    active = {n for n in api.G["ARM_JOINTS"]
                              if pushes.get(n) is not None and pushes[n].dir}
                    if gripper_push is not None and gripper_push.dir:
                        active.add("gripper")
                    for n in active:
                        push_grace[n] = now
                    slot = active | {n for n, t in push_grace.items()
                                     if now - t < api.G["LIFT_PUSH_SLOT_GRACE_S"]}
                    for index, name in enumerate(api.G["ARM_JOINTS"]):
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
                    for index, name in enumerate(api.G["ARM_JOINTS"]):
                        push_ch = pushes.get(name)
                        if push_ch is None:
                            continue
                        if (push_wall[name] is not None
                                and abs(measured[index] - hold_top[index])
                                > push_wall[name] + api.G["LIFT_PUSH_OVER_RAD"]):
                            # The escaped joint latches at measured — do
                            # not fight whatever pushed it out. Other
                            # joints keep their bounded carry error: their
                            # spring error is still the load they hold.
                            frozen = api.G["_freeze_target"](hold_target, measured)
                            frozen[index] = measured[index]
                            print(
                                f"[{tag}] {name} went past the hold range; frozen at the "
                                "measured pose. Ctrl+C lowers it to rest.",
                                flush=True,
                            )
                            break
                        thr = 3 * push_ch.band + api.G["LIFT_PUSH_TRIP_MARGIN_RAD"][name]
                        if abs(errs[index]) > thr:
                            if hold_trip_since[index] is None:
                                hold_trip_since[index] = now
                            elif now - hold_trip_since[index] >= api.G["LIFT_PUSH_TRIP_S"]:
                                # Same split as the wall escape: the
                                # tripped joint latches at measured, the
                                # rest keep their bounded carry error.
                                frozen = api.G["_freeze_target"](hold_target, measured)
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
                               and now - hold_pos_hist[0][0] > api.G["LIFT_PUSH_FALL_WINDOW_S"]):
                            hold_pos_hist.popleft()
                        t0, q0 = hold_pos_hist[0]
                        for index, name in enumerate(api.G["ARM_JOINTS"]):
                            push_ch = pushes.get(name)
                            if (push_ch is None
                                    or now - t0 < api.G["LIFT_PUSH_FALL_WINDOW_S"] * 0.5):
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
                                lock_target = api.G["_freeze_target"](hold_target, measured)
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
                            api.G["_span"](measured, ff_pose) > api.G["TEACH_FF_DRIFT_RAD"]
                        ):
                            ff_pose, ff_since, ff_armed = list(measured), now, True
                        elif ff_armed and now - ff_since >= api.G["TEACH_FF_SETTLE_S"]:
                            ff_armed = False
                            for index, name in enumerate(api.G["ARM_JOINTS"]):
                                if name not in pushes:
                                    continue
                                cap = api.G["TEACH_FF_MAX_NM"][name] / gains[index][0]
                                lo_err = -api.G["TEACH_FF_LEARN_RAD"] if name in api.G["TEACH_FF_ANY_SIGN"] else 0.0
                                lo_cap = -cap if name in api.G["TEACH_FF_ANY_SIGN"] else 0.0
                                if lo_err < errs[index] < api.G["TEACH_FF_LEARN_RAD"]:
                                    # EMA toward the error: DECAY*bias + RATE*err
                                    # converges to 5x err, which overshoots the
                                    # sag and turns into a self-arming push.
                                    learned = bias[index] + api.G["TEACH_FF_RATE"] * (
                                        errs[index] - bias[index]
                                    )
                                    bias[index] = min(max(learned, lo_cap), cap)

            if phase == "ramp" and now - phase_t0 >= api.G["LIFT_RAMP_S"]:
                if teach_hold:
                    phase = "teach"
                    hold_target = list(rest)
                    err_hist.clear()
                    print("[teach] holding. Push a joint to move it; let go and it stays.", flush=True)
                else:
                    phase, tau, airborne = "lift", 0.0, True
                    print("[lift] lifting.", flush=True)
            elif phase == "caught" and now - phase_t0 >= api.G["TEACH_CAUGHT_RETURN_S"]:
                lock_target = list(measured)
                path = [rest] + points
                phase, phase_t0, lock_from, after_lock = "lock", now, scale, "return"
                print("[teach] no input after the catch; returning to rest by itself.", flush=True)
            elif phase == "hold" and teaching and now - hold_t0 >= api.G["TEACH_HOLD_RETURN_S"]:
                interrupted["flag"] = True
            elif phase == "depart" and now - phase_t0 >= depart_secs:
                phase = "return"
            elif phase == "lock" and now - phase_t0 >= api.G["LIFT_RAMP_S"]:
                phase, hold_t0, bias = "hold", now, None
                hold_target, hold_top = list(lock_target), list(lock_target)
                for _p in pushes.values():
                    _p.reset()
                if gripper_push is not None:
                    gripper_push.reset()
                push_grace.clear()
                hold_pos_hist.clear()
                hand_path = deque(maxlen=api.G["LIFT_RETURN_TRACK_MAX"])
                hold_prev = None
                if after_lock == "return":
                    interrupted["flag"] = True
                else:
                    print(
                        f"[teach] locked. Let go — it returns to rest by itself in "
                        f"{api.G["TEACH_HOLD_RETURN_S"]:.0f} s, or press Enter to go now.",
                        flush=True,
                    )
            elif phase == "fade" and now - phase_t0 >= api.G["LIFT_FADE_S"]:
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
                "push": [pushes[n].dir if n in pushes else 0 for n in api.G["ARM_JOINTS"]],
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
                print(f"[{tag}] {label} " + api.G["_deg_line"](measured), flush=True)
            time.sleep(api.G["LIFT_TICK_S"])
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if diag:
            api.G["_dump_lift_diag"](tag, diag, {
                "script": Path(api.G["__file__"]).name,
                "path_file": str(path_file),
                "params": {
                    "hand_feel": hand_feel, "hand_damp": hand_damp,
                    "gripper_open_deg": math.degrees(gripper_open_rad),
                    "rigid": rigid, "hand_joints": sorted(hand_joints) if hand_joints else None,
                    "hand_range_deg": math.degrees(hand_range_rad) if hand_range_rad else None,
                },
                "constants": {
                    "depart_s": api.G["LIFT_DEPART_S"],
                    "depart_rate_deg_s": math.degrees(api.G["LIFT_DEPART_RATE_RAD_S"]),
                    "handoff_err_deg": math.degrees(api.G["LIFT_HANDOFF_ERR_RAD"]),
                    "return_join_eps_deg": math.degrees(api.G["LIFT_JOIN_EPS_RAD"]),
                    "return_gap_deg": math.degrees(api.G["LIFT_RETURN_GAP_RAD"]),
                    "travel_speed_deg_s": math.degrees(api.G["LIFT_TRAVEL_SPEED_RAD_S"]),
                    "note": "travel_speed is the SMOOTHSTEP PEAK path rate; "
                            "tq = kp*(q_des-q) commanded-spring estimate (Nm), not measured torque; "
                            "vel = raw firmware readback (misscaled); "
                            "ph = phase after this tick's transitions",
                },
            })
        if enabled and (done or released or not airborne):
            api.G["_shutdown_many"](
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
            api.G["_close_many"](controller, motors)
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
    return api.G["_arm_session"](
        channel, feedback_id, timeout_ms, path_file,
        adjust=adjust, rigid=rigid, hand_feel=hand_feel,
        hand_damp=hand_damp, hand_joints=hand_joints,
        hand_range_rad=hand_range_rad, gripper_open_rad=gripper_open_rad,
    )


def teach_with_damping(
    channel: str, feedback_id: int, timeout_ms: int, path_file: Path, damping: float = 1.0
) -> int:
    """Teach with light damping instead of free motors, then go back to rest by motor."""
    low, high = api.G["TEACH_DAMPING_RANGE"]
    if not low <= damping <= high:
        raise SystemExit(f"--damping must be within {low}-{high}")
    teach_kd = {name: api.G["TEACH_KD"][name] * damping for name in api.G["ARM_JOINTS"]}
    print("[teach] damping kd " + " ".join(f"{name}={teach_kd[name]:.2f}" for name in api.G["ARM_JOINTS"]), flush=True)
    return api.G["_arm_session"](channel, feedback_id, timeout_ms, path_file, teach_kd=teach_kd)


def teach_with_hold(channel: str, feedback_id: int, timeout_ms: int, path_file: Path) -> int:
    """Powered teach: the drives carry the arm from the start, a pushed joint
    re-anchors its target, and the arm stays wherever it is left. Enter saves
    the path and returns to rest."""
    return api.G["_arm_session"](channel, feedback_id, timeout_ms, path_file, teach_hold=True)
