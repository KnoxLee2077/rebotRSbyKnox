"""path — Taught-path IO and the joint-space route/freeze helpers.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from . import api
from .constants import LIFT_SPEED_RAD_S, LIFT_MIN_PATH_S, CREEP_RATE_RAD_S, CREEP_LEAD_RAD

__all__ = (
    "_parse_joint_degrees",
    "_pose_overrides",
    "_selected_pose_joints",
    "_format_positions",
    "_creep_goal",
    "_approach",
    "_return_duration",
    "_limited_step",
    "_creep_command",
    "_span",
    "_smooth",
    "_deg_line",
    "_lift_gains",
    "_path_lengths",
    "_path_duration",
    "_path_progress",
    "_path_point",
    "_dedupe_poses",
    "_way_back",
    "_travel_route",
    "_return_route",
    "_freeze_target",
    "_load_lift_path",
    "_save_lift_path",
    "_lift_rest",
    "_shift_points",
)


def _parse_joint_degrees(pairs, what: str) -> dict:
    """Parse ['joint4=-40', ...] into {name: degrees} for the arm joints only."""
    out: dict[str, float] = {}
    for item in pairs or ():
        name, sep, value = str(item).partition("=")
        name = name.strip()
        if sep != "=" or name not in api.G["ARM_JOINTS"]:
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
    sets = api.G["_parse_joint_degrees"](set_pairs, "set")
    offsets = api.G["_parse_joint_degrees"](offset_pairs, "offset")
    clash = sorted(set(sets) & set(offsets))
    if clash:
        raise SystemExit(f"{', '.join(clash)} given in both --set and --offset")
    return sets, offsets


def _selected_pose_joints(text: str | None, with_gripper: bool) -> list[tuple[int, str, str]]:
    if text:
        names = [item.strip() for item in text.split(",") if item.strip()]
    else:
        names = list(api.G["ARM_JOINTS"])
        if with_gripper:
            names.append("gripper")
    if not names:
        raise SystemExit("select at least one joint")
    seen = set()
    selected = []
    for name in names:
        joint = api.G["_lookup"](name)
        if joint[2] in seen:
            raise SystemExit(f"duplicate joint {joint[2]}")
        if joint[2] not in api.G["POSE_GAINS"]:
            raise SystemExit(f"no pose gains for {joint[2]}")
        seen.add(joint[2])
        selected.append(joint)
    return selected


def _format_positions(targets: dict[str, float]) -> str:
    return " ".join(f"{name}={targets[name]:+.4f}" for name in targets)


def _creep_goal(start: dict[str, float], joint: str) -> dict[str, float]:
    if joint not in api.G["CREEP_DELTA_RAD"]:
        raise SystemExit("creep only moves joint2 or joint3, one at a time")
    delta = api.G["CREEP_DELTA_RAD"][joint]
    if not 0.0 < abs(delta) <= api.G["CREEP_LIMIT_RAD"]:
        raise SystemExit("creep step exceeds the 7.5 deg cap")
    goal = {name: start[name] for name in api.G["ARM_JOINTS"]}
    goal[joint] = start[joint] + delta
    if not api.G["_inside_limits"](joint, goal[joint]):
        raise SystemExit(f"{joint} creep target is outside the joint limit; not moving")
    return goal


def _approach(
    origin: dict[str, float],
    home: dict[str, float],
    elapsed: float,
    duration: float,
) -> dict[str, float]:
    if duration <= 0.0 or elapsed >= duration:
        return {name: home[name] for name in api.G["ARM_JOINTS"]}
    if elapsed <= 0.0:
        return {name: origin[name] for name in api.G["ARM_JOINTS"]}
    blend = elapsed / duration
    smooth = blend * blend * (3.0 - 2.0 * blend)
    return {
        name: origin[name] + (home[name] - origin[name]) * smooth for name in api.G["ARM_JOINTS"]
    }


def _return_duration(origin: dict[str, float], home: dict[str, float]) -> float:
    span = max(abs(origin[name] - home[name]) for name in api.G["ARM_JOINTS"])
    return max(2.0, min(api.G["CREEP_MOVE_S"], span / math.radians(0.7)))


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
    if elapsed <= api.G["CREEP_SETTLE_S"]:
        return dict(start)
    move = elapsed - api.G["CREEP_SETTLE_S"]
    if move >= api.G["CREEP_MOVE_S"]:
        return dict(goal)
    blend = move / api.G["CREEP_MOVE_S"]
    smooth = blend * blend * (3.0 - 2.0 * blend)
    return {
        name: start[name] + (goal[name] - start[name]) * smooth for name in api.G["ARM_JOINTS"]
    }


def _span(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _deg_line(pose) -> str:
    return " ".join(f"{name}={math.degrees(value):+.1f}" for name, value in zip(api.G["ARM_JOINTS"], pose))


def _lift_gains(name: str) -> tuple[float, float]:
    """The gains hold already held this arm with: kp 400 on joints 2 and 3."""
    _comply, hold_kp, hold_kd = api.G["POSE_GAINS"][name]
    return (api.G["CREEP_MOVE_KP"] if name in ("joint2", "joint3") else hold_kp), hold_kd


def _path_lengths(poses) -> list[float]:
    """Cumulative path length, measured by the joint that moves most."""
    cum = [0.0]
    for a, b in zip(poses, poses[1:]):
        cum.append(cum[-1] + api.G["_span"](a, b))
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
    return length * api.G["_smooth"](tau / duration)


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
        if api.G["_span"](pose, out[-1]) > 1e-4:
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
        bound = api.G["LIFT_LEAD_RAD"] + api.G["LIFT_HANDOFF_ERR_RAD"]
        best_k, best_p, best_d = None, None, None
        for k in range(min(seg, len(poses) - 2) + 1):
            a, b = poses[k], poses[k + 1]
            span2 = sum((x - y) ** 2 for x, y in zip(b, a))
            t = 0.0 if span2 <= 0.0 else min(max(
                sum((x - y) * (z - y)
                    for x, y, z in zip(measured, a, b)) / span2,
                0.0), 1.0)
            p = [x + (y - x) * t for x, y in zip(a, b)]
            d = api.G["_span"](p, measured)
            if best_d is None or d < best_d:
                best_k, best_p, best_d = k, p, d
        if best_d is None or best_d > bound:
            return None
        return api.G["_dedupe_poses"](
            [list(start), best_p]
            + list(reversed(poses[: best_k + 1])))
    return api.G["_dedupe_poses"]([start] + list(reversed(poses[: seg + 1])))


def _travel_route(start, goal) -> list[list[float]]:
    """The efficient joint-space leg between two poses. The wrist (joints
    4/5/6) tucks to neutral before the body swings and articulates only after
    the body is at the goal. The tuck is a shortcut, not a verified-clear
    route — the way down joins the taught corridor instead (see
    _return_route)."""
    tuck = [0.0, 0.0, 0.0]
    return api.G["_dedupe_poses"]([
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
    if hand_path and len(hand_path) < api.G["LIFT_RETURN_TRACK_MAX"]:
        # The arm must sit ON the record: the latest point inside the join
        # noise of the measured pose anchors the replay. Tail points past
        # it were traversed beyond where the arm now is, so only the
        # verified prefix is replayed; a pose off the record entirely is
        # not a covered leg.
        tail = None
        for k in range(len(hand_path) - 1, -1, -1):
            if api.G["_span"](hand_path[k], anchor) <= api.G["LIFT_JOIN_EPS_RAD"]:
                tail = k
                break
        head_ok = all(abs(hand_path[0][i] - home[i]) <= api.G["LIFT_HANDOFF_ERR_RAD"]
                      for i in range(len(api.G["ARM_JOINTS"])))
        if tail is not None and head_ok:
            return api.G["_dedupe_poses"](
                [list(start)]
                + [list(q) for q in reversed(list(hand_path)[: tail + 1])]
                + list(reversed(points)) + [list(rest)]), None
    refused, ratio = None, 0.0
    for i, name in enumerate(api.G["ARM_JOINTS"]):
        r = abs(anchor[i] - home[i]) / api.G["LIFT_JOIN_EPS_RAD"]
        if r > ratio:
            ratio, refused = r, name
    if ratio <= 1.0:
        return api.G["_dedupe_poses"]([list(start)] + list(reversed(points))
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
        out.append(m + min(max(e, -api.G["LIFT_HANDOFF_ERR_RAD"]),
                           api.G["LIFT_HANDOFF_ERR_RAD"]))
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
    if not isinstance(data, dict) or data.get("joints") != list(api.G["ARM_JOINTS"]):
        raise SystemExit(f"{path_file} is not a joint1-joint6 lift path; run teach again")

    def pose(value, label: str) -> list[float]:
        usable = (
            isinstance(value, list)
            and len(value) == len(api.G["ARM_JOINTS"])
            and all(
                isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and abs(v) <= api.G["_POSITION_LIMIT_RAD"]
                for v in value
            )
        )
        if not usable:
            raise SystemExit(f"{path_file}: {label} is not six usable angles; run teach again")
        return [float(v) for v in value]

    rest = pose(data.get("rest"), "rest")
    if not api.G["_rest_is_folded"](rest):
        raise SystemExit(
            f"{path_file}: the taught rest {api.G["_deg_line"](rest)} is not the folded rest pose "
            "(joints 2/3 ~0 deg, 4/5 ~30 deg after zeroing). The arm would relax mid-air "
            "at the end; run teach again starting from the zeroed rest pose"
        )
    raw = data.get("points")
    if not isinstance(raw, list) or not raw or len(raw) > api.G["LIFT_MAX_POINTS"]:
        raise SystemExit(f"{path_file} has no usable points; run teach again")
    points = [pose(item, f"point {index}") for index, item in enumerate(raw, start=1)]
    for index, (before, after) in enumerate(zip([rest] + points, points), start=1):
        if api.G["_span"](before, after) > api.G["TEACH_JUMP_RAD"]:
            raise SystemExit(
                f"{path_file}: point {index} is more than {math.degrees(api.G["TEACH_JUMP_RAD"]):.0f} deg "
                "from the one before it; run teach again"
            )
    if api.G["_span"](points[-1], rest) < api.G["LIFT_MIN_TARGET_RAD"]:
        raise SystemExit(f"{path_file}: the taught pose is the rest pose; run teach again")
    # "home" is the grasping initial position — the pose Enter locked. Older
    # files lack it; a present one must agree with the last path point.
    if "home" in data and api.G["_span"](pose(data["home"], "home"), points[-1]) > math.radians(1.0):
        raise SystemExit(f"{path_file}: home does not match the last point; run teach again")
    return rest, points


def _save_lift_path(path_file: Path, rest, points) -> None:
    data = {
        "format": "rebotrs-lift-path-1",
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        "joints": list(api.G["ARM_JOINTS"]),
        "rest": list(rest),
        "points": [list(point) for point in points],
        # The grasping stage starts from here: the last pose Enter locked.
        "home": list(points[-1]),
    }
    path_file = Path(path_file)
    path_file.parent.mkdir(parents=True, exist_ok=True)
    path_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    api.G["_load_lift_path"](path_file)
    print(f"[teach] saved {len(points)} points to {path_file}", flush=True)
    print("[teach] home pose " + api.G["_deg_line"](points[-1]), flush=True)


def _lift_rest(motors, feedback_id: int, timeout_ms: int, taught_rest=None, rest=None) -> list[float]:
    """Read the start pose; with taught_rest given, refuse starts far from it."""
    if rest is None:
        rest = api.G["_read_raw_positions"](motors, feedback_id, timeout_ms)
    if taught_rest is None:
        return rest
    over = [
        name
        for name, now, taught in zip(api.G["ARM_JOINTS"], rest, taught_rest)
        if abs(now - taught) > (api.G["LIFT_REST_TOL_JOINT1_RAD"] if name == "joint1" else api.G["LIFT_REST_TOL_RAD"])
    ]
    if over:
        raise SystemExit(
            "[lift] the arm is not resting where teach started:\n"
            f"  now    {api.G["_deg_line"](rest)}\n  taught {api.G["_deg_line"](taught_rest)}\n"
            f"{', '.join(over)} too far (joint1 may differ {math.degrees(api.G["LIFT_REST_TOL_JOINT1_RAD"]):.0f} deg, "
            f"the others {math.degrees(api.G["LIFT_REST_TOL_RAD"]):.0f} deg). "
            "Let it rest there, or run teach again. No motor was enabled."
        )
    return rest


def _shift_points(taught_rest, points, rest) -> list[list[float]]:
    """Start the taught path at today's rest. The offset shrinks along the path
    and is zero at the hold pose, so the arm still ends where it was taught."""
    offset = [now - taught for now, taught in zip(rest, taught_rest)]
    cum = api.G["_path_lengths"]([taught_rest] + points)
    total = cum[-1]
    return [
        [q + d * (1.0 - s / total) for q, d in zip(point, offset)]
        for point, s in zip(points, cum[1:])
    ]
