"""kinematics — URDF-chain wrist math used by the locked ``ready`` path, plus the
folded-rest / supported-landing pose predicates.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

from __future__ import annotations

import math

from . import api

__all__ = (
    "_rest_is_folded",
    "_landed_supported",
    "_rpy",
    "_matmul",
    "_matvec",
    "_rot_z",
    "_points",
    "_inside_limits",
    "_clamp_joint",
    "_q_of",
    "_ready_stages",
    "_segment_drops_wrist",
)


def _rest_is_folded(pose) -> bool:
    # Only the pitch joints decide whether the fold is supporting the arm:
    # joints 2/3 lift the whole arm, joints 4/5 lift the wrist. The yaw/roll
    # joints 1 and 6 may sit anywhere — the arm is still folded.
    limits = {
        "joint1": math.pi,
        "joint2": api.G["TEACH_REST_ZERO_RAD"],
        "joint3": api.G["TEACH_REST_ZERO_RAD"],
        "joint4": api.G["LIFT_REST_TOL_JOINT1_RAD"],
        "joint5": api.G["LIFT_REST_TOL_JOINT1_RAD"],
        "joint6": math.pi,
    }
    return all(abs(q) <= limits[name] for q, name in zip(pose, api.G["ARM_JOINTS"]))


def _landed_supported(measured) -> bool:
    # Support at rest comes from the folded links: joints 2 and 3 back near ~0
    # deg means the arm is down on its fold. Yaw and wrist angles do not hold it up.
    return abs(measured[1]) <= api.G["TEACH_REST_ZERO_RAD"] and abs(measured[2]) <= api.G["TEACH_REST_ZERO_RAD"]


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


def _points(q: tuple[float, ...]) -> dict[str, tuple[float, float, float]]:
    rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    point = [0.0, 0.0, 0.0]
    out = {}
    for (xyz, rpy, axis), angle, name in zip(api.G["_CHAIN"], q, api.G["ARM_JOINTS"]):
        point = [point[i] + api.G["_matvec"](rotation, xyz)[i] for i in range(3)]
        rotation = api.G["_matmul"](rotation, api.G["_rpy"](*rpy))
        rotation = api.G["_matmul"](rotation, api.G["_rot_z"](angle, axis))
        out[name] = (point[0], point[1], point[2])
    tip = [point[i] + api.G["_matvec"](rotation, (0.0, 0.0, 0.16621))[i] for i in range(3)]
    out["tip"] = (tip[0], tip[1], tip[2])
    return out


def _inside_limits(name: str, angle: float) -> bool:
    lower, upper = api.G["JOINT_LIMITS"][name]
    return lower + 0.05 <= angle <= upper - 0.05


def _clamp_joint(name: str, angle: float) -> float:
    lower, upper = api.G["JOINT_LIMITS"][name]
    return min(max(angle, lower + 0.05), upper - 0.05)


def _q_of(pose: dict[str, float]) -> tuple[float, ...]:
    return tuple(pose[name] for name in api.G["ARM_JOINTS"])


def _ready_stages(start: dict[str, float]) -> list[tuple[str, dict[str, float]]]:
    """Lift joint 3 first, then ease joint 2. Joints 1, 4, 5, and 6 stay put.

    From the folded pose in the photo, joint 6 sits just above the table.
    Moving the shoulder or the wrist before the elbow lifts swings joint 6
    into the base and the tabletop.
    """
    wrist = api.G["_points"](api.G["_q_of"](start))["joint6"][2]
    if wrist >= api.G["_WRIST_CLEAR_M"]:
        raise SystemExit(
            f"wrist is already {wrist:.3f} m up; not moving"
        )

    def wrist_at(name: str, angle: float, base: dict[str, float]) -> float:
        pose = dict(base)
        pose[name] = angle
        return api.G["_points"](api.G["_q_of"](pose))["joint6"][2]

    q3 = start["joint3"]
    higher = wrist_at("joint3", api.G["_clamp_joint"]("joint3", q3 + 0.12), start)
    lower = wrist_at("joint3", api.G["_clamp_joint"]("joint3", q3 - 0.12), start)
    direction = 1.0 if higher >= lower else -1.0
    lifted = q3
    for _ in range(40):
        if abs(lifted - q3) >= 0.95:
            break
        nxt = api.G["_clamp_joint"]("joint3", lifted + direction * 0.05)
        if abs(nxt - lifted) < 1e-6:
            break
        lifted = nxt
        if wrist_at("joint3", lifted, start) >= api.G["_WRIST_CLEAR_M"]:
            break
    if wrist_at("joint3", lifted, start) < wrist + 0.08:
        raise SystemExit(
            f"joint 3 cannot lift the wrist clear of the table (now {wrist:.3f} m); not moving"
        )
    elbow = dict(start)
    elbow["joint3"] = lifted

    q2 = start["joint2"]
    plus = wrist_at("joint2", api.G["_clamp_joint"]("joint2", q2 + 0.12), elbow)
    minus = wrist_at("joint2", api.G["_clamp_joint"]("joint2", q2 - 0.12), elbow)
    q2_goal = q2
    if max(plus, minus) >= wrist_at("joint2", q2, elbow) - 0.01:
        q2_dir = 1.0 if plus >= minus else -1.0
        q2_goal = api.G["_clamp_joint"]("joint2", q2 + q2_dir * 0.22)
    shoulder = dict(elbow)
    shoulder["joint2"] = q2_goal

    stages: list[tuple[str, dict[str, float]]] = [("joint3", elbow)]
    if abs(q2_goal - q2) > 1e-3:
        stages.append(("joint2", shoulder))
    for _label, pose in stages:
        for name in ("joint1", "joint4", "joint5", "joint6"):
            if abs(pose[name] - start[name]) > 1e-6:
                raise SystemExit(f"ready plan tried to move {name}; not moving")
        if not api.G["_inside_limits"]("joint2", pose["joint2"]) or not api.G["_inside_limits"]("joint3", pose["joint3"]):
            raise SystemExit("ready target is outside a joint limit")
    return stages


def _segment_drops_wrist(before: dict[str, float], after: dict[str, float]) -> bool:
    qa, qb = api.G["_q_of"](before), api.G["_q_of"](after)
    start_wrist = api.G["_points"](qa)["joint6"][2]
    for i in range(21):
        blend = i / 20
        smooth = blend * blend * (3.0 - 2.0 * blend)
        q = tuple(qa[k] + (qb[k] - qa[k]) * smooth for k in range(6))
        pts = api.G["_points"](q)
        if pts["joint6"][2] < start_wrist - 0.015 or pts["tip"][2] < 0.02:
            return True
    return False
