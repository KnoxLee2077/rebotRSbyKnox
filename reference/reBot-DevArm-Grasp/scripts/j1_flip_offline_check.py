#!/usr/bin/env python3
"""Offline Pinocchio verification for J1 ±160.4° limits & backward ("反手") infeasibility.

Reproduces why objects behind the base (az=180 deg) cannot be grasped top-down within
r in [0.25, 0.45] m and tilt in [0, 40] deg, neither by turning J1 (limited to +-160.43 deg)
nor by keeping J1 near 0 deg and folding the arm backward ("反手", blocked by J4/J5 +-90 deg
wrist limits), and confirms full 25/25 solvability across rotated front azimuths [-90, +90] deg.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
import pinocchio as pin

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.base_frame_grasp import _tilted_rotation, get_end_margin_deg  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.transforms import canonicalize_parallel_gripper_tcp_rotation  # noqa: E402

RADII_M = (0.25, 0.30, 0.35, 0.40, 0.45)
TILTS_DEG = (0, 10, 20, 30, 40)
TEST_Z_M = 0.015


def _try_solve_target(
    model: pin.Model,
    data: pin.Data,
    ee_id: int,
    pos: np.ndarray,
    azimuth_rad: float,
    tilt_rad: float,
    seeds: list[np.ndarray],
    params: Any,
    solve_ik_fn: Any,
    pos_rot_to_se3_fn: Any,
) -> tuple[bool, np.ndarray | None]:
    """Try tangential & radial jaw open axes and inward/outward tilt azimuths."""
    radial = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0], dtype=np.float64)
    tangential = np.array([-radial[1], radial[0], 0.0], dtype=np.float64)
    tilt_az_options = (azimuth_rad,) if tilt_rad < 1e-6 else (azimuth_rad, azimuth_rad + math.pi)
    for open_xy in (tangential, radial):
        for tilt_az in tilt_az_options:
            R = canonicalize_parallel_gripper_tcp_rotation(_tilted_rotation(open_xy, tilt_rad, tilt_az))
            target = pos_rot_to_se3_fn(pos, R)
            for q_seed in seeds:
                res = solve_ik_fn(model, data, ee_id, target, q_seed, params, controlled_joints=6)
                if res.success:
                    return True, np.asarray(res.q[:6], dtype=np.float64)
    return False, None


def _sweep_azimuth(
    model: pin.Model,
    ee_id: int,
    az_deg: float,
    seeds: list[np.ndarray],
    params: Any,
    solve_ik_fn: Any,
    pos_rot_to_se3_fn: Any,
    *,
    z_m: float = TEST_Z_M,
) -> dict[tuple[float, int], tuple[bool, np.ndarray | None]]:
    """Evaluate 5x5 (radius x tilt) grid at a given base azimuth."""
    data = model.createData()
    az_rad = math.radians(az_deg)
    results: dict[tuple[float, int], tuple[bool, np.ndarray | None]] = {}
    for r in RADII_M:
        pos = np.array([r * math.cos(az_rad), r * math.sin(az_rad), z_m], dtype=np.float64)
        for tilt_deg in TILTS_DEG:
            ok, q_sol = _try_solve_target(
                model,
                data,
                ee_id,
                pos,
                az_rad,
                math.radians(tilt_deg),
                seeds,
                params,
                solve_ik_fn,
                pos_rot_to_se3_fn,
            )
            results[(r, tilt_deg)] = (ok, q_sol)
    return results


def _format_grid(
    title: str,
    results: dict[tuple[float, int], tuple[bool, np.ndarray | None]],
    *,
    show_joint_idx: int | None = None,
) -> int:
    """Print 5x5 feasibility grid and return count of solved cells."""
    print(f"\n--- {title} ---")
    header = "r \\ tilt | " + " | ".join(f"{t:>7d}°" for t in TILTS_DEG)
    print(header)
    print("-" * len(header))
    solved = 0
    for r in RADII_M:
        cells: list[str] = []
        for t in TILTS_DEG:
            ok, q = results[(r, t)]
            if ok and q is not None:
                solved += 1
                if show_joint_idx is not None:
                    cells.append(f"{math.degrees(float(q[show_joint_idx])):>+7.1f}°")
                else:
                    cells.append("    PASS")
            else:
                cells.append("    FAIL")
        print(f" {r:>5.2f} m | " + " | ".join(cells))
    print(f"Total solved: {solved}/{len(RADII_M) * len(TILTS_DEG)}")
    return solved


def _build_general_seeds(j1_center_rad: float) -> list[np.ndarray]:
    return [
        np.array([j1_center_rad, 0.6, 1.5, -0.5, 0.4, 0.0], dtype=np.float64),
        np.array([j1_center_rad, 0.8, 1.2, 0.5, -0.4, 0.0], dtype=np.float64),
        np.array([j1_center_rad, 0.4, 1.8, -0.8, 0.6, 0.0], dtype=np.float64),
        np.array([-2.6, 0.7, 1.4, -0.6, 0.4, 0.0], dtype=np.float64),
        np.array([+2.6, 0.7, 1.4, -0.6, 0.4, 0.0], dtype=np.float64),
    ]


def main() -> int:
    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    ensure_rebot_sdk_in_syspath((cfg.get("robot") or {}).get("repo_root"))
    from reBotArm_control_py.kinematics import get_end_effector_frame, load_robot_model, pad_q_for_model
    from reBotArm_control_py.kinematics.inverse_kinematics import IKParams, pos_rot_to_se3, solve_ik

    model = load_robot_model()
    data = model.createData()
    ee_name = get_end_effector_frame()
    ee_id = model.getFrameId(ee_name)
    params = IKParams(max_iter=400, tolerance=1e-4, step_size=0.5, damping=1e-6)
    end_margin_deg = get_end_margin_deg(cfg)

    print("=== 1. URDF Joint Limits ===")
    for i in range(6):
        lo_r = float(model.lowerPositionLimit[i])
        hi_r = float(model.upperPositionLimit[i])
        print(f"  J{i + 1}: [{lo_r:+.4f}, {hi_r:+.4f}] rad = [{math.degrees(lo_r):+.2f}°, {math.degrees(hi_r):+.2f}°]")

    j1_lo_deg = math.degrees(float(model.lowerPositionLimit[0]))
    j1_hi_deg = math.degrees(float(model.upperPositionLimit[0]))
    mech_deadzone_deg = 360.0 - (j1_hi_deg - j1_lo_deg)
    usable_deadzone_deg = mech_deadzone_deg + 2.0 * end_margin_deg
    print(
        f"  Deadzone behind base: mechanical={mech_deadzone_deg:.2f}° (~40°), "
        f"with end_margin={end_margin_deg:.1f}° -> usable deadzone={usable_deadzone_deg:.2f}°"
    )
    assert abs(j1_lo_deg + 160.43) < 0.2 and abs(j1_hi_deg - 160.43) < 0.2

    # Verify raw geometric backward reach with J1=0, J3=150..180 deg.
    print("\n=== 2. Geometric Backward Reach at J1=0° (ignoring wrist orientation) ===")
    for j3_deg in (150, 180):
        q6 = np.array([0.0, 0.0, math.radians(j3_deg), 0.0, 0.0, 0.0], dtype=np.float64)
        q_full = pad_q_for_model(model, q6, 6)
        pin.forwardKinematics(model, data, q_full)
        pin.updateFramePlacements(model, data)
        p = data.oMf[ee_id].translation
        print(f"  J1=0°, J2=0°, J3={j3_deg}°, J4=0°, J5=0° -> TCP=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m")
        assert float(p[0]) < -0.60, f"expected backward reach x < -0.60, got {p[0]}"

    # 3(a) Rear az=180 deg under real URDF limits -> 0/25.
    rear_seeds = _build_general_seeds(math.pi) + _build_general_seeds(0.0)
    res_rear_real = _sweep_azimuth(model, ee_id, 180.0, rear_seeds, params, solve_ik, pos_rot_to_se3)
    cnt_rear_real = _format_grid("3a. Rear az=180° with real URDF limits", res_rear_real)
    assert cnt_rear_real == 0, f"expected 0/25 behind base with real limits, got {cnt_rear_real}"

    # 3(b) Relax ONLY J1 limits to +-180 deg -> proves J1 +-160.4 deg was the blocker.
    model_j1_free = copy.deepcopy(model)
    model_j1_free.lowerPositionLimit[0] = -math.pi - 0.05
    model_j1_free.upperPositionLimit[0] = math.pi + 0.05
    res_rear_j1_free = _sweep_azimuth(
        model_j1_free, ee_id, 180.0, _build_general_seeds(math.pi), params, solve_ik, pos_rot_to_se3
    )
    cnt_rear_j1_free = _format_grid(
        "3b. Rear az=180° with J1 relaxed to ±180° (prints solved J1)", res_rear_j1_free, show_joint_idx=0
    )
    assert cnt_rear_j1_free == 25, f"expected 25/25 with J1 relaxed, got {cnt_rear_j1_free}"

    # 3(c) Backward shoulder ("反手") branch at J1 in [-30, +30] deg with J4/J5 relaxed -> proves |J4| > 90 deg needed.
    model_wrist_free = copy.deepcopy(model)
    model_wrist_free.lowerPositionLimit[0] = -math.radians(30.0)
    model_wrist_free.upperPositionLimit[0] = math.radians(30.0)
    model_wrist_free.lowerPositionLimit[3] = -math.pi
    model_wrist_free.upperPositionLimit[3] = math.pi
    model_wrist_free.lowerPositionLimit[4] = -math.pi
    model_wrist_free.upperPositionLimit[4] = math.pi
    back_shoulder_seeds = [
        np.array([0.0, 0.25, 2.55, +2.6, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.25, 2.55, -2.6, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.50, 2.20, +2.4, 0.2, 0.0], dtype=np.float64),
        np.array([0.0, 0.50, 2.20, -2.4, -0.2, 0.0], dtype=np.float64),
    ]
    res_flip_wrist_free = _sweep_azimuth(
        model_wrist_free, ee_id, 180.0, back_shoulder_seeds, params, solve_ik, pos_rot_to_se3
    )
    cnt_flip = _format_grid(
        "3c. Backward ('反手', |J1|<=30°) with J4/J5 unlocked (prints solved J4)",
        res_flip_wrist_free,
        show_joint_idx=3,
    )
    assert cnt_flip > 0, "expected unlocked-wrist backward IK to find at least some J4 angles"
    min_abs_j4 = min(abs(math.degrees(float(q[3]))) for ok, q in res_flip_wrist_free.values() if ok and q is not None)
    print(f"  Min required |J4| for backward top-down branch: {min_abs_j4:.1f}° (real URDF J4/J5 limit = ±89.95°)")
    assert min_abs_j4 > 90.0, f"expected |J4| > 90 deg, got {min_abs_j4}"

    # Verify with real J4/J5 limits and J1 restricted to [-30, +30]: 0/25.
    model_flip_real_wrist = copy.deepcopy(model)
    model_flip_real_wrist.lowerPositionLimit[0] = -math.radians(30.0)
    model_flip_real_wrist.upperPositionLimit[0] = math.radians(30.0)
    res_flip_real = _sweep_azimuth(
        model_flip_real_wrist, ee_id, 180.0, back_shoulder_seeds, params, solve_ik, pos_rot_to_se3
    )
    cnt_flip_real = sum(1 for ok, _ in res_flip_real.values() if ok)
    print(f"  Backward ('反手', |J1|<=30°) with real J4/J5 ±90° limits: {cnt_flip_real}/25")
    assert cnt_flip_real == 0, f"expected 0/25 with real wrist limits, got {cnt_flip_real}"

    # 3(d) After rotating base to face tabletop center -> az in [-90, +90] deg gives 25/25 each.
    print("\n=== 4. Rotated Base Front Workspace (real URDF limits, az in [-90°, +90°]) ===")
    for az_deg in (-90.0, -45.0, 0.0, 45.0, 90.0):
        j1_seed = -math.radians(az_deg)
        res_front = _sweep_azimuth(
            model, ee_id, az_deg, _build_general_seeds(j1_seed), params, solve_ik, pos_rot_to_se3
        )
        cnt_front = sum(1 for ok, _ in res_front.values() if ok)
        print(f"  az={az_deg:+6.1f}° (needs J1={-az_deg:+6.1f}°): {cnt_front}/25")
        assert cnt_front == 25, f"expected 25/25 at az={az_deg}, got {cnt_front}"

    print("\nALL J1 FLIP / REACHABILITY OFFLINE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
