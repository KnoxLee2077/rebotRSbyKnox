"""Offline check for reach safety: J1 reachability, max reach limit, and safe duration.

Verifies Task 1-4 requirements from 2026-11-14 task book:
1. J1 needed angle sign & empirical parity (< 2° error against real robot readings).
2. J1 range filtering (out-of-range candidate exclusion, mixed selection, zero move_to_traj).
3. Distance limit (0.487 m rejected, 0.40 m accepted, no fallback to camera_ray beyond max_reach).
   2026-11-14 extension: split selection/fallback caps — 0.70 m selection cap
   accepts 0.60 m and drops 0.72 m; a 0.68 m candidate unsolvable under the
   40 deg tilt cap rejects instead of falling back to camera_ray beyond
   fallback_max_reach_m=0.45, and solves with a horizontal open axis under
   the 60 deg cap; max_reach_m=0 disables the distance filter entirely.
4. Safe duration planning (scaling to keep peak joint velocity <= 0.9 rad/s, nominal preserved for short moves, None on IK failure).
5. Regression test for legacy select_grasp_within_reach call signature.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SDK_ROOT = ROOT.parent / "reBotArm_control_py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if SDK_ROOT.is_dir() and str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from scripts import main as main_mod
from utils.base_frame_grasp import (
    build_base_frame_grasp,
    j1_needed_rad,
    j1_reach_margin_rad,
    resolve_reach_limits,
    select_grasp_within_reach,
)
from utils.smooth_motion import plan_safe_duration
from utils.transforms import pose6d_to_mat4


class MockGrasp:
    """Mock detection grasp pose for offline candidate filtering tests."""

    def __init__(
        self,
        position: Any,
        conf: float = 0.85,
        class_name: str = "red block",
        jaw_width_m: float = 0.04,
        is_valid: bool = True,
        rotation: Optional[np.ndarray] = None,
        tcp_rotation: Optional[np.ndarray] = None,
    ) -> None:
        self.position = np.asarray(position, dtype=np.float64)
        self.conf = float(conf)
        self.class_name = str(class_name)
        self.jaw_width_m = float(jaw_width_m)
        self.object_length_m = 0.05
        self.is_valid = bool(is_valid)
        self.angle_deg = 0.0
        self.center_px = (320, 240)
        self.bbox_xyxy = [280, 200, 360, 280]
        self.valid_depth_pixels = 500
        self.mask = np.ones((10, 10), dtype=np.uint8)
        self.rotation = np.eye(3) if rotation is None else rotation
        self.tcp_rotation = np.eye(3) if tcp_rotation is None else tcp_rotation


class MockControllerWithMoveLog:
    """Mock controller recording move_to_traj calls."""

    def __init__(self) -> None:
        self._n = 6
        self._running = True
        self.move_calls: list[dict[str, Any]] = []

    def move_to_traj(self, x: float, y: float, z: float, roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0, duration: float = 2.0) -> bool:
        self.move_calls.append({
            "xyz": (x, y, z),
            "rpy": (roll, pitch, yaw),
            "duration": duration,
        })
        return True


def test_j1_sign_verification() -> None:
    """Verify J1 angle calculation sign against empirical real-robot data."""
    print("Running test_j1_sign_verification...")
    # Data point 1: J1 = +54.91°, ready pos = (0.172, -0.246)
    q1_1 = j1_needed_rad((0.172, -0.246))
    deg1 = math.degrees(q1_1)
    err1 = abs(deg1 - 54.91)
    print(f"  Point 1: measured=+54.91°, computed={deg1:+.2f}°, err={err1:.3f}°")
    assert err1 < 2.0, f"Point 1 error {err1}° exceeds 2° tolerance"

    # Data point 2: J1 = +97.96°, ready pos = (-0.042, -0.296)
    q1_2 = j1_needed_rad((-0.042, -0.296))
    deg2 = math.degrees(q1_2)
    err2 = abs(deg2 - 97.96)
    print(f"  Point 2: measured=+97.96°, computed={deg2:+.2f}°, err={err2:.3f}°")
    assert err2 < 2.0, f"Point 2 error {err2}° exceeds 2° tolerance"
    print("  -> PASS: J1 sign and parity verified (< 2° error)")


def test_j1_range_filtering() -> None:
    """Verify J1 range filtering: out-of-range candidate rejected, reachable kept, mixed picks reachable."""
    print("Running test_j1_range_filtering...")
    T_cam2base = np.eye(4, dtype=np.float64)
    j1_limits = (-2.8, 2.8)  # ±160.43°
    j1_margin_rad = math.radians(10.0)

    # 1. Object at (-0.485, -0.044): azimuth ~ -175°, required J1 ~ +175° (beyond +160.4°)
    cand_unreachable = MockGrasp([-0.485, -0.044, 0.04], conf=0.95)
    needed_deg = math.degrees(j1_needed_rad((-0.485, -0.044)))
    margin = j1_reach_margin_rad((-0.485, -0.044), j1_limits[0], j1_limits[1])
    assert abs(needed_deg - 174.8) < 1.0, f"Unexpected needed J1 {needed_deg}"
    assert margin < 0, f"Margin {margin} should be negative (outside ±160.4°)"

    best, reach, dropped = select_grasp_within_reach(
        [cand_unreachable],
        T_cam2base,
        max_reach_m=0.55,
        j1_limits=j1_limits,
        j1_margin_rad=j1_margin_rad,
    )
    assert best is None, "Out-of-range candidate should be excluded"
    assert dropped == 1

    # 2. Object at (0.30, -0.25): reachable
    cand_reachable = MockGrasp([0.30, -0.25, 0.04], conf=0.75)
    margin_ok = j1_reach_margin_rad((0.30, -0.25), j1_limits[0], j1_limits[1])
    assert margin_ok > j1_margin_rad, f"Margin {margin_ok} should exceed 10°"

    best_ok, reach_ok, dropped_ok = select_grasp_within_reach(
        [cand_reachable],
        T_cam2base,
        max_reach_m=0.55,
        j1_limits=j1_limits,
        j1_margin_rad=j1_margin_rad,
    )
    assert best_ok is cand_reachable, "Reachable candidate should be kept"
    assert dropped_ok == 0

    # 3. Mixed candidates: unreachable has higher confidence (0.95 vs 0.75), but reachable must be selected
    best_mixed, _, dropped_mixed = select_grasp_within_reach(
        [cand_unreachable, cand_reachable],
        T_cam2base,
        max_reach_m=0.55,
        j1_limits=j1_limits,
        j1_margin_rad=j1_margin_rad,
    )
    assert best_mixed is cand_reachable, "Mixed candidates must pick the reachable one"
    assert dropped_mixed == 1

    # 4. Confirm zero move_to_traj when candidate is excluded
    ctrl = MockControllerWithMoveLog()
    # If all candidates are excluded, main's G handler continues without calling move_to_traj
    candidates = [cand_unreachable]
    best_filt, _, _ = select_grasp_within_reach(
        candidates, T_cam2base, max_reach_m=0.55, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad
    )
    if best_filt is None:
        pass  # main loop executes continue, 0 move_to_traj calls
    else:
        ctrl.move_to_traj(0, 0, 0)
    assert len(ctrl.move_calls) == 0, "Zero move_to_traj calls allowed on J1 out of range"
    print("  -> PASS: J1 range filtering and zero motion verified")


def test_distance_limits_and_fallback() -> None:
    """Verify distance limit 0.45 m: 0.487 m rejected, 0.40 m accepted, no fallback to camera_ray beyond max_reach."""
    print("Running test_distance_limits_and_fallback...")
    T_cam2base = np.eye(4, dtype=np.float64)
    cand_far = MockGrasp([0.487, 0.0, 0.04], conf=0.90)
    cand_near = MockGrasp([0.40, 0.0, 0.04], conf=0.90)

    best_far, _, dropped_far = select_grasp_within_reach([cand_far], T_cam2base, max_reach_m=0.45)
    assert best_far is None, "0.487 m candidate must be rejected when max_reach_m = 0.45"
    assert dropped_far == 1

    best_near, _, dropped_near = select_grasp_within_reach([cand_near], T_cam2base, max_reach_m=0.45)
    assert best_near is cand_near, "0.40 m candidate must be accepted when max_reach_m = 0.45"
    assert dropped_near == 0

    # Test fallback_max_reach_m in build_base_frame_grasp
    # When steepest fails on an object beyond max_reach_m (0.487 m), it must NOT fall back to camera_ray
    ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0}
    ik_check, q_seed = main_mod._ik_chain_for_plan(None, ready_cfg)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth_dummy = np.full((480, 640), 500, dtype=np.uint16)

    # Candidate at (-0.485, -0.044) has distance 0.487 m; steepest fails due to J1 limit
    cand_unreach_far = MockGrasp([-0.485, -0.044, 0.04], conf=0.90)
    g6d_far, p6d_far, info_far = build_base_frame_grasp(
        cand_unreach_far,
        depth_dummy,
        K,
        T_cam2base,
        approach_mode="steepest",
        ik_check=ik_check,
        q_seed=q_seed,
        max_reach_m=0.45,
        fallback_max_reach_m=0.45,
    )
    assert g6d_far is None, "Beyond max_reach object must be rejected when steepest fails"
    assert info_far.get("fallback") != "camera_ray", "Must NOT fall back to camera_ray when distance > fallback_max_reach_m"

    # In contrast, when within reach (0.30 m) and steepest fails, camera_ray fallback is allowed
    cand_near_fail = MockGrasp([0.30, 0.0, 0.04], conf=0.90)
    g6d_near_fb, p6d_near_fb, info_near_fb = build_base_frame_grasp(
        cand_near_fail,
        depth_dummy,
        K,
        T_cam2base,
        approach_mode="steepest",
        ik_check=lambda *args: None,  # force steepest attitude search to fail
        q_seed=q_seed,
        max_reach_m=0.45,
        fallback_max_reach_m=0.45,
    )
    assert g6d_near_fb is not None, "Within-reach candidate should fall back to camera_ray"
    assert info_near_fb.get("fallback") == "camera_ray"

    # --- 2026-11-14 far-reach extension: split max_reach / fallback_max_reach ---
    # Selection cap opens to 0.70 m while the camera_ray fallback stays at 0.45 m.
    cand_060 = MockGrasp([0.60, 0.0, 0.04], conf=0.90)
    cand_072 = MockGrasp([0.72, 0.0, 0.04], conf=0.90)
    best_70, reach_70, dropped_70 = select_grasp_within_reach(
        [cand_060, cand_072], T_cam2base, max_reach_m=0.70
    )
    assert best_70 is cand_060, "0.60 m candidate must be selected when max_reach_m = 0.70"
    assert math.isclose(reach_70, 0.60, abs_tol=1e-6)
    assert dropped_70 == 1, "0.72 m candidate must be dropped when max_reach_m = 0.70"

    # max_reach_m = 0 means unlimited: nothing is dropped, not even 0.72 m.
    best_unl, _, dropped_unl = select_grasp_within_reach(
        [cand_060, cand_072], T_cam2base, max_reach_m=0.0
    )
    assert best_unl is not None and dropped_unl == 0, "max_reach_m=0 must not drop any candidate"

    # 0.68 m tangential short axis: unsolvable under the 40 deg tilt cap
    # (needs ~45 deg), and beyond fallback_max_reach_m -> must reject without
    # falling back to camera_ray. Under the 60 deg cap it solves with level
    # fingertips (horizontal open axis).
    cand_068 = MockGrasp([0.68, 0.0, 0.035], conf=0.90, jaw_width_m=0.035)
    cand_068.object_length_m = 0.067
    g6d_068_40, p6d_068_40, info_068_40 = build_base_frame_grasp(
        cand_068,
        depth_dummy,
        K,
        T_cam2base,
        approach_mode="steepest",
        ik_check=ik_check,
        q_seed=q_seed,
        steepest_max_tilt_deg=40.0,
        max_reach_m=0.70,
        fallback_max_reach_m=0.45,
    )
    assert g6d_068_40 is None, "0.68 m candidate unsolvable at 40 deg cap must return None"
    assert info_068_40.get("fallback") != "camera_ray", (
        "Beyond fallback_max_reach_m must NOT fall back to camera_ray"
    )
    assert info_068_40.get("rejected"), "Rejected candidate must carry a reason"

    g6d_068_60, p6d_068_60, info_068_60 = build_base_frame_grasp(
        cand_068,
        depth_dummy,
        K,
        T_cam2base,
        approach_mode="steepest",
        ik_check=ik_check,
        q_seed=q_seed,
        steepest_max_tilt_deg=60.0,
        max_reach_m=0.70,
        fallback_max_reach_m=0.45,
    )
    assert g6d_068_60 is not None, "0.68 m candidate must solve under the 60 deg cap"
    assert info_068_60.get("tilt_deg", 999.0) <= 60.0, f"Solved tilt {info_068_60.get('tilt_deg')} exceeds 60 deg"
    assert info_068_60.get("open_axis") in ("short", "long"), f"Unexpected open_axis {info_068_60.get('open_axis')}"
    tool_y_z = abs(float(pose6d_to_mat4(*g6d_068_60)[2, 1]))
    assert tool_y_z < 1e-6, f"Open axis must be horizontal (|tool_y.z| < 1e-6), got {tool_y_z}"

    # 0.60 m under split caps (max_reach 0.70 / fallback 0.45): steepest solves,
    # so the tighter fallback cap must not cause a reject.
    cand_060_solve = MockGrasp([0.60, 0.0, 0.035], conf=0.90, jaw_width_m=0.035)
    cand_060_solve.object_length_m = 0.067
    g6d_060, _, info_060 = build_base_frame_grasp(
        cand_060_solve,
        depth_dummy,
        K,
        T_cam2base,
        approach_mode="steepest",
        ik_check=ik_check,
        q_seed=q_seed,
        steepest_max_tilt_deg=40.0,
        max_reach_m=0.70,
        fallback_max_reach_m=0.45,
    )
    assert g6d_060 is not None, "0.60 m must solve under max_reach 0.70 / fallback 0.45"
    assert info_060.get("fallback") != "camera_ray"
    print("  -> PASS: Distance limit (0.487m rejected, 0.40m accepted) and no camera_ray fallback verified")
    print("  -> PASS: 0.70m selection cap, 0.68m fallback-denied reject, 60deg solve, max_reach_m=0 unlimited")


def test_safe_duration_scaling() -> None:
    """Verify plan_safe_duration scales duration to bound peak joint velocity <= 0.9 rad/s."""
    print("Running test_safe_duration_scaling...")
    ready_cfg = {"x": 0.25, "y": 0.0, "z": 0.35, "roll": 0.0, "pitch": 0.7, "yaw": 0.0}
    ik_check, q_seed = main_mod._ik_chain_for_plan(None, ready_cfg)

    # 1. From ready to 0.45 m pregrasp
    T_start = pose6d_to_mat4(0.25, 0.0, 0.35, 0.0, 0.7, 0.0)
    T_goal_45 = pose6d_to_mat4(0.45, 0.0, 0.12, 0.0, 0.7, 0.0)

    dur, info = plan_safe_duration(
        ik_check, q_seed, T_start, T_goal_45,
        nominal_s=2.0, max_joint_vel=0.9, n_samples=20,
    )
    assert dur is not None, "IK chain along path to 0.45m pregrasp must succeed"
    assert dur >= 2.0, f"Duration {dur} should be >= nominal 2.0s"
    assert info["max_joint_vel_final"] <= 0.9001, f"Peak joint velocity {info['max_joint_vel_final']} exceeds 0.9 rad/s"
    print(f"  Pregrasp move duration: nominal=2.0s -> planned={dur:.2f}s, worst joint={info['worst_joint_name']}, "
          f"peak vel: {info['max_joint_vel_nominal']:.2f} -> {info['max_joint_vel_final']:.2f} rad/s")

    # 2. Short move preserves nominal_s
    T_short = pose6d_to_mat4(0.251, 0.0, 0.350, 0.0, 0.7, 0.0)
    dur_short, info_short = plan_safe_duration(
        ik_check, q_seed, T_start, T_short,
        nominal_s=2.0, max_joint_vel=0.9, n_samples=20,
    )
    assert dur_short == 2.0, f"Short move duration {dur_short} should equal nominal 2.0s"
    assert info_short["extended"] is False, "Short move should not be extended"

    # 3. Unreachable midpoint returns None
    T_unreachable = pose6d_to_mat4(0.25, 0.0, 5.0, 0.0, 0.7, 0.0)
    dur_unreach, info_unreach = plan_safe_duration(
        ik_check, q_seed, T_start, T_unreachable,
        nominal_s=2.0, max_joint_vel=0.9, n_samples=20,
    )
    assert dur_unreach is None, "Unreachable target must return duration None"
    assert "error" in info_unreach, "info must report IK error"
    print("  -> PASS: Safe duration scaling, nominal retention, and IK failure return verified")


def test_select_grasp_within_reach_backward_compatibility() -> None:
    """Verify that legacy select_grasp_within_reach call produces identical results."""
    print("Running test_select_grasp_within_reach_backward_compatibility...")
    T_cam2base = np.eye(4, dtype=np.float64)
    g1 = MockGrasp([0.20, 0.0, 0.04], conf=0.90)
    g2 = MockGrasp([0.35, 0.0, 0.04], conf=0.88)
    g3 = MockGrasp([0.60, 0.0, 0.04], conf=0.92)

    # Legacy call with 3 positional arguments
    best, reach, dropped = select_grasp_within_reach([g1, g2, g3], T_cam2base, 0.45)
    assert best is g1
    assert math.isclose(reach, 0.20, abs_tol=1e-6)
    assert dropped == 1  # g3 at 0.60m dropped
    print("  -> PASS: Legacy call signature fully backward compatible")


def test_reach_limit_resolution() -> None:
    """Config-reading layer (R1): the resolver main.py calls for
    grasp_cfg["max_reach_m"] / ["fallback_max_reach_m"]."""
    print("Running test_reach_limit_resolution...")
    # The R1 bug: max_reach_m=0 (unlimited) + absent fallback key used to
    # produce fallback=0 = unlimited camera_ray at ANY distance.
    sel, fb = resolve_reach_limits(0, None)
    assert sel == 0.0 and math.isclose(fb, 0.45), (sel, fb)
    # Explicit keys pass through untouched.
    sel, fb = resolve_reach_limits(0.70, 0.45)
    assert math.isclose(sel, 0.70) and math.isclose(fb, 0.45), (sel, fb)
    sel, fb = resolve_reach_limits(0, 0.20)
    assert sel == 0.0 and math.isclose(fb, 0.20), (sel, fb)
    # Missing/null max_reach -> 0.45 default on both caps.
    sel, fb = resolve_reach_limits(None, None)
    assert math.isclose(sel, 0.45) and math.isclose(fb, 0.45), (sel, fb)
    # Legacy shrink behaviour for finite selections below 0.45.
    sel, fb = resolve_reach_limits(0.30, None)
    assert math.isclose(sel, 0.30) and math.isclose(fb, 0.30), (sel, fb)
    sel, fb = resolve_reach_limits(0.70, None)
    assert math.isclose(sel, 0.70) and math.isclose(fb, 0.45), (sel, fb)
    print("  -> PASS: max_reach_m=0 no longer makes camera_ray fallback unlimited")


def main() -> int:
    test_j1_sign_verification()
    test_j1_range_filtering()
    test_distance_limits_and_fallback()
    test_safe_duration_scaling()
    test_select_grasp_within_reach_backward_compatibility()
    test_reach_limit_resolution()
    print("\nALL 6 REACH SAFETY OFFLINE CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
