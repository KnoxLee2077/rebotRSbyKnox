#!/usr/bin/env python3
"""Offline checks for G1 steepest short/long axis fallback and camera_ray fallback."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SDK_ROOT = PROJECT_ROOT.parent / "reBotArm_control_py"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if SDK_ROOT.is_dir() and str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from scripts.main import _ik_chain_for_plan  # noqa: E402
from utils.base_frame_grasp import build_base_frame_grasp  # noqa: E402
from utils.camera_utils import load_config  # noqa: E402
from utils.ordinary_grasp import GraspPose  # noqa: E402
from utils.transforms import pose6d_to_mat4  # noqa: E402


def _make_block_detection(
    obj_xyz_base: np.ndarray,
    *,
    short_dir_xy: np.ndarray,
    jaw_width_m: float,
    object_length_m: float,
) -> tuple[GraspPose, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a GraspPose + camera intrinsics/depth whose base short axis is `short_dir_xy`."""
    K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_cb = np.eye(4, dtype=np.float64)
    T_cb[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_cb[:3, 3] = np.array([float(obj_xyz_base[0]), float(obj_xyz_base[1]), 0.30], dtype=np.float64)

    depth_m = float(T_cb[2, 3] - obj_xyz_base[2])
    depth_mm = np.full((720, 1280), int(round(depth_m * 1000.0)), dtype=np.uint16)

    s_xy = np.asarray(short_dir_xy, dtype=np.float64).copy()
    s_xy[2] = 0.0
    s_xy /= max(float(np.linalg.norm(s_xy)), 1e-9)
    tcp_x_base = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    tcp_z_base = np.cross(tcp_x_base, s_xy)
    R_base = np.column_stack([tcp_x_base, s_xy, tcp_z_base])
    R_cam = T_cb[:3, :3].T @ R_base
    p_cam = np.linalg.inv(T_cb[:3, :3]) @ (np.asarray(obj_xyz_base, dtype=np.float64) - T_cb[:3, 3])

    grasp = GraspPose(
        class_name="orange rectangular block",
        conf=0.92,
        bbox_xyxy=(600, 320, 680, 400),
        center_px=(640, 360),
        position=p_cam,
        rotation=R_cam,
        tcp_rotation=R_cam,
        jaw_width_m=float(jaw_width_m),
        object_length_m=float(object_length_m),
        angle_deg=0.0,
        rect_points=np.array([[620, 340], [660, 340], [660, 380], [620, 380]], dtype=np.float32),
        short_edge_points=np.array([[640, 340], [640, 380]], dtype=np.float32),
        valid_depth_pixels=500,
        rejected_reason=None,
        mask=None,
    )
    return grasp, depth_mm, K, T_cb


def main() -> int:
    cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
    ready_cfg = cfg["robot"]["ready_pose"]
    gcfg = cfg["grasp_pipeline"]["grasp"]
    ik_check, q_seed = _ik_chain_for_plan(None, ready_cfg)

    common = dict(
        approach_mode="steepest",
        measure_mode="center_pixel",
        pregrasp_offset_m=float(gcfg.get("pregrasp_offset_m", 0.08)),
        insertion_depth_m=float(gcfg.get("insertion_depth_m", 0.026)),
        table_z_m=float(gcfg.get("table_z_m", 0.0)),
        min_base_z_m=float(gcfg.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(gcfg.get("fingertip_clearance_m", 0.005)),
        ik_check=ik_check,
        q_seed=q_seed,
        steepest_max_tilt_deg=float(gcfg.get("steepest_max_tilt_deg", 40.0)),
        steepest_step_deg=float(gcfg.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(gcfg.get("steepest_square_ratio", 1.3)),
    )

    # 1. Block at (0.439, -0.145, 0.035), radial short edge (0 deg vs J1), jaw=0.035, len=0.067
    p_target = np.array([0.439, -0.145, 0.035], dtype=np.float64)
    az = math.atan2(p_target[1], p_target[0])
    radial_xy = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
    grasp_rect, depth_mm, K, T_cb = _make_block_detection(
        p_target, short_dir_xy=radial_xy, jaw_width_m=0.035, object_length_m=0.067
    )

    # 1a. Before-fix behavior (long axis excluded): rejected when fallback="reject"
    g_old, _, info_old = build_base_frame_grasp(
        grasp_rect, depth_mm, K, T_cb, **common, steepest_max_open_m=0.050, steepest_fallback="reject"
    )
    assert g_old is None and "rejected" in info_old, f"expected short-only reject, got {info_old}"
    print("[PASS] radial short-edge only is rejected as baseline")

    # 1b. After fix (steepest_max_open_m=0.075): falls onto long axis with tilt <= 15 deg and level fingers
    g_long, p_long, info_long = build_base_frame_grasp(
        grasp_rect, depth_mm, K, T_cb, **common, steepest_max_open_m=0.075, steepest_fallback="reject"
    )
    assert g_long is not None and p_long is not None, f"expected long-axis hit, got {info_long}"
    assert info_long["open_axis"] == "long", f"expected open_axis='long', got {info_long['open_axis']}"
    assert info_long["tilt_deg"] <= 15.0, f"expected tilt <= 15 deg, got {info_long['tilt_deg']}"
    tool_y_z = abs(float(pose6d_to_mat4(*g_long)[2, 1]))
    assert tool_y_z < 1e-6, f"expected level fingers (|tool_y.z| < 1e-6), got {tool_y_z}"
    print(f"[PASS] radial short-edge recovered via long axis: tilt={info_long['tilt_deg']} deg")

    # 2. Too long (> 0.075 m) and short unreachable: fallback="reject" -> None, fallback="camera_ray" -> pose
    grasp_too_long, depth_tl, K_tl, T_tl = _make_block_detection(
        p_target, short_dir_xy=radial_xy, jaw_width_m=0.035, object_length_m=0.082
    )
    g_rej, p_rej, info_rej = build_base_frame_grasp(
        grasp_too_long, depth_tl, K_tl, T_tl, **common, steepest_max_open_m=0.075, steepest_fallback="reject"
    )
    assert g_rej is None and p_rej is None and "rejected" in info_rej
    print("[PASS] fallback='reject' returns (None, None) when both axes unavailable")

    # This case checks the camera_ray fallback mechanics, not the reach gate
    # (the block sits at 0.462 m, beyond the default 0.45 m fallback cap added
    # later — that gate itself is covered by reach_safety_offline_check).
    g_fb, p_fb, info_fb = build_base_frame_grasp(
        grasp_too_long, depth_tl, K_tl, T_tl, **common, steepest_max_open_m=0.075,
        steepest_fallback="camera_ray", fallback_max_reach_m=0.0
    )
    assert g_fb is not None and p_fb is not None
    assert info_fb.get("fallback") == "camera_ray"
    assert info_fb.get("fallback_reason")
    print("[PASS] fallback='camera_ray' returns valid pose and fallback metadata")

    # 3. Existing steepest behaviors stay intact:
    # 3a. Tangential short edge at (0.439, -0.145, 0.035) keeps open_axis="short"
    tang_xy = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
    grasp_tang, d_t, K_t, T_t = _make_block_detection(
        p_target, short_dir_xy=tang_xy, jaw_width_m=0.035, object_length_m=0.067
    )
    g_t, _, info_t = build_base_frame_grasp(
        grasp_tang, d_t, K_t, T_t, **common, steepest_max_open_m=0.075, steepest_fallback="reject"
    )
    assert g_t is not None and info_t["open_axis"] == "short" and info_t["tilt_deg"] <= 15.0

    # 3b. Diagonal 45 deg where short & long tie at minimal tilt keeps "short" first (not reordered by outward sort)
    diag_xy = np.array([math.cos(az + math.pi / 4.0), math.sin(az + math.pi / 4.0), 0.0], dtype=np.float64)
    grasp_diag, d_d, K_d, T_d = _make_block_detection(
        p_target, short_dir_xy=diag_xy, jaw_width_m=0.035, object_length_m=0.067
    )
    g_d, _, info_d = build_base_frame_grasp(
        grasp_diag, d_d, K_d, T_d, **common, steepest_max_open_m=0.075, steepest_fallback="reject"
    )
    assert g_d is not None and info_d["open_axis"] == "short"

    # 3c. Near-workspace interior radial short edge keeps "short" at 0 deg tilt
    p_mid = np.array([0.33, -0.11, 0.035], dtype=np.float64)
    az_m = math.atan2(p_mid[1], p_mid[0])
    grasp_mid, d_m, K_m, T_m = _make_block_detection(
        p_mid,
        short_dir_xy=np.array([math.cos(az_m), math.sin(az_m), 0.0]),
        jaw_width_m=0.035,
        object_length_m=0.067,
    )
    g_m, _, info_m = build_base_frame_grasp(
        grasp_mid, d_m, K_m, T_m, **common, steepest_max_open_m=0.075, steepest_fallback="reject"
    )
    assert g_m is not None and info_m["open_axis"] == "short" and info_m["tilt_deg"] == 0.0

    # 3d. Near-square radial block (ratio < 1.3) keeps outward-sorted long-axis behavior
    grasp_sq, d_sq, K_sq, T_sq = _make_block_detection(
        p_target, short_dir_xy=radial_xy, jaw_width_m=0.045, object_length_m=0.052
    )
    g_sq, _, info_sq = build_base_frame_grasp(
        grasp_sq, d_sq, K_sq, T_sq, **common, steepest_max_open_m=0.075, steepest_fallback="reject"
    )
    assert g_sq is not None and info_sq["open_axis"] == "long" and info_sq["tilt_deg"] <= 15.0

    print("[PASS] existing steepest expectations preserved")
    print("ALL IK STEEPEST OFFLINE CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
