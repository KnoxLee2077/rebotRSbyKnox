"""Hand-eye calibration quality & joint-offset facade (20261130-03 T8).

Preserves every historical import target on utils.handeye_verify by
re-exporting L3 helpers from utils.handeye_solvers and
utils.joint_offset_calib.
"""

from __future__ import annotations

from utils.handeye_solvers import (  # noqa: F401
    _so3_angle_deg,
    ax_xb_residuals,
    detect_aruco_with_corners,
    enable_aruco_subpix,
    marker_scatter_stats,
    per_sample_marker_errors,
    refine_hand_eye,
    rgb_vs_depth_normal_angle_deg,
    solve_and_refine_hand_eye,
    solve_hand_eye_multi,
)
from utils.joint_offset_calib import (  # noqa: F401
    analyze_single_axis_backlash,
    apply_vision_joint_offset,
    diagnose_handeye_zero_offset,
    fit_depth_plane_cam,
    solve_joint_offset_and_hand_eye,
)
