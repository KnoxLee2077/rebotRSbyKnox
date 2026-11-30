"""Grasp candidate geometry, arm planner, and scoring facade.

Implementation split (2026-11-16) into utils/ik_geometry.py (templates,
block frame, finger/grasp geometry), utils/arm_planner.py (private
pinocchio IK/FK + trajectory generation/verification) and
utils/ik_plan.py (scoring + candidate generation).
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from dataclasses import asdict, dataclass, field  # noqa: F401
from typing import Any, Callable, Optional, Sequence  # noqa: F401

try:
    from .ik_geometry import (
        DEFAULT_TEMPLATES, IKTemplate, load_templates,
        _unit, _rotz, _axis_angle_deg, _top_cloud_base,
        measure_block_frame, FingerGeom, compose_grasp_pose,
    )
    from .arm_planner import (
        MotionLimits, ArmPlanner, _min_jerk,
        _reverse_stage_marks, _horiz_angle_deg, _rot_err_deg,
        pose_error, shifted,
    )
    from .ik_plan import (
        ScorePolicy, _margin_norm, score_total,
        _sign_variants, build_block_scene,
        GraspCandidate, _sweep_values, CandidateSource,
        TemplateSweepSource,
    )
except ImportError:  # pragma: no cover - flat import when run from utils/
    from ik_geometry import (
        DEFAULT_TEMPLATES, IKTemplate, load_templates,
        _unit, _rotz, _axis_angle_deg, _top_cloud_base,
        measure_block_frame, FingerGeom, compose_grasp_pose,
    )
    from arm_planner import (
        MotionLimits, ArmPlanner, _min_jerk,
        _reverse_stage_marks, _horiz_angle_deg, _rot_err_deg,
        pose_error, shifted,
    )
    from ik_plan import (
        ScorePolicy, _margin_norm, score_total,
        _sign_variants, build_block_scene,
        GraspCandidate, _sweep_values, CandidateSource,
        TemplateSweepSource,
    )

__all__ = [
    "math", "cv2", "np", "asdict", "dataclass", "field",
    "Any", "Callable", "Optional", "Sequence",
    "DEFAULT_TEMPLATES", "IKTemplate", "load_templates",
    "_unit", "_rotz", "_axis_angle_deg", "_top_cloud_base",
    "measure_block_frame", "FingerGeom", "compose_grasp_pose",
    "MotionLimits", "ArmPlanner", "_min_jerk",
    "_reverse_stage_marks", "_horiz_angle_deg", "_rot_err_deg",
    "pose_error", "shifted",
    "ScorePolicy", "_margin_norm", "score_total",
    "_sign_variants", "build_block_scene",
    "GraspCandidate", "_sweep_values",
    "CandidateSource", "TemplateSweepSource",
]
