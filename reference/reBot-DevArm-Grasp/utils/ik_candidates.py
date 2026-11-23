"""--IK multi-candidate grasp planning facade.

Implementation split (2026-11-16) into utils/ik_geometry.py (templates,
block frame, finger/grasp geometry), utils/arm_planner.py (private
pinocchio IK/FK + trajectory generation/verification) and
utils/ik_plan.py (scoring + candidate planning + plan_all). This file
only re-exports every public and private top-level name so existing
``ikc.*`` / ``from utils.ik_candidates import *`` callers are unchanged.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from dataclasses import asdict, dataclass, field  # noqa: F401  — ik_sweep_offline_check uses ikc.asdict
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
        PlanParams, ScorePolicy, _margin_norm, EXEC_SEGS, _route_stats,
        score_terms, score_total, _coarse_terms, _coarse_total,
        _sign_variants, build_block_scene, COL_BLOCK_MODE, plan_lift,
        GraspCandidate, _sweep_values, CandidateSource,
        TemplateSweepSource, candidate_by_key, plan_candidate, plan_group,
        collapse_templates, plan_all, jsonable_candidate,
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
        PlanParams, ScorePolicy, _margin_norm, EXEC_SEGS, _route_stats,
        score_terms, score_total, _coarse_terms, _coarse_total,
        _sign_variants, build_block_scene, COL_BLOCK_MODE, plan_lift,
        GraspCandidate, _sweep_values, CandidateSource,
        TemplateSweepSource, candidate_by_key, plan_candidate, plan_group,
        collapse_templates, plan_all, jsonable_candidate,
    )

__all__ = [
    # module attrs kept for backward compatibility
    "math", "cv2", "np", "asdict", "dataclass", "field",
    "Any", "Callable", "Optional", "Sequence",
    # utils/ik_geometry.py
    "DEFAULT_TEMPLATES", "IKTemplate", "load_templates",
    "_unit", "_rotz", "_axis_angle_deg", "_top_cloud_base",
    "measure_block_frame", "FingerGeom", "compose_grasp_pose",
    # utils/arm_planner.py
    "MotionLimits", "ArmPlanner", "_min_jerk",
    "_reverse_stage_marks", "_horiz_angle_deg", "_rot_err_deg",
    "pose_error", "shifted",
    # utils/ik_plan.py
    "PlanParams", "ScorePolicy", "_margin_norm", "EXEC_SEGS",
    "_route_stats", "score_terms", "score_total", "_coarse_terms",
    "_coarse_total", "_sign_variants", "build_block_scene",
    "COL_BLOCK_MODE", "plan_lift", "GraspCandidate", "_sweep_values",
    "CandidateSource", "TemplateSweepSource", "candidate_by_key",
    "plan_candidate", "plan_group", "collapse_templates", "plan_all",
    "jsonable_candidate",
]
