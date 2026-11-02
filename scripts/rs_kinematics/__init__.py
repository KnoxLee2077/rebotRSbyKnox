"""Offline FK/IK/validation for the reBot RS. Pure compute, zero hardware.

Public API:
    fk(robot, q6, tcp_frame)              -> 4x4 base_link->TCP
    solve_ik(robot, target, q_seed, ...)  -> IkResult
    check_configuration(robot, q6, scene) -> (status, detail, report)
    t_base_camera(robot, q6, hand_eye)    -> 4x4 or None
"""
from .collision import CollisionModel, CollisionReport, Scene, check_configuration
from .grasp import (APPROACH_PRESETS, ApproachSpec, GraspCandidate,
                    GraspPlan, GraspPolicy, RouteCheck, check_route,
                    evaluate_grasp, plan_to_dict, state_key,
                    wrist_visibility)
from .handeye import (CameraConversion, HandEye, camera_point_to_base,
                      load_hand_eye, t_base_camera)
from .mapping import model_to_motor, motor_to_model, report
from .model import (ARM_JOINTS, BASE_FRAME, FLANGE_FRAME, TCP_FRAME,
                    RobotModel)
from .path import PathCheckResult, PathViolation, check_path
from .solve import (IkCandidate, IkCandidateSet, IkResult, PoseTarget, fk,
                    solve_ik, solve_ik_candidates, target_from_xyz_quat,
                    target_from_xyz_rpy)
