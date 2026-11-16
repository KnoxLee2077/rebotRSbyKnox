# Restored subset of backup/pre-purge-20261107:scripts/rs_kinematics/.
# Only model/mapping/solve/collision were taken (grasp/path/handeye were not
# needed by utils/ik_candidates); see each file header for adaptations.
"""Offline FK/IK/validation for the reBot RS. Pure compute, zero hardware.

Public API:
    fk(robot, q6, tcp_frame)              -> 4x4 base_link->TCP
    solve_ik(robot, target, q_seed, ...)  -> IkResult
    solve_ik_candidates(...)              -> IkCandidateSet (multi-seed)
    check_configuration(robot, q6, scene) -> (status, detail, report)
"""
from .collision import CollisionModel, CollisionReport, Scene, check_configuration
from .mapping import model_to_motor, motor_to_model, report
from .model import (ARM_JOINTS, BASE_FRAME, FLANGE_FRAME, TCP_FRAME,
                    RobotModel)
from .solve import (IkCandidate, IkCandidateSet, IkResult, PoseTarget,
                    SINGULAR_EPS, TASK_POS_SCALE_M, fk, solve_ik,
                    solve_ik_candidates, task_jacobian,
                    target_from_xyz_quat, target_from_xyz_rpy)
