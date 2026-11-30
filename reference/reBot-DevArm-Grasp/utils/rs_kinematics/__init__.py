# Restored subset of backup/pre-purge-20261107:scripts/rs_kinematics/.
# Only model and collision were kept (solve/mapping removed in 20261130-03 T1).
"""Offline FK/collision model for the reBot RS. Pure compute, zero hardware."""
from .collision import CollisionModel, CollisionReport, Scene, check_configuration
from .model import (ARM_JOINTS, BASE_FRAME, FLANGE_FRAME, TCP_FRAME,
                    RobotModel)
