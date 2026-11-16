# Restored from backup/pre-purge-20261107:scripts/rs_kinematics/mapping.py (verbatim).
"""Motor angle <-> model angle conversion, centralised in one module.

Current status: MODEL-SIDE ASSUMPTION — HARDWARE UNVERIFIED. Identity mapping
(sign=+1, offset=0 on all six joints) is only consistent with what we have
seen so far (encoders zeroed at folded rest matching URDF q=0; teach data
directions look compatible). It has NOT been measured on the real arm, so
IK output q_solution must be treated as MODEL angles — never as a motor
command — until the per-joint direction/offset is physically confirmed.
Nothing here writes zero or touches motors.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import ARM_JOINTS

# Per-joint: q_model = sign * q_motor + offset. Identity today; a field
# measurement that finds e.g. joint3 inverted changes one table, once.
SIGN = np.ones(6)
OFFSET = np.zeros(6)

MAPPING_STATUS = ('identity (model-side assumption — hardware unverified; '
                  'q_solution is model angles, not a motor command)')


@dataclass(frozen=True)
class MapReport:
    joints: tuple
    sign: tuple
    offset: tuple
    status: str


def motor_to_model(q_motor) -> np.ndarray:
    q = np.asarray(q_motor, float)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise ValueError('motor angles must be 6 finite numbers')
    return SIGN * q + OFFSET


def model_to_motor(q_model) -> np.ndarray:
    q = np.asarray(q_model, float)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise ValueError('model angles must be 6 finite numbers')
    return (q - OFFSET) / SIGN


def report() -> MapReport:
    return MapReport(joints=ARM_JOINTS, sign=tuple(SIGN),
                     offset=tuple(OFFSET), status=MAPPING_STATUS)
