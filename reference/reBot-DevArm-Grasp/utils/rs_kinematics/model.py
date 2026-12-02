# Restored from backup/pre-purge-20261107:scripts/rs_kinematics/model.py.
# Local adaptation: resolve_urdf() candidate list re-pointed at this repo's
# layout — the upstream RS URDF lives in the SIBLING reBotArm_control_py
# package (the same file config/rebotarm_rs.yaml selects), not under
# <root>/reference/. Everything else is verbatim.
"""RS model loading: URDF, frames, limits, padding. Pure compute — no hardware.

Single source of truth for which URDF is loaded and which frames mean what.
Everything offline uses load_model()/model_data() so a wrong model (e.g. the
DM one) cannot silently slip in.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading

import numpy as np

# URDF resolution order — the model has one source of truth per location,
# and RobotModel records which copy it actually used. Override with
# RS_URDF=/path/to/file.urdf.
#
#   1. $RS_URDF                     explicit override
#   2. sibling upstream copy        reBotArm_control_py ships the same
#                                   kinematics — the file config/
#                                   rebotarm_rs.yaml selects
#   3. ROS2 install product         build artefact — readable fallback only
#
# Project root is found relative to THIS file (utils/rs_kinematics/
# inside the grasp project) — no absolute mount path, so the package
# travels with the checkout wherever the volume mounts.
_HERE = Path(__file__).resolve()
_REL_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent


def _upstream_urdf():
    return (_REL_ROOT.parent
            / 'reBotArm_control_py/urdf/RS/urdf/ReBot_Arm_RS.urdf')


# ROS2 install product — a machine-local build artefact, only ever a
# readable fallback. Point REBOT_ROS2_WS at a different colcon workspace
# to relocate it.
import os as _os
ROS2_WS = Path(_os.environ.get('REBOT_ROS2_WS',
                               str(Path.home() / 'rebot_ros2_ws')))
ROS2_SHARE = ROS2_WS / 'install/rebotarm_bringup/share'
ROS2_URDF = (ROS2_SHARE /
             'rebotarm_bringup/description/RS/urdf/ReBot_Arm_RS.urdf')


def resolve_urdf(explicit=None):
    """Return (urdf_path, mesh_package_dirs, source_tag)."""
    import os
    cands = []
    if explicit:
        cands.append((Path(explicit), None, 'explicit'))
    env = os.environ.get('RS_URDF')
    if env:
        cands.append((Path(env), None, 'env RS_URDF'))
    cands += [
        (_upstream_urdf(), None, 'upstream reference (rebotArm_control_py)'),
        (ROS2_URDF, None, 'ROS2 install product (fallback)'),
    ]
    for path, pkg_dirs, tag in cands:
        if path and path.exists():
            if pkg_dirs is None:
                # Mesh hrefs are either '../meshes/...' relative to the URDF dir
                # or 'package://rebotarm_bringup/...' relative to ROS2 share.
                ud = path.resolve().parent
                pkg_dirs = [str(ud), str(ud.parent), str(ROS2_SHARE)]
            return path, pkg_dirs, tag
    raise FileNotFoundError(
        'no RS URDF found; searched: ' + ', '.join(str(c[0]) for c in cands))


DEFAULT_URDF = None  # resolved lazily by RobotModel

ARM_JOINTS = tuple(f'joint{i}' for i in range(1, 7))
GRIPPER_JOINTS = ('gripper_joint1', 'gripper_joint2')
BASE_FRAME = 'base_link'
TCP_FRAME = 'gripper_end'      # end_effector_frame in rebotarm_rs.yaml
FLANGE_FRAME = 'link6'         # wrist flange; camera bracket bolts on here
# Fixed flange->TCP transform lives in URDF fixed joint j_gripper_end:
# origin (0,0,0.16621), rpy (pi,-pi/2,0). Status: defined in URDF, not yet
# verified against the real gripper tip by measurement.


@dataclass(frozen=True)
class ModelInfo:
    """What is known about the loaded model and what still needs checking."""
    urdf_path: str
    arm_joints: tuple = ARM_JOINTS
    gripper_joints: tuple = GRIPPER_JOINTS
    base_frame: str = BASE_FRAME
    tcp_frame: str = TCP_FRAME
    flange_frame: str = FLANGE_FRAME
    lower: tuple = ()
    upper: tuple = ()
    tcp_status: str = 'urdf-defined, hardware-unverified'
    extras: tuple = field(default_factory=tuple)


class RobotModel:
    """Pinocchio model plus the conventions the rest of the package relies on.

    q_model (8,): [joint1..joint6, gripper_joint1, gripper_joint2] in metres
    and radians. The arm API only ever takes/returns the first six.
    """

    def __init__(self, urdf_path: str | Path = None, gripper_q=(0.0, 0.0)):
        import pinocchio as pin
        self.urdf_path, self.mesh_package_dirs, self.urdf_source = \
            resolve_urdf(urdf_path)
        urdf_path = str(self.urdf_path)
        if 'DM' in urdf_path or 'dm/urdf' in urdf_path.lower():
            raise ValueError(f'wrong model: expected RS URDF, got {urdf_path}')
        self.pin = pin
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        names = [n for n in self.model.names if n != 'universe']
        if tuple(names[:6]) != ARM_JOINTS:
            raise ValueError(f'joint order mismatch: {names[:6]}')
        if tuple(names[6:8]) != GRIPPER_JOINTS:
            raise ValueError(f'gripper joints mismatch: {names[6:8]}')
        if self.model.nq != 8 or self.model.nv != 8:
            raise ValueError(
                f'expected 8-dof RS model (nq,nv), got '
                f'{self.model.nq},{self.model.nv}')
        g = np.asarray(gripper_q, float)
        if g.shape != (2,) or not np.all(np.isfinite(g)):
            raise ValueError('gripper_q must be 2 finite numbers')
        glo = np.array(self.model.lowerPositionLimit[6:8], float)
        gup = np.array(self.model.upperPositionLimit[6:8], float)
        if np.any(g < glo - 1e-9) or np.any(g > gup + 1e-9):
            raise ValueError(
                f'gripper_q {g.tolist()} outside limits [{glo},{gup}]')
        self.gripper_q = tuple(g)
        self.lower = np.array(self.model.lowerPositionLimit[:6], float)
        self.upper = np.array(self.model.upperPositionLimit[:6], float)
        # Real model identity: joint names AND the frames the API relies on —
        # not just a file name containing "RS".
        needed = (BASE_FRAME, TCP_FRAME, FLANGE_FRAME, 'link1', 'link2',
                  'link3', 'link4', 'link5', 'link6', 'gripper_left',
                  'gripper_right')
        missing = [n for n in needed if not self.model.existFrame(n)]
        if missing:
            raise ValueError(f'URDF missing required frames: {missing}')
        self.fid = {n: self.model.getFrameId(n) for n in needed}
        self.info = ModelInfo(
            urdf_path=urdf_path,
            lower=tuple(self.lower), upper=tuple(self.upper),
            extras=(f'urdf_source={self.urdf_source}',))

    def pad(self, q6, gripper_q=None) -> np.ndarray:
        """Arm vector -> full model vector. Gripper held at a known state."""
        q6 = np.asarray(q6, float)
        if q6.shape != (6,):
            raise ValueError(f'arm vector must have 6 elements, got {q6.shape}')
        g = self.gripper_q if gripper_q is None else gripper_q
        return np.concatenate([q6, np.asarray(g, float)])

    def placement(self, q6, frame: str):
        """SE3 of a frame in BASE_FRAME coordinates."""
        if frame not in self.fid:
            raise ValueError(f'unknown frame {frame!r}; known: {sorted(self.fid)}')
        pin = self.pin
        pin.forwardKinematics(self.model, self.data, self.pad(q6))
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.fid[frame]].copy()

    def joint_origins(self, q6) -> dict:
        """Link origin positions (metres) for previewing a configuration."""
        pin = self.pin
        pin.forwardKinematics(self.model, self.data, self.pad(q6))
        pin.updateFramePlacements(self.model, self.data)
        out = {}
        for name in ('base_link', 'link1', 'link2', 'link3', 'link4',
                     'link5', 'link6', TCP_FRAME):
            out[name] = self.data.oMf[self.fid[name]].translation.copy()
        return out

    def clamp(self, q6) -> np.ndarray:
        return np.minimum(np.maximum(np.asarray(q6, float), self.lower), self.upper)

    def within_limits(self, q6, eps=0.0) -> bool:
        q6 = np.asarray(q6, float)
        return bool(np.all(q6 >= self.lower - eps) and np.all(q6 <= self.upper + eps))


_SHARED_MODELS_LOCK = threading.Lock()
_SHARED_MODELS: dict[tuple[float, float], RobotModel] = {}


def get_shared_robot_model(gripper_q=(0.04, 0.04)) -> RobotModel:
    """Return a cached process-wide RobotModel instance keyed by *gripper_q* (thread-safe)."""
    key = (round(float(gripper_q[0]), 6), round(float(gripper_q[1]), 6))
    with _SHARED_MODELS_LOCK:
        rm = _SHARED_MODELS.get(key)
        if rm is None:
            rm = RobotModel(gripper_q=gripper_q)
            _SHARED_MODELS[key] = rm
        return rm
