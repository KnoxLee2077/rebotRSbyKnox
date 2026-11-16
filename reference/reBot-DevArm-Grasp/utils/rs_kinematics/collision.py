# Restored from backup/pre-purge-20261107:scripts/rs_kinematics/collision.py (verbatim).
"""Collision checking via the URDF collision meshes + hppfcl.

Structured, honest status: self-collision, scene collision, missing geometry
and coverage are separate fields. 'pass' is only reachable with a complete
model and a provided scene — a clean check of the modelled subset reports
'partial', never silently 'safe'.

Excluded pairs are an auditable record: kinematically adjacent links share a
joint (contact at the pivot is structural), and bodies joined by a fixed
joint are rigid. Every excluded pair is listed with its reason; nothing is
silently disabled beyond those two mechanical facts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .model import RobotModel

MISSING_GEOMETRY = 'wrist camera + bracket geometry not in URDF'


@dataclass
class Scene:
    """Extra bodies the arm must not hit. Table is a thin box whose TOP face
    sits at table_z (base_link frame); obstacles are spheres/boxes."""
    objects: list = field(default_factory=list)  # (name, fcl_object, placement 4x4)

    @classmethod
    def tabletop(cls, z_m, size_m=2.0, thickness=0.02):
        from pinocchio import hppfcl
        box = hppfcl.Box(size_m, size_m, thickness)
        T = np.eye(4)
        T[2, 3] = z_m - thickness / 2.0
        return cls(objects=[('table', box, T)])

    def add_sphere(self, name, center, radius):
        from pinocchio import hppfcl
        T = np.eye(4)
        T[:3, 3] = np.asarray(center, float)
        self.objects.append((name, hppfcl.Sphere(radius), T))

    def add_box(self, name, size_xyz, pose_4x4):
        from pinocchio import hppfcl
        self.objects.append((name, hppfcl.Box(*np.asarray(size_xyz, float)),
                             np.asarray(pose_4x4, float)))


@dataclass
class CollisionReport:
    """Structured result — the caller decides, nothing is flattened early.

    self_check/scene_check: 'pass' | 'fail' | 'not_checked'
    status: 'fail' if any hit; 'pass' only with complete coverage;
            'partial' when the modelled subset is clean but coverage is
            incomplete (missing geometry, no scene, or unmonitored
            exclusions); 'not_checked' when nothing ran.
    """
    status: str
    self_check: str = 'not_checked'
    scene_check: str = 'not_checked'
    coverage: str = 'none'                    # 'complete' | 'partial' | 'none'
    missing_geometry: tuple = ()
    disabled_pairs: tuple = ()                # ((a, b), reason)
    hits: tuple = ()                          # 'a<->b'
    detail: str = ''


class CollisionModel:
    """Mesh-based self-collision + arbitrary scene objects."""

    def __init__(self, robot: RobotModel, missing_geometry=(MISSING_GEOMETRY,)):
        pin = robot.pin
        self.robot = robot
        self.missing_geometry = tuple(missing_geometry)
        self.disabled_pairs = ()
        try:
            self.geom = pin.buildGeomFromUrdf(
                robot.model, robot.info.urdf_path, pin.COLLISION,
                package_dirs=robot.mesh_package_dirs)
        except Exception as exc:
            self.geom = None
            self.load_error = str(exc)
            return
        self.gdata = pin.GeometryData(self.geom)
        self.geom.addAllCollisionPairs()
        # Exclusions, auditable: (a) links adjacent through a REVOLUTE joint —
        # contact at the shared pivot is structural; (b) bodies joined by a
        # FIXED joint — rigid, cannot collide. Everything else stays active.
        parents = list(robot.model.parents)
        nq_per = [robot.model.joints[j].nq for j in range(len(robot.model.joints))]
        keep, disabled = [], []
        for k, pair in enumerate(self.geom.collisionPairs):
            ja = self.geom.geometryObjects[pair.first].parentJoint
            jb = self.geom.geometryObjects[pair.second].parentJoint
            na = self.geom.geometryObjects[pair.first].name
            nb = self.geom.geometryObjects[pair.second].name
            if parents[jb] == ja or parents[ja] == jb:
                child = jb if parents[jb] == ja else ja
                if nq_per[child] == 0:
                    reason = f"fixed joint '{robot.model.names[child]}' (rigid)"
                else:
                    reason = (f"adjacent links sharing "
                              f"'{robot.model.names[child]}'")
                disabled.append(((na, nb), reason))
                continue
            keep.append(k)
        self.disabled_pairs = tuple(disabled)
        self.active = np.array(keep, int)

    def allowed_pairs(self):
        """The auditable allow-contact list: pair names + exclusion reason."""
        return self.disabled_pairs

    def _update(self, q6):
        pin = self.robot.pin
        pin.forwardKinematics(
            self.robot.model, self.robot.data, self.robot.pad(q6))
        pin.updateFramePlacements(self.robot.model, self.robot.data)
        return pin.updateGeometryPlacements(
            self.robot.model, self.robot.data, self.geom, self.gdata)

    def check(self, q6, scene: Scene | None = None) -> CollisionReport:
        rep = CollisionReport(
            status='not_checked', missing_geometry=self.missing_geometry,
            disabled_pairs=self.disabled_pairs)
        if self.geom is None:
            rep.detail = f'geometry model failed to load: {self.load_error}'
            return rep
        from pinocchio import hppfcl
        self._update(np.asarray(q6, float))
        hits = []
        for k in self.active:
            pair = self.geom.collisionPairs[int(k)]
            result = hppfcl.CollisionResult()
            if hppfcl.collide(
                    self.geom.geometryObjects[pair.first].geometry,
                    self.gdata.oMg[pair.first],
                    self.geom.geometryObjects[pair.second].geometry,
                    self.gdata.oMg[pair.second],
                    hppfcl.CollisionRequest(), result):
                hits.append(f"{self.geom.geometryObjects[pair.first].name}"
                            f"<->{self.geom.geometryObjects[pair.second].name}")
        rep.self_check = 'fail' if hits else 'pass'
        if scene is not None:
            import pinocchio as pin
            scene_hits = []
            for name, obj, T in scene.objects:
                se3 = pin.SE3(T[:3, :3], T[:3, 3])
                for go in self.geom.geometryObjects:
                    result = hppfcl.CollisionResult()
                    if hppfcl.collide(
                            obj, se3, go.geometry,
                            self.gdata.oMg[self.geom.getGeometryId(go.name)],
                            hppfcl.CollisionRequest(), result):
                        scene_hits.append(f'{name}<->{go.name}')
            rep.scene_check = 'fail' if scene_hits else 'pass'
            hits += scene_hits
        rep.hits = tuple(hits)
        # Coverage: 'complete' needs self+scene pass and no missing geometry.
        gaps = list(rep.missing_geometry)
        if scene is None:
            gaps.append('no scene objects provided')
        if rep.disabled_pairs:
            gaps.append(f'{len(rep.disabled_pairs)} adjacent/fixed pairs '
                        'unmonitored (structural contact allowed)')
        rep.coverage = 'complete' if (scene is not None and not gaps
                                    and rep.self_check == 'pass'
                                    and rep.scene_check == 'pass') else \
            ('partial' if rep.self_check != 'not_checked' else 'none')
        if hits:
            rep.status = 'fail'
            rep.detail = '; '.join(hits)
        elif rep.coverage == 'complete':
            rep.status = 'pass'
            rep.detail = 'self + scene collision clean'
        elif rep.self_check == 'pass':
            rep.status = 'partial'
            rep.detail = ('modelled subset clean; incomplete coverage: '
                          + '; '.join(gaps))
        else:
            rep.status = 'not_checked'
        return rep


def check_configuration(robot: RobotModel, q6, scene: Scene | None = None,
                        collision_model: CollisionModel | None = None):
    """Limits + collision in one call. Returns (status, detail, report).

    Statuses: 'fail' (limit violation or collision), 'pass' (complete),
    'partial' (modelled subset clean), 'not_checked'."""
    q = np.asarray(q6, float)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        return 'fail', 'q must be 6 finite numbers', None
    bad = [i for i in range(6)
           if q[i] < robot.lower[i] or q[i] > robot.upper[i]]
    if bad:
        names = ', '.join(f'joint{i + 1}' for i in bad)
        return 'fail', f'outside joint limits: {names}', None
    if collision_model is None:
        return 'not_checked', 'limits ok; collision not checked (no model)', None
    rep = collision_model.check(q, scene)
    return rep.status, rep.detail, rep
