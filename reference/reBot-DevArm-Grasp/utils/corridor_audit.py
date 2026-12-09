"""L3 Tri-state swept-corridor & rigid-collision safety audit (20261130-03 T8)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, ClassVar, Optional, Sequence

import numpy as np
import scipy.ndimage as ndi

try:
    from .rs_kinematics.model import get_shared_robot_model
    from .scene_3d_ref import backproject_pixels
except ImportError:  # pragma: no cover
    from rs_kinematics.model import get_shared_robot_model
    from scene_3d_ref import backproject_pixels


TRISTATE_UNKNOWN_UNSEEN = 0
TRISTATE_FREE = 1
TRISTATE_OCC = 2
TRISTATE_UNKNOWN_SHADOW = 3
UNKNOWN_UNSEEN = TRISTATE_UNKNOWN_UNSEEN
FREE = TRISTATE_FREE
OCC = TRISTATE_OCC
UNKNOWN_SHADOW = TRISTATE_UNKNOWN_SHADOW


@dataclass
class PlanningTriStateGrid:
    """Single-view planning grid: free/occupied/shadow/unseen are distinct."""

    UNKNOWN_UNSEEN: ClassVar[int] = TRISTATE_UNKNOWN_UNSEEN
    FREE: ClassVar[int] = TRISTATE_FREE
    OCC: ClassVar[int] = TRISTATE_OCC
    UNKNOWN_SHADOW: ClassVar[int] = TRISTATE_UNKNOWN_SHADOW

    grid: np.ndarray
    occ_raw: np.ndarray
    origin_m: np.ndarray
    voxel_size_m: float
    bounds_m: np.ndarray
    K: np.ndarray
    T_cam2base_raw: np.ndarray
    min_depth_m: float
    max_depth_m: float
    inflation_m: float
    stats: dict[str, Any] = field(default_factory=dict)
    cpp_backend: bool = False

    @property
    def states(self) -> np.ndarray:
        return self.grid

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.grid.shape)

    def voxel_center(self, idx: Sequence[int]) -> np.ndarray:
        ii = np.asarray(idx, dtype=np.int64)
        return self.origin_m + (ii.astype(np.float64) + 0.5) * self.voxel_size_m

    def as_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "origin_m": [float(v) for v in self.origin_m],
            "voxel_size_m": float(self.voxel_size_m),
            "inflation_m": float(self.inflation_m),
            "stats": dict(self.stats),
        }


def build_planning_tristate_grid(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base_raw: np.ndarray,
    *,
    workspace_x_m: tuple[float, float] = (0.10, 0.78),
    workspace_y_m: tuple[float, float] = (-0.50, 0.40),
    workspace_z_m: tuple[float, float] = (-0.02, 0.38),
    voxel_size_m: float = 0.008,
    inflation_m: float = 0.0,
    min_depth_m: float = 0.14,
    max_depth_m: float = 0.95,
    self_mask: Optional[np.ndarray] = None,
    cpp_backend: bool = False,
) -> PlanningTriStateGrid:
    """Build a planning-only tri-state voxel grid from raw camera geometry.

    The transform is the unlevelled camera-to-base transform. Depth holes,
    out-of-frustum space and self-masked pixels remain UNKNOWN_UNSEEN; observed
    ray space before the first hit is FREE, space behind it is UNKNOWN_SHADOW,
    and measured/inflated surface voxels are OCC.

    ``cpp_backend=True`` dispatches the identical computation to the L1 C++
    kernel ``build_planning_tristate_grid_core`` (fail-closed via
    ``require_cpp_spatial_3d()``); the numpy path below stays the <1e-9 parity
    reference.
    """
    dm = np.asarray(depth_mm)
    if dm.ndim != 2 or dm.size == 0:
        raise ValueError("depth_mm must be a non-empty 2D array")
    dm = dm.astype(np.float64) * 0.001
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T_cam2base_raw, dtype=np.float64)
    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        raise ValueError("K must be a finite 3x3 matrix")
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("T_cam2base_raw must be a finite 4x4 matrix")
    if float(K[0, 0]) <= 0.0 or float(K[1, 1]) <= 0.0:
        raise ValueError("K focal lengths must be positive")
    vs = float(voxel_size_m)
    if not math.isfinite(vs) or vs <= 0.0:
        raise ValueError("voxel_size_m must be positive")
    inflation = float(inflation_m)
    if not math.isfinite(inflation) or inflation < 0.0:
        raise ValueError("inflation_m must be finite and >= 0")
    lo_d, hi_d = float(min_depth_m), float(max_depth_m)
    if not (math.isfinite(lo_d) and math.isfinite(hi_d) and 0.0 < lo_d < hi_d):
        raise ValueError("min_depth_m/max_depth_m must satisfy 0 < min < max")
    bounds = np.asarray([workspace_x_m, workspace_y_m, workspace_z_m], dtype=np.float64)
    if bounds.shape != (3, 2) or not np.all(np.isfinite(bounds)) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("workspace bounds must be finite (lo, hi) pairs")
    if self_mask is not None:
        sm = np.asarray(self_mask, dtype=bool)
        if sm.shape != dm.shape:
            raise ValueError(f"self_mask shape {sm.shape} != depth shape {dm.shape}")
    else:
        sm = np.zeros(dm.shape, dtype=bool)

    if cpp_backend:
        from cpp_core import require_cpp_spatial_3d  # noqa: PLC0415

        out = require_cpp_spatial_3d().build_planning_tristate_grid_core(
            np.ascontiguousarray(depth_mm, dtype=np.float64),
            np.ascontiguousarray(K, dtype=np.float64),
            np.ascontiguousarray(T, dtype=np.float64),
            (float(bounds[0, 0]), float(bounds[0, 1])),
            (float(bounds[1, 0]), float(bounds[1, 1])),
            (float(bounds[2, 0]), float(bounds[2, 1])),
            vs, inflation, lo_d, hi_d,
            None if self_mask is None else np.ascontiguousarray(sm),
        )
        shape = tuple(int(v) for v in out["shape"])
        stats = {
            k: (bool(v) if k == "depth_all_zero" else int(v))
            for k, v in dict(out["stats"]).items()
        }
        return PlanningTriStateGrid(
            grid=np.asarray(out["grid"], dtype=np.uint8).reshape(shape),
            occ_raw=np.asarray(out["occ_raw"], dtype=bool).reshape(shape),
            origin_m=np.asarray(out["origin_m"], dtype=np.float64),
            voxel_size_m=vs,
            bounds_m=bounds,
            K=K,
            T_cam2base_raw=T,
            min_depth_m=lo_d,
            max_depth_m=hi_d,
            inflation_m=inflation,
            stats=stats,
            cpp_backend=True,
        )

    nxyz = np.maximum(1, np.ceil((bounds[:, 1] - bounds[:, 0]) / vs).astype(np.int64))
    origin = bounds[:, 0].copy()
    axes = [origin[d] + (np.arange(int(nxyz[d]), dtype=np.float64) + 0.5) * vs for d in range(3)]
    xx, yy, zz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    centers = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3)
    R, t = T[:3, :3], T[:3, 3]
    pc = (centers - t[None, :]) @ R
    zc = pc[:, 2]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    h, w = dm.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        uf = fx * pc[:, 0] / zc + cx
        vf = fy * pc[:, 1] / zc + cy
    finite_proj = np.isfinite(uf) & np.isfinite(vf) & (zc > 1e-9)
    ui = np.zeros(len(centers), dtype=np.int64)
    vi = np.zeros(len(centers), dtype=np.int64)
    ui[finite_proj] = np.floor(uf[finite_proj] + 0.5).astype(np.int64)
    vi[finite_proj] = np.floor(vf[finite_proj] + 0.5).astype(np.int64)
    in_img = finite_proj & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)

    valid_depth_img = np.isfinite(dm) & (dm >= lo_d) & (dm <= hi_d) & (~sm)
    flat_valid = valid_depth_img.reshape(-1)
    flat_depth = dm.reshape(-1)
    pix = vi * w + ui
    valid_at_pix = np.zeros(len(centers), dtype=bool)
    depth_at = np.zeros(len(centers), dtype=np.float64)
    valid_at_pix[in_img] = flat_valid[pix[in_img]]
    depth_at[in_img] = flat_depth[pix[in_img]]
    observed = in_img & valid_at_pix

    tau = 0.5 * vs
    dz = zc - depth_at
    surface = observed & (np.abs(dz) <= tau)
    free = observed & (dz < -tau)
    shadow = observed & (dz > tau)
    state = np.zeros(len(centers), dtype=np.uint8)
    state[free] = TRISTATE_FREE
    state[shadow] = TRISTATE_UNKNOWN_SHADOW
    state[surface] = TRISTATE_OCC
    occ_raw = surface.reshape(tuple(int(v) for v in nxyz))
    hit_v, hit_u = np.nonzero(valid_depth_img)
    if len(hit_v):
        zhit = dm[hit_v, hit_u]
        pts_base = backproject_pixels(hit_v, hit_u, zhit, K, T, use_cpp=False)
        hit_idx = np.floor((pts_base - origin[None, :]) / vs).astype(np.int64)
        in_grid_hit = np.all((hit_idx >= 0) & (hit_idx < nxyz[None, :]), axis=1)
        if np.any(in_grid_hit):
            occ_raw[tuple(hit_idx[in_grid_hit, d] for d in range(3))] = True
    if inflation > 0.0 and np.any(occ_raw):
        dist = ndi.distance_transform_edt(~occ_raw, sampling=vs)
        occ = dist <= inflation + 1e-12
    else:
        occ = occ_raw
    state3 = state.reshape(tuple(int(v) for v in nxyz))
    state3[occ] = TRISTATE_OCC

    stats = {
        "voxels": int(state3.size),
        "unknown_unseen": int(np.count_nonzero(state3 == TRISTATE_UNKNOWN_UNSEEN)),
        "free": int(np.count_nonzero(state3 == TRISTATE_FREE)),
        "occ": int(np.count_nonzero(state3 == TRISTATE_OCC)),
        "occ_raw": int(np.count_nonzero(occ_raw)),
        "unknown_shadow": int(np.count_nonzero(state3 == TRISTATE_UNKNOWN_SHADOW)),
        "valid_depth_px": int(np.count_nonzero(valid_depth_img)),
        "self_mask_px": int(np.count_nonzero(sm)),
        "depth_all_zero": bool(not np.any(valid_depth_img)),
    }
    return PlanningTriStateGrid(
        grid=state3,
        occ_raw=occ_raw,
        origin_m=origin,
        voxel_size_m=vs,
        bounds_m=bounds,
        K=K,
        T_cam2base_raw=T,
        min_depth_m=lo_d,
        max_depth_m=hi_d,
        inflation_m=inflation,
        stats=stats,
    )


@dataclass
class CorridorAuditReport:
    rigid_verdict: str
    corridor_verdict: str
    overall_verdict: str
    occ_hits: int = 0
    unk_shadow_hits: int = 0
    unk_unseen_hits: int = 0
    out_of_bounds_hits: int = 0
    free_hits: int = 0
    origin_blind_hits: int = 0
    per_part_stats: dict[str, Any] = field(default_factory=dict)
    rigid_hits: list[str] = field(default_factory=list)
    checked_samples: int = 0
    densified_samples: int = 0
    step_deg: float = 2.0
    max_swept_disp_m: float = 0.0
    max_vertex_step_m: float = 0.0
    refine_iterations: int = 0
    occ_exempted_hits: int = 0
    counted_unknown_hits: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        return self.overall_verdict

    def as_dict(self) -> dict[str, Any]:
        return {
            "rigid_verdict": self.rigid_verdict,
            "corridor_verdict": self.corridor_verdict,
            "overall_verdict": self.overall_verdict,
            "occ_hits": int(self.occ_hits),
            "unk_shadow_hits": int(self.unk_shadow_hits),
            "unk_unseen_hits": int(self.unk_unseen_hits),
            "out_of_bounds_hits": int(self.out_of_bounds_hits),
            "free_hits": int(self.free_hits),
            "origin_blind_hits": int(self.origin_blind_hits),
            "per_part_stats": dict(self.per_part_stats),
            "rigid_hits": list(self.rigid_hits),
            "checked_samples": int(self.checked_samples),
            "densified_samples": int(self.densified_samples),
            "step_deg": float(self.step_deg),
            "max_swept_disp_m": float(self.max_swept_disp_m),
            "max_vertex_step_m": float(self.max_vertex_step_m),
            "occ_exempted_hits": int(self.occ_exempted_hits),
            "counted_unknown_hits": int(self.counted_unknown_hits),
            "diagnostics": dict(self.diagnostics),
        }


def _overall_audit_verdict(rigid: str, corridor: str) -> str:
    if rigid == "BLOCKED" or corridor == "BLOCKED":
        return "BLOCKED"
    if rigid != "PASS" or corridor != "PASS":
        return "UNKNOWN"
    return "PASS"


def _geometry_box_local(geometry: Any) -> Optional[tuple[np.ndarray, np.ndarray]]:
    half = getattr(geometry, "halfSide", None)
    if half is not None:
        half_arr = np.asarray(half, dtype=np.float64).reshape(3)
        return np.zeros(3, dtype=np.float64), 2.0 * half_arr
    try:
        verts = np.asarray(geometry.vertices(), dtype=np.float64)
    except Exception:
        return None
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0 or not np.all(np.isfinite(verts)):
        return None
    lo = np.min(verts, axis=0)
    hi = np.max(verts, axis=0)
    size = np.maximum(hi - lo, 1e-4)
    return 0.5 * (lo + hi), size


_AUDIT_BASE_COLLISION_CACHE: dict[str, Any] = {}


def _base_audit_collision_model() -> tuple[Any, Any, Optional[str]]:
    if "robot" in _AUDIT_BASE_COLLISION_CACHE:
        return (_AUDIT_BASE_COLLISION_CACHE["cm"], _AUDIT_BASE_COLLISION_CACHE["robot"],
                _AUDIT_BASE_COLLISION_CACHE["error"])
    try:
        try:
            from .rs_kinematics import CollisionModel
        except ImportError:  # pragma: no cover - flat import inside scripts
            from rs_kinematics import CollisionModel
        robot = get_shared_robot_model(gripper_q=(0.04, 0.04))
        cm = CollisionModel(robot, missing_geometry=())
        err = None if cm.geom is not None else f"collision geom load failed: {getattr(cm, 'load_error', '?')}"
    except Exception as exc:
        robot, cm, err = None, None, str(exc)
    _AUDIT_BASE_COLLISION_CACHE.update({"robot": robot, "cm": cm, "error": err})
    return cm, robot, err


def _clone_base_collision_model(base_cm: Any, robot: Any) -> Any:
    pin = robot.pin
    try:
        from .rs_kinematics import CollisionModel
    except ImportError:  # pragma: no cover
        from rs_kinematics import CollisionModel
    clone = object.__new__(CollisionModel)
    clone.robot = robot
    clone.missing_geometry = ()
    clone.disabled_pairs = tuple(base_cm.disabled_pairs)
    clone.geom = pin.GeometryModel(base_cm.geom)
    clone.gdata = pin.GeometryData(clone.geom)
    clone.active = np.asarray(base_cm.active, dtype=np.int64).copy()
    return clone


def _build_audit_collision_model(planner: Any, bracket_cfg: Optional[dict[str, Any]],
                                 held_box_m: Optional[Sequence[float]],
                                 T_obj_in_gripper: Optional[np.ndarray]) -> tuple[Any, Any, Optional[str]]:
    try:
        try:
            from .arm_planner import PROVISIONAL_CAM_BRACKET_BOX_LINK6
        except ImportError:  # pragma: no cover - flat import inside scripts
            from arm_planner import PROVISIONAL_CAM_BRACKET_BOX_LINK6
        base_cm, robot, err = _base_audit_collision_model()
        if base_cm is None:
            return None, robot, err or "collision model unavailable"
        cm = _clone_base_collision_model(base_cm, robot)
        old_cm, old_robot = getattr(planner, "_cm", None), getattr(planner, "_col_robot", None)
        planner._cm = cm
        planner._col_robot = robot
        try:
            planner._attach_bracket(dict(bracket_cfg or PROVISIONAL_CAM_BRACKET_BOX_LINK6))
            if held_box_m is not None:
                planner.attach_held_object_box(cm, robot, held_box_m, T_obj_in_gripper)
        finally:
            planner._cm = old_cm
            planner._col_robot = old_robot
        return cm, robot, None
    except Exception as exc:
        return None, None, str(exc)


def _collision_hits_with_cm(planner: Any, cm: Any, q: np.ndarray, scene: Any) -> list[str]:
    old_cm = getattr(planner, "_cm", None)
    planner._cm = cm
    try:
        return list(planner._collision_check_q(q, scene, "none"))
    finally:
        planner._cm = old_cm


def _swept_part_templates(cm: Any, include_held: bool) -> list[dict[str, Any]]:
    by_name = {go.name: (i, go) for i, go in enumerate(cm.geom.geometryObjects)}
    wanted = [("gripper_end", "gripper_end_0"), ("camera_bracket", "camera_bracket"), ("link5", "link5_0")]
    if include_held:
        held_names = sorted(n for n in by_name if n == "held_object" or n.startswith("held_object_"))
        if held_names:
            wanted.insert(0, ("held_object", held_names[0]))
    out = []
    signs = (np.indices((2, 2, 2)).reshape(3, 8).T * 2 - 1).astype(np.float64)
    for label, geom_name in wanted:
        got = by_name.get(geom_name)
        if got is None:
            continue
        gid, go = got
        local = _geometry_box_local(go.geometry)
        if local is None:
            continue
        center, size = local
        corners_local = center[None, :] + signs * (np.asarray(size, dtype=np.float64)[None, :] * 0.5)
        out.append({
            "label": label,
            "geom_name": geom_name,
            "gid": int(gid),
            "center_local": np.asarray(center, dtype=np.float64),
            "size_m": np.asarray(size, dtype=np.float64),
            "corners_local": corners_local,
        })
    return out


def _world_part_boxes(cm: Any, parts: Sequence[dict[str, Any]], q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    cm._update(np.asarray(q, dtype=np.float64))
    out = {}
    for part in parts:
        T = np.asarray(cm.gdata.oMg[int(part["gid"])].homogeneous, dtype=np.float64)
        R = T[:3, :3]
        center = R @ part["center_local"] + T[:3, 3]
        corners = part["corners_local"] @ R.T + T[:3, 3]
        out[str(part["label"])] = (R, center, part["size_m"], corners)
    return out


def _interval_vertex_steps(cm: Any, parts: Sequence[dict[str, Any]], qs: np.ndarray) -> np.ndarray:
    if len(qs) < 2:
        return np.zeros(0, dtype=np.float64)
    steps = np.zeros(len(qs) - 1, dtype=np.float64)
    prev: dict[str, np.ndarray] = {}
    for i, q in enumerate(qs):
        boxes = _world_part_boxes(cm, parts, q)
        cur = {name: val[3] for name, val in boxes.items()}
        if i:
            for name, corners in cur.items():
                if name in prev:
                    steps[i - 1] = max(steps[i - 1], float(np.max(np.linalg.norm(corners - prev[name], axis=1))))
        prev = cur
    return steps


def _densify_for_swept_boxes(cm: Any, parts: Sequence[dict[str, Any]], q_traj: np.ndarray,
                             *, step_deg: float, max_swept_disp_m: float) -> tuple[np.ndarray, float, int]:
    try:
        from .arm_planner import densify_joint_traj
    except ImportError:  # pragma: no cover
        from arm_planner import densify_joint_traj
    seq = densify_joint_traj(q_traj, step_deg=step_deg, max_subdiv=4096)
    iterations = 0
    steps = _interval_vertex_steps(cm, parts, seq)
    while len(steps) and float(np.max(steps)) > max_swept_disp_m and iterations < 10 and len(seq) < 20000:
        out = [seq[0]]
        for i in range(len(seq) - 1):
            ratio = float(steps[i]) / max(max_swept_disp_m, 1e-12)
            n = min(8, max(1, int(math.ceil(ratio))))
            for k in range(1, n + 1):
                out.append(seq[i] + (seq[i + 1] - seq[i]) * (float(k) / float(n)))
        seq = np.asarray(out, dtype=np.float64)
        iterations += 1
        steps = _interval_vertex_steps(cm, parts, seq)
    return seq, (float(np.max(steps)) if len(steps) else 0.0), iterations


_TARGET_EXEMPT_PAD_DEFAULT_M = 0.012


def _normalize_target_exempt(target_exempt_obb: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Validate a target-exempt OBB spec -> (R, center, size_m, pad_m).

    Accepted forms: dict with keys ``center``/``size_m`` (required) and
    optional ``R`` (3x3, defaults to identity for axis-aligned boxes) and
    ``pad_m`` (defaults to ``_TARGET_EXEMPT_PAD_DEFAULT_M``, matching
    ``env_field_view.hpp``); or a pre-normalized ``(R, center, size_m, pad)``
    tuple. Fail-closed ValueError on malformed input.
    """
    if isinstance(target_exempt_obb, (tuple, list)) and len(target_exempt_obb) == 4:
        R, center, size_m, pad = target_exempt_obb
        R = np.asarray(R, dtype=np.float64)
        center = np.asarray(center, dtype=np.float64)
        size_m = np.asarray(size_m, dtype=np.float64)
        pad = float(pad)
    elif isinstance(target_exempt_obb, dict):
        R = np.asarray(target_exempt_obb.get("R", np.eye(3)), dtype=np.float64)
        center = np.asarray(target_exempt_obb.get("center"), dtype=np.float64)
        size_m = np.asarray(target_exempt_obb.get("size_m"), dtype=np.float64)
        pad = float(target_exempt_obb.get("pad_m", _TARGET_EXEMPT_PAD_DEFAULT_M))
    else:
        raise ValueError("target_exempt_obb must be a dict or (R, center, size_m, pad) tuple")
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError("target_exempt_obb['R'] must be a finite 3x3 matrix")
    if float(np.max(np.abs(R.T @ R - np.eye(3)))) > 1e-6:
        raise ValueError("target_exempt_obb['R'] must be orthonormal")
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("target_exempt_obb['center'] must be a finite 3-vector")
    if size_m.shape != (3,) or not np.all(np.isfinite(size_m)) or np.any(size_m <= 0.0):
        raise ValueError("target_exempt_obb['size_m'] must be a finite 3-vector with all axes > 0")
    if not math.isfinite(pad) or pad < 0.0:
        raise ValueError("target_exempt_obb['pad_m'] must be finite and >= 0")
    return R, center, size_m, pad


def _obb_grid_counts(grid: PlanningTriStateGrid, R: np.ndarray, center: np.ndarray,
                     size_m: np.ndarray, *,
                     target_exempt_obb: Any = None) -> dict[str, int]:
    vs = float(grid.voxel_size_m)
    half = np.asarray(size_m, dtype=np.float64) * 0.5
    tol = half + 0.5 * vs
    world_half = np.abs(np.asarray(R, dtype=np.float64)) @ tol
    lo_f = (center - world_half - grid.origin_m) / vs - 0.5
    hi_f = (center + world_half - grid.origin_m) / vs - 0.5
    lo = np.ceil(lo_f - 1e-9).astype(np.int64)
    hi = np.floor(hi_f + 1e-9).astype(np.int64)
    counts = {"free": 0, "occ": 0, "shadow": 0, "unseen": 0, "out": 0, "intersecting": 0,
              "occ_exempted": 0}
    if np.any(hi < lo):
        counts["out"] = 1
        return counts
    ranges = [np.arange(int(lo[d]), int(hi[d]) + 1, dtype=np.int64) for d in range(3)]
    ii, jj, kk = np.meshgrid(ranges[0], ranges[1], ranges[2], indexing="ij")
    centers = np.stack((
        grid.origin_m[0] + (ii.astype(np.float64) + 0.5) * vs,
        grid.origin_m[1] + (jj.astype(np.float64) + 0.5) * vs,
        grid.origin_m[2] + (kk.astype(np.float64) + 0.5) * vs,
    ), axis=-1).reshape(-1, 3)
    local = (centers - center[None, :]) @ R
    inside = np.all(np.abs(local) <= tol[None, :] + 1e-12, axis=1)
    if not np.any(inside):
        counts["out"] = 1
        return counts
    ii_f = ii.reshape(-1)[inside]
    jj_f = jj.reshape(-1)[inside]
    kk_f = kk.reshape(-1)[inside]
    counts["intersecting"] = int(len(ii_f))
    sx, sy, sz = (int(v) for v in grid.grid.shape)
    in_grid = (ii_f >= 0) & (ii_f < sx) & (jj_f >= 0) & (jj_f < sy) & (kk_f >= 0) & (kk_f < sz)
    counts["out"] = int(np.count_nonzero(~in_grid))
    if np.any(in_grid):
        vals = grid.grid[ii_f[in_grid], jj_f[in_grid], kk_f[in_grid]]
        divert = np.zeros(len(vals), dtype=bool)
        if target_exempt_obb is not None:
            ex_R, ex_c, ex_sz, ex_pad = _normalize_target_exempt(target_exempt_obb)
            vc = centers[inside][in_grid]
            loc = (vc - ex_c[None, :]) @ ex_R
            in_exempt = np.all(np.abs(loc) <= 0.5 * ex_sz[None, :] + ex_pad + 1e-12, axis=1)
            divert = in_exempt & ((vals == TRISTATE_OCC) | (vals == TRISTATE_UNKNOWN_SHADOW))
            counts["occ_exempted"] = int(np.count_nonzero(divert))
            vals = vals[~divert]
        counts["free"] = int(np.count_nonzero(vals == TRISTATE_FREE))
        counts["occ"] = int(np.count_nonzero(vals == TRISTATE_OCC))
        counts["shadow"] = int(np.count_nonzero(vals == TRISTATE_UNKNOWN_SHADOW))
        counts["unseen"] = int(np.count_nonzero(vals == TRISTATE_UNKNOWN_UNSEEN))
    return counts


_AUDIT_CPP_PLANNER_CACHE: dict[str, Any] = {}


def _corridor_cpp_planner(planner: Any) -> Any:
    """Return an IkPlannerCore exposing audit_swept_corridor_kinematics, or raise."""
    from types import SimpleNamespace  # noqa: PLC0415

    cand = getattr(planner, "_cpp_planner", None)
    if cand is not None and hasattr(cand, "audit_swept_corridor_kinematics"):
        return cand
    if "core" in _AUDIT_CPP_PLANNER_CACHE:
        return _AUDIT_CPP_PLANNER_CACHE["core"]
    try:
        from .cpp_backend import build_planner, is_available, planner_has  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        from cpp_backend import build_planner, is_available, planner_has  # noqa: PLC0415
    if not is_available() or not planner_has("audit_swept_corridor_kinematics"):
        raise RuntimeError(
            "corridor_native_backend=True requires rebuilt _rebot_cpp_core "
            "with IkPlannerCore.audit_swept_corridor_kinematics"
        )
    core = build_planner(SimpleNamespace(_n=6, _model_path=None), 0.0)
    _AUDIT_CPP_PLANNER_CACHE["core"] = core
    return core


def audit_trajectory_corridor(
    q_traj: np.ndarray,
    planner: Any,
    grid: PlanningTriStateGrid,
    *,
    held_box_m: Optional[Sequence[float]] = None,
    T_obj_in_gripper: Optional[np.ndarray] = None,
    bracket_cfg: Optional[dict[str, Any]] = None,
    step_deg: float = 2.0,
    max_swept_disp_m: Optional[float] = None,
    table_z_m: float = 0.0,
    cpp_backend: Optional[bool] = None,
    corridor_native_backend: bool = False,
    target_exempt_obb: Optional[dict[str, Any]] = None,
    unknown_policy: str = "block_all",
    max_occ_voxels: int = 0,
    max_unknown_voxels: int = 0,
    target_halo_radius_m: float = 0.06,
) -> CorridorAuditReport:
    """Audit a joint path through independent rigid-collision and voxel-corridor channels."""
    pts = np.asarray(q_traj, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] != 6 or not np.all(np.isfinite(pts)):
        raise ValueError("q_traj must be a finite (N, 6) array")
    if not isinstance(grid, PlanningTriStateGrid):
        raise TypeError("grid must be a PlanningTriStateGrid")
    step = float(step_deg)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("step_deg must be positive")
    sweep = float(max_swept_disp_m) if max_swept_disp_m is not None else 0.5 * float(grid.voxel_size_m)
    if not math.isfinite(sweep) or sweep <= 0.0:
        raise ValueError("max_swept_disp_m must be positive")
    if unknown_policy not in ("block_all", "allow_target_halo_shadow", "occ_only"):
        raise ValueError(
            f"unknown_policy must be one of "
            f"('block_all', 'allow_target_halo_shadow', 'occ_only'), got {unknown_policy!r}")
    max_occ_v = int(max_occ_voxels)
    max_unk_v = int(max_unknown_voxels)
    if max_occ_v < 0 or max_unk_v < 0:
        raise ValueError("max_occ_voxels/max_unknown_voxels must be >= 0")
    halo_r = float(target_halo_radius_m)
    if not math.isfinite(halo_r) or halo_r < 0.0:
        raise ValueError("target_halo_radius_m must be finite and >= 0")
    exempt: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = None
    if target_exempt_obb is not None:
        exempt = _normalize_target_exempt(target_exempt_obb)

    cm, _robot, err = _build_audit_collision_model(planner, bracket_cfg, held_box_m, T_obj_in_gripper)
    if cm is None:
        rep = CorridorAuditReport(
            rigid_verdict="UNCHECKED",
            corridor_verdict="UNKNOWN",
            overall_verdict="UNKNOWN",
            step_deg=step,
            max_swept_disp_m=sweep,
            diagnostics={"collision_model_error": err or "unknown"},
        )
        return rep

    parts = _swept_part_templates(cm, held_box_m is not None)
    native_r_mats: Optional[np.ndarray] = None
    native_centers: Optional[np.ndarray] = None
    native_sizes: Optional[np.ndarray] = None
    cpp_core_inst: Any = None
    if corridor_native_backend:
        cpp_core_inst = _corridor_cpp_planner(planner)
        parts_spec = []
        for p in parts:
            go = cm.geom.geometryObjects[int(p["gid"])]
            parts_spec.append({
                "parent_frame": str(cm.robot.model.names[int(go.parentJoint)]),
                "T_local": np.asarray(go.placement.homogeneous, dtype=np.float64),
                "center_local": np.asarray(p["center_local"], dtype=np.float64),
                "size_m": np.asarray(p["size_m"], dtype=np.float64),
            })
        kin_res = cpp_core_inst.audit_swept_corridor_kinematics(
            np.ascontiguousarray(pts, dtype=np.float64),
            parts_spec,
            step,
            sweep,
            float(table_z_m),
        )
        dense = np.asarray(kin_res["dense_q"], dtype=np.float64)
        max_vertex_step = float(kin_res["max_vertex_step"])
        refine_iterations = int(kin_res["refine_iterations"])
        native_r_mats = np.asarray(kin_res["r_mats"], dtype=np.float64)
        native_centers = np.asarray(kin_res["centers"], dtype=np.float64)
        native_sizes = np.asarray(kin_res["sizes"], dtype=np.float64)
    else:
        dense, max_vertex_step, refine_iterations = _densify_for_swept_boxes(
            cm, parts, pts, step_deg=step, max_swept_disp_m=sweep,
        )

    try:
        from .rs_kinematics import Scene
    except ImportError:  # pragma: no cover
        from rs_kinematics import Scene
    scene = Scene.tabletop(float(table_z_m), thickness=1.0)
    rigid_hits: list[str] = []
    first_rigid_sample: Optional[int] = None
    # Optional C++ batch rigid check (task book 20261208-03b T1): only on the
    # native corridor path without a custom held/bracket envelope, AND only
    # when the planner's own C++ collision core actually carries a measured
    # camera_bracket (``planner._col_bracket is not None``).  The Python leg
    # below unconditionally sweeps the PROVISIONAL bracket envelope via the
    # audit collision model — silently re-using a bracket-less C++ core on a
    # production planner (default.yaml leaves camera_bracket unset) would
    # drop that guard entirely (20261209 audit fix).  Stale held_object
    # geometry on the shared core is cleared to match the audit contract.
    batch_col: Any = None
    if (corridor_native_backend and held_box_m is None and bracket_cfg is None
            and getattr(planner, "_col_bracket", None) is not None):
        cand = getattr(planner, "_col_cpp_core", None)
        if cand is not None and bool(getattr(cand, "collision_ready", False)):
            batch_col = cand
        elif bool(getattr(planner, "_col_use_cpp", False)):
            ens = getattr(planner, "_ensure_cpp_collision_model", None)
            if callable(ens):
                try:
                    cand = ens()
                    if cand is not None and bool(getattr(cand, "collision_ready", False)):
                        batch_col = cand
                except Exception:
                    batch_col = None
        if batch_col is not None:
            clr = getattr(batch_col, "clear_held_objects", None)
            if callable(clr):
                try:
                    clr()
                except Exception:
                    batch_col = None
    if batch_col is not None:
        conv = getattr(planner, "_scene_to_cpp_specs", None)
        if callable(conv):
            scene_specs = conv(scene)
        else:
            t_spec = np.eye(4)
            t_spec[2, 3] = float(table_z_m) - 0.5
            scene_specs = [{"name": "table", "kind": "box",
                            "size_m": np.array([2.0, 2.0, 1.0], dtype=np.float64),
                            "T": t_spec}]
        ok_b, info_b = batch_col.check_collision_traj_batch(
            np.ascontiguousarray(dense, dtype=np.float64), scene_specs, "none", step, False)
        if not bool(ok_b):
            first_rigid_sample = int(info_b.get("first_sample", 0))
            rigid_hits = [str(h) for h in list(info_b.get("hits", []))[:8]]
    else:
        for si, q in enumerate(dense):
            hits = _collision_hits_with_cm(planner, cm, q, scene)
            if hits:
                first_rigid_sample = si
                rigid_hits = [f"{h} @sample{si}" for h in hits[:8]]
                break
    rigid_verdict = "BLOCKED" if rigid_hits else "PASS"

    per_part: dict[str, dict[str, int]] = {
        str(p["label"]): {
            "occ_hits": 0, "unk_shadow_hits": 0, "unk_unseen_hits": 0,
            "out_of_bounds_hits": 0, "free_hits": 0, "occ_samples": 0,
            "unknown_samples": 0, "occ_exempted_hits": 0,
        }
        for p in parts
    }
    totals = {"occ": 0, "shadow": 0, "unseen": 0, "out": 0, "free": 0,
              "origin_blind": 0, "occ_exempted": 0}
    counted_unknown = 0
    first_unknown_sample: Optional[int] = None
    first_occ_sample: Optional[int] = None

    # T4/T5: when the grid was built by the C++ backend (or the caller forces it),
    # all swept-part OBBs are evaluated in a single obb_grid_counts_batch call;
    # when corridor_native_backend=True, r_mats/centers/sizes came directly from C++.
    # 20261208-03b T1: with a target-exempt OBB the exempt sibling binding
    # (N,7) is preferred; a stale extension without it falls back to the
    # identical numpy reference path.
    use_cpp_obb = bool(getattr(grid, "cpp_backend", False)) if cpp_backend is None else bool(cpp_backend)
    exempt_cpp = False
    if exempt is not None and use_cpp_obb:
        try:
            from cpp_core import spatial_3d_has  # noqa: PLC0415
            exempt_cpp = bool(spatial_3d_has("obb_grid_counts_batch_exempt"))
        except Exception:
            exempt_cpp = False

    def _row_counts(row: np.ndarray) -> dict[str, int]:
        return {
            "free": int(row[0]), "occ": int(row[1]), "shadow": int(row[2]),
            "unseen": int(row[3]), "out": int(row[4]), "intersecting": int(row[5]),
            "occ_exempted": int(row[6]) if len(row) > 6 else 0,
        }

    def _obb_batch_cpp(r_mats_a: np.ndarray, centers_a: np.ndarray,
                       sizes_a: np.ndarray) -> np.ndarray:
        from cpp_core import require_cpp_spatial_3d  # noqa: PLC0415

        mod = require_cpp_spatial_3d()
        if exempt is not None:
            ex_R, ex_c, ex_sz, ex_pad = exempt
            return np.asarray(mod.obb_grid_counts_batch_exempt(
                np.ascontiguousarray(grid.grid, dtype=np.uint8),
                (float(grid.origin_m[0]), float(grid.origin_m[1]), float(grid.origin_m[2])),
                float(grid.voxel_size_m),
                np.ascontiguousarray(r_mats_a),
                np.ascontiguousarray(centers_a),
                np.ascontiguousarray(sizes_a),
                np.ascontiguousarray(ex_R),
                (float(ex_c[0]), float(ex_c[1]), float(ex_c[2])),
                (float(ex_sz[0]), float(ex_sz[1]), float(ex_sz[2])),
                float(ex_pad),
            ), dtype=np.int64)
        return np.asarray(mod.obb_grid_counts_batch(
            np.ascontiguousarray(grid.grid, dtype=np.uint8),
            (float(grid.origin_m[0]), float(grid.origin_m[1]), float(grid.origin_m[2])),
            float(grid.voxel_size_m),
            np.ascontiguousarray(r_mats_a),
            np.ascontiguousarray(centers_a),
            np.ascontiguousarray(sizes_a),
        ), dtype=np.int64)

    all_boxes: Optional[list[dict[str, Any]]] = None
    obb_lookup: dict[tuple[int, str], dict[str, int]] = {}
    obb_centers: dict[tuple[int, str], np.ndarray] = {}
    part_labels = [str(p["label"]) for p in parts]
    batch_ok = use_cpp_obb and (exempt is None or exempt_cpp)
    if native_r_mats is not None and native_centers is not None and native_sizes is not None and len(parts) > 0:
        n_parts = len(part_labels)
        if batch_ok:
            arr = _obb_batch_cpp(native_r_mats, native_centers, native_sizes)
            for si_o in range(len(dense)):
                base_i = si_o * n_parts
                for pi_o, label_o in enumerate(part_labels):
                    idx_f = base_i + pi_o
                    obb_lookup[(si_o, label_o)] = _row_counts(arr[idx_f])
                    obb_centers[(si_o, label_o)] = native_centers[idx_f]
        else:
            for si_o in range(len(dense)):
                base_i = si_o * n_parts
                for pi_o, label_o in enumerate(part_labels):
                    idx_f = base_i + pi_o
                    obb_lookup[(si_o, label_o)] = _obb_grid_counts(
                        grid, native_r_mats[idx_f], native_centers[idx_f], native_sizes[idx_f],
                        target_exempt_obb=target_exempt_obb,
                    )
                    obb_centers[(si_o, label_o)] = native_centers[idx_f]
    elif batch_ok:
        r_mats_l: list[np.ndarray] = []
        centers_l: list[np.ndarray] = []
        sizes_l: list[np.ndarray] = []
        order: list[tuple[int, str]] = []
        all_boxes = []
        for si, q in enumerate(dense):
            boxes = _world_part_boxes(cm, parts, q)
            all_boxes.append(boxes)
            for part in parts:
                label = str(part["label"])
                if label not in boxes:
                    continue
                R, center, size, _corners = boxes[label]
                order.append((si, label))
                r_mats_l.append(np.asarray(R, dtype=np.float64))
                centers_l.append(np.asarray(center, dtype=np.float64))
                sizes_l.append(np.asarray(size, dtype=np.float64))
        if order:
            arr = _obb_batch_cpp(np.stack(r_mats_l), np.stack(centers_l), np.stack(sizes_l))
            for (si_o, label_o), row, cvec in zip(order, arr, centers_l):
                obb_lookup[(si_o, label_o)] = _row_counts(row)
                obb_centers[(si_o, label_o)] = cvec

    ex_c_t = exempt[1] if exempt is not None else None
    ex_sz_t = exempt[2] if exempt is not None else None
    for si, q in enumerate(dense):
        boxes = None
        if not obb_lookup:
            boxes = all_boxes[si] if all_boxes is not None else _world_part_boxes(cm, parts, q)
        for part in parts:
            label = str(part["label"])
            c = obb_lookup.get((si, label))
            center = obb_centers.get((si, label))
            if c is None:
                if boxes is None:
                    boxes = all_boxes[si] if all_boxes is not None else _world_part_boxes(cm, parts, q)
                if label not in boxes:
                    continue
                R, center, size, _corners = boxes[label]
                c = _obb_grid_counts(grid, R, center, size,
                                     target_exempt_obb=target_exempt_obb)
            st = per_part[label]
            st["occ_hits"] += c["occ"]
            st["occ_exempted_hits"] += int(c.get("occ_exempted", 0))
            st["unk_shadow_hits"] += c["shadow"]
            st["unk_unseen_hits"] += c["unseen"] + c["out"]
            st["out_of_bounds_hits"] += c["out"]
            st["free_hits"] += c["free"]
            if c["occ"]:
                st["occ_samples"] += 1
                if first_occ_sample is None:
                    first_occ_sample = si
            if unknown_policy == "occ_only":
                unk_c = 0
            elif (unknown_policy == "allow_target_halo_shadow"
                    and ex_c_t is not None and center is not None):
                in_halo = float(np.linalg.norm(
                    np.asarray(center, dtype=np.float64) - ex_c_t)
                ) <= 0.5 * float(np.max(ex_sz_t)) + halo_r
                unk_c = c["unseen"] + c["out"] if in_halo else c["shadow"] + c["unseen"] + c["out"]
            else:
                unk_c = c["shadow"] + c["unseen"] + c["out"]
            if unk_c:
                st["unknown_samples"] += 1
                if first_unknown_sample is None:
                    first_unknown_sample = si
            counted_unknown += int(unk_c)
            totals["occ"] += c["occ"]
            totals["occ_exempted"] += int(c.get("occ_exempted", 0))
            totals["shadow"] += c["shadow"]
            totals["unseen"] += c["unseen"] + c["out"]
            totals["out"] += c["out"]
            totals["free"] += c["free"]
            if si == 0:
                totals["origin_blind"] += c["unseen"] + c["out"]

    if totals["occ"] > max_occ_v:
        corridor_verdict = "BLOCKED"
    elif counted_unknown > max_unk_v or totals["free"] == 0:
        corridor_verdict = "UNKNOWN"
    else:
        corridor_verdict = "PASS"
    overall = _overall_audit_verdict(rigid_verdict, corridor_verdict)
    diagnostics = {
        "first_rigid_sample": first_rigid_sample,
        "first_occ_sample": first_occ_sample,
        "first_unknown_sample": first_unknown_sample,
        "swept_parts": [str(p["label"]) for p in parts],
        "refine_iterations": int(refine_iterations),
        "held_box_m": None if held_box_m is None else [float(v) for v in held_box_m],
        "bracket_cfg": dict(bracket_cfg) if bracket_cfg is not None else "PROVISIONAL_CAM_BRACKET_BOX_LINK6",
        "unknown_policy": str(unknown_policy),
        "target_exempt_obb": {
            "center": [float(v) for v in exempt[1]],
            "size_m": [float(v) for v in exempt[2]],
            "pad_m": float(exempt[3]),
        } if exempt is not None else None,
    }
    return CorridorAuditReport(
        rigid_verdict=rigid_verdict,
        corridor_verdict=corridor_verdict,
        overall_verdict=overall,
        occ_hits=int(totals["occ"]),
        unk_shadow_hits=int(totals["shadow"]),
        unk_unseen_hits=int(totals["unseen"]),
        out_of_bounds_hits=int(totals["out"]),
        free_hits=int(totals["free"]),
        origin_blind_hits=int(totals["origin_blind"]),
        per_part_stats=per_part,
        rigid_hits=rigid_hits,
        checked_samples=int(len(dense)),
        densified_samples=int(len(dense)),
        step_deg=step,
        max_swept_disp_m=sweep,
        max_vertex_step_m=max_vertex_step,
        refine_iterations=int(refine_iterations),
        occ_exempted_hits=int(totals["occ_exempted"]),
        counted_unknown_hits=int(counted_unknown),
        diagnostics=diagnostics,
    )
