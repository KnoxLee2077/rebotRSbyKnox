"""--IK multi-candidate grasp planning (pure math, never touches hardware).

Local rig code for ``scripts/main.py --IK``. Three grasp TEMPLATES taught by
hand (Log/stop/20261110-191943 / -191655 / -191802) are stored relative to
the detected block, re-instantiated on every detection, IK-solved on a
PRIVATE pinocchio model (no race with the 500 Hz control loop), and turned
into fully pre-verified joint trajectories:

    demo / approach : J  home   -> raised   (pregrasp + demo_raise_m, +Z)
                      C  raised -> pregrasp (straight down)
                      C  pregrasp -> grasp  (straight along tool-x)
    after close     : C  grasp  -> lift     (straight up, largest feasible dz)
                      J  lift   -> home

J = joint-space minimum-jerk (no IK along the way -> no branch flips, no
singularity twitching); C = Cartesian straight line (SE(3) geodesic + CLIK,
same as the SDK move_to_traj), with a joint-interpolation fallback that is
only accepted when the TCP stays within line_tol of the straight line.

Every trajectory is checked BEFORE anything moves: joint-limit margin,
per-sample joint step, joint velocity / acceleration, finger / camera /
wrist clearance above the table, and endpoint pose error.

Block frame (base frame, all horizontal):
    e_short, e_long  block top-face axes, each signed to point AWAY from the
                     base ("outward", dot with the radial unit >= 0)
    origin           xy centre: min-area-rect of the top band when
                     center_source=top_surface (the default, same as
                     measure_top_surface_base); ordinary-G back-projected
                     best.position when center_source=ordinary. z of the
                     TCP is still table_z_fn + tcp_height_m.

Template orientation:
    approach_axis    vertical | short | long. For short/long the horizontal
                     approach heading is +e_axis (outward: the gripper comes
                     from the base-side face and pushes away from the base),
                     rotated by heading_offset_deg about +Z, then tilted
                     tilt_below_horizontal_deg down.
    jaw_axis         short | long: tool-y (finger opening axis) along it.
    tool_z_hint      up | outward: the tool-y sign is chosen so tool-z points
                     up (side grasps — the wrist camera stays above the
                     table) or outward (vertical — camera on the far side, as
                     taught).
Template position: TCP = origin + offset_short_m*e_short + offset_long_m*e_long,
z = table + tcp_height_m, then raised if any finger point would be lower
than table + fingertip_clearance_m.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

try:
    from .base_frame_grasp import _points_m, flying_pixels, trim_outliers
except ImportError:  # pragma: no cover - flat import when run from utils/
    from base_frame_grasp import _points_m, flying_pixels, trim_outliers


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

# Defaults derived offline from the three taught logs (see
# scripts/ik_offline_check.py --derive). config/default.yaml
# grasp_pipeline.ik_candidates.templates overrides these.
DEFAULT_TEMPLATES: list[dict[str, Any]] = [
    {
        "name": "top_down",
        "label": "vertical, jaw on long faces",
        "approach_axis": "vertical",
        "tilt_below_horizontal_deg": 90.0,
        "heading_offset_deg": 0.0,
        "jaw_axis": "short",
        "tool_z_hint": "outward",
        "offset_short_m": -0.0176,
        "offset_long_m": 0.0092,
        "tcp_height_m": 0.0072,
        "q_taught_deg": [40.9, 132.5, 109.5, -66.8, -2.4, -49.9],
        # J4 reaches its -90 deg limit ~6 cm above this folded vertical
        # grasp; 4.5 cm keeps 10 deg margin and the fingertips ~1 cm above
        # the block top.
        "pregrasp_offset_m": 0.045,
        "source": "Log/stop/20261110-191943_orange_rectangular_block",
    },
    {
        "name": "side_long",
        "label": "side, push along long axis, jaw on long faces",
        "approach_axis": "long",
        "tilt_below_horizontal_deg": 19.9,
        "heading_offset_deg": 0.0,
        "jaw_axis": "short",
        "tool_z_hint": "up",
        "offset_short_m": -0.0111,
        "offset_long_m": 0.0123,
        "tcp_height_m": 0.0173,
        "q_taught_deg": [17.7, 123.9, 58.1, 5.0, -67.0, -58.0],
        "source": "Log/stop/20261110-191655_orange_rectangular_block",
    },
    {
        "name": "side_short",
        "label": "side, push along short axis, jaw on end faces",
        "approach_axis": "short",
        "tilt_below_horizontal_deg": 18.8,
        "heading_offset_deg": 0.0,
        "jaw_axis": "long",
        "tool_z_hint": "up",
        "offset_short_m": -0.0017,
        "offset_long_m": 0.0041,
        "tcp_height_m": 0.0288,
        "q_taught_deg": [66.2, 116.2, 38.2, 39.0, 59.2, 33.0],
        "source": "Log/stop/20261110-191802_orange_rectangular_block",
    },
]


@dataclass
class IKTemplate:
    name: str
    label: str
    approach_axis: str
    tilt_below_horizontal_deg: float
    heading_offset_deg: float
    jaw_axis: str
    tool_z_hint: str
    offset_short_m: float
    offset_long_m: float
    tcp_height_m: float
    q_taught_deg: list[float]
    source: str = ""
    pregrasp_offset_m: Optional[float] = None   # None = grasp_pipeline.grasp.pregrasp_offset_m
    sweep: Optional[dict[str, Any]] = None      # None = taught constants only

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "IKTemplate":
        t = cls(
            name=str(d["name"]),
            label=str(d.get("label", d["name"])),
            approach_axis=str(d.get("approach_axis", "vertical")).lower(),
            tilt_below_horizontal_deg=float(d.get("tilt_below_horizontal_deg", 90.0)),
            heading_offset_deg=float(d.get("heading_offset_deg", 0.0)),
            jaw_axis=str(d.get("jaw_axis", "short")).lower(),
            tool_z_hint=str(d.get("tool_z_hint", "up")).lower(),
            offset_short_m=float(d.get("offset_short_m", 0.0)),
            offset_long_m=float(d.get("offset_long_m", 0.0)),
            tcp_height_m=float(d.get("tcp_height_m", 0.01)),
            q_taught_deg=[float(v) for v in d["q_taught_deg"]],
            source=str(d.get("source", "")),
            pregrasp_offset_m=(None if d.get("pregrasp_offset_m") is None else float(d["pregrasp_offset_m"])),
            sweep=(dict(d["sweep"]) if d.get("sweep") else None),
        )
        if t.sweep is not None:
            for key in ("tilt_deg", "heading_offset_deg"):
                rng = t.sweep.get(key)
                if rng is None:
                    continue
                lo, hi, st = (float(v) for v in rng)
                if st <= 0.0 or lo > hi:
                    raise ValueError(f"template {t.name}: sweep.{key} needs [lo,hi,step] with lo<=hi, step>0")
            jaws = t.sweep.get("jaw_sign")
            if jaws is not None and any(int(j) not in (-1, 1) for j in jaws):
                raise ValueError(f"template {t.name}: sweep.jaw_sign values must be +-1")
        if t.approach_axis not in ("vertical", "short", "long"):
            raise ValueError(f"template {t.name}: approach_axis must be vertical|short|long")
        if t.jaw_axis not in ("short", "long"):
            raise ValueError(f"template {t.name}: jaw_axis must be short|long")
        if t.approach_axis == t.jaw_axis:
            raise ValueError(f"template {t.name}: jaw_axis cannot equal approach_axis")
        if t.tool_z_hint not in ("up", "outward"):
            raise ValueError(f"template {t.name}: tool_z_hint must be up|outward")
        if len(t.q_taught_deg) != 6:
            raise ValueError(f"template {t.name}: q_taught_deg needs 6 values")
        if not (0.0 <= t.tilt_below_horizontal_deg <= 90.0):
            raise ValueError(f"template {t.name}: tilt_below_horizontal_deg must be in [0, 90]")
        return t

    @property
    def q_taught(self) -> np.ndarray:
        return np.radians(np.asarray(self.q_taught_deg, dtype=np.float64))

    @property
    def is_side(self) -> bool:
        return self.approach_axis != "vertical"


def load_templates(ik_cfg: Optional[dict[str, Any]]) -> list[IKTemplate]:
    raw = (ik_cfg or {}).get("templates") or DEFAULT_TEMPLATES
    return [IKTemplate.from_dict(d) for d in raw]


# ---------------------------------------------------------------------------
# Block frame from the snapshot
# ---------------------------------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _rotz(v: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]], dtype=np.float64)


def _axis_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle between two LINES (mod 180) in the XY plane."""
    d = math.degrees(math.atan2(a[1], a[0]) - math.atan2(b[1], b[0]))
    return abs((d + 90.0) % 180.0 - 90.0)


def _top_cloud_base(depth_mm, mask, K, T_cam2base, *, erode_px, band_m, min_points, top_quantile=0.90):
    """Same cloud steps as base_frame_grasp.measure_top_surface_base, but
    returns the top-band points so the face ORIENTATION can be measured."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if erode_px > 0:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, kern)
    if int(m.sum()) < min_points:
        return None
    mm = np.asarray(depth_mm, dtype=np.float32)
    valid = np.isfinite(mm) & (mm > 0)
    sel = (m > 0) & valid & ~flying_pixels(mm, valid)
    if int(sel.sum()) < min_points:
        return None
    vs, us = np.nonzero(sel)
    z_m = mm[vs, us].astype(np.float64) / 1000.0
    pts_cam = _points_m(us, vs, z_m, np.asarray(K, dtype=np.float64))
    T = np.asarray(T_cam2base, dtype=np.float64)
    pts = pts_cam @ T[:3, :3].T + T[:3, 3]
    keep, _ = trim_outliers(pts[:, 2], mult=3.0, min_width=0.02)
    if int(keep.sum()) < max(5, min_points // 3):
        return None
    pts = pts[keep]
    z_top = float(np.quantile(pts[:, 2], top_quantile))
    top = pts[np.abs(pts[:, 2] - z_top) <= band_m / 2.0]
    if len(top) < 8:
        return None
    return top, z_top


def measure_block_frame(
    grasp: Any,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    erode_px: int = 3,
    band_m: float = 0.008,
    min_points: int = 30,
    min_rect_aspect: float = 1.25,
    max_axis_disagree_deg: float = 20.0,
    ambiguous_cos: float = 0.26,
    center_source: str = "top_surface",
) -> Optional[dict[str, Any]]:
    """Block top-face frame in the base frame (see module doc).

    Centre: min-area-rect centre of the top band (identical to
    measure_top_surface_base) when center_source is top_surface — the
    default, bit-identical to the pre-switch behaviour. When
    center_source is ordinary, xy is T_cam2base @ grasp.position (the
    ordinary-G estimate_grasps point, before insertion_depth_m). Axes
    always come from the top-band rect / detector average. Returns None
    when no usable measurement. grasp.position is None under ordinary
    falls back to top_surface and records center_fallback_reason.
    """
    src = str(center_source or "top_surface")
    if src not in ("top_surface", "ordinary"):
        raise ValueError(f"center_source must be top_surface|ordinary, got {src!r}")
    T = np.asarray(T_cam2base, dtype=np.float64)
    info: dict[str, Any] = {}
    det_short = None
    rot = getattr(grasp, "rotation", None)
    if rot is not None:
        ob = T[:3, :3] @ np.asarray(rot, dtype=np.float64)[:, 1]
        if math.hypot(ob[0], ob[1]) > 1e-6:
            det_short = _unit(np.array([ob[0], ob[1], 0.0]))

    cloud = None
    if getattr(grasp, "mask", None) is not None:
        cloud = _top_cloud_base(depth_mm, grasp.mask, K, T, erode_px=erode_px, band_m=band_m, min_points=min_points)

    top_xy: Optional[np.ndarray] = None
    z_top: Optional[float] = None
    e_short = None
    axis_src = None
    if cloud is not None:
        top, z_top = cloud
        rect = cv2.minAreaRect(top[:, :2].astype(np.float32).reshape(-1, 1, 2))
        (cx, cy), _, _ = rect
        box = cv2.boxPoints(rect).astype(np.float64)
        e1, e2 = box[1] - box[0], box[2] - box[1]
        l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
        short_v, long_v = (e1, e2) if l1 <= l2 else (e2, e1)
        s_len, l_len = min(l1, l2), max(l1, l2)
        cloud_short = _unit(np.array([short_v[0], short_v[1], 0.0]))
        info.update(n_top=int(len(top)),
                    top_rect_m=[s_len, l_len], cloud_short_az_deg=math.degrees(math.atan2(cloud_short[1], cloud_short[0])))
        aspect = l_len / max(s_len, 1e-6)
        use_cloud = aspect >= min_rect_aspect and (
            det_short is None or _axis_angle_deg(cloud_short, det_short) <= max_axis_disagree_deg)
        if use_cloud and det_short is not None:
            # Two independent ~+-5 deg estimates of the same line (metric
            # top-face rect vs projected image rect): average them. On the
            # three taught logs this halves the yaw scatter.
            d = det_short if float(np.dot(det_short, cloud_short)) >= 0.0 else -det_short
            e_short, axis_src = _unit(cloud_short + d), "mean(top_surface_rect,detector)"
        elif use_cloud:
            e_short, axis_src = cloud_short, "top_surface_rect"
        elif det_short is not None:
            e_short, axis_src = det_short, "detector_short_axis"
        else:
            e_short, axis_src = cloud_short, "top_surface_rect_low_aspect"
        top_xy = np.array([cx, cy], dtype=np.float64)
    else:
        if det_short is None:
            return None
        e_short, axis_src = det_short, "detector_short_axis"

    p_base = None
    if grasp is not None and getattr(grasp, "position", None) is not None:
        p_base = T[:3, :3] @ np.asarray(grasp.position, dtype=np.float64) + T[:3, 3]
    ord_xy = None if p_base is None else p_base[:2].copy()
    if top_xy is not None:
        info["center_xy_top_surface"] = top_xy.tolist()
    if ord_xy is not None:
        info["center_xy_ordinary"] = ord_xy.tolist()

    if src == "ordinary":
        if ord_xy is not None:
            center = ord_xy
            info["center_source"] = "ordinary"
            if z_top is None:
                z_top = float(p_base[2])
        elif top_xy is not None:
            center = top_xy
            info["center_source"] = "top_surface"
            info["center_fallback_reason"] = "grasp.position is None"
        else:
            return None
    else:
        if top_xy is not None:
            center = top_xy
            info["center_source"] = "top_surface"
        elif ord_xy is not None:
            center = ord_xy
            info["center_source"] = "center_pixel_fallback"
            z_top = float(p_base[2])
        else:
            return None

    if det_short is not None:
        info["detector_short_az_deg"] = math.degrees(math.atan2(det_short[1], det_short[0]))
    e_long = np.array([-e_short[1], e_short[0], 0.0])
    radial = _unit(np.array([center[0], center[1], 0.0]))
    amb = {}
    axes = {}
    for nm, e in (("short", e_short), ("long", e_long)):
        d = float(np.dot(e, radial))
        if d < 0.0:
            e = -e
            d = -d
        axes[nm] = e
        amb[nm] = d < ambiguous_cos
    info.update(
        center_xy=center.tolist(),
        z_top=float(z_top),
        e_short=axes["short"].tolist(),
        e_long=axes["long"].tolist(),
        radial=radial.tolist(),
        axis_source=axis_src,
        ambiguous=amb,
        short_az_deg=math.degrees(math.atan2(axes["short"][1], axes["short"][0])),
        long_az_deg=math.degrees(math.atan2(axes["long"][1], axes["long"][0])),
    )
    return info


# ---------------------------------------------------------------------------
# Template -> grasp pose
# ---------------------------------------------------------------------------

@dataclass
class FingerGeom:
    """Finger check points in the TCP (gripper_end) frame: the fingertip
    plane at +beyond along tool-x, the finger bases finger_len behind it,
    each at +-half_span along tool-y and +-half_thickness along tool-z."""
    half_span_m: float = 0.04
    beyond_tcp_m: float = 0.0
    finger_len_m: float = 0.042
    half_thickness_m: float = 0.010

    def points_local(self) -> np.ndarray:
        pts = []
        for dx in (self.beyond_tcp_m, self.beyond_tcp_m - self.finger_len_m):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    pts.append([dx, sy * self.half_span_m, sz * self.half_thickness_m])
        return np.asarray(pts, dtype=np.float64)


def compose_grasp_pose(
    tpl: IKTemplate,
    frame: dict[str, Any],
    *,
    sign_short: float = 1.0,
    sign_long: float = 1.0,
    jaw_sign: Optional[float] = None,
    table_z_fn: Callable[[float, float], float],
    finger: FingerGeom,
    clearance_m: float,
    max_raise_m: float = 0.015,
) -> tuple[Optional[np.ndarray], dict[str, Any]]:
    """T_grasp (4x4) for one template on one block frame. jaw_sign None =
    pick from tool_z_hint; sign_* flip the outward-signed axes (only used
    for ambiguous axes)."""
    a = {"short": np.asarray(frame["e_short"]) * sign_short, "long": np.asarray(frame["e_long"]) * sign_long}
    down = np.array([0.0, 0.0, -1.0])
    info: dict[str, Any] = {"sign_short": sign_short, "sign_long": sign_long}
    if tpl.approach_axis == "vertical":
        x = down.copy()
    else:
        h = _rotz(a[tpl.approach_axis], math.radians(tpl.heading_offset_deg))
        el = math.radians(tpl.tilt_below_horizontal_deg)
        x = _unit(math.cos(el) * h + math.sin(el) * down)
    y0 = a[tpl.jaw_axis] - float(np.dot(a[tpl.jaw_axis], x)) * x
    if np.linalg.norm(y0) < 0.3:
        info["rejected"] = "jaw axis nearly parallel to approach"
        return None, info
    y0 = _unit(y0)
    hint = np.array([0.0, 0.0, 1.0]) if tpl.tool_z_hint == "up" else np.asarray(frame["radial"], dtype=np.float64)
    z_plus = np.cross(x, y0)
    hint_dot = float(np.dot(z_plus, hint))
    if jaw_sign is None:
        jaw_sign = 1.0 if hint_dot >= 0.0 else -1.0
    y = y0 * jaw_sign
    z = np.cross(x, y)
    info.update(jaw_sign=jaw_sign, tool_z_hint_dot=float(np.dot(z, hint)))
    R = np.column_stack([x, y, z])

    c = np.asarray(frame["center_xy"], dtype=np.float64)
    pxy = c + tpl.offset_short_m * a["short"][:2] + tpl.offset_long_m * a["long"][:2]
    table_z = float(table_z_fn(float(pxy[0]), float(pxy[1])))
    p = np.array([pxy[0], pxy[1], table_z + tpl.tcp_height_m])

    fp = p + finger.points_local() @ R.T
    tz = np.array([table_z_fn(float(q[0]), float(q[1])) for q in fp])
    low = float(np.min(fp[:, 2] - tz))
    raise_m = max(0.0, clearance_m - low)
    info.update(table_z=table_z, finger_low_above_table_m=low, raised_m=raise_m)
    if raise_m > max_raise_m:
        info["rejected"] = f"finger floor needs +{raise_m*1000:.1f} mm (> {max_raise_m*1000:.0f} mm) — template does not fit"
        return None, info
    p[2] += raise_m
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T, info


# ---------------------------------------------------------------------------
# Planner (private pinocchio model)
# ---------------------------------------------------------------------------

@dataclass
class MotionLimits:
    dt: float = 0.01
    # generation targets
    demo_joint_vel: float = 0.45      # rad/s peak (min-jerk) for demo J moves
    demo_joint_acc: float = 1.0       # rad/s^2 peak
    exec_joint_vel: float = 0.60
    exec_joint_acc: float = 1.5
    approach_lin_vel: float = 0.03    # m/s peak, raised->pregrasp->grasp
    lift_lin_vel: float = 0.04        # m/s peak, lift after close
    ang_vel: float = 0.30             # rad/s peak for Cartesian segments
    retreat_scale: float = 0.6        # retreat / abort speeds = scale * exec
    min_segment_s: float = 1.5
    # hard verification limits (every trajectory is refused above these)
    max_joint_step_deg: float = 1.0   # per dt sample
    max_joint_vel: float = 1.0        # rad/s
    max_joint_acc: float = 4.0        # rad/s^2
    end_margin_deg: float = 10.0      # IK endpoints
    path_margin_deg: float = 5.0      # every sample
    finger_clearance_m: float = 0.005
    body_clearance_m: float = 0.02    # camera, wrist links, gripper housing
    line_tol_m: float = 0.003         # joint-interp fallback for C segments
    line_tol_deg: float = 3.0
    branch_tol_deg: float = 45.0      # |q_grasp - q_taught| per joint
    # none | j1_first — split home<->pose joint moves at a mid waypoint so J1
    # turns alone (arm stays folded) instead of swinging while J2..J6 unfold.
    joint_staging: str = "none"
    # cartesian: CLIK straight line (default; trajectories unchanged).
    # joint_if_straight: approach tries a joint-space min-jerk first and
    # keeps it only when the TCP stays inside line_tol_m / line_tol_deg.
    approach_method: str = "cartesian"


class ArmPlanner:
    """IK / FK / trajectory generation + verification on a private model."""

    def __init__(self, T_hand_eye: Optional[np.ndarray], limits: MotionLimits, finger: FingerGeom,
                 table_z_fn: Callable[[float, float], float], model: Any = None, n: int = 6,
                 collision_cfg: Optional[dict[str, Any]] = None) -> None:
        import pinocchio as pin
        from reBotArm_control_py.kinematics.inverse_kinematics import IKParams
        from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame, load_robot_model
        from reBotArm_control_py.trajectory import IKParams as ClikIKParams

        self.pin = pin
        self.model = model if model is not None else load_robot_model()
        self.data = self.model.createData()
        self.fid = self.model.getFrameId(get_end_effector_frame())
        self.n = n
        self.lo = np.asarray(self.model.lowerPositionLimit[:n], dtype=np.float64)
        self.hi = np.asarray(self.model.upperPositionLimit[:n], dtype=np.float64)
        # identical to RebotArmEndPose's solvers
        self.ik_params = IKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
        self.clik_params = ClikIKParams(max_iter=200, tolerance=1e-4, damping=1e-6, step_size=0.8)
        self.T_he = None if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64)
        self.lim = limits
        self.finger = finger
        self.finger_local = finger.points_local()
        self.table_z_fn = table_z_fn
        self.body_fids = [self.model.getFrameId(nm) for nm in ("link5", "link6") if self.model.existFrame(nm)]
        # gripper housing between the finger bases and link6 (local tool-x)
        self.housing_local = np.array([[-0.08, 0.0, 0.0], [-0.12, 0.0, 0.0]])
        # mesh collision checking (utils/rs_kinematics, restored from
        # backup/pre-purge-20261107). Built lazily — planning must never
        # fail just because collision geometry cannot load.
        cc = dict(collision_cfg or {})
        self._col_enabled = bool(cc.get("enabled", False))
        self._col_bracket = cc.get("camera_bracket")          # None = UNMEASURED
        self._col_step_deg = float(cc.get("sample_step_deg", 1.0))
        self._cm = None           # CollisionModel once built
        self._col_robot = None    # RobotModel behind it
        self._col_error: Optional[str] = None

    # -- kinematics --------------------------------------------------------
    def _pad(self, q: np.ndarray) -> np.ndarray:
        qq = np.zeros(self.model.nq)
        qq[: self.n] = np.asarray(q, dtype=np.float64)[: self.n]
        return qq

    def fk(self, q: np.ndarray) -> np.ndarray:
        self.pin.framesForwardKinematics(self.model, self.data, self._pad(q))
        return self.data.oMf[self.fid].homogeneous.copy()

    def margin_deg(self, q: np.ndarray) -> float:
        q = np.asarray(q)[: self.n]
        return float(np.degrees(np.min(np.minimum(q - self.lo, self.hi - q))))

    def wrap_j6(self, q: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """J6 representation (+-2pi) closest to ref that stays in limits."""
        q = np.asarray(q, dtype=np.float64).copy()
        best = q[5]
        for k in (-1, 1):
            c = q[5] + k * 2.0 * math.pi
            if self.lo[5] <= c <= self.hi[5] and abs(c - ref[5]) < abs(best - ref[5]):
                best = c
        q[5] = best
        return q

    def ik(self, T: np.ndarray, seeds: Sequence[np.ndarray], prefer: np.ndarray,
           margin_deg: Optional[float] = None) -> tuple[Optional[np.ndarray], dict[str, Any]]:
        """Single-seeded solves (like move_to_traj) from each seed; keep the
        valid solution closest (max-abs) to `prefer`."""
        from reBotArm_control_py.kinematics.inverse_kinematics import pos_rot_to_se3, solve_ik

        m = self.lim.end_margin_deg if margin_deg is None else margin_deg
        tgt = pos_rot_to_se3(np.asarray(T[:3, 3], dtype=np.float64).copy(), np.asarray(T[:3, :3], dtype=np.float64).copy())
        best, best_d, tried = None, float("inf"), []
        for s in seeds:
            if s is None:
                continue
            r = solve_ik(self.model, self.data, self.fid, tgt, np.asarray(s, dtype=np.float64)[: self.n],
                         self.ik_params, controlled_joints=self.n)
            if not r.success:
                tried.append("no_converge")
                continue
            q = self.wrap_j6(np.asarray(r.q[: self.n], dtype=np.float64), prefer)
            Tq = self.fk(q)
            if np.linalg.norm(Tq[:3, 3] - T[:3, 3]) > 1e-3 or _rot_err_deg(Tq[:3, :3], T[:3, :3]) > 0.5:
                tried.append("fk_mismatch")
                continue
            if self.margin_deg(q) < m:
                tried.append(f"margin {self.margin_deg(q):.1f}<{m:.0f}deg")
                continue
            d = float(np.max(np.abs(q - prefer)))
            tried.append("ok")
            if d < best_d:
                best, best_d = q, d
        return best, {"tried": tried}

    # -- multi-solution IK ----------------------------------------------------
    def _extra_ik_seeds(self, q_seed: np.ndarray) -> list[np.ndarray]:
        """Deterministic extra seeds, ported from
        backup/pre-purge-20261107:scripts/rs_kinematics/solve.py
        _deterministic_extra_seeds: mid-range pose, mirror-j1, bias-j23.
        No locked joints here (ArmPlanner never locks)."""
        mid = 0.5 * (self.lo + self.hi)
        out = [mid.copy()]
        m = mid.copy()
        m[0] = -q_seed[0] if self.lo[0] <= -q_seed[0] <= self.hi[0] else mid[0]
        out.append(m)
        m = mid.copy()
        m[1], m[2] = 0.7 * self.hi[1], 0.35 * self.hi[2]
        out.append(m)
        return out

    def task_sv_min(self, q: np.ndarray) -> float:
        """Min sigma of the scaled 6-dof task Jacobian at q — same unit
        convention as the tag's task_jacobian: position rows /0.30 m so all
        rows are angle-equivalent (rs_kinematics.TASK_POS_SCALE_M)."""
        pin = self.pin
        J = pin.computeFrameJacobian(self.model, self.data, self._pad(q),
                                     self.fid, pin.LOCAL_WORLD_ALIGNED)
        J = np.asarray(J[:, : self.n], dtype=np.float64)
        J[:3] /= 0.30
        sv = np.linalg.svd(J, compute_uv=False)
        return float(sv[-1]) if sv.size else 0.0

    def ik_all(self, T: np.ndarray, seeds: Sequence[np.ndarray],
               prefer: np.ndarray, margin_deg: Optional[float] = None,
               dedup_tol_deg: float = 2.0, extra_seeds: int = 3,
               max_solutions: int = 8) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Every valid, deduplicated IK solution for one T (ik() stays
        single-solution). Seeds = caller seeds + _extra_ik_seeds (the tag's
        deterministic set). Out-of-limit seeds are clamped, not refused —
        unlike tag solve_ik — and recorded in info['clamped']. Same validity
        gate as ik(): converge, FK within 1 mm / 0.5 deg, joint margin.
        Solutions carry sv_min / near_singular (0.02 eps, tag SINGULAR_EPS)
        for scoring, sorted by distance to prefer."""
        from reBotArm_control_py.kinematics.inverse_kinematics import pos_rot_to_se3, solve_ik

        prefer = np.asarray(prefer, dtype=np.float64)[: self.n]
        m = self.lim.end_margin_deg if margin_deg is None else margin_deg
        tgt = pos_rot_to_se3(np.asarray(T[:3, 3], dtype=np.float64).copy(), np.asarray(T[:3, :3], dtype=np.float64).copy())
        named_seeds = [(f"seed{i}", s) for i, s in enumerate(seeds)]
        named_seeds += [(f"extra:{nm}", s) for nm, s in
                        zip(("mid-range", "mirror-j1", "bias-j23"),
                            self._extra_ik_seeds(prefer))][: max(0, int(extra_seeds))]
        tried, clamped, sols = [], [], []
        for name, s in named_seeds:
            if s is None:
                continue
            s = np.asarray(s, dtype=np.float64)[: self.n]
            if not np.all(np.isfinite(s)):
                tried.append(f"{name}:non_finite")
                continue
            sc = np.minimum(np.maximum(s, self.lo), self.hi)
            if not np.array_equal(sc, s):
                clamped.append(name)
            r = solve_ik(self.model, self.data, self.fid, tgt, sc,
                         self.ik_params, controlled_joints=self.n)
            if not r.success:
                tried.append(f"{name}:no_converge")
                continue
            q = self.wrap_j6(np.asarray(r.q[: self.n], dtype=np.float64), prefer)
            Tq = self.fk(q)
            if np.linalg.norm(Tq[:3, 3] - T[:3, 3]) > 1e-3 or _rot_err_deg(Tq[:3, :3], T[:3, :3]) > 0.5:
                tried.append(f"{name}:fk_mismatch")
                continue
            mg = self.margin_deg(q)
            if mg < m:
                tried.append(f"{name}:margin {mg:.1f}<{m:.0f}deg")
                continue
            sv = self.task_sv_min(q)
            sols.append({"q": q, "seed": name, "margin_deg": mg,
                         "sv_min": sv, "near_singular": sv < 0.02,
                         "dq_prefer": float(np.max(np.abs(q - prefer)))})
            tried.append(f"{name}:ok")
        # dedup at dedup_tol_deg, nearest-to-prefer first (tag
        # solve_ik_candidates uses the same 2 deg radius)
        sols.sort(key=lambda s: s["dq_prefer"])
        kept = []
        for s in sols:
            if all(float(np.max(np.abs(s["q"] - k["q"]))) >= math.radians(dedup_tol_deg) for k in kept):
                kept.append(s)
            else:
                s["dedup"] = True
        info = {"tried": tried, "clamped": clamped,
                "n_attempts": len(tried), "n_solutions": len(kept)}
        return kept[: max_solutions], info

    def check_points(self, q: np.ndarray) -> dict[str, float]:
        """Clearance of every checked body point above the table (m)."""
        self.pin.framesForwardKinematics(self.model, self.data, self._pad(q))
        T = self.data.oMf[self.fid].homogeneous
        R, p = T[:3, :3], T[:3, 3]
        tz = self.table_z_fn
        fp = p + self.finger_local @ R.T
        finger = min(float(v[2] - tz(float(v[0]), float(v[1]))) for v in fp)
        body = []
        for v in (p + self.housing_local @ R.T):
            body.append(float(v[2] - tz(float(v[0]), float(v[1]))))
        for f in self.body_fids:
            v = self.data.oMf[f].translation
            body.append(float(v[2] - tz(float(v[0]), float(v[1]))))
        out = {"finger": finger, "body": min(body)}
        if self.T_he is not None:
            c = (T @ self.T_he)[:3, 3]
            out["camera"] = float(c[2] - tz(float(c[0]), float(c[1])))
        return out

    # -- mesh collision -----------------------------------------------------
    # Geometry-object name filters for scene checks. base_link is bolted to
    # the table stand: the tabletop box always intersects it, so table vs
    # base_link is structural, not a collision. Finger links are exempt only
    # where the caller says the jaw may surround the block (approach).
    _SCENE_SKIP_NAMES = ("base_link",)
    _FINGER_NAMES = ("gripper_left", "gripper_right")

    def _ensure_collision_model(self) -> bool:
        """Lazy CollisionModel on the same RS URDF. gripper_q models the
        fingers ~8 cm apart — the state the driver actually approaches
        with. Returns False (and records _col_error) when the geometry
        cannot load; planning then proceeds UNCHECKED, loudly."""
        if self._cm is not None or self._col_error is not None:
            return self._cm is not None
        try:
            from .rs_kinematics import CollisionModel, RobotModel
        except ImportError:  # pragma: no cover - flat import inside utils/
            from rs_kinematics import CollisionModel, RobotModel
        try:
            self._col_robot = RobotModel(gripper_q=(0.04, 0.04))
            # Unmeasured bracket stays an explicit gap (MISSING_GEOMETRY),
            # never an implied pass. Once measured it is attached on link6.
            missing = () if self._col_bracket else None
            self._cm = (CollisionModel(self._col_robot) if missing is None
                        else CollisionModel(self._col_robot, missing_geometry=missing))
            if self._col_bracket:
                self._attach_bracket(dict(self._col_bracket))
            if self._cm.geom is None:
                self._col_error = f"collision geom load failed: {self._cm.load_error}"
                self._cm = None
        except Exception as exc:
            self._cm = None
            self._col_error = f"collision model unavailable: {exc}"
        return self._cm is not None

    def _attach_bracket(self, spec: dict[str, Any]) -> None:
        """Camera-bracket box on link6 (upstream URDF is provenance-locked,
        so the geometry is added programmatically). spec: {size_m:[x,y,z],
        xyz_m:[..], rpy:[..]} in the link6 frame. Pairs follow the same
        auditable rule as CollisionModel: adjacent revolute / fixed-joint
        bodies are excluded, everything else is monitored."""
        pin, cm, robot = self.pin, self._cm, self._col_robot
        from pinocchio import hppfcl
        size = np.asarray(spec.get("size_m"), dtype=np.float64)
        xyz = np.asarray(spec.get("xyz_m"), dtype=np.float64)
        rpy = np.asarray(spec.get("rpy", [0.0, 0.0, 0.0]), dtype=np.float64)
        if size.shape != (3,) or xyz.shape != (3,) or np.any(size <= 0):
            raise ValueError(f"camera_bracket needs positive size_m[3]+xyz_m[3], got {spec}")
        jid = robot.model.getJointId("link6")
        go = pin.GeometryObject("camera_bracket", jid, robot.fid["link6"],
                                pin.SE3(pin.rpy.rpyToMatrix(*rpy), xyz),
                                hppfcl.Box(*(size / 2.0)))
        oid = cm.geom.addGeometryObject(go)
        parents = list(robot.model.parents)
        nq_per = [robot.model.joints[j].nq for j in range(len(robot.model.joints))]
        disabled = list(cm.disabled_pairs)
        keep = []
        for k in range(cm.geom.ngeoms - 1):
            pair = pin.CollisionPair(int(k), int(oid))
            idx = len(cm.geom.collisionPairs)
            cm.geom.addCollisionPair(pair)
            ja = cm.geom.geometryObjects[k].parentJoint
            jb = jid
            if parents[jb] == ja or parents[ja] == jb:
                child = jb if parents[jb] == ja else ja
                reason = (f"fixed joint '{robot.model.names[child]}' (rigid)"
                          if nq_per[child] == 0
                          else f"adjacent links sharing '{robot.model.names[child]}'")
                disabled.append(((cm.geom.geometryObjects[k].name, "camera_bracket"), reason))
            else:
                keep.append(idx)
        cm.disabled_pairs = tuple(disabled)
        cm.active = np.concatenate([cm.active, np.asarray(keep, dtype=np.int64)])

    def _collision_check_q(self, q: np.ndarray, scene: Any,
                           block_mode: str = "none") -> list[str]:
        """Hit list at one configuration: self pairs + scene objects with
        per-name filters. block_mode: 'all' | 'no_fingers' | 'none'."""
        from pinocchio import hppfcl
        cm = self._cm
        cm._update(np.asarray(q, dtype=np.float64))
        geom, gdata = cm.geom, cm.gdata
        hits = []
        for k in cm.active:
            pair = geom.collisionPairs[int(k)]
            result = hppfcl.CollisionResult()
            if hppfcl.collide(geom.geometryObjects[pair.first].geometry,
                              gdata.oMg[pair.first],
                              geom.geometryObjects[pair.second].geometry,
                              gdata.oMg[pair.second],
                              hppfcl.CollisionRequest(), result):
                hits.append(f"{geom.geometryObjects[pair.first].name}"
                            f"<->{geom.geometryObjects[pair.second].name}")
        if scene is not None:
            pin = self.pin
            for name, obj, T in scene.objects:
                is_block = name == "block"
                if is_block and block_mode == "none":
                    continue
                se3 = pin.SE3(np.asarray(T[:3, :3]), np.asarray(T[:3, 3]))
                for go in geom.geometryObjects:
                    gn = go.name
                    if gn.startswith(self._SCENE_SKIP_NAMES):
                        continue
                    if is_block and block_mode == "no_fingers" and \
                            gn.startswith(self._FINGER_NAMES):
                        continue
                    result = hppfcl.CollisionResult()
                    if hppfcl.collide(obj, se3, go.geometry,
                                      gdata.oMg[geom.getGeometryId(go.name)],
                                      hppfcl.CollisionRequest(), result):
                        hits.append(f"{name}<->{gn}")
        return hits

    def check_collision_traj(self, pts: np.ndarray, scene: Any,
                             block_mode: str = "none",
                             step_deg: Optional[float] = None) -> tuple[bool, dict[str, Any]]:
        """Mesh-collision gate over a generated trajectory. Samples every
        config within ~step_deg joint change of the previous checked one;
        both endpoints always checked. Returns (ok, info)."""
        info: dict[str, Any] = {"checked": 0, "hits": []}
        if not self._col_enabled:
            info["skipped"] = "collision check disabled"
            return True, info
        if not self._ensure_collision_model():
            info["skipped"] = self._col_error
            info["unchecked"] = True
            return True, info   # fail-open is a recorded event, not a pass
        pts = np.asarray(pts, dtype=np.float64)
        step = math.radians(self._col_step_deg if step_deg is None else step_deg)
        idxs = [0]
        for i in range(1, len(pts)):
            if float(np.max(np.abs(pts[i] - pts[idxs[-1]]))) >= step or i == len(pts) - 1:
                idxs.append(i)
        info["checked"] = len(idxs)
        for i in idxs:
            hits = self._collision_check_q(pts[i], scene, block_mode)
            if hits:
                info["hits"] += [f"{h} @sample{i}" for h in hits[:4]]
                info["first_sample"] = i
                return False, info
        return True, info

    # -- trajectory generation --------------------------------------------
    def _joint_T(self, q0: np.ndarray, q1: np.ndarray, vel: float, acc: float) -> float:
        """Segment duration from the peak-velocity (1.875 dq/T) and
        peak-acceleration (5.774 dq/T^2) of min-jerk, driven by the largest
        joint displacement."""
        dq = float(np.max(np.abs(np.asarray(q1, dtype=np.float64)[: self.n]
                                   - np.asarray(q0, dtype=np.float64)[: self.n])))
        return max(self.lim.min_segment_s, 1.875 * dq / vel,
                   math.sqrt(5.774 * dq / acc) if dq > 0 else 0.0)

    def joint_segment(self, q0: np.ndarray, q1: np.ndarray, vel: float, acc: float,
                      T_s: Optional[float] = None) -> np.ndarray:
        """Minimum-jerk joint interpolation; duration from _joint_T unless an
        explicit T_s is given (staged_joint_segment's j1 stage)."""
        q0 = np.asarray(q0, dtype=np.float64)[: self.n]
        q1 = np.asarray(q1, dtype=np.float64)[: self.n]
        T = self._joint_T(q0, q1, vel, acc) if T_s is None else float(T_s)
        return _min_jerk(q0, q1, T, self.lim.dt)

    def staged_joint_segment(self, q0: np.ndarray, q1: np.ndarray, vel: float, acc: float,
                             outbound: bool) -> tuple[np.ndarray, list[tuple[str, int]]]:
        """Joint move split at a mid waypoint (the j1_first staging policy):
          outbound (leave home) — stage 'j1' turns J1 alone while J2..J6 hold
            the start pose, then stage 'arm' moves J2..J6 while J1 holds;
          inbound (return home) — 'arm' folds first, 'j1' swings last.
        Each stage is a plain joint_segment at the same vel/acc, sharing its
        end row with the next stage's start (zero speed at the junction) —
        except the J1 stage, which is timed by the WHOLE-segment duration so
        J1's velocity/acceleration profile is identical to the unstaged
        motion (the staging A/B then isolates 'moves together with the arm'
        as the only difference). A stage whose travel is under 1e-6 rad is
        skipped. Returns (concatenated pts, [(stage_name, start_row)])."""
        q0 = np.asarray(q0, dtype=np.float64)[: self.n]
        q1 = np.asarray(q1, dtype=np.float64)[: self.n]
        T_full = self._joint_T(q0, q1, vel, acc)
        order = (("j1", (0,)), ("arm", tuple(range(1, self.n)))) if outbound \
            else (("arm", tuple(range(1, self.n))), ("j1", (0,)))
        parts: list[np.ndarray] = []
        stages: list[tuple[str, int]] = []
        qa = q0
        for name, idxs in order:
            qb = qa.copy()
            qb[list(idxs)] = q1[list(idxs)]
            if float(np.max(np.abs(qb - qa))) < 1e-6:
                continue
            stages.append((name, sum(len(p) - 1 for p in parts)))
            parts.append(self.joint_segment(qa, qb, vel, acc,
                                            T_s=T_full if name == "j1" else None))
            qa = qb
        if not parts:
            return self.joint_segment(q0, q1, vel, acc), [("all", 0)]
        pts = parts[0] if len(parts) == 1 \
            else np.vstack([parts[0]] + [p[1:] for p in parts[1:]])
        return pts, stages

    def _line_deviation(self, pts: np.ndarray, T0: np.ndarray, T1: np.ndarray,
                        ang: float) -> tuple[float, float]:
        """Max TCP distance (m) to the straight segment, and max attitude
        change (deg) from the start pose.

        Attitude is measured only when the commanded motion itself has no
        rotation (ang < 1e-3 rad). Approach holds orientation, so a
        joint-space shortcut must not twist the gripper. A segment that is
        supposed to rotate skips that test, the same way the old fallback did."""
        dev_m, dev_deg = 0.0, 0.0
        a, b = T0[:3, 3], T1[:3, 3]
        ab = b - a
        L2 = float(ab @ ab)
        for q in pts[:: max(1, len(pts) // 60)]:
            Tq = self.fk(q)
            t = float(np.clip(((Tq[:3, 3] - a) @ ab) / L2, 0.0, 1.0)) if L2 > 1e-12 else 0.0
            dev_m = max(dev_m, float(np.linalg.norm(Tq[:3, 3] - (a + t * ab))))
            dev_deg = max(dev_deg, _rot_err_deg(Tq[:3, :3], T0[:3, :3]) if ang < 1e-3 else 0.0)
        return dev_m, dev_deg

    def cart_segment(self, q0: np.ndarray, T1: np.ndarray, lin_vel: float,
                     ang_vel: Optional[float] = None,
                     col_scene: Any = None, col_block: str = "none",
                     prefer_joint: bool = False) -> tuple[Optional[np.ndarray], dict[str, Any]]:
        """Straight SE(3) line from FK(q0) to T1 (CLIK, same as the SDK);
        retried longer when velocity limits are exceeded; falls back to
        joint interpolation between IK endpoints when that stays on the
        line within line_tol. col_* are forwarded to verify().

        prefer_joint (approach only, approach_method joint_if_straight):
        try that joint interpolation first. Accept it when it stays inside
        line_tol and passes verify (method joint_straight); otherwise run
        the CLIK path below unchanged."""
        from reBotArm_control_py.trajectory import TrajPlanParams, TrajProfile, plan_cartesian_geodesic_trajectory, track_trajectory

        ang_vel = self.lim.ang_vel if ang_vel is None else ang_vel
        q0 = np.asarray(q0, dtype=np.float64)[: self.n]
        T0 = self.fk(q0)
        dist = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
        ang = math.radians(_rot_err_deg(T0[:3, :3], T1[:3, :3]))
        T = max(self.lim.min_segment_s, 1.875 * dist / lin_vel, 1.875 * ang / ang_vel)
        info: dict[str, Any] = {"dist_m": dist, "rot_deg": math.degrees(ang)}
        if prefer_joint:
            qj, _ = self.ik(T1, [q0], prefer=q0, margin_deg=self.lim.path_margin_deg)
            if qj is None:
                info["joint_straight_rejected"] = "no IK for joint interpolation"
            else:
                dq = float(np.max(np.abs(qj - q0)))
                # Same duration as the CLIK-failure fallback: the straight-line
                # time, or the joint min-jerk time at exec_joint_vel, whichever
                # is longer. No new speed number.
                pts_j = _min_jerk(q0, qj, max(T, 1.875 * dq / self.lim.exec_joint_vel), self.lim.dt)
                dev_m, dev_deg = self._line_deviation(pts_j, T0, T1, ang)
                info["joint_fallback_dev_mm"] = dev_m * 1000.0
                info["joint_fallback_dev_deg"] = dev_deg
                if dev_m <= self.lim.line_tol_m and dev_deg <= self.lim.line_tol_deg:
                    ok_j, st_j = self.verify(pts_j, col_scene=col_scene, col_block=col_block)
                    if ok_j:
                        info.update(method="joint_straight", duration_s=len(pts_j) * self.lim.dt)
                        return pts_j, info
                    info["joint_straight_rejected"] = st_j.get("reason", "verify_failed")
                else:
                    info["joint_straight_rejected"] = (
                        f"leaves the line by {dev_m * 1000.0:.1f} mm / {dev_deg:.2f} deg")
        reason = "?"
        for attempt in range(3):
            params = TrajPlanParams(dt=self.lim.dt, profile=TrajProfile.MIN_JERK)
            cart = plan_cartesian_geodesic_trajectory(self.pin.SE3(T0), self.pin.SE3(T1), T, params)
            jt = track_trajectory(self.model, self.fid, cart.trajectory, self._pad(q0), self.clik_params, null_gain=0.0)
            pts = np.array([pt.q[: self.n] for pt in jt])
            if not all(pt.ik_success for pt in jt):
                reason = "clik_not_converged"
                break
            Tend = self.fk(pts[-1])
            if np.linalg.norm(Tend[:3, 3] - T1[:3, 3]) > 1e-3 or _rot_err_deg(Tend[:3, :3], T1[:3, :3]) > 0.5:
                reason = "clik_end_pose_error"
                break
            ok, st = self.verify(pts, col_scene=col_scene, col_block=col_block)
            if ok:
                info.update(method="cartesian_clik", duration_s=T, attempts=attempt + 1)
                return pts, info
            reason = st.get("reason", "verify_failed")
            if not reason.startswith(("velocity", "accel", "step")):
                break
            T *= 1.5
        info["clik_reason"] = reason
        # fallback: joint interpolation, only when it hugs the straight line
        q1, _ = self.ik(T1, [q0], prefer=q0, margin_deg=self.lim.path_margin_deg)
        if q1 is None or float(np.max(np.abs(q1 - q0))) > math.radians(30.0):
            info["rejected"] = f"cartesian segment infeasible ({reason}); no nearby IK for joint fallback"
            return None, info
        pts = _min_jerk(q0, q1, max(T, 1.875 * float(np.max(np.abs(q1 - q0))) / self.lim.exec_joint_vel), self.lim.dt)
        dev_m, dev_deg = self._line_deviation(pts, T0, T1, ang)
        info.update(joint_fallback_dev_mm=dev_m * 1000.0, joint_fallback_dev_deg=dev_deg)
        if dev_m > self.lim.line_tol_m or dev_deg > self.lim.line_tol_deg:
            info["rejected"] = f"cartesian segment infeasible ({reason}); joint fallback leaves line by {dev_m*1000:.1f} mm"
            return None, info
        ok, st = self.verify(pts, col_scene=col_scene, col_block=col_block)
        if not ok:
            info["rejected"] = f"joint fallback failed verify: {st.get('reason')}"
            return None, info
        info.update(method="joint_fallback", duration_s=len(pts) * self.lim.dt)
        return pts, info

    def retime(self, pts: np.ndarray, vel: float, acc: float) -> np.ndarray:
        """Re-time a geometric joint path with a minimum-jerk profile over its
        joint-space arc length (starts and ends at rest) — used for abort
        retreats that begin mid-path."""
        pts = np.asarray(pts, dtype=np.float64)
        if len(pts) < 2:
            return pts.copy()
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(s[-1])
        if L < 1e-9:
            return pts[[0, -1]].copy()
        T = max(self.lim.min_segment_s * 0.5, 1.875 * L / vel, math.sqrt(5.774 * L / acc))
        n = max(2, int(math.ceil(T / self.lim.dt)) + 1)
        tau = np.linspace(0.0, 1.0, n)
        sig = L * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)
        out = np.empty((n, pts.shape[1]))
        for j in range(pts.shape[1]):
            out[:, j] = np.interp(sig, s, pts[:, j])
        return out

    # -- verification -----------------------------------------------------
    def verify(self, pts: np.ndarray, *, finger_clear: Optional[float] = None,
               check_every: int = 1, col_scene: Any = None,
               col_block: str = "none") -> tuple[bool, dict[str, Any]]:
        lim = self.lim
        pts = np.asarray(pts, dtype=np.float64)
        dt = lim.dt
        st: dict[str, Any] = {"n": int(len(pts)), "duration_s": float(len(pts) * dt)}
        if len(pts) >= 2:
            d = np.diff(pts, axis=0)
            st["max_step_deg"] = float(np.degrees(np.max(np.abs(d))))
            v = d / dt
            st["max_vel"] = float(np.max(np.abs(v)))
            st["max_vel_per_joint"] = np.max(np.abs(v), axis=0).tolist()
            # acceleration over a 50 ms stride: 10 ms double differences
            # of a CLIK path are dominated by solver noise (1e-4 rad ->
            # 1 rad/s^2); real jumps are caught by the per-sample step check.
            k = max(1, int(round(0.05 / dt)))
            if len(pts) > 2 * k:
                a = (pts[2 * k:] - 2.0 * pts[k:-k] + pts[: -2 * k]) / (k * dt) ** 2
                st["max_acc"] = float(np.max(np.abs(a)))
            else:
                st["max_acc"] = 0.0
        else:
            st.update(max_step_deg=0.0, max_vel=0.0, max_acc=0.0)
        m = np.degrees(np.min(np.minimum(pts - self.lo, self.hi - pts)))
        st["min_margin_deg"] = float(m)
        fc = lim.finger_clearance_m if finger_clear is None else finger_clear
        mins = {"finger": float("inf"), "body": float("inf"), "camera": float("inf")}
        for q in pts[::check_every]:
            c = self.check_points(q)
            for k, v in c.items():
                mins[k] = min(mins[k], v)
        c = self.check_points(pts[-1])
        for k, v in c.items():
            mins[k] = min(mins[k], v)
        st["min_clearance_m"] = mins
        reason = None
        if st["max_step_deg"] > lim.max_joint_step_deg:
            reason = f"step {st['max_step_deg']:.2f}deg/sample > {lim.max_joint_step_deg}"
        elif st["max_vel"] > lim.max_joint_vel:
            reason = f"velocity {st['max_vel']:.2f} rad/s > {lim.max_joint_vel}"
        elif st["max_acc"] > lim.max_joint_acc:
            reason = f"accel {st['max_acc']:.2f} rad/s^2 > {lim.max_joint_acc}"
        elif st["min_margin_deg"] < lim.path_margin_deg:
            reason = f"joint-limit margin {st['min_margin_deg']:.1f}deg < {lim.path_margin_deg}"
        elif mins["finger"] < fc - 1e-4:
            reason = f"finger {mins['finger']*1000:.1f} mm above table < {fc*1000:.0f} mm"
        elif mins["body"] < lim.body_clearance_m:
            reason = f"wrist/housing {mins['body']*1000:.0f} mm above table < {lim.body_clearance_m*1000:.0f} mm"
        elif mins["camera"] < lim.body_clearance_m:
            reason = f"camera {mins['camera']*1000:.0f} mm above table < {lim.body_clearance_m*1000:.0f} mm"
        if reason is None and col_scene is not None:
            ok_c, ci = self.check_collision_traj(pts, col_scene, col_block)
            st["collision"] = ci
            if not ok_c:
                reason = "collision: " + "; ".join(ci.get("hits") or ["?"])
        if reason:
            st["reason"] = reason
        return reason is None, st


def _min_jerk(q0: np.ndarray, q1: np.ndarray, T: float, dt: float) -> np.ndarray:
    n = max(2, int(math.ceil(T / dt)) + 1)
    tau = np.linspace(0.0, 1.0, n)[:, None]
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    return q0[None, :] + (q1 - q0)[None, :] * s


def _reverse_stage_marks(stages: list[tuple[str, int]], length: int) -> list[tuple[str, int]]:
    """Stage marks for pts[::-1]: a stage spanning rows [s, e] (inclusive
    shared-junction convention: e = next stage's start, last = L-1) maps to
    rows [L-1-e, L-1-s] reversed, so its new start is L-1-e, and the stage
    order flips. Returning the J1-alone leg last keeps the inbound order."""
    ends = [s for _, s in stages] + [length - 1]
    out = [(name, length - 1 - ends[i + 1]) for i, (name, _) in enumerate(stages)]
    out.reverse()
    return out


def _horiz_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle (deg) between two vectors, using only their xy parts.
    Used for approach direction vs base-to-block radial."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)[:2]
    b = np.asarray(b, dtype=np.float64).reshape(-1)[:2]
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return float("nan")
    c = float(np.clip((a @ b) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(c))


def _rot_err_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (float(np.trace(np.asarray(Ra).T @ np.asarray(Rb))) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def pose_error(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    """(position mm, rotation deg)."""
    return float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]) * 1000.0), _rot_err_deg(T_a[:3, :3], T_b[:3, :3])


def shifted(T: np.ndarray, d: np.ndarray) -> np.ndarray:
    out = np.asarray(T, dtype=np.float64).copy()
    out[:3, 3] = out[:3, 3] + np.asarray(d, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# Candidate planning
# ---------------------------------------------------------------------------

@dataclass
class PlanParams:
    pregrasp_offset_m: float = 0.08
    demo_raise_m: float = 0.05
    lift_m: float = 0.08
    min_lift_m: float = 0.02
    lift_step_m: float = 0.01
    max_raise_m: float = 0.015
    pre_top_clear_m: float = 0.008    # vertical pregrasp: fingertips above block top


@dataclass
class ScorePolicy:
    """Ranking weights — copied verbatim from
    backup/pre-purge-20261107:scripts/rs_kinematics/grasp.py GraspPolicy
    (normalised bounded terms, lower = better). Only the reference frame
    differs: dmax is vs the taught config (plan §打分), dsum is the
    already-computed q_home travel cost."""
    w_dmax: float = 1.0       # max|dq| vs taught / pi
    w_dsum: float = 0.3       # sum|dq_home->raised| / (6*pi)
    w_path: float = 0.5       # execution route joint length / (6*pi)
    w_margin: float = 0.5     # 1 - min normalised joint-limit margin along route
    w_singular: float = 1.0   # 1 - worst_sv/sv_ref, clipped [0,1]
    sv_ref: float = 0.15      # tag sv_ref
    sv_samples: int = 9       # conditioning samples over the route (tag path_samples)
    # pruning + retry policy (local, not tag numbers)
    top_k: int = 12           # (variant, branch) pairs that get full segment plans
    failed_mode: str = "penalize"   # 'penalize' (score += penalty) | 'exclude'
    failed_penalty: float = 5.0

    @classmethod
    def from_dict(cls, d: Optional[dict[str, Any]]) -> "ScorePolicy":
        p = cls()
        for k, v in (d or {}).items():
            if k == "enabled":
                continue
            if not hasattr(p, k):
                raise ValueError(f"scoring: unknown key {k}")
            setattr(p, k, v)
        if p.failed_mode not in ("penalize", "exclude"):
            raise ValueError("scoring.failed_mode must be penalize|exclude")
        return p


def _margin_norm(lo: np.ndarray, hi: np.ndarray, q: np.ndarray) -> float:
    """Worst joint-limit clearance, normalised 1.0 at range centre
    (tag grasp._margin_norm)."""
    span = (hi - lo) / 2.0
    return float(np.min(np.minimum(q - lo, hi - q) / span))


# Execution route = the segments the arm actually flies for the grasp
# (demo legs are replay-only and share to_raised's path backwards anyway).
EXEC_SEGS = ("to_raised", "descend", "approach", "lift", "to_home")


def _route_stats(planner: ArmPlanner, traj: dict[str, np.ndarray],
                 sv_samples: int) -> tuple[float, float, float]:
    """(path_len_rad, min_margin_norm, min_sv) over the execution route."""
    path_len, min_marg, min_sv = 0.0, math.inf, math.inf
    lo, hi, span = planner.lo, planner.hi, (planner.hi - planner.lo) / 2.0
    budget = max(1, int(sv_samples))
    for name in EXEC_SEGS:
        pts = traj.get(name)
        if pts is None or len(pts) == 0:
            continue
        if len(pts) > 1:
            path_len += float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        m = np.minimum(pts - lo, hi - pts) / span
        min_marg = min(min_marg, float(np.min(m)))
        # conditioning: sv_samples spread across the segment
        idxs = np.unique(np.linspace(0, len(pts) - 1,
                                     min(len(pts), budget)).astype(int))
        for i in idxs:
            min_sv = min(min_sv, planner.task_sv_min(pts[int(i)]))
    return path_len, min_marg, min_sv


def score_terms(planner: ArmPlanner, rec: dict[str, Any],
                policy: ScorePolicy) -> Optional[dict[str, float]]:
    """The five bounded score parts of a feasible record (tag
    _score_candidate structure; references per ScorePolicy doc)."""
    traj = rec.get("_traj")
    if not traj or rec.get("dq_branch_max_deg") is None:
        return None
    path_len, min_marg, min_sv = _route_stats(planner, traj, policy.sv_samples)
    return {
        "dmax_norm": math.radians(rec["dq_branch_max_deg"]) / math.pi,
        "dsum_norm": rec["cost"] / (6.0 * math.pi),
        "path_norm": path_len / (6.0 * math.pi),
        "margin_pen": 1.0 - min_marg,
        "sing_pen": float(np.clip(1.0 - min_sv / policy.sv_ref, 0.0, 1.0)),
    }


def score_total(terms: dict[str, float], policy: ScorePolicy) -> float:
    return float(policy.w_dmax * terms["dmax_norm"]
                 + policy.w_dsum * terms["dsum_norm"]
                 + policy.w_path * terms["path_norm"]
                 + policy.w_margin * terms["margin_pen"]
                 + policy.w_singular * terms["sing_pen"])


def _coarse_terms(planner: ArmPlanner, q: np.ndarray, prior_q: np.ndarray,
                  sv: float, policy: ScorePolicy) -> dict[str, float]:
    """Pre-generation score from what a solved branch already knows:
    dmax vs taught, endpoint margin, endpoint conditioning."""
    return {
        "dmax_norm": float(np.max(np.abs(q - prior_q))) / math.pi,
        "margin_pen": 1.0 - _margin_norm(planner.lo, planner.hi, q),
        "sing_pen": float(np.clip(1.0 - sv / policy.sv_ref, 0.0, 1.0)),
    }


def _coarse_total(terms: dict[str, float], policy: ScorePolicy) -> float:
    return float(policy.w_dmax * terms["dmax_norm"]
                 + policy.w_margin * terms["margin_pen"]
                 + policy.w_singular * terms["sing_pen"])


def _sign_variants(tpl: IKTemplate, frame: dict[str, Any]) -> list[tuple[float, float]]:
    amb = frame.get("ambiguous", {})
    ss = [1.0, -1.0] if amb.get("short") else [1.0]
    sl = [1.0, -1.0] if amb.get("long") else [1.0]
    return [(a, b) for a in ss for b in sl]


def build_block_scene(frame: dict[str, Any],
                      table_z_fn: Callable[[float, float], float]) -> Any:
    """Scene for mesh-collision checks: tabletop box + the measured block.

    The tabletop is checked against every link EXCEPT base_link (the arm
    stand is inside it structurally — see _SCENE_SKIP_NAMES). The block is
    a box built from the measured top face (top_rect_m) extruded down to
    the table; segment rules decide which links pair with it.

    The box is centred on frame['center_xy'] — whichever origin
    center_source selected (top_surface or ordinary). Axes still come
    from the top-face rectangle, so a centre switch only translates the
    box, it does not rotate it."""
    from .rs_kinematics import Scene
    cx, cy = (float(v) for v in frame["center_xy"])
    tz = float(table_z_fn(cx, cy))
    scene = Scene.tabletop(tz)
    rect = frame.get("top_rect_m") or (0.0, 0.0)
    z_top = float(frame.get("z_top", tz))
    h = max(0.005, z_top - tz)
    if rect[0] > 0.0 and rect[1] > 0.0:
        T = np.eye(4)
        T[:3, :3] = np.column_stack([np.asarray(frame["e_short"], dtype=np.float64),
                                     np.asarray(frame["e_long"], dtype=np.float64),
                                     np.array([0.0, 0.0, 1.0])])
        T[:3, 3] = [cx, cy, tz + h / 2.0]
        scene.add_box("block", [float(rect[0]), float(rect[1]), h], T)
    return scene


# Per-segment block pairing rules (plan: all links vs block except where the
# jaw may surround it). Self + table are always checked when a scene is
# passed. Segments after the gripper closes treat the block as HELD and do
# not re-check it (it moves with the gripper, the static scene box stays).
COL_BLOCK_MODE = {
    "demo_in": "all", "demo_out": "all", "to_raised": "all",
    "descend": "all", "approach": "no_fingers",
    "lift": "none", "to_home": "none",
}


def plan_lift(planner: ArmPlanner, q_grasp: np.ndarray, pp: PlanParams,
              col_scene: Any = None, col_block: str = "none") -> tuple[Optional[np.ndarray], dict[str, Any]]:
    """Straight-up lift from FK(q_grasp): largest dz in [min_lift, lift]
    whose Cartesian segment verifies. Fallback: back out along -tool_x."""
    T_g = planner.fk(q_grasp)
    tried = []
    n = int(round((pp.lift_m - pp.min_lift_m) / pp.lift_step_m)) + 1
    for i in range(n):
        dz = round(pp.lift_m - i * pp.lift_step_m, 6)
        pts, inf = planner.cart_segment(q_grasp, shifted(T_g, [0.0, 0.0, dz]), planner.lim.lift_lin_vel,
                                        col_scene=col_scene, col_block=col_block)
        if pts is not None:
            return pts, {"kind": "straight_up", "dz_m": dz, **inf, "tried": tried}
        tried.append({"dz_m": dz, "reason": inf.get("rejected")})
    back = -T_g[:3, 0] * pp.pregrasp_offset_m
    pts, inf = planner.cart_segment(q_grasp, shifted(T_g, back), planner.lim.lift_lin_vel,
                                    col_scene=col_scene, col_block=col_block)
    if pts is not None:
        return pts, {"kind": "back_out_tool_x", **inf, "tried": tried}
    return None, {"kind": None, "rejected": "no feasible lift or back-out", "tried": tried}


# ---------------------------------------------------------------------------
# Candidate sources — Q3(c): the provider is an interface. TemplateSweepSource
# expands the taught templates (optional per-template `sweep` ranges) into
# fully-determined GraspCandidate poses; other providers (e.g. GraspNet) can
# plug in by emitting the same dataclass.
# ---------------------------------------------------------------------------

@dataclass
class GraspCandidate:
    """One fully-resolved grasp pose proposal: the swept template instance,
    the sign/jaw choices, and the composed pose (or its rejection)."""
    template: IKTemplate          # expanded clone (swept values baked in)
    base_name: str                # name of the configured template it came from
    group_key: str                # records are grouped/compared within this key
    variant_key: str              # stable id: params + signs + resolved jaw
    sign_short: float
    sign_long: float
    jaw_sign: Optional[float]     # requested; None = auto from tool_z_hint
    T_grasp: Optional[np.ndarray]
    pose_info: dict[str, Any]
    prior_q: np.ndarray           # seed/prefer reference (taught config)


def _sweep_values(spec: dict[str, Any], key: str, base: float) -> list[float]:
    rng = spec.get(key)
    if rng is None:
        return [float(base)]
    lo, hi, st = (float(v) for v in rng)
    n = int(round((hi - lo) / st))
    return [round(lo + i * st, 6) for i in range(n + 1)]


class CandidateSource:
    """Minimal provider interface: frame in, candidates out."""

    def generate(self, frame: dict[str, Any]) -> list[GraspCandidate]:
        raise NotImplementedError


class TemplateSweepSource(CandidateSource):
    """Taught templates x optional sweep ranges x sign/jaw variants.

    With no `sweep` configured the emitted poses are exactly what the old
    per-template loop produced (sign variants on ambiguous axes, jaw sign
    from tool_z_hint). Compose needs the same geometric context the
    planner uses, so it is handed in at construction."""

    def __init__(self, templates: Sequence[IKTemplate], *, table_z_fn: Callable,
                 finger: FingerGeom, clearance_m: float, max_raise_m: float) -> None:
        self.templates = list(templates)
        self.table_z_fn = table_z_fn
        self.finger = finger
        self.clearance_m = clearance_m
        self.max_raise_m = max_raise_m

    def generate(self, frame: dict[str, Any]) -> list[GraspCandidate]:
        out: list[GraspCandidate] = []
        for tpl in self.templates:
            spec = tpl.sweep or {}
            tilts = _sweep_values(spec, "tilt_deg", tpl.tilt_below_horizontal_deg)
            heads = ([tpl.heading_offset_deg] if not tpl.is_side
                     else _sweep_values(spec, "heading_offset_deg", tpl.heading_offset_deg))
            jaws = [None] if not spec.get("jaw_sign") else [float(j) for j in spec["jaw_sign"]]
            for tilt in tilts:
                for head in heads:
                    d = asdict(tpl)
                    d.pop("sweep", None)
                    d.update(tilt_below_horizontal_deg=tilt, heading_offset_deg=head)
                    etpl = IKTemplate.from_dict(d)     # re-validated
                    for jaw in jaws:
                        parts = []
                        if len(tilts) > 1 or tilt != tpl.tilt_below_horizontal_deg:
                            parts.append(f"t{tilt:g}")
                        if len(heads) > 1 or head != tpl.heading_offset_deg:
                            parts.append(f"h{head:+g}")
                        if jaw is not None:
                            parts.append(f"j{int(jaw):+d}")
                        group = tpl.name + ("/" + ",".join(parts) if parts else "")
                        for s_s, s_l in _sign_variants(tpl, frame):
                            T_g, pinfo = compose_grasp_pose(
                                etpl, frame, sign_short=s_s, sign_long=s_l,
                                jaw_sign=jaw, table_z_fn=self.table_z_fn,
                                finger=self.finger, clearance_m=self.clearance_m,
                                max_raise_m=self.max_raise_m)
                            j_res = pinfo.get("jaw_sign", jaw if jaw is not None else 0.0)
                            vkey = f"{group}|s{int(s_s):+d}{int(s_l):+d}|j{int(j_res):+d}" if j_res \
                                else f"{group}|s{int(s_s):+d}{int(s_l):+d}|jA"
                            out.append(GraspCandidate(
                                template=etpl, base_name=tpl.name, group_key=group,
                                variant_key=vkey, sign_short=s_s, sign_long=s_l,
                                jaw_sign=jaw, T_grasp=T_g, pose_info=pinfo,
                                prior_q=tpl.q_taught))
        return out


def candidate_by_key(source: CandidateSource, frame: dict[str, Any],
                     variant_key: str) -> Optional[GraspCandidate]:
    """Re-derive ONE candidate by its variant_key — the generation is
    deterministic, so this reproduces the identical T_grasp/sign/jaw the
    demonstrated record was planned from (used by _execute)."""
    for c in source.generate(frame):
        if c.variant_key == variant_key:
            return c
    return None


def plan_candidate(
    planner: ArmPlanner,
    cand: GraspCandidate,
    frame: dict[str, Any],
    q_home: np.ndarray,
    pp: PlanParams,
    scene: Any = None,
    forced_q_g: Optional[np.ndarray] = None,
    score_policy: Optional[ScorePolicy] = None,
) -> dict[str, Any]:
    """Fully pre-verify ONE resolved candidate. Returns a JSON-able record;
    record['feasible'] says whether it may be demonstrated/selected.
    Trajectories are kept under record['_traj'] (numpy, not logged).
    forced_q_g: an ik_all branch already validated — skips the internal
    grasp solve so the ranked planner can pin the chosen branch."""
    lim = planner.lim
    tpl = cand.template
    q_home = np.asarray(q_home, dtype=np.float64)[: planner.n]
    if planner._col_enabled and scene is None:
        scene = build_block_scene(frame, planner.table_z_fn)
    rec: dict[str, Any] = {"name": tpl.name, "label": tpl.label,
                           "variant_key": cand.variant_key, "group_key": cand.group_key,
                           "sign_short": cand.sign_short, "sign_long": cand.sign_long,
                           "jaw_sign": cand.jaw_sign, "feasible": False}
    rec["pose"] = cand.pose_info
    T_g = cand.T_grasp
    if T_g is None:
        rec["reason"] = cand.pose_info.get("rejected")
        return rec
    else:
        pre_off = pp.pregrasp_offset_m if tpl.pregrasp_offset_m is None else tpl.pregrasp_offset_m
        # Vertical approaches may shorten the pregrasp (folded-arm joint
        # limits) but the fingertips must stay pre_top_clear_m above the
        # measured block top there; side approaches keep the full offset.
        pre_min = pre_off
        if not tpl.is_side:
            tip_low = float(np.min((planner.finger_local @ T_g[:3, :3].T)[:, 2])) + float(T_g[2, 3])
            pre_min = min(pre_off, max(0.0, float(frame["z_top"]) + pp.pre_top_clear_m - tip_low))
        rec.update(T_grasp=T_g.tolist())
        qt = np.asarray(cand.prior_q, dtype=np.float64)
        if forced_q_g is not None:
            q_g, ig = np.asarray(forced_q_g, dtype=np.float64)[: planner.n], {"tried": ["ik_all"]}
        else:
            q_g, ig = planner.ik(T_g, [qt, q_home], prefer=qt)
        if q_g is None:
            rec["reason"] = f"grasp IK failed ({','.join(ig['tried'])})"
            return rec
        dq_t = np.degrees(q_g - qt)
        rec.update(q_grasp_deg=np.degrees(q_g).tolist(), dq_vs_taught_deg=dq_t.tolist(),
                   grasp_margin_deg=planner.margin_deg(q_g),
                   heading_offset_deg=float(tpl.heading_offset_deg))
        if float(np.max(np.abs(dq_t))) > lim.branch_tol_deg:
            rec["reason"] = f"IK branch differs from taught by {np.max(np.abs(dq_t)):.0f}deg"
            return rec
        q_p, ip, T_p = None, {"tried": []}, None
        off = pre_off
        while off >= pre_min - 1e-9:
            T_try = shifted(T_g, -T_g[:3, 0] * off)
            q_p, ip = planner.ik(T_try, [q_g, qt], prefer=q_g)
            if q_p is not None:
                T_p = T_try
                break
            off = round(off - 0.005, 6)
        if q_p is None:
            rec["reason"] = (f"pregrasp IK failed down to {pre_min*1000:.0f} mm offset ({','.join(ip['tried'])})")
            return rec
        rec.update(T_pregrasp=T_p.tolist(), pregrasp_offset_m=off, pregrasp_offset_min_m=pre_min)
        # demo / approach-start pose: pregrasp raised by demo_raise_m, or by
        # less (down to 0) where the arm cannot reach that high.
        q_r, T_r, raise_used = None, None, None
        nr = int(round(pp.demo_raise_m / 0.01))
        for i in range(nr + 1):
            dz = round(pp.demo_raise_m - i * 0.01, 6)
            if dz < 0.0:
                break
            T_try = shifted(T_p, [0.0, 0.0, dz])
            q_try, _ = planner.ik(T_try, [q_p, q_g], prefer=q_p)
            if q_try is None:
                continue
            if dz > 0.0:
                p_try, _ = planner.cart_segment(q_try, T_p, lim.approach_lin_vel)
                if p_try is None:
                    continue
            q_r, T_r, raise_used = q_try, T_try, dz
            break
        if q_r is None:
            rec["reason"] = "demo/raised pose IK failed"
            return rec
        rec.update(q_pregrasp_deg=np.degrees(q_p).tolist(), q_demo_deg=np.degrees(q_r).tolist(),
                   T_demo=T_r.tolist(), demo_raise_m=raise_used)
        segs: dict[str, Any] = {}
        traj: dict[str, np.ndarray] = {}
        jstage = str(getattr(lim, "joint_staging", "none")) == "j1_first"
        stage_map: dict[str, list] = {}
        # demo (and the real approach start): home -> raised, joint space
        if jstage:
            pts, stage_map["demo_in"] = planner.staged_joint_segment(
                q_home, q_r, lim.demo_joint_vel, lim.demo_joint_acc, outbound=True)
        else:
            pts = planner.joint_segment(q_home, q_r, lim.demo_joint_vel, lim.demo_joint_acc)
        ok, st = planner.verify(pts, col_scene=scene, col_block=COL_BLOCK_MODE["demo_in"])
        segs["demo_in"] = st
        if not ok:
            rec.update(segments=segs, reason=f"demo move: {st['reason']}")
            return rec
        traj["demo_in"] = pts
        traj["demo_out"] = pts[::-1].copy()
        segs["demo_out"] = dict(st)
        if jstage:
            stage_map["demo_out"] = _reverse_stage_marks(stage_map["demo_in"], len(pts))
            segs["demo_in"]["stages"] = [[nm, int(i)] for nm, i in stage_map["demo_in"]]
            segs["demo_out"]["stages"] = [[nm, int(i)] for nm, i in stage_map["demo_out"]]
        # execution approach
        if jstage:
            pts, stage_map["to_raised"] = planner.staged_joint_segment(
                q_home, q_r, lim.exec_joint_vel, lim.exec_joint_acc, outbound=True)
        else:
            pts = planner.joint_segment(q_home, q_r, lim.exec_joint_vel, lim.exec_joint_acc)
        ok, st = planner.verify(pts, col_scene=scene, col_block=COL_BLOCK_MODE["to_raised"])
        segs["to_raised"] = st
        if not ok:
            rec.update(segments=segs, reason=f"to raised: {st['reason']}")
            return rec
        traj["to_raised"] = pts
        if jstage:
            segs["to_raised"]["stages"] = [[nm, int(i)] for nm, i in stage_map["to_raised"]]
        if raise_used > 0.0:
            pts, inf = planner.cart_segment(pts[-1], T_p, lim.approach_lin_vel,
                                            col_scene=scene, col_block=COL_BLOCK_MODE["descend"])
            segs["descend"] = inf
            if pts is None:
                rec.update(segments=segs, reason=f"descend: {inf.get('rejected')}")
                return rec
            segs["descend"].update(planner.verify(pts)[1])
        else:
            pts = pts[-1:].copy()
            segs["descend"] = {"skipped": "demo pose == pregrasp"}
        traj["descend"] = pts
        prefer_joint = str(getattr(lim, "approach_method", "cartesian")) == "joint_if_straight"
        q_app0 = pts[-1]
        pts, inf = planner.cart_segment(q_app0, T_g, lim.approach_lin_vel,
                                        col_scene=scene, col_block=COL_BLOCK_MODE["approach"],
                                        prefer_joint=prefer_joint)
        segs["approach"] = inf
        if pts is None:
            rec.update(segments=segs, reason=f"approach: {inf.get('rejected')}")
            return rec
        segs["approach"].update(planner.verify(pts)[1])
        segs["approach"]["joint_travel_deg"] = np.degrees(pts[-1] - q_app0).tolist()
        T_app0 = planner.fk(q_app0)
        segs["approach"]["approach_vs_radial_deg"] = _horiz_angle_deg(
            T_g[:2, 3] - T_app0[:2, 3], frame["center_xy"])
        traj["approach"] = pts
        q_g_exec = pts[-1]
        rec["q_grasp_exec_deg"] = np.degrees(q_g_exec).tolist()
        pts, inf = plan_lift(planner, q_g_exec, pp,
                             col_scene=scene, col_block=COL_BLOCK_MODE["lift"])
        segs["lift"] = inf
        if pts is None:
            rec.update(segments=segs, reason="lift: no feasible straight-up lift or back-out")
            return rec
        segs["lift"].update(planner.verify(pts, col_scene=scene, col_block=COL_BLOCK_MODE["lift"])[1])
        traj["lift"] = pts
        if jstage:
            pts, stage_map["to_home"] = planner.staged_joint_segment(
                pts[-1], q_home, lim.exec_joint_vel, lim.exec_joint_acc, outbound=False)
        else:
            pts = planner.joint_segment(pts[-1], q_home, lim.exec_joint_vel, lim.exec_joint_acc)
        ok, st = planner.verify(pts, col_scene=scene, col_block=COL_BLOCK_MODE["to_home"])
        segs["to_home"] = st
        if not ok:
            rec.update(segments=segs, reason=f"return home: {st['reason']}")
            return rec
        traj["to_home"] = pts
        if jstage:
            segs["to_home"]["stages"] = [[nm, int(i)] for nm, i in stage_map["to_home"]]
            traj["_stages"] = stage_map
        rec.update(segments=segs, feasible=True, reason="ok",
                   cost=float(np.sum(np.abs(q_r - q_home))),
                   dq_branch_max_deg=float(np.max(np.abs(dq_t))))
        rec["_traj"] = traj
        if score_policy is not None:
            terms = score_terms(planner, rec, score_policy)
            if terms is not None:
                rec["score_terms"] = terms
                rec["score"] = score_total(terms, score_policy)
        return rec


def plan_group(planner: ArmPlanner, cands: Sequence[GraspCandidate],
               frame: dict[str, Any], q_home: np.ndarray, pp: PlanParams,
               scene: Any = None) -> dict[str, Any]:
    """Plan every candidate of one group, return the best feasible record
    with the others under 'variants' (same shape as the old per-template
    record). Best = smallest dq_branch_max_deg."""
    best: Optional[dict[str, Any]] = None
    variants: list[dict[str, Any]] = []
    # Scores are recorded for every feasible variant (tag weights). The
    # pick inside one sweep-combo stays "smallest |dq| vs taught", which is
    # what the no-sweep baseline compares against. Across combos of one
    # template, collapse_templates picks the lowest score.
    policy = ScorePolicy()
    for cand in cands:
        rec = plan_candidate(planner, cand, frame, q_home, pp, scene=scene)
        if rec.get("feasible"):
            terms = score_terms(planner, rec, policy)
            if terms is not None:
                rec["score_terms"] = terms
                rec["score"] = score_total(terms, policy)
        variants.append(rec)
        if rec.get("feasible") and (best is None
                                    or rec["dq_branch_max_deg"] < best["dq_branch_max_deg"]):
            best = rec
    if best is None:
        out = dict(variants[-1]) if variants else {
            "name": cands[0].base_name if cands else "?",
            "label": cands[0].template.label if cands else "?",
            "feasible": False, "reason": "no variant"}
        out["variants"] = [{k: v for k, v in r.items() if k != "_traj"} for r in variants]
        return out
    if len(variants) > 1:
        best = dict(best)
        best["variants"] = [{k: v for k, v in r.items() if k != "_traj"} for r in variants]
    return best


def collapse_templates(recs: Sequence[dict[str, Any]], planner: ArmPlanner,
                       policy: Optional[ScorePolicy] = None) -> list[dict[str, Any]]:
    """One displayed record per template name.

    Every feasible variant is scored with `policy` (tag weights when None).
    The shown record is the lowest score; the rest stay under 'variants'
    with their scores, so info.json keeps the whole search. Infeasible
    templates stay visible with their rejection. Does not change plan_all's
    per-combo output — callers that compare that (the sweep baseline) are
    unaffected."""
    policy = policy or ScorePolicy()
    order: list[str] = []
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in recs:
        name = str(rec.get("name") or "?")
        if name not in groups:
            order.append(name)
            groups[name] = []
        groups[name].append(rec)
    out: list[dict[str, Any]] = []
    for name in order:
        pool: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rec in groups[name]:
            for item in (rec, *(rec.get("variants") or [])):
                key = str(item.get("variant_key") or id(item))
                if key in seen:
                    continue
                seen.add(key)
                pool.append(item)
        for rec in pool:
            if rec.get("feasible") and rec.get("score") is None and rec.get("_traj") is not None:
                terms = score_terms(planner, rec, policy)
                if terms is not None:
                    rec["score_terms"] = terms
                    rec["score"] = score_total(terms, policy)
        feas = [r for r in pool if r.get("feasible") and r.get("score") is not None]
        shown = dict(min(feas, key=lambda r: r["score"]) if feas else pool[0])
        shown["variants"] = [jsonable_candidate(r) for r in pool]
        shown["n_variants"] = len(pool)
        shown["n_feasible"] = sum(1 for r in pool if r.get("feasible"))
        out.append(shown)
    for i, rec in enumerate(out):
        rec["index"] = i + 1
    return out


def plan_all(planner: ArmPlanner, templates: Sequence[IKTemplate],
             frame: dict[str, Any], q_home: np.ndarray, pp: PlanParams,
             source: Optional[CandidateSource] = None,
             scoring: Optional[ScorePolicy] = None,
             failed_variants: Optional[Sequence[str]] = None) -> list[dict[str, Any]]:
    """Plan candidates and return records. Two modes:

    scoring=None (legacy): one record per candidate GROUP — identical to
    the old per-template output (best sign/jaw variant kept, rest under
    'variants', chosen by smallest dq_branch_max_deg).

    scoring=ScorePolicy: ik_all on every pose, coarse score per
    (variant, branch) pair, full segment generation only for the top-K
    pairs, then a flat list sorted by final score. 'failed_variants'
    (variant_key set from a previous attempt) is excluded or penalised
    per scoring.failed_mode."""
    lim = planner.lim
    if source is None:
        source = TemplateSweepSource(templates, table_z_fn=planner.table_z_fn,
                                     finger=planner.finger,
                                     clearance_m=lim.finger_clearance_m,
                                     max_raise_m=pp.max_raise_m)
    cands = source.generate(frame)
    scene = build_block_scene(frame, planner.table_z_fn) if planner._col_enabled else None
    if scoring is None:
        groups: dict[str, list[GraspCandidate]] = {}
        for c in cands:
            groups.setdefault(c.group_key, []).append(c)
        out = []
        for i, (gkey, gcands) in enumerate(groups.items()):
            try:
                rec = plan_group(planner, gcands, frame, q_home, pp, scene=scene)
            except Exception as exc:  # never let one group kill the session
                rec = {"name": gcands[0].base_name, "label": gcands[0].template.label,
                       "feasible": False, "reason": f"planning error: {exc}"}
            rec["index"] = i + 1
            out.append(rec)
        return out

    # -- ranked mode ---------------------------------------------------------
    failed = set(failed_variants or [])
    pairs = []       # (cand, sol|None, coarse|None, note)
    branches_of: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        if c.T_grasp is None:
            pairs.append((c, None, None, c.pose_info.get("rejected") or "pose rejected"))
            continue
        sols, iinfo = planner.ik_all(c.T_grasp, [c.prior_q, q_home], prefer=c.prior_q)
        branches_of[c.variant_key] = [
            {"seed": s["seed"], "margin_deg": s["margin_deg"],
             "sv_min": s["sv_min"], "near_singular": s["near_singular"],
             "q_deg": np.degrees(s["q"]).tolist()} for s in sols]
        if not sols:
            pairs.append((c, None, None,
                          f"grasp IK failed ({','.join(iinfo['tried'])})"))
            continue
        for s in sols:
            pairs.append((c, s, _coarse_terms(planner, s["q"], c.prior_q,
                                              s["sv_min"], scoring), None))

    order = sorted(range(len(pairs)),
                   key=lambda i: _coarse_total(pairs[i][2], scoring)
                   if pairs[i][2] is not None else 9e9)
    keep = {i for i in order[: max(0, int(scoring.top_k))] if pairs[i][2] is not None}
    recs: list[dict[str, Any]] = []
    for i, (c, sol, coarse, note) in enumerate(pairs):
        base = {"name": c.template.name, "label": c.template.label,
                "variant_key": c.variant_key, "group_key": c.group_key,
                "sign_short": c.sign_short, "sign_long": c.sign_long,
                "jaw_sign": c.jaw_sign, "feasible": False,
                "ik_branches": branches_of.get(c.variant_key, []),
                "coarse_terms": coarse}
        if c.variant_key in failed and scoring.failed_mode == "exclude":
            recs.append({**base, "reason": "failed variant (excluded)"})
            continue
        if sol is None:
            recs.append({**base, "reason": note})
            continue
        if i not in keep:
            recs.append({**base, "reason": f"pruned: coarse {_coarse_total(coarse, scoring):.3f} outside top-{scoring.top_k}",
                         "coarse_total": _coarse_total(coarse, scoring)})
            continue
        try:
            rec = plan_candidate(planner, c, frame, q_home, pp, scene=scene,
                                 forced_q_g=sol["q"], score_policy=scoring)
        except Exception as exc:
            rec = {**base, "reason": f"planning error: {exc}"}
        else:
            rec["branch_key"] = f"{c.variant_key}|{sol['seed']}"
            rec["ik_branches"] = base["ik_branches"]
            rec["coarse_terms"] = coarse
        if c.variant_key in failed and scoring.failed_mode == "penalize":
            rec["failed_variant"] = True
            if rec.get("score") is not None:
                rec["score"] = float(rec["score"]) + scoring.failed_penalty
                rec["score_terms"]["failed_pen"] = scoring.failed_penalty
        recs.append(rec)

    recs.sort(key=lambda r: (not r.get("feasible"),
                             r["score"] if r.get("feasible") and r.get("score") is not None
                             else r.get("coarse_total", 9e9)))
    for i, r in enumerate(recs):
        r["index"] = i + 1
        r["rank"] = i + 1
    return recs


def jsonable_candidate(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k != "_traj"}
