"""Grasp-pose geometry for --IK multi-candidate planning.

Split from utils/ik_candidates.py (2026-11-16): templates, block-frame
measurement, finger geometry and grasp-pose composition. Pure math."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import cv2
import numpy as np

try:
    from .vision_cloud_math import mask_cloud_base
except ImportError:  # pragma: no cover - flat import when run from utils/
    from vision_cloud_math import mask_cloud_base


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

# Defaults derived offline from the three taught logs (see
# scripts/checks/ik_offline_check.py --derive). config/default.yaml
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
    # Optional fraction of the block height (frame z_top - table_z) used for
    # the TCP height instead of the absolute tcp_height_m — taught heights
    # distort when the block height differs; --derive reports this value.
    tcp_height_frac: Optional[float] = None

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
            tcp_height_frac=(None if d.get("tcp_height_frac") is None else float(d["tcp_height_frac"])),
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
        if t.tcp_height_frac is not None and not (0.0 < t.tcp_height_frac <= 1.5):
            raise ValueError(f"template {t.name}: tcp_height_frac must be in (0, 1.5]")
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
    returns the top-band points so the face ORIENTATION can be measured.

    20261125-02 T3: the erosion/flying-pixel/backproject/MAD prefix is shared
    with base_frame_grasp.mask_cloud_base, so this path follows the optional
    C++ vision dispatch without keeping a second Python copy in sync.
    """
    pts = mask_cloud_base(
        depth_mm, mask, K, T_cam2base,
        erode_px=erode_px, min_points=min_points,
        trim_mult=3.0, trim_min_width=0.065)
    if pts is None:
        return None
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


def _require_finite_geom_float(val: Any, name: str, *, lo: float, hi: float) -> float:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} is required and must be a finite number in [{lo}, {hi}], got {val!r}")
    out = float(val)
    if not math.isfinite(out) or not (lo <= out <= hi):
        raise ValueError(f"{name} must be finite in [{lo}, {hi}], got {val!r}")
    return out


def extract_required_gripper_geom(cfg: Mapping[str, Any]) -> dict[str, float]:
    """Fail-closed extraction of physical gripper geometry from runtime config."""
    if not isinstance(cfg, Mapping):
        raise ValueError(f"cfg must be a mapping, got {type(cfg).__name__}")
    gp = cfg.get("grasp_pipeline")
    if not isinstance(gp, Mapping):
        raise ValueError("cfg.grasp_pipeline is required")
    gcfg = gp.get("grasp")
    if not isinstance(gcfg, Mapping):
        raise ValueError("cfg.grasp_pipeline.grasp is required")
    ik_cfg = gcfg.get("ik_candidates")
    if not isinstance(ik_cfg, Mapping):
        raise ValueError("cfg.grasp_pipeline.grasp.ik_candidates is required")
    att_cfg = gcfg.get("attitude_select")
    att_map = att_cfg if isinstance(att_cfg, Mapping) else {}

    beyond = _require_finite_geom_float(
        gcfg.get("fingertip_beyond_tcp_m"),
        "grasp_pipeline.grasp.fingertip_beyond_tcp_m",
        lo=0.0,
        hi=0.25,
    )
    half_span = _require_finite_geom_float(
        gcfg.get("finger_half_span_m"),
        "grasp_pipeline.grasp.finger_half_span_m",
        lo=1e-4,
        hi=0.25,
    )
    finger_len = _require_finite_geom_float(
        ik_cfg.get("finger_len_m"),
        "grasp_pipeline.grasp.ik_candidates.finger_len_m",
        lo=1e-4,
        hi=0.30,
    )
    fht_raw = att_map.get("finger_half_thickness_m")
    fht_key = "grasp_pipeline.grasp.attitude_select.finger_half_thickness_m"
    if fht_raw is None:
        fht_raw = ik_cfg.get("finger_half_thickness_m")
        fht_key = "grasp_pipeline.grasp.ik_candidates.finger_half_thickness_m"
    half_thickness = _require_finite_geom_float(fht_raw, fht_key, lo=1e-4, hi=0.15)
    return {
        "fingertip_beyond_tcp_m": beyond,
        "finger_half_span_m": half_span,
        "finger_len_m": finger_len,
        "finger_half_thickness_m": half_thickness,
    }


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
    tcp_h = tpl.tcp_height_m
    if tpl.tcp_height_frac is not None:
        z_top = frame.get("z_top")
        if z_top is None:
            info["rejected"] = "tcp_height_frac needs frame['z_top']"
            return None, info
        tcp_h = float(tpl.tcp_height_frac) * (float(z_top) - table_z)
    p = np.array([pxy[0], pxy[1], table_z + tcp_h])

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
