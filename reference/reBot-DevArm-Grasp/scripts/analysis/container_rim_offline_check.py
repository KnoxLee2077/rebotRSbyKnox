#!/usr/bin/env python3
"""Offline cylinder-rim fitting pressure test for task book 20261201-05.

Read-only replay of ``Log/scan_360/20261201-163730_pen_holder`` at both the
native 1280x720 capture resolution and the runtime-shaped 848x480 nearest-
neighbour downsample.  No camera, motor, UDP or live hardware path is touched.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parents[1]
SDK_ROOT = PROJECT_ROOT.parent / "reBotArm_control_py"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if SDK_ROOT.is_dir() and str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from utils.container_place import (  # noqa: E402
    ContainerPlaceConfig,
    CylinderRimEstimate,
    fit_cylinder_rim,
    fit_rim_locked_radius,
    parse_container_place_config,
)

DEFAULT_SCAN_DIR = PROJECT_ROOT / "Log" / "scan_360" / "20261201-163730_pen_holder"
DEFAULT_AUDIT = REPO_ROOT / "audit-dumps" / "20261201-05_container_rim_offline_audit.md"
RUNTIME_WH = (848, 480)
NATIVE_WH = (1280, 720)


@dataclass(frozen=True)
class ResolutionCase:
    name: str
    width: int
    height: int


RESOLUTIONS = (
    ResolutionCase("1280x720", NATIVE_WH[0], NATIVE_WH[1]),
    ResolutionCase("848x480", RUNTIME_WH[0], RUNTIME_WH[1]),
)


@dataclass
class ScanView:
    index: int
    ring: str
    label: str
    name: str
    K: np.ndarray
    T_cam2base: np.ndarray
    depth_median_mm: np.ndarray
    raw_stack_mm: np.ndarray


def _finite_float(val: Any, name: str) -> float:
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def load_ply_xyz(path: Path) -> np.ndarray:
    """Load the scanner's binary_little_endian xyz+rgb PLY without extra deps."""
    with path.open("rb") as fh:
        vertex_count: Optional[int] = None
        fmt = ""
        properties: list[tuple[str, str]] = []
        while True:
            line_b = fh.readline()
            if not line_b:
                raise ValueError(f"{path} ended before end_header")
            line = line_b.decode("ascii", errors="strict").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element vertex "):
                vertex_count = int(line.split()[2])
            elif line.startswith("property "):
                parts = line.split()
                if len(parts) == 3:
                    properties.append((parts[1], parts[2]))
            elif line == "end_header":
                break
        if fmt != "binary_little_endian" or vertex_count is None:
            raise ValueError(f"{path} is not a binary_little_endian vertex PLY")
        type_map = {"float": "<f4", "float32": "<f4", "uchar": "u1", "uint8": "u1"}
        if [name for _typ, name in properties[:3]] != ["x", "y", "z"]:
            raise ValueError(f"{path} first three vertex properties must be x/y/z")
        dtype = np.dtype([(name, type_map[typ]) for typ, name in properties])
        arr = np.fromfile(fh, dtype=dtype, count=vertex_count)
    if len(arr) != vertex_count:
        raise ValueError(f"{path} truncated: got {len(arr)} of {vertex_count} vertices")
    return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)


def load_session_meta(scan_dir: Path) -> dict[str, Any]:
    meta_path = scan_dir / "session_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_scan_view(scan_dir: Path, view_meta: dict[str, Any]) -> ScanView:
    vdir = scan_dir / str(view_meta["view_dir"])
    with np.load(vdir / "meta.npz", allow_pickle=False) as meta:
        K = np.asarray(meta["K"], dtype=np.float64).copy()
        T = np.asarray(meta["T_cam2base"], dtype=np.float64).copy()
        med = np.asarray(meta["depth_median_f32_mm"], dtype=np.float32).copy()
    with np.load(vdir / "raw_stack.npz", allow_pickle=False) as raw:
        stack = np.asarray(raw["depths_f32_mm"], dtype=np.float32).copy()
    return ScanView(
        index=int(view_meta["index"]),
        ring=str(view_meta.get("ring", "")),
        label=str(view_meta.get("label", "")),
        name=Path(str(view_meta["view_dir"])).name,
        K=K,
        T_cam2base=T,
        depth_median_mm=med,
        raw_stack_mm=stack,
    )


def non_side_view_metas(meta: dict[str, Any]) -> list[dict[str, Any]]:
    views = [v for v in meta.get("views", []) if str(v.get("ring", "")) in {"ready", "top", "high"}]
    return sorted(views, key=lambda v: int(v.get("index", 0)))


def downsample_nearest(depth_mm: np.ndarray, out_wh: tuple[int, int]) -> np.ndarray:
    out_w, out_h = int(out_wh[0]), int(out_wh[1])
    h, w = depth_mm.shape
    if (w, h) == (out_w, out_h):
        return np.asarray(depth_mm, dtype=np.float32)
    ys = np.clip(np.round((np.arange(out_h) + 0.5) * h / out_h - 0.5).astype(int), 0, h - 1)
    xs = np.clip(np.round((np.arange(out_w) + 0.5) * w / out_w - 0.5).astype(int), 0, w - 1)
    return np.asarray(depth_mm[ys][:, xs], dtype=np.float32)


def scale_intrinsics(K: np.ndarray, in_hw: tuple[int, int], out_wh: tuple[int, int]) -> np.ndarray:
    in_h, in_w = int(in_hw[0]), int(in_hw[1])
    out_w, out_h = int(out_wh[0]), int(out_wh[1])
    sx = out_w / float(in_w)
    sy = out_h / float(in_h)
    out = np.asarray(K, dtype=np.float64).copy()
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[1, 1] *= sy
    out[1, 2] *= sy
    return out


def prepare_depth(depth_mm: np.ndarray, K: np.ndarray, res: ResolutionCase) -> tuple[np.ndarray, np.ndarray]:
    if (int(depth_mm.shape[1]), int(depth_mm.shape[0])) == (res.width, res.height):
        return np.asarray(depth_mm, dtype=np.float32), np.asarray(K, dtype=np.float64)
    return (
        downsample_nearest(depth_mm, (res.width, res.height)),
        scale_intrinsics(K, depth_mm.shape, (res.width, res.height)),
    )


def backproject_depth_base(depth_mm: np.ndarray, K: np.ndarray, T_cam2base: np.ndarray,
                           cfg: ContainerPlaceConfig) -> np.ndarray:
    lo_mm = 1000.0 * float(cfg.rim_depth_range_m[0])
    hi_mm = 1000.0 * float(cfg.rim_depth_range_m[1])
    mm = np.asarray(depth_mm, dtype=np.float32)
    valid = np.isfinite(mm) & (mm >= lo_mm) & (mm <= hi_mm)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    vs, us = np.nonzero(valid)
    z = mm[vs, us].astype(np.float64) * 0.001
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    pts_cam = np.stack([(us.astype(np.float64) - cx) * z / fx,
                        (vs.astype(np.float64) - cy) * z / fy,
                        z], axis=1)
    T = np.asarray(T_cam2base, dtype=np.float64)
    return pts_cam @ T[:3, :3].T + T[:3, 3]


def rim_error_fields(est: CylinderRimEstimate, ref: CylinderRimEstimate) -> dict[str, Any]:
    if not est.ok:
        return {"err_center_mm": None, "err_radius_mm": None, "err_z_mm": None}
    err_xy = math.hypot(float(est.center_xy_m[0]) - float(ref.center_xy_m[0]),
                        float(est.center_xy_m[1]) - float(ref.center_xy_m[1]))
    return {
        "err_center_mm": 1000.0 * err_xy,
        "err_radius_mm": 1000.0 * abs(float(est.radius_m) - float(ref.radius_m)),
        "err_z_mm": 1000.0 * abs(float(est.z_rim_m) - float(ref.z_rim_m)),
    }


def fit_reference(scan_dir: Path, meta: dict[str, Any], cfg: ContainerPlaceConfig) -> CylinderRimEstimate:
    ply = scan_dir / "fused_object_cloud.ply"
    if not ply.is_file():
        raise FileNotFoundError(f"missing {ply}")
    pts = load_ply_xyz(ply)
    rough = tuple(float(v) for v in meta["aim_xyz_m"][:2])
    est = fit_cylinder_rim(
        pts,
        rough,
        float(meta["table_z_m"]),
        cfg,
        prior_radius_m=None,
        prior_height_m=float(meta.get("object_height_m", 0.11)),
    )
    if not est.ok:
        raise RuntimeError(f"16-view fused reference fit failed: {est.reason}")
    return est


def evaluate_stage0(scan_dir: Path, meta: dict[str, Any], cfg: ContainerPlaceConfig,
                    ref: CylinderRimEstimate) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rough = tuple(float(v) for v in meta["aim_xyz_m"][:2])
    table_z = float(meta["table_z_m"])
    prior_h = float(meta.get("object_height_m", 0.11))
    for vm in non_side_view_metas(meta):
        view = load_scan_view(scan_dir, vm)
        for res in RESOLUTIONS:
            frames: list[tuple[str, int, np.ndarray]] = [("median", -1, view.depth_median_mm)]
            frames.extend((f"f{i}", i, view.raw_stack_mm[i]) for i in range(view.raw_stack_mm.shape[0]))
            for frame_label, frame_idx, depth in frames:
                mm, K = prepare_depth(depth, view.K, res)
                pts = backproject_depth_base(mm, K, view.T_cam2base, cfg)
                est = fit_cylinder_rim(
                    pts,
                    rough,
                    table_z,
                    cfg,
                    prior_radius_m=None,
                    prior_height_m=prior_h,
                )
                row: dict[str, Any] = {
                    "view": view.name,
                    "index": view.index,
                    "ring": view.ring,
                    "label": view.label,
                    "resolution": res.name,
                    "frame": frame_label,
                    "frame_idx": frame_idx,
                    "ok": est.ok,
                    "reason": est.reason,
                    "cx_mm": 1000.0 * est.center_xy_m[0],
                    "cy_mm": 1000.0 * est.center_xy_m[1],
                    "radius_mm": 1000.0 * est.radius_m,
                    "z_mm": 1000.0 * est.z_rim_m,
                    "inliers": est.inlier_count,
                    "arc_deg": est.arc_span_deg,
                    "mad_mm": 1000.0 * est.residual_mad_m if math.isfinite(est.residual_mad_m) else None,
                }
                row.update(rim_error_fields(est, ref))
                rows.append(row)
    return rows


def _ang_diff_arr(angle: np.ndarray, center: float) -> np.ndarray:
    return (angle - center + math.pi) % (2.0 * math.pi) - math.pi


def occlude_rear_arc(points: np.ndarray, center_xy: np.ndarray, radius_m: float, z_rim_m: float,
                     camera_xy: np.ndarray, occluded_frac: float) -> np.ndarray:
    """Remove a rear-arc wedge of rim-like points; ``occluded_frac`` is fraction of 360 deg."""
    if occluded_frac <= 0.0 or len(points) == 0:
        return points
    center_xy = np.asarray(center_xy, dtype=np.float64)
    camera_xy = np.asarray(camera_xy, dtype=np.float64)
    away = center_xy - camera_xy[:2]
    rear_angle = math.atan2(float(away[1]), float(away[0]))
    rel = points[:, :2] - center_xy[None, :]
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    rad = np.hypot(rel[:, 0], rel[:, 1])
    rim_like = (
        (rad >= 0.65 * float(radius_m))
        & (rad <= 1.35 * float(radius_m))
        & (np.abs(points[:, 2] - float(z_rim_m)) <= 0.040)
    )
    half_width = math.pi * float(occluded_frac)
    remove = rim_like & (np.abs(_ang_diff_arr(ang, rear_angle)) <= half_width)
    return points[~remove]


def synthesize_block_finger_clutter(center_xy: np.ndarray, z_rim_m: float, rng: np.random.Generator,
                                    n_clutter: int = 1500, n_fly: int = 400) -> np.ndarray:
    """Base-frame held-block/finger clutter and flying points for deterministic pressure tests."""
    center_xy = np.asarray(center_xy, dtype=np.float64)
    n_block = int(round(0.64 * n_clutter))
    n_finger = int(n_clutter) - n_block

    # Block bottom/side patch: compact interior clutter (mostly inside the mouth radius).
    yaw = 0.35
    c, s = math.cos(yaw), math.sin(yaw)
    uv = rng.uniform(-1.0, 1.0, (n_block, 2)) * np.array([0.030, 0.018])
    xy_block = np.column_stack([
        center_xy[0] + c * uv[:, 0] - s * uv[:, 1],
        center_xy[1] + s * uv[:, 0] + c * uv[:, 1],
    ])
    z_block = float(z_rim_m) + rng.uniform(-0.006, 0.026, n_block)

    # Two pinching-finger strips just outside/across the rim annulus.
    nf_side = int(math.ceil(n_finger / 2.0))
    strips = []
    for sign in (-1.0, 1.0):
        n = nf_side if sign < 0 else int(n_finger - nf_side)
        if n <= 0:
            continue
        x = center_xy[0] + rng.uniform(-0.026, 0.026, n)
        y = center_xy[1] + sign * rng.uniform(0.043, 0.053, n)
        z = float(z_rim_m) + rng.uniform(-0.012, 0.030, n)
        strips.append(np.column_stack([x, y, z]))
    xy_finger = np.vstack(strips) if strips else np.empty((0, 3))

    block = np.column_stack([xy_block, z_block])
    fly_xy = center_xy[None, :] + rng.uniform(-0.070, 0.070, (n_fly, 2))
    fly_z = float(z_rim_m) + rng.uniform(-0.025, 0.025, n_fly)
    fly = np.column_stack([fly_xy, fly_z])
    return np.vstack([block, xy_finger, fly]).astype(np.float64)


def evaluate_stage4(scan_dir: Path, meta: dict[str, Any], cfg: ContainerPlaceConfig,
                    ref: CylinderRimEstimate, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    table_z = float(meta["table_z_m"])
    wanted = {1, 9}
    for vm in non_side_view_metas(meta):
        if int(vm.get("index", -1)) not in wanted:
            continue
        view = load_scan_view(scan_dir, vm)
        ref_center = np.asarray(ref.center_xy_m, dtype=np.float64)
        for res in RESOLUTIONS:
            for occ in (0.0, 0.45, 0.55, 0.65):
                for frame_idx in range(view.raw_stack_mm.shape[0]):
                    mm, K = prepare_depth(view.raw_stack_mm[frame_idx], view.K, res)
                    pts = backproject_depth_base(mm, K, view.T_cam2base, cfg)
                    pts = occlude_rear_arc(
                        pts,
                        ref_center,
                        float(ref.radius_m),
                        float(ref.z_rim_m),
                        view.T_cam2base[:2, 3],
                        occ,
                    )
                    case_seed = int(seed + 1000 * view.index + 100 * round(occ * 100) + frame_idx)
                    rng = np.random.default_rng(case_seed)
                    clutter = synthesize_block_finger_clutter(ref_center, float(ref.z_rim_m), rng)
                    pts_case = np.vstack([pts, clutter]) if len(pts) else clutter

                    locked = fit_rim_locked_radius(
                        pts_case,
                        ref.center_xy_m,
                        float(ref.radius_m),
                        float(ref.z_rim_m),
                        cfg,
                    )
                    free = fit_cylinder_rim(
                        pts_case,
                        ref.center_xy_m,
                        table_z,
                        cfg,
                        prior_radius_m=None,
                        prior_height_m=float(ref.z_rim_m) - table_z,
                    )
                    for method, est in (("locked_R", locked), ("free_3DOF", free)):
                        row: dict[str, Any] = {
                            "view": view.name,
                            "index": view.index,
                            "resolution": res.name,
                            "occlusion": occ,
                            "frame_idx": frame_idx,
                            "method": method,
                            "ok": est.ok,
                            "reason": est.reason,
                            "inliers": est.inlier_count,
                            "arc_deg": est.arc_span_deg,
                            "mad_mm": 1000.0 * est.residual_mad_m if math.isfinite(est.residual_mad_m) else None,
                        }
                        row.update(rim_error_fields(est, ref))
                        rows.append(row)
    return rows


def _median_err(rows: list[dict[str, Any]], *, missing_as_large: bool = True) -> float:
    vals: list[float] = []
    for row in rows:
        val = row.get("err_center_mm")
        if val is None:
            if missing_as_large:
                vals.append(1e3)
        else:
            vals.append(float(val))
    if not vals:
        return float("inf")
    return float(np.median(vals))


def acceptance_summary(stage0_rows: list[dict[str, Any]], stage4_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    checks: list[dict[str, Any]] = []
    ok_all = True
    for view_idx, view_name in ((1, "view_01"), (9, "view_09")):
        rows = [r for r in stage0_rows
                if r["resolution"] == "848x480" and int(r["index"]) == view_idx and int(r["frame_idx"]) >= 0 and r["ok"]]
        med = _median_err(rows, missing_as_large=False)
        ok = math.isfinite(med) and med <= 4.0
        ok_all &= ok
        checks.append({
            "name": f"Stage0 {view_name} 848x480 single-frame median centre error <= 4.0 mm",
            "value": med,
            "threshold": "<= 4.0 mm",
            "ok": ok,
        })
    rows55 = [r for r in stage4_rows
              if r["resolution"] == "848x480" and abs(float(r["occlusion"]) - 0.55) < 1e-9
              and r["method"] == "locked_R"]
    med55 = _median_err(rows55, missing_as_large=True)
    ok55 = med55 <= 5.0
    ok_all &= ok55
    checks.append({
        "name": "Stage4 55% rear occlusion + clutter: locked-R 848x480 median <= 5.0 mm",
        "value": med55,
        "threshold": "<= 5.0 mm",
        "ok": ok55,
    })
    rows65l = [r for r in stage4_rows
               if r["resolution"] == "848x480" and abs(float(r["occlusion"]) - 0.65) < 1e-9
               and r["method"] == "locked_R"]
    rows65f = [r for r in stage4_rows
               if r["resolution"] == "848x480" and abs(float(r["occlusion"]) - 0.65) < 1e-9
               and r["method"] == "free_3DOF"]
    med65l = _median_err(rows65l, missing_as_large=True)
    med65f = _median_err(rows65f, missing_as_large=True)
    ok65 = med65l < med65f
    ok_all &= ok65
    checks.append({
        "name": "Stage4 65% rear occlusion: locked-R median strictly better than free-3DOF",
        "value": med65l,
        "threshold": f"< free_3DOF median {med65f:.3f} mm",
        "ok": ok65,
    })
    return checks, ok_all


def _rotation_tilt_azimuth(tilt_deg: float, azimuth_rad: float) -> np.ndarray:
    st, ct = math.sin(math.radians(tilt_deg)), math.cos(math.radians(tilt_deg))
    x = np.array([st * math.cos(azimuth_rad), st * math.sin(azimuth_rad), -ct], dtype=np.float64)
    y = np.array([-math.sin(azimuth_rad), math.cos(azimuth_rad), 0.0], dtype=np.float64)
    y -= float(np.dot(y, x)) * x
    y /= max(np.linalg.norm(y), 1e-12)
    z = np.cross(x, y)
    z /= max(np.linalg.norm(z), 1e-12)
    return np.column_stack([x, y, z])


def _solve_checked(core: Any, T: np.ndarray, seed: np.ndarray) -> tuple[Optional[np.ndarray], str]:
    out = core.solve_ik_checked(np.asarray(T, dtype=np.float64), np.asarray(seed, dtype=np.float64), None)
    if isinstance(out, tuple):
        q, reason = out
    else:
        q, reason = out, ""
    if q is None:
        return None, str(reason)
    return np.asarray(q, dtype=np.float64), str(reason)


def run_ik_sweep() -> tuple[list[str], bool]:
    """Real URDF + IkPlannerCore reachability table at a 10-degree joint margin."""
    try:
        import cpp_core._rebot_cpp_core as cpp  # noqa: PLC0415
        from utils.camera_utils import load_config  # noqa: PLC0415
        from utils.transforms import pose6d_to_mat4  # noqa: PLC0415
    except Exception as exc:
        return [f"ERROR: cpp IK sweep imports failed: {exc!r}"], False

    urdf = SDK_ROOT / "urdf" / "RS" / "urdf" / "ReBot_Arm_RS.urdf"
    if not urdf.is_file():
        return [f"ERROR: missing URDF {urdf}"], False
    params = {"max_iter": 200, "tolerance": 1e-4, "step_size": 0.5, "damping": 1e-6}
    core = cpp.IkPlannerCore(str(urdf), "gripper_end", 6, params, math.radians(10.0))
    try:
        cfg = load_config(PROJECT_ROOT / "config" / "default.yaml")
        rp = cfg["robot"]["ready_pose"]
        T_ready = pose6d_to_mat4(float(rp["x"]), float(rp["y"]), float(rp["z"]),
                                 float(rp["roll"]), float(rp["pitch"]), float(rp["yaw"]))
    except Exception as exc:
        return [f"ERROR: unable to load ready pose for IK seed: {exc!r}"], False
    q_ready, reason = _solve_checked(core, T_ready, np.zeros(6, dtype=np.float64))
    if q_ready is None:
        return [f"ERROR: ready-pose IK seed failed: {reason}"], False

    reaches = (0.30, 0.36, 0.40, 0.499)
    z_list_mm = (130, 160, 190, 220, 260)
    tilts = (0, 10, 15, 20, 25, 30)
    lines = [
        f"ready seed q_deg={np.degrees(q_ready).round(2).tolist()}",
        "",
        "cell legend: `out` = only radial-out tilt azimuth, `in` = only radial-in, `both` = either/both feasible, `--` = no 10 deg-margin IK solution",
        "",
        "| r (m) | z_tcp (mm) | " + " | ".join(f"tilt {t}°" for t in tilts) + " |",
        "|---:|---:|" + "---:|" * len(tilts),
    ]
    for r in reaches:
        for z_mm in z_list_mm:
            cells: list[str] = []
            for tilt in tilts:
                feasible: list[str] = []
                for label, az in (("out", 0.0), ("in", math.pi)):
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :3] = _rotation_tilt_azimuth(float(tilt), az)
                    T[:3, 3] = [float(r), 0.0, float(z_mm) * 0.001]
                    q, _reason = _solve_checked(core, T, q_ready)
                    if q is not None:
                        feasible.append(label)
                cells.append("both" if len(feasible) == 2 else feasible[0] if feasible else "--")
            lines.append(f"| {r:.3f} | {z_mm} | " + " | ".join(cells) + " |")
    return lines, True


def _fmt(val: Any, digits: int = 2) -> str:
    if val is None:
        return "--"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "--"
    return f"{f:.{digits}f}"


def parse_block_dims(text: Optional[str]) -> Optional[tuple[float, float, float]]:
    if text is None:
        return None
    parts = [p for p in text.lower().replace("x", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError("--block-dims-mm must be 'L,W,H' or 'LxWxH'")
    dims = tuple(float(p) for p in parts)
    if any(not math.isfinite(v) or v <= 0.0 for v in dims):
        raise ValueError("--block-dims-mm values must be positive finite numbers")
    return dims  # type: ignore[return-value]


def render_audit(scan_dir: Path, meta: dict[str, Any], ref: CylinderRimEstimate,
                 stage0_rows: list[dict[str, Any]], stage4_rows: list[dict[str, Any]],
                 checks: list[dict[str, Any]], ik_lines: Optional[list[str]], args: argparse.Namespace) -> str:
    table_z = float(meta["table_z_m"])
    lines: list[str] = [
        "# 20261201-05 container rim offline audit",
        "",
        f"- generated_unix: `{time.time():.3f}`",
        f"- scan_dir: `{scan_dir}`",
        f"- seed: `{int(args.seed)}`",
        "- depth groups: native `1280x720` and runtime-shaped nearest-neighbour `848x480`",
        "- all centre/radius/z errors are self-consistency errors relative to the 16-view fused fit, not caliper truth",
        "",
        "## 16-view fused self-consistency reference",
        "",
        "| item | value |",
        "|---|---:|",
        f"| center_xy_mm | ({1000.0 * ref.center_xy_m[0]:.3f}, {1000.0 * ref.center_xy_m[1]:.3f}) |",
        f"| radius_mm | {1000.0 * ref.radius_m:.3f} |",
        f"| z_rim_mm_base | {1000.0 * ref.z_rim_m:.3f} |",
        f"| height_above_table_mm | {1000.0 * (ref.z_rim_m - table_z):.3f} |",
        f"| inliers / arc_deg / residual_MAD_mm | {ref.inlier_count} / {ref.arc_span_deg:.1f} / {1000.0 * ref.residual_mad_m:.3f} |",
        f"| cavity_high_frac / fill_warn | {ref.cavity_high_frac:.3f} / {ref.cavity_fill_warn} |",
        "",
    ]

    dout = args.caliper_d_out_mm
    din = args.caliper_d_in_mm
    hcal = args.caliper_height_mm
    dims = parse_block_dims(args.block_dims_mm)
    if dout is not None or din is not None or hcal is not None or dims is not None:
        lines.extend(["## Caliper/block truth comparison (manually measured input)", "", "| item | value |", "|---|---:|"])
        if dout is not None and din is not None:
            r_cal = 0.25 * (float(dout) + float(din))
            lines.append(f"| rim centreline radius from calipers mm | {r_cal:.3f} |")
            lines.append(f"| fused radius minus caliper mm | {1000.0 * ref.radius_m - r_cal:+.3f} |")
            lines.append(f"| effective inner clearance diameter mm | {float(din):.3f} |")
        if hcal is not None:
            lines.append(f"| fused height minus caliper height mm | {1000.0 * (ref.z_rim_m - table_z) - float(hcal):+.3f} |")
        if dims is not None:
            diag = math.hypot(dims[0], dims[1])
            lines.append(f"| block horizontal diagonal mm | {diag:.3f} |")
            if din is not None:
                lines.append(f"| inner diameter minus block diagonal mm | {float(din) - diag:+.3f} |")
        lines.append("")

    lines.extend([
        "## Acceptance checks",
        "",
        "| check | value | threshold | result |",
        "|---|---:|---:|---|",
    ])
    for chk in checks:
        lines.append(f"| {chk['name']} | {_fmt(chk['value'], 3)} mm | {chk['threshold']} | {'PASS' if chk['ok'] else 'FAIL'} |")
    lines.append("")

    lines.extend([
        "## Stage 0 non-side view fit rows",
        "",
        "One row per temporal median or raw single frame. `err_*` is relative to the fused self-consistency reference.",
        "",
        "| view | ring | res | frame | ok/reason | err_xy mm | err_R mm | err_z mm | R mm | z mm | inliers | arc deg | MAD mm |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in stage0_rows:
        lines.append(
            f"| {r['view']} | {r['ring']} | {r['resolution']} | {r['frame']} | "
            f"{'ok' if r['ok'] else r['reason']} | {_fmt(r['err_center_mm'], 2)} | {_fmt(r['err_radius_mm'], 2)} | "
            f"{_fmt(r['err_z_mm'], 2)} | {_fmt(r['radius_mm'], 2)} | {_fmt(r['z_mm'], 2)} | "
            f"{r['inliers']} | {_fmt(r['arc_deg'], 1)} | {_fmt(r['mad_mm'], 2)} |"
        )
    lines.append("")

    lines.extend([
        "## Stage 4 same-frame rear-occlusion/clutter pressure rows",
        "",
        "Every occluded case includes 1500 synthetic held-block/finger points and 400 flying points; locked-R uses the fused radius as the Stage-0 locked radius.",
        "",
        "| view | res | occ | frame | method | ok/reason | err_xy mm | inliers | arc deg | MAD mm |",
        "|---|---|---:|---:|---|---|---:|---:|---:|---:|",
    ])
    for r in stage4_rows:
        lines.append(
            f"| {r['view']} | {r['resolution']} | {100.0 * float(r['occlusion']):.0f}% | {r['frame_idx']} | "
            f"{r['method']} | {'ok' if r['ok'] else r['reason']} | {_fmt(r['err_center_mm'], 2)} | "
            f"{r['inliers']} | {_fmt(r['arc_deg'], 1)} | {_fmt(r['mad_mm'], 2)} |"
        )
    lines.append("")

    if ik_lines is not None:
        lines.extend(["## URDF IkPlannerCore reach/tilt sweep (10 deg joint margin)", ""] + ik_lines + [""])
    lines.extend([
        "## Notes for tomorrow's physical truth fill-in",
        "",
        "- Re-run with `--caliper-d-out-mm`, `--caliper-d-in-mm`, `--caliper-height-mm` and `--block-dims-mm` after caliper measurement.",
        "- The fused radius/height above is only a self-consistency reference; it is not proof of absolute physical scale.",
        "- `camera_bracket` and `jaw_margin_m` remain unopened/un-calibrated; Phase 2 must keep the 15..25 deg no-roll pose envelope.",
        "",
    ])
    return "\n".join(lines)


def synthetic_rim_cloud(rng: np.random.Generator) -> tuple[np.ndarray, tuple[float, float], float, float]:
    center = np.array([0.360, -0.045], dtype=np.float64)
    radius = 0.0425
    table_z = 0.0
    z_rim = table_z + 0.104
    n = 4200
    ang = rng.uniform(0.0, 2.0 * math.pi, n)
    zwall = z_rim - rng.uniform(0.0, 0.021, n)
    rad = radius + rng.normal(0.0, 0.0008, n)
    wall = np.column_stack([
        center[0] + rad * np.cos(ang),
        center[1] + rad * np.sin(ang),
        zwall + rng.normal(0.0, 0.0006, n),
    ])
    ntop = 1800
    angt = rng.uniform(0.0, 2.0 * math.pi, ntop)
    radt = radius + rng.normal(0.0, 0.00055, ntop)
    top = np.column_stack([
        center[0] + radt * np.cos(angt),
        center[1] + radt * np.sin(angt),
        z_rim + rng.normal(0.0, 0.0007, ntop),
    ])
    nbg = 1200
    bg = np.column_stack([
        center[0] + rng.uniform(-0.08, 0.08, nbg),
        center[1] + rng.uniform(-0.08, 0.08, nbg),
        table_z + rng.normal(0.0, 0.0008, nbg),
    ])
    return np.vstack([wall, top, bg]), (float(center[0]), float(center[1])), table_z, z_rim


def run_selftest() -> int:
    try:
        cfg = parse_container_place_config(None)
        rng = np.random.default_rng(20261201)
        pts, center, table_z, z_rim = synthetic_rim_cloud(rng)
        free = fit_cylinder_rim(pts, center, table_z, cfg, prior_height_m=z_rim - table_z)
        if not free.ok:
            raise AssertionError(f"synthetic free rim fit failed: {free.reason}")
        err0 = math.hypot(free.center_xy_m[0] - center[0], free.center_xy_m[1] - center[1])
        if err0 > 0.004:
            raise AssertionError(f"synthetic free rim centre error too large: {1000 * err0:.2f} mm")

        # Keep only a 40% frontal arc and inject the same style of clutter used
        # by the scan pressure test; locked radius must still recover the centre.
        center_arr = np.asarray(center, dtype=np.float64)
        ang = np.arctan2(pts[:, 1] - center_arr[1], pts[:, 0] - center_arr[0])
        rel = pts[:, :2] - center_arr[None, :]
        rad = np.hypot(rel[:, 0], rel[:, 1])
        rim_like = (rad > 0.030) & (rad < 0.055) & (pts[:, 2] > z_rim - 0.030)
        remove = rim_like & (np.abs(_ang_diff_arr(ang, math.pi)) < math.pi * 0.60)
        pts_occ = np.vstack([pts[~remove], synthesize_block_finger_clutter(center_arr, z_rim, rng)])
        locked = fit_rim_locked_radius(pts_occ, center, free.radius_m, z_rim, cfg)
        if not locked.ok:
            raise AssertionError(f"synthetic locked rim fit failed: {locked.reason}")
        err1 = math.hypot(locked.center_xy_m[0] - center[0], locked.center_xy_m[1] - center[1])
        if err1 > 0.005:
            raise AssertionError(f"synthetic locked rim centre error too large: {1000 * err1:.2f} mm")
    except Exception as exc:
        print(f"[container-rim-selftest] FAIL: {exc}")
        return 1
    print("[container-rim-selftest] PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scan-dir", type=Path, default=DEFAULT_SCAN_DIR)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--ik-sweep", action="store_true", help="append real-URDF IkPlannerCore reach/tilt table")
    ap.add_argument("--out-audit", type=Path, default=DEFAULT_AUDIT)
    ap.add_argument("--caliper-d-out-mm", type=float, default=None)
    ap.add_argument("--caliper-d-in-mm", type=float, default=None)
    ap.add_argument("--caliper-height-mm", type=float, default=None)
    ap.add_argument("--block-dims-mm", type=str, default=None, help="L,W,H or LxWxH in millimetres")
    ap.add_argument("--selftest", action="store_true", help="run a pure synthetic offline self-test and exit")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()
    scan_dir = Path(args.scan_dir)
    if not scan_dir.is_dir():
        print(f"[container-rim-offline] ERROR: scan dir missing: {scan_dir}")
        return 2
    try:
        for name in ("caliper_d_out_mm", "caliper_d_in_mm", "caliper_height_mm"):
            val = getattr(args, name)
            if val is not None:
                _finite_float(val, f"--{name.replace('_', '-')}")
        parse_block_dims(args.block_dims_mm)
        cfg = parse_container_place_config(None)
        meta = load_session_meta(scan_dir)
        ref = fit_reference(scan_dir, meta, cfg)
        stage0_rows = evaluate_stage0(scan_dir, meta, cfg, ref)
        stage4_rows = evaluate_stage4(scan_dir, meta, cfg, ref, int(args.seed))
        checks, checks_ok = acceptance_summary(stage0_rows, stage4_rows)
        ik_lines: Optional[list[str]] = None
        ik_ok = True
        if args.ik_sweep:
            ik_lines, ik_ok = run_ik_sweep()
        audit = render_audit(scan_dir, meta, ref, stage0_rows, stage4_rows, checks, ik_lines, args)
        out = Path(args.out_audit)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(audit, encoding="utf-8")
    except Exception as exc:
        print(f"[container-rim-offline] ERROR: {exc}")
        return 1

    print(f"[container-rim-offline] audit written: {out}")
    print(f"[container-rim-offline] reference center_mm=({1000 * ref.center_xy_m[0]:.2f},{1000 * ref.center_xy_m[1]:.2f}) "
          f"R_mm={1000 * ref.radius_m:.2f} H_mm={1000 * (ref.z_rim_m - float(meta['table_z_m'])):.2f}")
    for chk in checks:
        print(f"[container-rim-offline] {'PASS' if chk['ok'] else 'FAIL'}: {chk['name']} value={_fmt(chk['value'], 3)}")
    ok = bool(checks_ok and ik_ok)
    print(f"[container-rim-offline] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
