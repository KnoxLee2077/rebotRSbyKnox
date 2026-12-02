#!/usr/bin/env python3
"""Multi-view 360-degree RGB-D object scanner starting from ready_pose.

Reuses existing camera/robot bring-up, estop/safe_exit, C++ phase-sync PTP
motion (_pregrasp_ptp), floor-clearance guards, FK/hand-eye transforms, and
temporal median depth fusion (place_scan.fuse_depth_frames) to capture dense
multi-angle RGB + raw/median depth + camera/TCP poses + fused colored PLY
point clouds under Log/scan_360/<stamp>_<name>/.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT.parent / "reBotArm_control_py"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.calib.two_view_overlap import _connect_robot, _open_camera_with_args  # noqa: E402
from utils.base_frame_grasp import (  # noqa: E402
    fingertip_floor_drop_m,
    make_controller_ik_check,
    measure_local_table_z,
    palm_housing_floor_drop_m,
)
from utils.camera_utils import (  # noqa: E402
    compose_cam_to_base_transform,
    load_config,
    load_hand_eye,
)
from utils.estop import EStopAbort  # noqa: E402
from utils.grasp_cfg import (  # noqa: E402
    _scale_limit,
    get_max_joint_jerk,
    get_max_joint_vel,
)
from utils.grasp_flow import (  # noqa: E402
    _pregrasp_ptp,
    _read_arm_joint_positions,
    set_j1lead_config,
)
from utils.place_scan import fuse_depth_frames  # noqa: E402
from utils.scene_3d_nbv_core import (  # noqa: E402
    _axis_rot,
    _min_rotation,
    _plane_z_at,
    build_raw_view,
    compute_fk_tcp,
    tcp_from_camera,
    wait_until_still,
)
from utils.scene_3d_ref import backproject_pixels  # noqa: E402


TABLE_CLEARANCE_M = 0.045
CAM_TABLE_CLEARANCE_M = 0.080
MIN_DEPTH_M = 0.08
MAX_DEPTH_M = 1.50
MAX_STEP_JOINT_DEG = 115.0

SCAN_ROLLS_DEG: tuple[float, ...] = (0.0, -30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -120.0, 120.0, -150.0, 150.0, 180.0)

RING_SPECS: tuple[tuple[str, float, tuple[float, ...], tuple[float, ...]], ...] = (
    ("top", 8.0, (0.0, -45.0, 45.0, -90.0, 90.0), (0.28, 0.32, 0.25, 0.36)),
    (
        "high",
        30.0,
        (-150.0, -120.0, -90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0),
        (0.28, 0.32, 0.25, 0.36),
    ),
    (
        "side",
        52.0,
        (90.0, 60.0, 30.0, 0.0, -30.0, -60.0, -90.0),
        (0.28, 0.32, 0.25, 0.36),
    ),
    (
        "closeup",
        22.0,
        (-35.0, 0.0, 35.0),
        (0.22, 0.25, 0.28),
    ),
)


@dataclass
class PlannedView:
    """One safety-gated, IK-verified camera viewpoint around the target object."""

    index: int
    ring: str
    label: str
    az_offset_deg: float
    az_world_deg: float
    tilt_deg: float
    dist_m: float
    roll_deg: float
    T_cam: np.ndarray
    T_tcp: np.ndarray
    q_sol: np.ndarray
    max_dq_deg: float


@dataclass
class CapturedScanFrame:
    """Single view capture with multi-frame median depth and exact poses."""

    index: int
    ring: str
    label: str
    az_offset_deg: float
    tilt_deg: float
    dist_m: float
    roll_deg: float
    color_bgr: np.ndarray
    depth_raw_mm: np.ndarray
    depth_median_f32_mm: np.ndarray
    depth_valid_count: np.ndarray
    depth_std_f32_mm: np.ndarray
    valid_frac: float
    depth_std_scalar_mm: float
    K: np.ndarray
    q_meas: np.ndarray
    q_cmd: np.ndarray
    dq_capture_deg: float
    T_tcp2base: np.ndarray
    T_cam2base: np.ndarray
    T_hand_eye: np.ndarray
    wall_ts: float
    mono_ts: float
    view_dir: str


def build_parser() -> argparse.ArgumentParser:
    """CLI argument parser for multi-view 360-degree object scanning."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--name", default="pen_holder", help="Object label for output directory")
    ap.add_argument("--out-dir", default=None, help="Override output directory")
    ap.add_argument("--cam-res", default="1280x720@30", help="Camera WxH@FPS (default 1280x720@30)")
    ap.add_argument("--cam-align", default="hw", choices=("hw", "sw", "auto"))
    ap.add_argument("--no-cam-sync", action="store_true")
    ap.add_argument("--no-sdk-filters", action="store_true")
    ap.add_argument("--hand-eye", default=None)
    ap.add_argument("--no-comp", action="store_true")
    ap.add_argument("--target-xyz", default=None, help="Explicit base-frame aim x,y,z (m)")
    ap.add_argument("--auto", action="store_true", help="Skip OpenCV click window and use auto-detected target")
    ap.add_argument("--object-height-m", type=float, default=0.11, help="Approx object height (m)")
    ap.add_argument("--object-radius-m", type=float, default=0.06, help="Approx object radius (m)")
    ap.add_argument("--frames", type=int, default=7, help="Depth frames per view for temporal median (1..30)")
    ap.add_argument("--drain-frames", type=int, default=4, help="Stale frames drained per view before capture")
    ap.add_argument("--speed-scale", type=float, default=1.0, help="(0, 1.5] velocity multiplier")
    ap.add_argument("--max-views", type=int, default=24, help="Max planned views around object")
    ap.add_argument("--save-raw-stack", action="store_true", help="Also save all N raw depth frames per view")
    ap.add_argument("--no-open-gripper", action="store_true", help="Skip opening gripper to full (~5.3 rad) before observing")
    ap.add_argument("--dry-run", action="store_true", help="Plan views from ready without moving")
    ap.add_argument("--selftest", action="store_true", help="Run pure-offline synthetic self-test")
    return ap


def validate_args(args: argparse.Namespace) -> Optional[str]:
    """Fail-closed CLI validation before touching hardware."""
    if not str(args.name or "").strip():
        return "--name must not be empty"
    if not (0.02 <= float(args.object_height_m) <= 0.40) or not math.isfinite(float(args.object_height_m)):
        return "--object-height-m must be in [0.02, 0.40]"
    if not (0.01 <= float(args.object_radius_m) <= 0.25) or not math.isfinite(float(args.object_radius_m)):
        return "--object-radius-m must be in [0.01, 0.25]"
    if not (1 <= int(args.frames) <= 30):
        return "--frames must be in [1, 30]"
    if not (0 <= int(args.drain_frames) <= 20):
        return "--drain-frames must be in [0, 20]"
    if not (0.0 < float(args.speed_scale) <= 1.5) or not math.isfinite(float(args.speed_scale)):
        return "--speed-scale must be in (0, 1.5]"
    if not (1 <= int(args.max_views) <= 64):
        return "--max-views must be in [1, 64]"
    if args.target_xyz is not None:
        parts = [p.strip() for p in str(args.target_xyz).split(",")]
        if len(parts) != 3:
            return "--target-xyz must be x,y,z"
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            return "--target-xyz elements must be numeric"
        if not all(math.isfinite(v) for v in vals):
            return "--target-xyz elements must be finite"
    return None


def _parse_target_xyz(raw: str) -> np.ndarray:
    return np.array([float(x.strip()) for x in raw.split(",")], dtype=np.float64)


def _compute_cam_to_base(
    T_tcp2base: np.ndarray,
    T_hand_eye: np.ndarray,
    cfg: dict[str, Any],
    *,
    apply_comp: bool,
) -> np.ndarray:
    if apply_comp:
        return compose_cam_to_base_transform(T_tcp2base, T_hand_eye, cfg)
    return np.asarray(T_tcp2base, dtype=np.float64) @ np.asarray(T_hand_eye, dtype=np.float64)


def _estimate_table_z(
    view: Any,
    fallback_z: float,
    x: float = 0.40,
    y: float = 0.0,
) -> float:
    plane = getattr(view, "plane_raw", None)
    if plane is not None:
        z_est = _plane_z_at(plane, x, y)
        if z_est is not None and math.isfinite(float(z_est)):
            return float(z_est)
    return float(fallback_z)


def estimate_auto_target(
    color_bgr: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    q_ready: np.ndarray,
    T_hand_eye: np.ndarray,
    cfg: dict[str, Any],
    *,
    apply_comp: bool,
    table_z_fallback: float,
    object_height_m: float,
    robot_model: Any = None,
) -> tuple[np.ndarray, float, Optional[tuple[int, int]], Any]:
    """Estimate target aim point & table Z from the initial ready frame."""
    view = build_raw_view(
        color_bgr,
        depth_mm,
        K,
        q_ready,
        T_hand_eye,
        cfg,
        apply_comp=apply_comp,
        robot_model=robot_model,
        label="ready",
        depth_stride=2,
        mesh_stride=4,
        crop_fg_to_workspace=True,
    )
    table_z = _estimate_table_z(view, table_z_fallback)
    pts = np.asarray(view.pts_fg, dtype=np.float64)
    if len(pts) > 0:
        in_ws = (
            (pts[:, 0] >= 0.16)
            & (pts[:, 0] <= 0.72)
            & (pts[:, 1] >= -0.42)
            & (pts[:, 1] <= 0.42)
        )
        pts = pts[in_ws]
    if len(pts) == 0:
        aim = np.array([0.42, 0.0, table_z + 0.55 * object_height_m], dtype=np.float64)
        return aim, table_z, None, view

    # Prefer tall foreground cluster (e.g. pen holder) over flat desk items.
    rel_z = pts[:, 2] - table_z
    tall = pts[rel_z >= max(0.035, 0.35 * object_height_m)]
    cand_pts = tall if len(tall) >= 40 else pts
    cell = 0.05
    gx = np.floor(cand_pts[:, 0] / cell).astype(np.int64)
    gy = np.floor(cand_pts[:, 1] / cell).astype(np.int64)
    keys, counts = np.unique(np.stack([gx, gy], axis=1), axis=0, return_counts=True)
    best_key = keys[int(np.argmax(counts))]
    in_cell = (np.abs(cand_pts[:, 0] - (best_key[0] + 0.5) * cell) <= 0.07) & (
        np.abs(cand_pts[:, 1] - (best_key[1] + 0.5) * cell) <= 0.07
    )
    cluster = cand_pts[in_cell] if np.any(in_cell) else cand_pts
    cx = float(np.median(cluster[:, 0]))
    cy = float(np.median(cluster[:, 1]))
    tz_local = measure_local_table_z(
        depth_mm, None, K, view.T_cam2base_raw, np.array([cx, cy, table_z + 0.04])
    )
    if tz_local is not None and math.isfinite(float(tz_local)):
        table_z = float(tz_local)
    top_z = float(np.quantile(cluster[:, 2], 0.95))
    eff_h = max(0.04, min(0.35, top_z - table_z))
    aim = np.array([cx, cy, table_z + 0.55 * eff_h], dtype=np.float64)

    # Project aim back to pixel coordinates for UI crosshair.
    T_inv = np.linalg.inv(view.T_cam2base_raw)
    p_cam = T_inv[:3, :3] @ aim + T_inv[:3, 3]
    px: Optional[tuple[int, int]] = None
    if p_cam[2] > 0.05:
        u = int(round(float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2])))
        v = int(round(float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2])))
        h, w = color_bgr.shape[:2]
        if 0 <= u < w and 0 <= v < h:
            px = (u, v)
    return aim, table_z, px, view


def backproject_click_target(
    u: int,
    v: int,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    table_z_fallback: float,
    object_height_m: float,
) -> Optional[tuple[np.ndarray, float]]:
    """Back-project a user click around (u, v), resisting wire-mesh holes."""
    h, w = depth_mm.shape[:2]
    r = 18
    u0, u1 = max(0, int(u) - r), min(w, int(u) + r + 1)
    v0, v1 = max(0, int(v) - r), min(h, int(v) + r + 1)
    patch = np.asarray(depth_mm[v0:v1, u0:u1], dtype=np.float32)
    valid = np.isfinite(patch) & (patch > MIN_DEPTH_M * 1000.0) & (patch < MAX_DEPTH_M * 1000.0)
    if not np.any(valid):
        return None
    vals = patch[valid]
    # Use the nearer foreground surface mode so holes looking through a mesh
    # cylinder do not pull the target to the back wall.
    near_floor = float(np.quantile(vals, 0.15))
    fg_vals = vals[vals <= near_floor + 120.0]
    z_m = float(np.median(fg_vals if len(fg_vals) else vals)) * 0.001
    p_base = backproject_pixels(
        np.array([v], dtype=np.int64),
        np.array([u], dtype=np.int64),
        np.array([z_m], dtype=np.float64),
        K,
        T_cam2base,
    )[0]
    tz_local = measure_local_table_z(depth_mm, None, K, T_cam2base, p_base)
    tz = float(tz_local) if tz_local is not None and math.isfinite(float(tz_local)) else float(table_z_fallback)
    aim = np.array([float(p_base[0]), float(p_base[1]), tz + 0.55 * float(object_height_m)], dtype=np.float64)
    return aim, tz


def pick_target_interactive(
    color_bgr: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    auto_aim: np.ndarray,
    auto_px: Optional[tuple[int, int]],
    table_z: float,
    object_height_m: float,
    *,
    estop_check: Callable[[], None] = lambda: None,
) -> Optional[tuple[np.ndarray, float]]:
    """OpenCV window to click-select the pen holder or press Enter for auto-target."""
    win = "Scan360 Target Pick (Left-Click object | Enter/Space start | Q/Esc abort)"
    state = {"aim": auto_aim.copy(), "tz": float(table_z), "px": auto_px}

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        res = backproject_click_target(
            x, y, depth_mm, K, T_cam2base, table_z, object_height_m
        )
        if res is not None:
            state["aim"], state["tz"] = res
            state["px"] = (int(x), int(y))
            p = state["aim"]
            print(f"[Target] 已点选 ({x},{y}) -> base=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f}) m, table_z={state['tz']:+.3f} m")
        else:
            print(f"[Target][WARN] 点击 ({x},{y}) 邻域无有效深度，请重试")

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, _on_mouse)
    try:
        while True:
            estop_check()
            vis = color_bgr.copy()
            px = state["px"]
            if px is not None:
                cv2.drawMarker(vis, px, (0, 255, 0), cv2.MARKER_CROSS, 30, 2)
                cv2.circle(vis, px, 22, (0, 255, 0), 2)
            p = state["aim"]
            msg1 = f"Target XYZ=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})m tableZ={state['tz']:+.3f}m"
            msg2 = "Left-Click: select pen holder | Enter/Space: START 360 scan | Q/Esc: abort"
            cv2.putText(vis, msg1, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(vis, msg2, (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
            cv2.imshow(win, vis)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10, 32):  # Enter / Space
                return state["aim"], float(state["tz"])
            if key in (ord("q"), ord("Q"), 27):  # Q / Esc
                return None
    finally:
        try:
            cv2.destroyWindow(win)
        except Exception:
            pass


def _pose_clears_guards(
    T_cam: np.ndarray,
    T_tcp: np.ndarray,
    aim_xyz: np.ndarray,
    *,
    table_z: float,
    object_height_m: float,
    object_radius_m: float,
) -> bool:
    """Ensure camera and TCP stay above table and outside object keep-out cylinder."""
    r_keep = float(object_radius_m) + 0.080
    z_top_keep = float(table_z) + float(object_height_m) + 0.090
    for T in (T_cam, T_tcp):
        p = np.asarray(T[:3, 3], dtype=np.float64)
        r_xy = math.hypot(float(p[0] - aim_xyz[0]), float(p[1] - aim_xyz[1]))
        if r_xy < r_keep and float(p[2]) < z_top_keep:
            return False
    if float(T_cam[2, 3]) < float(table_z) + CAM_TABLE_CLEARANCE_M:
        return False
    R_tcp = np.asarray(T_tcp[:3, :3], dtype=np.float64)
    drop = max(fingertip_floor_drop_m(R_tcp), palm_housing_floor_drop_m(R_tcp))
    if float(T_tcp[2, 3]) - drop < float(table_z) + TABLE_CLEARANCE_M:
        return False
    return True


def generate_scan_candidates(
    *,
    aim_xyz: np.ndarray,
    T_cam_ready: np.ndarray,
    q_ready: np.ndarray,
    T_hand_eye: np.ndarray,
    cfg: dict[str, Any],
    ik_check: Callable[[np.ndarray, np.ndarray], Optional[np.ndarray]],
    table_z: float,
    object_height_m: float,
    object_radius_m: float,
    apply_comp: bool = True,
    max_views: int = 24,
    ring_specs: Sequence[tuple[str, float, Sequence[float], Sequence[float]]] = RING_SPECS,
) -> list[PlannedView]:
    """Generate ordered, safety-gated, branch-consistent scan viewpoints."""
    aim = np.asarray(aim_xyz, dtype=np.float64).reshape(3)
    R_ref = np.asarray(T_cam_ready[:3, :3], dtype=np.float64)
    radial = np.asarray(T_cam_ready[:2, 3], dtype=np.float64) - aim[:2]
    yaw0 = math.atan2(float(radial[1]), float(radial[0])) if np.linalg.norm(radial) > 1e-4 else math.pi

    planned: list[PlannedView] = []
    q_prev = np.asarray(q_ready, dtype=np.float64).reshape(-1)[:6].copy()
    q_rdy = q_prev.copy()

    for ring_name, tilt_deg, az_offsets, dists in ring_specs:
        tilt_rad = math.radians(float(tilt_deg))
        for az_off in az_offsets:
            if len(planned) >= int(max_views):
                return planned
            az_rad = yaw0 + math.radians(float(az_off))
            toward = np.array(
                [
                    math.sin(tilt_rad) * math.cos(az_rad),
                    math.sin(tilt_rad) * math.sin(az_rad),
                    math.cos(tilt_rad),
                ],
                dtype=np.float64,
            )
            R_base = _min_rotation(R_ref[:, 2], -toward) @ R_ref

            best_choice: Optional[tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]] = None
            for dist_m in dists:
                T_opt = np.eye(4, dtype=np.float64)
                T_opt[:3, :3] = R_base
                T_opt[:3, 3] = aim + float(dist_m) * toward

                for roll_deg in SCAN_ROLLS_DEG:
                    T_cam = T_opt.copy()
                    T_cam[:3, :3] = _axis_rot(T_opt[:3, 2], math.radians(float(roll_deg))) @ R_base
                    T_tcp = tcp_from_camera(T_cam, T_hand_eye, cfg, apply_comp=apply_comp)
                    if not _pose_clears_guards(
                        T_cam,
                        T_tcp,
                        aim,
                        table_z=table_z,
                        object_height_m=object_height_m,
                        object_radius_m=object_radius_m,
                    ):
                        continue
                    q_j1 = q_rdy.copy()
                    q_j1[0] = -math.atan2(float(T_tcp[1, 3]), float(T_tcp[0, 3]))
                    q_sol = None
                    dq_deg = 999.0
                    for seed in (q_prev, q_rdy, q_j1):
                        cand_q = ik_check(T_tcp, seed)
                        if cand_q is not None:
                            cand_dq = float(np.degrees(np.max(np.abs(cand_q[:6] - q_prev))))
                            if cand_dq <= MAX_STEP_JOINT_DEG and (q_sol is None or cand_dq < dq_deg):
                                q_sol = cand_q
                                dq_deg = cand_dq
                    if q_sol is None:
                        continue
                    if best_choice is None or dq_deg < best_choice[0]:
                        best_choice = (dq_deg, float(dist_m), float(roll_deg), T_cam, T_tcp, q_sol[:6].copy())
                if best_choice is not None:
                    break

            if best_choice is not None:
                dq_deg, dist_m, roll_deg, T_cam, T_tcp, q_sol = best_choice
                idx = len(planned) + 1
                lbl = f"{ring_name}_az{float(az_off):+.0f}_t{float(tilt_deg):.0f}"
                planned.append(
                    PlannedView(
                        index=idx,
                        ring=ring_name,
                        label=lbl,
                        az_offset_deg=float(az_off),
                        az_world_deg=math.degrees(az_rad),
                        tilt_deg=float(tilt_deg),
                        dist_m=float(dist_m),
                        roll_deg=float(roll_deg),
                        T_cam=T_cam,
                        T_tcp=T_tcp,
                        q_sol=q_sol,
                        max_dq_deg=dq_deg,
                    )
                )
                q_prev = q_sol
    return planned


def capture_multiframe_view(
    *,
    cam: Any,
    read_q_fn: Callable[[], np.ndarray],
    read_q_cmd_fn: Callable[[], np.ndarray],
    T_hand_eye: np.ndarray,
    cfg: dict[str, Any],
    out_dir: Path,
    index: int,
    ring: str,
    label: str,
    az_offset_deg: float,
    tilt_deg: float,
    dist_m: float,
    roll_deg: float,
    n_frames: int = 7,
    drain_frames: int = 4,
    apply_comp: bool = True,
    save_raw_stack: bool = False,
    robot_model: Any = None,
    abort_check: Callable[[], None] = lambda: None,
) -> Optional[CapturedScanFrame]:
    """Wait until still, drain stale frames, fuse N depth frames, and write view files."""
    still_ok, span_deg = wait_until_still(
        read_q_fn,
        window_s=0.25,
        max_span_deg=0.10,
        timeout_s=2.0,
        abort_check=abort_check,
    )
    if not still_ok:
        print(f"[Scan][WARN] {label} 停稳达上限 (span={span_deg:.2f}°)，继续抓拍")

    read_cam_fn = getattr(cam, "get_latest_frame", None) or cam.get_frame
    for attempt in range(2):
        abort_check()
        for _ in range(max(0, int(drain_frames))):
            cam.get_frame()
        q_before = np.asarray(read_q_fn(), dtype=np.float64)[:6]
        colors: list[np.ndarray] = []
        depths: list[np.ndarray] = []
        for _ in range(max(1, int(n_frames))):
            abort_check()
            c_bgr, d_mm = read_cam_fn()
            if c_bgr is not None and d_mm is not None:
                colors.append(np.asarray(c_bgr, dtype=np.uint8).copy())
                depths.append(np.asarray(d_mm, dtype=np.float32).copy())
        q_after = np.asarray(read_q_fn(), dtype=np.float64)[:6]
        if not depths:
            continue
        dq_deg = float(np.degrees(np.max(np.abs(q_after - q_before))))
        if dq_deg <= 0.30 or attempt == 1:
            q_mid = 0.5 * (q_before + q_after)
            q_cmd = np.asarray(read_q_cmd_fn(), dtype=np.float64)[:6]
            med_mm, valid_frac, std_scalar = fuse_depth_frames(
                depths, min_depth_m=MIN_DEPTH_M, max_depth_m=MAX_DEPTH_M
            )
            stack = np.stack(depths, axis=0)
            valid_stack = (
                np.isfinite(stack)
                & (stack > MIN_DEPTH_M * 1000.0)
                & (stack < MAX_DEPTH_M * 1000.0)
            )
            valid_count = np.sum(valid_stack, axis=0).astype(np.uint8)
            masked = np.where(valid_stack, stack, np.nan)
            std_map = np.zeros(med_mm.shape, dtype=np.float32)
            has_multi = valid_count >= 2
            if np.any(has_multi):
                m_sub = masked[:, has_multi]
                mean_sub = np.nanmean(m_sub, axis=0)
                std_map[has_multi] = np.sqrt(
                    np.nanmean((m_sub - mean_sub[None, :]) ** 2, axis=0)
                ).astype(np.float32)

            mid_idx = len(colors) // 2
            color_mid = colors[mid_idx]
            depth_raw_u16 = np.clip(np.rint(depths[mid_idx]), 0.0, 65535.0).astype(np.uint16)
            depth_med_u16 = np.clip(np.rint(med_mm), 0.0, 65535.0).astype(np.uint16)

            T_tcp = compute_fk_tcp(q_mid, robot_model=robot_model)
            T_he = np.asarray(T_hand_eye, dtype=np.float64)
            T_cam = _compute_cam_to_base(T_tcp, T_he, cfg, apply_comp=apply_comp)
            K = np.asarray(cam.K, dtype=np.float64).copy()

            safe_tag = label.replace("+", "p").replace("-", "m")
            rel_dir = f"views/view_{index:02d}_{safe_tag}"
            vdir = out_dir / rel_dir
            vdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(vdir / "color.png"), color_mid)
            cv2.imwrite(str(vdir / "depth_raw_mm.png"), depth_raw_u16)
            cv2.imwrite(str(vdir / "depth_median_mm.png"), depth_med_u16)

            wall_ts = time.time()
            mono_ts = time.monotonic()
            np.savez_compressed(
                vdir / "meta.npz",
                K=K,
                T_cam2base=T_cam,
                T_tcp2base=T_tcp,
                T_hand_eye=T_he,
                q_meas=q_mid,
                q_cmd=q_cmd,
                dq_capture_deg=np.float64(dq_deg),
                depth_median_f32_mm=med_mm.astype(np.float32),
                depth_valid_count=valid_count,
                depth_std_f32_mm=std_map,
                valid_frac=np.float64(valid_frac),
                depth_std_scalar_mm=np.float64(std_scalar),
                timestamp_wall=np.float64(wall_ts),
                timestamp_mono=np.float64(mono_ts),
            )
            if save_raw_stack:
                np.savez_compressed(
                    vdir / "raw_stack.npz",
                    depths_f32_mm=stack.astype(np.float32),
                )
            pose_meta = {
                "index": int(index),
                "ring": ring,
                "label": label,
                "az_offset_deg": float(az_offset_deg),
                "tilt_deg": float(tilt_deg),
                "dist_m": float(dist_m),
                "roll_deg": float(roll_deg),
                "n_frames_fused": len(depths),
                "valid_frac": float(valid_frac),
                "depth_std_scalar_mm": float(std_scalar),
                "dq_capture_deg": float(dq_deg),
                "q_meas_rad": q_mid.tolist(),
                "q_meas_deg": np.degrees(q_mid).tolist(),
                "q_cmd_rad": q_cmd.tolist(),
                "T_tcp2base": T_tcp.tolist(),
                "T_cam2base": T_cam.tolist(),
                "K": K.tolist(),
                "image_wh": [int(color_mid.shape[1]), int(color_mid.shape[0])],
                "timestamp_wall": wall_ts,
            }
            (vdir / "pose.json").write_text(
                json.dumps(pose_meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"[Scan #{index:02d}] {label:22s} | frames={len(depths)} "
                f"valid={valid_frac * 100:4.1f}% std={std_scalar:4.2f}mm dq={dq_deg:.3f}°"
            )
            return CapturedScanFrame(
                index=index,
                ring=ring,
                label=label,
                az_offset_deg=az_offset_deg,
                tilt_deg=tilt_deg,
                dist_m=dist_m,
                roll_deg=roll_deg,
                color_bgr=color_mid,
                depth_raw_mm=depth_raw_u16,
                depth_median_f32_mm=med_mm,
                depth_valid_count=valid_count,
                depth_std_f32_mm=std_map,
                valid_frac=valid_frac,
                depth_std_scalar_mm=std_scalar,
                K=K,
                q_meas=q_mid,
                q_cmd=q_cmd,
                dq_capture_deg=dq_deg,
                T_tcp2base=T_tcp,
                T_cam2base=T_cam,
                T_hand_eye=T_he,
                wall_ts=wall_ts,
                mono_ts=mono_ts,
                view_dir=rel_dir,
            )
        time.sleep(0.15)
    return None


def _write_ply_xyzrgb(path: Path, pts: np.ndarray, rgb_u8: np.ndarray) -> int:
    """Write binary little-endian PLY point cloud with XYZ + RGB."""
    n = int(len(pts))
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec = np.empty(n, dtype=dtype)
    if n > 0:
        rec["x"] = pts[:, 0].astype(np.float32)
        rec["y"] = pts[:, 1].astype(np.float32)
        rec["z"] = pts[:, 2].astype(np.float32)
        rec["r"] = rgb_u8[:, 0].astype(np.uint8)
        rec["g"] = rgb_u8[:, 1].astype(np.uint8)
        rec["b"] = rgb_u8[:, 2].astype(np.uint8)
    with open(path, "wb") as f:
        f.write(header)
        rec.tofile(f)
    return n


def _build_contact_sheet(frames: Sequence[CapturedScanFrame], out_path: Path) -> None:
    if not frames:
        return
    tw, th = 320, 180
    cols = min(5, max(1, len(frames)))
    rows = int(math.ceil(len(frames) / cols))
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols)
        tile = cv2.resize(fr.color_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        txt = f"#{fr.index:02d} {fr.label}"
        cv2.putText(tile, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(out_path), canvas)


def export_scan_outputs(
    *,
    out_dir: Path,
    frames: Sequence[CapturedScanFrame],
    aim_xyz: np.ndarray,
    table_z: float,
    object_height_m: float,
    object_radius_m: float,
    skipped_views: Sequence[dict[str, Any]],
    args_meta: dict[str, Any],
) -> dict[str, Any]:
    """Fuse captured views into colored object/scene PLY clouds, contact sheet, and metadata."""
    obj_pts_list: list[np.ndarray] = []
    obj_rgb_list: list[np.ndarray] = []
    scn_pts_list: list[np.ndarray] = []
    scn_rgb_list: list[np.ndarray] = []

    xy_pad = max(0.16, float(object_radius_m) + 0.12)
    z_lo = float(table_z) - 0.025
    z_hi = float(table_z) + float(object_height_m) + 0.15

    for fr in frames:
        mm = fr.depth_median_f32_mm
        valid = np.isfinite(mm) & (mm > MIN_DEPTH_M * 1000.0) & (mm < MAX_DEPTH_M * 1000.0)
        vs, us = np.nonzero(valid)
        if len(us) > 0:
            z_m = mm[vs, us].astype(np.float64) * 0.001
            pts_w = backproject_pixels(vs, us, z_m, fr.K, fr.T_cam2base)
            rgb_w = fr.color_bgr[vs, us][:, ::-1]
            mask_obj = (
                (np.abs(pts_w[:, 0] - aim_xyz[0]) <= xy_pad)
                & (np.abs(pts_w[:, 1] - aim_xyz[1]) <= xy_pad)
                & (pts_w[:, 2] >= z_lo)
                & (pts_w[:, 2] <= z_hi)
            )
            if np.any(mask_obj):
                obj_pts_list.append(pts_w[mask_obj])
                obj_rgb_list.append(rgb_w[mask_obj])

        # Downsampled scene cloud (stride 4)
        mm_s = mm[::4, ::4]
        val_s = np.isfinite(mm_s) & (mm_s > MIN_DEPTH_M * 1000.0) & (mm_s < MAX_DEPTH_M * 1000.0)
        vs_s, us_s = np.nonzero(val_s)
        if len(us_s) > 0:
            K_s = fr.K.copy()
            K_s[0, :] /= 4.0
            K_s[1, :] /= 4.0
            pts_s = backproject_pixels(
                vs_s, us_s, mm_s[vs_s, us_s].astype(np.float64) * 0.001, K_s, fr.T_cam2base
            )
            rgb_s = fr.color_bgr[::4, ::4][vs_s, us_s][:, ::-1]
            in_box = (np.hypot(pts_s[:, 0], pts_s[:, 1]) <= 1.2) & (pts_s[:, 2] >= -0.15) & (pts_s[:, 2] <= 0.65)
            if np.any(in_box):
                scn_pts_list.append(pts_s[in_box])
                scn_rgb_list.append(rgb_s[in_box])

    obj_pts = np.concatenate(obj_pts_list, axis=0) if obj_pts_list else np.zeros((0, 3), dtype=np.float64)
    obj_rgb = np.concatenate(obj_rgb_list, axis=0) if obj_rgb_list else np.zeros((0, 3), dtype=np.uint8)
    if len(obj_pts) > 800000:
        idx = np.linspace(0, len(obj_pts) - 1, 800000, dtype=np.int64)
        obj_pts, obj_rgb = obj_pts[idx], obj_rgb[idx]

    scn_pts = np.concatenate(scn_pts_list, axis=0) if scn_pts_list else np.zeros((0, 3), dtype=np.float64)
    scn_rgb = np.concatenate(scn_rgb_list, axis=0) if scn_rgb_list else np.zeros((0, 3), dtype=np.uint8)
    if len(scn_pts) > 400000:
        idx = np.linspace(0, len(scn_pts) - 1, 400000, dtype=np.int64)
        scn_pts, scn_rgb = scn_pts[idx], scn_rgb[idx]

    n_obj = _write_ply_xyzrgb(out_dir / "fused_object_cloud.ply", obj_pts, obj_rgb)
    n_scn = _write_ply_xyzrgb(out_dir / "fused_scene_cloud.ply", scn_pts, scn_rgb)
    _build_contact_sheet(frames, out_dir / "contact_sheet.jpg")

    az_vals = [fr.az_offset_deg for fr in frames if fr.index > 0]
    tilt_vals = [fr.tilt_deg for fr in frames]
    meta = {
        "args": args_meta,
        "aim_xyz_m": aim_xyz.tolist(),
        "table_z_m": float(table_z),
        "object_height_m": float(object_height_m),
        "object_radius_m": float(object_radius_m),
        "n_views_captured": len(frames),
        "n_views_skipped": len(skipped_views),
        "skipped_views": list(skipped_views),
        "azimuth_offsets_deg": az_vals,
        "azimuth_span_deg": (float(max(az_vals) - min(az_vals)) if az_vals else 0.0),
        "tilt_min_deg": (float(min(tilt_vals)) if tilt_vals else 0.0),
        "tilt_max_deg": (float(max(tilt_vals)) if tilt_vals else 0.0),
        "fused_object_points": int(n_obj),
        "fused_scene_points": int(n_scn),
        "views": [
            {
                "index": fr.index,
                "ring": fr.ring,
                "label": fr.label,
                "az_offset_deg": fr.az_offset_deg,
                "tilt_deg": fr.tilt_deg,
                "dist_m": fr.dist_m,
                "roll_deg": fr.roll_deg,
                "valid_frac": fr.valid_frac,
                "depth_std_scalar_mm": fr.depth_std_scalar_mm,
                "view_dir": fr.view_dir,
            }
            for fr in frames
        ],
    }
    (out_dir / "session_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


def run_selftest() -> int:
    """Offline end-to-end verification using synthetic depth/RGB and real URDF IK."""
    import tempfile
    from utils.grasp_flow import _ik_chain_for_plan
    from utils.scene_3d_nbv_core import render_synthetic_boxes

    cfg = load_config(ROOT / "config" / "default.yaml")
    ready_cfg = (cfg.get("robot") or {}).get("ready_pose") or {}
    K = np.array([[610.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_he = np.array(
        [
            [0.0, -0.518, 0.8554, -0.10],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -0.8554, -0.518, 0.10],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ik_check, q_ready = _ik_chain_for_plan(None, ready_cfg, min_joint_margin_rad=math.radians(8.0))
    T_cam_ready = compute_fk_tcp(q_ready) @ T_he
    aim = np.array([0.45, -0.20, 0.06], dtype=np.float64)
    boxes = [((0.45, -0.20, 0.055), (0.09, 0.09, 0.11), (40, 40, 40))]

    views = generate_scan_candidates(
        aim_xyz=aim,
        T_cam_ready=T_cam_ready,
        q_ready=q_ready,
        T_hand_eye=T_he,
        cfg=cfg,
        ik_check=ik_check,
        table_z=0.0,
        object_height_m=0.11,
        object_radius_m=0.06,
        apply_comp=False,
        max_views=12,
    )
    assert len(views) >= 6, f"expected >=6 views, got {len(views)}"

    class _FakeCam:
        def __init__(self) -> None:
            self.K = K
            self._T = T_cam_ready
            self._rng = np.random.default_rng(7)

        def get_frame(self):
            bgr, d_mm = render_synthetic_boxes(K, (480, 640), self._T, boxes)
            noisy = d_mm.astype(np.float32) + self._rng.normal(0.0, 1.2, size=d_mm.shape).astype(np.float32)
            # Simulate wire-mesh holes (zeros)
            noisy[::12, ::12] = 0.0
            return bgr, np.clip(noisy, 0.0, 6000.0)

    cam = _FakeCam()
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        captured: list[CapturedScanFrame] = []
        fr0 = capture_multiframe_view(
            cam=cam,
            read_q_fn=lambda: q_ready,
            read_q_cmd_fn=lambda: q_ready,
            T_hand_eye=T_he,
            cfg=cfg,
            out_dir=out_dir,
            index=0,
            ring="ready",
            label="ready",
            az_offset_deg=0.0,
            tilt_deg=45.0,
            dist_m=float(np.linalg.norm(T_cam_ready[:3, 3] - aim)),
            roll_deg=0.0,
            n_frames=5,
            drain_frames=1,
            apply_comp=False,
            save_raw_stack=True,
        )
        assert fr0 is not None
        captured.append(fr0)
        for v in views[:3]:
            cam._T = v.T_cam
            fr = capture_multiframe_view(
                cam=cam,
                read_q_fn=lambda q=v.q_sol: q,
                read_q_cmd_fn=lambda q=v.q_sol: q,
                T_hand_eye=T_he,
                cfg=cfg,
                out_dir=out_dir,
                index=v.index,
                ring=v.ring,
                label=v.label,
                az_offset_deg=v.az_offset_deg,
                tilt_deg=v.tilt_deg,
                dist_m=v.dist_m,
                roll_deg=v.roll_deg,
                n_frames=5,
                drain_frames=1,
                apply_comp=False,
            )
            assert fr is not None
            captured.append(fr)
        meta = export_scan_outputs(
            out_dir=out_dir,
            frames=captured,
            aim_xyz=aim,
            table_z=0.0,
            object_height_m=0.11,
            object_radius_m=0.06,
            skipped_views=[],
            args_meta={"selftest": True},
        )
        assert meta["n_views_captured"] == 4
        assert meta["fused_object_points"] > 100, f"expected >100 obj_pts, got {meta['fused_object_points']}"
        assert (out_dir / "session_meta.json").is_file()
        assert (out_dir / "fused_object_cloud.ply").is_file()
        assert (out_dir / "fused_scene_cloud.ply").is_file()
        assert (out_dir / "contact_sheet.jpg").is_file()
        assert (out_dir / captured[0].view_dir / "raw_stack.npz").is_file()
        print(
            f"[Selftest] PASS: planned={len(views)} captured={meta['n_views_captured']} "
            f"obj_pts={meta['fused_object_points']} scene_pts={meta['fused_scene_points']}"
        )
    return 0


def open_gripper_before_observe(
    grasp_driver: Any,
    estop_check: Callable[[], None] = lambda: None,
) -> Optional[float]:
    """Open the gripper fully (~5.3 rad from config angle_open) before observing."""
    if grasp_driver is None:
        return None
    print("[Scan360] 张开夹爪至全开（~5.3 rad）后再观察…")
    grasp_driver.open_gripper(wait=True)
    estop_check()
    pos: Optional[float] = None
    try:
        st = grasp_driver.get_gripper_state()
        if st is not None and len(st) > 0:
            pos = float(st[0])
            print(f"[Scan360] 夹爪已张开到位: pos={pos:+.3f} rad")
    except Exception:
        pass
    return pos


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()
    err = validate_args(args)
    if err:
        print(f"[Scan360][Error] {err}", file=sys.stderr)
        return 2

    from utils import cpp_backend as _cppb
    from utils.estop import check_active as estop_check, get_active as estop_get, install as estop_install
    from utils.safe_exit import _move_ready, safe_exit

    cfg = load_config(ROOT / args.config)
    set_j1lead_config(cfg)
    try:
        resolved_pb = _cppb.resolve_backend(cfg, "cpp" if _cppb.is_available() else "python", "planner")
        _cppb.set_planner_backend(resolved_pb)
        resolved_rt = _cppb.resolve_backend(cfg, None, "rt")
        _cppb.set_rt_backend(resolved_rt)
        print(f"[Scan360] backend: planner={resolved_pb} rt={resolved_rt}")
    except Exception as exc:
        print(f"[Scan360][WARN] cpp_backend init: {exc}")

    cam_type = str((cfg.get("camera") or {}).get("type", "orbbec_gemini2"))
    if args.hand_eye:
        he_p = Path(args.hand_eye)
        T_he = np.load(str(he_p if he_p.is_absolute() else ROOT / he_p), allow_pickle=False)["T_result"].astype(np.float64)
    else:
        T_he, _ = load_hand_eye(ROOT, cam_type)
    if T_he is None:
        print(f"[Scan360][Error] 未找到手眼标定 (camera={cam_type})", file=sys.stderr)
        return 2

    ready_cfg = (cfg.get("robot") or {}).get("ready_pose") or {}
    grasp_cfg = (cfg.get("grasp_pipeline") or {}).get("grasp") or {}
    table_z_default = float(grasp_cfg.get("table_z_m", 0.0))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(args.name).strip())
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "Log" / "scan_360" / f"{stamp}_{safe_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Scan360] 输出目录: {out_dir}")

    cam = _open_camera_with_args(cfg, args)
    rebotarm = controller = grasp_driver = hotkeys = None
    captured: list[CapturedScanFrame] = []
    skipped: list[dict[str, Any]] = []
    aim_xyz: Optional[np.ndarray] = None
    table_z = table_z_default

    try:
        rebotarm, controller, grasp_driver = _connect_robot(cfg)
        _, hotkeys = estop_install(cfg.get("estop"), controller, grasp_driver, ROOT)
        print("[Scan360] 移动至 ready 位姿…")
        _move_ready(controller, ready_cfg)
        estop_check()
        if not args.no_open_gripper:
            open_gripper_before_observe(grasp_driver, estop_check=estop_check)

        # Drain and capture ready view
        for _ in range(max(2, int(args.drain_frames))):
            cam.get_frame()
        c0, d0 = cam.get_frame()
        if c0 is None or d0 is None:
            print("[Scan360][Error] ready 位相机抓拍失败", file=sys.stderr)
            return 2
        q_ready = _read_arm_joint_positions(controller)[:6].copy()
        apply_comp = not bool(args.no_comp)
        T_tcp_ready = compute_fk_tcp(q_ready)
        T_cam_ready = _compute_cam_to_base(T_tcp_ready, T_he, cfg, apply_comp=apply_comp)

        auto_aim, table_z, auto_px, _ = estimate_auto_target(
            c0,
            d0,
            cam.K,
            q_ready,
            T_he,
            cfg,
            apply_comp=apply_comp,
            table_z_fallback=table_z_default,
            object_height_m=float(args.object_height_m),
        )
        if args.target_xyz is not None:
            aim_xyz = _parse_target_xyz(args.target_xyz)
        elif args.auto:
            aim_xyz = auto_aim
            print(f"[Scan360] 自动目标中心: xyz=({aim_xyz[0]:+.3f},{aim_xyz[1]:+.3f},{aim_xyz[2]:+.3f}) m, table_z={table_z:+.3f} m")
        else:
            picked = pick_target_interactive(
                c0,
                d0,
                cam.K,
                T_cam_ready,
                auto_aim,
                auto_px,
                table_z,
                float(args.object_height_m),
                estop_check=estop_check,
            )
            if picked is None:
                print("[Scan360] 已取消扫描")
                return 0
            aim_xyz, table_z = picked

        ik_check = make_controller_ik_check(controller, min_joint_margin_rad=math.radians(8.0))
        planned = generate_scan_candidates(
            aim_xyz=aim_xyz,
            T_cam_ready=T_cam_ready,
            q_ready=q_ready,
            T_hand_eye=T_he,
            cfg=cfg,
            ik_check=ik_check,
            table_z=table_z,
            object_height_m=float(args.object_height_m),
            object_radius_m=float(args.object_radius_m),
            apply_comp=apply_comp,
            max_views=int(args.max_views),
        )
        print(f"[Scan360] 规划完成：{len(planned)} 个环绕视角（含 ready 共 {len(planned) + 1} 个视角）")
        for v in planned:
            print(
                f"  #{v.index:02d} [{v.ring:7s}] {v.label:22s} "
                f"dist={v.dist_m * 100:4.0f}cm roll={v.roll_deg:+4.0f}° max_dq={v.max_dq_deg:4.1f}°"
            )
        if args.dry_run:
            print("[Scan360] --dry-run 完成，未执行扫描运动")
            return 0

        # Capture View 0 at ready
        fr0 = capture_multiframe_view(
            cam=cam,
            read_q_fn=lambda: _read_arm_joint_positions(controller)[:6],
            read_q_cmd_fn=lambda: np.asarray(controller._q_target[:6], dtype=np.float64),
            T_hand_eye=T_he,
            cfg=cfg,
            out_dir=out_dir,
            index=0,
            ring="ready",
            label="ready",
            az_offset_deg=0.0,
            tilt_deg=float(math.degrees(math.acos(float(np.clip(-T_cam_ready[2, 2], -1.0, 1.0))))),
            dist_m=float(np.linalg.norm(T_cam_ready[:3, 3] - aim_xyz)),
            roll_deg=0.0,
            n_frames=int(args.frames),
            drain_frames=int(args.drain_frames),
            apply_comp=apply_comp,
            save_raw_stack=bool(args.save_raw_stack),
            abort_check=estop_check,
        )
        if fr0 is not None:
            captured.append(fr0)

        max_vel = _scale_limit(get_max_joint_vel(cfg), float(args.speed_scale))
        max_jerk = get_max_joint_jerk(cfg)
        for v in planned:
            estop_check()
            ok_move = _pregrasp_ptp(
                controller,
                grasp_driver,
                v.T_tcp,
                nominal_s=0.95,
                max_joint_vel=max_vel,
                label=f"scan:{v.label}",
                table_z_m=table_z,
                max_joint_jerk=max_jerk,
                phase_sync=True,
            )
            if not ok_move:
                print(f"[Scan360][SKIP] #{v.index:02d} {v.label} 规划/间隙未过，跳过该视角")
                skipped.append({"index": v.index, "label": v.label, "reason": "ptp_rejected"})
                continue
            fr = capture_multiframe_view(
                cam=cam,
                read_q_fn=lambda: _read_arm_joint_positions(controller)[:6],
                read_q_cmd_fn=lambda: np.asarray(controller._q_target[:6], dtype=np.float64),
                T_hand_eye=T_he,
                cfg=cfg,
                out_dir=out_dir,
                index=v.index,
                ring=v.ring,
                label=v.label,
                az_offset_deg=v.az_offset_deg,
                tilt_deg=v.tilt_deg,
                dist_m=v.dist_m,
                roll_deg=v.roll_deg,
                n_frames=int(args.frames),
                drain_frames=int(args.drain_frames),
                apply_comp=apply_comp,
                save_raw_stack=bool(args.save_raw_stack),
                abort_check=estop_check,
            )
            if fr is None:
                skipped.append({"index": v.index, "label": v.label, "reason": "capture_failed"})
            else:
                captured.append(fr)

        print("[Scan360] 扫描完成，返回 ready 位姿…")
        _move_ready(controller, ready_cfg)
    except EStopAbort:
        print("[Scan360][E-STOP] 触发急停，中止扫描并保存已采集视角")
        return 2
    except KeyboardInterrupt:
        print("[Scan360] 收到中断，保存已采集视角并安全退场")
    finally:
        if captured and aim_xyz is not None:
            meta = export_scan_outputs(
                out_dir=out_dir,
                frames=captured,
                aim_xyz=aim_xyz,
                table_z=table_z,
                object_height_m=float(args.object_height_m),
                object_radius_m=float(args.object_radius_m),
                skipped_views=skipped,
                args_meta=vars(args),
            )
            print(
                f"[Scan360] 数据已落盘: {out_dir}\n"
                f"  视角={meta['n_views_captured']} (跳过 {meta['n_views_skipped']}) "
                f"方位跨度={meta['azimuth_span_deg']:.0f}° "
                f"倾角={meta['tilt_min_deg']:.0f}°~{meta['tilt_max_deg']:.0f}°\n"
                f"  物体点云={meta['fused_object_points']} pts -> {out_dir / 'fused_object_cloud.ply'}\n"
                f"  场景点云={meta['fused_scene_points']} pts -> {out_dir / 'fused_scene_cloud.ply'}"
            )
        es = estop_get()
        if controller is not None and getattr(controller, "_running", False):
            try:
                safe_exit(controller, grasp_driver, ready_cfg, es, cfg)
            except Exception as exc:
                print(f"[Exit][WARN] {exc}")
        elif rebotarm is not None and (es is None or not getattr(es, "latched", False)):
            try:
                rebotarm.disconnect()
            except Exception:
                pass
        if hotkeys is not None:
            try:
                hotkeys.stop()
            except Exception:
                pass
        try:
            cam.close()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
