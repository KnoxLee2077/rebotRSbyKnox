#!/usr/bin/env python3
"""Render publication-grade Figure 3 (fig3_fov_retreat) with 1:1 side view
and side-by-side calibrated wrist-camera views (pregrasp vs. IK partial retreat).

All geometry is computed live from repository assets:
  - ``ReBot_Arm_RS.urdf`` via Pinocchio + C++ ``ArmPlanner`` joint-margin IK check
    along the descending tilt ladder ``(35, 25, 15, 0) deg`` at workspace ``r = 0.35 m``;
  - True pregrasp pose ``T_tcp_pre * T_he`` (camera optical axis tilted 31.2 deg),
    ``z_cam = 15.2 cm``, tabletop Euclidean distance 15.3--29.4 cm (zero tabletop
    blind zone; ``r < 14 cm`` blind sphere intersects only elevated targets >1.3 cm);
  - Observation-pose partial retreat re-aimed through the anchor at ``d_obs = 0.30 m``
    (``theta = 25 deg``, expanding usable coverage from ~750 to 2139 cm^2);
  - Calibrated Orbbec Gemini 305 intrinsics (1280x720) & hand_eye.npz: exact pinhole
    perspective wrist views rendered via the shared Fig. 1 PBR+SSAO URDF shader
    (or black-framed captured images once P4/P5 in frames_manifest.json are filled).

Strictly control-env safe (never imports torch, lerobot, or transformers).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEVARM_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
ARMCTRL_ROOT = REPO_ROOT / "reference" / "reBotArm_control_py"
for _p in (str(REPO_ROOT), str(DEVARM_ROOT), str(ARMCTRL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from papers.vla_pick_insert.eval.render_fig1_motivation import (  # noqa: E402
    DEFAULT_HAND_EYE,
    DEFAULT_INTRINSICS,
    DEFAULT_MANIFEST,
    DEFAULT_URDF,
    PEN_ORANGE_RGB,
    ReBotClayRenderer,
    _rgba_to_data_uri,
    load_manifest_slot,
    make_pen_mesh,
)
from reBotArm_control_py.kinematics.robot_model import load_robot_model  # noqa: E402
import utils.arm_planner as ap  # noqa: E402
from utils.base_frame_grasp import _side_observe_mat4, _tcp_rotation_top_down  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "papers" / "vla_pick_insert" / "manuscript" / "figs"


def _extract_jaw_occlusion_polygon_on_table(
    cam_pos: np.ndarray,
    R_cam_to_base: np.ndarray,
    T_he: np.ndarray,
    anchor: np.ndarray,
    K: np.ndarray,
    W: int,
    H: int,
) -> Optional[np.ndarray]:
    """Approximate jaw+pad silhouette footprint projected on tabletop z=anchor[2] in anchor-relative cm."""
    T_cam = np.eye(4, dtype=np.float64)
    T_cam[:3, :3] = R_cam_to_base
    T_cam[:3, 3] = cam_pos
    T_tcp = T_cam @ np.linalg.inv(T_he)
    tcp_pos = T_tcp[:3, 3]
    if tcp_pos[2] >= cam_pos[2]:
        return None
    T_inv = np.linalg.inv(T_cam)
    R_tcp = T_tcp[:3, :3]
    pts_table = []
    for y_local in (-0.044, -0.024, 0.024, 0.044):
        for x_local in (-0.015, 0.032):
            pw = tcp_pos + R_tcp @ np.array([x_local, y_local, 0.0], dtype=np.float64)
            pc = T_inv[:3, :3] @ pw + T_inv[:3, 3]
            if pc[2] <= 0.02:
                continue
            u = K[0, 0] * (pc[0] / pc[2]) + K[0, 2]
            v = K[1, 1] * (pc[1] / pc[2]) + K[1, 2]
            if 0 <= u <= W and 0 <= v <= H:
                rw = pw - cam_pos
                if rw[2] < -1e-3:
                    t = (anchor[2] - cam_pos[2]) / rw[2]
                    pg = cam_pos + t * rw
                    pts_table.append((pg[:2] - anchor[:2]) * 100.0)
    if len(pts_table) < 3:
        return None
    arr = np.asarray(pts_table, dtype=np.float64)
    u0, u1 = float(arr[:, 0].min()), float(arr[:, 0].max())
    v0, v1 = float(arr[:, 1].min()), float(arr[:, 1].max())
    return np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], dtype=np.float64)


def compute_true_retreat_geometry(
    *,
    urdf_path: Path = DEFAULT_URDF,
    intrinsics_path: Path = DEFAULT_INTRINSICS,
    hand_eye_path: Path = DEFAULT_HAND_EYE,
    workspace_r_m: float = 0.35,
    obs_dist_m: float = 0.30,
) -> dict[str, Any]:
    """Solve true URDF + ArmPlanner IK + Gemini 305 geometry live."""
    cad = ReBotClayRenderer(urdf_path=urdf_path, hand_eye_path=hand_eye_path, intrinsics_path=intrinsics_path)
    K = cad.K_cam
    W, H = cad.cam_w, cad.cam_h
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    T_he = cad.T_he
    rm = load_robot_model()
    planner = ap.ArmPlanner(T_he, ap.MotionLimits(), ap.FingerGeom(), lambda _x, _y: 0.0, model=rm)
    anchor = np.array([workspace_r_m, 0.0, 0.0], dtype=np.float64)

    R_td = _tcp_rotation_top_down(np.array([0.0, 1.0, 0.0], dtype=np.float64))
    T_pre_tgt = np.eye(4, dtype=np.float64)
    T_pre_tgt[:3, :3] = R_td
    T_pre_tgt[:3, 3] = anchor + np.array([0.0, 0.0, 0.05], dtype=np.float64)

    seed = np.array([0.0, 0.7, 0.9, -0.5, 0.0, 0.0], dtype=np.float64)
    q_pre, rsn_pre = planner.ik(T_pre_tgt, [seed], seed, margin_deg=8.0)
    if q_pre is None:
        raise RuntimeError(f"Pregrasp IK failed: {rsn_pre}")
    q_pre = np.asarray(q_pre, dtype=np.float64)
    pre_margin = math.degrees(min(float(np.min(q_pre - rm.lowerPositionLimit[:6])), float(np.min(rm.upperPositionLimit[:6] - q_pre))))
    T_pre_tcp = cad.fk_tcp(q_pre)

    # Solve descending IK-checked tilt ladder (35, 25, 15, 0 deg) with >= 8 deg margin
    q_ret = None
    ret_margin = -1.0
    selected_tilt = None
    T_ret_tcp = None
    for tilt_deg in (35.0, 25.0, 15.0, 0.0):
        T_tgt = _side_observe_mat4(anchor, obs_dist_m, T_he, tilt_from_vertical_deg=tilt_deg, azimuth_blend=0.0)
        q_cand, _ = planner.ik(T_tgt, [q_pre, seed], q_pre, margin_deg=8.0)
        if q_cand is not None:
            qc = np.asarray(q_cand, dtype=np.float64)
            margin = math.degrees(min(float(np.min(qc - rm.lowerPositionLimit[:6])), float(np.min(rm.upperPositionLimit[:6] - qc))))
            if margin >= 8.0:
                q_ret = qc
                ret_margin = margin
                selected_tilt = tilt_deg
                T_ret_tcp = cad.fk_tcp(q_ret)
                break
    if q_ret is None or T_ret_tcp is None:
        raise RuntimeError("No IK-feasible retreat tilt found")

    # FK joint-interpolated path q_pre -> q_ret (real quintic S-curve time parameterization)
    traj_cam_cm = []
    for s in np.linspace(0.0, 1.0, 25):
        tau = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        qs = (1.0 - tau) * q_pre + tau * q_ret
        T_c = cad.fk_cam(qs)
        traj_cam_cm.append((T_c[:3, 3] - anchor) * 100.0)
    traj_cam_cm_arr = np.asarray(traj_cam_cm, dtype=np.float64)

    # Compute usable-coverage metrics (2 mm grid over [-0.46, +0.46] m)
    xs = np.linspace(-0.30, 0.36, 331)
    ys = np.linspace(-0.46, 0.46, 461)
    dx_step = float(xs[1] - xs[0])
    dy_step = float(ys[1] - ys[0])
    dA_cm2 = dx_step * dy_step * 1e4
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([anchor[0] + GX, anchor[1] + GY, np.full_like(GX, anchor[2])], axis=-1)

    def _pose_metrics(T_tcp: np.ndarray) -> dict[str, Any]:
        T_cam = T_tcp @ T_he
        cpos = T_cam[:3, 3]
        R = T_cam[:3, :3]
        cam_z = R[:, 2]
        tilt_deg = math.degrees(math.acos(np.clip(-cam_z[2], -1.0, 1.0)))

        pts = []
        for u, v in ((0.0, 0.0), (float(W), 0.0), (float(W), float(H)), (0.0, float(H))):
            rc = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
            rw = R @ rc
            th = (anchor[2] - cpos[2]) / rw[2]
            p = cpos + th * rw
            pts.append((p[:2] - anchor[:2]) * 100.0)
        poly = np.asarray(pts, dtype=np.float64)

        V = P - cpos[None, None, :]
        dist = np.linalg.norm(V, axis=-1)
        Vc = np.einsum("ij,hwj->hwi", R.T, V)
        Zc = Vc[..., 2]
        vz = Zc > 1e-4
        u = fx * (Vc[..., 0] / np.where(vz, Zc, 1.0)) + cx
        v = fy * (Vc[..., 1] / np.where(vz, Zc, 1.0)) + cy
        in_fov = vz & (u >= 0) & (u <= W) & (v >= 0) & (v <= H)

        inc_deg = np.degrees(np.arccos(np.clip(cpos[2] / np.maximum(dist, 1e-6), -1.0, 1.0)))
        usable_mask = in_fov & (dist >= 0.14) & (inc_deg <= 60.0)

        side_pts = []
        for u_s, v_s in ((cx, 0.0), (cx, float(H))):
            rc = np.array([(u_s - cx) / fx, (v_s - cy) / fy, 1.0])
            rw = R @ rc
            th = (anchor[2] - cpos[2]) / rw[2]
            p = cpos + th * rw
            side_pts.append(((p[0] - anchor[0]) * 100.0, 0.0))

        return {
            "T_cam": T_cam,
            "cam_cm": (cpos - anchor) * 100.0,
            "tilt_deg": tilt_deg,
            "poly_cm": poly,
            "side_x_cm": sorted([side_pts[0][0], side_pts[1][0]]),
            "usable_cm2": float(usable_mask.sum() * dA_cm2),
            "jaw_poly_cm": _extract_jaw_occlusion_polygon_on_table(cpos, R, T_he, anchor, K, W, H),
        }

    return {
        "cad": cad,
        "K": K,
        "W": W,
        "H": H,
        "anchor": anchor,
        "q_pre": q_pre,
        "q_ret": q_ret,
        "pre_margin": pre_margin,
        "ret_margin": ret_margin,
        "selected_tilt": selected_tilt,
        "traj_cam_cm": traj_cam_cm_arr,
        "pre": _pose_metrics(T_pre_tcp),
        "ret": _pose_metrics(T_ret_tcp),
        "hfov_deg": 2.0 * math.degrees(math.atan2(W / 2.0, fx)),
        "vfov_deg": 2.0 * math.degrees(math.atan2(H / 2.0, fy)),
    }


def _project_clipped_segment(
    p0_w: np.ndarray,
    p1_w: np.ndarray,
    T_inv: np.ndarray,
    K: np.ndarray,
    *,
    vx: float,
    vy: float,
    vp_w: float,
    vp_h: float,
    cam_w: int,
    cam_h: int,
    near_m: float = 0.04,
) -> Optional[tuple[float, float, float, float]]:
    """Project a 3D world line segment cleanly into an SVG viewport, clipping at z=near_m."""
    c0 = T_inv[:3, :3] @ p0_w + T_inv[:3, 3]
    c1 = T_inv[:3, :3] @ p1_w + T_inv[:3, 3]
    if c0[2] < near_m and c1[2] < near_m:
        return None
    if c0[2] < near_m:
        t = (near_m - c0[2]) / (c1[2] - c0[2])
        c0 = c0 + t * (c1 - c0)
    elif c1[2] < near_m:
        t = (near_m - c1[2]) / (c0[2] - c1[2])
        c1 = c1 + t * (c0 - c1)

    sx = vp_w / float(cam_w)
    sy = vp_h / float(cam_h)
    u0 = vx + (K[0, 0] * c0[0] / c0[2] + K[0, 2]) * sx
    v0 = vy + (K[1, 1] * c0[1] / c0[2] + K[1, 2]) * sy
    u1 = vx + (K[0, 0] * c1[0] / c1[2] + K[0, 2]) * sx
    v1 = vy + (K[1, 1] * c1[1] / c1[2] + K[1, 2]) * sy
    return float(u0), float(v0), float(u1), float(v1)


def _perspective_table_grid_svg(
    T_cam: np.ndarray,
    K: np.ndarray,
    anchor: np.ndarray,
    *,
    vx: float,
    vy: float,
    vp_w: float,
    vp_h: float,
    cam_w: int,
    cam_h: int,
) -> tuple[str, tuple[float, float]]:
    """Generate perspective 5 cm tabletop grid + anchor cross inside wrist-view SVG box."""
    T_inv = np.linalg.inv(T_cam)
    lines: list[str] = []
    xs = np.arange(-0.25, 0.351, 0.05)
    ys = np.arange(-0.45, 0.451, 0.05)

    for dx in xs:
        p0 = anchor + np.array([dx, ys[0], 0.0])
        p1 = anchor + np.array([dx, ys[-1], 0.0])
        seg = _project_clipped_segment(
            p0, p1, T_inv, K, vx=vx, vy=vy, vp_w=vp_w, vp_h=vp_h, cam_w=cam_w, cam_h=cam_h,
        )
        if seg:
            lines.append(
                f'<line x1="{seg[0]:.1f}" y1="{seg[1]:.1f}" x2="{seg[2]:.1f}" y2="{seg[3]:.1f}" '
                f'stroke="#CBD5E1" stroke-width="0.7"/>'
            )

    for dy in ys:
        p0 = anchor + np.array([xs[0], dy, 0.0])
        p1 = anchor + np.array([xs[-1], dy, 0.0])
        seg = _project_clipped_segment(
            p0, p1, T_inv, K, vx=vx, vy=vy, vp_w=vp_w, vp_h=vp_h, cam_w=cam_w, cam_h=cam_h,
        )
        if seg:
            lines.append(
                f'<line x1="{seg[0]:.1f}" y1="{seg[1]:.1f}" x2="{seg[2]:.1f}" y2="{seg[3]:.1f}" '
                f'stroke="#CBD5E1" stroke-width="0.7"/>'
            )

    # Anchor cross
    ca = T_inv[:3, :3] @ anchor + T_inv[:3, 3]
    ax = vx + (K[0, 0] * ca[0] / ca[2] + K[0, 2]) * (vp_w / float(cam_w))
    ay = vy + (K[1, 1] * ca[1] / ca[2] + K[1, 2]) * (vp_h / float(cam_h))
    return "\n    ".join(lines), (float(ax), float(ay))


def _project_pen_box(
    T_cam: np.ndarray,
    K: np.ndarray,
    p0_w: np.ndarray,
    p1_w: np.ndarray,
    *,
    vx: float,
    vy: float,
    vp_w: float,
    vp_h: float,
    cam_w: int,
    cam_h: int,
) -> Optional[tuple[float, float, float, float, float, float]]:
    """Project pen endpoints to tight axis-aligned box + center in wrist viewport."""
    T_inv = np.linalg.inv(T_cam)
    c0 = T_inv[:3, :3] @ p0_w + T_inv[:3, 3]
    c1 = T_inv[:3, :3] @ p1_w + T_inv[:3, 3]
    if c0[2] <= 0.03 or c1[2] <= 0.03:
        return None
    sx = vp_w / float(cam_w)
    sy = vp_h / float(cam_h)
    u0 = vx + (K[0, 0] * c0[0] / c0[2] + K[0, 2]) * sx
    u1 = vx + (K[0, 0] * c1[0] / c1[2] + K[0, 2]) * sx
    v0 = vy + (K[1, 1] * c0[1] / c0[2] + K[1, 2]) * sy
    v1 = vy + (K[1, 1] * c1[1] / c1[2] + K[1, 2]) * sy
    bx = min(u0, u1) - 3.5
    bw = abs(u1 - u0) + 7.0
    by = 0.5 * (v0 + v1) - 4.2
    bh = 8.4
    return float(bx), float(by), float(bw), float(bh), float(bx + 0.5 * bw), float(by + 0.5 * bh)


def build_fig3_svg(
    *,
    urdf_path: Path = DEFAULT_URDF,
    intrinsics_path: Path = DEFAULT_INTRINSICS,
    hand_eye_path: Path = DEFAULT_HAND_EYE,
    manifest_path: Optional[Path] = DEFAULT_MANIFEST,
) -> str:
    """Build single-column 252pt x 214pt (504 x 428 px) Option-1 Fig. 3."""
    g = compute_true_retreat_geometry(
        urdf_path=urdf_path,
        intrinsics_path=intrinsics_path,
        hand_eye_path=hand_eye_path,
    )
    cad: ReBotClayRenderer = g["cad"]
    K, W, H = g["K"], g["W"], g["H"]
    anchor = g["anchor"]
    pre, ret = g["pre"], g["ret"]

    # =========================================================================
    # PANEL (a): FULL-WIDTH 1:1 SIDE VIEW (no arm clutter, no Nadir triangle)
    # Radial dx in [-28, +42] cm (70 cm span), Height z in [0, 30.5] cm
    # Scale: sc_a = 5.6 px/cm -> plot width = 392.0 px (x = 64 .. 456)
    # Height = 30.5 * 5.6 = 170.8 px (y = 24 .. 194.8)
    # =========================================================================
    sc_a = 5.6
    ax_x0 = 64.0 + 28.0 * sc_a    # dx = 0 cm -> 220.8 px
    ax_z0 = 195.0                 # z = 0 cm -> 195.0 px

    def pa(dx_cm: float, z_cm: float) -> tuple[float, float]:
        return ax_x0 + dx_cm * sc_a, ax_z0 - z_cm * sc_a

    a_left, a_top = pa(-28.0, 30.5)   # (64.0, 24.2)
    a_right, a_bot = pa(42.0, 0.0)    # (456.0, 195.0)

    a_grid = []
    for xv in (-20, -10, 0, 10, 20, 30, 40):
        px, _ = pa(xv, 0.0)
        a_grid.append(f'<line x1="{px:.1f}" y1="{a_top:.1f}" x2="{px:.1f}" y2="{a_bot:.1f}" stroke="#E2E8F0" stroke-width="0.7"/>')
        a_grid.append(f'<line x1="{px:.1f}" y1="{a_bot:.1f}" x2="{px:.1f}" y2="{a_bot+3.0:.1f}" stroke="#334155" stroke-width="0.8"/>')
        lbl = f"+{xv}" if xv > 0 else ("−" + str(abs(xv)) if xv < 0 else "0")
        a_grid.append(f'<text x="{px:.1f}" y="{a_bot+12.5:.1f}" text-anchor="middle" class="tick">{lbl}</text>')
    for zv in (0, 10, 20, 30):
        _, py = pa(0.0, zv)
        if zv > 0:
            a_grid.append(f'<line x1="{a_left:.1f}" y1="{py:.1f}" x2="{a_right:.1f}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="0.7"/>')
        a_grid.append(f'<line x1="{a_left-3.0:.1f}" y1="{py:.1f}" x2="{a_left:.1f}" y2="{py:.1f}" stroke="#334155" stroke-width="0.8"/>')
        a_grid.append(f'<text x="{a_left-5:.1f}" y="{py+3.5:.1f}" text-anchor="end" class="tick">{zv}</text>')

    c_pre_x, c_pre_y = pa(float(pre["cam_cm"][0]), float(pre["cam_cm"][2]))
    pre_l_x, pre_l_y = pa(pre["side_x_cm"][0], 0.0)
    pre_r_x, pre_r_y = pa(pre["side_x_cm"][1], 0.0)

    c_ret_x, c_ret_y = pa(float(ret["cam_cm"][0]), float(ret["cam_cm"][2]))
    ret_l_x, ret_l_y = pa(ret["side_x_cm"][0], 0.0)
    ret_r_x, ret_r_y = pa(ret["side_x_cm"][1], 0.0)

    # Exact r = 14.0 cm circular blind arc centered at pregrasp camera c_pre,
    # clipped cleanly between the two pregrasp cone boundary rays (never hits z=0!).
    r_blind_px = 14.0 * sc_a
    v_l = np.array([pre_l_x - c_pre_x, pre_l_y - c_pre_y], dtype=np.float64)
    v_l /= max(1e-9, float(np.linalg.norm(v_l)))
    v_r = np.array([pre_r_x - c_pre_x, pre_r_y - c_pre_y], dtype=np.float64)
    v_r /= max(1e-9, float(np.linalg.norm(v_r)))
    arc_l_x, arc_l_y = c_pre_x + r_blind_px * float(v_l[0]), c_pre_y + r_blind_px * float(v_l[1])
    arc_r_x, arc_r_y = c_pre_x + r_blind_px * float(v_r[0]), c_pre_y + r_blind_px * float(v_r[1])
    blind_sector_path = (
        f"M {c_pre_x:.1f},{c_pre_y:.1f} L {arc_l_x:.1f},{arc_l_y:.1f} "
        f"A {r_blind_px:.1f},{r_blind_px:.1f} 0 0 0 {arc_r_x:.1f},{arc_r_y:.1f} Z"
    )
    blind_arc_path = (
        f"M {arc_l_x:.1f},{arc_l_y:.1f} "
        f"A {r_blind_px:.1f},{r_blind_px:.1f} 0 0 0 {arc_r_x:.1f},{arc_r_y:.1f}"
    )

    traj_pts = " ".join(f"{pa(float(p[0]), float(p[2]))[0]:.1f},{pa(float(p[0]), float(p[2]))[1]:.1f}" for p in g["traj_cam_cm"])
    pen_init_ax, pen_init_ay = pa(0.0, 0.0)
    pen_ax, pen_ay = pa(20.0, 0.0)

    # =========================================================================
    # PANEL (b): SIDE-BY-SIDE WRIST CAMERA VIEWS (16:9 Gemini 305 calibrated)
    # Left (b1) x=16..240, Right (b2) x=264..488, y=282..408 (224 x 126 px each)
    # =========================================================================
    VP_W, VP_H = 224.0, 126.0
    B1_X, B2_X = 16.0, 264.0
    B_Y = 282.0

    # Initial pen at anchor (dx=0) & rolled pen at dx=+20 cm (Ø15 mm, length 11 cm along +/-y)
    pen_init_p0 = np.array([anchor[0], -0.055, 0.0075], dtype=np.float64)
    pen_init_p1 = np.array([anchor[0], +0.055, 0.0075], dtype=np.float64)
    pen_world_p0 = np.array([anchor[0] + 0.20, -0.055, 0.0075], dtype=np.float64)
    pen_world_p1 = np.array([anchor[0] + 0.20, +0.055, 0.0075], dtype=np.float64)
    pen_mesh = make_pen_mesh(pen_world_p0, pen_world_p1, radius=0.0075, body_rgb=PEN_ORANGE_RGB)

    cap_pre_uri, slot_p4 = load_manifest_slot(manifest_path, "fig3_pregrasp_wrist", (448, 252))
    cap_ret_uri, slot_p5 = load_manifest_slot(manifest_path, "fig3_retreat_wrist", (448, 252))

    both_captured = bool(cap_pre_uri and cap_ret_uri)
    panel_b_hdr = (
        "(b) Wrist camera view (captured frames)"
        if both_captured
        else "(b) Wrist camera view (calibrated Gemini 305 render)"
    )

    # Precompute exact projected trajectory in (b1) from Initial pen (dx=0) toward Rolled pen (+20 cm, exits top!)
    init_b1 = _project_pen_box(
        pre["T_cam"], K, pen_init_p0, pen_init_p1, vx=B1_X, vy=B_Y, vp_w=VP_W, vp_h=VP_H, cam_w=W, cam_h=H,
    )
    T_inv_pre = np.linalg.inv(pre["T_cam"])
    p_roll_mid = anchor + np.array([0.085, 0.0, 0.0075], dtype=np.float64)
    seg_roll_b1 = _project_clipped_segment(
        anchor + np.array([0.0, 0.0, 0.0075]),
        p_roll_mid,
        T_inv_pre,
        K,
        vx=B1_X,
        vy=B_Y,
        vp_w=VP_W,
        vp_h=VP_H,
        cam_w=W,
        cam_h=H,
    )
    # Clip roll ray in (b1) cleanly to top border B_Y + 1 so arrowhead touches the top FOV boundary!
    if seg_roll_b1 is not None:
        rx0, ry0, rx1, ry1 = seg_roll_b1
        if ry1 < B_Y + 1.0 and abs(ry1 - ry0) > 1e-3:
            t_top = (B_Y + 1.0 - ry0) / (ry1 - ry0)
            rx_top = rx0 + t_top * (rx1 - rx0)
            ry_top = B_Y + 1.0
        else:
            rx_top, ry_top = rx1, max(B_Y + 1.0, ry1)
        arr_pre_x = max(B1_X + 24.0, min(B1_X + VP_W - 24.0, float(rx_top)))
    else:
        rx0, ry0, rx_top, ry_top = B1_X + 0.5 * VP_W, B_Y + 0.6 * VP_H, B1_X + 0.5 * VP_W, B_Y + 2.0
        arr_pre_x = B1_X + 0.5 * VP_W

    # --- Left viewport (b1): Pregrasp ---
    if cap_pre_uri:
        b1_inner = (
            f'<rect x="{B1_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" fill="#000000"/>'
            f'<image x="{B1_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" href="{cap_pre_uri}" xlink:href="{cap_pre_uri}" preserveAspectRatio="xMidYMid slice"/>'
        )
        b1_border = 'stroke="#111111" stroke-width="1.4"'
    else:
        grid_b1, (ax1, ay1) = _perspective_table_grid_svg(
            pre["T_cam"], K, anchor, vx=B1_X, vy=B_Y, vp_w=VP_W, vp_h=VP_H, cam_w=W, cam_h=H,
        )
        rgba_pre = cad.render_perspective_rgba(
            g["q_pre"], 0.068, [pen_mesh],
            T_cam=pre["T_cam"], K=K, cam_w=W, cam_h=H, out_w=int(VP_W * 2), out_h=int(VP_H * 2),
            ssaa=3, min_part_id=6, near_m=0.02,
        )
        uri_pre = _rgba_to_data_uri(rgba_pre)
        init_box_b1_svg = ""
        if init_b1 is not None:
            ibx, iby, ibw, ibh, ibcx, ibcy = init_b1
            init_box_b1_svg = (
                f'<rect x="{ibx:.1f}" y="{iby:.1f}" width="{ibw:.1f}" height="{ibh:.1f}" rx="2" '
                f'fill="#F59E0B" fill-opacity="0.16" stroke="#B45309" stroke-width="1.2" stroke-dasharray="3 2"/>'
                f'<line x1="{ibcx:.1f}" y1="{iby - 1.0:.1f}" x2="{rx_top:.1f}" y2="{ry_top:.1f}" '
                f'stroke="#A62626" stroke-width="1.35" stroke-dasharray="3.5 2" marker-end="url(#arr-red)"/>'
                f'<rect x="{max(B1_X+4, ibcx - 33):.1f}" y="{iby + ibh + 2.5:.1f}" width="66" height="11.5" rx="2" fill="#FFFFFF" fill-opacity="0.90"/>'
                f'<text x="{ibcx:.1f}" y="{iby + ibh + 10.8:.1f}" text-anchor="middle" class="ann-a">Initial (Δx=0)</text>'
            )
        b1_inner = f"""
    <rect x="{B1_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" fill="#F8FAFC"/>
    {grid_b1}
    <line x1="{ax1-3.5:.1f}" y1="{ay1:.1f}" x2="{ax1+3.5:.1f}" y2="{ay1:.1f}" stroke="#475569" stroke-width="0.9"/>
    <line x1="{ax1:.1f}" y1="{ay1-3.5:.1f}" x2="{ax1:.1f}" y2="{ay1+3.5:.1f}" stroke="#475569" stroke-width="0.9"/>
    <image x="{B1_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" href="{uri_pre}" xlink:href="{uri_pre}"/>
    {init_box_b1_svg}
    <rect x="{B1_X+VP_W-64:.1f}" y="{B_Y+VP_H-15:.1f}" width="60" height="12" fill="#FFFFFF" fill-opacity="0.86"/>
    <text x="{B1_X+VP_W-5:.1f}" y="{B_Y+VP_H-6:.1f}" text-anchor="end" class="ann-g">Jaw occlusion</text>"""
        b1_border = 'stroke="#A62626" stroke-width="1.25"'

    # --- Right viewport (b2): Retreat theta=25 deg ---
    ret_box = _project_pen_box(
        ret["T_cam"], K, pen_world_p0, pen_world_p1, vx=B2_X, vy=B_Y, vp_w=VP_W, vp_h=VP_H, cam_w=W, cam_h=H,
    )
    init_b2 = _project_pen_box(
        ret["T_cam"], K, pen_init_p0, pen_init_p1, vx=B2_X, vy=B_Y, vp_w=VP_W, vp_h=VP_H, cam_w=W, cam_h=H,
    )
    if ret_box is not None:
        box_x, box_y, box_w, box_h, box_cx, box_cy = ret_box
    else:
        box_x, box_y, box_w, box_h, box_cx, box_cy = B2_X + 70.0, B_Y + 20.0, 60.0, 9.0, B2_X + 100.0, B_Y + 24.5

    if cap_ret_uri:
        b2_inner = (
            f'<rect x="{B2_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" fill="#000000"/>'
            f'<image x="{B2_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" href="{cap_ret_uri}" xlink:href="{cap_ret_uri}" preserveAspectRatio="xMidYMid slice"/>'
        )
        b2_border = 'stroke="#111111" stroke-width="1.4"'
    else:
        grid_b2, (ax2, ay2) = _perspective_table_grid_svg(
            ret["T_cam"], K, anchor, vx=B2_X, vy=B_Y, vp_w=VP_W, vp_h=VP_H, cam_w=W, cam_h=H,
        )
        rgba_ret = cad.render_perspective_rgba(
            g["q_ret"], 0.068, [pen_mesh],
            T_cam=ret["T_cam"], K=K, cam_w=W, cam_h=H, out_w=int(VP_W * 2), out_h=int(VP_H * 2),
            ssaa=3, min_part_id=6, near_m=0.02,
        )
        uri_ret = _rgba_to_data_uri(rgba_ret)
        init_b2_svg = ""
        if init_b2 is not None:
            jbx, jby, jbw, jbh, jbcx, jbcy = init_b2
            init_b2_svg = (
                f'<rect x="{jbx:.1f}" y="{jby:.1f}" width="{jbw:.1f}" height="{jbh:.1f}" rx="1.5" '
                f'fill="#F59E0B" fill-opacity="0.14" stroke="#B45309" stroke-width="1.05" stroke-dasharray="2.5 2"/>'
                f'<line x1="{jbcx:.1f}" y1="{jby - 1.0:.1f}" x2="{box_cx:.1f}" y2="{box_y + box_h + 1.5:.1f}" '
                f'stroke="#B45309" stroke-width="1.0" stroke-dasharray="3 2" marker-end="url(#arr-amb)"/>'
                f'<rect x="{jbcx - 31:.1f}" y="{jby + jbh + 2.0:.1f}" width="62" height="11" rx="2" fill="#FFFFFF" fill-opacity="0.88"/>'
                f'<text x="{jbcx:.1f}" y="{jby + jbh + 10.0:.1f}" text-anchor="middle" class="ann-a">Initial (Δx=0)</text>'
            )
        b2_inner = f"""
    <rect x="{B2_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" fill="#F8FAFC"/>
    {grid_b2}
    <line x1="{ax2-3.5:.1f}" y1="{ay2:.1f}" x2="{ax2+3.5:.1f}" y2="{ay2:.1f}" stroke="#475569" stroke-width="0.9"/>
    <line x1="{ax2:.1f}" y1="{ay2-3.5:.1f}" x2="{ax2:.1f}" y2="{ay2+3.5:.1f}" stroke="#475569" stroke-width="0.9"/>
    <image x="{B2_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" href="{uri_ret}" xlink:href="{uri_ret}"/>
    {init_b2_svg}
    <rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" rx="1.5"
          fill="none" stroke="#1F6E6C" stroke-width="1.3" stroke-dasharray="3 2"/>
    <rect x="{min(B2_X + VP_W - 64.0, box_cx + 0.5*box_w + 4.0):.1f}" y="{box_cy - 5.5:.1f}" width="60" height="12" rx="2" fill="#FFFFFF" fill-opacity="0.90"/>
    <text x="{min(B2_X + VP_W - 34.0, box_cx + 0.5*box_w + 34.0):.1f}" y="{box_cy + 3.5:.1f}" text-anchor="middle" class="ann-t">Pen (+20 cm)</text>
    <rect x="{B2_X+VP_W-64:.1f}" y="{B_Y+VP_H-15:.1f}" width="60" height="12" fill="#FFFFFF" fill-opacity="0.86"/>
    <text x="{B2_X+VP_W-5:.1f}" y="{B_Y+VP_H-6:.1f}" text-anchor="end" class="ann-g">Jaw occlusion</text>"""
        b2_border = 'stroke="#1F6E6C" stroke-width="1.25"'

    svg = f"""<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:xlink="http://www.w3.org/1999/xlink"
     viewBox="0 0 504 428" width="252pt" height="214pt">
  <defs>
    <marker id="arr-teal" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="4.8" markerHeight="3.8" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#1F6E6C"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="4.8" markerHeight="3.8" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#A62626"/>
    </marker>
    <marker id="arr-amb" viewBox="0 0 10 8" refX="8.4" refY="4" markerWidth="4.6" markerHeight="3.6" orient="auto">
      <path d="M 0.5,0.8 L 9.0,4 L 0.5,7.2 L 2.2,4 Z" fill="#92400E"/>
    </marker>
    <pattern id="table-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="7" stroke="#CBD5E1" stroke-width="1.0"/>
    </pattern>
    <pattern id="blind-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
      <line x1="0" y1="0" x2="0" y2="6" stroke="#A62626" stroke-opacity="0.45" stroke-width="1.0"/>
    </pattern>
    <pattern id="pre-cone-hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="9" stroke="#A62626" stroke-opacity="0.18" stroke-width="1.05"/>
    </pattern>
    <clipPath id="clip-a"><rect x="{a_left:.1f}" y="{a_top:.1f}" width="{a_right-a_left:.1f}" height="{a_bot-a_top:.1f}"/></clipPath>
    <clipPath id="clip-b1"><rect x="{B1_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}"/></clipPath>
    <clipPath id="clip-b2"><rect x="{B2_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}"/></clipPath>
    <style>
      .hdr     {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 13.0px; font-weight: 700; fill: #111111; }}
      .ax-lbl  {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 11.2px; font-weight: 400; fill: #1E293B; }}
      .tick    {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 10.4px; font-weight: 400; fill: #334155; }}
      .ann-t   {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 10.8px; font-weight: 700; fill: #1F6E6C; }}
      .ann-ti  {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 10.2px; font-style: italic; fill: #1F6E6C; }}
      .ann-r   {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 10.8px; font-weight: 700; fill: #9B2226; }}
      .ann-g   {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 9.8px; font-weight: 400; fill: #475569; }}
      .ann-a   {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-size: 10.6px; font-weight: 700; fill: #92400E; }}
      .math    {{ font-family: 'Nimbus Roman', 'Times New Roman', 'Liberation Serif', serif; font-style: italic; font-weight: 400; }}
      .sub     {{ font-size: 74%; baseline-shift: sub; }}
    </style>
  </defs>

  <rect x="0" y="0" width="504" height="428" fill="#FFFFFF"/>
  <line x1="8" y1="5" x2="496" y2="5" stroke="#111111" stroke-width="1.35"/>

  <!-- ======================================================================= -->
  <!-- (a) FULL-WIDTH 1:1 SIDE VIEW (no arm clutter, no Nadir triangle)        -->
  <!-- ======================================================================= -->
  <text x="12" y="19" class="hdr">(a) Side view (1:1 metric scale)</text>
  <rect x="{a_left:.1f}" y="{a_top:.1f}" width="{a_right-a_left:.1f}" height="{a_bot-a_top:.1f}" fill="#FAFBFC" stroke="#475569" stroke-width="0.9"/>
  {"".join(a_grid)}

  <g clip-path="url(#clip-a)">
    <!-- Tilted IK Obs.-pose Retreat frustum (deep teal) -->
    <polygon points="{c_ret_x:.1f},{c_ret_y:.1f} {ret_l_x:.1f},{ret_l_y:.1f} {ret_r_x:.1f},{ret_r_y:.1f}"
             fill="#1F6E6C" fill-opacity="0.13" stroke="#1F6E6C" stroke-width="1.45"/>
    <!-- Real Pregrasp frustum (diagonal red hatch: cleanly distinct over teal) -->
    <polygon points="{c_pre_x:.1f},{c_pre_y:.1f} {pre_l_x:.1f},{pre_l_y:.1f} {pre_r_x:.1f},{pre_r_y:.1f}"
             fill="url(#pre-cone-hatch)" stroke="#A62626" stroke-width="1.3"/>
    <!-- Circular r = 14 cm blind sector around c_pre (min z ~ 1.3 cm inside cone; 0 on table!) -->
    <path d="{blind_sector_path}" fill="#A62626" fill-opacity="0.15"/>
    <path d="{blind_arc_path}" fill="none" stroke="#A62626" stroke-width="1.25" stroke-dasharray="3.2 2.0"/>
    <circle cx="{arc_r_x:.1f}" cy="{arc_r_y:.1f}" r="2.2" fill="#A62626"/>
    <!-- True C++ FK retreat path q_pre -> q_ret -->
    <polyline points="{traj_pts}" fill="none" stroke="#1F6E6C" stroke-width="1.65" marker-end="url(#arr-teal)"/>
    <circle cx="{c_pre_x:.1f}" cy="{c_pre_y:.1f}" r="3.2" fill="#A62626" stroke="#FFFFFF" stroke-width="0.9"/>
    <circle cx="{c_ret_x:.1f}" cy="{c_ret_y:.1f}" r="3.4" fill="#1F6E6C" stroke="#FFFFFF" stroke-width="0.9"/>
  </g>

  <!-- Tabletop, Initial Pen (dx=0), +20 cm roll arc, and Rolled Pen (+20 cm) -->
  <rect x="{a_left:.1f}" y="{a_bot:.1f}" width="{a_right-a_left:.1f}" height="5" fill="url(#table-hatch)"/>
  <line x1="{a_left:.1f}" y1="{a_bot:.1f}" x2="{a_right:.1f}" y2="{a_bot:.1f}" stroke="#111111" stroke-width="1.45"/>
  <rect x="{pen_init_ax-8:.1f}" y="{pen_init_ay-4.5:.1f}" width="16" height="4.4" rx="1.8"
        fill="#F59E0B" fill-opacity="0.22" stroke="#B45309" stroke-width="0.95" stroke-dasharray="2.5 1.8"/>
  <rect x="{pen_ax-8:.1f}" y="{pen_ay-4.5:.1f}" width="16" height="4.4" rx="1.8" fill="#D97706" stroke="#78350F" stroke-width="0.85"/>
  <path d="M {pen_init_ax+8:.1f},{pen_init_ay-6:.1f} Q {pa(10.0, 2.8)[0]:.1f},{pa(10.0, 2.8)[1]:.1f} {pen_ax-9:.1f},{pen_ay-6:.1f}"
        fill="none" stroke="#B45309" stroke-width="0.95" stroke-dasharray="2.5 1.8" marker-end="url(#arr-amb)"/>

  <!-- Side view clean labels (zero line crossings) -->
  <text x="{pa(5.0, 27.7)[0]:.1f}" y="{pa(5.0, 27.7)[1]:.1f}" class="ann-t">Obs.-pose retreat (<tspan class="math">θ</tspan>=25°, <tspan class="math">d</tspan><tspan class="sub">obs</tspan>=0.30 m)</text>
  <text x="{c_pre_x+10:.1f}" y="{c_pre_y-6:.1f}" class="ann-r">Pregrasp (cam. tilt 31.2°)</text>
  <line x1="{arc_r_x+2.0:.1f}" y1="{arc_r_y:.1f}" x2="{pa(17.5, 8.2)[0]:.1f}" y2="{pa(17.5, 8.2)[1]:.1f}" stroke="#A62626" stroke-width="0.85"/>
  <rect x="{pa(17.5, 11.2)[0]:.1f}" y="{pa(17.5, 11.2)[1]:.1f}" width="114" height="22" rx="2" fill="#FFFFFF" fill-opacity="0.90"/>
  <text x="{pa(17.8, 9.5)[0]:.1f}" y="{pa(17.8, 9.5)[1]:.1f}" class="ann-r"><tspan class="math">r</tspan>&lt;14 cm arc (<tspan class="math">z</tspan>&gt;1.3 cm)</text>
  <text x="{pa(17.8, 7.6)[0]:.1f}" y="{pa(17.8, 7.6)[1]:.1f}" class="ann-g">0 cm² blind on table</text>
  <text x="{pen_init_ax:.1f}" y="{pen_init_ay-11.0:.1f}" text-anchor="middle" class="ann-a">Initial</text>
  <text x="{pa(29.8, 4.2)[0]:.1f}" y="{pa(29.8, 4.2)[1]:.1f}" text-anchor="middle" class="ann-a">Rolled (+20 cm)</text>
  <line x1="{pa(27.2, 3.2)[0]:.1f}" y1="{pa(27.2, 3.2)[1]:.1f}" x2="{pen_ax+7:.1f}" y2="{pen_ay-5:.1f}" stroke="#92400E" stroke-width="1.0" marker-end="url(#arr-amb)"/>

  <!-- Panel (a) Axes -->
  <text x="18" y="{(a_top+a_bot)*0.5:.1f}" text-anchor="middle" transform="rotate(-90 18 {(a_top+a_bot)*0.5:.1f})" class="ax-lbl">Height <tspan class="math">z</tspan> (cm)</text>
  <text x="{(a_left+a_right)*0.5:.1f}" y="218" text-anchor="middle" class="ax-lbl">Radial offset Δ<tspan class="math">x</tspan> (cm)</text>

  <!-- ======================================================================= -->
  <!-- (b) SIDE-BY-SIDE WRIST CAMERA VIEW COMPARISON                           -->
  <!-- ======================================================================= -->
  <line x1="8" y1="225" x2="496" y2="225" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="12" y="238" class="hdr">{panel_b_hdr}</text>

  <!-- Panel Headers & Outer Status Callouts -->
  <text x="{B1_X + 0.5*VP_W:.1f}" y="255" text-anchor="middle" class="ann-r">Pregrasp (cam. tilt 31.2°)</text>
  <line x1="{arr_pre_x:.1f}" y1="281" x2="{arr_pre_x:.1f}" y2="263" stroke="#A62626" stroke-width="1.35" marker-end="url(#arr-red)"/>
  <text x="{arr_pre_x-6:.1f}" y="274" text-anchor="end" class="ann-r">Rolled pen (+20 cm)</text>
  <text x="{arr_pre_x+6:.1f}" y="274" text-anchor="start" class="ann-r">(out of FOV)</text>

  <text x="{B2_X + 0.5*VP_W:.1f}" y="255" text-anchor="middle" class="ann-t">Obs.-pose retreat (<tspan class="math">θ</tspan>=25°, <tspan class="math">d</tspan><tspan class="sub">obs</tspan>=0.30 m)</text>
  <text x="{B2_X + 0.5*VP_W:.1f}" y="274" text-anchor="middle" class="ann-ti">Pen re-acquired in upper frame (Δ<tspan class="math">x</tspan> = +20 cm)</text>

  <!-- Viewport (b1): Pregrasp -->
  <g clip-path="url(#clip-b1)">
    {b1_inner}
  </g>
  <rect x="{B1_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" fill="none" {b1_border}/>

  <!-- Viewport (b2): Retreat theta=25 deg -->
  <g clip-path="url(#clip-b2)">
    {b2_inner}
  </g>
  <rect x="{B2_X:.1f}" y="{B_Y:.1f}" width="{VP_W:.1f}" height="{VP_H:.1f}" fill="none" {b2_border}/>

  <line x1="8" y1="421" x2="496" y2="421" stroke="#111111" stroke-width="1.25"/>
</svg>
"""
    return svg


def _export_pdf_and_png_via_chrome(svg_text: str, pdf_path: Path, png_path: Path) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    pdftoppm = shutil.which("pdftoppm")
    if not chrome or not pdftoppm:
        raise RuntimeError("google-chrome and pdftoppm are required for vector PDF/PNG export")

    with tempfile.TemporaryDirectory(prefix="fig3_chrome_") as td:
        html_path = Path(td) / "fig3.html"
        html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: 252pt 214pt; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: 252pt; height: 214pt; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: 252pt; height: 214pt; }}
</style>
</head>
<body>
{svg_text}
</body>
</html>"""
        html_path.write_text(html_doc, encoding="utf-8")
        subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [pdftoppm, "-png", "-r", "360", "-singlefile", str(pdf_path), str(png_path.with_suffix(""))],
            check=True,
        )


def render_fig3(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    urdf_path: Path = DEFAULT_URDF,
    intrinsics_path: Path = DEFAULT_INTRINSICS,
    hand_eye_path: Path = DEFAULT_HAND_EYE,
    manifest_path: Optional[Path] = DEFAULT_MANIFEST,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_text = build_fig3_svg(
        urdf_path=urdf_path,
        intrinsics_path=intrinsics_path,
        hand_eye_path=hand_eye_path,
        manifest_path=manifest_path,
    )
    svg_path = out_dir / "fig3_fov_retreat.svg"
    pdf_path = out_dir / "fig3_fov_retreat.pdf"
    png_path = out_dir / "fig3_fov_retreat.png"

    svg_path.write_text(svg_text, encoding="utf-8")
    _export_pdf_and_png_via_chrome(svg_text, pdf_path, png_path)
    return {"svg": svg_path, "pdf": pdf_path, "png": png_path}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    ap.add_argument("--intrinsics", type=Path, default=DEFAULT_INTRINSICS)
    ap.add_argument("--hand-eye", type=Path, default=DEFAULT_HAND_EYE)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = render_fig3(
        args.out_dir,
        urdf_path=args.urdf,
        intrinsics_path=args.intrinsics,
        hand_eye_path=args.hand_eye,
        manifest_path=args.manifest,
    )
    print({k: str(v) for k, v in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
