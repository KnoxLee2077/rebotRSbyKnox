#!/usr/bin/env python3
"""Render publication-grade single-column Figure 4 (fig4_experiments, 252x182 pt).

Features:
  - Fisheye-undistorted, planar ortho-rectified metric top-down view
    (x_B in [0.190, 0.510] m upward, y_B in [+0.240, -0.400] m left-to-right,
    exact isotropic 7.25 px/cm scale) with explicit base-frame x_B / y_B ticks;
  - Left-to-right, near-to-far 3x3 Task-1 workspace grid (#1..#9, 10 cm center
    spacing, 20x20 cm span) with #5 interior interp. & #9 far-corner extrap.;
  - Scaled Ø84/Ø90 mm holder footprint on #7 + ghost Ø90 mm on #8 (10 mm gap);
  - Separated Pen pickup zone (x_B = 0.25-0.45 m, y_B = -0.35..-0.20 m),
    "toward base" arrow, and universal horizontal 10 cm scale bar;
  - Compact (~22%) bottom row: (b) Wrist camera & gripper (P7a) and (c) Constant
    Ø20 mm peg inside equal-housing bores with ×6 exaggerated clearance gaps
    (6.0 / 3.0* / 1.5 / 0.8 mm).

Strictly control-env safe (never imports torch, lerobot, or transformers).
"""
from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_OUT_DIR = REPO_ROOT / "papers" / "vla_pick_insert" / "manuscript" / "figs"
DEFAULT_MANIFEST = DEFAULT_OUT_DIR / "frames_manifest.json"
DEFAULT_INSTA360_INTRINSICS = (
    REPO_ROOT / "reference" / "reBot-DevArm-Grasp" / "config" / "calibration" / "insta360" / "intrinsics.npz"
)
DEFAULT_INSTA360_EXTRINSICS = (
    REPO_ROOT / "reference" / "reBot-DevArm-Grasp" / "config" / "calibration" / "insta360" / "bridge_extrinsics.npz"
)

from papers.vla_pick_insert.configs.loader import load_paper_config  # noqa: E402
from papers.vla_pick_insert.eval.render_fig1_motivation import (  # noqa: E402
    PENDING_HATCH_PATTERN_SVG,
    _rgba_to_data_uri,
    load_manifest_slot,
)

SVG_W = 504
SVG_H = 364
PT_W = 252
PT_H = 182

TEAL = "#1F6E6C"
TEAL_LIGHT = "#E6F4F3"
RED = "#A62626"
CHARCOAL = "#1E293B"
SLATE = "#64748B"
BORDER = "#CBD5E1"
BG_LIGHT = "#F8FAFC"
FONT_SERIF = '"Nimbus Roman", "Times New Roman", Times, serif'

# Exact 2.00 : 1 metric ROI on tabletop z = table_z_m (x_B upward, y_B left-to-right: det=+1)
ROI_X_MIN = 0.190
ROI_X_MAX = 0.510     # delta_x = 0.320 m
ROI_Y_LEFT = 0.240    # +y_B left
ROI_Y_RIGHT = -0.400  # -y_B right -> delta_y = 0.640 m

PAN_A = (36.0, 18.0, 456.0, 228.0)  # exact 2.00:1 -> 712.5 svg-px/m isotropic!
PAN_B = (6.0, 286.0, 226.0, 68.0)
PAN_C_IMG = (240.0, 286.0, 258.0, 52.0)
PAN_C_LAB = (240.0, 338.0, 258.0, 20.0)


def _metric_to_panel_a(x_m: float, y_m: float) -> tuple[float, float]:
    ax, ay, aw, ah = PAN_A
    u_frac = (ROI_Y_LEFT - float(y_m)) / (ROI_Y_LEFT - ROI_Y_RIGHT)
    v_frac = (ROI_X_MAX - float(x_m)) / (ROI_X_MAX - ROI_X_MIN)
    return ax + u_frac * aw, ay + v_frac * ah


def _px_per_m_panel_a() -> float:
    return PAN_A[2] / (ROI_Y_LEFT - ROI_Y_RIGHT)


def ortho_rectify_global_frame(
    img_bgr: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    T_global2base: np.ndarray,
    *,
    x_range: tuple[float, float] = (ROI_X_MIN, ROI_X_MAX),
    y_left_right: tuple[float, float] = (ROI_Y_LEFT, ROI_Y_RIGHT),
    table_z_m: float = 0.0,
    out_w: int = 924,
    out_h: int = 462,
) -> np.ndarray:
    """Project metric tabletop grid onto calibrated Insta360 fisheye and remap to RGBA."""
    K64 = np.ascontiguousarray(K, dtype=np.float64).reshape(3, 3)
    D64 = np.ascontiguousarray(D, dtype=np.float64).reshape(4, 1)
    T_g2b = np.ascontiguousarray(T_global2base, dtype=np.float64).reshape(4, 4)
    T_b2g = np.linalg.inv(T_g2b)
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(T_b2g[:3, :3], dtype=np.float64))
    rvec = np.ascontiguousarray(rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.ascontiguousarray(T_b2g[:3, 3], dtype=np.float64).reshape(3, 1)

    xs = np.linspace(float(x_range[1]), float(x_range[0]), int(out_h), dtype=np.float64)
    ys = np.linspace(float(y_left_right[0]), float(y_left_right[1]), int(out_w), dtype=np.float64)
    yy, xx = np.meshgrid(ys, xs)
    zz = np.full_like(xx, float(table_z_m), dtype=np.float64)
    pts_base = np.ascontiguousarray(np.stack([xx, yy, zz], axis=-1).reshape(-1, 1, 3), dtype=np.float64)

    uv, _ = cv2.fisheye.projectPoints(pts_base, rvec, tvec, K64, D64)
    uv = uv.reshape(int(out_h), int(out_w), 2)
    map_x = np.ascontiguousarray(uv[:, :, 0], dtype=np.float32)
    map_y = np.ascontiguousarray(uv[:, :, 1], dtype=np.float32)

    rect_bgr = cv2.remap(
        img_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(248, 250, 252),
    )
    return cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGBA)


def _fit_cover_rgba(img_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    ih, iw = img_bgr.shape[:2]
    scale = max(float(target_w) / float(iw), float(target_h) / float(ih))
    nw, nh = max(target_w, int(round(iw * scale))), max(target_h, int(round(ih * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0 = max(0, (nw - target_w) // 2)
    y0 = max(0, (nh - target_h) // 2)
    return cv2.cvtColor(resized[y0 : y0 + target_h, x0 : x0 + target_w], cv2.COLOR_BGR2RGBA)


def _resolve_slot_image_path(manifest_path: Optional[Path], raw_path: Optional[str]) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(str(raw_path))
    if not p.is_absolute():
        if manifest_path is not None:
            cand = Path(manifest_path).parent / p
            if cand.exists():
                return cand
        p = REPO_ROOT / p
    return p if p.exists() else None


def _load_rectified_p6_uri(manifest_path: Optional[Path], slot: dict[str, Any]) -> Optional[str]:
    img_path = _resolve_slot_image_path(manifest_path, slot.get("path"))
    if img_path is None:
        return None
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    intr_path = DEFAULT_INSTA360_INTRINSICS
    ext_val = slot.get("extrinsics_path")
    ext_path = Path(str(ext_val)) if ext_val else DEFAULT_INSTA360_EXTRINSICS
    if not ext_path.is_absolute():
        cand = Path(manifest_path).parent / ext_path if manifest_path is not None else ext_path
        ext_path = cand if cand.exists() else (REPO_ROOT / ext_path)
    table_z_m = float(slot.get("table_z_m", 0.0))
    if intr_path.exists() and ext_path.exists():
        intr = np.load(str(intr_path))
        ext = np.load(str(ext_path))
        rgba = ortho_rectify_global_frame(
            bgr, intr["K"], intr["D"], ext["T_global2base"],
            table_z_m=table_z_m, out_w=924, out_h=462,
        )
    else:
        rgba = _fit_cover_rgba(bgr, 924, 462)
    return _rgba_to_data_uri(rgba)


def _pill(x: float, y: float, w: float, h: float, text: str, *, align: str = "start", font_size: float = 8.9) -> str:
    tx = x + 5.5 if align == "start" else x + w / 2.0
    anchor = "start" if align == "start" else "middle"
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2.5" '
        f'fill="#FFFFFF" fill-opacity="0.90" stroke="{BORDER}" stroke-width="0.85"/>'
        f'<text x="{tx:.1f}" y="{y + h * 0.70:.1f}" text-anchor="{anchor}" '
        f'font-family=\'{FONT_SERIF}\' font-size="{font_size:.1f}" font-weight="600" fill="{CHARCOAL}">{escape(text)}</text>'
    )


def build_fig4_svg(*, manifest_path: Optional[Path] = DEFAULT_MANIFEST) -> str:
    cfg = load_paper_config("task1_pen_grid.yaml")["task"]
    grid = cfg["workspace_grid"]
    cells: dict[str, list[float]] = grid["cells"]
    interp_set = set(grid.get("interp_cells", ["C5"]))
    extrap_set = set(grid.get("extrap_cells", ["C9"]))
    pickup_x = grid.get("pickup_zone_m", {}).get("x_range", [0.25, 0.45])
    pickup_y = grid.get("pickup_zone_m", {}).get("y_range", [-0.35, -0.20])
    container = cfg["container"]
    r_inner_m = float(container["inner_diameter_m"]) / 2.0
    r_outer_m = float(container["outer_diameter_m"]) / 2.0

    _, p6_slot = load_manifest_slot(manifest_path, "fig4_global_topdown", (924, 462))
    p6_uri = _load_rectified_p6_uri(manifest_path, p6_slot)
    p7a_uri, _ = load_manifest_slot(manifest_path, "fig4_wrist_closeup", (452, 136))
    p7b_uri, _ = load_manifest_slot(manifest_path, "fig4_chamfer_rings", (516, 104))

    ppm = _px_per_m_panel_a()
    ax, ay, aw, ah = PAN_A

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{PT_W}pt" height="{PT_H}pt" viewBox="0 0 {SVG_W} {SVG_H}">',
        "<defs>",
        PENDING_HATCH_PATTERN_SVG,
        f'<clipPath id="clip-a"><rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="2.5"/></clipPath>',
        f'<clipPath id="clip-b"><rect x="{PAN_B[0]}" y="{PAN_B[1]}" width="{PAN_B[2]}" height="{PAN_B[3]}" rx="2.5"/></clipPath>',
        f'<clipPath id="clip-c"><rect x="{PAN_C_IMG[0]}" y="{PAN_C_IMG[1]}" width="{PAN_C_IMG[2]}" height="{PAN_C_IMG[3]}" rx="2.5"/></clipPath>',
        '<marker id="arrow-charcoal" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto">'
        f'<path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="{CHARCOAL}"/></marker>',
        "</defs>",
        f'<rect width="{SVG_W}" height="{SVG_H}" fill="#FFFFFF"/>',
    ]

    # --- Header (a) ---
    parts.append(
        f'<text x="36" y="13.5" font-family=\'{FONT_SERIF}\' font-size="13.2" font-weight="700" fill="{CHARCOAL}">'
        '(a) Metric top-down workspace grid (10 cm centers, base frame)</text>'
    )

    # --- Panel (a) Interior ---
    parts.append('<g clip-path="url(#clip-a)">')
    if p6_uri is not None:
        parts.append(f'<image href="{p6_uri}" x="{ax}" y="{ay}" width="{aw}" height="{ah}" preserveAspectRatio="none"/>')
    else:
        parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="{BG_LIGHT}"/>')
        parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" fill="url(#pending-hatch)" fill-opacity="0.50"/>')

    # Faint metric grid lines aligned to ticks (every 0.10 m)
    for xm in (0.20, 0.25, 0.35, 0.45, 0.50):
        _, ty = _metric_to_panel_a(xm, ROI_Y_LEFT)
        parts.append(f'<line x1="{ax}" y1="{ty:.1f}" x2="{ax + aw:.1f}" y2="{ty:.1f}" stroke="#CBD5E1" stroke-width="0.6" stroke-opacity="0.55"/>')
    for ym in (0.20, 0.10, 0.00, -0.10, -0.20, -0.30):
        tx, _ = _metric_to_panel_a(ROI_X_MIN, ym)
        parts.append(f'<line x1="{tx:.1f}" y1="{ay}" x2="{tx:.1f}" y2="{ay + ah:.1f}" stroke="#CBD5E1" stroke-width="0.6" stroke-opacity="0.55"/>')

    # --- 3x3 Workspace Center Lattice (x_B in [0.25, 0.45], y_B in [+0.10, -0.10]) ---
    gx_l, gy_t = _metric_to_panel_a(0.45, 0.10)
    gx_r, gy_b = _metric_to_panel_a(0.25, -0.10)
    parts.append(
        f'<rect x="{gx_l:.1f}" y="{gy_t:.1f}" width="{gx_r - gx_l:.1f}" height="{gy_b - gy_t:.1f}" '
        f'fill="{TEAL_LIGHT}" fill-opacity="{0.14 if p6_uri else 0.30}" stroke="{TEAL}" stroke-width="1.15" stroke-dasharray="4,3"/>'
    )
    for xm in (0.25, 0.35, 0.45):
        x0, y0 = _metric_to_panel_a(xm, 0.10)
        x1, y1 = _metric_to_panel_a(xm, -0.10)
        parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{TEAL}" stroke-width="0.8" stroke-opacity="0.45" stroke-dasharray="2,2"/>')
    for ym in (0.10, 0.00, -0.10):
        x0, y0 = _metric_to_panel_a(0.25, ym)
        x1, y1 = _metric_to_panel_a(0.45, ym)
        parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{TEAL}" stroke-width="0.8" stroke-opacity="0.45" stroke-dasharray="2,2"/>')

    # --- Scaled Ø84/Ø90 mm pen holder on #7 (0.45, +0.10) + ghost Ø90 mm on #8 (0.45, 0.00) ---
    cx7, cy7 = _metric_to_panel_a(float(cells["C7"][0]), float(cells["C7"][1]))
    cx8, cy8 = _metric_to_panel_a(float(cells["C8"][0]), float(cells["C8"][1]))
    r_out_px = r_outer_m * ppm
    r_in_px = r_inner_m * ppm
    parts.append(
        f'<circle cx="{cx8:.1f}" cy="{cy8:.1f}" r="{r_out_px:.1f}" '
        f'fill="none" stroke="{SLATE}" stroke-width="1.0" stroke-dasharray="3,2.5" stroke-opacity="0.85"/>'
    )
    parts.append(
        f'<circle cx="{cx7:.1f}" cy="{cy7:.1f}" r="{r_out_px:.1f}" '
        f'fill="{CHARCOAL}" fill-opacity="0.10" stroke="{CHARCOAL}" stroke-width="1.45"/>'
    )
    parts.append(
        f'<circle cx="{cx7:.1f}" cy="{cy7:.1f}" r="{r_in_px:.1f}" '
        f'fill="#FFFFFF" fill-opacity="0.35" stroke="{CHARCOAL}" stroke-width="0.85" stroke-dasharray="2,2"/>'
    )
    # 10 mm gap callout cleanly below #7-#8 gap (open white space)
    x_gap_l = cx7 + r_out_px
    x_gap_r = cx8 - r_out_px
    y_gap_line = cy7 + r_out_px + 6.5
    parts.append(
        f'<line x1="{x_gap_l:.1f}" y1="{cy7 + r_out_px * 0.35:.1f}" x2="{x_gap_l:.1f}" y2="{y_gap_line + 2.5:.1f}" stroke="{CHARCOAL}" stroke-width="0.8"/>'
        f'<line x1="{x_gap_r:.1f}" y1="{cy8 + r_out_px * 0.35:.1f}" x2="{x_gap_r:.1f}" y2="{y_gap_line + 2.5:.1f}" stroke="{CHARCOAL}" stroke-width="0.8"/>'
        f'<line x1="{x_gap_l - 6:.1f}" y1="{y_gap_line:.1f}" x2="{x_gap_r + 6:.1f}" y2="{y_gap_line:.1f}" stroke="{CHARCOAL}" stroke-width="0.9"/>'
        f'<rect x="{(x_gap_l + x_gap_r) / 2.0 - 23:.1f}" y="{y_gap_line + 2.5:.1f}" width="46" height="11.5" rx="2" fill="#FFFFFF" fill-opacity="0.90"/>'
        f'<text x="{(x_gap_l + x_gap_r) / 2.0:.1f}" y="{y_gap_line + 11.0:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.0" font-weight="600" fill="{CHARCOAL}">10 mm gap</text>'
    )
    # Ø84 / Ø90 mm callout cleanly in open upper-left corner left of #7!
    parts.append(
        f'<line x1="{cx7 - r_out_px * 0.72:.1f}" y1="{cy7 - r_out_px * 0.68:.1f}" '
        f'x2="{ax + 68:.1f}" y2="{ay + 20:.1f}" stroke="{CHARCOAL}" stroke-width="0.85"/>'
        f'<rect x="{ax + 5:.1f}" y="{ay + 6:.1f}" width="66" height="14" rx="2" fill="#FFFFFF" fill-opacity="0.90"/>'
        f'<text x="{ax + 38:.1f}" y="{ay + 16:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.2" font-weight="600" fill="{CHARCOAL}">Ø84 / Ø90 mm</text>'
    )

    # --- Uniform Circular Cell Badges #1..#9 (left-to-right, near-to-far) ---
    for idx in range(1, 10):
        cid = f"C{idx}"
        xm, ym = float(cells[cid][0]), float(cells[cid][1])
        sx, sy = _metric_to_panel_a(xm, ym)
        if cid in interp_set or cid in extrap_set:
            parts.append(
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="13.5" fill="none" stroke="{RED}" stroke-width="1.15" stroke-dasharray="3,2"/>'
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="9.8" fill="{RED}" stroke="#FFFFFF" stroke-width="1.25"/>'
                f'<text x="{sx:.1f}" y="{sy + 3.5:.1f}" text-anchor="middle" '
                f'font-family=\'{FONT_SERIF}\' font-size="10.8" font-weight="700" fill="#FFFFFF">{idx}</text>'
            )
        else:
            parts.append(
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="9.6" fill="#FFFFFF" stroke="{TEAL}" stroke-width="1.55"/>'
                f'<text x="{sx:.1f}" y="{sy + 3.5:.1f}" text-anchor="middle" '
                f'font-family=\'{FONT_SERIF}\' font-size="10.8" font-weight="700" fill="{TEAL}">{idx}</text>'
            )

    c5x, c5y = _metric_to_panel_a(float(cells["C5"][0]), float(cells["C5"][1]))
    parts.append(
        f'<rect x="{c5x - 19:.1f}" y="{c5y + 15.5:.1f}" width="38" height="12" rx="2" fill="#FFFFFF" fill-opacity="0.90" stroke="{RED}" stroke-width="0.7"/>'
        f'<text x="{c5x:.1f}" y="{c5y + 24.3:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.2" font-weight="700" fill="{RED}">interp.</text>'
    )
    c9x, c9y = _metric_to_panel_a(float(cells["C9"][0]), float(cells["C9"][1]))
    parts.append(
        f'<rect x="{c9x + 15.5:.1f}" y="{c9y - 6.5:.1f}" width="40" height="13" rx="2" fill="#FFFFFF" fill-opacity="0.90" stroke="{RED}" stroke-width="0.7"/>'
        f'<text x="{c9x + 35.5:.1f}" y="{c9y + 2.8:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.2" font-weight="700" fill="{RED}">extrap.</text>'
    )

    # --- Pen Pickup Zone (x_B in [0.25, 0.45], y_B in [-0.35, -0.20]) ---
    px_l, py_t = _metric_to_panel_a(float(pickup_x[1]), float(pickup_y[1]))
    px_r, py_b = _metric_to_panel_a(float(pickup_x[0]), float(pickup_y[0]))
    pw, ph = px_r - px_l, py_b - py_t
    parts.append(
        f'<rect x="{px_l:.1f}" y="{py_t:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.5" '
        f'fill="#FFFFFF" fill-opacity="{0.35 if p6_uri else 0.74}" stroke="{TEAL}" stroke-width="1.25" stroke-dasharray="4,2.5"/>'
    )
    pcx, pcy = px_l + pw / 2.0, py_t + ph / 2.0
    parts.append(
        f'<text x="{pcx:.1f}" y="{pcy - 10:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="10.8" font-weight="700" fill="{CHARCOAL}">Pen pickup zone</text>'
        f'<text x="{pcx:.1f}" y="{pcy + 3.5:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.3" font-style="italic" fill="{SLATE}">x<tspan baseline-shift="sub" font-size="72%">B</tspan> = 0.25–0.45 m</text>'
        f'<text x="{pcx:.1f}" y="{pcy + 16.0:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.3" font-style="italic" fill="{SLATE}">y<tspan baseline-shift="sub" font-size="72%">B</tspan> = −0.35..−0.20 m</text>'
    )

    # --- "toward base" direction arrow in clean left-middle margin ---
    bx0, by0 = _metric_to_panel_a(0.350, 0.212)
    bx1, by1 = _metric_to_panel_a(0.255, 0.212)
    parts.append(
        f'<line x1="{bx0:.1f}" y1="{by0:.1f}" x2="{bx1:.1f}" y2="{by1:.1f}" '
        f'stroke="{CHARCOAL}" stroke-width="1.5" marker-end="url(#arrow-charcoal)"/>'
        f'<text x="{bx0 + 6:.1f}" y="{(by0 + by1) / 2.0 - 2:.1f}" text-anchor="start" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.5" font-weight="600" fill="{CHARCOAL}">toward</text>'
        f'<text x="{bx0 + 6:.1f}" y="{(by0 + by1) / 2.0 + 9:.1f}" text-anchor="start" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.5" font-weight="600" fill="{CHARCOAL}">base (0,0)</text>'
    )

    # --- Legend chips (top-right above Pen pickup zone, completely open!) ---
    lx_top = ax + aw - 108.0
    parts.append(
        f'<rect x="{lx_top:.1f}" y="{ay + 5.0:.1f}" width="102" height="29" rx="2.5" fill="#FFFFFF" fill-opacity="0.90" stroke="{BORDER}" stroke-width="0.8"/>'
        f'<circle cx="{lx_top + 9.5:.1f}" cy="{ay + 14.0:.1f}" r="4.2" fill="#FFFFFF" stroke="{TEAL}" stroke-width="1.3"/>'
        f'<text x="{lx_top + 17.0:.1f}" y="{ay + 17.0:.1f}" font-family=\'{FONT_SERIF}\' font-size="8.8" fill="{CHARCOAL}">Seen cells (×7)</text>'
        f'<circle cx="{lx_top + 9.5:.1f}" cy="{ay + 26.5:.1f}" r="4.2" fill="{RED}"/>'
        f'<text x="{lx_top + 17.0:.1f}" y="{ay + 29.5:.1f}" font-family=\'{FONT_SERIF}\' font-size="8.8" fill="{CHARCOAL}">Held-out (#5, #9)</text>'
    )

    # --- Universal Horizontal 10 cm Scale Bar (bottom-right) ---
    scale_px = 0.10 * ppm
    sb_x1 = ax + aw - 12.0
    sb_x0 = sb_x1 - scale_px
    sb_y = ay + ah - 13.0
    parts.append(
        f'<rect x="{sb_x0 - 7:.1f}" y="{sb_y - 15:.1f}" width="{scale_px + 14:.1f}" height="22" rx="2" '
        f'fill="#FFFFFF" fill-opacity="0.90" stroke="{BORDER}" stroke-width="0.7"/>'
        f'<line x1="{sb_x0:.1f}" y1="{sb_y:.1f}" x2="{sb_x1:.1f}" y2="{sb_y:.1f}" stroke="{CHARCOAL}" stroke-width="1.7"/>'
        f'<line x1="{sb_x0:.1f}" y1="{sb_y - 3.2:.1f}" x2="{sb_x0:.1f}" y2="{sb_y + 3.2:.1f}" stroke="{CHARCOAL}" stroke-width="1.5"/>'
        f'<line x1="{sb_x1:.1f}" y1="{sb_y - 3.2:.1f}" x2="{sb_x1:.1f}" y2="{sb_y + 3.2:.1f}" stroke="{CHARCOAL}" stroke-width="1.5"/>'
        f'<text x="{(sb_x0 + sb_x1) / 2.0:.1f}" y="{sb_y - 5.0:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.5" font-weight="700" fill="{CHARCOAL}">10 cm (true scale)</text>'
    )

    p6_text = (
        str(p6_slot.get("title", "P6 · ortho-rectified Insta360 (pending)"))
        if p6_slot and p6_uri is None
        else "P6 · ortho-rectified Insta360"
    )
    parts.append(_pill(ax + 6.0, ay + ah - 22.0, 166.0, 16.5, p6_text, font_size=8.6))
    parts.append("</g>")
    parts.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="2.5" fill="none" stroke="{CHARCOAL}" stroke-width="0.9"/>')

    # --- Explicit Metric Base-Frame Coordinate Axes around Panel (a) ---
    for xm in (0.20, 0.25, 0.35, 0.45, 0.50):
        _, ty = _metric_to_panel_a(xm, ROI_Y_LEFT)
        parts.append(
            f'<line x1="{ax - 3.0:.1f}" y1="{ty:.1f}" x2="{ax:.1f}" y2="{ty:.1f}" stroke="{CHARCOAL}" stroke-width="0.8"/>'
            f'<text x="{ax - 4.5:.1f}" y="{ty + 3.0:.1f}" text-anchor="end" '
            f'font-family=\'{FONT_SERIF}\' font-size="8.6" fill="{CHARCOAL}">{xm:.2f}</text>'
        )
    parts.append(
        f'<text x="10.5" y="{ay + ah / 2.0:.1f}" text-anchor="middle" transform="rotate(-90 10.5 {ay + ah / 2.0:.1f})" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.5" font-style="italic" fill="{CHARCOAL}">x<tspan baseline-shift="sub" font-size="70%">B</tspan> (m)</text>'
    )
    for ym in (0.20, 0.10, 0.00, -0.10, -0.20, -0.30, -0.40):
        tx, _ = _metric_to_panel_a(ROI_X_MIN, ym)
        lbl = f"+{ym:.2f}" if ym > 1e-4 else ("0.00" if abs(ym) < 1e-4 else f"−{abs(ym):.2f}")
        parts.append(
            f'<line x1="{tx:.1f}" y1="{ay + ah:.1f}" x2="{tx:.1f}" y2="{ay + ah + 3.0:.1f}" stroke="{CHARCOAL}" stroke-width="0.8"/>'
            f'<text x="{tx:.1f}" y="{ay + ah + 11.5:.1f}" text-anchor="middle" '
            f'font-family=\'{FONT_SERIF}\' font-size="8.6" fill="{CHARCOAL}">{lbl}</text>'
        )
    parts.append(
        f'<text x="{ax + aw / 2.0:.1f}" y="{ay + ah + 20.5:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="9.3" font-style="italic" fill="{CHARCOAL}">y<tspan baseline-shift="sub" font-size="70%">B</tspan> (m, lateral)</text>'
    )

    # --- Compact Bottom Row Headers (~22% total height) ---
    parts.append(
        f'<text x="6" y="280.5" font-family=\'{FONT_SERIF}\' font-size="12.8" font-weight="700" fill="{CHARCOAL}">'
        '(b) Wrist camera &amp; gripper</text>'
    )
    parts.append(
        f'<text x="240" y="280.5" font-family=\'{FONT_SERIF}\' font-size="12.8" font-weight="700" fill="{CHARCOAL}">'
        '(c) Chamfered rings (ΔD around Ø20 peg)</text>'
    )

    # --- Panel (b): Wrist Camera & Gripper (P7a, compressed 68 px height) ---
    bx, by, bw, bh = PAN_B
    parts.append('<g clip-path="url(#clip-b)">')
    if p7a_uri is not None:
        parts.append(f'<image href="{p7a_uri}" x="{bx}" y="{by}" width="{bw}" height="{bh}" preserveAspectRatio="none"/>')
    else:
        parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="{BG_LIGHT}"/>')
        parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="url(#pending-hatch)" fill-opacity="0.50"/>')
        parts.append(
            f'<text x="{bx + bw / 2.0:.1f}" y="{by + 23.0:.1f}" text-anchor="middle" '
            f'font-family=\'{FONT_SERIF}\' font-size="10.2" font-weight="600" fill="{CHARCOAL}">ReBot-Arm RS jaw (90 mm max)</text>'
            f'<text x="{bx + bw / 2.0:.1f}" y="{by + 36.5:.1f}" text-anchor="middle" '
            f'font-family=\'{FONT_SERIF}\' font-size="10.2" font-weight="600" fill="{CHARCOAL}">+ eye-in-hand Gemini 305 bracket</text>'
        )
    p7a_label = "P7a · bracket & fingertips (pending)" if p7a_uri is None else "P7a · Gemini 305 bracket"
    parts.append(_pill(bx + 6.0, by + bh - 20.5, 166.0, 15.5, p7a_label, font_size=8.6))
    parts.append("</g>")
    parts.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="2.5" fill="none" stroke="{BORDER}" stroke-width="1.05"/>')

    # --- Panel (c): Constant Ø20 mm Peg + Equal-Housing Bore + Exaggerated Gap ---
    cx, cy, cw, ch = PAN_C_IMG
    lx, ly, lw, _ = PAN_C_LAB
    r_peg = 6.2
    r_outer_ring = 14.5
    chamfer_specs = [
        ("6.0 mm", r_peg + 4.8, False),
        ("3.0* mm", r_peg + 2.8, True),
        ("1.5 mm", r_peg + 1.5, False),
        ("0.8 mm", r_peg + 0.8, False),
    ]
    parts.append('<g clip-path="url(#clip-c)">')
    if p7b_uri is not None:
        parts.append(f'<image href="{p7b_uri}" x="{cx}" y="{cy}" width="{cw}" height="{ch}" preserveAspectRatio="none"/>')
    else:
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="{BG_LIGHT}"/>')
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="url(#pending-hatch)" fill-opacity="0.50"/>')
        slot_w = cw / 4.0
        for i, (_, r_bore, is_nom) in enumerate(chamfer_specs):
            rcx = cx + (i + 0.5) * slot_w
            rcy = cy + 34.5
            col = TEAL if is_nom else CHARCOAL
            parts.append(
                f'<circle cx="{rcx:.1f}" cy="{rcy:.1f}" r="{r_outer_ring:.1f}" fill="#FFFFFF" fill-opacity="0.88" '
                f'stroke="{col}" stroke-width="{1.25 if is_nom else 0.9}" stroke-dasharray="2.5,2"/>'
                f'<circle cx="{rcx:.1f}" cy="{rcy:.1f}" r="{r_bore:.1f}" fill="#FFFFFF" stroke="{col}" stroke-width="{1.25 if is_nom else 1.0}"/>'
                f'<circle cx="{rcx:.1f}" cy="{rcy:.1f}" r="{r_peg:.1f}" fill="{SLATE}" fill-opacity="0.72" stroke="{CHARCOAL}" stroke-width="0.8"/>'
            )
    p7b_text = "P7b · Ø20 peg, gap ×6 exag. (pending)" if p7b_uri is None else "P7b · 45° chamfered rings"
    parts.append(
        f'<rect x="{cx + 5:.1f}" y="{cy + 3.0:.1f}" width="160" height="14.0" rx="2" '
        f'fill="#FFFFFF" fill-opacity="0.90" stroke="{BORDER}" stroke-width="0.8"/>'
        f'<text x="{cx + 85:.1f}" y="{cy + 12.8:.1f}" text-anchor="middle" '
        f'font-family=\'{FONT_SERIF}\' font-size="8.4" font-weight="600" fill="{CHARCOAL}">{escape(p7b_text)}</text>'
    )
    parts.append("</g>")
    parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="2.5" fill="none" stroke="{BORDER}" stroke-width="1.05"/>')

    slot_w = lw / 4.0
    for i, (lbl, _, is_nom) in enumerate(chamfer_specs):
        tx = lx + (i + 0.5) * slot_w
        parts.append(
            f'<text x="{tx:.1f}" y="{ly + 14.0:.1f}" text-anchor="middle" '
            f'font-family=\'{FONT_SERIF}\' font-size="10.5" font-weight="{"700" if is_nom else "600"}" '
            f'fill="{TEAL if is_nom else CHARCOAL}">{escape(lbl)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _svg_to_pdf_and_png(svg_text: str, pdf_path: Path, png_path: Path) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    pdftoppm = shutil.which("pdftoppm")
    if not chrome or not pdftoppm:
        raise RuntimeError(f"Missing google-chrome ({chrome}) or pdftoppm ({pdftoppm})")
    with tempfile.TemporaryDirectory(prefix="fig4_chrome_") as td:
        html_path = Path(td) / "fig4.html"
        html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {PT_W}pt {PT_H}pt; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {PT_W}pt; height: {PT_H}pt; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: {PT_W}pt; height: {PT_H}pt; }}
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


def render_fig4(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    manifest_path: Optional[Path] = DEFAULT_MANIFEST,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_text = build_fig4_svg(manifest_path=manifest_path)
    svg_path = out_dir / "fig4_experiments.svg"
    pdf_path = out_dir / "fig4_experiments.pdf"
    png_path = out_dir / "fig4_experiments.png"
    svg_path.write_text(svg_text, encoding="utf-8")
    _svg_to_pdf_and_png(svg_text, pdf_path, png_path)
    return {"svg": svg_path, "pdf": pdf_path, "png": png_path}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    paths = render_fig4(args.out_dir, manifest_path=args.manifest)
    print({k: str(v) for k, v in paths.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
