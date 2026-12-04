"""L1 pure vision point-cloud, table-plane, and TCP rotation math kernels.

Extracted from ``utils/base_frame_grasp.py`` (D6, 2026-12-02) so L1 modules
such as ``utils/ik_geometry.py`` can call ``mask_cloud_base`` without a
reverse L1->L3 dependency. Python implementations stay bit-identical as
parity references alongside the opt-in ``cpp_core`` vision dispatch.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Optional

import cv2
import numpy as np

try:
    from .transforms import (
        canonicalize_parallel_gripper_tcp_rotation as _py_canonicalize_parallel_gripper_tcp_rotation,
        mat4_to_pose6d as _py_mat4_to_pose6d,
    )
except ImportError:  # pragma: no cover - flat import when run from utils/
    from transforms import (
        canonicalize_parallel_gripper_tcp_rotation as _py_canonicalize_parallel_gripper_tcp_rotation,
        mat4_to_pose6d as _py_mat4_to_pose6d,
    )

# 20261125-02/20261125-04 T4: optional C++ vision kernels (default OFF).
_USE_CPP_VISION = False
_CPP_VISION_MODULE = None


def set_cpp_vision_enabled(enabled: bool) -> None:
    """Opt-in switch for the C++ vision kernels (default: off)."""
    global _USE_CPP_VISION
    flag = bool(enabled)
    _USE_CPP_VISION = flag
    for mod_name in ("utils.base_frame_grasp", "base_frame_grasp"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            setattr(mod, "_USE_CPP_VISION", flag)


def _vision_cpp():
    global _CPP_VISION_MODULE
    bfg = sys.modules.get("utils.base_frame_grasp") or sys.modules.get("base_frame_grasp")
    enabled = _USE_CPP_VISION or (bool(getattr(bfg, "_USE_CPP_VISION", False)) if bfg is not None else False)
    if not enabled:
        return None
    if _CPP_VISION_MODULE is None:
        try:
            from cpp_core import _rebot_cpp_core as mod
        except Exception as exc:  # pragma: no cover - depends on local build
            raise RuntimeError(
                "cpp vision explicitly enabled but _rebot_cpp_core is unavailable; "
                "rebuild cpp_core or disable the C++ vision path"
            ) from exc
        missing = [
            name for name in (
                "flying_pixels", "mask_cloud_base", "measure_local_table_z",
                "fit_table_plane_base",
                "canonicalize_parallel_gripper_tcp_rotation",
                "rotation_matrix_to_euler_zyx", "mat4_to_pose6d")
            if not hasattr(mod, name)
        ]
        if missing:
            raise RuntimeError(
                "cpp vision explicitly enabled but _rebot_cpp_core is too old; "
                f"missing: {', '.join(missing)}"
            )
        _CPP_VISION_MODULE = mod
    return _CPP_VISION_MODULE


def canonicalize_parallel_gripper_tcp_rotation(R: np.ndarray) -> np.ndarray:
    """Dispatching wrapper; the Python implementation remains the fallback/reference."""
    cpp = _vision_cpp()
    if cpp is not None:
        return np.asarray(
            cpp.canonicalize_parallel_gripper_tcp_rotation(
                np.asarray(R, dtype=np.float64)), dtype=np.float64)
    return _py_canonicalize_parallel_gripper_tcp_rotation(R)


def mat4_to_pose6d(T: np.ndarray) -> tuple:
    """Dispatching wrapper with the same tuple-of-floats contract as transforms.py."""
    cpp = _vision_cpp()
    if cpp is not None:
        return tuple(float(v) for v in cpp.mat4_to_pose6d(np.asarray(T, dtype=np.float64)))
    return _py_mat4_to_pose6d(T)


def mad_sigma(x: np.ndarray) -> tuple[float, float]:
    """Median + MAD sigma. Ported verbatim from
    backup/pre-purge-20261107:scripts/vision/depth_metrics.py:mad_sigma."""
    med = float(np.median(x))
    return med, 1.4826 * float(np.median(np.abs(x - med)))


def trim_outliers(z: np.ndarray, mult: float, min_width: float) -> tuple[np.ndarray, float]:
    """Boolean keep-mask rejecting points far from the median (MAD-based).
    Ported verbatim from backup/.../depth_metrics.py:trim_outliers."""
    med, sig = mad_sigma(z)
    half = max(min_width, mult * sig)
    return np.abs(z - med) <= half, med


def flying_pixels(mm: np.ndarray, valid: np.ndarray, ks: int = 5, abs_mm: float = 15.0, rel: float = 0.04) -> np.ndarray:
    """Mixed-foreground/background 'flying pixels': 5x5 depth range larger
    than max(abs_mm, rel*z). Ported verbatim from
    backup/.../table_segmentation.py:flying_pixels."""
    if mm is None:
        return None
    cpp = _vision_cpp()
    if cpp is not None:
        return np.asarray(
            cpp.flying_pixels(np.asarray(mm, dtype=np.float32), valid, ks,
                              float(abs_mm), float(rel)), dtype=bool)
    big = np.where(valid & np.isfinite(mm), mm, -1e9).astype(np.float32)
    small = np.where(valid & np.isfinite(mm), mm, 1e9).astype(np.float32)
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))
    span = cv2.dilate(big, kern) - cv2.erode(small, kern)
    thr = np.maximum(abs_mm, rel * np.where(np.isfinite(mm), mm, 0))
    return valid & (span > thr)


def _points_m(us: np.ndarray, vs: np.ndarray, z_m: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Vectorized backprojection -> (N,3) metres, camera frame. Same formula as
    backup/.../depth_metrics.py:points_mm and ordinary_grasp.py:_backproject,
    adapted to take the K matrix directly."""
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    z = z_m.astype(np.float64)
    return np.stack([(us.astype(np.float64) - cx) * z / fx,
                     (vs.astype(np.float64) - cy) * z / fy,
                     z], axis=1)


def mask_cloud_base(
    depth_mm: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    erode_px: int = 3,
    min_points: int = 30,
    trim_mult: float = 3.0,
    trim_min_width: float = 0.02,
) -> Optional[np.ndarray]:
    """Backproject eroded non-flying mask pixels into outlier-trimmed base-frame 3D points."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    cpp = _vision_cpp()
    if cpp is not None:
        pts = cpp.mask_cloud_base(
            np.asarray(depth_mm, dtype=np.float32), m,
            np.asarray(K, dtype=np.float64),
            np.asarray(T_cam2base, dtype=np.float64),
            int(erode_px), int(min_points), float(trim_mult),
            float(trim_min_width))
        return None if pts is None else np.asarray(pts, dtype=np.float64)
    if erode_px > 0:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, kern)
    if int(m.sum()) < min_points:
        return None

    mm = np.asarray(depth_mm, dtype=np.float32)
    valid = np.isfinite(mm) & (mm > 0)
    fly = flying_pixels(mm, valid)
    sel = (m > 0) & valid & ~fly
    n = int(sel.sum())
    if n < min_points:
        return None

    vs, us = np.nonzero(sel)
    z_m = mm[vs, us].astype(np.float64) / 1000.0
    pts_cam = _points_m(us, vs, z_m, np.asarray(K, dtype=np.float64))
    R_cb = np.asarray(T_cam2base, dtype=np.float64)
    pts_base = pts_cam @ R_cb[:3, :3].T + R_cb[:3, 3]

    keep, _ = trim_outliers(pts_base[:, 2], mult=trim_mult, min_width=trim_min_width)
    if int(keep.sum()) < max(5, min_points // 3):
        return None
    return pts_base[keep]


def measure_local_table_z(
    depth_mm: np.ndarray,
    mask: Optional[np.ndarray],
    K: np.ndarray,
    T_cam2base: np.ndarray,
    obj_xyz_base: Any,
    *,
    r_in_m: float = 0.04,
    r_out_m: float = 0.22,
    max_depth_m: float = 0.9,
    min_points: int = 200,
) -> Optional[float]:
    """Measure local table Z (m in base frame) in a horizontal annulus around obj_xyz_base."""
    if depth_mm is None or K is None or T_cam2base is None or obj_xyz_base is None:
        return None
    mm = np.asarray(depth_mm, dtype=np.float32)
    if mm.ndim != 2:
        return None
    cpp = _vision_cpp()
    if cpp is not None:
        m_cpp = None
        if mask is not None:
            m_cpp = (np.asarray(mask) > 0).astype(np.uint8)
            if m_cpp.shape != mm.shape:
                m_cpp = cv2.resize(m_cpp, (mm.shape[1], mm.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)
        z = cpp.measure_local_table_z(
            mm, m_cpp, np.asarray(K, dtype=np.float64),
            np.asarray(T_cam2base, dtype=np.float64),
            np.asarray(obj_xyz_base, dtype=np.float64).reshape(3),
            float(r_in_m), float(r_out_m), float(max_depth_m),
            int(min_points))
        return None if z is None else float(z)
    valid = np.isfinite(mm) & (mm > 0) & (mm < float(max_depth_m) * 1000.0)
    sel = valid & ~flying_pixels(mm, valid)
    if mask is not None:
        m_bin = (np.asarray(mask) > 0).astype(np.uint8)
        if m_bin.shape != mm.shape:
            m_bin = cv2.resize(m_bin, (mm.shape[1], mm.shape[0]), interpolation=cv2.INTER_NEAREST)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        sel &= ~(cv2.dilate(m_bin, k_dil) > 0)
    vs, us = np.nonzero(sel)
    if len(us) < int(min_points):
        return None
    z_m = mm[vs, us].astype(np.float64) / 1000.0
    pts_cam = _points_m(us, vs, z_m, np.asarray(K, dtype=np.float64))
    R_cb = np.asarray(T_cam2base, dtype=np.float64)
    pts_base = pts_cam @ R_cb[:3, :3].T + R_cb[:3, 3]
    obj = np.asarray(obj_xyz_base, dtype=np.float64).reshape(3)
    d_xy = np.hypot(pts_base[:, 0] - float(obj[0]), pts_base[:, 1] - float(obj[1]))
    ring = (d_xy >= float(r_in_m)) & (d_xy <= float(r_out_m)) & (pts_base[:, 2] < float(obj[2]) - 0.008)
    if int(np.count_nonzero(ring)) < int(min_points):
        return None
    return float(np.median(pts_base[ring, 2]))


def _ransac_plane(pts: np.ndarray, tol: float, trials: int, rng: np.random.Generator) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    """Largest consensus plane over base-frame points -> (inlier_mask, n, d)."""
    best, best_n, best_d, best_count = None, None, 0.0, 0
    n_pts = len(pts)
    for _ in range(trials):
        a, b, c = pts[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        d = -float(n @ a)
        inl = np.abs(pts @ n + d) < tol
        count = int(inl.sum())
        if count > best_count:
            best, best_n, best_d, best_count = inl, n, d, count
    if best is None:
        return None
    inl = pts[best]
    centre = inl.mean(axis=0)
    n = np.linalg.svd(inl - centre, full_matrices=False)[2][-1]
    d = -float(n @ centre)
    if n[2] < 0:
        n, d = -n, -d
    return best, n, d


def fit_table_plane_base(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    *,
    exclude_mask: Optional[np.ndarray] = None,
    max_depth_m: float = 0.9,
    tol_m: float = 0.005,
    trials: int = 80,
    sample_cap: int = 30000,
    min_inliers: int = 5000,
    rng: Optional[np.random.Generator] = None,
) -> Optional[dict[str, Any]]:
    """RANSAC-fit the table plane in the BASE frame from the depth frame."""
    if depth_mm is None or K is None or T_cam2base is None:
        return None
    mm = np.asarray(depth_mm, dtype=np.float32)
    if mm.ndim != 2:
        return None
    if rng is None:
        cpp = _vision_cpp()
        if cpp is not None:
            m_cpp = None
            if exclude_mask is not None:
                m_arr = np.asarray(exclude_mask)
                if m_arr.dtype == np.uint8:
                    m_cpp = m_arr
                else:
                    m_cpp = (m_arr > 0).astype(np.uint8)
                if m_cpp.shape != mm.shape:
                    m_cpp = cv2.resize(
                        m_cpp, (mm.shape[1], mm.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
            return cpp.fit_table_plane_base(
                mm, m_cpp,
                np.asarray(K, dtype=np.float64),
                np.asarray(T_cam2base, dtype=np.float64),
                float(max_depth_m), float(tol_m), int(trials),
                int(sample_cap), int(min_inliers), 0)
    valid = np.isfinite(mm) & (mm > 0) & (mm < max_depth_m * 1000.0)
    sel = valid & ~flying_pixels(mm, valid)
    if exclude_mask is not None:
        sel &= ~(np.asarray(exclude_mask) > 0)
    vs, us = np.nonzero(sel)
    if len(us) < min_inliers:
        return None

    if rng is None:
        rng = np.random.default_rng(0)
    pick = rng.choice(len(us), size=min(sample_cap, len(us)), replace=False)
    z_m = mm[vs[pick], us[pick]].astype(np.float64) / 1000.0
    pts_cam = _points_m(us[pick], vs[pick], z_m, np.asarray(K, dtype=np.float64))
    R_cb = np.asarray(T_cam2base, dtype=np.float64)
    pts_base = pts_cam @ R_cb[:3, :3].T + R_cb[:3, 3]

    out = _ransac_plane(pts_base, tol_m, trials, rng)
    if out is None:
        return None
    _, n, d = out

    all_z = mm[vs, us].astype(np.float64) / 1000.0
    all_cam = _points_m(us, vs, all_z, np.asarray(K, dtype=np.float64))
    all_base = all_cam @ R_cb[:3, :3].T + R_cb[:3, 3]
    n_inliers = int(np.count_nonzero(np.abs(all_base @ n + d) < tol_m))
    if n_inliers < min_inliers:
        return None

    tilt_deg = float(np.degrees(np.arccos(float(np.clip(n[2], -1.0, 1.0)))))
    return {
        "n": n.tolist(),
        "d": float(d),
        "n_inliers": n_inliers,
        "tilt_deg": tilt_deg,
        "height_m": float(-d / max(n[2], 1e-9)),
    }


def apply_plane_correction(
    T_cam2base: np.ndarray,
    plane: dict[str, Any],
    table_z_m: float,
    *,
    max_tilt_deg: float = 5.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Correct T_cam2base so the fitted table normal becomes base +Z."""
    T = np.asarray(T_cam2base, dtype=np.float64)
    n = np.asarray(plane["n"], dtype=np.float64)
    info: dict[str, Any] = {"applied": False, "tilt_deg": plane["tilt_deg"], "n_inliers": plane["n_inliers"]}
    if plane["tilt_deg"] > max_tilt_deg:
        info["reason"] = f"tilt {plane['tilt_deg']:.2f} deg > {max_tilt_deg} deg"
        return T.copy(), info

    z_hat = np.array([0.0, 0.0, 1.0])
    axis = np.cross(n, z_hat)
    s = float(np.linalg.norm(axis))
    c = float(np.clip(n @ z_hat, -1.0, 1.0))
    if s < 1e-9:
        A = np.eye(3)
    else:
        Kx = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]) / s
        A = np.eye(3) + Kx * s + Kx @ Kx * (1.0 - c)

    cam_c = T[:3, 3]
    p_plane = cam_c + (float(-plane["d"] - n @ cam_c)) * n
    h_fit = float((A @ (p_plane - cam_c) + cam_c)[2])
    dz = float(table_z_m) - h_fit

    T_new = T.copy()
    T_new[:3, :3] = A @ T[:3, :3]
    T_new[:3, 3] = T[:3, 3] + np.array([0.0, 0.0, dz])
    rot_axis = axis / s if s > 1e-9 else np.array([0.0, 0.0, 0.0])
    info.update(applied=True, rot_deg=float(np.degrees(np.arccos(float(np.clip((np.trace(A) - 1.0) / 2.0, -1.0, 1.0))))),
                axis=rot_axis.tolist(), dz_m=dz)
    return T_new, info


def plane_height_at(plane: dict[str, Any], x: float, y: float) -> float:
    """Table-plane z at base-frame (x, y)."""
    nx, ny, nz = plane["n"]
    return -(nx * x + ny * y + plane["d"]) / nz
