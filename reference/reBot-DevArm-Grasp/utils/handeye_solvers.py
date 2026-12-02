"""Hand-eye calibration quality tools (phase-2 task book H1).

- solve_hand_eye_multi: run all OpenCV AX=XB methods and report per-method
  residuals, so a bad solve is visible instead of trusting TSAI blindly.
- refine_hand_eye: joint refinement of the hand-eye X and the fixed
  T_board2base that minimizes *pixel* reprojection error of the marker/board
  corners over all samples (Gauss-Newton, damped).
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import cv2
import numpy as np


def _inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def _se3_to_rt(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return cv2.Rodrigues(T[:3, :3])[0].reshape(3), T[:3, 3].copy()


def ax_xb_residuals(
    T_g2b_list: list[np.ndarray],
    T_t2c_list: list[np.ndarray],
    X: np.ndarray,
) -> tuple[float, float]:
    """Marker-in-base consistency residual: T_mb_i = T_g2b_i @ X @ T_t2c_i must
    be constant across samples (the marker is bolted down). Reports the mean
    rotation deviation (deg) and mean translation deviation (mm) of the
    per-sample estimates from their centroid."""
    Ts = [np.asarray(A) @ np.asarray(X) @ np.asarray(B) for A, B in zip(T_g2b_list, T_t2c_list)]
    t_mean = np.mean([T[:3, 3] for T in Ts], axis=0)
    q = [cv2.Rodrigues(T[:3, :3])[0].reshape(3) for T in Ts]
    q_mean = np.mean(q, axis=0)
    rot_err, tr_err = [], []
    for T, qi in zip(Ts, q):
        tr_err.append(float(np.linalg.norm(T[:3, 3] - t_mean) * 1000.0))
        rot_err.append(float(np.linalg.norm(qi - q_mean) * 180.0 / math.pi))
    return float(np.mean(rot_err)), float(np.mean(tr_err))


def solve_hand_eye_multi(
    T_g2b_list: list[np.ndarray],
    T_t2c_list: list[np.ndarray],
    methods: tuple[str, ...] = ("TSAI", "PARK", "HORAUD", "DANIILIDIS"),
) -> dict[str, dict[str, Any]]:
    """Solve AX=XB with every OpenCV method; report residual per method."""
    method_map = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    R_g = [np.asarray(T)[:3, :3] for T in T_g2b_list]
    t_g = [np.asarray(T)[:3, 3].reshape(3, 1) for T in T_g2b_list]
    R_t = [np.asarray(T)[:3, :3] for T in T_t2c_list]
    t_t = [np.asarray(T)[:3, 3].reshape(3, 1) for T in T_t2c_list]

    out: dict[str, dict[str, Any]] = {}
    for name in methods:
        flag = method_map.get(name)
        if flag is None:
            continue
        R_x, t_x = cv2.calibrateHandEye(R_g, t_g, R_t, t_t, method=flag)
        X = np.eye(4)
        X[:3, :3], X[:3, 3] = R_x, t_x.reshape(3)
        rot_deg, tr_mm = ax_xb_residuals(T_g2b_list, T_t2c_list, X)
        out[name] = {"T": X, "rot_res_deg": rot_deg, "tr_res_mm": tr_mm}
    return out


def _project(obj_pts: np.ndarray, T: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    rvec, tvec = _se3_to_rt(T)
    px, _ = cv2.projectPoints(
        np.asarray(obj_pts, dtype=np.float64).reshape(-1, 1, 3),
        rvec,
        tvec,
        np.asarray(K, dtype=np.float64),
        np.asarray(D, dtype=np.float64).reshape(-1),
    )
    return px.reshape(-1, 2)


def refine_hand_eye(
    T_g2b_list: list[np.ndarray],
    corners_px_list: list[np.ndarray],
    obj_pts: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    X0: np.ndarray,
    B0: np.ndarray,
    *,
    iters: int = 25,
    damping: float = 1e-4,
    clamp_px: float = 30.0,
) -> dict[str, Any]:
    """Joint Gauss-Newton refinement of hand-eye X and fixed board pose B.

    obs: for each sample i we have the measured marker corners in pixels and
    the (fixed) TCP pose T_g2b_i. Unknowns: X (cam2gripper, 6 dof) and
    B (board2base, 6 dof). Cost: sum over samples/corners of
    |proj( inv(X) @ inv(T_g2b_i) @ B @ p_board ) - corners_i|^2.

    Rotations are optimized in the tangent space: each iteration solves for a
    small right-multiplied delta (refreshed every step), so the parametrization
    stays well-behaved even when X sits near +-180 deg (typical wrist-camera
    mounting) where a global Rodrigues vector is singular.
    """
    n = len(T_g2b_list)
    X = np.asarray(X0, dtype=np.float64).copy()
    B = np.asarray(B0, dtype=np.float64).copy()
    A_inv = [_inv(np.asarray(T, dtype=np.float64)) for T in T_g2b_list]

    def residuals(X_, B_):
        Xinv = _inv(X_)
        out = np.empty(n * len(obj_pts) * 2)
        k = 0
        for i in range(n):
            T_b2c = Xinv @ A_inv[i] @ B_
            px = _project(obj_pts, T_b2c, K, D)
            e = (px - np.asarray(corners_px_list[i], dtype=np.float64).reshape(-1, 2)).ravel()
            # Robust cap: a grossly wrong sample (bad detection, marker at the
            # image edge) must not dominate the gradient.
            e = np.clip(e, -clamp_px, clamp_px)
            out[k : k + e.size] = e
            k += e.size
        return out[:k]

    eps_rot, eps_tr = 1e-7, 1e-7

    def perturbed(X_, B_, j, d):
        T = np.eye(4)
        if j < 3:
            T[:3, :3] = cv2.Rodrigues(np.eye(3)[j] * eps_rot)[0]
        else:
            T[:3, 3] = np.eye(3)[j - 3] * eps_tr
        return (X_ @ T) if d == "X" else (B_ @ T)

    for _ in range(iters):
        r = residuals(X, B)
        J = np.empty((r.size, 12))
        for j in range(12):
            J[:, j] = (residuals(perturbed(X, B, j, "X") if j < 6 else X,
                                 B if j < 6 else perturbed(X, B, j - 6, "B")) - r) / (eps_rot if j < 6 else eps_tr)
        H = J.T @ J + damping * np.eye(12)
        try:
            step = np.linalg.solve(H, J.T @ r)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)) or np.linalg.norm(step) > 0.5:
            break  # diverging — keep the last good estimate
        step = -step  # GN: delta = -H^-1 J'r
        dX = np.eye(4)
        dX[:3, :3] = cv2.Rodrigues(step[:3])[0]
        dX[:3, 3] = step[3:6]
        dB = np.eye(4)
        dB[:3, :3] = cv2.Rodrigues(step[6:9])[0]
        dB[:3, 3] = step[9:12]
        X = X @ dX
        B = B @ dB
        if np.linalg.norm(step) < 1e-10:
            break

    r = residuals(X, B)
    return {
        "T_cam2gripper": X,
        "T_board2base": B,
        "rms_px": float(np.sqrt(np.mean(r * r))),
        "iters_done": True,
    }


def marker_scatter_stats(positions: list[np.ndarray]) -> dict[str, float]:
    """Scatter of the estimated fixed-marker base position over arm poses
    (H1 acceptance: max <= 3 mm)."""
    P = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    c = P.mean(axis=0)
    dev = np.linalg.norm(P - c, axis=1) * 1000.0
    return {
        "n": int(len(P)),
        "std_mm": float(np.std(P, axis=0).max() * 1000.0),
        "max_dev_mm": float(dev.max()),
        "mean": c.tolist(),
    }


def enable_aruco_subpix(target: Any) -> bool:
    """Enable CORNER_REFINE_SUBPIX on a CameraDriver or ArUcoDetector without
    modifying upstream-locked calibration/aruco_pose.py."""
    aruco = getattr(target, "_aruco", target)
    if aruco is None:
        return False
    params = getattr(aruco, "_params", None)
    if params is None:
        return False
    subpix_flag = getattr(cv2.aruco, "CORNER_REFINE_SUBPIX", 1)
    params.cornerRefinementMethod = subpix_flag
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 30
    params.cornerRefinementMinAccuracy = 0.01

    detector = getattr(aruco, "_detector", None)
    if detector is not None:
        if hasattr(detector, "setDetectorParameters"):
            detector.setDetectorParameters(params)
        elif hasattr(cv2.aruco, "ArucoDetector") and hasattr(aruco, "_dict"):
            aruco._detector = cv2.aruco.ArucoDetector(aruco._dict, params)
    return True


def detect_aruco_with_corners(
    aruco: Any,
    bgr: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
) -> Optional[dict[str, Any]]:
    """Detect target ArUco marker, returning T_marker2cam, 4x2 pixel corners,
    object points, and count of same-ID detections in the frame."""
    if aruco is None or bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    corners, ids, _ = aruco._detect_markers(gray)
    if ids is None or len(ids) == 0:
        return None

    ids_flat = ids.flatten()
    tid = getattr(aruco, "_tid", None)
    if tid is not None:
        mask = ids_flat == tid
        if not np.any(mask):
            return None
        corners = [corners[i] for i in np.where(mask)[0]]
        ids_flat = ids_flat[mask]

    n_markers_same_id = int(len(ids_flat))
    best: Optional[dict[str, Any]] = None
    best_z = float("inf")
    obj_pts = np.asarray(aruco._object_points, dtype=np.float64).copy()

    for corner, mid in zip(corners, ids_flat):
        rvec, tvec = aruco._estimate_pose(corner, K, D)
        if rvec is None or tvec is None:
            continue
        z = float(tvec[2])
        if z <= 0.0 or not math.isfinite(z):
            continue
        if z < best_z:
            best_z = z
            R, _ = cv2.Rodrigues(rvec)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
            best = {
                "id": int(mid),
                "T_marker2cam": T,
                "corners_px": np.asarray(corner, dtype=np.float64).reshape(4, 2).copy(),
                "obj_pts": obj_pts,
                "n_markers_same_id": n_markers_same_id,
            }
    return best


def _so3_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    Rd = np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)
    c = float(np.clip((np.trace(Rd) - 1.0) * 0.5, -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


def per_sample_marker_errors(
    T_g2b_list: list[np.ndarray],
    T_t2c_list: list[np.ndarray],
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-sample rotation (deg) and translation (mm) deviations of
    T_mb_i = T_g2b_i @ X @ T_t2c_i from the robust median/SO(3)-medoid pose."""
    X_arr = np.asarray(X, dtype=np.float64)
    Ts = [np.asarray(A, dtype=np.float64) @ X_arr @ np.asarray(B, dtype=np.float64) for A, B in zip(T_g2b_list, T_t2c_list)]
    n = len(Ts)
    t_all = np.stack([T[:3, 3] for T in Ts], axis=0)
    t_ref = np.median(t_all, axis=0)
    tr_err_mm = np.linalg.norm(t_all - t_ref, axis=1) * 1000.0

    R_list = [T[:3, :3] for T in Ts]
    ang_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            a = _so3_angle_deg(R_list[i], R_list[j])
            ang_mat[i, j] = a
            ang_mat[j, i] = a
    medoid_idx = int(np.argmin(np.sum(ang_mat, axis=1)))
    R_ref = R_list[medoid_idx].copy()
    rot_err_deg = np.array([_so3_angle_deg(R_ref, Ri) for Ri in R_list], dtype=np.float64)

    T_mb_ref = np.eye(4, dtype=np.float64)
    T_mb_ref[:3, :3] = R_ref
    T_mb_ref[:3, 3] = t_ref
    return rot_err_deg, tr_err_mm, T_mb_ref


def solve_and_refine_hand_eye(
    T_g2b_list: list[np.ndarray],
    T_t2c_list: list[np.ndarray],
    *,
    corners_px_list: Optional[list[np.ndarray]] = None,
    obj_pts: Optional[np.ndarray] = None,
    K: Optional[np.ndarray] = None,
    D: Optional[np.ndarray] = None,
    methods: tuple[str, ...] = ("TSAI", "PARK", "HORAUD", "DANIILIDIS"),
    max_rot_res_deg: float = 2.0,
    max_tr_res_mm: float = 10.0,
    outlier_rot_deg: float = 3.0,
    outlier_tr_mm: float = 15.0,
    min_samples: int = 8,
) -> dict[str, Any]:
    """Multi-method AX=XB solve + robust outlier rejection + optional Gauss-Newton
    pixel reprojection refinement + residual acceptance gate."""
    n_total = len(T_g2b_list)
    if n_total < min_samples:
        raise ValueError(f"Need at least {min_samples} samples, got {n_total}")

    def _pick_best(sols: dict[str, dict[str, Any]]) -> tuple[str, np.ndarray]:
        valid_sane: list[tuple[float, str, np.ndarray]] = []
        valid_any: list[tuple[float, str, np.ndarray]] = []
        for name, info in sols.items():
            T_x = np.asarray(info["T"], dtype=np.float64)
            if not np.all(np.isfinite(T_x)):
                continue
            score = float(info["tr_res_mm"]) + 5.0 * float(info["rot_res_deg"])
            valid_any.append((float(info["tr_res_mm"]), name, T_x))
            if float(np.linalg.norm(T_x[:3, 3])) <= 1.5:
                valid_sane.append((score, name, T_x))
        if valid_sane:
            valid_sane.sort(key=lambda item: item[0])
            _, m_name, T_x = valid_sane[0]
            return m_name, T_x
        if valid_any:
            valid_any.sort(key=lambda item: item[0])
            _, m_name, T_x = valid_any[0]
            return m_name, T_x
        raise RuntimeError("No finite hand-eye solution from OpenCV solvers")

    sols_p1 = solve_hand_eye_multi(T_g2b_list, T_t2c_list, methods=methods)
    init_method, X_init = _pick_best(sols_p1)

    rot_e1, tr_e1, _ = per_sample_marker_errors(T_g2b_list, T_t2c_list, X_init)
    rot_thr = max(float(outlier_rot_deg), 3.0 * float(np.median(rot_e1)))
    tr_thr = max(float(outlier_tr_mm), 3.0 * float(np.median(tr_e1)))
    outlier_indices = [i for i in range(n_total) if rot_e1[i] > rot_thr or tr_e1[i] > tr_thr]
    inlier_indices = [i for i in range(n_total) if i not in set(outlier_indices)]

    if outlier_indices and len(inlier_indices) >= min_samples:
        Tg_in = [T_g2b_list[i] for i in inlier_indices]
        Tt_in = [T_t2c_list[i] for i in inlier_indices]
        sols_final = solve_hand_eye_multi(Tg_in, Tt_in, methods=methods)
        best_method, X_best = _pick_best(sols_final)
    else:
        inlier_indices = list(range(n_total))
        outlier_indices = []
        Tg_in = list(T_g2b_list)
        Tt_in = list(T_t2c_list)
        sols_final = sols_p1
        best_method, X_best = init_method, X_init

    _, _, B0 = per_sample_marker_errors(Tg_in, Tt_in, X_best)
    X_final = X_best
    B_final = B0
    method_used = best_method
    refined = False
    rms_px: Optional[float] = None

    if (
        corners_px_list is not None
        and obj_pts is not None
        and K is not None
        and D is not None
    ):
        corners_in = [corners_px_list[i] for i in inlier_indices]
        ref = refine_hand_eye(Tg_in, corners_in, obj_pts, K, D, X_best, B0)
        X_ref = np.asarray(ref["T_cam2gripper"], dtype=np.float64)
        B_ref = np.asarray(ref["T_board2base"], dtype=np.float64)
        if np.all(np.isfinite(X_ref)) and np.all(np.isfinite(B_ref)):
            raw_rot, raw_tr = ax_xb_residuals(Tg_in, Tt_in, X_best)
            ref_rot, ref_tr = ax_xb_residuals(Tg_in, Tt_in, X_ref)
            if (ref_tr + 5.0 * ref_rot) <= (raw_tr + 5.0 * raw_rot) + 1.0:
                X_final = X_ref
                B_final = B_ref
                method_used = f"{best_method}+GN"
                refined = True
                rms_px = float(ref["rms_px"])

    rot_err_deg, tr_err_mm, B_med = per_sample_marker_errors(Tg_in, Tt_in, X_final)
    if not refined:
        B_final = B_med
    mean_rot_deg = float(np.mean(rot_err_deg))
    max_rot_deg = float(np.max(rot_err_deg))
    mean_tr_mm = float(np.mean(tr_err_mm))
    max_tr_mm = float(np.max(tr_err_mm))
    board_tilt_deg = float(math.degrees(math.acos(float(np.clip(abs(float(B_final[2, 2])), -1.0, 1.0)))))

    reject_reasons: list[str] = []
    if len(inlier_indices) < min_samples:
        reject_reasons.append(f"inliers {len(inlier_indices)} < {min_samples}")
    if mean_rot_deg > max_rot_res_deg:
        reject_reasons.append(f"mean_rot_deg {mean_rot_deg:.2f} > {max_rot_res_deg:.2f}")
    if mean_tr_mm > max_tr_res_mm:
        reject_reasons.append(f"mean_tr_mm {mean_tr_mm:.1f} > {max_tr_res_mm:.1f}")
    if max_tr_mm > max_tr_res_mm * 2.5:
        reject_reasons.append(f"max_tr_mm {max_tr_mm:.1f} > {max_tr_res_mm * 2.5:.1f}")
    accepted = len(reject_reasons) == 0

    all_methods = {
        k: {"rot_res_deg": float(v["rot_res_deg"]), "tr_res_mm": float(v["tr_res_mm"])}
        for k, v in sols_final.items()
    }

    return {
        "T_result": X_final,
        "T_board2base": B_final,
        "method_used": method_used,
        "refined": refined,
        "rms_px": rms_px,
        "accepted": accepted,
        "reject_reasons": reject_reasons,
        "n_total": n_total,
        "n_inliers": len(inlier_indices),
        "outlier_indices": outlier_indices,
        "inlier_indices": inlier_indices,
        "mean_rot_deg": mean_rot_deg,
        "max_rot_deg": max_rot_deg,
        "mean_tr_mm": mean_tr_mm,
        "max_tr_mm": max_tr_mm,
        "board_tilt_deg": board_tilt_deg,
        "per_inlier_rot_deg": [float(v) for v in rot_err_deg],
        "per_inlier_tr_mm": [float(v) for v in tr_err_mm],
        "all_methods": all_methods,
    }


def rgb_vs_depth_normal_angle_deg(
    T_marker2cam: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    *,
    max_depth_m: float = 0.95,
    tol_m: float = 0.005,
    trials: int = 80,
    min_inliers: int = 1000,
) -> Optional[dict[str, Any]]:
    """Compare RGB ArUco plane normal vs Depth RANSAC table normal in camera frame
    (zero FK, zero hand-eye involvement — isolates RGB/Depth D2C mismatch)."""
    if T_marker2cam is None or depth_mm is None or K is None:
        return None
    mm = np.asarray(depth_mm, dtype=np.float32)
    if mm.ndim != 2 or mm.size == 0:
        return None
    K_use = np.asarray(K, dtype=np.float64).copy()
    if mm.shape[1] > 400:
        mm = mm[::2, ::2]
        K_use[0, 0] *= 0.5
        K_use[1, 1] *= 0.5
        K_use[0, 2] *= 0.5
        K_use[1, 2] *= 0.5

    valid = np.isfinite(mm) & (mm > 140.0) & (mm < float(max_depth_m) * 1000.0)
    vs, us = np.nonzero(valid)
    if len(us) < min_inliers:
        return None

    fx, fy = float(K_use[0, 0]), float(K_use[1, 1])
    cx, cy = float(K_use[0, 2]), float(K_use[1, 2])
    z = mm[vs, us].astype(np.float64) * 0.001
    pts = np.stack([(us.astype(np.float64) - cx) * z / fx, (vs.astype(np.float64) - cy) * z / fy, z], axis=1)

    rng = np.random.default_rng(0)
    if len(pts) > 15000:
        idx_sub = rng.choice(len(pts), size=15000, replace=False)
        pts_sub = pts[idx_sub]
    else:
        pts_sub = pts

    best_cnt = 0
    best_n: Optional[np.ndarray] = None
    best_d = 0.0
    m = len(pts_sub)
    for _ in range(int(trials)):
        tri = rng.choice(m, size=3, replace=False)
        p0, p1, p2 = pts_sub[tri[0]], pts_sub[tri[1]], pts_sub[tri[2]]
        n = np.cross(p1 - p0, p2 - p0)
        ln = float(np.linalg.norm(n))
        if ln < 1e-6:
            continue
        n /= ln
        d = -float(n @ p0)
        cnt = int(np.count_nonzero(np.abs(pts_sub @ n + d) < float(tol_m)))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = n
            best_d = d

    if best_n is None:
        return None
    inl_mask = np.abs(pts @ best_n + best_d) < float(tol_m)
    n_inl = int(np.count_nonzero(inl_mask))
    if n_inl < int(min_inliers):
        return None

    inl_pts = pts[inl_mask]
    ctr = inl_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inl_pts - ctr, full_matrices=False)
    n_depth = vt[-1]
    n_depth = n_depth / max(float(np.linalg.norm(n_depth)), 1e-12)
    if n_depth[2] > 0.0:
        n_depth = -n_depth
    d_depth = -float(n_depth @ ctr)

    T_m = np.asarray(T_marker2cam, dtype=np.float64)
    n_rgb = T_m[:3, 2].copy()
    n_rgb /= max(float(np.linalg.norm(n_rgb)), 1e-12)
    angle_deg = float(math.degrees(math.acos(float(np.clip(abs(float(n_rgb @ n_depth)), -1.0, 1.0)))))
    plane_offset_mm = float(abs(float(T_m[:3, 3] @ n_depth) + d_depth) * 1000.0)
    return {
        "angle_deg": angle_deg,
        "plane_offset_mm": plane_offset_mm,
        "n_rgb_cam": n_rgb.tolist(),
        "n_depth_cam": n_depth.tolist(),
        "depth_inliers": n_inl,
    }


# ---------------------------------------------------------------------------
# Joint zero-offset + hand-eye joint solve (2026-11-30 任务书：单轴解耦+
# 正反往返+Depth 桌面高度联合体检与视觉软零偏补偿)。
#
# 数据约定（与 scripts/collect_handeye_eih.py --joint-offset-calib 采集对齐）：
#   samples 支持 dict-of-arrays / np.lib.npyio.NpzFile / list[dict]，字段：
#     q6          (N,6)  编码器侧实测关节角 rad（不含视觉零偏）
#     T_m2c       (N,4,4) ArUco marker 在相机系位姿
#     corners_px  (N,4,2) ArUco 4 角点像素（可选；缺省则纯 Depth 平面残差）
#     obj_pts     (4,3)   marker 角点在 marker 系坐标
#     K           (3,3)   相机内参（pinhole + 畸变）
#     D           (k,)    畸变系数（可选）
#     axis_tag    (N,)    采样来源轴 'J1'..'J6'/'base'/'wide'/'merged'（可选）
#     sweep_dir   (N,)    该停位的逼近方向 +1/-1/0（可选）
#     plane_n_cam (N,3)   Depth 拟合的桌面平面法向（相机系，可含 NaN 行）
#     plane_d_cam (N,)    桌面平面偏距 d（n·p+d=0，相机系）
#     plane_res_mm(N,)    平面拟合残差 mm（可选，仅报告用）
#
# 观测模型：T_m2c_i = inv(FK(q6_i + dq) @ X) @ B + 噪声，
#   dq = 视觉软零偏（rad，限 ±max_dq_deg），X = T_cam2gripper（即生产
#   hand_eye.npz 的 T_result），B = T_marker2base（本次会话 marker 位姿）。
#   联合残差 = ArUco 像素重投影（夹紧 ±clamp_px）+ Depth 桌面平面
#   （法向差×plane_lever_m 与偏距差，统一 mm 刻度后乘 plane_weight）。
