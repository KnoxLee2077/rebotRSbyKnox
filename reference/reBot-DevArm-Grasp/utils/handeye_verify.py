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
# ---------------------------------------------------------------------------

#: 五组候选零偏结构（轴索引 0..5 对应 J1..J6）。
JOINT_OFFSET_STRUCTURES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("dq0", ()),
    ("only_j2", (1,)),
    ("only_j3", (2,)),
    ("only_j4", (3,)),
    ("dq2_5", (1, 2, 3, 4)),
)


def apply_vision_joint_offset(
    q6: Any,
    offset_deg: Any,
    *,
    max_offset_deg: float = 15.0,
) -> np.ndarray:
    """把视觉软零偏（deg）加到 6 轴关节角上，返回 rad 数组。

    纯函数、默认全 0 时逐位透传 q6；只用于视觉坐标链（FK(q+dq)@T_hand_eye），
    绝不写回电机。fail-closed：长度 != 6、含非有限值、|offset| > max_offset_deg
    一律抛 ValueError。
    """
    q = np.asarray(q6, dtype=np.float64).reshape(-1)
    off = np.asarray(offset_deg, dtype=np.float64).reshape(-1)
    if q.size != 6:
        raise ValueError(f"q6 must have 6 joints, got {q.size}")
    if off.size != 6:
        raise ValueError(f"offset_deg must have 6 joints, got {off.size}")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(off))):
        raise ValueError("q6 / offset_deg must be finite")
    if float(np.max(np.abs(off))) > float(max_offset_deg):
        raise ValueError(
            f"joint offset exceeds ±{max_offset_deg} deg fail-closed limit: "
            f"{np.round(off, 3).tolist()}"
        )
    return q + np.radians(off)


def fit_depth_plane_cam(
    depth_mm: Any,
    K: Any,
    *,
    max_depth_m: float = 0.95,
    min_depth_m: float = 0.14,
    tol_m: float = 0.005,
    trials: int = 80,
    min_inliers: int = 1000,
    sample_cap: int = 15000,
    rng: Optional[np.random.Generator] = None,
) -> Optional[dict[str, Any]]:
    """在相机系对深度图做 RANSAC+SVD 桌面平面拟合（返回 n_cam,d_cam）。

    与 rgb_vs_depth_normal_angle_deg 同一套数学（深度反投影→三点定平面→
    SVD 精化），但输出相机系平面本身而非与 RGB 法向的夹角，供
    solve_joint_offset_and_hand_eye 的 Depth 残差通道使用。
    """
    mm = np.asarray(depth_mm)
    if mm.ndim != 2 or mm.size == 0:
        return None
    mm = mm.astype(np.float32, copy=False)
    K_use = np.asarray(K, dtype=np.float64).reshape(3, 3).copy()
    if mm.shape[1] > 400:
        mm = mm[::2, ::2]
        K_use[0, 0] *= 0.5
        K_use[1, 1] *= 0.5
        K_use[0, 2] *= 0.5
        K_use[1, 2] *= 0.5

    valid = np.isfinite(mm) & (mm > float(min_depth_m) * 1000.0) & (mm < float(max_depth_m) * 1000.0)
    vs, us = np.nonzero(valid)
    if len(us) < int(min_inliers):
        return None
    z = mm[vs, us].astype(np.float64) * 0.001
    fx, fy = K_use[0, 0], K_use[1, 1]
    cx, cy = K_use[0, 2], K_use[1, 2]
    pts = np.stack(
        [(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=1
    )

    rng = np.random.default_rng(0) if rng is None else rng
    pts_sub = pts
    if len(pts_sub) > int(sample_cap):
        sel = rng.choice(len(pts_sub), size=int(sample_cap), replace=False)
        pts_sub = pts_sub[sel]

    best_n: Optional[np.ndarray] = None
    best_d = 0.0
    best_cnt = -1
    n_pts = len(pts_sub)
    for _ in range(int(trials)):
        i0, i1, i2 = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts_sub[i0], pts_sub[i1], pts_sub[i2]
        n = np.cross(p1 - p0, p2 - p0)
        ln = float(np.linalg.norm(n))
        if ln < 1e-9:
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
    n_cam = vt[-1]
    n_cam = n_cam / max(float(np.linalg.norm(n_cam)), 1e-12)
    if n_cam[2] > 0.0:
        n_cam = -n_cam
    d_cam = -float(n_cam @ ctr)

    resid = np.abs(pts @ n_cam + d_cam)
    inl2 = resid < float(tol_m)
    if int(np.count_nonzero(inl2)) < int(min_inliers):
        return None
    r_inl = resid[inl2]
    med = float(np.median(r_inl))
    res_mm = float(1.4826 * np.median(np.abs(r_inl - med)) * 1000.0)
    rms_mm = float(math.sqrt(float(np.mean((r_inl - med) ** 2))) * 1000.0)
    return {
        "n_cam": n_cam.tolist(),
        "d_cam": float(d_cam),
        "res_mm": res_mm,
        "rms_mm": rms_mm,
        "n_inliers": int(np.count_nonzero(inl2)),
        "n_valid": int(len(us)),
    }


def _axis_tag_to_idx(tag: Any) -> Optional[int]:
    """axis_tag -> 关节索引 0..5；'base'/'wide'/'merged'/None -> None。"""
    if tag is None:
        return None
    if isinstance(tag, (bytes, np.bytes_)):
        tag = tag.decode("utf-8", "ignore")
    s = str(tag).strip()
    if s == "":
        return None
    low = s.lower()
    if low in ("base", "wide", "merged", "none", "nan"):
        return None
    if low.startswith("j") and low[1:].isdigit():
        v = int(low[1:])
        return v - 1 if 1 <= v <= 6 else None
    try:
        v = int(float(s))
    except (TypeError, ValueError):
        return None
    if 1 <= v <= 6:
        return v - 1
    if 0 <= v <= 5:
        return v
    return None


def _joint_offset_samples_dict(samples: Any) -> dict[str, Any]:
    """把 dict-of-arrays / NpzFile / list[dict] 统一成求解器输入 dict。

    返回键：q6 (N,6)、T_m2c (N,4,4)、corners_px (N,4,2)|None、obj_pts (4,3)|None、
    K (3,3)|None、D (k,)|None、axis_tag list[str|None]、sweep_dir (N,)int、
    plane_n_cam (N,3)|None、plane_d_cam (N,)|None、plane_res_mm (N,)|None、
    wall_ts (N,)|None、T_g2b (N,4,4)|None。
    """
    def _get_field(src: Any, key: str) -> Any:
        try:
            return src[key]
        except (KeyError, IndexError, TypeError):
            return None

    records: Optional[list[dict[str, Any]]] = None
    if isinstance(samples, (list, tuple)):
        records = [dict(s) for s in samples]
    elif hasattr(samples, "files") or isinstance(samples, dict):
        n = 0
        q0 = _get_field(samples, "q6")
        if q0 is not None:
            n = int(np.asarray(q0).reshape(-1, 6).shape[0]) if np.asarray(q0).ndim >= 2 else int(np.asarray(q0).size // 6)
        elif _get_field(samples, "T_m2c") is not None:
            n = int(np.asarray(_get_field(samples, "T_m2c")).reshape(-1, 4, 4).shape[0])
        if n <= 0:
            raise ValueError("samples contain no usable rows")
        recs = []
        for i in range(n):
            rec = {}
            for key in (
                "q6", "T_m2c", "corners_px", "obj_pts", "K", "D",
                "axis_tag", "sweep_dir", "plane_n_cam", "plane_d_cam",
                "plane_res_mm", "plane_n_inliers", "wall_ts", "T_g2b", "dq_deg",
            ):
                v = _get_field(samples, key)
                if v is None:
                    continue
                try:
                    arr = np.asarray(v)
                except Exception:
                    continue
                if key in ("K", "D"):
                    rec[key] = arr
                elif key == "obj_pts":
                    if arr.ndim == 3 and arr.shape[0] == n and arr.shape[1:] == (4, 3):
                        rec[key] = arr[i]
                    else:
                        rec[key] = arr
                elif arr.ndim == 0:
                    rec[key] = arr.item()
                elif arr.shape[0] == n:
                    rec[key] = arr[i]
            recs.append(rec)
        records = recs
    if records is None:
        raise TypeError(f"unsupported samples type: {type(samples)!r}")
    if not records:
        raise ValueError("samples contain no records")

    out: dict[str, Any] = {
        "q6": [], "T_m2c": [], "corners_px": [], "axis_tag": [], "sweep_dir": [],
        "plane_n_cam": [], "plane_d_cam": [], "plane_res_mm": [], "wall_ts": [],
        "T_g2b": [], "board_id": [],
    }
    obj_pts = None
    K = None
    D = None
    for rec in records:
        q6 = np.asarray(rec.get("q6"), dtype=np.float64).reshape(-1)
        Tm = np.asarray(rec.get("T_m2c"), dtype=np.float64).reshape(4, 4)
        if q6.size != 6 or not np.all(np.isfinite(q6)) or not np.all(np.isfinite(Tm)):
            continue
        out["q6"].append(q6)
        out["T_m2c"].append(Tm)
        out["axis_tag"].append(rec.get("axis_tag"))
        bid = rec.get("board_id")
        out["board_id"].append("0" if bid is None or str(bid).strip() == "" else str(bid))
        try:
            out["sweep_dir"].append(int(round(float(rec.get("sweep_dir", 0) or 0))))
        except (TypeError, ValueError):
            out["sweep_dir"].append(0)
        cp = rec.get("corners_px")
        out["corners_px"].append(np.asarray(cp, dtype=np.float64).reshape(4, 2) if cp is not None else None)
        pn = rec.get("plane_n_cam")
        pd_ = rec.get("plane_d_cam")
        pn_a = np.asarray(pn, dtype=np.float64).reshape(3) if pn is not None else None
        pd_a = np.asarray(pd_, dtype=np.float64).reshape(-1) if pd_ is not None else None
        if pn_a is not None and pd_a is not None and pd_a.size == 1 and np.all(np.isfinite(pn_a)) and np.isfinite(pd_a[0]):
            out["plane_n_cam"].append(pn_a)
            out["plane_d_cam"].append(float(pd_a[0]))
            pr = rec.get("plane_res_mm")
            try:
                out["plane_res_mm"].append(float(pr))
            except (TypeError, ValueError):
                out["plane_res_mm"].append(float("nan"))
        else:
            out["plane_n_cam"].append(None)
            out["plane_d_cam"].append(None)
            out["plane_res_mm"].append(None)
        wt = rec.get("wall_ts")
        try:
            out["wall_ts"].append(float(wt) if wt is not None else float("nan"))
        except (TypeError, ValueError):
            out["wall_ts"].append(float("nan"))
        tg = rec.get("T_g2b")
        out["T_g2b"].append(np.asarray(tg, dtype=np.float64).reshape(4, 4) if tg is not None else None)
        if obj_pts is None and rec.get("obj_pts") is not None:
            obj_pts = np.asarray(rec["obj_pts"], dtype=np.float64).reshape(4, 3)
        if K is None and rec.get("K") is not None:
            K = np.asarray(rec["K"], dtype=np.float64).reshape(3, 3)
        if D is None and rec.get("D") is not None:
            D = np.asarray(rec["D"], dtype=np.float64).reshape(-1)

    n = len(out["q6"])
    if n == 0:
        raise ValueError("no valid samples after coercion")

    def _stack_or_none(key: str, shape):
        vals = out[key]
        if all(v is None for v in vals):
            return None
        arr = np.full((n,) + tuple(shape), np.nan, dtype=np.float64)
        for i, v in enumerate(vals):
            if v is not None:
                arr[i] = v
        return arr

    corners = _stack_or_none("corners_px", (4, 2))
    pn = _stack_or_none("plane_n_cam", (3,))
    pd_ = _stack_or_none("plane_d_cam", ())
    pr = _stack_or_none("plane_res_mm", ())
    wt = _stack_or_none("wall_ts", ())
    tg = _stack_or_none("T_g2b", (4, 4))
    corners = None if corners is not None and not np.any(np.isfinite(corners)) else corners
    return {
        "q6": np.stack(out["q6"]).astype(np.float64),
        "T_m2c": np.stack(out["T_m2c"]).astype(np.float64),
        "corners_px": corners,
        "obj_pts": obj_pts,
        "K": K,
        "D": D,
        "axis_tag": out["axis_tag"],
        "sweep_dir": np.asarray(out["sweep_dir"], dtype=np.int64),
        "plane_n_cam": pn,
        "plane_d_cam": pd_,
        "plane_res_mm": pr,
        "wall_ts": wt,
        "T_g2b": tg,
        "board_id": out["board_id"],
    }


def _se3_delta(j: int, eps: float) -> np.ndarray:
    """6 维局部参数扰动 -> 右乘 SE3 增量（j<3 旋转轴，j>=3 平移轴）。"""
    T = np.eye(4, dtype=np.float64)
    if j < 3:
        rv = np.zeros(3)
        rv[j] = float(eps)
        T[:3, :3] = cv2.Rodrigues(rv)[0]
    else:
        T[:3, 3][j - 3] = float(eps)
    return T


def _se3_from_vec6(v: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = cv2.Rodrigues(np.asarray(v[:3], dtype=np.float64))[0]
    T[:3, 3] = np.asarray(v[3:6], dtype=np.float64)
    return T


def _se3_log_rt(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """近单位 SE3 -> (平移 m, 旋转矢量 rad)（一阶近似，供残差/代价使用）。"""
    t = np.asarray(T[:3, 3], dtype=np.float64).copy()
    rvec = cv2.Rodrigues(np.asarray(T[:3, :3], dtype=np.float64))[0].reshape(3)
    return t, rvec


def _placement_homogeneous(robot_model: Any, q6: np.ndarray, frame: str) -> np.ndarray:
    T = robot_model.placement(np.asarray(q6, dtype=np.float64), frame)
    H = getattr(T, "homogeneous", None)
    if H is not None:
        return np.asarray(H, dtype=np.float64)
    return np.asarray(T, dtype=np.float64)


def _fk_batch(robot_model: Any, q6_arr: np.ndarray, dq: np.ndarray, tcp_frame: str) -> np.ndarray:
    q = np.asarray(q6_arr, dtype=np.float64).reshape(-1, 6)
    dqv = np.asarray(dq, dtype=np.float64).reshape(6)
    out = np.empty((len(q), 4, 4), dtype=np.float64)
    for i in range(len(q)):
        out[i] = _placement_homogeneous(robot_model, q[i] + dqv, tcp_frame)
    return out


class _JointOffsetProblem:
    """联合 ArUco 像素重投影 + Depth 桌面平面的 GN 优化问题。

    参数向量 = [dq_free(k), X_rot(3), X_trans(3), B_rot(3), B_trans(3)]，
    X=T_cam2gripper，B=T_marker2base；dq 只在 free_idx 上自由（其余钉 0）。
    """

    def __init__(
        self,
        data: dict[str, Any],
        robot_model: Any,
        free_idx: Sequence[int],
        *,
        tcp_frame: str = "gripper_end",
        plane_weight: float = 1.5,
        plane_lever_m: float = 0.4,
        min_plane_samples: int = 3,
        max_dq_rad: float = math.radians(15.0),
        clamp_px: float = 30.0,
        dq_prior_sigma_rad: float = math.radians(10.0),
    ) -> None:
        self.robot_model = robot_model
        self.tcp_frame = tcp_frame
        self.free_idx = tuple(int(i) for i in free_idx)
        self.q6 = np.asarray(data["q6"], dtype=np.float64).reshape(-1, 6)
        self.T_m2c = np.asarray(data["T_m2c"], dtype=np.float64).reshape(-1, 4, 4)
        self.n = len(self.q6)
        self.corners = data.get("corners_px")
        self.obj_pts = data.get("obj_pts")
        self.K = data.get("K")
        self.D = data.get("D")
        self.pn = data.get("plane_n_cam")
        self.pd = data.get("plane_d_cam")
        self.plane_weight = float(plane_weight)
        self.plane_lever_m = float(plane_lever_m)
        self.min_plane_samples = int(min_plane_samples)
        self.max_dq_rad = float(max_dq_rad)
        self.clamp_px = float(clamp_px)
        # dq 向 0 的弱高斯先验：单轴扫动数据本身欠定（常值关节偏置可被
        # X/B 部分吸收），holdout 留出多样性组时防 GN 冲到限幅。
        self.dq_prior_sigma_rad = float(dq_prior_sigma_rad)
        self.dq = np.zeros(6, dtype=np.float64)
        self.X = np.eye(4, dtype=np.float64)
        raw_bids = data.get("board_id")
        self.board_ids: list[str] = (
            [str(raw_bids[i]) for i in range(self.n)] if raw_bids is not None else ["0"] * self.n
        )
        uniq_b: list[str] = []
        for b in self.board_ids:
            if b not in uniq_b:
                uniq_b.append(b)
        self.unique_boards: list[str] = uniq_b or ["0"]
        self.Bs: dict[str, np.ndarray] = {
            b: np.eye(4, dtype=np.float64) for b in self.unique_boards
        }
        self.B = self.Bs[self.unique_boards[0]]
        self.has_plane = np.zeros(self.n, dtype=bool)
        if self.pn is not None and self.pd is not None:
            pn = np.asarray(self.pn, dtype=np.float64).reshape(self.n, 3)
            pd_ = np.asarray(self.pd, dtype=np.float64).reshape(self.n)
            self.has_plane = (
                np.all(np.isfinite(pn), axis=1)
                & np.isfinite(pd_)
                & (np.linalg.norm(pn, axis=1) > 1e-6)
            )
        self.use_px = (
            self.corners is not None
            and self.obj_pts is not None
            and self.K is not None
            and np.all(np.isfinite(np.asarray(self.corners)))
            and np.all(np.isfinite(np.asarray(self.obj_pts)))
        )

    def _active_boards(self, idx: Optional[np.ndarray]) -> tuple[str, ...]:
        if idx is None:
            return tuple(self.unique_boards)
        present = {self.board_ids[int(i)] for i in idx}
        return tuple(b for b in self.unique_boards if b in present)

    def fk_all(self) -> np.ndarray:
        return _fk_batch(self.robot_model, self.q6, self.dq, self.tcp_frame)

    def _plane_base(self, fk_sel: np.ndarray, sel: np.ndarray):
        """把各样本相机系平面变换到 base 系并求共识 (n_bar,p_bar)。"""
        if self.pn is None or self.pd is None:
            return None
        pn = np.asarray(self.pn, dtype=np.float64).reshape(self.n, 3)
        pd_ = np.asarray(self.pd, dtype=np.float64).reshape(self.n)
        nb_l: list[np.ndarray] = []
        pi_l: list[np.ndarray] = []
        for ii, si in enumerate(sel):
            if not self.has_plane[si]:
                continue
            T_cb = fk_sel[ii] @ self.X
            R = T_cb[:3, :3]
            t = T_cb[:3, 3]
            nb = R @ pn[si]
            db = float(pd_[si]) - float(nb @ t)
            ln = float(np.linalg.norm(nb))
            if ln < 1e-9:
                continue
            nb = nb / ln
            if nb[2] < 0.0:
                nb, db = -nb, -db
            nb_l.append(nb)
            pi_l.append(-db * nb)
        if len(nb_l) < self.min_plane_samples:
            return None
        NB = np.stack(nb_l)
        PI = np.stack(pi_l)
        n_bar = NB.mean(axis=0)
        n_bar = n_bar / max(float(np.linalg.norm(n_bar)), 1e-12)
        if n_bar[2] < 0.0:
            n_bar = -n_bar
        return NB, PI, n_bar, PI.mean(axis=0)

    def residuals(
        self,
        fk: Optional[np.ndarray] = None,
        idx: Optional[np.ndarray] = None,
        active_boards: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        sel = np.arange(self.n) if idx is None else np.asarray(idx, dtype=int)
        if fk is None:
            fk = self.fk_all()
        fk_s = fk[sel]
        parts: list[np.ndarray] = []
        if self.use_px:
            Xinv = _inv(self.X)
            K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
            D = None if self.D is None else np.asarray(self.D, dtype=np.float64).reshape(-1)
            corners = np.asarray(self.corners, dtype=np.float64).reshape(self.n, 4, 2)
            obj = np.asarray(self.obj_pts, dtype=np.float64).reshape(4, 3)
            eval_bs: dict[str, np.ndarray] = {}
            if active_boards is not None:
                act_set = set(active_boards)
                for bid in {self.board_ids[int(si)] for si in sel}:
                    if bid not in act_set and bid not in eval_bs:
                        sub = [k for k, si in enumerate(sel) if self.board_ids[int(si)] == bid]
                        try:
                            eval_bs[bid] = np.asarray(
                                per_sample_marker_errors(
                                    [fk_s[k] for k in sub],
                                    [self.T_m2c[int(sel[k])] for k in sub],
                                    self.X,
                                )[2],
                                dtype=np.float64,
                            )
                        except Exception:
                            eval_bs[bid] = self.Bs.get(bid, self.B)
            rpx = np.empty((len(sel) * 8,), dtype=np.float64)
            k = 0
            for ii, si in enumerate(sel):
                bid = self.board_ids[int(si)]
                B = eval_bs.get(bid, self.Bs.get(bid, self.B))
                T_b2c = Xinv @ _inv(fk_s[ii]) @ B
                px = _project(obj, T_b2c, K, D)
                e = (px - corners[si]).ravel()
                rpx[k:k + 8] = np.clip(e, -self.clamp_px, self.clamp_px)
                k += 8
            parts.append(rpx)
        plane = self._plane_base(fk_s, sel)
        if plane is not None:
            NB, PI, n_bar, p_bar = plane
            rp = np.empty((len(NB) * 4,), dtype=np.float64)
            lever_mm = self.plane_lever_m * 1000.0
            for m in range(len(NB)):
                rn = (NB[m] - n_bar) * lever_mm
                ro = np.array([float(n_bar @ (PI[m] - p_bar)) * 1000.0])
                rp[m * 4:m * 4 + 4] = np.concatenate([rn, ro]) * self.plane_weight
            parts.append(rp)
        if self.dq_prior_sigma_rad > 0.0 and len(self.free_idx):
            parts.append(self.dq[list(self.free_idx)] / self.dq_prior_sigma_rad)
        if not parts:
            return np.zeros(0, dtype=np.float64)
        return np.concatenate(parts)

    def _numeric_jacobian(
        self,
        idx: Optional[np.ndarray],
        fk: np.ndarray,
        active_boards: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        r0 = self.residuals(fk=fk, idx=idx)
        k = len(self.free_idx)
        nb = len(active_boards)
        P = k + 6 + 6 * nb
        J = np.empty((r0.size, P), dtype=np.float64)
        eps_dq = 1e-6
        eps_se3 = 1e-7
        for a, j in enumerate(self.free_idx):
            old = self.dq[j]
            self.dq[j] = old + eps_dq
            fk_p = self.fk_all()
            self.dq[j] = old
            J[:, a] = (self.residuals(fk=fk_p, idx=idx) - r0) / eps_dq
        for a in range(6):
            dT = _se3_delta(a, eps_se3)
            Xb = self.X.copy()
            self.X = Xb @ dT
            J[:, k + a] = (self.residuals(fk=fk, idx=idx) - r0) / eps_se3
            self.X = Xb
        for bi, bname in enumerate(active_boards):
            Bb = self.Bs[bname].copy()
            col0 = k + 6 + bi * 6
            for a in range(6):
                dT = _se3_delta(a, eps_se3)
                self.Bs[bname] = Bb @ dT
                J[:, col0 + a] = (self.residuals(fk=fk, idx=idx) - r0) / eps_se3
            self.Bs[bname] = Bb
        return r0, J

    def fit(self, idx: Optional[np.ndarray] = None, *, iters: int = 25, damping: float = 1e-4) -> dict[str, Any]:
        k = len(self.free_idx)
        active = self._active_boards(idx)
        nb = len(active)
        P = k + 6 + 6 * nb
        n_it = 0
        r = np.zeros(0)
        J = np.zeros((0, P))
        # best-iterate 跟踪：GN 在欠定 fold 上可能发散，始终返回历史最优点。
        best_cost = float("inf")
        best_state: Optional[tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]] = None
        for it in range(int(iters)):
            n_it = it + 1
            fk = self.fk_all()
            r, J = self._numeric_jacobian(idx, fk, active)
            if r.size == 0:
                break
            cost = float(r @ r)
            if cost < best_cost:
                best_cost = cost
                best_state = (
                    self.dq.copy(),
                    self.X.copy(),
                    {b: m.copy() for b, m in self.Bs.items()},
                )
            H = J.T @ J + float(damping) * np.eye(P)
            try:
                step = -np.linalg.solve(H, J.T @ r)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)) or float(np.linalg.norm(step)) > 0.5:
                break
            for a, j in enumerate(self.free_idx):
                self.dq[j] = float(np.clip(self.dq[j] + step[a], -self.max_dq_rad, self.max_dq_rad))
            self.X = self.X @ _se3_from_vec6(step[k:k + 6])
            for bi, bname in enumerate(active):
                s0 = k + 6 + bi * 6
                self.Bs[bname] = self.Bs[bname] @ _se3_from_vec6(step[s0:s0 + 6])
            self.B = self.Bs[self.unique_boards[0]]
            if float(np.linalg.norm(step)) < 1e-10:
                break
        fk = self.fk_all()
        r, J = self._numeric_jacobian(idx, fk, active)
        final_cost = float(r @ r) if r.size else float("inf")
        if best_state is not None and final_cost > best_cost:
            self.dq = best_state[0].copy()
            self.X = best_state[1].copy()
            self.Bs = {b: m.copy() for b, m in best_state[2].items()}
            self.B = self.Bs[self.unique_boards[0]]
            fk = self.fk_all()
            r, J = self._numeric_jacobian(idx, fk, active)
        return {"r": r, "J": J, "iters": n_it, "active_boards": active}


def _init_xb_for_problem(
    problem_data: dict[str, Any],
    robot_model: Any,
    idx: Optional[np.ndarray],
    tcp_frame: str,
    T_hand_eye0: Optional[np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """用 dq=0 的线性手眼解 + 按 board_id 分组求 marker 位姿中位数初始化 X 与 Bs。"""
    q6 = problem_data["q6"]
    Tm = problem_data["T_m2c"]
    bids = problem_data.get("board_id") or ["0"] * len(q6)
    sel = np.arange(len(q6)) if idx is None else np.asarray(idx, dtype=int)
    T_list = _fk_batch(robot_model, q6[sel], np.zeros(6), tcp_frame)

    by_board: dict[str, list[int]] = {}
    for pos_i, si in enumerate(sel):
        by_board.setdefault(str(bids[int(si)]), []).append(pos_i)
    main_bid = max(by_board, key=lambda b: len(by_board[b])) if by_board else "0"
    main_pos = by_board.get(main_bid, list(range(len(sel))))
    T_main = [T_list[k] for k in main_pos]
    Tm_main = [Tm[int(sel[k])] for k in main_pos]

    X0 = None
    try:
        res = solve_and_refine_hand_eye(
            T_main, Tm_main, min_samples=max(3, min(8, len(main_pos)))
        )
        if res.get("T_result") is not None:
            X0 = np.asarray(res["T_result"], dtype=np.float64)
    except Exception:
        X0 = None
    if X0 is None and T_hand_eye0 is not None:
        X0 = np.asarray(T_hand_eye0, dtype=np.float64)
    if X0 is None:
        raise ValueError("hand-eye init failed: need >=2 samples or T_hand_eye0")

    Bs0: dict[str, np.ndarray] = {}
    uniq_all: list[str] = []
    for b in bids:
        if str(b) not in uniq_all:
            uniq_all.append(str(b))
    for bid in (uniq_all or ["0"]):
        pos_list = by_board.get(bid)
        if pos_list:
            Tb = [T_list[k] for k in pos_list]
            Tmb = [Tm[int(sel[k])] for k in pos_list]
        else:
            all_b = [i for i in range(len(q6)) if str(bids[i]) == bid]
            Tb = _fk_batch(robot_model, q6[all_b], np.zeros(6), tcp_frame)
            Tmb = [Tm[i] for i in all_b]
        try:
            per = per_sample_marker_errors(list(Tb), list(Tmb), X0)
            Bs0[bid] = np.asarray(per[2], dtype=np.float64)
        except Exception:
            Bs0[bid] = np.eye(4, dtype=np.float64)
    return X0, Bs0


def _holdout_groups(axis_tags: list[Any], max_groups: int = 6) -> tuple[list[str], list[str]]:
    labels: list[str] = []
    for t in axis_tags:
        if t is None or str(t).strip() == "":
            labels.append("wide")
        else:
            labels.append(str(t))
    uniq: list[str] = []
    for l in labels:
        if l not in uniq:
            uniq.append(l)
    if len(uniq) <= int(max_groups):
        return labels, uniq
    counts = {u: labels.count(u) for u in uniq}
    keep = sorted(uniq, key=lambda u: (-counts[u], uniq.index(u)))[: int(max_groups) - 1]
    keep_set = set(keep)
    out_labels = [l if l in keep_set else "other" for l in labels]
    out_uniq = keep + (["other"] if any(l == "other" for l in out_labels) else [])
    if "other" not in out_uniq and any(l == "other" for l in out_labels):
        out_uniq.append("other")
    # 保证 uniq 顺序稳定且包含全部标签
    final_uniq: list[str] = []
    for l in out_labels:
        if l not in final_uniq:
            final_uniq.append(l)
    return out_labels, final_uniq


def solve_joint_offset_and_hand_eye(
    samples: Any,
    robot_model: Any,
    *,
    T_hand_eye0: Optional[np.ndarray] = None,
    structures: Optional[Sequence[tuple[str, Sequence[int]]]] = None,
    tcp_frame: str = "gripper_end",
    plane_weight: float = 1.5,
    plane_lever_m: float = 0.4,
    min_plane_samples: int = 3,
    max_dq_deg: float = 15.0,
    holdout: bool = True,
    max_folds: int = 6,
    parsimony_tol: float = 0.03,
    iters: int = 25,
    damping: float = 1e-4,
    clamp_px: float = 30.0,
    max_rms_px: float = 2.5,
    min_samples: int = 8,
    dq_prior_sigma_deg: float = 10.0,
) -> dict[str, Any]:
    """联合求解视觉关节零偏 dq 与手眼外参 X（+ marker 位姿 B）。

    流程：把 samples 归一化 -> 依次对 5 组候选结构做「留一组交叉验证」
    （分组按 axis_tag；无标签按连续块近似）-> 选 holdout 代价最低且更简的
    结构 -> 全量数据精修 -> 输出推荐模型、各轴 q_offset_deg、不确定度、
    T_hand_eye 与验收结论。绝不覆写生产 hand_eye.npz。
    """
    data = _joint_offset_samples_dict(samples)
    n = len(data["q6"])
    reject: list[str] = []
    if n < int(min_samples):
        reject.append(f"samples={n} < min_samples={int(min_samples)}")
    structs = list(structures) if structures is not None else [
        (name, tuple(idx)) for name, idx in JOINT_OFFSET_STRUCTURES
    ]
    max_dq_rad = math.radians(float(max_dq_deg))

    labels, groups = _holdout_groups(data["axis_tag"], max_groups=int(max_folds))
    group_idx = {g: np.array([i for i, l in enumerate(labels) if l == g], dtype=int) for g in groups}
    n_plane = int(np.count_nonzero(np.all(np.isfinite(data["plane_n_cam"]), axis=1))) if data["plane_n_cam"] is not None else 0

    def _fit_structure(name: str, free: tuple[int, ...], train_idx: Optional[np.ndarray]):
        prob = _JointOffsetProblem(
            data, robot_model, free,
            tcp_frame=tcp_frame, plane_weight=plane_weight,
            plane_lever_m=plane_lever_m, min_plane_samples=min_plane_samples,
            max_dq_rad=max_dq_rad, clamp_px=clamp_px,
            dq_prior_sigma_rad=math.radians(float(dq_prior_sigma_deg)),
        )
        try:
            X0, Bs0 = _init_xb_for_problem(data, robot_model, train_idx, tcp_frame, T_hand_eye0)
        except Exception as exc:
            return {"name": name, "free": free, "ok": False, "error": str(exc)}
        prob.X = X0
        prob.Bs = {b: m.copy() for b, m in Bs0.items()}
        prob.B = prob.Bs[prob.unique_boards[0]]
        out = prob.fit(idx=train_idx, iters=int(iters), damping=float(damping))
        r = out["r"]
        n_sel = len(train_idx) if train_idx is not None else n
        n_px = n_sel * 8 if prob.use_px else 0
        rms_px = float(math.sqrt(float(np.mean(r[:n_px].reshape(-1, 8) ** 2)))) if n_px and r.size >= n_px else float("nan")
        n_prior = len(free) if prob.dq_prior_sigma_rad > 0.0 else 0
        plane_end = r.size - n_prior if n_prior and r.size >= n_prior else r.size
        plane_part = r[n_px:plane_end] if plane_end > n_px else np.zeros(0, dtype=np.float64)
        plane_rms = float(math.sqrt(float(np.mean(plane_part ** 2)))) if plane_part.size else float("nan")
        return {
            "name": name, "free": free, "ok": True, "prob": prob,
            "r": r, "J": out["J"], "iters": out["iters"],
            "dq": prob.dq.copy(), "X": prob.X.copy(), "B": prob.B.copy(),
            "Bs": {b: m.copy() for b, m in prob.Bs.items()},
            "active_boards": out.get("active_boards"),
            "rms_px": rms_px, "plane_rms": plane_rms,
        }

    # ---- holdout：每组结构在每个分组上留出验证 ----
    holdout_cost: dict[str, float] = {}
    struct_rms: dict[str, Optional[float]] = {}
    fold_dq: dict[str, list[np.ndarray]] = {name: [] for name, _ in structs}
    do_holdout = bool(holdout) and len(groups) >= 2
    for name, free in structs:
        costs: list[float] = []
        if do_holdout:
            for g in groups:
                eval_idx = group_idx[g]
                if len(eval_idx) == 0:
                    continue
                mask = np.ones(n, dtype=bool)
                mask[eval_idx] = False
                train_idx = np.nonzero(mask)[0]
                if len(train_idx) < int(min_samples):
                    continue
                fit = _fit_structure(name, free, train_idx)
                if not fit.get("ok"):
                    continue
                r_ev = fit["prob"].residuals(idx=eval_idx, active_boards=fit.get("active_boards"))
                if r_ev.size:
                    costs.append(float(np.mean(r_ev ** 2)))
                fold_dq[name].append(fit["prob"].dq.copy())
        fit_all = _fit_structure(name, free, None)
        if not fit_all.get("ok"):
            holdout_cost[name] = float("inf")
            struct_rms[name] = None
            continue
        struct_rms[name] = fit_all.get("rms_px")
        if do_holdout and costs:
            # 中位数聚合：单轴扫动留出 wide/merged 等多样性组时训练集欠定，
            # 该折对所有结构都给出巨大代价；均值会被它淹没真实结构差异。
            holdout_cost[name] = float(np.median(costs))
        else:
            r_all = fit_all["r"]
            holdout_cost[name] = float(np.mean(r_all ** 2)) if r_all.size else float("inf")

    # ---- 结构选择：holdout 代价最低；3% 内取自由参数更少者 ----
    finite = {k: v for k, v in holdout_cost.items() if np.isfinite(v)}
    if not finite:
        return {
            "accepted": False, "reject_reasons": reject + ["all structures failed to fit"],
            "recommended": None, "n_samples": n, "n_plane_samples": n_plane,
            "groups": groups, "holdout": do_holdout,
        }
    best_cost = min(finite.values())
    candidates = [k for k, v in finite.items() if v <= best_cost * (1.0 + float(parsimony_tol))]
    struct_map = {name: tuple(f) for name, f in structs}
    recommended = min(candidates, key=lambda nm: (len(struct_map.get(nm, ())), list(finite).index(nm)))
    best = _fit_structure(recommended, struct_map[recommended], None)
    if not best.get("ok"):
        return {
            "accepted": False, "reject_reasons": reject + [f"recommended {recommended} refit failed"],
            "recommended": recommended, "n_samples": n, "n_plane_samples": n_plane,
            "groups": groups, "holdout": do_holdout,
        }

    dq = best["dq"]
    dq_deg = np.degrees(dq)
    X = best["X"]
    B = best["B"]
    J = best["J"]
    r = best["r"]

    # ---- 不确定度：数值 Jacobian -> 协方差（dq 对角元），叠加 fold 散布 ----
    q_std_deg = np.zeros(6, dtype=np.float64)
    if J.size and J.shape[0] > J.shape[1]:
        try:
            dof = max(1, J.shape[0] - J.shape[1])
            sigma2 = float(r @ r) / dof
            cov = sigma2 * np.linalg.pinv(J.T @ J)
            k = len(best["free"])
            for a, j in enumerate(best["free"]):
                q_std_deg[j] = math.degrees(math.sqrt(max(float(cov[a, a]), 0.0)))
        except Exception:
            pass
    fold_std = np.zeros(6, dtype=np.float64)
    fd = fold_dq.get(recommended, [])
    if fd:
        arr = np.stack(fd)
        fold_std = np.degrees(np.std(arr, axis=0)) if arr.ndim == 2 else np.zeros(6)
        # fold_dq 存的是全 6 维 dq；free 外为 0
        for a, j in enumerate(best["free"]):
            q_std_deg[j] = math.hypot(q_std_deg[j], fold_std[j])

    # ---- 平面一致性指标（推荐模型下）----
    plane_spread_mm = None
    plane_tilt_deg = None
    try:
        fk_all = _fk_batch(robot_model, data["q6"], dq, tcp_frame)
        pn = np.asarray(data["plane_n_cam"], dtype=np.float64).reshape(n, 3)
        pd_ = np.asarray(data["plane_d_cam"], dtype=np.float64).reshape(n)
        has = np.all(np.isfinite(pn), axis=1) & np.isfinite(pd_)
        if int(np.count_nonzero(has)) >= int(min_plane_samples):
            nb_l, pi_l = [], []
            for i in np.nonzero(has)[0]:
                T_cb = fk_all[i] @ X
                nb = T_cb[:3, :3] @ pn[i]
                db = float(pd_[i]) - float(nb @ T_cb[:3, 3])
                ln = float(np.linalg.norm(nb))
                if ln < 1e-9:
                    continue
                nb = nb / ln
                if nb[2] < 0:
                    nb, db = -nb, -db
                nb_l.append(nb)
                pi_l.append(-db * nb)
            if len(nb_l) >= int(min_plane_samples):
                NB = np.stack(nb_l)
                PI = np.stack(pi_l)
                n_bar = NB.mean(axis=0)
                n_bar = n_bar / max(float(np.linalg.norm(n_bar)), 1e-12)
                ang = [math.degrees(math.acos(float(np.clip(n_bar @ nb, -1, 1)))) for nb in NB]
                plane_tilt_deg = float(np.median(ang)) if ang else None
                offs = [abs(float(n_bar @ (pi - PI.mean(axis=0)))) * 1000.0 for pi in PI]
                plane_spread_mm = float(np.median(offs)) if offs else None
    except Exception:
        pass

    # ---- 验收 ----
    if reject:
        pass
    elif not np.all(np.isfinite(dq)) or not np.all(np.isfinite(X)):
        reject.append("non-finite dq or T_hand_eye")
    elif float(np.max(np.abs(dq_deg))) > float(max_dq_deg) + 1e-6:
        reject.append(f"|q_offset| max {float(np.max(np.abs(dq_deg))):.2f} deg > ±{max_dq_deg} deg fail-closed")
    rms_px = best["rms_px"]
    if not (rms_px == rms_px):  # NaN
        reject.append("rms_px is NaN (no reprojection residuals)")
    elif rms_px > float(max_rms_px):
        reject.append(f"rms_px={rms_px:.3f} > {max_rms_px}")

    struct_report = {}
    for name, _free in structs:
        struct_report[name] = {
            "holdout_cost": float(holdout_cost.get(name, float("inf"))),
            "rms_px": struct_rms.get(name),
        }
    struct_report[recommended]["rms_px"] = rms_px

    return {
        "accepted": len(reject) == 0,
        "reject_reasons": reject,
        "recommended": recommended,
        "q_offset_deg": dq_deg.tolist(),
        "q_offset_std_deg": q_std_deg.tolist(),
        "fold_q_offset_deg": {nm: [np.degrees(d).tolist() for d in arr] for nm, arr in fold_dq.items() if arr},
        "T_hand_eye": X.tolist(),
        "T_board2base": B.tolist(),
        "T_boards2base": {bid: Bm.tolist() for bid, Bm in best["Bs"].items()},
        "n_boards": len(best["Bs"]),
        "rms_px": rms_px,
        "plane_rms": best["plane_rms"],
        "plane_spread_mm": plane_spread_mm,
        "plane_tilt_spread_deg": plane_tilt_deg,
        "n_samples": n,
        "n_plane_samples": n_plane,
        "n_px_samples": int(np.count_nonzero(np.all(np.isfinite(np.asarray(data["corners_px"])), axis=(1, 2)))) if data["corners_px"] is not None else 0,
        "groups": groups,
        "holdout": do_holdout,
        "holdout_cost": {k: float(v) for k, v in holdout_cost.items()},
        "structures": struct_report,
        "iters": best["iters"],
        "max_dq_deg": float(max_dq_deg),
        "plane_weight": float(plane_weight),
        "plane_lever_m": float(plane_lever_m),
    }


def diagnose_handeye_zero_offset(
    samples: Any,
    robot_model: Any,
    *,
    T_hand_eye0: Optional[np.ndarray] = None,
    max_abs_dq_warn_deg: float = 1.0,
    max_board_z_warn_mm: float = 5.0,
) -> dict[str, Any]:
    """只读零偏防呆体检（20261130-02 T2）：不改 T_result、不碰电机。

    分三次独立调用 solve_joint_offset_and_hand_eye（holdout=False），
    依次求解 dq0 / j3_j4 / dq2_5 结构并比较：若 J3/J4 零偏方向相反、
    幅值相当且和值远小于单项，判定反向伪抵消——常规标定的角点残差被
    J3+J4 俯仰相消掩盖，必须靠深度平面/独立结构对比才能看见。
    返回诊断字典；任何异常都返回 {"ok": False, "error": ...}。"""
    try:
        res_dq0 = solve_joint_offset_and_hand_eye(
            samples, robot_model, T_hand_eye0=T_hand_eye0,
            structures=[("dq0", ())], holdout=False,
        )
        res_j34 = solve_joint_offset_and_hand_eye(
            samples, robot_model, T_hand_eye0=T_hand_eye0,
            structures=[("j3_j4", (2, 3))], holdout=False,
        )
        res_dq25 = solve_joint_offset_and_hand_eye(
            samples, robot_model, T_hand_eye0=T_hand_eye0,
            structures=[("dq2_5", (1, 2, 3, 4))], holdout=False,
        )

        def _board_z_mm(res: dict[str, Any]) -> Optional[float]:
            try:
                return float(np.asarray(res["T_board2base"], dtype=np.float64)[2, 3] * 1000.0)
            except Exception:
                return None

        dq_j34 = np.asarray(res_j34.get("q_offset_deg") or [0.0] * 6, dtype=np.float64).reshape(-1)
        dq_dq25 = np.asarray(res_dq25.get("q_offset_deg") or [0.0] * 6, dtype=np.float64).reshape(-1)
        board_z_mm = _board_z_mm(res_dq0)
        dq3, dq4 = float(dq_j34[2]), float(dq_j34[3])
        pseudo_cancel = bool(
            dq3 * dq4 < 0.0
            and min(abs(dq3), abs(dq4)) >= float(max_abs_dq_warn_deg)
            and abs(dq3 + dq4) <= 0.6 * max(abs(dq3), abs(dq4))
        )

        warnings: list[str] = []
        if board_z_mm is not None and abs(board_z_mm) > float(max_board_z_warn_mm):
            warnings.append(
                f"零偏体检预警：dq0 求解桌面高度 board_z={board_z_mm:+.1f} mm，"
                f"超过 ±{float(max_board_z_warn_mm):.0f} mm——关节零点或手眼外参存在系统性偏差，"
                "建议核对机械零位后重标手眼。"
            )
        for j, dqj in enumerate(dq_dq25):
            if abs(float(dqj)) >= float(max_abs_dq_warn_deg):
                hint = "提高" if dqj > 0 else "降低"
                warnings.append(
                    f"零偏体检提示：同一物理姿态下 J{j + 1} 读数应{hint} {abs(float(dqj)):.2f}°"
                    f"（dq2_5 结构解出 dq={float(dqj):+.2f}°，残差 "
                    f"{float(res_dq25.get('rms_px') or float('nan')):.2f} px）。"
                )
        if pseudo_cancel:
            warnings.append(
                f"零偏体检预警：检出 J3/J4 反向伪抵消 J3 {dq3:+.2f}° / J4 {dq4:+.2f}°"
                "（方向相反、幅值相当，角点残差相互掩盖）——大转腕姿态会放大真实错位，"
                "务必按上方提示核对 J3/J4 机械零点。"
            )

        return {
            "ok": True,
            "board_z_mm": board_z_mm,
            "dq_j3_j4_deg": dq_j34.tolist(),
            "dq2_5_deg": dq_dq25.tolist(),
            "rms_dq0_px": res_dq0.get("rms_px"),
            "rms_j3_j4_px": res_j34.get("rms_px"),
            "rms_dq2_5_px": res_dq25.get("rms_px"),
            "accepted_dq0": bool(res_dq0.get("accepted")),
            "pseudo_cancel_j3_j4": pseudo_cancel,
            "warnings": warnings,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _estimate_pair_backlash_rad(
    robot_model: Any,
    T_hand_eye: np.ndarray,
    tcp_frame: str,
    q_f: np.ndarray,
    q_r: np.ndarray,
    axis_idx: int,
    D_obs: np.ndarray,
    *,
    span_deg: float = 3.0,
    n_scan: int = 121,
    lever_m: float = 0.3,
) -> tuple[float, float]:
    """对单个正/反停位对做标量背隙扫描：true_offset(dir)=dir*b/2。

    返回 (best_b_rad, best_cost)。b>0 表示正向逼近停位在关节正向侧。
    """
    q_f = np.asarray(q_f, dtype=np.float64).reshape(6)
    q_r = np.asarray(q_r, dtype=np.float64).reshape(6)
    X = np.asarray(T_hand_eye, dtype=np.float64)
    e = np.zeros(6, dtype=np.float64)
    bs = np.linspace(-math.radians(float(span_deg)), math.radians(float(span_deg)), int(n_scan))
    best_b = 0.0
    best_cost = float("inf")
    for b in bs:
        qf = q_f.copy()
        qr = q_r.copy()
        qf[axis_idx] += 0.5 * float(b)
        qr[axis_idx] -= 0.5 * float(b)
        Cf = _placement_homogeneous(robot_model, qf, tcp_frame) @ X
        Cr = _placement_homogeneous(robot_model, qr, tcp_frame) @ X
        D_pred = _inv(Cf) @ Cr
        E = _inv(D_pred) @ D_obs
        t, w = _se3_log_rt(E)
        cost = float(t @ t + (lever_m * w) @ (lever_m * w))
        if cost < best_cost:
            best_cost = cost
            best_b = float(b)
    return best_b, best_cost


def analyze_single_axis_backlash(
    samples: Any,
    *,
    robot_model: Any = None,
    T_hand_eye: Optional[np.ndarray] = None,
    tcp_frame: str = "gripper_end",
    q_tol_deg: float = 0.5,
    backlash_span_deg: float = 3.0,
    lever_m: float = 0.3,
) -> dict[str, Any]:
    """单轴正反往返滞回/背隙体检（纯软件，不动电机）。

    对每条 axis_tag 轴：把同轴样本按 q6[axis] 聚类成停位，每个同时含
    sweep_dir=+1/-1 的停位构成一对；对每对计算
      - 相机系刚体差 rot_deg / trans_mm（T_fwd @ inv(T_rev) 的 SE3 角/位移）
      - Depth 桌面平面法向差 deg / 偏距差 mm（两侧都有平面时）
      - 若给 robot_model+T_hand_eye：标量扫描估计等效关节背隙 deg
    返回逐轴汇总（median/max）+ 逐对明细。
    """
    data = _joint_offset_samples_dict(samples)
    q6 = data["q6"]
    Tm = data["T_m2c"]
    pn = data.get("plane_n_cam")
    pd_ = data.get("plane_d_cam")
    wt = data.get("wall_ts")
    dirs = data["sweep_dir"]
    n = len(q6)

    # ---- 归组：axis_idx -> list[record] ----
    axis_recs: dict[int, list[dict[str, Any]]] = {}
    for i in range(n):
        ai = _axis_tag_to_idx(data["axis_tag"][i])
        if ai is None:
            continue
        rec = {
            "i": i,
            "q6": q6[i],
            "T": Tm[i],
            "dir": int(dirs[i]),
            "wall_ts": float(wt[i]) if wt is not None and np.isfinite(wt[i]) else float(i),
            "pn": None if pn is None else pn[i],
            "pd": None if pd_ is None else float(pd_[i]),
        }
        axis_recs.setdefault(ai, []).append(rec)

    q_tol = math.radians(float(q_tol_deg))
    axes_out: dict[str, Any] = {}
    for ai in sorted(axis_recs):
        recs = sorted(axis_recs[ai], key=lambda r: (r["q6"][ai], r["wall_ts"]))
        # 聚类：相邻 q6[ai] 差 < q_tol 视为同一停位
        clusters: list[list[dict[str, Any]]] = []
        for r in recs:
            if clusters and abs(float(r["q6"][ai] - clusters[-1][-1]["q6"][ai])) <= q_tol:
                clusters[-1].append(r)
            else:
                clusters.append([r])
        pairs: list[dict[str, Any]] = []
        for cl in clusters:
            fwd = sorted([r for r in cl if r["dir"] > 0], key=lambda r: r["wall_ts"])
            rev = sorted([r for r in cl if r["dir"] < 0], key=lambda r: r["wall_ts"])
            if not fwd or not rev:
                continue
            m = min(len(fwd), len(rev))
            for a in range(m):
                rf, rr = fwd[a], rev[a]
                T_f, T_r = rf["T"], rr["T"]
                D_obs = T_f @ _inv(T_r)
                t, w = _se3_log_rt(D_obs)
                rot_deg = float(math.degrees(float(np.linalg.norm(w))))
                trans_mm = float(np.linalg.norm(t) * 1000.0)
                pair = {
                    "q_stop_deg": float(math.degrees(0.5 * (float(rf["q6"][ai]) + float(rr["q6"][ai])))),
                    "axis": ai,
                    "dir_f": int(rf["dir"]),
                    "dir_r": int(rr["dir"]),
                    "rot_deg": rot_deg,
                    "trans_mm": trans_mm,
                    "n_fwd": len(fwd),
                    "n_rev": len(rev),
                    "backlash_deg": None,
                    "plane_normal_deg": None,
                    "plane_offset_mm": None,
                }
                # Depth 平面一致性
                if rf["pn"] is not None and rr["pn"] is not None and rf["pd"] is not None and rr["pd"] is not None:
                    nf = np.asarray(rf["pn"], dtype=np.float64)
                    nr = np.asarray(rr["pn"], dtype=np.float64)
                    nf = nf / max(float(np.linalg.norm(nf)), 1e-12)
                    nr = nr / max(float(np.linalg.norm(nr)), 1e-12)
                    pair["plane_normal_deg"] = float(math.degrees(math.acos(float(np.clip(abs(float(nf @ nr)), -1.0, 1.0)))))
                    pair["plane_offset_mm"] = float(abs(float(rf["pd"]) - float(rr["pd"]))) * 1000.0
                # 关节等效背隙（需要模型）
                if robot_model is not None and T_hand_eye is not None:
                    q_fm = np.mean([fwd[k]["q6"] for k in range(len(fwd))], axis=0)
                    q_rm = np.mean([rev[k]["q6"] for k in range(len(rev))], axis=0)
                    try:
                        b, cost = _estimate_pair_backlash_rad(
                            robot_model, np.asarray(T_hand_eye, dtype=np.float64),
                            tcp_frame, q_fm, q_rm, ai, D_obs,
                            span_deg=float(backlash_span_deg), lever_m=float(lever_m),
                        )
                        pair["backlash_deg"] = float(math.degrees(b))
                        pair["backlash_cost"] = float(cost)
                    except Exception:
                        pass
                pairs.append(pair)

        def _med(key: str):
            vals = [p[key] for p in pairs if p.get(key) is not None]
            return float(np.median(vals)) if vals else None

        def _mx(key: str):
            vals = [p[key] for p in pairs if p.get(key) is not None]
            return float(np.max(vals)) if vals else None

        axes_out[f"J{ai + 1}"] = {
            "axis_idx": ai,
            "n_samples": len(recs),
            "n_pairs": len(pairs),
            "hysteresis_rot_deg_median": _med("rot_deg"),
            "hysteresis_rot_deg_max": _mx("rot_deg"),
            "hysteresis_trans_mm_median": _med("trans_mm"),
            "hysteresis_trans_mm_max": _mx("trans_mm"),
            "backlash_deg_median": _med("backlash_deg"),
            "backlash_deg_max": _mx("backlash_deg"),
            "backlash_abs_deg_median": (lambda v: abs(v) if v is not None else None)(_med("backlash_deg")),
            "plane_normal_deg_median": _med("plane_normal_deg"),
            "plane_offset_mm_median": _med("plane_offset_mm"),
            "pairs": pairs,
        }

    return {
        "axes": axes_out,
        "n_samples": n,
        "n_axis_samples": sum(len(v) for v in axis_recs.values()),
        "q_tol_deg": float(q_tol_deg),
        "backlash_span_deg": float(backlash_span_deg),
    }
