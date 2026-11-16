"""Hand-eye calibration quality tools (phase-2 task book H1).

- solve_hand_eye_multi: run all OpenCV AX=XB methods and report per-method
  residuals, so a bad solve is visible instead of trusting TSAI blindly.
- refine_hand_eye: joint refinement of the hand-eye X and the fixed
  T_board2base that minimizes *pixel* reprojection error of the marker/board
  corners over all samples (Gauss-Newton, damped).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import cv2
import numpy as np


def _inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def _rt_to_se3(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))[0]
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return T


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
