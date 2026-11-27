#!/usr/bin/env python3
"""Optional global-camera intrinsics calibration (20261123-06 T3; fixed 20261127-01 T4).

Not required out of the box: the Linear-preset HFOV estimate
(global_camera.default_hfov_deg) already lands inside the wrist margin.
Run this to upgrade to measured pinhole/fisheye intrinsics:

    SPACE = capture a detected chessboard frame (>=15 needed)
    C     = solve reprojection error and save intrinsics.npz
    Q/Esc = quit

Output: config/calibration/<calib_name>/intrinsics.npz with
K, D, distortion_model, image_size, rms_px — picked up automatically by
load_or_estimate_global_intrinsics on the next run.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.camera_utils import load_config
from utils import global_cam_bridge as gcb


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Global-camera chessboard intrinsics")
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--board", default="9x6", help="inner corners COLSxROWS (default 9x6)")
    p.add_argument("--square-mm", type=float, default=25.0, help="chessboard square size in mm")
    p.add_argument("--model", choices=["pinhole", "fisheye"], default="pinhole")
    p.add_argument("--min-frames", type=int, default=15)
    p.add_argument("--global-device", default=None, help="override global_camera.device")
    p.add_argument("--show-board", action="store_true",
                   help="display a 1:1 chessboard window on screen so you can calibrate without printing")
    return p.parse_args()


def make_chessboard_image(
    cols: int,
    rows: int,
    *,
    square_px: int = 72,
    border_px: int = 96,
) -> np.ndarray:
    """Render a white-bordered BGR chessboard with (cols, rows) inner corners."""
    sq_cols, sq_rows = int(cols) + 1, int(rows) + 1
    sq = int(square_px)
    bd = int(border_px)
    h = sq_rows * sq + 2 * bd
    w = sq_cols * sq + 2 * bd
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    for r in range(sq_rows):
        for c in range(sq_cols):
            if (r + c) % 2 == 0:
                y0 = bd + r * sq
                x0 = bd + c * sq
                img[y0:y0 + sq, x0:x0 + sq] = 0
    return img


def _detect_board(bgr: np.ndarray, pattern: tuple[int, int]):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(
        gray, pattern,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return None
    corners = cv2.cornerSubPix(
        gray, corners, (11, 11), (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
    return corners


def _fisheye_is_monotonic(K: np.ndarray, D: np.ndarray, w: int, h: int) -> bool:
    """Reject degenerate fisheye fits where focal length explodes or radial theta folds back."""
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    D_arr = np.asarray(D, dtype=np.float64).reshape(-1)
    if D_arr.size < 4 or not np.all(np.isfinite(K_arr)) or not np.all(np.isfinite(D_arr[:4])):
        return False
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
    if fx <= 0.15 * w or fy <= 0.15 * w or fx > 4.0 * w or fy > 4.0 * w:
        return False
    k1, k2, k3, k4 = (float(x) for x in D_arr[:4])
    if max(abs(k1), abs(k2), abs(k3), abs(k4)) > 5.0:
        return False
    r_max = math.hypot(max(cx, float(w) - cx), max(cy, float(h) - cy))
    theta_max = min(1.45, math.atan2(r_max, min(fx, fy)))
    t = np.linspace(0.0, theta_max, 64)
    t2 = t * t
    deriv = (
        1.0
        + 3.0 * k1 * t2
        + 5.0 * k2 * (t2 ** 2)
        + 7.0 * k3 * (t2 ** 3)
        + 9.0 * k4 * (t2 ** 4)
    )
    return bool(np.all(np.isfinite(deriv)) and float(np.min(deriv)) > 0.05)


def _solve_fisheye_robust(
    obj_pts: Sequence[np.ndarray],
    img_pts: Sequence[np.ndarray],
    w: int,
    h: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Multi-strategy fisheye calibration resilient to OpenCV InitExtrinsics assertion errors."""
    valid: list[int] = []
    for idx, (o, m) in enumerate(zip(obj_pts, img_pts)):
        o2 = np.asarray(o, dtype=np.float64).reshape(-1, 3)[:, :2]
        m2 = np.asarray(m, dtype=np.float64).reshape(-1, 2)
        if o2.shape[0] >= 4 and o2.shape[0] == m2.shape[0]:
            H, _ = cv2.findHomography(o2, m2)
            if H is not None and H.shape == (3, 3) and np.all(np.isfinite(H)):
                if abs(float(np.linalg.det(H[:2, :2]))) > 1e-9:
                    valid.append(idx)
    if not valid:
        valid = list(range(len(obj_pts)))

    Kp: Optional[np.ndarray] = None
    view_errs = [0.0] * len(valid)
    try:
        objs32 = [np.asarray(obj_pts[i], dtype=np.float32).reshape(-1, 1, 3) for i in valid]
        imgs32 = [np.asarray(img_pts[i], dtype=np.float32).reshape(-1, 1, 2) for i in valid]
        _, Kp_est, Dp_est, rvs_p, tvs_p = cv2.calibrateCamera(objs32, imgs32, (w, h), None, None)
        if np.all(np.isfinite(Kp_est)):
            Kp = np.asarray(Kp_est, dtype=np.float64).reshape(3, 3)
            errs: list[float] = []
            for o32, m32, rv, tv in zip(objs32, imgs32, rvs_p, tvs_p):
                proj, _ = cv2.projectPoints(o32, rv, tv, Kp_est, Dp_est)
                diff = proj.reshape(-1, 2) - m32.reshape(-1, 2)
                errs.append(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))))
            view_errs = errs
    except cv2.error:
        Kp = None
        view_errs = [0.0] * len(valid)

    base = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    k12 = base | cv2.fisheye.CALIB_FIX_K3 | cv2.fisheye.CALIB_FIX_K4
    guess = cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    K_wide = np.array(
        [[0.55 * w, 0.0, w / 2.0], [0.0, 0.55 * w, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    K_mid = np.array(
        [[0.75 * w, 0.0, w / 2.0], [0.0, 0.75 * w, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    candidates: list[tuple[bool, np.ndarray, int]] = []
    if Kp is not None:
        K_pc = np.array(
            [[float(Kp[0, 0]), 0.0, w / 2.0], [0.0, float(Kp[1, 1]), h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        candidates.append((True, K_pc, k12 | guess))
        candidates.append((False, K_pc, base | guess))
    candidates.extend([
        (True, np.eye(3, dtype=np.float64), k12),
        (False, np.eye(3, dtype=np.float64), base),
        (True, K_wide, k12 | guess),
        (True, K_mid, k12 | guess),
    ])

    def _try_subset(indices: Sequence[int]) -> Optional[tuple[float, np.ndarray, np.ndarray]]:
        if not indices:
            return None
        objs = [np.asarray(obj_pts[i], dtype=np.float64).reshape(1, -1, 3) for i in indices]
        im2 = [np.asarray(img_pts[i], dtype=np.float64).reshape(1, -1, 2) for i in indices]
        best_k12: Optional[tuple[float, np.ndarray, np.ndarray]] = None
        best_full: Optional[tuple[float, np.ndarray, np.ndarray]] = None
        for is_k12, K0, fl in candidates:
            try:
                D0 = np.zeros((4, 1), dtype=np.float64)
                rms, Ko, Do, _, _ = cv2.fisheye.calibrate(
                    objs, im2, (w, h), K0.copy(), D0, flags=fl, criteria=criteria,
                )
                Ko_arr = np.asarray(Ko, dtype=np.float64).reshape(3, 3)
                Do_arr = np.asarray(Do, dtype=np.float64).reshape(1, -1)
                if not _fisheye_is_monotonic(Ko_arr, Do_arr, w, h):
                    continue
                cand = (float(rms), Ko_arr, Do_arr)
                if is_k12:
                    if best_k12 is None or cand[0] < best_k12[0]:
                        best_k12 = cand
                else:
                    if best_full is None or cand[0] < best_full[0]:
                        best_full = cand
            except cv2.error:
                continue
        if best_full is not None and (best_k12 is None or best_full[0] < best_k12[0] - 0.05):
            return best_full
        return best_k12

    if Kp is not None and len(valid) >= 8:
        med = float(np.median(view_errs))
        keep = [valid[j] for j, e in enumerate(view_errs) if e <= max(5.0, 3.0 * med)]
        if 6 <= len(keep) < len(valid):
            res = _try_subset(keep)
            if res is not None:
                return res

    res = _try_subset(valid)
    if res is not None:
        return res

    if len(valid) > 6:
        order = np.argsort(view_errs).tolist()
        min_keep = max(6, int(math.ceil(len(valid) * 0.55)))
        for n_keep in range(len(valid) - 1, min_keep - 1, -1):
            sub = sorted(valid[j] for j in order[:n_keep])
            res = _try_subset(sub)
            if res is not None:
                return res

        for drop_j in range(len(valid)):
            sub = [idx for j, idx in enumerate(valid) if j != drop_j]
            res = _try_subset(sub)
            if res is not None:
                return res

    raise RuntimeError(
        "fisheye calibration failed on all initialization strategies; try --model pinhole or press P"
    )


def solve_intrinsics_from_points(
    obj_pts: Sequence[np.ndarray],
    img_pts: Sequence[np.ndarray],
    image_size: tuple[int, int],
    model: str = "pinhole",
) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve pinhole (float32 OpenCV contract) or fisheye (float64) intrinsics."""
    if not obj_pts or len(obj_pts) != len(img_pts):
        raise ValueError("obj_pts and img_pts must be non-empty and equal length")
    w, h = int(image_size[0]), int(image_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid image_size {image_size!r}")
    if model == "fisheye":
        return _solve_fisheye_robust(obj_pts, img_pts, w, h)
    if model == "pinhole":
        objs = [np.asarray(p, dtype=np.float32).reshape(-1, 1, 3) for p in obj_pts]
        imgs = [np.asarray(p, dtype=np.float32).reshape(-1, 1, 2) for p in img_pts]
        rms, K, D, _rv, _tv = cv2.calibrateCamera(objs, imgs, (w, h), None, None)
        D_out = np.asarray(D, dtype=np.float64).reshape(1, -1)
        return float(rms), np.asarray(K, dtype=np.float64), D_out
    raise ValueError(f"unsupported model {model!r}")


def main() -> int:
    args = _parse_args()
    cfg = load_config(PROJECT_ROOT / args.config)
    gcam_cfg = dict(cfg.get("global_camera") or {})
    calib_dir = PROJECT_ROOT / "config" / "calibration" / str(gcam_cfg.get("calib_name", "insta360"))
    cols, rows = (int(v) for v in str(args.board).lower().split("x"))
    square_m = float(args.square_mm) / 1000.0
    objp = np.zeros((rows * cols, 3), np.float64)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m

    dev = args.global_device or gcam_cfg.get("device") or gcb.find_insta()
    gw = int(gcam_cfg.get("width", 1920))
    gh = int(gcam_cfg.get("height", 1080))
    gcam = gcb.GlobalCamera(dev, width=gw, height=gh, fps=int(gcam_cfg.get("fps", 30)))
    gcam.start()

    obj_pts: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    actual_size: tuple[int, int] | None = None
    last_cap_ts: float | None = None
    active_intr: gcb.GlobalIntrinsics | None = None
    if (calib_dir / "intrinsics.npz").is_file():
        active_intr = gcb.load_or_estimate_global_intrinsics(
            calib_dir, width=gw, height=gh)
    show_undist = False
    if args.show_board:
        board_win = f"Chessboard {cols}x{rows} (Aim Camera Here)"
        cv2.namedWindow(board_win, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(board_win, make_chessboard_image(cols, rows, square_px=72, border_px=96))
    win = "Global Intrinsics Calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print(f"[Intr] 棋盘 {cols}x{rows} 格 {args.square_mm} mm，模型 {args.model}；"
          f"SPACE=采图（需>={args.min_frames}）C=解算保存 P=针孔模型解算 "
          f"U=去畸变对比 R=撤销上一张 Q/Esc=退出")

    def _solve_and_save(model_name: str) -> None:
        nonlocal active_intr, show_undist
        if len(obj_pts) < int(args.min_frames):
            print(f"[Intr] 仅 {len(obj_pts)} 张 < {args.min_frames} —— 继续采集")
            return
        solve_size = actual_size or (gw, gh)
        try:
            rms, K, D_out = solve_intrinsics_from_points(
                obj_pts, img_pts, solve_size, model_name)
        except Exception as exc:
            print(f"[Intr][ERROR] ({model_name}) 解算失败：{exc}")
            return
        calib_dir.mkdir(parents=True, exist_ok=True)
        out = calib_dir / "intrinsics.npz"
        np.savez(str(out), K=np.asarray(K, dtype=np.float64), D=D_out,
                 distortion_model=np.array([model_name]),
                 image_size=np.array([solve_size[0], solve_size[1]]),
                 rms_px=np.array([float(rms)]))
        active_intr = gcb.GlobalIntrinsics(
            K=np.asarray(K, dtype=np.float64),
            D=np.asarray(D_out, dtype=np.float64).reshape(1, -1),
            model=model_name,
            width=int(solve_size[0]),
            height=int(solve_size[1]),
            source="calibrated_npz",
        )
        show_undist = True
        hfov_deg = math.degrees(2.0 * math.atan(solve_size[0] / (2.0 * float(K[0, 0]))))
        print(f"[Intr] ({model_name}) rms={float(rms):.3f}px size={solve_size[0]}x{solve_size[1]} "
              f"K fx={K[0,0]:.1f} fy={K[1,1]:.1f} HFOV={hfov_deg:.1f}deg -> {out}")
        print("[Intr] 已自动开启实时去畸变对比预览（按 U 可在原图/去畸变图之间切换）")

    try:
        while True:
            frame, ts, err = gcam.latest()
            if frame is None:
                vis = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(vis, f"no frame: {err}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            elif show_undist and active_intr is not None:
                vis = gcb.undistort_image(frame, active_intr, balance=0.0)
                cv2.putText(vis, "UNDISTORTED (press U for RAW)", (10, 68),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            else:
                vis = frame.copy()
                corners = _detect_board(frame, (cols, rows))
                if corners is not None:
                    cv2.drawChessboardCorners(vis, (cols, rows), corners, True)
                if active_intr is not None:
                    cv2.putText(vis, "U=undistort", (10, 68),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
            cv2.putText(vis, f"captured: {len(obj_pts)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(win, cv2.resize(vis, (960, int(vis.shape[0] * 960 / vis.shape[1]))))
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("u"), ord("U")):
                if active_intr is not None:
                    show_undist = not show_undist
                    print(f"[Intr] 预览切换: {'去畸变 UNDISTORTED' if show_undist else '原始 RAW'}")
                else:
                    print("[Intr] 尚无已标定内参，请先采图按 C 解算")
                continue
            if key in (ord("r"), ord("R")):
                if obj_pts:
                    obj_pts.pop()
                    img_pts.pop()
                    print(f"[Intr] 已撤销上一张，剩余 {len(obj_pts)} 张")
                continue
            if key == 32 and frame is not None:  # SPACE
                if ts == last_cap_ts:
                    print("[Intr] 跳过重复时间戳帧——请等待新帧")
                    continue
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                if actual_size is None:
                    actual_size = (fw, fh)
                elif (fw, fh) != actual_size:
                    print(f"[Intr][WARN] 分辨率变为 {fw}x{fh} != {actual_size[0]}x{actual_size[1]}，忽略此帧")
                    continue
                corners = _detect_board(frame, (cols, rows))
                if corners is None:
                    print("[Intr] 未检测到棋盘——换个角度再按 SPACE")
                else:
                    obj_pts.append(objp.copy())
                    img_pts.append(corners.reshape(-1, 2).astype(np.float64))
                    last_cap_ts = ts
                    print(f"[Intr] 采集 {len(obj_pts)} 张 ({fw}x{fh})")
            if key in (ord("c"), ord("C")):
                _solve_and_save(args.model)
            elif key in (ord("p"), ord("P")):
                _solve_and_save("pinhole")
    finally:
        gcam.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
