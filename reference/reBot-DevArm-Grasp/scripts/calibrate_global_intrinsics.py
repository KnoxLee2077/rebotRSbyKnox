#!/usr/bin/env python3
"""Optional global-camera intrinsics calibration (20261123-06 T3).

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
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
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
    return p.parse_args()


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
    win = "Global Intrinsics Calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print(f"[Intr] 棋盘 {cols}x{rows} 格 {args.square_mm} mm，模型 {args.model}；"
          f"SPACE=采图（需>={args.min_frames}）C=解算保存 Q/Esc=退出")
    try:
        while True:
            frame, _ts, err = gcam.latest()
            if frame is None:
                vis = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(vis, f"no frame: {err}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                vis = frame.copy()
                corners = _detect_board(frame, (cols, rows))
                if corners is not None:
                    cv2.drawChessboardCorners(vis, (cols, rows), corners, True)
            cv2.putText(vis, f"captured: {len(obj_pts)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(win, cv2.resize(vis, (960, int(vis.shape[0] * 960 / vis.shape[1]))))
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key == 32 and frame is not None:  # SPACE
                corners = _detect_board(frame, (cols, rows))
                if corners is None:
                    print("[Intr] 未检测到棋盘——换个角度再按 SPACE")
                else:
                    obj_pts.append(objp.copy())
                    img_pts.append(corners.reshape(-1, 2).astype(np.float64))
                    print(f"[Intr] 采集 {len(obj_pts)} 张")
            if key in (ord("c"), ord("C")):
                if len(obj_pts) < int(args.min_frames):
                    print(f"[Intr] 仅 {len(obj_pts)} 张 < {args.min_frames} —— 继续采集")
                    continue
                imgs = [p.reshape(-1, 1, 2) for p in img_pts]
                if args.model == "fisheye":
                    objs = [p.reshape(1, -1, 3) for p in obj_pts]
                    im2 = [p.reshape(1, -1, 2) for p in img_pts]
                    K = np.eye(3)
                    D = np.zeros((4, 1))
                    rms, K, D, _rv, _tv = cv2.fisheye.calibrate(
                        objs, im2, (gw, gh), K, D,
                        flags=(cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
                               | cv2.fisheye.CALIB_FIX_SKEW))
                    D_out = np.asarray(D, dtype=np.float64).reshape(1, -1)
                else:
                    rms, K, D, _rv, _tv = cv2.calibrateCamera(
                        [p.reshape(-1, 1, 3) for p in obj_pts], imgs, (gw, gh), None, None)
                    D_out = np.asarray(D, dtype=np.float64).reshape(1, -1)
                calib_dir.mkdir(parents=True, exist_ok=True)
                out = calib_dir / "intrinsics.npz"
                np.savez(str(out), K=np.asarray(K, dtype=np.float64), D=D_out,
                         distortion_model=np.array([args.model]),
                         image_size=np.array([gw, gh]), rms_px=np.array([float(rms)]))
                print(f"[Intr] rms={float(rms):.3f}px K fx={K[0,0]:.1f} fy={K[1,1]:.1f} "
                      f"-> {out}")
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
