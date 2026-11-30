"""Global desk camera bridge (task book 20261123-06 T1; hardened 20261127-01 T3).

Local rig code — NOT part of the upstream snapshot; see the note next to
ALLOWED_LOCAL_MODS in scripts/verify_sources.py. Off by default
(``global_camera.enabled`` in config/default.yaml or ``--global-cam``).

Pipeline: a loose UVC global camera (Insta360 Ace Pro 2 in Linear mode)
shares the view of ONE flat ArUco page on the table with the wrist RGB-D
for ~0.3 s. With the wrist's eye-in-hand transform known, each co-visible
frame gives T_global2base = T_marker2base @ inv(T_marker2global); the page
is then removed and the camera only reports a J1 look-at angle for targets
the wrist camera cannot see — the wrist chain re-detects and owns the
actual grasp (global pixels never feed a descend move).

``GlobalCamera``/``find_insta`` are ported from
backup/pre-purge-20261107:scripts/rs_three_view.py (the proven UVC MJPG
capture on this rig). Marker pose estimation reuses the upstream
calibration/aruco_pose.py ArUcoDetector read-only: fisheye intrinsics take
the detour cv2.fisheye.undistortPoints -> pinhole solvePnP.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from calibration.aruco_pose import ArUcoDetector, MarkerPose

try:
    from .common_utils import detection_count
    from .ordinary_grasp import _detection_meta, _instance_mask
    from .base_frame_grasp import j1_needed_rad, j1_reach_margin_rad
    from .transforms import _nearest_rotation_matrix
except ImportError:  # scripts run with PROJECT_ROOT on sys.path
    from utils.common_utils import detection_count
    from utils.ordinary_grasp import _detection_meta, _instance_mask
    from utils.base_frame_grasp import j1_needed_rad, j1_reach_margin_rad
    from utils.transforms import _nearest_rotation_matrix


# ---------------------------------------------------------------------------
# UVC capture (ported: backup/pre-purge-20261107:scripts/rs_three_view.py)
# ---------------------------------------------------------------------------

def find_insta(by_id_dir: str = "/dev/v4l/by-id") -> str:
    """Insta360 webcam-mode node under /dev/v4l/by-id (*video-index0)."""
    paths = sorted(Path(by_id_dir).glob("*Insta360*video-index0"))
    if not paths:
        raise RuntimeError(
            "Insta360 not found; connect it in webcam mode or set "
            "global_camera.device / --global-device"
        )
    return str(paths[0])


class GlobalCamera:
    """Latest-frame-slot UVC capture thread (BGR only, 0 GPU).

    Ported from backup/pre-purge-20261107:scripts/rs_three_view.py
    ``GlobalCamera``: CAP_V4L2 MJPG, BUFFERSIZE=1, reconnect after 2 s on
    any read failure, daemon thread. ``latest(max_age_s)`` refuses stale
    frames — a frozen slot must never aim the arm.
    """

    def __init__(self, device: str, width: int = 1920, height: int = 1080, fps: int = 30) -> None:
        self.device = str(device)
        self.width = int(width)
        self.height = int(height)
        self.fps_req = int(fps)
        self.actual_width: int = 0
        self.actual_height: int = 0
        self._res_warned: bool = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._ts = 0.0
        self._err: Optional[str] = None
        self.fps = 0.0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="global-cam", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._read_session()
            self._stop.wait(2.0)

    def _read_session(self) -> None:
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open global camera: {self.device}")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps_req)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            count, t0 = 0, time.monotonic()
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("global camera frame read failed")
                now = time.monotonic()
                fh, fw = int(frame.shape[0]), int(frame.shape[1])
                count += 1
                warn_res = False
                with self._lock:
                    self._frame, self._ts = frame, now
                    self._err = None
                    self.actual_height, self.actual_width = fh, fw
                    if not self._res_warned and (fw, fh) != (self.width, self.height):
                        self._res_warned = True
                        warn_res = True
                    if now - t0 >= 1.0:
                        self.fps = count / (now - t0)
                        t0, count = now, 0
                if warn_res:
                    print(
                        f"[GlobalCam] UVC 实际协商分辨率 {fw}x{fh} != 请求 "
                        f"{self.width}x{self.height}（将按实际帧尺寸自适应内参）"
                    )
        except Exception as exc:
            with self._lock:
                self._err = str(exc)
        finally:
            cap.release()

    def latest(self, max_age_s: float = 1.5) -> tuple[Optional[np.ndarray], float, Optional[str]]:
        """(frame, timestamp, error); frame=None when nothing fresh exists."""
        with self._lock:
            if self._frame is None or (time.monotonic() - self._ts) > float(max_age_s):
                return None, float(self._ts), self._err
            return self._frame, float(self._ts), self._err

    def close(self) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Intrinsics: calibrated npz or the Linear-mode estimate
# ---------------------------------------------------------------------------

@dataclass
class GlobalIntrinsics:
    K: np.ndarray          # (3, 3) float64
    D: np.ndarray          # (1, N) float64 (N=4 -> fisheye unless stated)
    model: str             # "pinhole" | "fisheye"
    width: int
    height: int
    source: str            # "calibrated_npz" | "estimated_linear_hfov"


def adapt_intrinsics_to_frame(
    intr: GlobalIntrinsics,
    frame_shape: tuple[int, ...],
    log: Callable[[str], None] = print,
) -> GlobalIntrinsics:
    """Adapt ``GlobalIntrinsics`` to an actual frame ``(H, W[, C])`` shape.

    Returns ``intr`` unchanged (zero copy) when dimensions already match.
    For ``estimated_linear_hfov``, preserves horizontal FOV and resets symmetric
    principal point ``(w/2, h/2)``. For ``calibrated_npz`` (or other sources),
    scales x/y focal length and principal point independently via ``sx, sy`` so
    aspect-ratio changes never shift ``cy`` off-center.
    """
    if frame_shape is None or len(frame_shape) < 2:
        return intr
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    if fw <= 0 or fh <= 0 or int(intr.width) <= 0 or int(intr.height) <= 0:
        return intr
    if (fw, fh) == (int(intr.width), int(intr.height)):
        return intr

    K = np.asarray(intr.K, dtype=np.float64).reshape(3, 3).copy()
    sx = float(fw) / float(intr.width)
    sy = float(fh) / float(intr.height)
    if intr.source == "estimated_linear_hfov":
        fx_new = float(K[0, 0]) * sx
        K[0, 0] = fx_new
        K[1, 1] = fx_new
        K[0, 2] = float(fw) / 2.0
        K[1, 2] = float(fh) / 2.0
    else:
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        if intr.source == "calibrated_npz":
            log(
                f"[GlobalCam][WARN] 标定内参 {intr.width}x{intr.height} 与实际帧 "
                f"{fw}x{fh} 不一致——已按 sx={sx:.3f}, sy={sy:.3f} 缩放 K"
            )

    return GlobalIntrinsics(
        K=K,
        D=np.asarray(intr.D, dtype=np.float64).reshape(1, -1).copy(),
        model=intr.model,
        width=fw,
        height=fh,
        source=intr.source,
    )


def load_or_estimate_global_intrinsics(
    calib_dir: Path,
    width: int = 1920,
    height: int = 1080,
    default_hfov_deg: float = 86.0,
    log: Callable[[str], None] = print,
) -> GlobalIntrinsics:
    """intrinsics.npz when present (K, D, optional distortion_model +
    image_size), else the pinhole estimate of the Linear preset.

    A resolution mismatch rescales fx/cx by sx and fy/cy by sy via
    ``adapt_intrinsics_to_frame``.
    """
    path = Path(calib_dir) / "intrinsics.npz"
    if path.is_file():
        data = np.load(str(path), allow_pickle=False)
        K = np.asarray(data["K"], dtype=np.float64).reshape(3, 3).copy()
        D = np.asarray(data["D"], dtype=np.float64).reshape(1, -1)
        if "distortion_model" in data.files:
            model = str(np.asarray(data["distortion_model"]).reshape(-1)[0])
        else:
            model = "fisheye" if D.size == 4 else "pinhole"
        w0, h0 = int(width), int(height)
        if "image_size" in data.files:
            sz = np.asarray(data["image_size"]).reshape(-1)
            w0, h0 = int(sz[0]), int(sz[1])
        intr = GlobalIntrinsics(
            K=K, D=D, model=model, width=w0, height=h0,
            source="calibrated_npz")
        return adapt_intrinsics_to_frame(intr, (int(height), int(width)), log=log)

    fx = (float(width) / 2.0) / math.tan(math.radians(float(default_hfov_deg)) / 2.0)
    K = np.array([[fx, 0.0, float(width) / 2.0],
                  [0.0, fx, float(height) / 2.0],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    log(f"[GlobalCam] 无 intrinsics.npz —— 按 Linear 线性视角估算 HFOV="
        f"{float(default_hfov_deg):.1f}°(fx≈{fx:.0f}px)；请确认相机为 "
        "Linear 档，或运行 scripts/calib/calibrate_global_intrinsics.py")
    return GlobalIntrinsics(
        K=K, D=np.zeros((1, 5), dtype=np.float64), model="pinhole",
        width=int(width), height=int(height), source="estimated_linear_hfov")


def undistort_image(
    bgr: np.ndarray,
    intr: GlobalIntrinsics,
    *,
    balance: float = 0.0,
) -> np.ndarray:
    """Undistort a BGR frame using calibrated pinhole or fisheye intrinsics.

    Returns a copy unchanged when distortion coefficients ``D`` are all zero.
    """
    eff = adapt_intrinsics_to_frame(intr, bgr.shape[:2])
    D_arr = np.asarray(eff.D, dtype=np.float64)
    if D_arr.size == 0 or not np.any(D_arr):
        return bgr.copy()
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    K = np.asarray(eff.K, dtype=np.float64).reshape(3, 3)
    if eff.model == "fisheye":
        D4 = D_arr.reshape(4, 1)
        eye = np.eye(3, dtype=np.float64)
        K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D4, (w, h), eye, balance=float(balance))
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D4, eye, K_new, (w, h), cv2.CV_16SC2)
        return cv2.remap(
            bgr, map1, map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT)
    D_pin = D_arr.reshape(1, -1)
    K_new, _ = cv2.getOptimalNewCameraMatrix(
        K, D_pin, (w, h), alpha=float(balance), newImgSize=(w, h))
    map1, map2 = cv2.initUndistortRectifyMap(
        K, D_pin, None, K_new, (w, h), cv2.CV_16SC2)
    return cv2.remap(
        bgr, map1, map2,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT)


# ---------------------------------------------------------------------------
# Marker pose + the shared-view "paper bridge" solve
# ---------------------------------------------------------------------------

def make_subpix_aruco_detector(
    marker_length_m: float,
    dict_id: int = 0,
    target_marker_id: Optional[int] = 0,
) -> ArUcoDetector:
    """Create an ArUcoDetector with CORNER_REFINE_SUBPIX enabled.

    OpenCV defaults to CORNER_REFINE_NONE (integer pixel corners), which turns
    ±0.5 px corner quantization at ~1 m stand-off into 13-30+ mm of PnP
    translation jitter in ``T_marker2global``. Enabling subpixel refinement
    before ``cv2.aruco.ArucoDetector`` instantiation drops jitter ~5-10x without
    modifying upstream-locked ``calibration/aruco_pose.py``.
    """
    det = ArUcoDetector(marker_length_m, dict_id, target_marker_id)
    det._params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det._params.cornerRefinementWinSize = 5
    det._params.cornerRefinementMaxIterations = 30
    det._params.cornerRefinementMinAccuracy = 0.05
    if hasattr(cv2.aruco, "ArucoDetector"):
        det._detector = cv2.aruco.ArucoDetector(det._dict, det._params)
    return det


def detect_marker_global(
    bgr: np.ndarray,
    intr: GlobalIntrinsics,
    marker_length_m: float,
    dict_id: int = 0,
    target_marker_id: Optional[int] = 0,
    *,
    detector: Optional[ArUcoDetector] = None,
) -> Optional[MarkerPose]:
    """ArUco pose through the global camera (pinhole or fisheye).

    Pinhole -> ArUcoDetector.detect verbatim. Fisheye -> the raw corner
    detection, each corner through cv2.fisheye.undistortPoints into the
    ideal pinhole image, then the shared solvePnP with D=0.
    """
    if bgr is None:
        return None
    intr = adapt_intrinsics_to_frame(intr, bgr.shape[:2])
    if detector is None:
        detector = make_subpix_aruco_detector(marker_length_m, dict_id, target_marker_id)
    if intr.model == "pinhole":
        return detector.detect(bgr, intr.K, intr.D)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector._detect_markers(gray)
    if ids is None or len(ids) == 0:
        return None
    ids_flat = ids.flatten()
    if target_marker_id is not None:
        sel = ids_flat == int(target_marker_id)
        if not np.any(sel):
            return None
        corners = [corners[i] for i in np.where(sel)[0]]
        ids_flat = ids_flat[sel]
    d_zero = np.zeros((5, 1), dtype=np.float64)
    best: Optional[MarkerPose] = None
    best_z = float("inf")
    for corner, mid in zip(corners, ids_flat):
        pts = np.asarray(corner, dtype=np.float64).reshape(-1, 1, 2)
        undist = cv2.fisheye.undistortPoints(
            pts, intr.K, np.asarray(intr.D, dtype=np.float64).reshape(4, 1), P=intr.K)
        rvec, tvec = detector._estimate_pose(undist.reshape(-1, 2), intr.K, d_zero)
        if rvec is None:
            continue
        z = float(tvec[2])
        if z < best_z:
            best_z = z
            R, _ = cv2.Rodrigues(rvec)
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3, 3] = tvec
            best = MarkerPose(id=int(mid), T_marker2cam=T)
    return best


@dataclass
class BridgeExtrinsics:
    T_global2base: np.ndarray          # (4, 4) float64
    marker_z_base_m: Optional[float]   # measured table height at the page
    n_samples: int
    spread_m: float                    # per-axis T_marker2base translation range
    global_spread_m: float = 0.0
    global_rot_spread_deg: float = 0.0
    roundtrip_err_m: Optional[float] = None


def diagnose_bridge_samples(
    samples: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Compute non-throwing diagnostic metrics for co-visible bridge samples."""
    if not samples:
        return {"n_samples": 0}
    tb_list = [np.asarray(s[0], dtype=np.float64) for s in samples]
    tg_list = [np.asarray(s[1], dtype=np.float64) for s in samples]
    t_base = np.stack([tb[:3, 3] for tb in tb_list])
    wrist_ptp = np.ptp(t_base, axis=0)
    wrist_spread_mm = float(np.max(wrist_ptp) * 1000.0)
    R_mean_marker = np.mean(np.stack([tb[:3, :3] for tb in tb_list]), axis=0)
    marker_normal_z = float(R_mean_marker[2, 2])
    marker_z_base_m = float(np.median(t_base[:, 2]))

    ts, rs, t_gs = [], [], []
    for tb, tg in zip(tb_list, tg_list):
        t_g2b = tb @ np.linalg.inv(tg)
        ts.append(t_g2b[:3, 3])
        rs.append(t_g2b[:3, :3])
        t_gs.append(tg[:3, 3])

    ts_arr = np.stack(ts)
    g_ptp = np.ptp(ts_arr, axis=0)
    global_spread_mm = float(np.max(g_ptp) * 1000.0)
    R_avg = _nearest_rotation_matrix(np.mean(np.stack(rs), axis=0))
    rot_errs = []
    for R_i in rs:
        dR = R_avg.T @ R_i
        c = float(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))
        rot_errs.append(float(math.degrees(math.acos(c))))
    global_rot_spread_deg = float(max(rot_errs))

    cam_xyz_mean = np.mean(ts_arr, axis=0)
    cam_dist_m = float(np.linalg.norm(cam_xyz_mean - np.median(t_base, axis=0)))
    opt_z = float((R_avg @ np.array([0.0, 0.0, 1.0], dtype=np.float64))[2])
    rt_errs_mm = []
    for i, tg_xyz in enumerate(t_gs):
        p_rt = R_avg @ tg_xyz + cam_xyz_mean
        rt_errs_mm.append(float(np.linalg.norm(p_rt[:2] - t_base[i, :2]) * 1000.0))

    return {
        "n_samples": len(samples),
        "wrist_spread_mm": wrist_spread_mm,
        "wrist_ptp_xyz_mm": [float(v * 1000.0) for v in wrist_ptp],
        "marker_normal_z": marker_normal_z,
        "marker_z_base_m": marker_z_base_m,
        "global_spread_mm": global_spread_mm,
        "global_ptp_xyz_mm": [float(v * 1000.0) for v in g_ptp],
        "global_rot_spread_deg": global_rot_spread_deg,
        "cam_xyz_mean_m": [float(v) for v in cam_xyz_mean],
        "cam_dist_m": cam_dist_m,
        "opt_z": opt_z,
        "roundtrip_err_mm": float(max(rt_errs_mm)),
        "t_g2b_xyz_m": [[float(x) for x in row] for row in ts_arr],
        "rot_dev_deg": rot_errs,
        "t_m2g_xyz_m": [[float(x) for x in tg[:3, 3]] for tg in tg_list],
        "t_m2b_xyz_m": [[float(x) for x in row] for row in t_base],
    }


def solve_bridge_extrinsics(
    samples: list[tuple[np.ndarray, np.ndarray]],
    max_spread_m: float = 0.005,
    max_marker_tilt_deg: float = 15.0,
    max_global_spread_m: float = 0.025,
    max_global_rot_deg: float = 5.0,
    min_cam_above_table_m: float = 0.08,
    min_cam_dist_m: float = 0.12,
    max_cam_dist_m: float = 2.8,
    max_roundtrip_err_m: float = 0.015,
    check_physics: bool = True,
) -> BridgeExtrinsics:
    """T_global2base from co-visible marker pairs (T_marker2base_i,
    T_marker2global_i).

    Enforces 4 consistency and physical sanity gates:
      1. Wrist translation spread <= ``max_spread_m``;
      2. Marker +Z normal upward (no ``abs()`` — rejects upside-down normals);
      3. Global-side translation spread <= ``max_global_spread_m`` and rotation
         geodesic spread <= ``max_global_rot_deg`` (catches PnP flips);
      4. When ``check_physics`` is True: camera sits above marker by
         ``min_cam_above_table_m``, optical axis points downward (z < -0.05),
         distance in ``[min_cam_dist_m, max_cam_dist_m]``, and 2D roundtrip
         reprojection error <= ``max_roundtrip_err_m``.
    """
    if not samples:
        raise ValueError("无双机共视样本")
    t_base = np.stack([np.asarray(s[0], dtype=np.float64)[:3, 3] for s in samples])
    spread = float(np.max(np.ptp(t_base, axis=0)))
    if spread > float(max_spread_m):
        raise ValueError(
            f"标定纸/机械臂在采样期间移动：腕部帧间极差 {spread * 1000:.1f} mm "
            f"> {float(max_spread_m) * 1000:.1f} mm")
    R_mean_marker = np.mean(
        np.stack([np.asarray(s[0], dtype=np.float64)[:3, :3] for s in samples]), axis=0)
    if float(R_mean_marker[2, 2]) < math.cos(math.radians(float(max_marker_tilt_deg))):
        raise ValueError(
            f"标定纸未平放或法向倒扣：R[2,2]={float(R_mean_marker[2, 2]):.3f}，"
            f"法向与桌面竖直+Z夹角 > {float(max_marker_tilt_deg):.0f}°，"
            "请将纸正面平铺于桌面后重试")

    ts, rs, t_gs = [], [], []
    for t_b, t_g in samples:
        tb_arr = np.asarray(t_b, dtype=np.float64)
        tg_arr = np.asarray(t_g, dtype=np.float64)
        t_g2b = tb_arr @ np.linalg.inv(tg_arr)
        ts.append(t_g2b[:3, 3])
        rs.append(t_g2b[:3, :3])
        t_gs.append(tg_arr[:3, 3])

    ts_arr = np.stack(ts)
    g_ptp = np.ptp(ts_arr, axis=0)
    global_spread = float(np.max(g_ptp))
    R_avg = _nearest_rotation_matrix(np.mean(np.stack(rs), axis=0))
    rot_errs = []
    for R_i in rs:
        dR = R_avg.T @ R_i
        c = float(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))
        rot_errs.append(math.degrees(math.acos(c)))
    global_rot_spread_deg = float(max(rot_errs))
    cam_xyz_mean = np.mean(ts_arr, axis=0)
    cam_dist = float(np.linalg.norm(cam_xyz_mean - np.median(t_base, axis=0)))

    if global_spread > float(max_global_spread_m):
        raise ValueError(
            f"全局相机侧平移抖动过大：帧间极差 {global_spread * 1000:.1f} mm "
            f"> {float(max_global_spread_m) * 1000:.1f} mm"
            f"（dx/dy/dz=({g_ptp[0]*1000:.1f},{g_ptp[1]*1000:.1f},{g_ptp[2]*1000:.1f}) mm, "
            f"rot={global_rot_spread_deg:.2f}°, dist={cam_dist:.2f} m）")

    if global_rot_spread_deg > float(max_global_rot_deg):
        raise ValueError(
            f"全局相机侧姿态跳变/PnP翻转：旋转极差 {global_rot_spread_deg:.1f}° "
            f"> {float(max_global_rot_deg):.1f}°"
            f"（dx/dy/dz=({g_ptp[0]*1000:.1f},{g_ptp[1]*1000:.1f},{g_ptp[2]*1000:.1f}) mm, "
            f"dist={cam_dist:.2f} m）")

    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R_avg
    out[:3, 3] = cam_xyz_mean
    marker_z = float(np.median(t_base[:, 2]))

    rt_errs = []
    for i, tg_xyz in enumerate(t_gs):
        p_rt = out[:3, :3] @ tg_xyz + out[:3, 3]
        rt_errs.append(float(np.linalg.norm(p_rt[:2] - t_base[i, :2])))
    roundtrip_err_m = float(max(rt_errs))

    if check_physics:
        if float(out[2, 3]) <= marker_z + float(min_cam_above_table_m):
            raise ValueError(
                f"全局相机 Z={float(out[2, 3]):.3f} m 未高于桌面标定纸 "
                f"({marker_z:.3f} + {float(min_cam_above_table_m):.3f} m)——疑似 PnP 翻转或误检")
        opt_z = float((out[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64))[2])
        if opt_z >= -0.05:
            raise ValueError(
                f"全局相机光轴未朝向桌面（opt_z={opt_z:+.3f} >= -0.05）——疑似姿态翻转")
        if cam_dist < float(min_cam_dist_m) or cam_dist > float(max_cam_dist_m):
            raise ValueError(
                f"全局相机距标定纸距离 {cam_dist:.3f} m 超出物理合理范围 "
                f"[{float(min_cam_dist_m):.2f}, {float(max_cam_dist_m):.2f}] m")
        if roundtrip_err_m > float(max_roundtrip_err_m):
            raise ValueError(
                f"3D 回环重投影 2D 误差 {roundtrip_err_m * 1000:.1f} mm "
                f"> {float(max_roundtrip_err_m) * 1000:.1f} mm")

    return BridgeExtrinsics(
        T_global2base=out,
        marker_z_base_m=marker_z,
        n_samples=len(samples),
        spread_m=spread,
        global_spread_m=global_spread,
        global_rot_spread_deg=global_rot_spread_deg,
        roundtrip_err_m=roundtrip_err_m)


def capture_bridge_samples(
    wrist_cam: Any,
    global_cam: Any,
    intr: GlobalIntrinsics,
    get_T_cam2base: Callable[[], np.ndarray],
    *,
    n_frames: int = 8,
    marker_length_m: float = 0.1,
    dict_id: int = 0,
    target_marker_id: Optional[int] = 0,
    timeout_s: float = 4.0,
    max_age_s: float = 1.5,
    detector: Optional[ArUcoDetector] = None,
    preview_cb: Optional[Callable[[Any, Any, Any, Any, int, int], bool]] = None,
    log: Callable[[str], None] = print,
    meta_out: Optional[dict[str, Any]] = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Collect up to ``n_frames`` co-visible (T_marker2base, T_marker2global) pairs.

    Deduplicates global frames by timestamp (``_gts != _last_sampled_gts``) so
    fast wrist capture (e.g. 60 Hz under ``--fast``) or brief UVC stalls never
    insert the same global frame twice.
    """
    if detector is None:
        detector = make_subpix_aruco_detector(marker_length_m, dict_id, target_marker_id)
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    t_start = time.monotonic()
    deadline = t_start + float(timeout_s)
    last_sampled_gts: Optional[float] = None
    cached_gts: Optional[float] = None
    cached_pose_g: Optional[MarkerPose] = None
    eff_intr = intr
    wrist_shape: Optional[list[int]] = None
    global_shape: Optional[list[int]] = None
    last_wrist_bgr: Optional[np.ndarray] = None
    last_global_bgr: Optional[np.ndarray] = None

    while len(samples) < int(n_frames) and time.monotonic() < deadline:
        c_bgr, _ = wrist_cam.get_frame()
        if c_bgr is not None:
            wrist_shape = [int(c_bgr.shape[0]), int(c_bgr.shape[1])]
            last_wrist_bgr = c_bgr
        try:
            g_bgr, g_ts, _g_err = (
                global_cam.latest()
                if float(max_age_s) == 1.5
                else global_cam.latest(max_age_s)
            )
        except TypeError:
            g_bgr, g_ts, _g_err = global_cam.latest()

        pose_w = wrist_cam.detect_aruco(c_bgr) if c_bgr is not None else None
        pose_g: Optional[MarkerPose] = None
        if g_bgr is not None:
            global_shape = [int(g_bgr.shape[0]), int(g_bgr.shape[1])]
            last_global_bgr = g_bgr
            eff_intr = adapt_intrinsics_to_frame(eff_intr, g_bgr.shape[:2], log=log)
            if g_ts != cached_gts:
                pose_g = detect_marker_global(
                    g_bgr, eff_intr, marker_length_m, dict_id, target_marker_id,
                    detector=detector,
                )
                cached_gts = g_ts
                cached_pose_g = pose_g
            else:
                pose_g = cached_pose_g

        accepted = False
        if pose_w is not None and pose_g is not None and g_ts != last_sampled_gts:
            t_cb = np.asarray(get_T_cam2base(), dtype=np.float64)
            samples.append((t_cb @ pose_w.T_marker2cam, pose_g.T_marker2cam))
            last_sampled_gts = g_ts
            accepted = True

        if preview_cb is not None:
            if preview_cb(c_bgr, g_bgr, pose_w, pose_g, len(samples), int(n_frames)) is False:
                break
        elif not accepted:
            time.sleep(0.001)

    if meta_out is not None:
        meta_out.update(
            wrist_shape=wrist_shape,
            global_shape=global_shape,
            eff_intr={
                "width": int(eff_intr.width),
                "height": int(eff_intr.height),
                "source": str(eff_intr.source),
                "model": str(eff_intr.model),
            },
            elapsed_s=round(time.monotonic() - t_start, 4),
            n_samples=len(samples),
            last_wrist_bgr=last_wrist_bgr,
            last_global_bgr=last_global_bgr,
        )
    return samples


def _to_json_safe(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (np.integer, np.floating)):
        return val.item()
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, dict):
        return {str(k): _to_json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(v) for v in val]
    if isinstance(val, Path):
        return str(val)
    return val


def save_bridge_diag_log(
    log_dir: Path,
    *,
    status: str,
    reason: Optional[str],
    diag: dict[str, Any],
    intr: GlobalIntrinsics,
    meta: Optional[dict[str, Any]] = None,
    preview_bgr: Optional[np.ndarray] = None,
) -> Path:
    """Persist structured JSON (+ optional preview JPG) bridge diagnostics."""
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stem = f"{stamp}_bridge_{status}"
    json_path = out_dir / f"{stem}.json"

    preview_name: Optional[str] = None
    if preview_bgr is not None:
        jpg_path = out_dir / f"{stem}.jpg"
        try:
            if cv2.imwrite(str(jpg_path), preview_bgr):
                preview_name = jpg_path.name
        except Exception:
            preview_name = None

    clean_meta = {
        k: v for k, v in (meta or {}).items()
        if k not in ("last_wrist_bgr", "last_global_bgr")
    }
    payload = {
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": str(status),
        "reason": reason,
        "intrinsics": {
            "width": int(intr.width),
            "height": int(intr.height),
            "model": str(intr.model),
            "source": str(intr.source),
            "K": intr.K,
            "D": intr.D,
        },
        "capture_meta": clean_meta,
        "diagnostics": diag,
        "preview_jpg": preview_name,
    }
    json_path.write_text(
        json.dumps(_to_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return json_path


def save_bridge_extrinsics(path: Path, ext: BridgeExtrinsics) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rt_err = np.nan if ext.roundtrip_err_m is None else float(ext.roundtrip_err_m)
    np.savez(
        str(path),
        T_global2base=np.asarray(ext.T_global2base, dtype=np.float64),
        marker_z_base_m=np.array(
            [np.nan if ext.marker_z_base_m is None else float(ext.marker_z_base_m)]),
        n_samples=np.array([int(ext.n_samples)]),
        spread_m=np.array([float(ext.spread_m)]),
        global_spread_m=np.array([float(ext.global_spread_m)]),
        global_rot_spread_deg=np.array([float(ext.global_rot_spread_deg)]),
        roundtrip_err_m=np.array([rt_err]),
        saved_at=np.array([time.strftime("%Y-%m-%d %H:%M:%S")]),
    )


def load_bridge_extrinsics(path: Path) -> Optional[BridgeExtrinsics]:
    path = Path(path)
    if not path.is_file():
        return None
    data = np.load(str(path), allow_pickle=False)
    T = np.asarray(data["T_global2base"], dtype=np.float64).reshape(4, 4)
    z = float(data["marker_z_base_m"][0]) if "marker_z_base_m" in data.files else float("nan")
    n = int(data["n_samples"][0]) if "n_samples" in data.files else 0
    sp = float(data["spread_m"][0]) if "spread_m" in data.files else 0.0
    gsp = float(data["global_spread_m"][0]) if "global_spread_m" in data.files else 0.0
    grsp = float(data["global_rot_spread_deg"][0]) if "global_rot_spread_deg" in data.files else 0.0
    rt = float(data["roundtrip_err_m"][0]) if "roundtrip_err_m" in data.files else float("nan")
    return BridgeExtrinsics(
        T_global2base=T,
        marker_z_base_m=None if not math.isfinite(z) else z,
        n_samples=n,
        spread_m=sp,
        global_spread_m=gsp,
        global_rot_spread_deg=grsp,
        roundtrip_err_m=None if not math.isfinite(rt) else rt,
    )


# ---------------------------------------------------------------------------
# Monocular ray -> table plane -> J1 look-at target
# ---------------------------------------------------------------------------

def _undistort_ray_cam(u: float, v: float, intr: GlobalIntrinsics) -> np.ndarray:
    """Normalised camera-frame ray of pixel (u, v) through either model."""
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    if intr.model == "fisheye":
        out = cv2.fisheye.undistortPoints(
            pt, intr.K, np.asarray(intr.D, dtype=np.float64).reshape(4, 1), P=intr.K)
    else:
        out = cv2.undistortPoints(pt, intr.K, intr.D, P=intr.K)
    px, py = float(out[0, 0, 0]), float(out[0, 0, 1])
    return np.array([
        (px - float(intr.K[0, 2])) / float(intr.K[0, 0]),
        (py - float(intr.K[1, 2])) / float(intr.K[1, 1]),
        1.0], dtype=np.float64)


def ray_plane_xy_base(
    u: float,
    v: float,
    intr: GlobalIntrinsics,
    T_global2base: np.ndarray,
    z_plane_m: float,
) -> Optional[tuple[float, float]]:
    """Base-frame (x, y) where the pixel's ray meets the horizontal plane."""
    T = np.asarray(T_global2base, dtype=np.float64)
    o_base = T[:3, 3]
    d_base = T[:3, :3] @ _undistort_ray_cam(u, v, intr)
    if float(d_base[2]) >= -1e-4:
        return None
    t = (float(z_plane_m) - float(o_base[2])) / float(d_base[2])
    if t <= 0.05 or t > 2.5:
        return None
    return (float(o_base[0] + t * d_base[0]), float(o_base[1] + t * d_base[1]))


@dataclass
class GlobalTarget:
    class_name: str
    conf: float
    center_px: tuple[float, float]
    xy_base_m: tuple[float, float]
    reach_m: float
    q1_goal_rad: float


@dataclass
class GlobalDetectionEval:
    class_name: str
    conf: float
    bbox_xyxy: tuple[int, int, int, int]
    center_px: tuple[float, float]
    xy_base_m: Optional[tuple[float, float]]
    reach_m: Optional[float]
    q1_goal_rad: Optional[float]
    status: str          # "ok" | "no_ray" | "far" | "near" | "j1_limit"
    reason: str          # e.g. "OK" / "FAR 0.78>0.76m" / "NEAR 0.09<0.12m" / "J1-LIM -165deg" / "NO-RAY"
    selected: bool = False


def _det_center_px(
    result: Any,
    index: int,
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    *,
    mask_y_quantile: float = 0.5,
) -> tuple[float, float]:
    """Instance representative pixel: mask centroid at quantile 0.5 (legacy),
    or horizontal median near ``np.quantile(ys, mask_y_quantile)`` for
    grounded base estimation of tall objects under oblique views."""
    mask = _instance_mask(result, index, image_shape)
    if mask is not None:
        ys, xs = np.nonzero(mask > 0)
        if len(xs) > 0:
            q = float(mask_y_quantile)
            if abs(q - 0.5) <= 1e-9:
                return (float(np.mean(xs)), float(np.mean(ys)))
            q = max(0.0, min(1.0, q))
            y_tgt = float(np.quantile(ys, q))
            y_span = max(1.0, float(np.max(ys) - np.min(ys)))
            band_half = max(2.0, 0.05 * y_span)
            sel = np.abs(ys.astype(np.float64) - y_tgt) <= band_half
            if np.any(sel):
                return (float(np.median(xs[sel])), float(np.median(ys[sel])))
            return (float(np.median(xs)), y_tgt)
    return ((float(bbox[0]) + float(bbox[2])) / 2.0,
            (float(bbox[1]) + float(bbox[3])) / 2.0)


def evaluate_global_detections(
    yolo_results: list[Any],
    intr: GlobalIntrinsics,
    T_global2base: np.ndarray,
    *,
    z_plane_m: float,
    max_reach_m: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    conf_eps: float = 0.05,
    min_reach_m: float = 0.12,
    reach_slack_m: float = 0.0,
    mask_y_quantile: float = 0.5,
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
) -> tuple[Optional[GlobalTarget], dict[str, Any], list[GlobalDetectionEval]]:
    """Evaluate every global YOLO detection against plane/reach/J1/exclusion gates.

    Returns ``(best_target, stats, evals)`` where ``evals`` keeps one entry
    per detection with its keep/drop reason and ``selected=True`` on the
    winning ``GlobalTarget``.
    """
    stats: dict[str, Any] = {
        "detections": 0, "no_ray": 0, "dropped_reach": 0,
        "dropped_close": 0, "dropped_j1": 0,
        "dropped_zone": 0, "dropped_tray": 0,
    }
    if exclude_zones or exclude_classes:
        try:
            from .place_plan import is_excluded_class, point_in_exclude_zones
        except ImportError:
            from utils.place_plan import is_excluded_class, point_in_exclude_zones
    else:
        is_excluded_class = None  # type: ignore[assignment]
        point_in_exclude_zones = None  # type: ignore[assignment]
    for _r0 in (yolo_results or []):
        _osh = getattr(_r0, "orig_shape", None)
        if _osh is not None and len(_osh) >= 2:
            intr = adapt_intrinsics_to_frame(intr, _osh[:2])
            break
    shape = (intr.height, intr.width)
    eff_max_reach = (
        float(max_reach_m) + max(0.0, float(reach_slack_m))
        if float(max_reach_m) > 0.0
        else float(max_reach_m)
    )
    evals: list[GlobalDetectionEval] = []
    kept_pairs: list[tuple[int, GlobalTarget]] = []
    for result in (yolo_results or []):
        try:
            n = detection_count(result)
        except Exception:
            n = 0
        for i in range(n):
            stats["detections"] += 1
            try:
                class_name, conf, bbox = _detection_meta(result, i)
            except Exception:
                stats["no_ray"] += 1
                evals.append(GlobalDetectionEval(
                    class_name="?", conf=0.0, bbox_xyxy=(0, 0, 0, 0),
                    center_px=(0.0, 0.0), xy_base_m=None, reach_m=None,
                    q1_goal_rad=None, status="no_ray", reason="NO-RAY",
                ))
                continue
            bbox_t = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
            img_shape = tuple(getattr(result, "orig_shape", shape)[:2]) or shape
            res_intr = adapt_intrinsics_to_frame(intr, img_shape)
            u, v = _det_center_px(
                result, i, bbox_t, img_shape, mask_y_quantile=mask_y_quantile)
            hit = ray_plane_xy_base(u, v, res_intr, T_global2base, z_plane_m)
            xy_m = None if hit is None else (float(hit[0]), float(hit[1]))
            reach = None if hit is None else float(math.hypot(hit[0], hit[1]))
            q1_rad = None if hit is None else j1_needed_rad(hit)
            if exclude_classes and is_excluded_class(str(class_name), exclude_classes):
                stats["dropped_tray"] += 1
                evals.append(GlobalDetectionEval(
                    class_name=str(class_name), conf=float(conf),
                    bbox_xyxy=bbox_t, center_px=(float(u), float(v)),
                    xy_base_m=xy_m, reach_m=reach, q1_goal_rad=q1_rad,
                    status="tray", reason="TRAY",
                ))
                continue
            if hit is None:
                stats["no_ray"] += 1
                evals.append(GlobalDetectionEval(
                    class_name=str(class_name), conf=float(conf),
                    bbox_xyxy=bbox_t, center_px=(float(u), float(v)),
                    xy_base_m=None, reach_m=None, q1_goal_rad=None,
                    status="no_ray", reason="NO-RAY",
                ))
                continue
            assert xy_m is not None and reach is not None and q1_rad is not None
            if exclude_zones:
                z_hit = point_in_exclude_zones(xy_m, exclude_zones)
                if z_hit is not None:
                    stats["dropped_zone"] += 1
                    evals.append(GlobalDetectionEval(
                        class_name=str(class_name), conf=float(conf),
                        bbox_xyxy=bbox_t, center_px=(float(u), float(v)),
                        xy_base_m=xy_m, reach_m=reach, q1_goal_rad=q1_rad,
                        status="drop_zone", reason=f"DROP-ZONE:{z_hit}",
                    ))
                    continue
            if eff_max_reach > 0.0 and reach > eff_max_reach:
                stats["dropped_reach"] += 1
                evals.append(GlobalDetectionEval(
                    class_name=str(class_name), conf=float(conf),
                    bbox_xyxy=bbox_t, center_px=(float(u), float(v)),
                    xy_base_m=xy_m, reach_m=reach, q1_goal_rad=q1_rad,
                    status="far", reason=f"FAR {reach:.2f}>{eff_max_reach:.2f}m",
                ))
                continue
            if reach < float(min_reach_m):
                stats["dropped_close"] += 1
                evals.append(GlobalDetectionEval(
                    class_name=str(class_name), conf=float(conf),
                    bbox_xyxy=bbox_t, center_px=(float(u), float(v)),
                    xy_base_m=xy_m, reach_m=reach, q1_goal_rad=q1_rad,
                    status="near", reason=f"NEAR {reach:.2f}<{float(min_reach_m):.2f}m",
                ))
                continue
            margin = j1_reach_margin_rad(hit, float(j1_limits[0]), float(j1_limits[1]))
            if margin < float(j1_margin_rad):
                stats["dropped_j1"] += 1
                evals.append(GlobalDetectionEval(
                    class_name=str(class_name), conf=float(conf),
                    bbox_xyxy=bbox_t, center_px=(float(u), float(v)),
                    xy_base_m=xy_m, reach_m=reach, q1_goal_rad=q1_rad,
                    status="j1_limit", reason=f"J1-LIM {math.degrees(q1_rad):+.0f}deg",
                ))
                continue
            tgt = GlobalTarget(
                class_name=str(class_name), conf=float(conf),
                center_px=(float(u), float(v)),
                xy_base_m=xy_m,
                reach_m=reach, q1_goal_rad=q1_rad)
            kept_pairs.append((len(evals), tgt))
            evals.append(GlobalDetectionEval(
                class_name=str(class_name), conf=float(conf),
                bbox_xyxy=bbox_t, center_px=(float(u), float(v)),
                xy_base_m=xy_m, reach_m=reach, q1_goal_rad=q1_rad,
                status="ok", reason="OK",
            ))
    if not kept_pairs:
        return None, stats, evals
    best_conf = max(t.conf for _, t in kept_pairs)
    near = [(idx, t) for idx, t in kept_pairs if t.conf >= best_conf - float(conf_eps)]
    best_idx, best_tgt = min(near, key=lambda pair: (pair[1].reach_m, -pair[1].conf))
    evals[best_idx].selected = True
    return best_tgt, stats, evals


def select_global_lookat_target(
    yolo_results: list[Any],
    intr: GlobalIntrinsics,
    T_global2base: np.ndarray,
    *,
    z_plane_m: float,
    max_reach_m: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    conf_eps: float = 0.05,
    min_reach_m: float = 0.12,
    reach_slack_m: float = 0.0,
    mask_y_quantile: float = 0.5,
    evals_out: Optional[list[GlobalDetectionEval]] = None,
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
) -> tuple[Optional[GlobalTarget], dict[str, Any]]:
    """Best J1 look-at candidate on the table plane.

    Same policy as the wrist select_grasp_within_reach: drop detections
    whose ray misses the plane / exceeds max_reach_m + reach_slack_m / sits
    inside the <0.12 m dead zone / has less than j1_margin_rad of J1
    headroom / sits inside exclude_zones or exclude_classes, then pick the
    NEAREST of the near-top-confidence candidates.
    """
    tgt, stats, evals = evaluate_global_detections(
        yolo_results,
        intr,
        T_global2base,
        z_plane_m=z_plane_m,
        max_reach_m=max_reach_m,
        j1_limits=j1_limits,
        j1_margin_rad=j1_margin_rad,
        conf_eps=conf_eps,
        min_reach_m=min_reach_m,
        reach_slack_m=reach_slack_m,
        mask_y_quantile=mask_y_quantile,
        exclude_zones=exclude_zones,
        exclude_classes=exclude_classes,
    )
    if evals_out is not None:
        evals_out.extend(evals)
    return tgt, stats


def _project_table_polyline_px(
    pts_base: np.ndarray,
    intr: GlobalIntrinsics,
    T_global2base: np.ndarray,
    *,
    close_seam: bool = True,
) -> list[np.ndarray]:
    """Project base-frame 3D polyline points into split pixel polylines."""
    pts_arr = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
    n = int(pts_arr.shape[0])
    if n < 2:
        return []
    w = max(1, int(intr.width))
    h = max(1, int(intr.height))
    T_b2g = np.linalg.inv(np.asarray(T_global2base, dtype=np.float64))
    pts_cam = pts_arr @ T_b2g[:3, :3].T + T_b2g[:3, 3]
    in_front = np.isfinite(pts_cam).all(axis=1) & (pts_cam[:, 2] > 0.05)
    if not np.any(in_front):
        return []

    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    K = np.asarray(intr.K, dtype=np.float64).reshape(3, 3)
    if intr.model == "fisheye":
        d_flat = np.asarray(intr.D, dtype=np.float64).reshape(-1)
        d4 = np.zeros(4, dtype=np.float64)
        d4[:min(4, d_flat.size)] = d_flat[:min(4, d_flat.size)]
        proj, _ = cv2.fisheye.projectPoints(
            pts_cam[in_front].reshape(1, -1, 3), rvec, tvec, K, d4.reshape(4, 1))
    else:
        d_pin = np.asarray(intr.D, dtype=np.float64).reshape(1, -1)
        if d_pin.size == 0:
            d_pin = np.zeros((1, 5), dtype=np.float64)
        proj, _ = cv2.projectPoints(
            pts_cam[in_front].reshape(-1, 1, 3), rvec, tvec, K, d_pin)
    proj_2d = proj.reshape(-1, 2)

    pad = 0.25 * float(max(w, h))
    pts_px = np.zeros((n, 2), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    for k, idx in enumerate(np.where(in_front)[0]):
        u, v = float(proj_2d[k, 0]), float(proj_2d[k, 1])
        if math.isfinite(u) and math.isfinite(v) and (-pad <= u <= w + pad) and (-pad <= v <= h + pad):
            pts_px[idx] = (u, v)
            valid[idx] = True

    max_jump = float(max(w, h)) * 0.35
    segments: list[list[tuple[int, int]]] = []
    cur: list[tuple[int, int]] = []
    for i in range(n):
        if not valid[i]:
            if len(cur) >= 2:
                segments.append(cur)
            cur = []
            continue
        p = (int(round(float(pts_px[i, 0]))), int(round(float(pts_px[i, 1]))))
        if cur and math.hypot(float(p[0] - cur[-1][0]), float(p[1] - cur[-1][1])) > max_jump:
            if len(cur) >= 2:
                segments.append(cur)
            cur = [p]
            continue
        cur.append(p)
    if close_seam and valid[n - 1] and valid[0] and cur:
        p0 = (int(round(float(pts_px[0, 0]))), int(round(float(pts_px[0, 1]))))
        if math.hypot(float(p0[0] - cur[-1][0]), float(p0[1] - cur[-1][1])) <= max_jump:
            cur.append(p0)
    if len(cur) >= 2:
        segments.append(cur)
    return [np.asarray(seg, dtype=np.int32).reshape(-1, 1, 2) for seg in segments]


def project_table_ring_px(
    radius_m: float,
    z_plane_m: float,
    intr: GlobalIntrinsics,
    T_global2base: np.ndarray,
    *,
    n_samples: int = 120,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> list[np.ndarray]:
    """Project a base-frame horizontal ring at ``z_plane_m`` into image polylines.

    Splits segments at ``z_cam <= 0.05`` breaks, out-of-frame boundaries, or
    adjacent pixel jumps ``> max(w, h) * 0.35`` so wide-angle distortion never
    draws cross-frame fly-lines.
    """
    n = int(n_samples)
    if float(radius_m) <= 0.0 or n <= 0:
        return []
    cx, cy = float(center_xy[0]), float(center_xy[1])
    theta = np.linspace(-math.pi, math.pi, n, endpoint=False)
    pts_base = np.column_stack([
        cx + float(radius_m) * np.cos(theta),
        cy + float(radius_m) * np.sin(theta),
        np.full_like(theta, float(z_plane_m)),
    ]).astype(np.float64)
    return _project_table_polyline_px(pts_base, intr, T_global2base, close_seam=True)


def _put_label_tag(
    cv: Any,
    vis: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int],
    *,
    font_scale: float = 0.55,
    thickness: int = 2,
) -> None:
    """Render readable text with a dark backing box clamped inside the image."""
    h, w = int(vis.shape[0]), int(vis.shape[1])
    font = cv.FONT_HERSHEY_SIMPLEX
    line_aa = getattr(cv, "LINE_AA", 16)
    x, y = int(org[0]), int(org[1])
    if hasattr(cv, "getTextSize"):
        (tw, th), bl = cv.getTextSize(text, font, font_scale, thickness)
        x = max(2, min(max(2, w - tw - 6), x))
        y = max(th + 4, min(max(th + 4, h - bl - 2), y))
        cv.rectangle(vis, (x - 2, y - th - 4), (min(w - 1, x + tw + 4), min(h - 1, y + bl + 2)), (0, 0, 0), -1)
    else:
        x = max(2, min(max(2, w - 120), x))
        y = max(18, min(max(18, h - 6), y))
    cv.putText(vis, text, (x, y), font, font_scale, color, thickness, line_aa)


def _draw_table_ring(
    cv: Any,
    vis: np.ndarray,
    radius_m: float,
    z_plane_m: float,
    intr: GlobalIntrinsics,
    T_global2base: np.ndarray,
    color: tuple[int, int, int],
    thickness: int,
    label: Optional[str] = None,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> None:
    if float(radius_m) <= 0.0:
        return
    segs = project_table_ring_px(radius_m, z_plane_m, intr, T_global2base, center_xy=center_xy)
    if not segs:
        return
    line_aa = getattr(cv, "LINE_AA", 16)
    for seg in segs:
        cv.polylines(vis, [seg], False, color, thickness, line_aa)
    if label:
        h, w = int(vis.shape[0]), int(vis.shape[1])
        anchor: Optional[tuple[int, int]] = None
        for seg in segs:
            for pt in seg.reshape(-1, 2):
                px, py = int(pt[0]), int(pt[1])
                if 8 <= px <= w - 80 and 24 <= py <= h - 10:
                    anchor = (px + 4, py - 4)
                    break
            if anchor is not None:
                break
        if anchor is None:
            p0 = segs[0].reshape(-1, 2)[0]
            anchor = (int(p0[0]), int(p0[1]))
        _put_label_tag(cv, vis, label, anchor, color, font_scale=0.5, thickness=1)


def _draw_drop_zones(
    cv: Any,
    vis: np.ndarray,
    drop_zones: Sequence[Any],
    zone_counts: Optional[dict[str, int]],
    z_plane_m: float,
    intr: GlobalIntrinsics,
    T_global2base: np.ndarray,
) -> None:
    line_aa = getattr(cv, "LINE_AA", 16)
    h, w = int(vis.shape[0]), int(vis.shape[1])
    for dz in drop_zones:
        if isinstance(dz, dict):
            zname = str(dz.get("name", "zone"))
            xy = dz.get("xy_base_m", (0.0, 0.0))
            rad = float(dz.get("exclude_radius_m", 0.13) or 0.13)
            half_xy = dz.get("exclude_half_xy_m")
            yaw = float(dz.get("yaw_rad", 0.0) or 0.0)
            grid = dz.get("grid_shape", (2, 2))
            src = str(dz.get("source", "static"))
        else:
            zname = str(getattr(dz, "name", "zone"))
            xy = getattr(dz, "xy_base_m", (0.0, 0.0))
            rad = float(getattr(dz, "exclude_radius_m", 0.13) or 0.13)
            half_xy = getattr(dz, "exclude_half_xy_m", None)
            yaw = float(getattr(dz, "yaw_rad", 0.0) or 0.0)
            grid = getattr(dz, "grid_shape", (2, 2))
            src = str(getattr(dz, "source", "static"))
        zx, zy = float(xy[0]), float(xy[1])
        cap = max(1, int(grid[0]) * int(grid[1]))
        cnt = int((zone_counts or {}).get(zname, 0))
        src_tag = "dyn" if "dynamic" in src else ("taught" if src == "taught" else "static")
        color = (255, 180, 255) if "dynamic" in src else (255, 255, 0)
        lbl = f"{zname} [{cnt}/{cap}] ({src_tag})"
        if half_xy is not None and len(half_xy) == 2:
            hx, hy = float(half_xy[0]), float(half_xy[1])
            corners_local = np.array(
                [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
            cy, sy = math.cos(yaw), math.sin(yaw)
            pts_b = np.column_stack([
                zx + cy * corners_local[:, 0] - sy * corners_local[:, 1],
                zy + sy * corners_local[:, 0] + cy * corners_local[:, 1],
                np.full(4, float(z_plane_m)),
            ])
            segs = _project_table_polyline_px(pts_b, intr, T_global2base, close_seam=True)
            for seg in segs:
                cv.polylines(vis, [seg], False, color, 2, line_aa)
            if segs:
                p0 = segs[0].reshape(-1, 2)[0]
                ax = max(8, min(w - 140, int(p0[0])))
                ay = max(24, min(h - 10, int(p0[1])))
                _put_label_tag(cv, vis, lbl, (ax, ay), color, font_scale=0.5, thickness=1)
        else:
            _draw_table_ring(
                cv, vis, rad, z_plane_m, intr, T_global2base,
                color, 2, label=lbl, center_xy=(zx, zy),
            )


def render_global_overlay(
    bgr: Optional[np.ndarray],
    intr: GlobalIntrinsics,
    bridge: Optional[BridgeExtrinsics],
    evals: Sequence[GlobalDetectionEval],
    *,
    z_plane_m: float,
    max_reach_m: float,
    min_reach_m: float = 0.12,
    reach_slack_m: float = 0.0,
    fps_value: float = 0.0,
    err_text: Optional[str] = None,
    raw_boxes: Optional[Sequence[tuple[str, float, tuple[int, int, int, int]]]] = None,
    drop_zones: Sequence[Any] = (),
    zone_counts: Optional[dict[str, int]] = None,
    cv2_mod: Any = None,
) -> np.ndarray:
    """Render the global camera pane with reachability rings, drop zones, boxes, and reasons."""
    cv = cv2_mod or cv2
    if bgr is None:
        vis = np.zeros((480, 854, 3), dtype=np.uint8)
        msg = f"NO GLOBAL FRAME: {err_text or 'stale'}"
        cv.putText(vis, msg, (24, 240), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return vis

    vis = bgr.copy()
    eff_intr = adapt_intrinsics_to_frame(intr, vis.shape[:2])
    h, w = int(vis.shape[0]), int(vis.shape[1])

    if bridge is not None:
        _draw_table_ring(
            cv, vis, float(min_reach_m), z_plane_m, eff_intr,
            bridge.T_global2base, (220, 200, 0), 2, label=f"{float(min_reach_m):.2f}m",
        )
        if float(max_reach_m) > 0.0:
            _draw_table_ring(
                cv, vis, float(max_reach_m), z_plane_m, eff_intr,
                bridge.T_global2base, (255, 190, 0), 2, label=f"{float(max_reach_m):.2f}m",
            )
            if float(reach_slack_m) > 0.0:
                _draw_table_ring(
                    cv, vis, float(max_reach_m) + float(reach_slack_m), z_plane_m,
                    eff_intr, bridge.T_global2base, (160, 110, 0), 1,
                )
        if drop_zones:
            _draw_drop_zones(
                cv, vis, drop_zones, zone_counts, z_plane_m, eff_intr, bridge.T_global2base,
            )
    else:
        _put_label_tag(
            cv, vis, "[GLOBAL: UNCALIBRATED - press B]", (12, 60),
            (0, 165, 255), font_scale=0.65, thickness=2,
        )
        for cls_name, conf, bbox in (raw_boxes or ()):
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            cv.rectangle(vis, (x1, y1), (x2, y2), (180, 200, 0), 2)
            ty = y1 - 6 if y1 >= 26 else min(h - 8, y2 + 18)
            _put_label_tag(
                cv, vis, f"{cls_name} {float(conf):.2f} [NO-BRIDGE]",
                (x1, ty), (180, 200, 0), font_scale=0.5, thickness=1,
            )

    n_tot = len(evals)
    n_ok = 0
    for ev in evals:
        x1, y1, x2, y2 = ev.bbox_xyxy
        if ev.status == "ok":
            n_ok += 1
        if ev.selected:
            color, thickness = (0, 255, 0), 3
            r_s = f"{ev.reach_m:.2f}m" if ev.reach_m is not None else "?"
            j1_s = f"{math.degrees(ev.q1_goal_rad):+.0f}" if ev.q1_goal_rad is not None else "?"
            label = f"* {ev.class_name} {ev.conf:.2f} r={r_s} J1={j1_s} [OK]"
        elif ev.status == "ok":
            color, thickness = (80, 220, 80), 2
            r_s = f"{ev.reach_m:.2f}m" if ev.reach_m is not None else "?"
            j1_s = f"{math.degrees(ev.q1_goal_rad):+.0f}" if ev.q1_goal_rad is not None else "?"
            label = f"{ev.class_name} {ev.conf:.2f} r={r_s} J1={j1_s} [OK]"
        elif ev.status in ("drop_zone", "tray"):
            color = (220, 140, 180) if ev.status == "tray" else (200, 180, 80)
            thickness = 2
            label = f"{ev.class_name} {ev.conf:.2f} [{ev.reason}]"
        else:
            color = (0, 0, 255) if ev.status in ("j1_limit", "no_ray") else (0, 140, 255)
            thickness = 2
            label = f"{ev.class_name} {ev.conf:.2f} [{ev.reason}]"

        cv.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        cx, cy = int(round(ev.center_px[0])), int(round(ev.center_px[1]))
        if 0 <= cx < w and 0 <= cy < h:
            cv.circle(vis, (cx, cy), 4, color, -1)
        ty = y1 - 6 if y1 >= 26 else min(h - 8, y2 + 18)
        _put_label_tag(cv, vis, label, (x1, ty), color, font_scale=0.5, thickness=1)

    _put_label_tag(
        cv, vis, f"GLOBAL | {float(fps_value):.1f}fps | ok={n_ok}/{n_tot}",
        (12, 28), (255, 255, 255), font_scale=0.65, thickness=2,
    )
    return vis
