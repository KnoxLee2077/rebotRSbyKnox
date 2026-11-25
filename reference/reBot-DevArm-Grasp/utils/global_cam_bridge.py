"""Global desk camera bridge (task book 20261123-06 T1).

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

import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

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
                count += 1
                with self._lock:
                    self._frame, self._ts = frame, now
                    self._err = None
                    if now - t0 >= 1.0:
                        self.fps = count / (now - t0)
                        t0, count = now, 0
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


def load_or_estimate_global_intrinsics(
    calib_dir: Path,
    width: int = 1920,
    height: int = 1080,
    default_hfov_deg: float = 86.0,
    log: Callable[[str], None] = print,
) -> GlobalIntrinsics:
    """intrinsics.npz when present (K, D, optional distortion_model +
    image_size), else the pinhole estimate of the Linear preset.

    A resolution mismatch with a consistent aspect ratio rescales
    fx/fy/cx/cy linearly; a mismatched aspect only warns (the crop is
    still the best available estimate).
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
        if (w0, h0) != (int(width), int(height)):
            s = float(width) / float(w0)
            if w0 * int(height) != h0 * int(width):
                log(f"[GlobalCam][WARN] 标定内参 {w0}x{h0} 与采集 {width}x{height} "
                    "长宽比不一致——仍按宽度比例缩放")
            K[0, 0] *= s
            K[0, 2] *= s
            K[1, 1] *= s
            K[1, 2] *= s
        return GlobalIntrinsics(
            K=K, D=D, model=model, width=int(width), height=int(height),
            source="calibrated_npz")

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


# ---------------------------------------------------------------------------
# Marker pose + the shared-view "paper bridge" solve
# ---------------------------------------------------------------------------

def detect_marker_global(
    bgr: np.ndarray,
    intr: GlobalIntrinsics,
    marker_length_m: float,
    dict_id: int = 0,
    target_marker_id: Optional[int] = 0,
) -> Optional[MarkerPose]:
    """ArUco pose through the global camera (pinhole or fisheye).

    Pinhole -> ArUcoDetector.detect verbatim. Fisheye -> the raw corner
    detection, each corner through cv2.fisheye.undistortPoints into the
    ideal pinhole image, then the shared solvePnP with D=0.
    """
    if bgr is None:
        return None
    detector = ArUcoDetector(marker_length_m, dict_id, target_marker_id)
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


def solve_bridge_extrinsics(
    samples: list[tuple[np.ndarray, np.ndarray]],
    max_spread_m: float = 0.005,
    max_marker_tilt_deg: float = 15.0,
) -> BridgeExtrinsics:
    """T_global2base from co-visible marker pairs (T_marker2base_i,
    T_marker2global_i).

    Rejects a moved page/arm (per-axis translation spread > max_spread_m)
    and a page not lying flat on the table (marker z-axis tilted more than
    max_marker_tilt_deg from base vertical).
    """
    if not samples:
        raise ValueError("无双机共视样本")
    t_base = np.stack([np.asarray(s[0], dtype=np.float64)[:3, 3] for s in samples])
    spread = float(np.max(np.ptp(t_base, axis=0)))
    if spread > float(max_spread_m):
        raise ValueError(
            f"标定纸/机械臂在采样期间移动：帧间极差 {spread * 1000:.1f} mm "
            f"> {float(max_spread_m) * 1000:.1f} mm")
    R_mean_marker = np.mean(
        np.stack([np.asarray(s[0], dtype=np.float64)[:3, :3] for s in samples]), axis=0)
    if abs(float(R_mean_marker[2, 2])) < math.cos(math.radians(float(max_marker_tilt_deg))):
        raise ValueError(
            f"标定纸未平放：法向与桌面竖直方向夹角 > {float(max_marker_tilt_deg):.0f}°，"
            "请将纸平铺于桌面后重按 B")
    ts, rs = [], []
    for t_b, t_g in samples:
        t_g2b = np.asarray(t_b, dtype=np.float64) @ np.linalg.inv(np.asarray(t_g, dtype=np.float64))
        ts.append(t_g2b[:3, 3])
        rs.append(t_g2b[:3, :3])
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = _nearest_rotation_matrix(np.mean(np.stack(rs), axis=0))
    out[:3, 3] = np.mean(np.stack(ts), axis=0)
    return BridgeExtrinsics(
        T_global2base=out,
        marker_z_base_m=float(np.median(t_base[:, 2])),
        n_samples=len(samples),
        spread_m=spread)


def save_bridge_extrinsics(path: Path, ext: BridgeExtrinsics) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(path),
        T_global2base=np.asarray(ext.T_global2base, dtype=np.float64),
        marker_z_base_m=np.array(
            [np.nan if ext.marker_z_base_m is None else float(ext.marker_z_base_m)]),
        n_samples=np.array([int(ext.n_samples)]),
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
    return BridgeExtrinsics(
        T_global2base=T,
        marker_z_base_m=None if not math.isfinite(z) else z,
        n_samples=n, spread_m=0.0)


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


def _det_center_px(result: Any, index: int, bbox: tuple[int, int, int, int],
                   image_shape: tuple[int, int]) -> tuple[float, float]:
    """Instance centre: mask pixel mean when a mask exists, else bbox centre."""
    mask = _instance_mask(result, index, image_shape)
    if mask is not None:
        ys, xs = np.nonzero(mask > 0)
        if len(xs) > 0:
            return (float(np.mean(xs)), float(np.mean(ys)))
    return ((float(bbox[0]) + float(bbox[2])) / 2.0,
            (float(bbox[1]) + float(bbox[3])) / 2.0)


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
) -> tuple[Optional[GlobalTarget], dict[str, Any]]:
    """Best J1 look-at candidate on the table plane.

    Same policy as the wrist select_grasp_within_reach: drop detections
    whose ray misses the plane / exceeds max_reach_m / sits inside the
    <0.12 m dead zone / has less than j1_margin_rad of J1 headroom, then
    pick the NEAREST of the near-top-confidence candidates. The q1 goal
    reuses j1_needed_rad (J1 = -atan2(y, x), the verified sign).
    """
    stats: dict[str, Any] = {
        "detections": 0, "no_ray": 0, "dropped_reach": 0,
        "dropped_close": 0, "dropped_j1": 0,
    }
    shape = (intr.height, intr.width)
    kept: list[GlobalTarget] = []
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
                continue
            img_shape = tuple(getattr(result, "orig_shape", shape)[:2]) or shape
            u, v = _det_center_px(result, i, bbox, img_shape)
            hit = ray_plane_xy_base(u, v, intr, T_global2base, z_plane_m)
            if hit is None:
                stats["no_ray"] += 1
                continue
            reach = float(math.hypot(hit[0], hit[1]))
            if float(max_reach_m) > 0.0 and reach > float(max_reach_m):
                stats["dropped_reach"] += 1
                continue
            if reach < float(min_reach_m):
                stats["dropped_close"] += 1
                continue
            margin = j1_reach_margin_rad(hit, float(j1_limits[0]), float(j1_limits[1]))
            if margin < float(j1_margin_rad):
                stats["dropped_j1"] += 1
                continue
            kept.append(GlobalTarget(
                class_name=str(class_name), conf=float(conf),
                center_px=(float(u), float(v)),
                xy_base_m=(float(hit[0]), float(hit[1])),
                reach_m=reach, q1_goal_rad=j1_needed_rad(hit)))
    if not kept:
        return None, stats
    best_conf = max(t.conf for t in kept)
    near = [t for t in kept if t.conf >= best_conf - float(conf_eps)]
    return min(near, key=lambda t: (t.reach_m, -t.conf)), stats
