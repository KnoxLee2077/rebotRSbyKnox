"""L3 real-time 3D desktop scene modeling worker & facade (task book 20261128-05 Rev.1 / 20261130-03 T8)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import threading
import time
from typing import Any, Optional, Sequence

import numpy as np

try:
    from .base_frame_grasp import plane_height_at
    from .rs_kinematics.model import RobotModel, TCP_FRAME, get_shared_robot_model
    from .scene_3d_ref import (  # noqa: F401
        BIN_HEADER_STRUCT,
        BIN_MAGIC,
        MESH_HEADER_STRUCT,
        MESH_HEIGHT_TOP_M,
        MESH_MAGIC,
        MESH_VERT_DTYPE,
        EmptyTableReference,
        Scene3DConfig,
        SelfMaskTracker,
        _box_corners_from_pose,
        _cfg_bool,
        _cfg_bounds,
        _cfg_num,
        _cfg_str,
        _cfg_vec3,
        _get_shared_robot_model,
        _mesh_index_maps,
        _resample_bool,
        backproject_pixels,
        bottom_edge_connected,
        build_rgbd_surface_mesh,
        build_robot_visual_state,
        build_voxel_esdf,
        empty_mesh_packet,
        finish_self_mask,
        neighbor_support_filter,
        pack_mesh_binary,
        parse_scene_3d_config,
        self_calib_acc,
    )
    from .scene_3d_calib import (  # noqa: F401
        DepthTemporalDenoiser,
        DesktopFoundationCalibrator,
        Object3DTracker,
        Scene3DLogger,
        _ray_table_ground_point,
        extract_3d_objects,
    )
except ImportError:  # pragma: no cover
    from base_frame_grasp import plane_height_at
    from rs_kinematics.model import RobotModel, TCP_FRAME, get_shared_robot_model
    from scene_3d_ref import (  # noqa: F401
        BIN_HEADER_STRUCT,
        BIN_MAGIC,
        MESH_HEADER_STRUCT,
        MESH_HEIGHT_TOP_M,
        MESH_MAGIC,
        MESH_VERT_DTYPE,
        EmptyTableReference,
        Scene3DConfig,
        SelfMaskTracker,
        _box_corners_from_pose,
        _cfg_bool,
        _cfg_bounds,
        _cfg_num,
        _cfg_str,
        _cfg_vec3,
        _get_shared_robot_model,
        _mesh_index_maps,
        _resample_bool,
        backproject_pixels,
        bottom_edge_connected,
        build_rgbd_surface_mesh,
        build_robot_visual_state,
        build_voxel_esdf,
        empty_mesh_packet,
        finish_self_mask,
        neighbor_support_filter,
        pack_mesh_binary,
        parse_scene_3d_config,
        self_calib_acc,
    )
    from scene_3d_calib import (  # noqa: F401
        DepthTemporalDenoiser,
        DesktopFoundationCalibrator,
        Object3DTracker,
        Scene3DLogger,
        _ray_table_ground_point,
        extract_3d_objects,
    )


# Binary serializer + Async Snapshot Worker
# ---------------------------------------------------------------------------

def _downsample_points(arr: np.ndarray, max_points: int) -> np.ndarray:
    if len(arr) <= max_points:
        return arr.astype(np.float32, copy=False)
    step = float(len(arr)) / float(max_points)
    idx = np.floor(np.arange(max_points) * step).astype(np.int64)
    return arr[idx].astype(np.float32, copy=False)


def pack_scene_binary(
    *,
    seq: int,
    denoised_xyzrgb: np.ndarray,
    raw_xyzrgb: np.ndarray,
    occ_xyzrgb: np.ndarray,
    unk_xyz: np.ndarray,
    esdf_slice: np.ndarray,
    esdf_z_m: float,
    cfg: Scene3DConfig,
) -> bytes:
    """Pack point clouds, voxels, and 2D ESDF slice into an aligned S3D1 binary packet."""
    den = np.ascontiguousarray(denoised_xyzrgb.reshape(-1, 6), dtype=np.float32) if len(denoised_xyzrgb) else np.zeros((0, 6), dtype=np.float32)
    raw = np.ascontiguousarray(raw_xyzrgb.reshape(-1, 6), dtype=np.float32) if len(raw_xyzrgb) else np.zeros((0, 6), dtype=np.float32)
    occ = np.ascontiguousarray(occ_xyzrgb.reshape(-1, 6), dtype=np.float32) if len(occ_xyzrgb) else np.zeros((0, 6), dtype=np.float32)
    unk = np.ascontiguousarray(unk_xyz.reshape(-1, 3), dtype=np.float32) if len(unk_xyz) else np.zeros((0, 3), dtype=np.float32)
    esdf_2d = np.ascontiguousarray(esdf_slice, dtype=np.float32)
    enx, eny = int(esdf_2d.shape[0]), int(esdf_2d.shape[1])

    hdr = BIN_HEADER_STRUCT.pack(
        BIN_MAGIC,
        int(seq) & 0xFFFFFFFF,
        len(den),
        len(raw),
        len(occ),
        len(unk),
        enx,
        eny,
        float(esdf_z_m),
        float(cfg.voxel_size_m),
        float(cfg.workspace_x_m[0]),
        float(cfg.workspace_y_m[0]),
        float(cfg.workspace_x_m[1]),
        float(cfg.workspace_y_m[1]),
    )
    return hdr + den.tobytes() + raw.tobytes() + occ.tobytes() + unk.tobytes() + esdf_2d.tobytes()


@dataclass(frozen=True)
class Scene3DSnapshot:
    """Immutable read-only snapshot produced by ``Scene3DWorker``."""

    seq: int
    stamp_mono: float
    latency_ms: float
    fps: float
    state_dict: dict[str, Any]
    binary_packet: bytes
    mesh_packet: bytes = b""
    plane_stats: dict[str, Any] = field(default_factory=dict)
    objects: list[dict[str, Any]] = field(default_factory=list)
    mesh_rgb_source: Optional[tuple[np.ndarray, np.ndarray]] = None


class Scene3DWorker:
    """Capacity-1 non-blocking 3D modeling daemon thread."""

    def __init__(
        self,
        cfg: Scene3DConfig,
        *,
        robot_model: Optional[RobotModel] = None,
        on_sdk_filter_toggle: Optional[Any] = None,
        initial_sdk_filters_active: Optional[Sequence[str]] = None,
    ) -> None:
        self._base_cfg = replace(cfg)
        self._cfg = replace(cfg)
        self._robot_model = robot_model
        self._on_sdk_filter_toggle = on_sdk_filter_toggle
        self._sdk_filters_enabled = bool(cfg.sdk_depth_filters)
        self._sdk_filters_active: list[str] = (
            [str(x) for x in initial_sdk_filters_active]
            if (self._sdk_filters_enabled and initial_sdk_filters_active)
            else []
        )
        self._show_raw = False
        self._cv = threading.Condition()
        self._closed = False
        self._paused = False
        self._pending: Optional[tuple[Any, ...]] = None
        self._cached_frame: Optional[tuple[Any, ...]] = None
        self._reprocess_requested = False

        self._latest: Optional[Scene3DSnapshot] = None
        self._seq = 0
        self._last_submit_mono = 0.0
        self._last_done_mono = 0.0
        self._fps_ema = 0.0
        self._last_q_prev: Optional[np.ndarray] = None

        self._self_mask = SelfMaskTracker(rows=2)
        self._denoiser = DepthTemporalDenoiser(
            window=self._cfg.temporal_window,
            reset_dq_deg=self._cfg.temporal_reset_dq_deg,
            min_depth_m=self._cfg.min_depth_m,
            max_depth_m=self._cfg.max_depth_m,
            rust_backend=bool(getattr(self._cfg, "rust_backend", False)),
        )
        self._calibrator = DesktopFoundationCalibrator()
        self._empty_ref = EmptyTableReference()
        self._tracker = Object3DTracker()
        self._force_keyframe = False
        self._prev_q_speed_sample: Optional[tuple[float, np.ndarray]] = None
        self._live_map: Optional[Any] = None
        if self._cfg.persistent_map_enabled:
            from utils.live_world_map import PersistentWorldMap  # noqa: PLC0415

            self._live_map = PersistentWorldMap(
                self._cfg.persistent_map, use_rust=bool(getattr(self._cfg, "rust_backend", False))
            )

        self._logger = Scene3DLogger(
            self._cfg.log_dir,
            keyframe_interval_s=self._cfg.log_keyframe_interval_s,
            max_keyframes=self._cfg.log_max_keyframes,
        )
        if cfg.log_enabled:
            self._logger.start()

        self._th = threading.Thread(target=self._run, name="scene-3d-worker", daemon=True)
        self._th.start()

    @property
    def cfg(self) -> Scene3DConfig:
        with self._cv:
            return replace(self._cfg)

    def current_options(self) -> dict[str, Any]:
        with self._cv:
            return self._options_dict_locked()

    def _options_dict_locked(self) -> dict[str, Any]:
        return {
            "show_raw": bool(self._show_raw),
            "enable_temporal": self._cfg.temporal_window > 1,
            "enable_flying": bool(self._cfg.flying_pixel_filter),
            "self_mask_enabled": bool(self._cfg.self_mask_enabled),
            "enable_plane_correction": bool(self._cfg.plane_correction_enabled),
            "plane_refit_exclude_objects": bool(self._cfg.plane_refit_exclude_objects),
            "track_enabled": bool(self._cfg.track_enabled),
            "voxel_size_m": float(self._cfg.voxel_size_m),
            "esdf_slice_z_m": float(self._cfg.esdf_slice_z_m),
            "gripper_mask_bottom_frac": float(self._cfg.gripper_mask_bottom_frac),
            "camera_box_tcp": {
                "size_m": list(self._cfg.camera_box_size_m),
                "center_offset_from_cam_m": list(self._cfg.camera_box_offset_m),
            },
            "sdk_depth_filters": bool(self._sdk_filters_enabled),
            "sdk_filters_active": list(self._sdk_filters_active),
            "mesh_enabled": bool(self._cfg.mesh_enabled),
            "mesh_stride": int(self._cfg.mesh_stride),
            "mesh_shade_mode": str(self._cfg.mesh_shade_mode),
            "edge_filter_mode": str(self._cfg.edge_filter_mode),
            "hide_unconfirmed_tracks": bool(self._cfg.hide_unconfirmed_tracks),
            "persistent_map_enabled": bool(self._cfg.persistent_map_enabled),
            "log_enabled": bool(self._logger.active),
            "log_frames": int(self._logger.frames_count),
            "log_keyframes": int(self._logger.keyframes_count),
            "log_dir": str(self._logger.session_dir) if self._logger.session_dir is not None else "",
        }

    def update_options(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate & apply live UI option toggles; wakes worker immediately."""
        if not isinstance(patch, dict):
            raise ValueError("options patch must be a dict")
        with self._cv:
            new_cfg = replace(self._cfg)
            show_raw = self._show_raw
            if "show_raw" in patch:
                if not isinstance(patch["show_raw"], bool):
                    raise ValueError("show_raw must be bool")
                show_raw = bool(patch["show_raw"])
            if "enable_temporal" in patch:
                if not isinstance(patch["enable_temporal"], bool):
                    raise ValueError("enable_temporal must be bool")
                new_cfg.temporal_window = max(2, self._base_cfg.temporal_window) if patch["enable_temporal"] else 1
                self._denoiser.window = new_cfg.temporal_window
                if new_cfg.temporal_window == 1:
                    self._denoiser.reset()
            if "enable_flying" in patch:
                if not isinstance(patch["enable_flying"], bool):
                    raise ValueError("enable_flying must be bool")
                new_cfg.flying_pixel_filter = bool(patch["enable_flying"])
            if "self_mask_enabled" in patch:
                if not isinstance(patch["self_mask_enabled"], bool):
                    raise ValueError("self_mask_enabled must be bool")
                new_cfg.self_mask_enabled = bool(patch["self_mask_enabled"])
            if "enable_plane_correction" in patch:
                if not isinstance(patch["enable_plane_correction"], bool):
                    raise ValueError("enable_plane_correction must be bool")
                new_cfg.plane_correction_enabled = bool(patch["enable_plane_correction"])
            if "plane_refit_exclude_objects" in patch:
                if not isinstance(patch["plane_refit_exclude_objects"], bool):
                    raise ValueError("plane_refit_exclude_objects must be bool")
                new_cfg.plane_refit_exclude_objects = bool(patch["plane_refit_exclude_objects"])
            if "track_enabled" in patch:
                if not isinstance(patch["track_enabled"], bool):
                    raise ValueError("track_enabled must be bool")
                new_cfg.track_enabled = bool(patch["track_enabled"])
                if not new_cfg.track_enabled:
                    self._tracker.reset()
            if "voxel_size_m" in patch:
                new_cfg.voxel_size_m = _cfg_num(patch, "voxel_size_m", new_cfg.voxel_size_m, lo=0.003, hi=0.05, where="options")
            if "esdf_slice_z_m" in patch:
                new_cfg.esdf_slice_z_m = _cfg_num(
                    patch, "esdf_slice_z_m", new_cfg.esdf_slice_z_m,
                    lo=new_cfg.workspace_z_m[0], hi=new_cfg.workspace_z_m[1], where="options",
                )
            if "gripper_mask_bottom_frac" in patch:
                new_cfg.gripper_mask_bottom_frac = _cfg_num(
                    patch, "gripper_mask_bottom_frac", new_cfg.gripper_mask_bottom_frac, lo=0.0, hi=0.45, where="options"
                )
            if "camera_box_tcp" in patch:
                cbox = patch["camera_box_tcp"]
                if not isinstance(cbox, dict):
                    raise ValueError("camera_box_tcp must be dict")
                if "size_m" in cbox:
                    new_cfg.camera_box_size_m = _cfg_vec3(cbox, "size_m", new_cfg.camera_box_size_m, "camera_box_tcp", positive=True)
                if "center_offset_from_cam_m" in cbox:
                    new_cfg.camera_box_offset_m = _cfg_vec3(
                        cbox, "center_offset_from_cam_m", new_cfg.camera_box_offset_m, "camera_box_tcp", positive=False
                    )
            if "mesh_enabled" in patch:
                if not isinstance(patch["mesh_enabled"], bool):
                    raise ValueError("mesh_enabled must be bool")
                new_cfg.mesh_enabled = bool(patch["mesh_enabled"])
            if "mesh_stride" in patch:
                new_cfg.mesh_stride = _cfg_num(patch, "mesh_stride", new_cfg.mesh_stride, lo=1, hi=8, where="options", integer=True)
            if "mesh_shade_mode" in patch:
                mode = patch["mesh_shade_mode"]
                if mode not in ("rgb_height", "rgb", "height"):
                    raise ValueError("mesh_shade_mode must be rgb_height|rgb|height")
                new_cfg.mesh_shade_mode = str(mode)
            if "edge_filter_mode" in patch:
                mode = patch["edge_filter_mode"]
                if mode not in ("neighbor_support", "range", "off"):
                    raise ValueError("edge_filter_mode must be neighbor_support|range|off")
                new_cfg.edge_filter_mode = str(mode)
            if "hide_unconfirmed_tracks" in patch:
                if not isinstance(patch["hide_unconfirmed_tracks"], bool):
                    raise ValueError("hide_unconfirmed_tracks must be bool")
                new_cfg.hide_unconfirmed_tracks = bool(patch["hide_unconfirmed_tracks"])
            if "persistent_map_enabled" in patch:
                if not isinstance(patch["persistent_map_enabled"], bool):
                    raise ValueError("persistent_map_enabled must be bool")
                pm_on = bool(patch["persistent_map_enabled"])
                new_cfg.persistent_map = replace(new_cfg.persistent_map, enabled=pm_on)
                if pm_on and self._live_map is None:
                    from utils.live_world_map import PersistentWorldMap  # noqa: PLC0415

                    self._live_map = PersistentWorldMap(
                        new_cfg.persistent_map, use_rust=bool(getattr(new_cfg, "rust_backend", False))
                    )
            self._cfg = new_cfg
            self._show_raw = show_raw
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()
            return self._options_dict_locked()

    def set_sdk_depth_filters(self, enabled: bool) -> dict[str, Any]:
        """Hot-swap the Orbbec SDK depth filter chain via the mounted callback.

        Fail-safe: if no callback is mounted or the driver call raises, the
        flag is kept but ``sdk_filters_active`` stays empty — raw depth keeps
        flowing and ``last_frame_meta`` records the degradation.
        """
        enabled = bool(enabled)
        active: list[str] = []
        err: Optional[str] = None
        if enabled and self._on_sdk_filter_toggle is not None:
            try:
                res = self._on_sdk_filter_toggle(True)
                if isinstance(res, (list, tuple)):
                    active = [str(x) for x in res]
            except Exception as exc:  # noqa: BLE001 - fail-safe degrade to raw depth
                err = str(exc)
        elif not enabled and self._on_sdk_filter_toggle is not None:
            try:
                self._on_sdk_filter_toggle(False)
            except Exception:
                pass
        with self._cv:
            self._sdk_filters_enabled = enabled
            self._sdk_filters_active = active if enabled else []
            self._cv.notify_all()
        out = {"enabled": enabled, "active": list(self._sdk_filters_active), "error": err}
        return out

    def sdk_filter_status(self) -> dict[str, Any]:
        with self._cv:
            return {
                "enabled": bool(self._sdk_filters_enabled),
                "active": list(self._sdk_filters_active),
            }

    def logging_status(self) -> dict[str, Any]:
        with self._cv:
            return self._logger.status_dict()

    def start_recording(self) -> dict[str, Any]:
        """Start (or resume) the diagnostic session recorder."""
        with self._cv:
            cfg = self._cfg
            if self._logger._closed or self._logger._session_dir is None:
                self._logger = Scene3DLogger(
                    cfg.log_dir,
                    keyframe_interval_s=cfg.log_keyframe_interval_s,
                    max_keyframes=cfg.log_max_keyframes,
                )
            path = self._logger.start()
            self._cv.notify_all()
            return {"active": self._logger.active, "dir": str(path) if path else ""}

    def stop_recording(self) -> dict[str, Any]:
        """Flush frames.jsonl and write summary.json; session dir is kept."""
        with self._cv:
            self._logger.close()
            self._logger._closed = True
            self._cv.notify_all()
            return self._logger.status_dict()

    def capture_diagnostic_frame(self) -> dict[str, Any]:
        """Force one anomaly keyframe on the next processed frame."""
        with self._cv:
            self._force_keyframe = True
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()
            return {"queued": self._cached_frame is not None}

    def request_self_mask_calib(self) -> None:
        with self._cv:
            self._self_mask.request_calib(self._cfg.ref_frames)
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def clear_self_mask(self) -> None:
        with self._cv:
            self._self_mask.clear_calib()
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def request_empty_table_calib(self) -> None:
        with self._cv:
            self._empty_ref.start_capture(self._cfg.ref_frames)
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def clear_empty_table(self) -> None:
        with self._cv:
            self._empty_ref.clear()
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def clear_persistent_map(self) -> None:
        with self._cv:
            if self._live_map is not None:
                self._live_map.reset()
            if self._cached_frame is not None and not self._paused:
                self._reprocess_requested = True
            self._cv.notify_all()

    def submit(
        self,
        color_bgr: np.ndarray,
        depth_mm: np.ndarray,
        K: np.ndarray,
        T_cam2base: Optional[np.ndarray],
        q6: Optional[Sequence[float]] = None,
        *,
        grasps: Optional[Sequence[Any]] = None,
        T_hand_eye: Optional[np.ndarray] = None,
        force: bool = False,
        q_speed_rad_s: Optional[float] = None,
    ) -> bool:
        """Capacity-1 non-blocking submission; drops older unconsumed frame."""
        if color_bgr is None or depth_mm is None or K is None:
            return False
        now = time.monotonic()
        q_arr = None if q6 is None else np.asarray(q6, dtype=np.float64).copy()
        eff_qd = q_speed_rad_s
        if eff_qd is None and q_arr is not None and q_arr.size >= 6 and np.all(np.isfinite(q_arr[:6])):
            if self._prev_q_speed_sample is not None:
                prev_t, prev_q = self._prev_q_speed_sample
                dt = now - prev_t
                if dt > 1e-4:
                    eff_qd = float(np.max(np.abs(q_arr[:6] - prev_q[:6])) / dt)
            self._prev_q_speed_sample = (now, q_arr[:6].copy())
        with self._cv:
            if self._closed or self._paused:
                return False
            min_dt = 1.0 / max(0.5, float(self._cfg.target_hz))
            if not force and (now - self._last_submit_mono) < min_dt and self._pending is not None:
                return False
            self._last_submit_mono = now
            self._pending = (
                np.asarray(color_bgr).copy(),
                np.asarray(depth_mm).copy(),
                np.asarray(K, dtype=np.float64).copy(),
                None if T_cam2base is None else np.asarray(T_cam2base, dtype=np.float64).copy(),
                q_arr,
                list(grasps) if grasps is not None else None,
                None if T_hand_eye is None else np.asarray(T_hand_eye, dtype=np.float64).copy(),
                eff_qd,
            )
            self._cv.notify_all()
            return True

    def get_latest(self) -> Optional[Scene3DSnapshot]:
        with self._cv:
            return self._latest

    def quiesce(self, *, clear_temporal: bool = True) -> None:
        with self._cv:
            self._paused = True
            self._pending = None
            self._reprocess_requested = False
            if clear_temporal:
                self._denoiser.reset()
            self._cv.notify_all()

    def resume(self) -> None:
        with self._cv:
            self._paused = False
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._pending = None
            self._reprocess_requested = False
            self._cv.notify_all()
        try:
            self._logger.close()
        except Exception:
            pass
        if self._th.is_alive() and self._th is not threading.current_thread():
            self._th.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            item: Optional[tuple[Any, ...]] = None
            with self._cv:
                while not self._closed:
                    if self._paused:
                        self._cv.wait()
                        continue
                    if self._pending is not None:
                        item = self._pending
                        self._pending = None
                        self._cached_frame = item
                        self._reprocess_requested = False
                        break
                    if self._reprocess_requested and self._cached_frame is not None:
                        item = self._cached_frame
                        self._reprocess_requested = False
                        break
                    self._cv.wait()
                if self._closed:
                    return
            if item is None:
                continue
            try:
                snap = self._process_item(item)
            except Exception as exc:
                snap = self._error_snapshot(f"建模异常: {exc}")
            with self._cv:
                self._latest = snap

    def _error_snapshot(self, msg: str) -> Scene3DSnapshot:
        with self._cv:
            self._seq += 1
            seq = self._seq
            cfg = replace(self._cfg)
            opts = self._options_dict_locked()
        zero_esdf = np.zeros((2, 2), dtype=np.float32)
        pkt = pack_scene_binary(
            seq=seq,
            denoised_xyzrgb=np.zeros((0, 6), dtype=np.float32),
            raw_xyzrgb=np.zeros((0, 6), dtype=np.float32),
            occ_xyzrgb=np.zeros((0, 6), dtype=np.float32),
            unk_xyz=np.zeros((0, 3), dtype=np.float32),
            esdf_slice=zero_esdf,
            esdf_z_m=cfg.esdf_slice_z_m,
            cfg=cfg,
        )
        return Scene3DSnapshot(
            seq=seq,
            stamp_mono=time.monotonic(),
            latency_ms=0.0,
            fps=0.0,
            state_dict={"seq": seq, "warnings": [msg], "options": opts, "objects": []},
            binary_packet=pkt,
            mesh_packet=empty_mesh_packet(seq),
        )

    def _process_item(self, item: tuple[Any, ...]) -> Scene3DSnapshot:
        t0 = time.perf_counter()
        if len(item) >= 8:
            color_bgr, depth_mm, K_full, T_cb, q6, grasps, T_he, q_speed = item[:8]
        else:
            color_bgr, depth_mm, K_full, T_cb, q6, grasps, T_he = item
            q_speed = None
        with self._cv:
            cfg = replace(self._cfg)
            show_raw = self._show_raw
            live_map = self._live_map
            self._seq += 1
            seq = self._seq
            opts = self._options_dict_locked()

        warnings_list: list[str] = []
        stride = max(1, int(cfg.depth_stride))
        mm_s = np.asarray(depth_mm[::stride, ::stride], dtype=np.float32)
        bgr_s = np.asarray(color_bgr[::stride, ::stride], dtype=np.uint8)
        K_s = np.asarray(K_full, dtype=np.float64).copy()
        K_s[0, 0] /= stride
        K_s[1, 1] /= stride
        K_s[0, 2] /= stride
        K_s[1, 2] /= stride

        # Step 1: Self-mask BEFORE min_depth_m clipping (gripper is at 110..175 mm).
        self_mask = self._self_mask.compute(
            mm_s,
            enabled=cfg.self_mask_enabled,
            max_z_m=cfg.self_mask_max_z_m,
            dilate_px=cfg.self_mask_dilate_px,
            bottom_frac=cfg.gripper_mask_bottom_frac,
        )

        # Step 2: Temporal median + adaptive edge filter (neighbor_support|range|off).
        raw_mm_s, raw_valid, med_mm_s, valid_clean, den_stats = self._denoiser.push(
            mm_s,
            q6,
            self_mask=self_mask,
            enable_temporal=(cfg.temporal_window > 1),
            enable_flying=cfg.flying_pixel_filter,
            flying_ks=(3 if stride >= 2 else 5),
            edge_filter=cfg.edge_filter_mode,
            neighbor_tol_mm=cfg.neighbor_tol_mm,
            neighbor_rel_tol=cfg.neighbor_rel_tol,
            neighbor_min_count=cfg.neighbor_min_count,
        )

        T_in = np.eye(4, dtype=np.float64) if T_cb is None else T_cb
        if T_cb is None:
            warnings_list.append("手眼矩阵/机械臂位姿缺失，按相机默认外参显示")

        # Step 3: Two-pass table leveling & MAD QC.
        moved = bool(den_stats.get("motion_reset", False))
        T_corr, plane_base, plane_stats = self._calibrator.calibrate(
            med_mm_s, valid_clean, K_s, T_in, cfg, moved=moved
        )
        if not plane_stats.get("plane_ok") and plane_stats.get("reason"):
            warnings_list.append(f"桌面校准受限: {plane_stats['reason']}")

        resid_mm = plane_stats.get("resid_sigma_mm")
        resid_m = (float(resid_mm) * 0.001) if resid_mm is not None else 0.0
        eff_min_h = max(cfg.object_min_height_m, cfg.height_resid_mult * resid_m)

        # Step 3b: Real ordered RGB-D surface mesh (zero fabricated geometry).
        mesh_verts = np.zeros((0,), dtype=MESH_VERT_DTYPE)
        mesh_tris = np.zeros((0, 3), dtype="<u4")
        mesh_info: dict[str, Any] = {"enabled": bool(cfg.mesh_enabled)}
        mesh_packet = b""
        if cfg.mesh_enabled:
            if getattr(cfg, "rust_backend", False):
                try:
                    from rust_core import require_rust_core  # noqa: PLC0415

                    rc = require_rust_core()
                    raw_pkt, raw_info = rc.build_mesh_packed(
                        np.ascontiguousarray(bgr_s, dtype=np.uint8),
                        np.ascontiguousarray(med_mm_s, dtype=np.float32),
                        np.ascontiguousarray(K_s, dtype=np.float64),
                        np.ascontiguousarray(T_corr, dtype=np.float64),
                        int(cfg.depth_stride),
                        int(cfg.mesh_stride),
                        float(cfg.min_depth_m),
                        float(cfg.max_depth_m),
                        float(cfg.mesh_tear_mm),
                        float(cfg.mesh_tear_rel),
                        (float(cfg.workspace_x_m[0]), float(cfg.workspace_x_m[1])),
                        (float(cfg.workspace_y_m[0]), float(cfg.workspace_y_m[1])),
                        (float(cfg.workspace_z_m[0]), float(cfg.workspace_z_m[1])),
                        np.ascontiguousarray(self_mask, dtype=bool) if self_mask is not None else None,
                        np.ascontiguousarray(valid_clean, dtype=bool) if valid_clean is not None else None,
                        bool(cfg.edge_filter_mode == "neighbor_support"),
                        float(cfg.neighbor_tol_mm),
                        float(cfg.neighbor_rel_tol),
                        int(cfg.neighbor_min_count),
                        float(eff_min_h),
                        int(seq),
                    )
                    mesh_packet = bytes(raw_pkt)
                    mesh_info = dict(raw_info)
                    mesh_info["enabled"] = True
                except Exception as exc:  # noqa: BLE001 - mesh failure must not kill the frame
                    mesh_info = {"enabled": True, "error": str(exc), "n_verts": 0, "n_tris": 0}
                    mesh_packet = pack_mesh_binary(
                        seq=seq, verts=mesh_verts, tris=mesh_tris, eff_min_h_m=float(eff_min_h)
                    )
            else:
                edge_fn = None
                if cfg.edge_filter_mode == "neighbor_support":
                    def edge_fn(mm_arr: np.ndarray, val_arr: np.ndarray) -> np.ndarray:
                        drop = neighbor_support_filter(
                            mm_arr,
                            val_arr,
                            tol_mm=float(cfg.neighbor_tol_mm),
                            rel_tol=float(cfg.neighbor_rel_tol),
                            min_count=int(cfg.neighbor_min_count),
                        )
                        return val_arr & ~drop
                try:
                    mesh_verts, mesh_tris, mesh_info = build_rgbd_surface_mesh(
                        bgr_s,
                        med_mm_s,
                        K_s,
                        T_corr,
                        cfg,
                        self_mask=self_mask,
                        valid_mask=valid_clean,
                        edge_filter_fn=edge_fn,
                        eff_min_h_m=float(eff_min_h),
                    )
                except Exception as exc:  # noqa: BLE001 - mesh failure must not kill the frame
                    mesh_info = {"enabled": True, "error": str(exc), "n_verts": 0, "n_tris": 0}
                    mesh_verts = np.zeros((0,), dtype=MESH_VERT_DTYPE)
                    mesh_tris = np.zeros((0, 3), dtype="<u4")
                mesh_packet = pack_mesh_binary(
                    seq=seq,
                    verts=mesh_verts,
                    tris=mesh_tris,
                    eff_min_h_m=float(eff_min_h),
                )

        # Step 4: Backproject denoised (and optional raw) clouds into corrected world frame.
        vs_c, us_c = np.nonzero(valid_clean)
        if len(us_c) > 0:
            z_c = med_mm_s[vs_c, us_c].astype(np.float64) * 0.001
            pts_w = backproject_pixels(vs_c, us_c, z_c, K_s, T_corr, use_rust=bool(getattr(cfg, "rust_backend", False)))
            rgb_w = bgr_s[vs_c, us_c][:, ::-1].astype(np.float32) * (1.0 / 255.0)
            uv_full = np.column_stack([us_c.astype(np.float32) * stride, vs_c.astype(np.float32) * stride])
            if not cfg.plane_correction_enabled and plane_base is not None and plane_base.get("ok"):
                pn_x, pn_y, pn_z = [float(v) for v in plane_base["n"]]
                if abs(pn_z) > 1e-6:
                    z_tbl = -(pn_x * pts_w[:, 0] + pn_y * pts_w[:, 1] + float(plane_base["d"])) / pn_z
                    heights_w = pts_w[:, 2] - z_tbl
                else:
                    heights_w = pts_w[:, 2]
            else:
                heights_w = pts_w[:, 2]
        else:
            pts_w = np.zeros((0, 3), dtype=np.float64)
            rgb_w = np.zeros((0, 3), dtype=np.float32)
            uv_full = np.zeros((0, 2), dtype=np.float32)
            heights_w = np.zeros((0,), dtype=np.float64)

        if show_raw:
            vs_r, us_r = np.nonzero(raw_valid)
            if len(us_r) > 0:
                z_r = raw_mm_s[vs_r, us_r].astype(np.float64) * 0.001
                pts_r = backproject_pixels(vs_r, us_r, z_r, K_s, T_corr, use_rust=bool(getattr(cfg, "rust_backend", False))).astype(np.float32)
                rgb_r = bgr_s[vs_r, us_r][:, ::-1].astype(np.float32) * (1.0 / 255.0)
                raw_xyzrgb = _downsample_points(np.column_stack([pts_r, rgb_r]), min(16000, cfg.max_render_points))
            else:
                raw_xyzrgb = np.zeros((0, 6), dtype=np.float32)
        else:
            raw_xyzrgb = np.zeros((0, 6), dtype=np.float32)

        # Step 5: Empty-table 5-frame median+MAD reference state machine & drift check.
        nx, ny, _ = cfg.grid_shape()
        if self._empty_ref.state == "collecting" and len(pts_w) > 0:
            xyh = np.column_stack([pts_w[:, 0], pts_w[:, 1], heights_w])
            h_grid = self._empty_ref.build_height_grid(xyh, cfg.workspace_x_m, cfg.workspace_y_m, cfg.voxel_size_m, (nx, ny))
            self._empty_ref.add_frame(h_grid, plane_base)
        if self._empty_ref.check_valid(plane_base, cfg.ref_invalid_normal_deg, cfg.ref_invalid_offset_m):
            warnings_list.append(self._empty_ref.reason)
        elif self._empty_ref.state == "invalidated" and self._empty_ref.reason:
            warnings_list.append(self._empty_ref.reason)

        fg_mask = self._empty_ref.filter_points(pts_w, heights_w, cfg, eff_min_h)
        pts_fg = pts_w[fg_mask]
        rgb_fg = rgb_w[fg_mask]
        h_fg = heights_w[fg_mask]
        uv_fg = uv_full[fg_mask]

        # Step 6: 3D Occupancy + Vectorized Ray Carving + 3D ESDF.
        vox = build_voxel_esdf(pts_fg, rgb_fg, med_mm_s, K_s, T_corr, cfg, eff_min_h, carve_rays=True)

        # Prioritize kept foreground points + workspace-cropped tabletop points for crisp visualization.
        fg_keep = vox["fg_keep"]
        if pts_fg.size > 0 and fg_keep.any():
            fg_render = _downsample_points(
                np.column_stack([pts_fg[fg_keep].astype(np.float32), rgb_fg[fg_keep]]),
                cfg.max_render_points,
            )
        else:
            fg_render = np.zeros((0, 6), dtype=np.float32)
        rem_pts = max(0, int(cfg.max_render_points) - len(fg_render))
        bg_mask = ~fg_mask
        if rem_pts > 0 and bg_mask.any():
            bg_pts = pts_w[bg_mask]
            bg_rgb = rgb_w[bg_mask]
            x0, x1 = float(cfg.workspace_x_m[0]), float(cfg.workspace_x_m[1])
            y0, y1 = float(cfg.workspace_y_m[0]), float(cfg.workspace_y_m[1])
            z0, z1 = float(cfg.workspace_z_m[0]), float(cfg.workspace_z_m[1])
            in_box = (
                (bg_pts[:, 0] >= x0 - 0.04) & (bg_pts[:, 0] <= x1 + 0.06)
                & (bg_pts[:, 1] >= y0 - 0.05) & (bg_pts[:, 1] <= y1 + 0.05)
                & (bg_pts[:, 2] >= z0 - 0.02) & (bg_pts[:, 2] <= z1 + 0.08)
            )
            if in_box.any():
                bg_render = _downsample_points(
                    np.column_stack([bg_pts[in_box].astype(np.float32), bg_rgb[in_box]]),
                    rem_pts,
                )
            else:
                bg_render = np.zeros((0, 6), dtype=np.float32)
        else:
            bg_render = np.zeros((0, 6), dtype=np.float32)

        if len(fg_render) > 0 and len(bg_render) > 0:
            denoised_xyzrgb = np.vstack([fg_render, bg_render])
        elif len(fg_render) > 0:
            denoised_xyzrgb = fg_render
        elif len(bg_render) > 0:
            denoised_xyzrgb = bg_render
        elif len(pts_w) > 0:
            denoised_xyzrgb = _downsample_points(
                np.column_stack([pts_w.astype(np.float32), rgb_w]),
                cfg.max_render_points,
            )
        else:
            denoised_xyzrgb = np.zeros((0, 6), dtype=np.float32)

        # Step 7: Unsupervised 3D objects + Watershed split + Tracker + Guardrails.
        objects = extract_3d_objects(
            vox,
            pts_fg,
            h_fg,
            uv_fg,
            cfg,
            K_full=K_full,
            T_corr=T_corr,
            grasps=grasps,
            tracker=(self._tracker if cfg.track_enabled else None),
            seq=seq,
        )
        # Hide flicker-noise tentative tracks on steady live streams (offline
        # single frames still show them since seq < confirm_n).
        if cfg.hide_unconfirmed_tracks and cfg.track_enabled and seq >= max(1, self._tracker.confirm_n):
            objects = [o for o in objects if bool(o.get("confirmed", True))]

        # Step 8: Robot FK links + Gemini 305 collision box + Frustum (aligned to leveled frame).
        T_level = None
        if plane_stats.get("applied_correction"):
            try:
                T_level = T_corr @ np.linalg.inv(T_in)
            except Exception:
                T_level = None

        live_map_state: dict[str, Any] = {"enabled": False}
        if cfg.persistent_map_enabled and live_map is not None:
            try:
                lm_res = live_map.integrate_frame(
                    med_mm_s, bgr_s, K_s, T_in, self_mask=self_mask, max_qd_rad_s=q_speed,
                )
                lm_disp = live_map.export_display(
                    cfg.esdf_slice_z_m, T_level=T_level, min_height_m=eff_min_h,
                )
                vox["occ_xyzrgb"] = lm_disp["occ_xyzrgb"]
                vox["unk_xyz"] = lm_disp["unk_xyz"]
                vox["esdf_slice"] = lm_disp["esdf_slice"]
                vox["esdf_slice_z_m"] = lm_disp["esdf_slice_z_m"]
                live_map_state = live_map.stats()
                live_map_state["enabled"] = True
                live_map_state["mode"] = lm_res.get("mode", "still")
            except Exception as exc:  # noqa: BLE001 - fail-safe isolation
                warnings_list.append(f"活体3D地图异常降级: {exc}")
                live_map_state = {"enabled": True, "error": str(exc)}

        robot_vis = build_robot_visual_state(
            q6, T_he, T_corr, K_full, (int(color_bgr.shape[0]), int(color_bgr.shape[1])),
            cfg, robot_model=self._robot_model, T_level=T_level,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        now_mono = time.monotonic()
        if self._last_done_mono > 0.0:
            inst_fps = 1.0 / max(1e-3, now_mono - self._last_done_mono)
            self._fps_ema = inst_fps if self._fps_ema <= 0.0 else (0.75 * self._fps_ema + 0.25 * inst_fps)
        self._last_done_mono = now_mono

        pkt = pack_scene_binary(
            seq=seq,
            denoised_xyzrgb=denoised_xyzrgb,
            raw_xyzrgb=raw_xyzrgb,
            occ_xyzrgb=vox["occ_xyzrgb"],
            unk_xyz=vox["unk_xyz"],
            esdf_slice=vox["esdf_slice"],
            esdf_z_m=float(vox["esdf_slice_z_m"]),
            cfg=cfg,
        )
        calib_prog = self._self_mask.calibrating_progress
        mesh_state: dict[str, Any] = {
            "enabled": bool(cfg.mesh_enabled),
            "stride": int(cfg.mesh_stride),
            "shade_mode": str(cfg.mesh_shade_mode),
            "n_verts": int(mesh_info.get("n_verts", 0)),
            "n_tris": int(mesh_info.get("n_tris", 0)),
            "build_ms": float(mesh_info.get("build_ms", 0.0)),
            "mesh_hw": list(mesh_info.get("mesh_hw", [0, 0])),
            "error": mesh_info.get("error"),
        }
        state_dict = {
            "seq": seq,
            "fps": round(self._fps_ema, 1),
            "latency_ms": round(latency_ms, 1),
            "eff_min_h_mm": round(eff_min_h * 1000.0, 1),
            "workspace": {
                "x_m": list(cfg.workspace_x_m),
                "y_m": list(cfg.workspace_y_m),
                "z_m": list(cfg.workspace_z_m),
                "voxel_size_m": float(cfg.voxel_size_m),
                "esdf_slice_z_m": round(float(vox["esdf_slice_z_m"]), 4),
            },
            "plane": plane_stats,
            "ref": {
                "state": self._empty_ref.state,
                "progress": self._empty_ref.progress,
                "reason": self._empty_ref.reason,
            },
            "self_mask": {
                "enabled": cfg.self_mask_enabled,
                "calibrated": self._self_mask.calibrated,
                "calibrating": (f"{calib_prog[0]}/{calib_prog[1]}" if calib_prog else ""),
                "mask_px": den_stats["self_mask_px"],
            },
            "denoiser": den_stats,
            "mesh": mesh_state,
            "sdk_depth_filters": {
                "enabled": bool(self._sdk_filters_enabled),
                "active": list(self._sdk_filters_active),
            },
            "counts": {
                "denoised_pts": int(len(denoised_xyzrgb)),
                "raw_pts": int(len(raw_xyzrgb)),
                "occ_voxels": int(len(vox["occ_xyzrgb"])),
                "unk_voxels": int(len(vox["unk_xyz"])),
                "objects": len(objects),
                "mesh_verts": int(mesh_info.get("n_verts", 0)),
                "mesh_tris": int(mesh_info.get("n_tris", 0)),
            },
            "objects": objects,
            "robot": robot_vis,
            "persistent_map": live_map_state,
            "options": opts,
            "warnings": warnings_list,
        }

        # 20261129-02: structured diagnostic recording (frames.jsonl + keyframes).
        force_kf = self._force_keyframe
        self._force_keyframe = False
        if self._logger.active:
            log_payload = {
                "seq": seq,
                "wall_ts": time.time(),
                "latency_ms": round(latency_ms, 2),
                "fps": round(self._fps_ema, 1),
                "plane": {
                    "ok": bool(plane_stats.get("plane_ok")),
                    "tilt_deg": plane_stats.get("corrected_tilt_deg"),
                    "resid_sigma_mm": plane_stats.get("resid_sigma_mm"),
                    "applied": bool(plane_stats.get("applied_correction")),
                },
                "denoiser": {
                    "raw_valid": den_stats.get("raw_valid_count"),
                    "denoised_valid": den_stats.get("denoised_valid_count"),
                    "flying_removed": den_stats.get("flying_removed"),
                    "edge_filter_mode": den_stats.get("edge_filter_mode"),
                    "motion_reset": bool(den_stats.get("motion_reset")),
                },
                "mesh": {
                    "stride": int(cfg.mesh_stride),
                    "n_verts": int(mesh_info.get("n_verts", 0)),
                    "n_tris": int(mesh_info.get("n_tris", 0)),
                    "build_ms": float(mesh_info.get("build_ms", 0.0)),
                },
                "sdk_depth_filters": {
                    "enabled": bool(self._sdk_filters_enabled),
                    "active": list(self._sdk_filters_active),
                },
                "counts": state_dict["counts"],
                "objects": [
                    {
                        "id": o.get("id"),
                        "confirmed": bool(o.get("confirmed")),
                        "size_wlh_m": o.get("size_wlh_m"),
                        "n_voxels": o.get("n_voxels"),
                        "top_clipped": bool(o.get("top_clipped")),
                        "transparent_suspect": bool(o.get("transparent_suspect")),
                        "multi_suspect": bool(o.get("multi_suspect")),
                        "semantic_label": o.get("semantic_label"),
                    }
                    for o in objects[:64]
                ],
                "warnings": list(warnings_list),
            }
            self._logger.record_frame(log_payload)
            anomaly = (
                bool(warnings_list)
                or not bool(plane_stats.get("plane_ok"))
                or (bool(cfg.mesh_enabled) and int(mesh_info.get("n_tris", 0)) == 0 and int(den_stats.get("denoised_valid_count", 0)) > 2000)
            )
            self._logger.maybe_keyframe(
                color_bgr,
                depth_mm,
                {
                    "seq": seq,
                    "anomaly": anomaly,
                    "reason": "manual" if force_kf else ("anomaly" if anomaly else "periodic"),
                    "warnings": list(warnings_list),
                    "plane": state_dict["plane"],
                    "mesh": state_dict["mesh"],
                    "counts": state_dict["counts"],
                    # Replay-able by scene_3d_offline_viewer --snapshot <kf_dir>.
                    "K": np.asarray(K_full, dtype=np.float64).tolist(),
                    "T_cam2base": np.asarray(T_corr, dtype=np.float64).tolist(),
                },
                force=force_kf,
            )
            self._logger.flush()

        mesh_rgb_source = None
        if (int(mesh_info.get("n_tris", 0)) > 0 and color_bgr.dtype == np.uint8
                and color_bgr.shape == (*depth_mm.shape, 3)):
            h, w = depth_mm.shape
            # The mesh already lives in the corrected world frame. Project it
            # back into the aligned, full-resolution source image.
            R = T_corr[:3, :3].T
            world_to_cam = np.column_stack((R, -R @ T_corr[:3, 3]))
            pinhole = np.array([
                [K_full[0, 0] / w, 0.0, (K_full[0, 2] + 0.5) / w],
                [0.0, K_full[1, 1] / h, (K_full[1, 2] + 0.5) / h],
                [0.0, 0.0, 1.0],
            ])
            projection = (pinhole @ world_to_cam).astype(np.float32)
            if np.isfinite(projection).all():
                mesh_rgb_source = (color_bgr, projection)

        return Scene3DSnapshot(
            seq=seq,
            stamp_mono=now_mono,
            latency_ms=latency_ms,
            fps=self._fps_ema,
            state_dict=state_dict,
            binary_packet=pkt,
            mesh_packet=mesh_packet,
            plane_stats=plane_stats,
            objects=objects,
            mesh_rgb_source=mesh_rgb_source,
        )
