"""L4 global desk-camera session, B-key paper bridge, and blind-spot resnap.

Extracted from ``scripts/main.py`` (20261127-01 T2). Calls L3 primitives in
``utils/global_cam_bridge.py`` and routes monkeypatch-sensitive operations
through ``ops`` so tests patching ``scripts.main.*`` remain intact.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from calibration.aruco_pose import ArUcoDetector
from utils.base_frame_grasp import select_grasp_within_reach
from utils.estop import EStopAbort, get_active as _estop_get
from utils import global_cam_bridge as gcb
from utils.grasp_flow import (
    _cam_to_base,
    _read_arm_joint_positions,
    _wait_arm_still,
    get_max_joint_jerk,
    rotate_j1_to_rad,
)
from utils.live_ui import _estop_ctx, _estop_recover
from utils.ordinary_grasp import estimate_grasps
from utils.safe_exit import _update_ready_cfg_for_j1
from utils.teach_flow import _mount_free_j1, _stiffen_j1_and_update_ready


@dataclass
class GlobalCamSession:
    cam: Any
    intr: gcb.GlobalIntrinsics
    bridge: Optional[gcb.BridgeExtrinsics]
    calib_dir: Path
    cfg: dict[str, Any]


def _warn_if_bridge_older_than_handeye(
    bridge_path: Path,
    cfg: dict[str, Any],
    *,
    project_root: Path,
    log: Callable[[str], None] = print,
) -> bool:
    """Warn if bridge_extrinsics.npz predates wrist hand_eye.npz (F2)."""
    wrist_calib_name = str(((cfg or {}).get("camera") or {}).get("type", "") or ((cfg or {}).get("camera") or {}).get("name", "") or "orbbec_gemini2")
    wrist_he_path = Path(project_root) / "config" / "calibration" / wrist_calib_name / "hand_eye.npz"
    if not wrist_he_path.is_file():
        wrist_he_path = Path(project_root) / "config" / "calibration" / "orbbec_gemini2" / "hand_eye.npz"
    if not bridge_path.is_file() or not wrist_he_path.is_file():
        return False
    try:
        b_mtime = float(bridge_path.stat().st_mtime)
        w_mtime = float(wrist_he_path.stat().st_mtime)
    except OSError:
        return False
    if b_mtime + 1.0 < w_mtime:
        b_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(b_mtime))
        w_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(w_mtime))
        log(
            f"[GlobalCam][WARN] bridge_extrinsics.npz ({b_str}) 早于腕部 hand_eye.npz "
            f"({w_str}) —— 请先在窗口按 B 键重新借桥标定后再使用全局寻物"
        )
        return True
    return False


def init_global_cam_session(
    cfg: dict[str, Any],
    args: Any,
    wrist_cam: Any,
    project_root: Path,
    *,
    log: Callable[[str], None] = print,
) -> Optional[GlobalCamSession]:
    """Initialize global UVC desk camera if enabled; return None on fallback."""
    gcam_cfg = dict(cfg.get("global_camera") or {})
    if not (getattr(args, "global_cam", False) or bool(gcam_cfg.get("enabled", False))):
        return None
    global_cam: Any = None
    try:
        gcam_dir = Path(project_root) / "config" / "calibration" / str(
            gcam_cfg.get("calib_name", "insta360")
        )
        gw = int(gcam_cfg.get("width", 1920))
        gh = int(gcam_cfg.get("height", 1080))
        dev = getattr(args, "global_device", None) or gcam_cfg.get("device") or gcb.find_insta()
        global_cam = gcb.GlobalCamera(
            dev, width=gw, height=gh, fps=int(gcam_cfg.get("fps", 30)),
        )
        global_cam.start()
        gcam_intr = gcb.load_or_estimate_global_intrinsics(
            gcam_dir,
            width=gw,
            height=gh,
            default_hfov_deg=float(gcam_cfg.get("default_hfov_deg", 86.0)),
            log=log,
        )
        gcam_bridge = gcb.load_bridge_extrinsics(gcam_dir / "bridge_extrinsics.npz")
        if gcam_bridge is None:
            log(
                "[GlobalCam][WARN] 尚未存在外参 bridge_extrinsics.npz —— "
                "请将 aruco100x100.pdf 平放于前方桌面后在窗口按 B 键一键标定"
            )
        else:
            c = gcam_bridge.T_global2base[:3, 3]
            log(
                f"[GlobalCam] 已载入机位外参 xyz="
                f"({c[0]:+.3f},{c[1]:+.3f},{c[2]:+.3f}) m —— B 键可随时放纸重标"
            )
            _warn_if_bridge_older_than_handeye(
                gcam_dir / "bridge_extrinsics.npz",
                cfg,
                project_root=Path(project_root),
                log=log,
            )
        aruco_cfg = (cfg.get("calibration") or {}).get("aruco") or {}
        wrist_cam.setup_aruco(
            marker_length_m=float(aruco_cfg.get("marker_length_m", 0.1)),
            dict_id=int(aruco_cfg.get("dict_id", 0)),
            target_marker_id=aruco_cfg.get("target_marker_id", 0),
        )
        return GlobalCamSession(
            cam=global_cam,
            intr=gcam_intr,
            bridge=gcam_bridge,
            calib_dir=gcam_dir,
            cfg=gcam_cfg,
        )
    except Exception as exc:
        log(f"[GlobalCam][WARN] 初始化失败（{exc}）——回退腕部单相机模式")
        if global_cam is not None:
            try:
                global_cam.close()
            except Exception:
                pass
        return None


def _draw_bridge_preview_pane(
    c_bgr: Any,
    g_bgr: Any,
    pose_w: Any,
    pose_g: Any,
    wrist_cam: Any,
    detector: ArUcoDetector,
    n_cap: int,
    n_target: int,
    cv2_mod: Any,
) -> np.ndarray:
    left = c_bgr.copy() if c_bgr is not None else np.zeros((480, 640, 3), np.uint8)
    right = g_bgr.copy() if g_bgr is not None else np.zeros((480, 640, 3), np.uint8)
    if g_bgr is None:
        cv2_mod.putText(
            right, "NO GLOBAL FRAME", (40, 240),
            cv2_mod.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2,
        )
    if pose_w is not None and hasattr(wrist_cam, "draw_aruco"):
        left = wrist_cam.draw_aruco(left)
    if pose_g is not None and g_bgr is not None:
        gray = cv2_mod.cvtColor(right, cv2_mod.COLOR_BGR2GRAY)
        corners, ids, _ = detector._detect_markers(gray)
        if ids is not None and len(ids) > 0:
            cv2_mod.aruco.drawDetectedMarkers(right, corners, ids)
    h = 480
    lw = max(1, int(left.shape[1] * h / max(1, left.shape[0])))
    rw = max(1, int(right.shape[1] * h / max(1, right.shape[0])))
    left_rs = cv2_mod.resize(left, (lw, h))
    right_rs = cv2_mod.resize(right, (rw, h))
    vis = np.hstack([left_rs, right_rs])
    ready = pose_w is not None and pose_g is not None
    banner = f"[READY] {n_cap}/{n_target}" if ready else f"WAIT BOTH VIEWS {n_cap}/{n_target}"
    col = (0, 200, 0) if ready else (0, 165, 255)
    cv2_mod.putText(vis, banner, (10, 34), cv2_mod.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    cv2_mod.putText(
        vis, "Esc/Q=cancel", (10, vis.shape[0] - 12),
        cv2_mod.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1,
    )
    return vis


def _format_bridge_diag_line(
    prefix: str,
    diag: dict[str, Any],
    intr: gcb.GlobalIntrinsics,
    meta: dict[str, Any],
) -> str:
    n = int(diag.get("n_samples", 0))
    eff_intr = meta.get("eff_intr") or {}
    res_txt = (
        f"{eff_intr.get('width', intr.width)}x{eff_intr.get('height', intr.height)}"
        f"({eff_intr.get('source', intr.source)})"
    )
    if n <= 0:
        return f"{prefix} n=0 res={res_txt} elapsed={meta.get('elapsed_s', 0)}s"
    gp = diag.get("global_ptp_xyz_mm") or [0.0, 0.0, 0.0]
    return (
        f"{prefix} n={n} res={res_txt} "
        f"wrist_ptp={diag['wrist_spread_mm']:.1f}mm "
        f"global_ptp={diag['global_spread_mm']:.1f}mm"
        f"({gp[0]:.1f},{gp[1]:.1f},{gp[2]:.1f}) "
        f"rot={diag['global_rot_spread_deg']:.2f}deg "
        f"dist={diag['cam_dist_m']:.2f}m rt={diag['roundtrip_err_mm']:.1f}mm"
    )


def run_bridge_calibration_key_b(
    session: Optional[GlobalCamSession],
    *,
    wrist_cam: Any,
    T_hand_eye: Any,
    grasp_driver: Any,
    controller: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    need_ready: bool,
    j1_soft_active: bool,
    j1_teach_session: Any,
    q_ready_orig: Any,
    ready_override_data: Optional[dict[str, Any]],
    ops: Any,
    args_log: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """B-key co-visible paper-bridge calibration with live dual preview."""
    j1_soft_start_t = 0.0
    out_state = {
        "calibrated": False,
        "j1_soft_active": j1_soft_active,
        "j1_teach_session": j1_teach_session,
        "q_ready_orig": q_ready_orig,
        "j1_soft_start_t": j1_soft_start_t,
        "ready_override_data": ready_override_data,
    }
    if session is None:
        log("[B] 全局相机未启用（--global-cam 或 global_camera.enabled）")
        return out_state
    if need_ready:
        log("[B] 机械臂不在待命位——先按 G 回 ready 再标定")
        return out_state
    if T_hand_eye is None or grasp_driver is None:
        log("[B] 无 hand-eye 标定——无法计算腕部 T_marker2base")
        return out_state

    cv2_mod = getattr(ops, "cv2", cv2)
    stiffen_fn = getattr(ops, "stiffen_j1_and_update_ready", _stiffen_j1_and_update_ready)
    mount_fn = getattr(ops, "mount_free_j1", _mount_free_j1)
    c2b_fn = getattr(ops, "cam_to_base", _cam_to_base)
    preview_win = "Global Bridge Preview"
    preview_opened = False
    cancelled = False
    last_vis: Optional[np.ndarray] = None

    try:
        if j1_soft_active:
            _ovr, _ok = stiffen_fn(
                j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig,
            )
            if _ok:
                ready_override_data = _ovr
            j1_soft_active = False
            j1_teach_session = None

        aruco_cfg = (cfg.get("calibration") or {}).get("aruco") or {}
        ml = float(aruco_cfg.get("marker_length_m", 0.1))
        did = int(aruco_cfg.get("dict_id", 0))
        tid = aruco_cfg.get("target_marker_id", 0)
        n_need = int(session.cfg.get("bridge_frames", 8))
        n_min = int(session.cfg.get("bridge_min_valid", 5))
        detector = gcb.make_subpix_aruco_detector(ml, did, tid)
        cap_meta: dict[str, Any] = {}

        def _preview_cb(
            c_bgr: Any, g_bgr: Any, pose_w: Any, pose_g: Any,
            n_cap: int, n_target: int,
        ) -> bool:
            nonlocal preview_opened, cancelled, last_vis
            try:
                vis = _draw_bridge_preview_pane(
                    c_bgr, g_bgr, pose_w, pose_g, wrist_cam, detector,
                    n_cap, n_target, cv2_mod,
                )
                last_vis = vis
                if not preview_opened:
                    cv2_mod.namedWindow(preview_win, cv2_mod.WINDOW_NORMAL)
                    preview_opened = True
                cv2_mod.imshow(preview_win, vis)
                k = cv2_mod.waitKey(1) & 0xFF
                if k in (27, ord("q"), ord("Q")):
                    cancelled = True
                    return False
            except Exception:
                pass
            return True

        try:
            samples = gcb.capture_bridge_samples(
                wrist_cam,
                session.cam,
                session.intr,
                lambda: c2b_fn(T_hand_eye, grasp_driver, cfg),
                n_frames=n_need,
                marker_length_m=ml,
                dict_id=did,
                target_marker_id=tid,
                timeout_s=4.0,
                detector=detector,
                preview_cb=_preview_cb,
                log=log,
                meta_out=cap_meta,
            )
        finally:
            if preview_opened:
                try:
                    cv2_mod.destroyWindow(preview_win)
                except Exception:
                    pass

        diag = gcb.diagnose_bridge_samples(samples)
        status = "ok"
        reason: Optional[str] = None
        if cancelled:
            status = "cancelled"
            reason = "cancelled"
            log("[GlobalCam] 已取消借桥标定")
        elif len(samples) < n_min:
            status = "insufficient"
            reason = f"共视帧不足 {len(samples)}/{n_min}"
            log(
                f"[GlobalCam] 共视帧不足 {len(samples)}/{n_min} —— "
                "请把 aruco100x100.pdf 平放在双相机视野内重试"
            )
            log(_format_bridge_diag_line("[GlobalCam][Diag]", diag, session.intr, cap_meta))
        else:
            log(_format_bridge_diag_line("[GlobalCam][Diag]", diag, session.intr, cap_meta))
            solve_kw: dict[str, Any] = {}
            if session.cfg.get("bridge_max_global_spread_m") is not None:
                solve_kw["max_global_spread_m"] = float(
                    session.cfg["bridge_max_global_spread_m"]
                )
            try:
                ext = gcb.solve_bridge_extrinsics(samples, **solve_kw)
            except ValueError as exc:
                status = "reject"
                reason = str(exc)
                log(f"[GlobalCam] 借桥解算拒绝：{exc}")
            else:
                gcb.save_bridge_extrinsics(session.calib_dir / "bridge_extrinsics.npz", ext)
                session.bridge = ext
                out_state["calibrated"] = True
                c = ext.T_global2base[:3, 3]
                rt_mm = 0.0 if ext.roundtrip_err_m is None else ext.roundtrip_err_m * 1000.0
                log(
                    f"[GlobalCam] 借桥标定完成：相机基座 xyz="
                    f"({c[0]:+.3f},{c[1]:+.3f},{c[2]:+.3f}) m，"
                    f"纸板桌面 Z={ext.marker_z_base_m:.3f} m，"
                    f"腕部抖动={ext.spread_m * 1000:.1f} mm，"
                    f"全局抖动={ext.global_spread_m * 1000:.1f} mm，"
                    f"回环误差={rt_mm:.1f} mm，"
                    f"内参来源={session.intr.source} —— 已保存，请收走标定纸"
                )
        if args_log and not cancelled:
            try:
                log_root = Path(getattr(ops, "project_root", Path("."))) / "Log" / "global_bridge"
                diag_path = gcb.save_bridge_diag_log(
                    log_root,
                    status=status,
                    reason=reason,
                    diag=diag,
                    intr=session.intr,
                    meta=cap_meta,
                    preview_bgr=last_vis,
                )
                log(f"[GlobalCam][Log] 诊断日志已保存 -> {diag_path}")
            except Exception as exc:
                log(f"[GlobalCam][WARN] 诊断日志写入失败（{exc}）")
    finally:
        if not need_ready:
            j1_teach_session, q_ready_orig, j1_soft_start_t = mount_fn(
                controller, grasp_driver, grasp_cfg, log=log,
            )
            j1_soft_active = True

    out_state.update(
        j1_soft_active=j1_soft_active,
        j1_teach_session=j1_teach_session,
        q_ready_orig=q_ready_orig,
        j1_soft_start_t=j1_soft_start_t,
        ready_override_data=ready_override_data,
    )
    return out_state


def _resolve_global_infer_params(
    yolo_opts: dict[str, Any],
    gcam_cfg: dict[str, Any],
) -> tuple[str, float, float, int]:
    """Resolve (device, conf, iou, imgsz) for wide-FOV global detection."""
    device = str(yolo_opts.get("device", "cpu"))
    raw_conf = gcam_cfg.get("conf_threshold")
    conf = float(raw_conf) if raw_conf is not None else float(yolo_opts.get("conf", 0.25))
    iou = float(yolo_opts.get("iou", 0.45))
    raw_imgsz = gcam_cfg.get("infer_imgsz", 1280)
    imgsz = 1280 if raw_imgsz is None else int(raw_imgsz)
    return device, conf, iou, imgsz


def predict_global_frame(
    model: Any,
    bgr: np.ndarray,
    yolo_opts: dict[str, Any],
    gcam_cfg: dict[str, Any],
    *,
    use_fp16: bool = False,
) -> list[Any]:
    """Run YOLO on a global-camera frame with independent imgsz/conf overrides."""
    device, conf, iou, imgsz = _resolve_global_infer_params(yolo_opts, gcam_cfg)

    def _call_predict() -> list[Any]:
        kw: dict[str, Any] = {
            "verbose": False,
            "device": device,
            "conf": conf,
            "iou": iou,
        }
        if imgsz > 0:
            kw["imgsz"] = imgsz
        try:
            res = model.predict(bgr, **kw)
        except TypeError:
            if "imgsz" in kw:
                kw.pop("imgsz")
                res = model.predict(bgr, **kw)
            else:
                raise
        return [] if res is None else list(res)

    if use_fp16 and device.startswith("cuda"):
        try:
            import torch
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return _call_predict()
        except Exception:
            pass
    return _call_predict()


def _global_z_plane_m(
    session: GlobalCamSession,
    grasp_cfg: Optional[dict[str, Any]],
) -> float:
    z_base = (
        session.bridge.marker_z_base_m
        if (session.bridge is not None and session.bridge.marker_z_base_m is not None)
        else (grasp_cfg or {}).get("table_z_m", 0.0)
    )
    return float(z_base) + float(session.cfg.get("target_plane_offset_m", 0.015))


def _raw_boxes_from_results(
    yolo_results: Sequence[Any],
) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    boxes: list[tuple[str, float, tuple[int, int, int, int]]] = []
    for res in (yolo_results or ()):
        try:
            n = gcb.detection_count(res)
        except Exception:
            n = 0
        for i in range(n):
            try:
                cname, conf, bbox = gcb._detection_meta(res, i)
                boxes.append((
                    str(cname),
                    float(conf),
                    (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])),
                ))
            except Exception:
                continue
    return boxes


def compose_dual_live_preview(
    wrist_display: np.ndarray,
    session: Optional[GlobalCamSession],
    last_global_results: Sequence[Any],
    *,
    grasp_cfg: dict[str, Any],
    max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
    drop_zones: Sequence[Any] = (),
    zone_counts: Optional[dict[str, int]] = None,
    cv2_mod: Any = None,
) -> np.ndarray:
    """Stack wrist preview (left) with annotated global preview (right)."""
    if session is None or not bool(session.cfg.get("preview_dual_view", True)):
        return wrist_display

    g_bgr, _gts, g_err = session.cam.latest()
    z_plane_m = _global_z_plane_m(session, grasp_cfg)
    slack_m = float(session.cfg.get("lookat_reach_slack_m", 0.06))
    min_reach_m = float(session.cfg.get("min_reach_m", 0.12))
    mask_q = float(session.cfg.get("mask_y_quantile", 0.80))

    evals: list[gcb.GlobalDetectionEval] = []
    raw_boxes: Optional[list[tuple[str, float, tuple[int, int, int, int]]]] = None
    if g_bgr is not None and session.bridge is not None:
        _, _, evals = gcb.evaluate_global_detections(
            list(last_global_results or ()),
            session.intr,
            session.bridge.T_global2base,
            z_plane_m=z_plane_m,
            max_reach_m=float(max_reach),
            j1_limits=j1_limits,
            j1_margin_rad=float(j1_margin_rad),
            reach_slack_m=slack_m,
            mask_y_quantile=mask_q,
            exclude_zones=exclude_zones,
            exclude_classes=exclude_classes,
        )
    elif g_bgr is not None:
        raw_boxes = _raw_boxes_from_results(last_global_results)

    cv = cv2_mod or cv2
    right_pane = gcb.render_global_overlay(
        g_bgr,
        session.intr,
        session.bridge,
        evals,
        z_plane_m=z_plane_m,
        max_reach_m=float(max_reach),
        min_reach_m=min_reach_m,
        reach_slack_m=slack_m,
        fps_value=float(getattr(session.cam, "fps", 0.0) or 0.0),
        err_text=g_err,
        raw_boxes=raw_boxes,
        drop_zones=drop_zones,
        zone_counts=zone_counts,
        cv2_mod=cv,
    )
    target_h = max(1, int(wrist_display.shape[0]))
    rw = max(1, int(round(right_pane.shape[1] * target_h / max(1, right_pane.shape[0]))))
    right_rs = cv.resize(right_pane, (rw, target_h), interpolation=cv.INTER_AREA)
    return np.hstack([wrist_display, right_rs])


def save_global_lookat_log(
    log_dir: Path,
    *,
    status: str,
    evals: Sequence[gcb.GlobalDetectionEval],
    stats: dict[str, Any],
    overlay_bgr: Optional[np.ndarray],
    target: Optional[gcb.GlobalTarget] = None,
    intr: Optional[gcb.GlobalIntrinsics] = None,
    gcam_cfg: Optional[dict[str, Any]] = None,
) -> Path:
    """Persist G-key global look-at per-detection diagnostics (.json + .jpg)."""
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stem = f"{stamp}_lookat_{status}"
    json_path = out_dir / f"{stem}.json"

    preview_name: Optional[str] = None
    if overlay_bgr is not None:
        jpg_path = out_dir / f"{stem}.jpg"
        try:
            if cv2.imwrite(str(jpg_path), overlay_bgr):
                preview_name = jpg_path.name
        except Exception:
            preview_name = None

    intr_payload: Optional[dict[str, Any]] = None
    if intr is not None:
        intr_payload = {
            "width": int(intr.width),
            "height": int(intr.height),
            "model": str(intr.model),
            "source": str(intr.source),
            "K": intr.K,
            "D": intr.D,
        }
    payload = {
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": str(status),
        "stats": dict(stats or {}),
        "target": asdict(target) if target is not None else None,
        "evals": [asdict(ev) for ev in evals],
        "intrinsics": intr_payload,
        "gcam_cfg": dict(gcam_cfg) if gcam_cfg is not None else None,
        "preview_jpg": preview_name,
    }
    json_path.write_text(
        json.dumps(gcb._to_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return json_path


def try_global_blindspot_resnap(
    session: Optional[GlobalCamSession],
    *,
    wrist_cam: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    K: Any,
    depth_quantile: float,
    T_hand_eye: Any,
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    j1lead_cfg: Any,
    max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    controller: Any,
    grasp_driver: Any,
    estop: Any,
    window_name: str,
    display_scale: float,
    dry_run: bool,
    need_ready: bool,
    q_ready_orig: Any,
    ready_override_data: Optional[dict[str, Any]],
    ops: Any,
    args_log: bool = False,
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
    drop_zones: Sequence[Any] = (),
    zone_counts: Optional[dict[str, int]] = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Turn J1 toward a blind-spot target seen by global cam, then re-snap wrist."""
    _gbgr: Optional[np.ndarray] = None
    _evals: list[gcb.GlobalDetectionEval] = []
    _gstats: dict[str, Any] = {}
    _gtgt: Optional[gcb.GlobalTarget] = None
    _z_plane = 0.0
    _slack = 0.0
    _log_saved = False

    def _ret(status: str, **extra: Any) -> dict[str, Any]:
        nonlocal _log_saved
        if (
            args_log
            and not _log_saved
            and session is not None
            and status in ("no_target", "found", "turn_failed", "resnap_no_best")
        ):
            _log_saved = True
            try:
                overlay_bgr = gcb.render_global_overlay(
                    _gbgr,
                    session.intr,
                    session.bridge,
                    _evals,
                    z_plane_m=_z_plane,
                    max_reach_m=float(max_reach),
                    min_reach_m=float(session.cfg.get("min_reach_m", 0.12)),
                    reach_slack_m=_slack,
                    fps_value=float(getattr(session.cam, "fps", 0.0) or 0.0),
                    drop_zones=drop_zones,
                    zone_counts=zone_counts,
                    cv2_mod=getattr(ops, "cv2", cv2),
                )
                log_root = (
                    Path(getattr(ops, "project_root", Path(__file__).resolve().parents[1]))
                    / "Log"
                    / "global_bridge"
                )
                saved_path = save_global_lookat_log(
                    log_root,
                    status=status,
                    evals=_evals,
                    stats=_gstats,
                    overlay_bgr=overlay_bgr,
                    target=_gtgt,
                    intr=session.intr,
                    gcam_cfg=session.cfg,
                )
                log(f"[GlobalCam][Log] 盲区诊断已保存 -> {saved_path}")
            except Exception as exc:
                log(f"[GlobalCam][WARN] 盲区诊断写入失败（{exc}）")

        need_remount = (
            not need_ready
            and status in (
                "fallback_wrist_diag",
                "no_target",
                "turn_failed",
                "resnap_failed",
                "resnap_no_best",
            )
        )
        out = {
            "status": status,
            "need_ready": need_ready,
            "ready_override_data": ready_override_data,
            "remount_free_j1": need_remount,
        }
        out.update(extra)
        return out

    if (
        session is None
        or session.bridge is None
        or session.intr is None
        or need_ready
    ):
        return _ret("not_applicable")

    _gbgr, _gts, _gerr = session.cam.latest()
    if _gbgr is None:
        log(f"[GlobalCam] 无有效全局帧（{_gerr or 'stale'}）——走原腕部诊断")
        return _ret("fallback_wrist_diag")

    session.intr = gcb.adapt_intrinsics_to_frame(session.intr, _gbgr.shape[:2], log=log)
    _gres = predict_global_frame(model, _gbgr, yolo_opts, session.cfg, use_fp16=False)
    _z_plane = _global_z_plane_m(session, grasp_cfg)
    _slack = float(session.cfg.get("lookat_reach_slack_m", 0.06))
    _mask_q = float(session.cfg.get("mask_y_quantile", 0.80))
    _min_reach = float(session.cfg.get("min_reach_m", 0.12))
    _excl_kw: dict[str, Any] = {}
    if exclude_zones or exclude_classes:
        _excl_kw = {
            "exclude_zones": exclude_zones,
            "exclude_classes": exclude_classes,
        }
    try:
        _gtgt, _gstats = gcb.select_global_lookat_target(
            _gres,
            session.intr,
            session.bridge.T_global2base,
            z_plane_m=_z_plane,
            max_reach_m=max_reach,
            j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad,
            min_reach_m=_min_reach,
            reach_slack_m=_slack,
            mask_y_quantile=_mask_q,
            evals_out=_evals,
            **_excl_kw,
        )
    except TypeError:
        _gtgt, _gstats = gcb.select_global_lookat_target(
            _gres,
            session.intr,
            session.bridge.T_global2base,
            z_plane_m=_z_plane,
            max_reach_m=max_reach,
            j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad,
            min_reach_m=_min_reach,
            reach_slack_m=_slack,
            mask_y_quantile=_mask_q,
        )
    if not _evals and _gres:
        try:
            _, _, _evals = gcb.evaluate_global_detections(
                _gres,
                session.intr,
                session.bridge.T_global2base,
                z_plane_m=_z_plane,
                max_reach_m=max_reach,
                j1_limits=j1_limits,
                j1_margin_rad=j1_margin_rad,
                min_reach_m=_min_reach,
                reach_slack_m=_slack,
                mask_y_quantile=_mask_q,
                **_excl_kw,
            )
        except Exception:
            _evals = []

    if not _evals:
        _, _g_conf, _, _g_imgsz = _resolve_global_infer_params(yolo_opts, session.cfg)
        log(f"[GlobalCam][Det] (0 detections, imgsz={_g_imgsz}, conf>={_g_conf:.2f})")
    else:
        for _idx, _ev in enumerate(_evals):
            _xy_s = (
                f"({_ev.xy_base_m[0]:+.3f},{_ev.xy_base_m[1]:+.3f})m"
                if _ev.xy_base_m is not None else "(-,-)"
            )
            _r_s = f"{_ev.reach_m:.3f}m" if _ev.reach_m is not None else "-"
            _j1_s = f"{math.degrees(_ev.q1_goal_rad):+.1f}deg" if _ev.q1_goal_rad is not None else "-"
            _sel = " [SELECTED]" if _ev.selected else ""
            log(
                f"[GlobalCam][Det] #{_idx} {_ev.class_name} conf={_ev.conf:.2f} "
                f"xy={_xy_s} r={_r_s} J1={_j1_s} [{_ev.reason}]{_sel}"
            )

    if _gtgt is None:
        log(f"[GlobalCam] 全局视野无可达目标 {_gstats} —— 重挂 J1 柔顺")
        return _ret("no_target")

    log(
        f"[GlobalCam] 盲区发现 {_gtgt.class_name} (conf={_gtgt.conf:.2f}) "
        f"粗坐标=({_gtgt.xy_base_m[0]:.3f}, {_gtgt.xy_base_m[1]:.3f})m "
        f"-> 引导 J1 转向 {math.degrees(_gtgt.q1_goal_rad):+.1f}°"
    )

    estop_ctx_fn = getattr(ops, "estop_ctx", _estop_ctx)
    estop_recover_fn = getattr(ops, "estop_recover", _estop_recover)
    rotate_fn = getattr(ops, "rotate_j1_to_rad", rotate_j1_to_rad)
    jerk_fn = getattr(ops, "get_max_joint_jerk", get_max_joint_jerk)
    wait_still_fn = getattr(ops, "wait_arm_still", _wait_arm_still)
    read_q_fn = getattr(ops, "read_arm_joint_positions", _read_arm_joint_positions)
    upd_ready_fn = getattr(ops, "update_ready_cfg_for_j1", _update_ready_cfg_for_j1)
    estop_get_fn = getattr(ops, "estop_get", _estop_get)
    est_fn = getattr(ops, "estimate_grasps", estimate_grasps)
    c2b_fn = getattr(ops, "cam_to_base", _cam_to_base)

    turned = False
    if dry_run:
        log("[GlobalCam] dry-run —— 不发运动指令")
    else:
        estop_ctx_fn("G: global look-at J1")
        try:
            turned = rotate_fn(
                controller,
                grasp_driver,
                _gtgt.q1_goal_rad,
                j1lead_cfg or {
                    "enabled": True,
                    "min_delta_deg": 2.0,
                    "j1_vel_rad_s": 0.65,
                },
                max_joint_jerk=jerk_fn(cfg),
                label="[global-lookat]",
            )
        except EStopAbort:
            need_ready = not estop_recover_fn(
                estop, controller, wrist_cam, window_name, display_scale,
            )
        finally:
            estop_ctx_fn("idle (live view)")
    if need_ready:
        return _ret("estop")
    if not turned:
        if not dry_run:
            log("[GlobalCam] J1 转向未执行/未完成")
        return _ret("turn_failed")

    try:
        wait_still_fn(grasp_driver, 0.15, max_wait_s=0.60, still_deg=0.12)
    except EStopAbort:
        need_ready = not estop_recover_fn(
            estop, controller, wrist_cam, window_name, display_scale,
        )
        return _ret("estop")

    try:
        _orig = q_ready_orig
        if _orig is None and read_q_fn is not None:
            _orig = read_q_fn(controller)
        ready_override_data = upd_ready_fn(
            _gtgt.q1_goal_rad, _orig, grasp_driver._model,
            controller._n, ready_cfg,
        )
    except Exception as exc:
        log(f"[GlobalCam][WARN] ready_cfg 更新失败（{exc}）")

    _es = estop_get_fn()
    _th = getattr(controller, "_send_thread", None)
    if _es is not None and not (_th is not None and _th.is_alive()):
        _es.mark_rest(controller._q_target)

    drain_frames = max(0, int(session.cfg.get("resnap_drain_frames", 4)))
    for _ in range(drain_frames):
        wrist_cam.get_frame()
    snap_color, snap_depth = wrist_cam.get_frame()
    if snap_color is None or snap_depth is None:
        log("[GlobalCam] 转向后腕部取帧失败 —— 重挂 J1 柔顺")
        return _ret("resnap_failed")

    snap_results = model.predict(
        snap_color,
        verbose=False,
        device=yolo_opts.get("device", "cpu"),
        conf=float(yolo_opts.get("conf", 0.25)),
        iou=float(yolo_opts.get("iou", 0.45)),
    )
    snap_grasps = est_fn(snap_results, snap_depth, K, depth_quantile=depth_quantile)
    T_cam2base = (
        c2b_fn(T_hand_eye, grasp_driver, cfg)
        if T_hand_eye is not None else None
    )
    best, best_reach_m, dropped_reach = select_grasp_within_reach(
        snap_grasps,
        T_cam2base,
        max_reach,
        j1_limits=j1_limits,
        j1_margin_rad=j1_margin_rad,
        **_excl_kw,
    )
    if best is None:
        log("[GlobalCam] 转向后腕部仍无有效抓取 —— 重挂 J1 柔顺")
        return _ret(
            "resnap_no_best",
            snap_grasps=snap_grasps,
            T_cam2base=T_cam2base,
            dropped_reach=dropped_reach,
        )

    return _ret(
        "found",
        best=best,
        best_reach_m=best_reach_m,
        dropped_reach=dropped_reach,
        snap_color=snap_color,
        snap_depth=snap_depth,
        snap_results=snap_results,
        snap_grasps=snap_grasps,
        T_cam2base=T_cam2base,
    )
