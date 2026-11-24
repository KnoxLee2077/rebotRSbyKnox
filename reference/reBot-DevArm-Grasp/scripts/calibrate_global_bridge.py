#!/usr/bin/env python3
"""Global-camera "paper bridge" extrinsic calibration (20261123-06 T3).

Lay the printed aruco100x100.pdf flat on the table inside BOTH the wrist
RGB-D view and the global camera view; when both panes show a marker the
banner turns green [READY TO BRIDGE]. Press Enter / Space / B to capture
global_camera.bridge_frames (~0.3 s) of co-visible pairs and solve

    T_global2base = T_marker2base @ inv(T_marker2global)

where T_marker2base = T_wrist2base @ T_marker2wrist uses the wrist's
existing eye-in-hand transform. Saves config/calibration/<calib_name>/
bridge_extrinsics.npz for main.py --global-cam. The page is removed
afterwards — the global camera never feeds a grasp pose.

Modes:
  (default)         powered: connect the arm, read the live FK wrist pose
                    per sample; --move-ready drives to ready_pose first.
  --use-ready-pose  no motors: use the theoretical ready_pose (optionally
                    J1-rotated by --j1-deg) as T_wrist2base — valid when the
                    arm already sits at the standard ready pose.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
_SIBLING_SDK = PROJECT_ROOT.parent / "reBotArm_control_py"
if _SIBLING_SDK.is_dir():
    sys.path.insert(0, str(_SIBLING_SDK))

from calibration.aruco_pose import ArUcoDetector
from drivers.camera import make_camera
from drivers.robot.grasp_driver import GraspDriver, selected_arm_config
from utils.camera_utils import compose_cam_to_base_transform, load_config, load_hand_eye
from utils.grasp_flow import _cam_to_base
from utils.safe_exit import _move_ready, safe_exit, wait_teach_handover
from utils import global_cam_bridge as gcb
from utils.transforms import pose6d_to_mat4


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Global-camera paper-bridge extrinsic calibration")
    p.add_argument("--config", default="config/default.yaml")
    p.add_argument("--use-ready-pose", action="store_true",
                   help="do not power the arm: use ready_pose (theory) as the wrist pose")
    p.add_argument("--j1-deg", type=float, default=None,
                   help="with --use-ready-pose: rotate the theoretical ready pose about "
                        "base Z to this absolute J1 (deg) — for a J1-pushed ready pose")
    p.add_argument("--move-ready", action="store_true",
                   help="powered mode: drive to ready_pose before the preview opens")
    p.add_argument("--global-device", default=None, help="override global_camera.device")
    p.add_argument("--frames", type=int, default=None,
                   help="co-visible pairs per capture (default global_camera.bridge_frames)")
    return p.parse_args()


def _theoretical_wrist2base(ready_cfg: dict, T_hand_eye: np.ndarray,
                            cfg: dict, j1_deg: Optional[float]) -> np.ndarray:
    T_tcp = pose6d_to_mat4(
        float(ready_cfg.get("x", 0.25)), float(ready_cfg.get("y", 0.0)),
        float(ready_cfg.get("z", 0.35)), float(ready_cfg.get("roll", 0.0)),
        float(ready_cfg.get("pitch", 1.2)), float(ready_cfg.get("yaw", 0.0)))
    if j1_deg is not None:
        # Rotating J1 rigidly rotates the whole arm about base Z.
        j1_ready = -math.atan2(float(ready_cfg.get("y", 0.0)),
                               float(ready_cfg.get("x", 0.25)))
        d = math.radians(float(j1_deg)) - j1_ready
        c, s = math.cos(d), math.sin(d)
        Rz = np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0],
                       [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        T_tcp = Rz @ T_tcp
    return compose_cam_to_base_transform(T_tcp, T_hand_eye, cfg)


def _draw_global_markers(bgr: np.ndarray, detector: ArUcoDetector) -> np.ndarray:
    vis = bgr.copy()
    gray = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector._detect_markers(gray)
    if ids is not None and len(ids) > 0:
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)
    return vis


def main() -> int:
    args = _parse_args()
    cfg = load_config(PROJECT_ROOT / args.config)
    gcam_cfg = dict(cfg.get("global_camera") or {})
    aruco_cfg = (cfg.get("calibration") or {}).get("aruco") or {}
    calib_name = str(gcam_cfg.get("calib_name", "insta360"))
    calib_dir = PROJECT_ROOT / "config" / "calibration" / calib_name
    n_frames = int(args.frames or gcam_cfg.get("bridge_frames", 8))
    min_valid = int(gcam_cfg.get("bridge_min_valid", 5))
    ml = float(aruco_cfg.get("marker_length_m", 0.1))
    did = int(aruco_cfg.get("dict_id", 0))
    tid = aruco_cfg.get("target_marker_id", 0)

    cam_type = str((cfg.get("camera") or {}).get("type", "")).lower()
    T_hand_eye, mode = load_hand_eye(PROJECT_ROOT, cam_type)
    if T_hand_eye is None or mode != "eye_in_hand":
        print("[Error] 需要腕部 eye_in_hand 标定（hand_eye.npz）才能借桥")
        return 2

    dev = args.global_device or gcam_cfg.get("device") or gcb.find_insta()
    gw = int(gcam_cfg.get("width", 1920))
    gh = int(gcam_cfg.get("height", 1080))
    gcam = gcb.GlobalCamera(dev, width=gw, height=gh, fps=int(gcam_cfg.get("fps", 30)))
    gcam.start()
    intr = gcb.load_or_estimate_global_intrinsics(
        calib_dir, width=gw, height=gh,
        default_hfov_deg=float(gcam_cfg.get("default_hfov_deg", 86.0)))

    rebotarm = controller = grasp_driver = None
    T_wrist2base: Optional[np.ndarray] = None
    cam = make_camera(cfg)
    powered = not args.use_ready_pose
    try:
        cam.open()
        cam.warm_up(15)
        cam.setup_aruco(marker_length_m=ml, dict_id=did, target_marker_id=tid)
        g_detector = ArUcoDetector(ml, did, tid)

        if powered:
            from reBotArm_control_py.actuator import RebotArm
            from reBotArm_control_py.controllers import RebotArmEndPose
            robot_cfg = cfg.get("robot", {})
            selected = selected_arm_config(robot_cfg.get("repo_root"))
            rebotarm = RebotArm()
            controller = RebotArmEndPose(rebotarm, arm_control_mode=selected.controller_mode)
            grasp_driver = GraspDriver(
                rebotarm, controller,
                gripper_config=robot_cfg.get("gripper"),
                repo_root=robot_cfg.get("repo_root"),
                motion_config=robot_cfg.get("motion_smoothing"),
                monitor_config=(cfg.get("estop") or {}).get("monitor"),
                trace_config=robot_cfg.get("motion_trace"),
                friction_ff=robot_cfg.get("friction_ff"),
                inertia_ff=robot_cfg.get("inertia_ff"),
                deep_check_config=robot_cfg.get("deep_check"))
            grasp_driver.start()
            ready_cfg = robot_cfg.get("ready_pose") or {}
            if args.move_ready:
                print("[Bridge] 移动至 Ready 位…")
                _move_ready(controller, ready_cfg)
            print("[Bridge] 实机模式：采样时实时读取腕部 FK T_wrist2base")
        else:
            ready_cfg = (cfg.get("robot") or {}).get("ready_pose") or {}
            T_wrist2base = _theoretical_wrist2base(
                ready_cfg, T_hand_eye, cfg, args.j1_deg)
            print("[Bridge] --use-ready-pose：免上电，用 ready_pose 理论位姿"
                  + (f"（J1={args.j1_deg:+.1f}°）" if args.j1_deg is not None else ""))

        win = "Global Bridge Calibration"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        print("\n[Bridge] 把 aruco100x100.pdf 平放在双相机视野内；"
              "两窗均变绿 [READY TO BRIDGE] 后按 Enter/Space/B 连采 "
              f"{n_frames} 帧解算。Q/Esc 退出。\n")
        while True:
            c_bgr, _ = cam.get_frame()
            g_bgr, _gts, gerr = gcam.latest()
            left = c_bgr.copy() if c_bgr is not None else np.zeros((480, 640, 3), np.uint8)
            right = g_bgr.copy() if g_bgr is not None else np.zeros((480, 640, 3), np.uint8)
            pose_w = cam.detect_aruco(c_bgr) if c_bgr is not None else None
            pose_g = gcb.detect_marker_global(g_bgr, intr, ml, did, tid) if g_bgr is not None else None
            if pose_w is not None:
                left = cam.draw_aruco(left)
            if pose_g is not None:
                right = _draw_global_markers(right, g_detector)
            ready = pose_w is not None and pose_g is not None
            banner = "[READY TO BRIDGE]" if ready else "将 aruco100x100.pdf 平铺于双视野"
            col = (0, 200, 0) if ready else (80, 80, 80)
            h = 480
            left = cv2.resize(left, (int(left.shape[1] * h / left.shape[0]), h))
            right = cv2.resize(right, (int(right.shape[1] * h / right.shape[0]), h))
            vis = np.hstack([left, right])
            cv2.putText(vis, banner, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
            cv2.putText(vis, "Enter/Space/B=capture  Q/Esc=quit",
                        (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow(win, vis)
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if ready and key in (13, 32, ord("b"), ord("B")):
                samples = []
                deadline = time.monotonic() + 3.0
                while len(samples) < n_frames and time.monotonic() < deadline:
                    c_bgr, _ = cam.get_frame()
                    g_bgr, _gts, _gerr = gcam.latest()
                    if c_bgr is None or g_bgr is None:
                        continue
                    pw = cam.detect_aruco(c_bgr)
                    pg = gcb.detect_marker_global(g_bgr, intr, ml, did, tid)
                    if pw is None or pg is None:
                        continue
                    if powered:
                        T_wb = _cam_to_base(T_hand_eye, grasp_driver, cfg)
                    else:
                        T_wb = T_wrist2base
                    samples.append((T_wb @ pw.T_marker2cam, pg.T_marker2cam))
                if len(samples) < min_valid:
                    print(f"[Bridge] 共视帧不足 {len(samples)}/{min_valid} —— 纸张移出视野？")
                    continue
                try:
                    ext = gcb.solve_bridge_extrinsics(samples)
                except ValueError as exc:
                    print(f"[Bridge] 借桥解算拒绝：{exc}")
                    continue
                gcb.save_bridge_extrinsics(calib_dir / "bridge_extrinsics.npz", ext)
                c = ext.T_global2base[:3, 3]
                print(f"[Bridge] 借桥标定完成：相机基座 xyz=({c[0]:+.3f},{c[1]:+.3f},{c[2]:+.3f}) m，"
                      f"纸板实测桌面 Z={ext.marker_z_base_m:.3f} m，"
                      f"帧间抖动={ext.spread_m * 1000:.1f} mm，"
                      f"内参来源={intr.source}")
                print("[Bridge] 标定已保存，请收走标定纸")
    finally:
        gcam.close()
        try:
            cam.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
        if powered and controller is not None:
            wait_teach_handover(
                getattr(grasp_driver, "_teach_lock", None) if grasp_driver is not None else None,
                grasp_driver, controller)
            if getattr(controller, "_running", False):
                es = None
                try:
                    from utils.estop import get_active as _estop_get
                    es = _estop_get()
                except Exception:
                    pass
                kind = safe_exit(controller, grasp_driver,
                                 (cfg.get("robot") or {}).get("ready_pose") or {}, es, cfg)
                print(f"[Exit] {kind}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)
