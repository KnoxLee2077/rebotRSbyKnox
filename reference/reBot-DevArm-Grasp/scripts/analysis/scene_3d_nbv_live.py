#!/usr/bin/env python3
"""Live (real arm) next-view CLI wrapper (re-exports L3/L4 NBV modules)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT.parent / "reBotArm_control_py"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.calib.two_view_overlap import _connect_robot, _open_camera_with_args  # noqa: E402
from utils.camera_utils import load_config, load_hand_eye  # noqa: E402
from utils.estop import EStopAbort  # noqa: E402
from utils.scene_3d import Scene3DWorker  # noqa: E402
from utils.scene_3d_nbv_core import (  # noqa: E402, F401
    CAND_DELTA_DEG,
    CAND_DIST_M,
    CAND_ROLL_DEG,
    CAND_TILT_DEG,
    MODE_NAMES,
    NBV_MODES,
    REFINE_GATES_M,
    REFINE_MAX_ROT_DEG,
    REFINE_MAX_SHIFT_M,
    REFINE_RADIUS_M,
    CapturedView,
    _axis_rot,
    _min_rotation,
    display_level_transform,
    joint_offset_active,
    optical_poses,
    refine_second_view,
    tcp_from_camera,
    with_rolls,
)
from utils.scene_3d_nbv_flow import (  # noqa: E402, F401
    DEFAULT_MAX_JOINT_DELTA_DEG,
    MAX_OPTICAL_TILT_DEG,
    NOMINAL_MOVE_S,
    PICK_RADIUS_M,
    TABLE_CLEARANCE_M,
    LiveNbv,
    NbvHub,
    _wait_next_snapshot,
    first_frame_objects,
    make_hardware_live_factory,
    nbv_scene_config,
    run_embedded_request,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--port", type=int, default=8775, help="Loopback viewer port (default 8775)")
    ap.add_argument("--cam-res", default="848x480@60")
    ap.add_argument("--cam-align", default="hw", choices=("hw", "sw", "auto"))
    ap.add_argument("--no-cam-sync", action="store_true")
    ap.add_argument("--no-sdk-filters", action="store_true")
    ap.add_argument("--hand-eye", default=None)
    ap.add_argument("--no-comp", action="store_true")
    ap.add_argument("--joint-offset-deg", default=None)
    ap.add_argument("--no-motion", action="store_true", help="Evaluate gates only; send no motion at all")
    ap.add_argument("--max-joint-delta-deg", type=float, default=DEFAULT_MAX_JOINT_DELTA_DEG)
    ap.add_argument("--speed-scale", type=float, default=1.0, help="(0,1] scales max joint velocity down")
    return ap


def validate_args(args: argparse.Namespace) -> Optional[str]:
    if not 1024 <= args.port <= 65535:
        return "--port must be 1024..65535"
    if not (0.0 < args.max_joint_delta_deg <= 180.0):
        return "--max-joint-delta-deg must be in (0,180]"
    if not (0.0 < args.speed_scale <= 1.0) or not math.isfinite(args.speed_scale):
        return "--speed-scale must be in (0,1]"
    if args.joint_offset_deg:
        return "--joint-offset-deg is not supported by the live motion script"
    return None


def main(argv: Optional[list[str]] = None) -> int:
    from utils.estop import check_active as estop_check, get_active as estop_get, install as estop_install
    from utils.safe_exit import _move_ready, safe_exit
    from utils.scene_3d_ui import Scene3DServer

    args = build_parser().parse_args(argv)
    err = validate_args(args)
    if err:
        print(f"[NBV-Live][Error] {err}", file=sys.stderr)
        return 2
    config = load_config(ROOT / args.config)
    if joint_offset_active(config):
        print("[NBV-Live][Error] config hand_eye_joint_offset_deg 非零，实时补看不支持，拒绝上电", file=sys.stderr)
        return 2
    cam_type = str((config.get("camera") or {}).get("type", "orbbec_gemini2"))
    if args.hand_eye:
        he_path = Path(args.hand_eye)
        T_he = np.load(str(he_path if he_path.is_absolute() else ROOT / he_path), allow_pickle=False)["T_result"].astype(np.float64)
    else:
        T_he, _ = load_hand_eye(ROOT, cam_type)
    if T_he is None:
        print(f"[NBV-Live][Error] 未找到手眼标定 (camera={cam_type})", file=sys.stderr)
        return 2
    ready_cfg = (config.get("robot") or {}).get("ready_pose") or {}
    s3d = nbv_scene_config(config)

    cam = _open_camera_with_args(config, args)
    rebotarm = controller = grasp_driver = hotkeys = worker = server = None
    try:
        rebotarm, controller, grasp_driver = _connect_robot(config)
        _, hotkeys = estop_install(config.get("estop"), controller, grasp_driver, ROOT)
        if not args.no_motion:
            print("[NBV-Live] 移动至 ready 位姿…")
            _move_ready(controller, ready_cfg)
            estop_check()
        capture, make_live = make_hardware_live_factory(
            controller=controller, cam=cam, T_hand_eye=T_he, config=config, nbv_cfg=s3d,
            max_joint_vel=float(ready_cfg.get("max_joint_vel", 0.9)) * args.speed_scale,
            motion=not args.no_motion, max_delta_deg=args.max_joint_delta_deg, apply_comp=not args.no_comp,
            log_dir=ROOT / "Log" / "nbv",
        )
        view1 = capture("view1")
        if view1 is None:
            print("[NBV-Live][Error] 首帧抓拍失败", file=sys.stderr)
            return 2
        worker = Scene3DWorker(s3d)
        worker.submit(view1.color_bgr, view1.depth_mm, view1.K, view1.T_cam2base_raw, None, force=True)
        snap = _wait_next_snapshot(worker, -1, timeout=10)
        if snap is None:
            print("[NBV-Live][Error] 首帧建模无快照", file=sys.stderr)
            return 2
        live = make_live(view1=view1, objects=snap.objects)
        server = Scene3DServer(worker, port=args.port, read_only=True, nbv_controller=live)
        print(f"[NBV-Live] {server.start()}  点物体后按 N；{'仅演算(--no-motion)' if args.no_motion else '会自动移动机械臂并回原位'}；Ctrl+Space 急停")
        while True:
            estop_check()
            if not live.process_pending():
                time.sleep(0.05)
    except EStopAbort:
        print("[NBV-Live][E-STOP] 触发急停，保持当前姿态退出")
        return 2
    except KeyboardInterrupt:
        return 0
    finally:
        if server is not None:
            server.close()
        if worker is not None:
            worker.close()
        es = estop_get()
        if controller is not None and getattr(controller, "_running", False):
            try:
                safe_exit(controller, grasp_driver, ready_cfg, es, config)
            except Exception as exc:
                print(f"[Exit][WARN] {exc}")
        elif rebotarm is not None and (es is None or not getattr(es, "latched", False)):
            try:
                rebotarm.disconnect()
            except Exception:
                pass
        if hotkeys is not None:
            try:
                hotkeys.stop()
            except Exception:
                pass
        try:
            cam.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
