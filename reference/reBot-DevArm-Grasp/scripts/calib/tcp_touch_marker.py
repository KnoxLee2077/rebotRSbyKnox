#!/usr/bin/env python3
"""Layer 3 (hand-eye + TCP) and layer 4 (plus ordinary-G vision).

Hover the closed tips 10 mm along -tool-x above a target, in three attitudes,
at three workspace distances. Does not apply insertion_depth_m. Does not
write YAML.

    python scripts/calib/tcp_touch_marker.py --selftest
    python scripts/calib/tcp_touch_marker.py                 # ArUco marker (layer 3)
    python scripts/calib/tcp_touch_marker.py --vision        # ordinary-G centre (layer 4)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "calib"))

from drivers.robot.grasp_driver import ensure_rebot_sdk_in_syspath  # noqa: E402
from utils.camera_utils import compose_cam_to_base_transform, load_config, load_hand_eye  # noqa: E402
from utils.safe_exit import dump_motion_trace, safe_exit, wait_teach_handover  # noqa: E402
from utils.touch_test import (  # noqa: E402
    HOVER_M, LAYER_ACCEPT_MM, empty_result, errors_in_frames, hover_T,
    marker_attitudes, new_result_dir, plan_hover, write_result,
)


def _selftest() -> int:
    cfg = load_config(PROJECT_ROOT / "config/default.yaml")
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))
    from utils.base_frame_grasp import make_controller_ik_check
    from utils.ik_session import build_planner, ready_q_offline
    from verify_handeye import _marker_base  # reuse the live helper

    # _marker_base: T_g2b @ T_he @ T_m2c
    gd = SimpleNamespace(get_tcp_pose=lambda: np.eye(4))
    T_he = np.eye(4)
    T_he[:3, 3] = [0.05, 0.0, 0.02]
    pose = SimpleNamespace(T_marker2cam=np.eye(4))
    pose.T_marker2cam[:3, 3] = [0.0, 0.0, 0.4]
    p = _marker_base(gd, T_he, pose)
    print(f"  [selftest] _marker_base {np.round(p, 4).tolist()}")

    gcfg = (cfg.get("grasp_pipeline") or {}).get("grasp") or {}
    ready = cfg.get("robot", {}).get("ready_pose") or {}
    planner, _, _ = build_planner(
        np.eye(4), gcfg, gcfg.get("ik_candidates") or {}, lambda x, y: 0.0)
    q_ready = ready_q_offline(planner, ready, np.zeros(6))
    ns = SimpleNamespace(
        _model=planner.model, _data=planner.data, _end_frame_id=planner.fid,
        _n=planner.n, _ik_solver_params=planner.ik_params)
    ik = make_controller_ik_check(ns)
    target = np.array([0.30, -0.22, 0.00])
    rows = []
    all_ok = True
    for att in marker_attitudes(target, HOVER_M):
        q = plan_hover(ik, q_ready, att["T"])
        ok = q is not None
        all_ok = all_ok and ok
        tip = att["T"][:3, 3]
        above = (target - att["T"][:3, 0] * HOVER_M)
        hover_ok = np.allclose(tip, above)
        print(f"  [selftest] {att['name']}: IK {'ok' if ok else 'FAIL'}  "
              f"hover {np.round(tip, 4).tolist()}")
        rows.append(ok and hover_ok)
        if not hover_ok:
            all_ok = False
    # Stats: constant base offset vs constant tool offset.
    R0 = marker_attitudes(target)[0]["R"]
    R90 = marker_attitudes(target)[1]["R"]
    e_base = np.array([[0.005, 0.0, 0.0], [0.005, 0.0, 0.0], [0.005, 0.0, 0.0]])
    st_base = errors_in_frames(e_base, [R0, R90, R0])
    e_tool = np.array([R0[:, 1] * 0.005, R90[:, 1] * 0.005, R0[:, 1] * 0.005])
    st_tool = errors_in_frames(e_tool, [R0, R90, R0])
    print(f"  [selftest] constant-base: base max {st_base['base']['max_dev_mm']:.2f}  "
          f"tool max {st_base['tool']['max_dev_mm']:.2f}")
    print(f"  [selftest] constant-tool: base max {st_tool['base']['max_dev_mm']:.2f}  "
          f"tool max {st_tool['tool']['max_dev_mm']:.2f}")
    stats_ok = (st_base["base"]["max_dev_mm"] < 0.1
                and st_tool["tool"]["max_dev_mm"] < 0.1
                and st_tool["base"]["max_dev_mm"] > 1.0)
    # Too-close hover along -tool-x is exactly HOVER_M and does not add insertion.
    T = hover_T(R0, target, HOVER_M)
    dist = float(np.linalg.norm(T[:3, 3] - target))
    print(f"  [selftest] hover distance {dist*1000:.1f} mm (want {HOVER_M*1000:.0f}, no insertion)")
    passed = all_ok and stats_ok and abs(dist - HOVER_M) < 1e-9 and all(rows)
    print("TCP TOUCH MARKER SELFTEST", "PASS" if passed else "FAIL")
    return 0 if passed else 1


def _connect(cfg):
    from drivers.robot.grasp_driver import GraspDriver, selected_arm_config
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
        deep_check_config=robot_cfg.get("deep_check"),
    )
    grasp_driver.start()
    return rebotarm, controller, grasp_driver


def _read_offset(prompt: str) -> tuple[float, float, float] | None:
    raw = input(prompt).strip()
    if not raw or raw.lower() in ("s", "skip"):
        return None
    parts = raw.replace(",", " ").split()
    if len(parts) != 3:
        print("  need dx_mm dy_mm hover_mm")
        return None
    return float(parts[0]) / 1000.0, float(parts[1]) / 1000.0, float(parts[2]) / 1000.0


def _detect_marker_base(cam, grasp_driver, T_hand_eye):
    from verify_handeye import _marker_base
    bgr, _ = cam.get_frame()
    if bgr is None:
        return None, None
    pose = cam.detect_aruco(bgr)
    if pose is None:
        return None, bgr
    return _marker_base(grasp_driver, T_hand_eye, pose), bgr


def _detect_ordinary_base(cam, grasp_driver, T_hand_eye, cfg, model, yolo_opts, K):
    from utils.ordinary_grasp import estimate_grasps, select_best_grasp
    bgr, depth = cam.get_frame()
    if bgr is None or depth is None:
        return None, bgr
    yolo_cfg = cfg.get("yolo") or {}
    res = model.predict(
        bgr, verbose=False,
        device=yolo_opts.get("device", "cpu"),
        conf=float(yolo_opts.get("conf", 0.25)),
        iou=float(yolo_opts.get("iou", 0.45)),
    )
    gcfg = (cfg.get("grasp_pipeline") or {}).get("grasp") or {}
    grasps = estimate_grasps(res, depth, K, depth_quantile=float(gcfg.get("depth_quantile", 0.5)))
    best = select_best_grasp(grasps)
    if best is None or best.position is None:
        return None, bgr
    T_c2b = compose_cam_to_base_transform(grasp_driver.get_tcp_pose(), T_hand_eye, cfg)
    p = T_c2b[:3, :3] @ np.asarray(best.position, dtype=np.float64) + T_c2b[:3, 3]
    return p, bgr


def _shutdown(grasp_driver, controller, rebotarm, ready, cfg, out_dir) -> str:
    from utils.estop import get_active as _estop_get

    wait_teach_handover(getattr(grasp_driver, "_teach_lock", None), grasp_driver, controller)
    es = _estop_get()
    kind = "held"
    if controller is not None and getattr(controller, "_running", False):
        kind = safe_exit(controller, grasp_driver, ready, es, cfg)
        print(f"[Exit] {kind}")
    elif rebotarm is not None and (es is None or not getattr(es, "latched", False)):
        rebotarm.disconnect()
        kind = "ended"
    dump_motion_trace(grasp_driver, out_dir / "motion_trace.npz")
    return kind


def _live(cfg, vision: bool) -> int:
    from drivers.camera import make_camera
    from utils.base_frame_grasp import make_controller_ik_check
    from utils.estop import EStopAbort, check_active as _estop_check, install as _estop_install
    from utils.transforms import mat4_to_pose6d

    ready = cfg.get("robot", {}).get("ready_pose") or {}
    aruco_cfg = cfg["calibration"]["aruco"]
    cam = make_camera(cfg)
    T_hand_eye, mode = load_hand_eye(PROJECT_ROOT, str(cfg["camera"]["type"]))
    if T_hand_eye is None:
        print("[Touch] no hand_eye.npz")
        return 2
    rebotarm = controller = grasp_driver = None
    model = yolo_opts = None
    out_dir = new_result_dir(PROJECT_ROOT)
    payload = empty_result()
    key = "layer4_vision" if vision else "layer3_handeye_plus_tcp"
    stations: list[dict] = []
    done_exit = False
    try:
        cam.open()
        cam.warm_up(15)
        cam.setup_aruco(
            marker_length_m=aruco_cfg["marker_length_m"],
            dict_id=aruco_cfg.get("dict_id", 0),
            target_marker_id=aruco_cfg.get("target_marker_id"),
        )
        if vision:
            from utils.yolo_utils import load_yolo
            model, yolo_opts = load_yolo(cfg, project_root=PROJECT_ROOT)
        rebotarm, controller, grasp_driver = _connect(cfg)
        _estop_install(cfg.get("estop"), controller, grasp_driver, PROJECT_ROOT)
        grasp_driver.rest_gripper()
        dur_ready = max(4.0, float(ready.get("duration", 3.0)))
        print("[Touch] independent support, e-stop in hand. Moving to ready.")
        controller.move_to_traj(
            x=float(ready.get("x", 0.25)), y=float(ready.get("y", 0.0)),
            z=float(ready.get("z", 0.35)), roll=float(ready.get("roll", 0.0)),
            pitch=float(ready.get("pitch", 0.7)), yaw=float(ready.get("yaw", 0.0)),
            duration=dur_ready)
        th = getattr(controller, "_send_thread", None)
        if th is not None and th.is_alive():
            th.join(timeout=dur_ready + 3.0)
        _estop_check()
        ik_check = make_controller_ik_check(controller)
        n_place = 3
        for ip in range(n_place):
            tag = ("near", "mid", "far")[ip]
            print(f"\n[Touch] place {ip+1}/{n_place} ({tag}). Put the "
                  f"{'block' if vision else 'ArUco sheet'} down, then Enter.")
            input("> ")
            q_seed = np.asarray(controller.rebotarm.get_state(request_feedback=False)[0][:controller._n],
                                dtype=np.float64)
            if vision:
                target, _ = _detect_ordinary_base(
                    cam, grasp_driver, T_hand_eye, cfg, model, yolo_opts, cam.K)
            else:
                target, _ = _detect_marker_base(cam, grasp_driver, T_hand_eye)
            if target is None:
                print("[Touch] target not seen — skip this place")
                stations.append({"place": tag, "target_m": None, "reason": "not seen"})
                continue
            print(f"[Touch] target base {np.round(target, 4).tolist()} m  (hover {HOVER_M*1000:.0f} mm, no insertion)")
            place = {"place": tag, "target_m": target.tolist(), "attitudes": []}
            for att in marker_attitudes(target, HOVER_M):
                q = plan_hover(ik_check, q_seed, att["T"])
                rec = {"name": att["name"], "T": att["T"].tolist(), "feasible": q is not None}
                if q is None:
                    print(f"  {att['name']}: IK/limit failed — not moving")
                    rec["reason"] = "ik_or_limit"
                    place["attitudes"].append(rec)
                    continue
                x, y, z, r, p, w = mat4_to_pose6d(att["T"])
                print(f"  {att['name']}: slow move_to_traj 5 s")
                ok = controller.move_to_traj(x, y, z, r, p, w, duration=5.0)
                th = getattr(controller, "_send_thread", None)
                if th is not None and th.is_alive():
                    th.join(timeout=8.0)
                _estop_check()
                rec["move_ok"] = bool(ok)
                meas = _read_offset(
                    "    grid reading dx_mm dy_mm hover_mm (base +X +Y up), or skip: ")
                if meas is not None:
                    rec["dx_m"], rec["dy_m"], rec["hover_m"] = meas
                    rec["err_base_m"] = [meas[0], meas[1], meas[2] - HOVER_M]
                place["attitudes"].append(rec)
                # return to ready between attitudes so the next IK seed is folded
                controller.move_to_traj(
                    x=float(ready.get("x", 0.25)), y=float(ready.get("y", 0.0)),
                    z=float(ready.get("z", 0.35)), roll=float(ready.get("roll", 0.0)),
                    pitch=float(ready.get("pitch", 0.7)), yaw=float(ready.get("yaw", 0.0)),
                    duration=dur_ready)
                th = getattr(controller, "_send_thread", None)
                if th is not None and th.is_alive():
                    th.join(timeout=dur_ready + 3.0)
                q_seed = np.asarray(controller.rebotarm.get_state(request_feedback=False)[0][:controller._n],
                                    dtype=np.float64)
            stations.append(place)
        errs, Rs = [], []
        for st in stations:
            for a in st.get("attitudes") or []:
                if "err_base_m" not in a:
                    continue
                errs.append(a["err_base_m"])
                Rs.append(np.asarray(a["T"])[:3, :3])
        summary = errors_in_frames(np.asarray(errs), Rs) if errs else None
        payload[key] = {
            "hover_m": HOVER_M,
            "insertion_depth_applied": False,
            "stations": stations,
            "summary": summary,
            "accept_mm": LAYER_ACCEPT_MM,
        }
        if summary:
            print(f"\n[Touch] base mean mm {np.round(summary['base']['mean_mm'], 1).tolist()}  "
                  f"max {summary['base']['max_dev_mm']:.1f}  rms {summary['base']['rms_mm']:.1f}")
            print(f"[Touch] tool mean mm {np.round(summary['tool']['mean_mm'], 1).tolist()}  "
                  f"max {summary['tool']['max_dev_mm']:.1f}  rms {summary['tool']['rms_mm']:.1f}")
        write_result(out_dir / "result.json", payload)
        print(f"[Touch] wrote {out_dir.relative_to(PROJECT_ROOT)}/result.json")
        _shutdown(grasp_driver, controller, rebotarm, ready, cfg, out_dir)
        done_exit = True
        return 0
    except EStopAbort:
        print("[Touch] e-stop")
        return 2
    finally:
        if not done_exit:
            try:
                _shutdown(grasp_driver, controller, rebotarm, ready, cfg, out_dir)
            except Exception as exc:
                print(f"[Exit] {exc}")
        try:
            cam.close()
        except Exception:
            pass
        cv2.destroyAllWindows()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--vision", action="store_true",
                    help="layer 4: ordinary-G object centre instead of the ArUco marker")
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    cfg = load_config(PROJECT_ROOT / args.config)
    ensure_rebot_sdk_in_syspath(cfg.get("robot", {}).get("repo_root"))
    return _live(cfg, args.vision)


if __name__ == "__main__":
    raise SystemExit(main())
