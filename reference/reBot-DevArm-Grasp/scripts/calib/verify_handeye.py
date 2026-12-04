"""Hand-eye calibration VALIDATION (phase-2 task book H1, item 5).

Two independent checks against the stored hand_eye.npz:

  --scatter : the fixed ArUco marker is observed from >= 8 distinct arm poses;
              its estimated base-frame position must scatter max <= 3 mm.
              Auto traverses a subset of CALIB_POSES_XYZ; --manual lets you
              hold poses by hand (Enter = sample, q = finish).
  --table   : RANSAC-fit the table in the current depth frame and report the
              normal's tilt from vertical plus the table z at several reaches.
              With a level base/table, tilt < 0.5 deg and near/far table z
              within 3 mm mean the rotation part of the calibration is good.

Usage:
    python scripts/calib/verify_handeye.py            # scatter (auto) + table
    python scripts/calib/verify_handeye.py --table    # table check only
    python scripts/calib/verify_handeye.py --manual   # hand-guided scatter + table
"""

import argparse
import inspect
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_GRASP_ROOT = Path(__file__).resolve().parents[2]
_SIBLING_SDK = _GRASP_ROOT.parent / "reBotArm_control_py"
sys.path.insert(0, str(_GRASP_ROOT))
if _SIBLING_SDK.is_dir():
    sys.path.insert(0, str(_SIBLING_SDK))

os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype")

from drivers.camera import make_camera
from drivers.robot.grasp_driver import GraspDriver, selected_arm_config
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose
from utils.base_frame_grasp import fit_table_plane_base, make_controller_ik_check
from utils.camera_utils import compose_cam_to_base_transform, load_config
from utils.handeye_verify import (
    enable_aruco_subpix,
    marker_scatter_stats,
    rgb_vs_depth_normal_angle_deg,
)
from utils.safe_exit import dump_motion_trace, safe_exit, wait_teach_handover
from utils.transforms import pose6d_to_mat4
from scripts.collect_handeye_eih import (
    AUTO_MOVE_DURATION_S,
    CALIB_POSES_XYZ,
)

# Every 3rd pose of the calibration set: 9 distinct, all previously validated.
# The list itself is not rotated. --azimuth-deg 0 must match it item for item.
SCATTER_POSES = CALIB_POSES_XYZ[::3]

# Site check: the marker is to the arm's right. J1 has to turn right 90 deg
# before the camera sees the tabletop. Right is a negative angle in the base
# frame, so the default is -90 deg, not the ready pose's -45 deg.
AZIMUTH_DEG_DEFAULT = -90.0
MIN_REACHABLE_POSES = 8


class _RefuseMotion:
    """Auto scatter refused to move (too few reachable poses, or operator abort)."""


REFUSED = _RefuseMotion()


def scatter_poses_for(azimuth_deg: float):
    """SCATTER_POSES rotated about base z. 0 deg is item-for-item identical."""
    return rotate_poses_about_base(SCATTER_POSES, math.radians(float(azimuth_deg)))


def _joint_margin_rad() -> float:
    """Same default make_controller_ik_check uses. Not a new motion parameter."""
    return float(
        inspect.signature(make_controller_ik_check).parameters["min_joint_margin_rad"].default
    )


def optical_axis_table_hit(pose, T_hand_eye, cfg, table_z_m: float):
    """Where this pose's camera +Z axis meets the horizontal table, or None.

    Camera +Z is the optical axis (same convention as observe_pose_for).
    T_cam2base includes the stored hand-eye and hand_eye_compensation_m.
    """
    T_tcp = pose6d_to_mat4(*pose)
    T_cam = compose_cam_to_base_transform(T_tcp, T_hand_eye, cfg)
    origin = np.asarray(T_cam[:3, 3], dtype=np.float64)
    direction = np.asarray(T_cam[:3, 2], dtype=np.float64)
    if abs(float(direction[2])) < 1e-9:
        return None
    t = (float(table_z_m) - float(origin[2])) / float(direction[2])
    if t <= 0.0:
        return None
    return origin + t * direction


def print_marker_target(poses, T_hand_eye, cfg):
    """Print each optical-axis / table hit, the mean, and where to tape the marker."""
    table_z = float(cfg["grasp_pipeline"]["grasp"]["table_z_m"])
    hits = []
    print(f"[Marker] 相机光轴与桌面 z={table_z:.3f} m 的交点")
    for i, pose in enumerate(poses):
        hit = optical_axis_table_hit(pose, T_hand_eye, cfg, table_z)
        if hit is None:
            print(f"[Marker] pose {i + 1}: 光轴与桌面无交点")
            continue
        hits.append(hit)
        print(f"[Marker] pose {i + 1}: ({hit[0]:+.3f}, {hit[1]:+.3f}, {hit[2]:+.3f}) m")
    if not hits:
        print("[Marker] 无法估计标记位置")
        return None
    mean = np.mean(np.stack(hits, axis=0), axis=0)
    reach = float(math.hypot(mean[0], mean[1]))
    print(f"[Marker] 平均 ({mean[0]:+.3f}, {mean[1]:+.3f}) m，离 J1 转轴 {reach * 100:.0f} cm")
    print(f"标记中心放在 ({mean[0]:+.3f}, {mean[1]:+.3f})")
    return mean


def explain_unreachable(controller, pose, q_seed) -> str:
    """Why make_controller_ik_check rejected this pose: no IK, or joint margin."""
    if not hasattr(controller, "_model"):
        return "IK 无解或关节余量不足"
    T = pose6d_to_mat4(*pose)
    raw = make_controller_ik_check(controller, min_joint_margin_rad=0.0)
    q = raw(T, q_seed)
    if q is None:
        return "IK 无解"
    n = int(controller._n)
    margin = _joint_margin_rad()
    lo = np.asarray(controller._model.lowerPositionLimit[:n], dtype=np.float64)
    hi = np.asarray(controller._model.upperPositionLimit[:n], dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    bits = []
    for i, (qi, lo_i, hi_i) in enumerate(zip(q, lo, hi)):
        if qi < lo_i + margin or qi > hi_i - margin:
            bits.append(
                f"J{i + 1}={math.degrees(float(qi)):.1f} deg"
                f" (limit {math.degrees(float(lo_i)):.1f}..{math.degrees(float(hi_i)):.1f})"
            )
    if not bits:
        return "关节余量不足"
    return "关节余量不足 " + ", ".join(bits)


def select_moves(poses, ik_check, q_seed, explain, tag: str = "[Scatter]"):
    """Offline IK + joint-margin gate. None means fewer than 8 reachable: do not move.

    ``ik_check`` is make_controller_ik_check (or a test double). The seed is
    chained the way move_to_traj chains measured joints, without moving.
    """
    q = np.asarray(q_seed, dtype=np.float64).copy()
    kept = []
    for i, pose in enumerate(poses):
        sol = ik_check(pose6d_to_mat4(*pose), q)
        if sol is None:
            why = explain(i, pose, q)
            print(f"{tag} pose {i + 1}/{len(poses)} 跳过: {why}")
            continue
        kept.append((i, pose))
        q = np.asarray(sol, dtype=np.float64)
    if len(kept) < MIN_REACHABLE_POSES:
        print(f"{tag} 可达 {len(kept)} 个，少于 {MIN_REACHABLE_POSES} 个，不运动")
        return None
    return kept


def move_scatter_pose(move, pose) -> bool:
    """One scatter move via the existing move_to_traj.

    The first call leaves ready (base azimuth about -45 deg) for a pose near
    -90 deg, about 45 deg of J1. Duration is AUTO_MOVE_DURATION_S (3 s).
    """
    x, y, z, roll, pitch, yaw = pose
    return bool(move(x, y, z, roll, pitch, yaw, duration=AUTO_MOVE_DURATION_S))


def _measured_q(controller) -> np.ndarray:
    q = controller.rebotarm.get_state(request_feedback=False)[0]
    return np.asarray(q[: controller._n], dtype=np.float64)


def _confirm_start() -> bool:
    print("[Scatter] 标记贴好、旁边的红色方块挪开后，按 Enter 开始运动（q = 不运动并退出）")
    try:
        line = input()
    except EOFError:
        print("[Scatter] 没有终端输入，不运动")
        return False
    if line.strip().lower() == "q":
        print("[Scatter] 不运动")
        return False
    return True


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", action="store_true", help="table-plane check only")
    ap.add_argument("--scatter", action="store_true", help="marker-scatter check only")
    ap.add_argument("--manual", action="store_true", help="hand-guided scatter poses")
    ap.add_argument(
        "--azimuth-deg",
        type=float,
        default=AZIMUTH_DEG_DEFAULT,
        help="rotate scatter poses about base z (degrees). "
             "Default -90: J1 turns right so the camera sees the table. "
             "0 reproduces the unrotated pose table.",
    )
    return ap


def rotate_poses_about_base(poses, az_rad):
    """Rotate (x, y, z, roll, pitch, yaw) poses about base z by az_rad.
    pos_rot_to_se3 uses pin.rpy.rpyToMatrix = Rz(yaw) Ry(pitch) Rx(roll),
    so adding az to yaw equals Rz(az) @ R; roll/pitch unchanged.
    The whole pose set rotates rigidly about J1, so IK only shifts J1."""
    az = float(az_rad)
    if az == 0.0:
        return [tuple(pose) for pose in poses]
    c, s = math.cos(az), math.sin(az)
    return [(c * x - s * y, s * x + c * y, z, r, p, w + az)
            for (x, y, z, r, p, w) in poses]


# Mean camera-axis / table hit of the 9 scatter poses at azimuth 0,
# from config/calibration/orbbec_gemini2/hand_eye.npz (computed 2026-11-12).
SCATTER_LOOK_AT_XY_AZ0 = (0.462, 0.008)


def _connect(cfg):
    robot_cfg = cfg.get("robot", {})
    selected = selected_arm_config(robot_cfg.get("repo_root"))
    rebotarm = RebotArm()
    controller = RebotArmEndPose(rebotarm, arm_control_mode=selected.controller_mode)
    grasp_driver = GraspDriver(
        rebotarm,
        controller,
        gripper_config=robot_cfg.get("gripper"),
        repo_root=robot_cfg.get("repo_root"),
        motion_config=robot_cfg.get("motion_smoothing"),
        monitor_config=(cfg.get("estop") or {}).get("monitor"),
        trace_config=robot_cfg.get("motion_trace"),
        friction_ff=robot_cfg.get("friction_ff"),
        inertia_ff=robot_cfg.get("inertia_ff"),
        payload=robot_cfg.get("payload"),
        deep_check_config=robot_cfg.get("deep_check"),
    )
    grasp_driver.start()
    return rebotarm, controller, grasp_driver


def _fresh_frame(cam, drain: int = 3):
    """Drain stale FIFO frames and return one fresh (bgr, depth) pair."""
    read_fn = getattr(cam, "get_latest_frame", None)
    if not callable(read_fn):
        read_fn = cam.get_frame
    for _ in range(max(0, int(drain))):
        read_fn()
    return read_fn()


def _print_estop_udp(hk) -> None:
    """Operator must see udp : ACTIVE. FAILED = port 47811 taken."""
    if hk is None:
        return
    udp = str((hk.status or {}).get("udp") or "")
    if udp.startswith("ACTIVE"):
        return
    print("[Handeye] 急停 UDP 未激活（启动横幅需要 udp : ACTIVE）。"
          "先结束占用 47811 的进程（另一份 main.py / 触碰脚本），再重开。"
          "现在全局 Ctrl+Space 无效。")


def _shutdown(grasp_driver, controller, rebotarm, cfg, out_dir) -> str:
    """Lift → ready → end (or rigid hold). Same path as tcp_touch_calib."""
    from utils.estop import get_active as _estop_get

    wait_teach_handover(
        getattr(grasp_driver, "_teach_lock", None) if grasp_driver is not None else None,
        grasp_driver, controller)
    es = _estop_get()
    kind = "held"
    if controller is not None and getattr(controller, "_running", False):
        ready = (cfg or {}).get("robot", {}).get("ready_pose") or {}
        kind = safe_exit(controller, grasp_driver, ready, es, cfg)
        print(f"[Exit] {kind}")
    elif rebotarm is not None and (es is None or not getattr(es, "latched", False)):
        rebotarm.disconnect()
        kind = "ended"
    dump_motion_trace(grasp_driver, out_dir / "motion_trace.npz")
    return kind


def check_table(cam, T_hand_eye, grasp_driver, cfg):
    """RANSAC the table in the CURRENT frame; report tilt + z at reaches + RGB-vs-Depth check."""
    bgr, depth = _fresh_frame(cam, drain=3)
    if depth is None:
        print("[Table] No depth frame")
        return None
    T_cam2base = grasp_driver.get_tcp_pose() @ T_hand_eye
    comp = cfg.get("calibration", {}).get("hand_eye_compensation_m") or {}
    T_cam2base[:3, 3] += np.array([comp.get("x", 0.0), comp.get("y", 0.0), comp.get("z", 0.0)])
    plane = fit_table_plane_base(depth, cam.K, T_cam2base)
    if plane is None:
        print("[Table] Plane fit failed (insufficient inliers)")
        return None
    n = np.asarray(plane["n"])
    print(f"[Table] normal=({n[0]:+.4f},{n[1]:+.4f},{n[2]:+.4f})  "
          f"tilt={plane['tilt_deg']:.2f} deg  inliers={plane['n_inliers']}")
    for reach in (0.2, 0.3, 0.5, 0.7):
        x, y = reach / 2**0.5, -reach / 2**0.5  # workspace azimuth -45 deg
        z = -(n[0] * x + n[1] * y + plane["d"]) / n[2]
        print(f"        table z @ reach {reach:.1f} m: {z * 1000:+.1f} mm")
    if bgr is not None and hasattr(cam, "detect_aruco"):
        try:
            pose = cam.detect_aruco(bgr)
        except Exception:
            pose = None
        if pose is not None:
            T_mb = T_cam2base @ pose.T_marker2cam
            aruco_tilt = math.degrees(math.acos(float(np.clip(abs(float(T_mb[2, 2])), -1.0, 1.0))))
            print(f"[Table] ArUco 基座系法向倾角 = {aruco_tilt:.2f} deg")
            rvd = rgb_vs_depth_normal_angle_deg(pose.T_marker2cam, depth, cam.K)
            if rvd is not None:
                print(
                    f"[RGB-vs-Depth] 相机系 ArUco 法向 vs Depth 桌面法向夹角 = "
                    f"{rvd['angle_deg']:.2f} deg (面偏移 {rvd['plane_offset_mm']:.1f} mm)"
                )
    print("[Table] ACCEPT: tilt < 0.5 deg (or matches the H0 spirit-level "
          "reading), reach z spread <= 3 mm")
    return plane


def check_scatter(cam, T_hand_eye, grasp_driver, controller, cfg, manual, on_first_pose=None):
    """Observe the FIXED marker from >=8 poses; report position scatter."""
    positions = []
    first_pose_done = False
    if manual:
        print("[Scatter] Move the arm by hand; Enter=sample  q=finish")
        while True:
            line = input("> ")
            if line.strip().lower() == "q":
                break
            bgr, _ = cam.get_frame()
            pose = cam.detect_aruco(bgr) if bgr is not None else None
            if pose is None:
                print("  marker not visible")
                continue
            if not first_pose_done:
                first_pose_done = True
                if on_first_pose is not None:
                    on_first_pose()
            positions.append(_marker_base(grasp_driver, T_hand_eye, pose, cfg))
            print(f"  sample {len(positions)}: {np.round(positions[-1], 4)}")
    else:
        poses = list(SCATTER_POSES)
        if hasattr(controller, "_model"):
            kept = select_moves(
                poses,
                make_controller_ik_check(controller),
                _measured_q(controller),
                lambda _i, p, q: explain_unreachable(controller, p, q),
            )
            if kept is None:
                return None
            poses = [p for _, p in kept]
        print(f"[Scatter] traversing {len(poses)} poses")
        for i, (x, y, z, r, p, w) in enumerate(poses):
            print(f"  [{i + 1}/{len(poses)}] ({x:.2f},{y:.2f},{z:.2f})")
            if not controller.move_to_traj(x, y, z, r, p, w, duration=AUTO_MOVE_DURATION_S):
                print("    unreachable, skipped")
                continue
            time.sleep(AUTO_MOVE_DURATION_S + 0.6)
            if not first_pose_done:
                first_pose_done = True
                if on_first_pose is not None:
                    on_first_pose()
            pose = None
            deadline = time.time() + 2.5
            while time.time() < deadline and pose is None:
                bgr, _ = _fresh_frame(cam, drain=3)
                if bgr is not None:
                    pose = cam.detect_aruco(bgr)
                else:
                    time.sleep(0.05)
            if pose is None:
                print("    marker not visible, skipped")
                continue
            positions.append(_marker_base(grasp_driver, T_hand_eye, pose, cfg))
            print(f"    marker base = {np.round(positions[-1], 4)} m")
    if len(positions) < 3:
        print(f"[Scatter] too few samples ({len(positions)}); no verdict")
        return None
    stats = marker_scatter_stats(positions)
    print(f"[Scatter] n={stats['n']}  std={stats['std_mm']:.1f} mm  "
          f"max dev={stats['max_dev_mm']:.1f} mm   (ACCEPT: max <= 3 mm)")
    return stats


def _marker_base(grasp_driver, T_hand_eye, pose, cfg=None):
    T_g2b = grasp_driver.get_tcp_pose()
    T_cam2base = compose_cam_to_base_transform(T_g2b, T_hand_eye, cfg or {})
    return (T_cam2base @ pose.T_marker2cam)[:3, 3]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", action="store_true", help="table-plane check only")
    ap.add_argument("--scatter", action="store_true", help="marker-scatter check only")
    ap.add_argument("--manual", action="store_true", help="hand-guided scatter poses")
    ap.add_argument("--azimuth-deg", type=float, default=-90.0,
                    help="rotate scatter poses about J1 (deg). -90 = arm turned right "
                         "to face the table (user setup 2026-11-12); 0 = original poses")
    args = ap.parse_args()
    global SCATTER_POSES
    az = math.radians(args.azimuth_deg)
    SCATTER_POSES = rotate_poses_about_base(CALIB_POSES_XYZ[::3], az)
    mx, my = rotate_poses_about_base([(*SCATTER_LOOK_AT_XY_AZ0, 0, 0, 0, 0)], az)[0][:2]
    print(f"[Scatter] azimuth {args.azimuth_deg:+.0f} deg — 标记中心放在基座坐标 "
          f"x={mx:+.2f} m, y={my:+.2f} m（离 J1 转轴约 46 cm），平贴桌面")
    run_both = not (args.table or args.scatter)
    run_table = args.table or run_both
    run_scatter = args.scatter or run_both

    root = Path(__file__).resolve().parents[2]
    cfg = load_config(root / "config" / "default.yaml")
    cam = make_camera(cfg)
    aruco_cfg = cfg["calibration"]["aruco"]

    calib_dir = root / "config" / "calibration" / str(cfg["camera"]["type"])
    he = np.load(calib_dir / "hand_eye.npz")
    T_hand_eye = he["T_result"]

    from utils.estop import EStopAbort, install as _estop_install

    cam.open()
    cam.warm_up(15)
    cam.setup_aruco(
        marker_length_m=aruco_cfg["marker_length_m"],
        dict_id=aruco_cfg.get("dict_id", 0),
        target_marker_id=aruco_cfg.get("target_marker_id"),
    )
    enable_aruco_subpix(cam)

    rebotarm = controller = grasp_driver = None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = root / "Log" / "handeye" / stamp
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Log/handeye NTFS MFT record corrupt (EINVAL, 2026-11-29); fall back
        # to a sibling dir until chkdsk repairs the volume.
        out_dir = root / "Log" / "handeye_fallback" / stamp
        out_dir.mkdir(parents=True, exist_ok=True)
    done_exit = False
    try:
        rebotarm, controller, grasp_driver = _connect(cfg)
        _, hk = _estop_install(cfg.get("estop"), controller, grasp_driver, root)
        _print_estop_udp(hk)
        if run_scatter:
            on_first = (lambda: check_table(cam, T_hand_eye, grasp_driver, cfg)) if run_table else None
            check_scatter(cam, T_hand_eye, grasp_driver, controller, cfg, args.manual, on_first_pose=on_first)
        elif run_table:
            moved = args.manual
            if not args.manual:
                for x, y, z, r, p, w in SCATTER_POSES:
                    if controller.move_to_traj(x, y, z, r, p, w, duration=AUTO_MOVE_DURATION_S):
                        time.sleep(AUTO_MOVE_DURATION_S + 0.6)
                        moved = True
                        break
            if moved:
                check_table(cam, T_hand_eye, grasp_driver, cfg)
            else:
                print("[Table] 无可达的 scatter 位姿，不在折叠位姿检查")
        _shutdown(grasp_driver, controller, rebotarm, cfg, out_dir)
        done_exit = True
    except EStopAbort:
        print("[Handeye] e-stop")
        return 2
    finally:
        if not done_exit:
            try:
                _shutdown(grasp_driver, controller, rebotarm, cfg, out_dir)
            except Exception as exc:
                print(f"[Exit] {exc}")
        try:
            cam.close()
        except Exception:
            pass
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
