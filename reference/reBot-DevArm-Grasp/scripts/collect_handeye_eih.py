"""
Eye-in-hand calibration data collection and solving (RGB-D camera + reBotArm).

Modes:
  Auto mode (default): the arm traverses 50 preset poses, captures samples
                       when ArUco is detected, and skips timed-out poses.
  Manual mode (--manual): gravity compensation lets the user move the arm by
                          hand. Release the arm to lock it, then press Enter.

Setup:
  The camera is mounted on the end effector.
  The ArUco marker is fixed on the work surface.

Usage:
    python scripts/collect_handeye_eih.py           # auto mode
    python scripts/collect_handeye_eih.py --manual  # manual gravity mode
"""

import argparse
import json
import math
import os
import queue
import shutil
import sys
import threading
import time
import cv2
import numpy as np
from pathlib import Path
from typing import Any, Optional, Sequence

_GRASP_ROOT = Path(__file__).resolve().parent.parent
_SIBLING_SDK = _GRASP_ROOT.parent / "reBotArm_control_py"
sys.path.insert(0, str(_GRASP_ROOT))
if _SIBLING_SDK.is_dir():
    sys.path.insert(0, str(_SIBLING_SDK))

os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype")

from drivers.camera import make_camera
from drivers.robot.grasp_driver import GraspDriver, selected_arm_config
from reBotArm_control_py.actuator import RebotArm
from reBotArm_control_py.controllers import RebotArmEndPose
from calibration.hand_eye import CalibMode, CalibResult, HandEyeCalibrator
from utils.base_frame_grasp import make_controller_ik_check
from utils.camera_utils import load_config
from utils.handeye_verify import (
    detect_aruco_with_corners,
    diagnose_handeye_zero_offset,
    enable_aruco_subpix,
    fit_depth_plane_cam,
    rgb_vs_depth_normal_angle_deg,
    solve_and_refine_hand_eye,
)
from utils.transforms import rotation_matrix_to_euler_zyx


# ==========================================
# Preset calibration poses in Cartesian space, using meters and radians.
# (x, y, z, roll, pitch, yaw)
# pitch > 0 points the end effector downward toward the ArUco marker.
#
# NOTE: pose set imported from wrc_demo's calib_wrist.py (25 poses tuned for
# the reBot DevArm wrist link: x bounded 0.20-0.40 m, gentle roll/yaw) to
# avoid exceeding joint travel limits on this arm.
# ==========================================
CALIB_POSES_XYZ = [
    (0.28, 0.00, 0.30, 0.00, 0.50, 0.00),
    (0.28, 0.00, 0.30, 0.00, 0.70, 0.00),
    (0.28, 0.00, 0.30, 0.00, 0.90, 0.00),
    (0.28, -0.15, 0.30, 0.00, 0.60, 0.00),
    (0.28, 0.15, 0.30, 0.00, 0.60, 0.00),
    (0.28, -0.20, 0.32, 0.00, 0.50, 0.00),
    (0.28, 0.20, 0.32, 0.00, 0.50, 0.00),
    (0.35, 0.00, 0.28, 0.00, 0.60, 0.00),
    (0.22, 0.00, 0.35, 0.00, 0.70, 0.00),
    (0.38, 0.00, 0.25, 0.00, 0.80, 0.00),
    (0.28, 0.00, 0.30, 0.00, 0.60, -0.30),
    (0.28, 0.00, 0.30, 0.00, 0.60, 0.30),
    (0.28, 0.00, 0.30, 0.00, 0.60, -0.60),
    (0.28, 0.00, 0.30, 0.00, 0.60, 0.60),
    (0.28, 0.00, 0.30, -0.40, 0.60, 0.00),
    (0.28, 0.00, 0.30, 0.40, 0.60, 0.00),
    (0.28, 0.00, 0.40, 0.00, 0.50, 0.00),
    (0.28, 0.10, 0.40, 0.00, 0.50, 0.30),
    (0.28, -0.10, 0.40, 0.00, 0.50, -0.30),
    (0.28, 0.00, 0.22, 0.00, 0.80, 0.00),
    (0.28, 0.08, 0.22, 0.00, 0.80, 0.20),
    (0.28, -0.08, 0.22, 0.00, 0.80, -0.20),
    (0.32, 0.15, 0.26, 0.30, 0.70, 0.40),
    (0.32, -0.15, 0.26, -0.30, 0.70, -0.40),
    (0.24, 0.12, 0.35, 0.20, 0.55, 0.25),
]

# pos_rot_to_se3 builds R = pin.rpy.rpyToMatrix(roll, pitch, yaw)
# = Rz(yaw) @ Ry(pitch) @ Rx(roll). Left-multiplying by Rz(az) is therefore
# yaw += az, with roll and pitch unchanged, and (x, y) rotated about base z.
# az == 0 returns the same values item for item. Default stays 0 so the
# pose table and the auto traversal are unchanged unless asked.
AZIMUTH_DEG_DEFAULT = 0.0


def backup_existing_handeye(save_path: Path, stamp: str | None = None) -> Path | None:
    """Back up an existing hand_eye.npz to hand_eye.npz.bak-<timestamp> before overwriting."""
    save_path = Path(save_path)
    if not save_path.exists():
        return None
    ts = stamp or time.strftime("%Y%m%d-%H%M%S")
    bak_path = save_path.with_name(f"{save_path.name}.bak-{ts}")
    shutil.copy2(save_path, bak_path)
    return bak_path


def _read_latest_frame(cam: Any) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    fn = getattr(cam, "get_latest_frame", None)
    if callable(fn):
        return fn()
    return cam.get_frame()


def _solve_and_gate_samples(
    T_g2b_list: list[np.ndarray],
    T_m2c_list: list[np.ndarray],
    *,
    corners_list: Optional[list[np.ndarray]],
    obj_pts: Optional[np.ndarray],
    K: Optional[np.ndarray],
    D: Optional[np.ndarray],
    out_dir: Path,
    save_path: Optional[Path],
    apply_save: bool,
    max_rot_res_deg: float,
    max_tr_res_mm: float,
    force_save: bool,
    rgb_depth_checks: Optional[list[dict[str, Any]]] = None,
    summary_name: str = "summary.json",
    q6_list: Optional[list[Any]] = None,
    plane_samples: Optional[Any] = None,
    robot_model: Optional[Any] = None,
) -> tuple[dict[str, Any], bool]:
    """Run multi-method AX=XB + outlier rejection + GN refinement + write gate.

    20261130-02 T2: ``q6_list``（>=8）+ ``plane_samples``（list[dict] 或
    npz dict，缺失 plane_* 亦可）+ ``robot_model`` 非 None 时追加只读
    零偏体检 diagnose_handeye_zero_offset -> summary["zero_offset_diag"]；
    任一失败仅记录，绝不阻断标定主链。"""
    min_req = max(MIN_CALIB_SAMPLES, 8)
    res = solve_and_refine_hand_eye(
        T_g2b_list,
        T_m2c_list,
        corners_px_list=corners_list if (corners_list and len(corners_list) == len(T_g2b_list)) else None,
        obj_pts=obj_pts,
        K=K,
        D=D,
        max_rot_res_deg=float(max_rot_res_deg),
        max_tr_res_mm=float(max_tr_res_mm),
        min_samples=min_req,
    )

    print("\n=== Hand-Eye Multi-Method Summary ===")
    for m_name, m_info in res["all_methods"].items():
        print(f"  {m_name:10s}: rot_res={m_info['rot_res_deg']:.3f} deg  tr_res={m_info['tr_res_mm']:.2f} mm")
    print(
        f"[Result] Selected={res['method_used']}  inliers={res['n_inliers']}/{res['n_total']}  "
        f"outliers={res['outlier_indices']}"
    )
    print(
        f"[Result] Marker residual: mean_rot={res['mean_rot_deg']:.3f} deg (max={res['max_rot_deg']:.3f}) | "
        f"mean_tr={res['mean_tr_mm']:.2f} mm (max={res['max_tr_mm']:.2f}) | "
        f"board_tilt={res['board_tilt_deg']:.2f} deg"
        + (f" | rms_px={res['rms_px']:.3f} px" if res["rms_px"] is not None else "")
    )
    if rgb_depth_checks:
        angs = [float(c["angle_deg"]) for c in rgb_depth_checks if c.get("angle_deg") is not None]
        if angs:
            print(f"[RGB-vs-Depth] median normal angle = {float(np.median(angs)):.2f} deg (n={len(angs)})")

    T_res = np.asarray(res["T_result"], dtype=np.float64)
    t = T_res[:3, 3]
    print(f"[Result] T_cam2gripper t = [{t[0]:+.4f}, {t[1]:+.4f}, {t[2]:+.4f}] m")

    summary = {
        "method_used": res["method_used"],
        "refined": bool(res["refined"]),
        "rms_px": res["rms_px"],
        "accepted": bool(res["accepted"]),
        "reject_reasons": list(res["reject_reasons"]),
        "n_total": int(res["n_total"]),
        "n_inliers": int(res["n_inliers"]),
        "outlier_indices": list(res["outlier_indices"]),
        "mean_rot_deg": float(res["mean_rot_deg"]),
        "max_rot_deg": float(res["max_rot_deg"]),
        "mean_tr_mm": float(res["mean_tr_mm"]),
        "max_tr_mm": float(res["max_tr_mm"]),
        "board_tilt_deg": float(res["board_tilt_deg"]),
        "all_methods": res["all_methods"],
        "T_result": T_res.tolist(),
        "T_board2base": np.asarray(res["T_board2base"], dtype=np.float64).tolist(),
        "rgb_depth_checks": list(rgb_depth_checks or []),
    }

    # 20261130-02 T2: 只读零偏防呆体检（>=8 个含 q6 的样本时触发）。
    if q6_list is not None and len(q6_list) >= 8:
        try:
            rm = robot_model
            if rm is None:
                try:
                    from utils.rs_kinematics.model import RobotModel
                    rm = RobotModel()
                except Exception:
                    rm = None
            if rm is not None:
                samples_in = plane_samples
                if isinstance(samples_in, (list, tuple)):
                    recs = []
                    for s in samples_in:
                        rec = dict(s)
                        if rec.get("K") is None:
                            rec["K"] = K
                        if rec.get("D") is None:
                            rec["D"] = D
                        if rec.get("obj_pts") is None:
                            rec["obj_pts"] = obj_pts
                        recs.append(rec)
                    samples_in = recs
                if samples_in is None:
                    samples_in = [
                        {
                            "q6": np.asarray(q6_list[i]),
                            "T_m2c": T_m2c_list[i],
                            "T_g2b": T_g2b_list[i],
                            "corners_px": (corners_list[i] if corners_list and i < len(corners_list) else None),
                            "obj_pts": obj_pts,
                            "K": K,
                            "D": D,
                        }
                        for i in range(len(q6_list))
                    ]
                diag = diagnose_handeye_zero_offset(samples_in, rm, T_hand_eye0=T_res)
                summary["zero_offset_diag"] = _jsonable(diag)
                for w in (diag.get("warnings") or []):
                    print(f"[ZeroOffsetDiag][WARN] {w}")
                if diag.get("ok"):
                    print(
                        f"[ZeroOffsetDiag] board_z={diag.get('board_z_mm')} mm | "
                        f"dq_j3_j4={np.round(np.asarray(diag.get('dq_j3_j4_deg') or np.zeros(6)), 2).tolist()} | "
                        f"dq2_5={np.round(np.asarray(diag.get('dq2_5_deg') or np.zeros(6)), 2).tolist()} | "
                        f"pseudo_cancel={diag.get('pseudo_cancel_j3_j4')}"
                    )
        except Exception as exc:
            summary["zero_offset_diag"] = {"ok": False, "error": str(exc)}
            print(f"[ZeroOffsetDiag][WARN] 零偏体检异常（不阻断标定）: {exc}")

    (out_dir / summary_name).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    saved = False
    if res["accepted"] or force_save:
        if not res["accepted"] and force_save:
            print(f"[WARN] --force-save enabled despite gate failure: {res['reject_reasons']}")
        if apply_save and save_path is not None:
            bak_path = backup_existing_handeye(save_path)
            if bak_path is not None:
                print(f"[Result] Backed up existing {save_path.name} -> {bak_path.name}")
            HandEyeCalibrator.save(
                CalibResult(
                    T_result=T_res,
                    mode=CalibMode.EYE_IN_HAND.value,
                    n_samples=int(res["n_inliers"]),
                    method=str(res["method_used"]),
                ),
                save_path,
            )
            print(f"[Result] [OK] Saved to {save_path}")
            saved = True
    else:
        rej_path = out_dir / "hand_eye_rejected.npz"
        HandEyeCalibrator.save(
            CalibResult(
                T_result=T_res,
                mode=CalibMode.EYE_IN_HAND.value,
                n_samples=int(res["n_inliers"]),
                method=str(res["method_used"]),
            ),
            rej_path,
        )
        print(
            f"[REJECT] 残差超限 ({'; '.join(res['reject_reasons'])})，已拒绝覆盖 {save_path}！"
            f"候选矩阵保存在 {rej_path}，原始角点与图像保存在 {out_dir}。"
        )
    return summary, saved


def reprocess_handeye_samples(
    samples_dir: Path,
    *,
    save_path: Optional[Path] = None,
    apply: bool = False,
    max_rot_res_deg: float = 2.0,
    max_tr_res_mm: float = 10.0,
    force_save: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Offline re-solve and verify from a recorded ``samples.npz`` directory."""
    samples_dir = Path(samples_dir)
    npz_path = samples_dir / "samples.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing samples.npz in {samples_dir}")
    data = np.load(str(npz_path), allow_pickle=False)
    T_g2b_list = [np.asarray(T, dtype=np.float64) for T in data["T_g2b"]]
    T_m2c_list = [np.asarray(T, dtype=np.float64) for T in data["T_m2c"]]
    corners_list = (
        [np.asarray(c, dtype=np.float64) for c in data["corners_px"]]
        if "corners_px" in data and data["corners_px"].size > 0
        else None
    )
    obj_pts = np.asarray(data["obj_pts"], dtype=np.float64) if "obj_pts" in data and data["obj_pts"].size > 0 else None
    K = np.asarray(data["K"], dtype=np.float64) if "K" in data and data["K"].size == 9 else None
    D = np.asarray(data["D"], dtype=np.float64) if "D" in data and data["D"].size > 0 else None

    # 20261130-02 T2: 可选零偏体检透传（q6 + plane_*；缺失 plane_* 时纯角点仍可预警）。
    q6_list = None
    plane_samples = None
    rm = None
    if "q6" in data and np.asarray(data["q6"]).reshape(-1, 6).shape[0] >= 8:
        q6_list = [np.asarray(q, dtype=np.float64) for q in data["q6"]]
        try:
            plane_samples = _npz_to_sample_records(npz_path)
        except Exception:
            plane_samples = None
        try:
            from utils.rs_kinematics.model import RobotModel
            rm = RobotModel()
        except Exception:
            rm = None
    return _solve_and_gate_samples(
        T_g2b_list,
        T_m2c_list,
        corners_list=corners_list,
        obj_pts=obj_pts,
        K=K,
        D=D,
        out_dir=samples_dir,
        save_path=save_path,
        apply_save=apply,
        max_rot_res_deg=max_rot_res_deg,
        max_tr_res_mm=max_tr_res_mm,
        force_save=force_save,
        summary_name="reprocessed_summary.json",
        q6_list=q6_list,
        plane_samples=plane_samples,
        robot_model=rm,
    )


# ==========================================
# Joint-offset calib mode (2026-11-30 任务书：单轴解耦 + 正反往返 +
# Depth 桌面高度联合体检与视觉软零偏补偿)。默认关闭；结果只写会话目录，
# 绝不覆写生产 config/calibration/<cam>/hand_eye.npz，绝不调用 set_zero。
# ==========================================

#: 单轴扫动的关节索引（J1..J4，0-based）。
JOINT_OFFSET_SWEEP_AXES = (0, 1, 2, 3)
#: --axis-span-deg 默认半幅（J1..J4，deg）。
JOINT_OFFSET_SPAN_DEG_DEFAULT = (20.0, 10.0, 10.0, 10.0)
#: TCP 最低高度下限（m，base 系 z）；会话内再按起始位姿下压 10cm 收紧。
JOINT_OFFSET_Z_FLOOR_M = 0.15
#: 单轴段规划的关节限位余量（rad）。
JOINT_OFFSET_MARGIN_RAD = math.radians(2.0)
#: min-jerk 单段峰值速度上限（rad/s），远低于控制器限速。
JOINT_OFFSET_LEG_VEL_RAD = 0.30
#: 从折叠休眠位抬起并转至前方观察位的峰值速度上限（rad/s）。
JOINT_OFFSET_APPROACH_VEL_RAD = 0.45


def _fk_tcp_z(robot_model: Any, q6: Any, tcp_frame: str = "gripper_end") -> float:
    """FK 取 TCP(gripper_end) 在 base 系的 z（m）。"""
    T = robot_model.placement(np.asarray(q6, dtype=np.float64), tcp_frame)
    H = getattr(T, "homogeneous", None)
    M = np.asarray(H if H is not None else T, dtype=np.float64)
    return float(M[2, 3])


def axis_sweep_pose_ok(
    robot_model: Any,
    q_from: Any,
    q_to: Any,
    *,
    tcp_frame: str = "gripper_end",
    z_floor_m: float = JOINT_OFFSET_Z_FLOOR_M,
    margin_rad: float = JOINT_OFFSET_MARGIN_RAD,
    n_path: int = 9,
) -> tuple[bool, str]:
    """单轴运动段安全检查：q_to 在关节限位内（含余量）且 q_from→q_to
    采样路径上 TCP z 均不低于 z_floor_m。robot_model=None 时只查形状。"""
    q1 = np.asarray(q_to, dtype=np.float64).reshape(-1)
    if q1.size != 6:
        return False, "bad-q6"
    if robot_model is None:
        return True, "ok"
    try:
        if not robot_model.within_limits(q1, eps=float(margin_rad)):
            return False, "joint-limit"
    except Exception as exc:
        return False, f"limit-check:{exc}"
    q0 = np.asarray(q_from, dtype=np.float64).reshape(-1)
    if q0.size != 6:
        q0 = q1.copy()
    for a in np.linspace(0.0, 1.0, int(n_path)):
        q = q0 + float(a) * (q1 - q0)
        try:
            z = _fk_tcp_z(robot_model, q, tcp_frame)
        except Exception as exc:
            return False, f"fk-error:{exc}"
        if z < float(z_floor_m):
            return False, f"tcp-z {z:.3f}m < floor {float(z_floor_m):.3f}m"
    return True, "ok"


def clamp_axis_amplitude(
    q_base: Any,
    axis_idx: int,
    amplitude_rad: float,
    robot_model: Any,
    *,
    margin_rad: float = JOINT_OFFSET_MARGIN_RAD,
) -> float:
    """把期望半幅裁剪到关节限位安全范围内（对称），返回 rad。"""
    try:
        lo = float(robot_model.lower[int(axis_idx)])
        hi = float(robot_model.upper[int(axis_idx)])
    except Exception:
        return float(amplitude_rad)
    qb = float(np.asarray(q_base, dtype=np.float64).reshape(-1)[int(axis_idx)])
    a = min(float(amplitude_rad), qb - lo - float(margin_rad), hi - qb - float(margin_rad))
    return max(0.0, float(a))


def plan_joint_offset_approach(
    q_now: Any,
    obs_pose: Sequence[float],
    robot_model: Any,
    *,
    lift_path_file: Optional[Any] = None,
) -> list[np.ndarray]:
    """规划从当前位姿（含 90° 折叠休眠位）安全前往前方手眼观察位的关节航点序列。

    若处于折叠位且 ``rs_lift_path.json`` 可用，先沿示教 90° 抬起路径离架，
    再以抬起末端为初值求解前方观察位 ``obs_pose`` 的 IK 航点；全程只做纯几何
    规划，不触碰电机。
    """
    from reBotArm_control_py.controllers.rebotarm_endpose_controller import (
        pos_rot_to_se3,
        solve_ik,
    )
    from utils.lift_path import dedupe_poses, load_lift_path, rest_is_folded

    q0 = np.asarray(q_now, dtype=np.float64).reshape(6)
    waypoints: list[list[float]] = []
    q_seed = q0.copy()

    if lift_path_file is not None and rest_is_folded(q0):
        lp = Path(lift_path_file)
        if lp.is_file():
            _rest, points, _home = load_lift_path(lp)
            for p in points:
                waypoints.append([float(v) for v in p[:6]])
            if waypoints:
                q_seed = np.asarray(waypoints[-1], dtype=np.float64)

    x, y, z, roll, pitch, yaw = (float(v) for v in obs_pose)
    T_tgt = pos_rot_to_se3(np.array([x, y, z]), roll=roll, pitch=pitch, yaw=yaw)
    ik = solve_ik(
        robot_model.model,
        robot_model.data,
        robot_model.fid["gripper_end"],
        T_tgt,
        robot_model.pad(q_seed),
        controlled_joints=6,
    )
    if not getattr(ik, "success", False):
        raise RuntimeError(
            f"joint-offset observe pose IK failed (err={getattr(ik, 'error', float('nan')):.4f})"
        )
    q_obs = np.asarray(ik.q[:6], dtype=np.float64)
    waypoints.append([float(v) for v in q_obs])
    deduped = dedupe_poses([q0.tolist()] + waypoints)
    return [np.asarray(w, dtype=np.float64) for w in deduped[1:]]


def plan_axis_sweep_events(
    q_base: Any,
    axis_idx: int,
    amplitude_rad: float,
    robot_model: Any = None,
    *,
    tcp_frame: str = "gripper_end",
    z_floor_m: float = JOINT_OFFSET_Z_FLOOR_M,
    margin_rad: float = JOINT_OFFSET_MARGIN_RAD,
) -> list[dict[str, Any]]:
    """生成单轴「正向去 + 反向回」停位事件序列（纯函数，可离线测试）。

    停位 fractions = [-1,-0.5,0,+0.5,+1]·A：
      leg1 base→-A（dir=-1 捕获 -A），
      leg2 -A→+A 单调递增（dir=+1 捕获 -0.5,0,+0.5,+A），
      leg3 +A→-A 单调递减（dir=-1 捕获 +0.5,0,-0.5,-A），
      leg4 -A→base（不捕获）。
    每个事件含 q6/axis/dir/capture/safe/reason；safe=False 的事件
    由执行层跳过（不进入该构型）。
    """
    q_base = np.asarray(q_base, dtype=np.float64).reshape(-1)
    if q_base.size != 6:
        raise ValueError(f"q_base must have 6 joints, got {q_base.size}")
    A = float(amplitude_rad)
    seq = [
        (-1.0, -1), (-0.5, +1), (0.0, +1), (0.5, +1), (1.0, +1),
        (0.5, -1), (0.0, -1), (-0.5, -1), (-1.0, -1), (0.0, 0),
    ]
    events: list[dict[str, Any]] = []
    prev = q_base.copy()
    for frac, d in seq:
        q = q_base.copy()
        q[int(axis_idx)] = q_base[int(axis_idx)] + frac * A
        ok, reason = axis_sweep_pose_ok(
            robot_model, prev, q,
            tcp_frame=tcp_frame, z_floor_m=z_floor_m, margin_rad=margin_rad,
        )
        events.append({
            "q6": q,
            "axis": int(axis_idx) + 1,
            "dir": int(d),
            "capture": bool(d != 0),
            "safe": bool(ok),
            "reason": reason,
            "frac": float(frac),
        })
        if ok:
            prev = q
    return events


def _npz_to_sample_records(npz_path: Path) -> list[dict[str, Any]]:
    """samples.npz -> list[dict]（供 analyze/solve 的 list-of-dicts 输入）。

    K/D/obj_pts 是全局共享字段（每条记录都带一份引用）；其余字段按
    样本索引取值；axis_tag 缺省记 'merged'。
    """
    npz_path = Path(npz_path)
    data = np.load(str(npz_path), allow_pickle=False)
    files = set(getattr(data, "files", []) or [])
    n = int(np.asarray(data["T_m2c"]).reshape(-1, 4, 4).shape[0])
    tags = data["axis_tag"] if "axis_tag" in files else None
    sdirs = data["sweep_dir"] if "sweep_dir" in files else None
    shared = {k: np.asarray(data[k]) for k in ("K", "D", "obj_pts") if k in files}
    per_keys = ("T_g2b", "corners_px", "q6", "dq_deg", "pose_idx", "wall_ts")
    plane_keys = ("plane_n_cam", "plane_d_cam", "plane_res_mm", "plane_n_inliers")
    recs: list[dict[str, Any]] = []
    for i in range(n):
        tag = "merged"
        if tags is not None:
            try:
                tag = str(np.asarray(tags[i])).strip() or "merged"
            except Exception:
                tag = "merged"
        sd = 0
        if sdirs is not None:
            try:
                sd = int(np.asarray(sdirs[i]))
            except Exception:
                sd = 0
        rec: dict[str, Any] = {
            "T_m2c": np.asarray(data["T_m2c"][i], dtype=np.float64),
            "axis_tag": tag,
            "sweep_dir": sd,
        }
        rec.update(shared)
        for key in per_keys + plane_keys:
            if key not in files:
                continue
            arr = np.asarray(data[key])
            if arr.ndim >= 1 and arr.shape[0] == n:
                rec[key] = arr[i]
            else:
                rec[key] = arr
        recs.append(rec)
    return recs


def save_joint_offset_npz(
    samples: list[dict[str, Any]],
    path: Path,
    cam_K: np.ndarray,
    cam_D: np.ndarray,
) -> None:
    """把 --joint-offset-calib 采集的样本（含 axis_tag/sweep_dir/plane_*）
    存成与标准 samples.npz 兼容、并附加联合体检字段的 npz。"""
    path = Path(path)
    n = len(samples)
    if n == 0:
        return

    def _col(key: str, fill: Any) -> np.ndarray:
        vals = [s.get(key) for s in samples]
        if all(v is None for v in vals):
            return np.full((n,) + np.shape(fill), np.nan, dtype=np.float64)
        out = np.full((n,) + np.shape(fill), np.nan, dtype=np.float64)
        for i, v in enumerate(vals):
            if v is not None:
                out[i] = np.asarray(v, dtype=np.float64)
        return out

    np.savez_compressed(
        str(path),
        T_g2b=np.stack([np.asarray(s["T_g2b"], dtype=np.float64) for s in samples]),
        T_m2c=np.stack([np.asarray(s["T_m2c"], dtype=np.float64) for s in samples]),
        corners_px=np.stack([np.asarray(s["corners_px"], dtype=np.float64) for s in samples]),
        obj_pts=np.asarray(samples[0]["obj_pts"], dtype=np.float64),
        q6=np.stack([np.asarray(s["q6"], dtype=np.float64) for s in samples]),
        dq_deg=np.array([float(s.get("dq_deg", 0.0)) for s in samples], dtype=np.float64),
        pose_idx=np.array([int(s.get("pose_idx", -1)) for s in samples], dtype=np.int32),
        wall_ts=np.array([float(s.get("wall_ts", 0.0)) for s in samples], dtype=np.float64),
        axis_tag=np.array([str(s.get("axis_tag") or "base") for s in samples]),
        sweep_dir=np.array([int(s.get("sweep_dir", 0) or 0) for s in samples], dtype=np.int8),
        plane_n_cam=_col("plane_n_cam", [np.nan, np.nan, np.nan]),
        plane_d_cam=_col("plane_d_cam", np.nan),
        plane_res_mm=_col("plane_res_mm", np.nan),
        plane_n_inliers=_col("plane_n_inliers", np.nan),
        K=np.asarray(cam_K, dtype=np.float64),
        D=np.asarray(cam_D, dtype=np.float64),
    )


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def print_joint_offset_diagnostics(backlash: dict[str, Any], solve: dict[str, Any]) -> None:
    """中文打印单轴背隙体检 + 零偏求解结论。"""
    print("\n================ 关节零偏联合体检报告 ================")
    axes = backlash.get("axes") or {}
    if axes:
        print("【单轴正反往返体检】")
        for name in sorted(axes, key=lambda s: int(s[1:]) if s[1:].isdigit() else 99):
            a = axes[name]
            bm = a.get("backlash_deg_median")
            bmx = a.get("backlash_deg_max")
            bm_s = f"{bm:+.2f}°(max {bmx:+.2f}°)" if bm is not None else "n/a"
            pn_ = a.get("plane_normal_deg_median")
            po_ = a.get("plane_offset_mm_median")
            pn_s = f"{pn_:.2f}°" if pn_ is not None else "n/a"
            po_s = f"{po_:.1f}mm" if po_ is not None else "n/a"
            print(
                f"  {name}: 停位对={a.get('n_pairs', 0)}  "
                f"滞回 rot={a.get('hysteresis_rot_deg_median') or 0:.3f}° "
                f"trans={a.get('hysteresis_trans_mm_median') or 0:.2f}mm  "
                f"等效背隙={bm_s}  平面Δn={pn_s} Δd={po_s}"
            )
    else:
        print("【单轴正反往返体检】无 axis_tag 样本，跳过")

    print("【零偏+手眼联合求解】")
    costs = solve.get("holdout_cost") or {}
    if costs:
        line = "  holdout cost: " + "  ".join(f"{k}={v:.4g}" for k, v in costs.items())
        print(line)
    rec = solve.get("recommended")
    qoff = solve.get("q_offset_deg") or [0.0] * 6
    qstd = solve.get("q_offset_std_deg") or [0.0] * 6
    print(f"  推荐模型: {rec}   n={solve.get('n_samples')} (plane={solve.get('n_plane_samples')})")
    print("  q_offset_deg = [" + ", ".join(f"{v:+.3f}" for v in qoff) + "]")
    print("  q_offset_std = [" + ", ".join(f"{v:.3f}" for v in qstd) + "]")
    T = np.asarray(solve.get("T_hand_eye"), dtype=np.float64)
    if T.size == 16:
        t = T[:3, 3]
        print(f"  T_hand_eye t = [{t[0]:+.4f}, {t[1]:+.4f}, {t[2]:+.4f}] m   rms_px={solve.get('rms_px')}")
    ps = solve.get("plane_spread_mm")
    pt = solve.get("plane_tilt_spread_deg")
    if ps is not None or pt is not None:
        print(f"  桌面平面一致性: spread={ps if ps is not None else float('nan'):.2f}mm "
              f"tilt={pt if pt is not None else float('nan'):.3f}°")
    if solve.get("accepted"):
        print("  [PASS] 验收通过（候选结果仅供审阅，未覆写生产外参）")
    else:
        print(f"  [FAIL] 验收未通过: {'; '.join(solve.get('reject_reasons') or ['unknown'])}")
    print("========================================================\n")


def run_joint_offset_analysis(
    samples: list[dict[str, Any]],
    *,
    robot_model: Any,
    T_hand_eye0: Optional[np.ndarray] = None,
    out_dir: Path,
    merge_samples: Optional[Any] = None,
    iters: int = 25,
    min_samples: int = 8,
    cam_K: Optional[np.ndarray] = None,
    cam_D: Optional[np.ndarray] = None,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """对采集样本跑 analyze_single_axis_backlash + solve_joint_offset_and_hand_eye，
    打印中文诊断并把候选结果写入会话目录（joint_offset_candidate.json /
    hand_eye_joint_offset.npz）。返回 (backlash_report, solve_report, accepted)。"""
    from utils.handeye_verify import (
        analyze_single_axis_backlash,
        solve_joint_offset_and_hand_eye,
    )

    out_dir = Path(out_dir)
    recs = [dict(s) for s in samples]
    # K/D/obj_pts 是全局量：live 样本只带 obj_pts，这里统一补齐，
    # 保证像素重投影残差通道可用（缺 K/D 会退化为纯平面残差）。
    first_obj = next((r.get("obj_pts") for r in recs if r.get("obj_pts") is not None), None)
    for r in recs:
        if cam_K is not None:
            r.setdefault("K", cam_K)
        if cam_D is not None:
            r.setdefault("D", cam_D)
        if first_obj is not None:
            r.setdefault("obj_pts", first_obj)
        r.setdefault("board_id", "session_0")
    if merge_samples:
        mp = Path(merge_samples)
        mpz = mp / "samples.npz" if mp.is_dir() else mp
        old = _npz_to_sample_records(mpz)
        merge_bid = "session_0"
        if T_hand_eye0 is not None:
            try:
                from utils.handeye_verify import _so3_angle_deg, per_sample_marker_errors

                def _board_medoid(items: list[dict[str, Any]]) -> np.ndarray:
                    tgs = []
                    for it in items:
                        if it.get("T_g2b") is not None:
                            tgs.append(np.asarray(it["T_g2b"], dtype=np.float64))
                        else:
                            T = robot_model.placement(np.asarray(it["q6"], dtype=np.float64), "gripper_end")
                            H = getattr(T, "homogeneous", None)
                            tgs.append(np.asarray(H if H is not None else T, dtype=np.float64))
                    tms = [np.asarray(it["T_m2c"], dtype=np.float64) for it in items]
                    return np.asarray(per_sample_marker_errors(tgs, tms, T_hand_eye0)[2], dtype=np.float64)

                B_main = _board_medoid(recs)
                B_old = _board_medoid(old)
                d_tr_m = float(np.linalg.norm(B_main[:3, 3] - B_old[:3, 3]))
                d_rot_deg = float(_so3_angle_deg(B_main[:3, :3], B_old[:3, :3]))
                if d_tr_m > 0.015 or d_rot_deg > 3.0:
                    merge_bid = "merged_1"
                    print(
                        f"[JointOffset] 检测到合并样本靶纸位姿偏移 "
                        f"(Δt={d_tr_m*1000:.1f}mm, Δr={d_rot_deg:.2f}°)，自动启用双靶纸联合求解 B_0 / B_1"
                    )
            except Exception:
                merge_bid = "merged_1"
        else:
            merge_bid = "merged_1"
        for r in old:
            r["axis_tag"] = "merged"
            r["sweep_dir"] = 0
            r["board_id"] = merge_bid
        recs.extend(old)
        print(f"[JointOffset] 合并既有样本 {len(old)} 条 (board_id={merge_bid}) <- {mpz}")

    backlash = analyze_single_axis_backlash(
        recs, robot_model=robot_model, T_hand_eye=T_hand_eye0,
    )
    solve = solve_joint_offset_and_hand_eye(
        recs, robot_model,
        T_hand_eye0=T_hand_eye0,
        iters=int(iters),
        min_samples=int(min_samples),
    )
    print_joint_offset_diagnostics(backlash, solve)

    try:
        cand = {"backlash": _jsonable(backlash), "solve": _jsonable(solve)}
        (out_dir / "joint_offset_candidate.json").write_text(
            json.dumps(cand, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if solve.get("T_hand_eye") is not None:
            np.savez_compressed(
                str(out_dir / "hand_eye_joint_offset.npz"),
                T_result=np.asarray(solve["T_hand_eye"], dtype=np.float64),
                T_board2base=np.asarray(solve.get("T_board2base") or np.eye(4), dtype=np.float64),
                q_offset_deg=np.asarray(solve.get("q_offset_deg") or [0.0] * 6, dtype=np.float64),
                q_offset_std_deg=np.asarray(solve.get("q_offset_std_deg") or [0.0] * 6, dtype=np.float64),
                mode="joint_offset_candidate",
                recommended=str(solve.get("recommended") or ""),
                accepted=bool(solve.get("accepted")),
                rms_px=float(solve.get("rms_px") or float("nan")),
                n_samples=int(solve.get("n_samples") or 0),
                created=time.strftime("%Y-%m-%dT%H:%M:%S"),
            )
        print(f"[JointOffset] 候选结果已保存到 {out_dir}（未覆写生产 hand_eye.npz）")
    except Exception as exc:
        print(f"[JointOffset][WARN] 候选结果保存失败: {exc}")

    return backlash, solve, bool(solve.get("accepted"))


def reprocess_joint_offset_samples(
    samples_dir: Any,
    *,
    merge_samples: Optional[Any] = None,
    root: Optional[Any] = None,
    cam_type: Optional[str] = None,
    robot_model: Any = None,
    T_hand_eye0: Optional[np.ndarray] = None,
    iters: int = 25,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """离线重算入口：读取已有采样目录的 samples.npz，跑联合体检+求解。"""
    from utils.rs_kinematics.model import RobotModel

    sdir = Path(samples_dir)
    npz_path = sdir / "samples.npz" if sdir.is_dir() else Path(samples_dir)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing samples.npz in {sdir}")
    recs = _npz_to_sample_records(npz_path)
    rm = robot_model if robot_model is not None else RobotModel()
    T_he0 = T_hand_eye0
    if T_he0 is None and root is not None and cam_type:
        try:
            from utils.camera_utils import load_hand_eye
            T_he0, _mode = load_hand_eye(Path(root), str(cam_type))
        except Exception:
            T_he0 = None
    return run_joint_offset_analysis(
        recs,
        robot_model=rm,
        T_hand_eye0=T_he0,
        out_dir=sdir if sdir.is_dir() else npz_path.parent,
        merge_samples=merge_samples,
        iters=int(iters),
    )


# Wider pose set for hand-eye RE-calibration (phase-2 H1): the narrow legacy
# span (pitch 0.5-0.9, roll +/-0.4, yaw +/-0.6) left the rotation solution
# under-constrained -- measured table planes come out 2.4-3.2 deg tilted.
# This set widens pitch (0.30-1.10, incl. near-vertical), roll (+/-0.55) and
# yaw (+/-0.75). Use with --poses wide; keep --poses legacy for comparison.
CALIB_POSES_WIDE_XYZ = [
    (0.28, 0.00, 0.30, 0.00, 0.30, 0.00),
    (0.28, 0.00, 0.30, 0.00, 0.45, 0.00),
    (0.28, 0.00, 0.30, 0.00, 0.60, 0.00),
    (0.28, 0.00, 0.30, 0.00, 0.90, 0.00),
    (0.28, 0.00, 0.30, 0.00, 1.10, 0.00),
    (0.28, -0.18, 0.30, 0.00, 0.45, 0.00),
    (0.28, 0.18, 0.30, 0.00, 0.45, 0.00),
    (0.24, -0.20, 0.34, 0.00, 0.55, 0.00),
    (0.24, 0.20, 0.34, 0.00, 0.55, 0.00),
    (0.34, -0.12, 0.26, 0.00, 0.50, 0.00),
    (0.34, 0.12, 0.26, 0.00, 0.50, 0.00),
    (0.28, 0.00, 0.30, -0.55, 0.55, 0.00),
    (0.28, 0.00, 0.30, 0.55, 0.55, 0.00),
    (0.28, 0.00, 0.30, 0.00, 0.55, -0.75),
    (0.28, 0.00, 0.30, 0.00, 0.55, 0.75),
    (0.28, -0.10, 0.30, -0.40, 0.50, -0.40),
    (0.28, 0.10, 0.30, 0.40, 0.50, 0.40),
    (0.30, -0.14, 0.28, -0.30, 0.65, -0.30),
    (0.30, 0.14, 0.28, 0.30, 0.65, 0.30),
    (0.26, -0.06, 0.36, -0.20, 0.40, -0.20),
    (0.26, 0.06, 0.36, 0.20, 0.40, 0.20),
    (0.32, -0.16, 0.30, -0.35, 0.75, -0.45),
    (0.32, 0.16, 0.30, 0.35, 0.75, 0.45),
    (0.22, -0.12, 0.32, -0.25, 0.60, -0.25),
    (0.22, 0.12, 0.32, 0.25, 0.60, 0.25),
    (0.30, 0.00, 0.24, 0.00, 0.85, -0.55),
    (0.30, 0.00, 0.24, 0.00, 0.85, 0.55),
    (0.36, -0.10, 0.30, 0.00, 0.45, -0.35),
    (0.36, 0.10, 0.30, 0.00, 0.45, 0.35),
    (0.24, -0.16, 0.30, -0.45, 0.55, -0.35),
    (0.24, 0.16, 0.30, 0.45, 0.55, 0.35),
    (0.30, -0.08, 0.34, -0.15, 0.95, -0.50),
    (0.30, 0.08, 0.34, 0.15, 0.95, 0.50),
]

AUTO_MOVE_DURATION_S = 3.0
AUTO_SETTLE_EXTRA_S = 0.6
AUTO_MARKER_TIMEOUT_S = 2.5
AUTO_MARKER_STABLE_FRAMES = 4
MIN_CALIB_SAMPLES = 5


def make_input_thread(line_queue: queue.Queue) -> threading.Thread:
    def _loop():
        while True:
            try:
                line_queue.put(input())
            except EOFError:
                line_queue.put(None)
                break
            except KeyboardInterrupt:
                line_queue.put(None)
                break
    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t


# ==========================================
# Gravity compensation controller for manual mode.
# ==========================================
class GravityCompController:
    """MIT mode with end-effector velocity locking for hand-guided poses.

    Reference: reBotArm_control_py/example/10_gravity_compensation_lock.py
    """
    KP = 8.0
    KD = 1.5
    V_THRESH  = 0.04   # End-effector linear velocity threshold (m/s)
    W_THRESH  = 0.08   # End-effector angular velocity threshold (rad/s)

    def __init__(self, arm: RebotArm) -> None:
        from reBotArm_control_py.dynamics import compute_generalized_gravity
        from reBotArm_control_py.kinematics import (
            load_robot_model, get_end_effector_frame_id,
        )
        from reBotArm_control_py.kinematics.robot_model import pad_q_for_model
        import pinocchio as pin

        self._compute_gravity = compute_generalized_gravity
        self._pad_q_for_model = pad_q_for_model
        self._pin = pin

        self._arm = arm
        if not self._arm.has_gripper:
            raise ValueError(
                "Hardware config is missing groups.gripper. "
                "Enable the gripper group in the selected hardware YAML under "
                "reBotArm_control_py/config."
            )
        self._model = load_robot_model()
        self._data  = self._model.createData()
        self._ee_id = get_end_effector_frame_id(self._model)

        self._n = None          # Joint count, set after connect.
        self._q_target = None
        self._integral = None
        self._gc_running = threading.Event()
        self._io_lock = threading.RLock()

    def start(self) -> None:
        """Connect, enable, set MIT mode, and start gravity compensation."""
        self._arm.connect()
        print("[GravityComp] Connected")

        self._arm.arm.mode_mit(
            kp=np.full(self._arm.arm.num_joints, self.KP),
            kd=np.full(self._arm.arm.num_joints, self.KD),
        )
        self._arm.gripper.mode_mit()
        self._arm.enable_all()
        print("[GravityComp] Enabled")

        n = self._arm.arm.num_joints
        self._n = n
        self._wait_state_valid()
        with self._io_lock:
            q0 = self._arm.get_state()[0][:n]
        self._q_target = q0.copy()
        self._integral = np.zeros(n)

        print(f"[GravityComp] MIT mode, kp={self.KP} kd={self.KD}. Move the arm by hand.")

        self._gc_running.set()
        self._arm.start_control_loop(self._worker, rate=self._arm.rate)

    def _wait_state_valid(self, timeout: float = 2.0) -> None:
        """Wait until all motor feedback is available."""
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            with self._io_lock:
                self._arm.get_state()
                ok = all(
                    m.get_state() is not None
                    for m in self._arm._motor_map.values()
                )
            if ok:
                return
            time.sleep(0.02)
        raise RuntimeError("[GravityComp] Arm feedback is not ready")

    def safe_home(self) -> None:
        """Stop gravity compensation, home with an SDK controller, then disconnect."""
        self._gc_running.clear()
        try:
            print("[GravityComp] Homing...")
            self._arm.stop_control_loop()
            with self._io_lock:
                q_now = self._arm.get_state()[0][: self._n]
                g_now = self._arm.gripper.get_positions()

            ctrl = RebotArmEndPose(
                self._arm,
                arm_control_mode="mit",
                use_gravity_ff=True,
            )
            ctrl.set_gripper_target(float(g_now[0]) if g_now.size else 0.0)
            ctrl._q_target[:] = q_now
            ctrl.start()
            ctrl.safe_home()
            self._arm.stop_control_loop()
        except Exception as e:
            print(f"[GravityComp] Homing failed: {e}")
        try:
            self._arm.disconnect()
        except Exception:
            pass
        print("[GravityComp] Disconnected")

    def _worker(self, r, dt: float) -> None:
        if not self._gc_running.is_set():
            return

        pin = self._pin
        model, data, ee_id = self._model, self._data, self._ee_id
        n = self._n
        KP, KD = self.KP, self.KD

        try:
            with self._io_lock:
                q_all, qd_all, _ = r.get_state()
            q = q_all[:n]
            qd = qd_all[:n]
            q_model = self._pad_q_for_model(model, q, n)
            tau_g = self._compute_gravity(model=model, q=q_model)[:n]

            q_err = self._q_target - q
            self._integral += q_err
            np.clip(self._integral, -0.5, 0.5, out=self._integral)

            qd_model = np.zeros(model.nv)
            qd_model[: min(model.nv, n)] = qd[: min(model.nv, n)]
            pin.computeJointJacobians(model, data, q_model)
            pin.updateFramePlacements(model, data)
            J = pin.getFrameJacobian(model, data, ee_id, pin.ReferenceFrame.WORLD)
            v = J @ qd_model

            if (np.linalg.norm(v[:3]) > self.V_THRESH or
                    np.linalg.norm(v[3:]) > self.W_THRESH):
                self._q_target = q.copy()
                self._integral *= 0.9

            with self._io_lock:
                r.arm.send_mit(
                    pos=self._q_target,
                    vel=np.zeros(n),
                    kp=np.full(n, KP),
                    kd=np.full(n, KD),
                    tau=tau_g + self._integral,
                )
                r.gripper.send_mit(r.gripper.get_positions())
        except Exception:
            pass


# ==========================================
# Main flow.
# ==========================================
def main(argv: Optional[list[str]] = None) -> int:
    from scripts.calib.verify_handeye import (
        _measured_q,
        _print_estop_udp,
        _shutdown,
        explain_unreachable,
        rotate_poses_about_base,
        select_moves,
    )
    from utils.estop import EStopAbort, check_active as _estop_check, install as _estop_install

    parser = argparse.ArgumentParser(description="Eye-in-hand calibration data collection")
    parser.add_argument("--manual", action="store_true",
                        help="manual mode: gravity compensation; move the arm by hand and press Enter to capture")
    parser.add_argument("--poses", choices=("legacy", "wide"), default="legacy",
                        help="auto-mode pose set: 'wide' spans pitch 0.30-1.10 / roll +-0.55 / yaw +-0.75 "
                             "for rotation-sensitive hand-eye re-calibration (H1)")
    parser.add_argument("--azimuth-deg", type=float, default=AZIMUTH_DEG_DEFAULT,
                        help="rotate the preset poses about base z (degrees). "
                             "Default 0 keeps every pose value unchanged.")
    parser.add_argument("--max-rot-res-deg", type=float, default=2.0,
                        help="residual gate: max allowed mean marker rotation error (deg, default 2.0)")
    parser.add_argument("--max-tr-res-mm", type=float, default=10.0,
                        help="residual gate: max allowed mean marker translation error (mm, default 10.0)")
    parser.add_argument("--force-save", action="store_true",
                        help="overwrite hand_eye.npz even if the residual gate rejects the solve")
    parser.add_argument("--no-save", action="store_true",
                        help="only write samples/summary into session Log dir; never touch production hand_eye.npz")
    parser.add_argument("--reprocess", default=None, metavar="DIR",
                        help="offline re-solve from an existing Log/handeye*/<stamp> directory with samples.npz")
    parser.add_argument("--apply", action="store_true",
                        help="with --reprocess: apply passing solve to config/calibration/.../hand_eye.npz")
    parser.add_argument("--joint-offset-calib", action="store_true",
                        help="单轴解耦+正反往返+Depth 桌面联合体检模式（默认关；"
                             "不覆写生产 hand_eye.npz，结果只存会话目录）")
    parser.add_argument("--merge-samples", default=None, metavar="NPZ_OR_DIR",
                        help="联合既有 samples.npz（如 Log/handeye_fallback/<stamp>）进入关节零偏求解")
    parser.add_argument("--reprocess-joint-offset", default=None, metavar="DIR",
                        help="离线重算：对已有采样目录跑 analyze+solve（不动电机）")
    parser.add_argument("--axis-span-deg", default="20,10,10,10",
                        help="J1..J4 单轴扫描半幅 deg，逗号分隔（默认 20,10,10,10）")
    parser.add_argument("--sdk-distortion", action="store_true",
                        help="20261130-02 T3：启用 Orbbec SDK 8 参出厂畸变（默认关；"
                             "仅 Stage A 重标手眼时开启，与现役 D=0 外参配套切换）")
    args = parser.parse_args(argv)

    jo_mode = bool(args.joint_offset_calib)
    if args.reprocess and args.reprocess_joint_offset:
        parser.error("--reprocess and --reprocess-joint-offset are mutually exclusive")
    if jo_mode and (args.manual or args.reprocess or args.reprocess_joint_offset):
        parser.error("--joint-offset-calib cannot combine with --manual/--reprocess/--reprocess-joint-offset")
    if args.merge_samples and not (jo_mode or args.reprocess_joint_offset):
        parser.error("--merge-samples requires --joint-offset-calib or --reprocess-joint-offset")

    root = Path(__file__).resolve().parent.parent
    cfg  = load_config(root / "config" / "default.yaml")

    cam_type   = cfg["camera"]["type"]
    calib_dir  = root / "config" / "calibration" / cam_type
    aruco_cfg  = cfg["calibration"]["aruco"]
    he_method  = cfg["calibration"].get("hand_eye_method", "TSAI")
    save_path  = calib_dir / "hand_eye.npz"

    if args.reprocess:
        rdir = Path(args.reprocess)
        if not rdir.is_absolute():
            rdir = root / rdir
        summary, saved = reprocess_handeye_samples(
            rdir,
            save_path=save_path,
            apply=bool(args.apply),
            max_rot_res_deg=float(args.max_rot_res_deg),
            max_tr_res_mm=float(args.max_tr_res_mm),
            force_save=bool(args.force_save),
        )
        print(f"[Reprocess] accepted={summary['accepted']} saved={saved} summary={rdir / 'reprocessed_summary.json'}")
        return 0 if summary["accepted"] or args.force_save else 2

    if args.reprocess_joint_offset:
        rdir = Path(args.reprocess_joint_offset)
        if not rdir.is_absolute():
            rdir = root / rdir
        merge = args.merge_samples
        if merge and not Path(str(merge)).is_absolute():
            merge = str(root / str(merge))
        try:
            _backlash, rep, ok = reprocess_joint_offset_samples(
                rdir,
                merge_samples=merge,
                root=root,
                cam_type=cam_type,
            )
        except Exception as exc:
            print(f"[JointOffset][Error] 离线重算失败: {exc}")
            return 2
        print(f"[JointOffset] accepted={rep.get('accepted')} recommended={rep.get('recommended')} -> {rdir}")
        return 0 if ok else 2

    calib_poses = CALIB_POSES_XYZ if args.poses == "legacy" else CALIB_POSES_WIDE_XYZ
    calib_poses = rotate_poses_about_base(calib_poses, math.radians(args.azimuth_deg))

    # Camera.
    cam = make_camera(cfg)
    if args.sdk_distortion and hasattr(cam, "set_sdk_distortion"):
        cam.set_sdk_distortion(True)
    cam.setup_aruco(
        marker_length_m=aruco_cfg["marker_length_m"],
        dict_id=aruco_cfg.get("dict_id", 0),
        target_marker_id=aruco_cfg.get("target_marker_id"),
    )
    subpix_ok = enable_aruco_subpix(cam)

    # Calibrator.
    calibrator = HandEyeCalibrator(CalibMode.EYE_IN_HAND, method=he_method)

    # Robot.
    if jo_mode:
        mode_str = "joint-offset calib (single-axis sweep + depth plane)"
    else:
        mode_str = "manual (gravity compensation)" if args.manual else f"auto ({len(calib_poses)} {args.poses} preset poses)"
    gc_ctrl: GravityCompController | None = None
    rebotarm: RebotArm | None = None
    controller: RebotArmEndPose | None = None
    grasp_driver: GraspDriver | None = None
    auto = {
        "enabled": not args.manual,
        "idx": 0,
        "pose_idx": None,
        "phase": "idle",
        "settle_until": 0.0,
        "timeout_at": 0.0,
        "stable_frames": 0,
        "status": "waiting to start",
        "finished": False,
    }
    result_saved = False

    print(f"\n=== Eye-in-Hand Calibration ===")
    print(f"Camera config key: {cam_type}  |  Mode: {mode_str}  |  Solver: {he_method} (+multi/outlier/GN)")
    print(f"ArUco size: {aruco_cfg['marker_length_m']*100:.0f}cm  |  Subpix: {'ON' if subpix_ok else 'OFF'}  |  Output: {save_path}")
    print()

    # Open the camera first so the arm is not enabled if camera setup fails.
    try:
        cam.open()
        print("Warming up camera...", end="", flush=True)
        cam.warm_up(20)
        cam_K = np.asarray(cam.K, dtype=np.float64).copy()
        cam_D = np.asarray(cam.D, dtype=np.float64).copy()
        print(" ready\n")
        device_name = getattr(cam, "device_name", None)
        if isinstance(device_name, str) and device_name:
            print(f"[Camera] SDK device: {device_name}")
        print(f"[Camera] Distortion source: {getattr(cam, '_distortion_source', 'unknown')} "
              f"(D shape={np.asarray(cam_D).shape})")
    except Exception as e:
        try:
            cam.close()
        except Exception:
            pass
        print(f"[Camera] Initialization failed: {e}")
        sys.exit(1)

    robot_cfg = cfg.get("robot", {})
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = root / "Log" / "handeye" / stamp
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Log/handeye NTFS MFT record corrupt (EINVAL, 2026-11-29); fall back
        # to a sibling dir until chkdsk repairs the volume.
        out_dir = root / "Log" / "handeye_fallback" / stamp
        out_dir.mkdir(parents=True, exist_ok=True)
    try:
        rebotarm = RebotArm()
        if args.manual:
            controller = RebotArmEndPose(rebotarm, arm_control_mode="mit", use_gravity_ff=True)
            grasp_driver = GraspDriver(
                rebotarm,
                controller,
                gripper_config=robot_cfg.get("gripper"),
                repo_root=robot_cfg.get("repo_root"),
            )
            gc_ctrl = GravityCompController(rebotarm)
            gc_ctrl.start()
            print("[Robot] Manual mode ready. Move the arm by hand, then press Enter to capture.")
        else:
            selected = selected_arm_config(robot_cfg.get("repo_root"))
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
    except Exception as e:
        try:
            cam.close()
        except Exception:
            pass
        print(f"[Robot] Connection failed: {e}")
        return 1

    if not args.manual:
        _, hk = _estop_install(cfg.get("estop"), controller, grasp_driver, root)
        _print_estop_udp(hk)
        if jo_mode:
            print(
                f"[Robot] Joint-offset calib ready, control mode: {selected.controller_mode}. "
                "将绕当前位姿对 J1..J4 做单轴解耦+正反往返扫动并逐停位记录 Depth 桌面平面；"
                "结果只写会话目录，绝不覆写生产 hand_eye.npz。"
            )
        else:
            if hasattr(controller, "_model"):
                kept = select_moves(
                    calib_poses,
                    make_controller_ik_check(controller),
                    _measured_q(controller),
                    lambda _i, p, q: explain_unreachable(controller, p, q),
                    tag="[Auto]",
                )
                if kept is None:
                    _shutdown(grasp_driver, controller, rebotarm, cfg, out_dir)
                    cam.close()
                    cv2.destroyAllWindows()
                    return 0
                calib_poses = [pose for _, pose in kept]
            az_note = ""
            if float(args.azimuth_deg) != 0.0:
                az_note = f" Rotated {float(args.azimuth_deg):+.1f} deg about base z."
            print(
                f"[Robot] Auto mode ready, control mode: {selected.controller_mode}. "
                f"{len(calib_poses)} {args.poses} preset poses will be traversed.{az_note}"
            )

    if args.manual:
        print("[Controls] Enter=capture  c/q=finish and solve  pos=print current TCP pose")
    else:
        print("[Controls] Auto traversal and capture  c/q=stop and solve  pos=print current TCP pose")
    print()

    latest_pose = None
    latest_bgr: Optional[np.ndarray] = None
    latest_depth: Optional[np.ndarray] = None
    recorded_samples: list[dict[str, Any]] = []
    rgb_depth_checks: list[dict[str, Any]] = []
    line_queue: queue.Queue | None = None
    if sys.stdin.isatty():
        line_queue = queue.Queue()
        make_input_thread(line_queue)
    else:
        print("[Hint] Non-interactive terminal detected; terminal commands are disabled")

    def _print_fk() -> None:
        try:
            T = grasp_driver.get_tcp_pose()
            t = T[:3, 3]
            R = T[:3, :3]
            _r, _p, _y = rotation_matrix_to_euler_zyx(R)
            print(f"  FK: x={t[0]:+.3f} y={t[1]:+.3f} z={t[2]:+.3f} m"
                  f"  rpy=[{_r:+.2f} {_p:+.2f} {_y:+.2f}] rad")
        except Exception as e:
            print(f"  [Error] {e}")

    def capture_sample(
        cur,
        source: str,
        *,
        extra_fields: Optional[dict] = None,
        fit_depth_plane: bool = False,
        use_calibrator: bool = True,
        record_list: Optional[list] = None,
        pose_idx: Optional[int] = None,
    ) -> bool:
        target = recorded_samples if record_list is None else record_list
        if cur is None:
            print("  [Skip] Marker is not visible; adjust the pose and try again")
            return False

        # Drain queued frames so exposure/pose are guaranteed fresh and stationary.
        bgr_f, depth_f = latest_bgr, latest_depth
        q_before = _measured_q(controller) if (not args.manual and controller is not None) else None
        for _ in range(3):
            cam.get_frame()
        bgr_fresh, depth_fresh = _read_latest_frame(cam)
        q_after = _measured_q(controller) if (not args.manual and controller is not None) else None
        if bgr_fresh is not None:
            bgr_f, depth_f = bgr_fresh, depth_fresh
        if bgr_f is None:
            print("  [Skip] Camera returned empty frame")
            return False

        dq_deg = 0.0
        if q_before is not None and q_after is not None:
            dq_deg = float(np.degrees(np.max(np.abs(q_after - q_before))))
            if dq_deg > 0.10:
                print(f"  [Skip] 抓拍瞬间检测到关节抖动 dq={dq_deg:.2f}° > 0.10°，跳过该样本")
                return False

        det = detect_aruco_with_corners(getattr(cam, "_aruco", None), bgr_f, cam_K, cam_D)
        if det is None:
            print("  [Skip] Fresh frame lost marker detection; skipping")
            return False
        if int(det["n_markers_same_id"]) > 1:
            print(f"  [WARN] 画面中检测到 {det['n_markers_same_id']} 张同 ID ArUco 标记，跳过以防跳变！")
            return False

        T_m2c = det["T_marker2cam"]
        idx_s = len(target) + 1
        print(f"\n[Sample {idx_s}] {source}  (dq={dq_deg:.3f}°)")
        print(f"  ArUco: x={T_m2c[0,3]:.3f} y={T_m2c[1,3]:.3f} z={T_m2c[2,3]:.3f} m")
        try:
            T_g2b = grasp_driver.get_tcp_pose()
            t = T_g2b[:3, 3]
            print(f"  End effector (FK): x={t[0]:.4f} y={t[1]:.4f} z={t[2]:.4f} m")
            q6_val = (0.5 * (q_before + q_after)) if (q_before is not None and q_after is not None) else (
                _measured_q(controller) if controller is not None else np.zeros(6, dtype=np.float64)
            )
            if use_calibrator:
                calibrator.add_sample(T_g2b, T_m2c)
            sample = {
                "T_g2b": np.asarray(T_g2b, dtype=np.float64),
                "T_m2c": np.asarray(T_m2c, dtype=np.float64),
                "corners_px": np.asarray(det["corners_px"], dtype=np.float64),
                "obj_pts": np.asarray(det["obj_pts"], dtype=np.float64),
                "q6": np.asarray(q6_val, dtype=np.float64),
                "dq_deg": float(dq_deg),
                "pose_idx": int(pose_idx) if pose_idx is not None else (
                    int(auto["pose_idx"]) if auto.get("pose_idx") is not None else -1
                ),
                "wall_ts": float(time.time()),
            }
            if extra_fields:
                sample.update(extra_fields)
            if fit_depth_plane and depth_f is not None:
                plane = fit_depth_plane_cam(depth_f, cam_K)
                if plane is not None:
                    sample["plane_n_cam"] = np.asarray(plane["n_cam"], dtype=np.float64)
                    sample["plane_d_cam"] = float(plane["d_cam"])
                    sample["plane_res_mm"] = float(plane["res_mm"])
                    sample["plane_n_inliers"] = int(plane["n_inliers"])
                    print(f"  [DepthPlane] n_inliers={plane['n_inliers']} res={plane['res_mm']:.2f}mm")
            target.append(sample)
            try:
                cv2.imwrite(str(out_dir / f"sample_{idx_s:02d}.jpg"), bgr_f)
            except Exception:
                pass
            if len(rgb_depth_checks) < 5 and depth_f is not None:
                rvd = rgb_vs_depth_normal_angle_deg(T_m2c, depth_f, cam_K)
                if rvd is not None:
                    rvd["sample_idx"] = idx_s
                    rgb_depth_checks.append(rvd)
                    print(f"  [RGB-vs-Depth] normal angle={rvd['angle_deg']:.2f} deg, offset={rvd['plane_offset_mm']:.1f} mm")
            n_show = calibrator.n_samples if use_calibrator else len(target)
            print(f"  [OK] Recorded, total samples: {n_show}")
            return True
        except Exception as e:
            print(f"  [Error] Failed to read TCP pose: {e}")
            return False

    def joint_offset_session() -> int:
        """--joint-offset-calib：若在 90° 折叠位则先沿 rs_lift_path 抬起并转至
        前方手眼观察位，再对 J1..J4 做单轴解耦+正反往返扫动，每停位记录
        ArUco 角点 + Depth 桌面平面 + axis_tag/sweep_dir，结束后自动求解并
        把候选结果写入会话目录。"""
        from utils.arm_planner import _min_jerk
        from utils.ik_session import TrajectoryRunner
        from utils.rs_kinematics.model import RobotModel

        jo_samples: list[dict[str, Any]] = []
        aborted_ui = False

        def _save_jo_samples() -> None:
            if jo_samples:
                try:
                    save_joint_offset_npz(jo_samples, out_dir / "samples.npz", cam_K, cam_D)
                    print(f"[JointOffset] 采集样本已保存: {out_dir / 'samples.npz'} ({len(jo_samples)} 条)")
                except Exception as exc:
                    print(f"[JointOffset][WARN] samples.npz 保存失败: {exc}")

        def _pump_preview(bgr: Optional[np.ndarray], pose: Any, status_text: str) -> None:
            nonlocal aborted_ui
            if bgr is not None:
                vis = cam.draw_aruco(bgr)
                if pose is not None:
                    cv2.putText(vis, f"[ID={pose.id}] z={pose.T_marker2cam[2,3]:.3f}m  samples:{len(jo_samples)}",
                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 80), 1, cv2.LINE_AA)
                else:
                    cv2.putText(vis, f"No marker  samples:{len(jo_samples)}",
                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 220), 1, cv2.LINE_AA)
                cv2.putText(vis, status_text, (10, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 60), 1, cv2.LINE_AA)
                cv2.imshow(WIN, vis)
            if cv2.waitKey(30) & 0xFF in (ord("q"), ord("Q"), 27):
                aborted_ui = True

        def _wait_marker(timeout_s: float = AUTO_MARKER_TIMEOUT_S, status_text: str = ""):
            t_end = time.monotonic() + float(timeout_s)
            while time.monotonic() < t_end and not aborted_ui:
                _estop_check()
                bgr, _d = _read_latest_frame(cam)
                p = cam.detect_aruco(bgr) if bgr is not None else None
                _pump_preview(bgr, p, status_text or "Waiting ArUco...")
                if aborted_ui:
                    return None
                if p is not None:
                    return p
                time.sleep(0.03)
            return None

        try:
            rm = RobotModel()
            runner = TrajectoryRunner(
                controller, dt=0.01, n=6, stop_time_s=0.3,
                smooth_cfg=getattr(grasp_driver, "_smooth_cfg", None),
                fk=getattr(grasp_driver, "_fk_T", None),
            )

            # 解析 --axis-span-deg（J1..J4 半幅 deg）
            try:
                spans_deg = [float(v) for v in str(args.axis_span_deg).split(",")]
                if len(spans_deg) != 4:
                    raise ValueError("need 4 values")
            except Exception:
                print(f"[JointOffset][Error] --axis-span-deg 需要 4 个逗号分隔的角度，收到 {args.axis_span_deg!r}")
                return 0
            spans_rad = [math.radians(max(0.0, v)) for v in spans_deg]

            # 若当前在 90° 折叠位，先沿 rs_lift_path 原路抬起，再转至前方手眼观察位
            obs_pose = calib_poses[1] if (args.poses == "wide" and len(calib_poses) > 1) else calib_poses[0]
            q_start = _measured_q(controller)
            lift_path_file = root.parent.parent / "config" / "rs_lift_path.json"
            approach_wps = plan_joint_offset_approach(
                q_start, obs_pose, rm, lift_path_file=lift_path_file,
            )
            print(
                f"[JointOffset] 前往前方观察位 pos=({obs_pose[0]:.2f},{obs_pose[1]:.2f},{obs_pose[2]:.2f}) "
                f"pitch={obs_pose[4]:.2f}  航点数={len(approach_wps)}"
            )
            for wi, q_wp in enumerate(approach_wps):
                _estop_check()
                q_from = runner.q_cmd()
                dq_leg = float(np.max(np.abs(q_wp - q_from)))
                if dq_leg < 1e-4:
                    continue
                T_leg = max(0.5, 1.875 * dq_leg / JOINT_OFFSET_APPROACH_VEL_RAD)
                pts = _min_jerk(q_from, q_wp, T_leg, 0.01)
                res = runner.run(pts)
                bgr, _d = _read_latest_frame(cam)
                _pump_preview(bgr, None, f"Approach {wi+1}/{len(approach_wps)}...")
                if getattr(res, "status", "") != "done" or aborted_ui:
                    print(f"[JointOffset][WARN] 抬臂前往观察位中止 status={getattr(res,'status','?')}")
                    return 0
            time.sleep(0.6)

            q_base = _measured_q(controller)
            try:
                z_base = _fk_tcp_z(rm, q_base)
            except Exception:
                z_base = 0.30
            z_floor = max(JOINT_OFFSET_Z_FLOOR_M, z_base - 0.10)
            print(
                f"[JointOffset] 基准 q6={[round(math.degrees(v),2) for v in q_base]}  "
                f"tcp_z={z_base:.3f}m  z_floor={z_floor:.3f}m  半幅={[round(v,1) for v in spans_deg]}°"
            )

            # 基准位姿先采一条（axis_tag=base, dir=0）
            pose0 = _wait_marker(timeout_s=10.0, status_text="Base pose: looking for ArUco...")
            if pose0 is None:
                print("[JointOffset][Error] 前方观察位 10s 内看不到 ArUco，请确认靶标在镜头视野内")
                return 0
            capture_sample(
                pose0, "joint-offset base",
                extra_fields={"axis_tag": "base", "sweep_dir": 0},
                fit_depth_plane=True, use_calibrator=False,
                record_list=jo_samples, pose_idx=-1,
            )

            for j in JOINT_OFFSET_SWEEP_AXES:
                if aborted_ui:
                    break
                A = clamp_axis_amplitude(q_base, j, spans_rad[j], rm)
                if A < math.radians(1.5):
                    print(f"[JointOffset] J{j+1} 可用半幅不足 1.5°（限位/余量），跳过该轴")
                    continue
                events = plan_axis_sweep_events(
                    q_base, j, A, rm,
                    z_floor_m=z_floor, margin_rad=JOINT_OFFSET_MARGIN_RAD,
                )
                n_safe = sum(1 for e in events if e["safe"] and e["capture"])
                print(f"[JointOffset] J{j+1} 半幅={math.degrees(A):.1f}° 计划停位={n_safe} 个（正反往返）")
                for ev in events:
                    _estop_check()
                    if aborted_ui:
                        break
                    if not ev["safe"]:
                        print(f"  [JointOffset] 跳过不安全停位 frac={ev['frac']:+.2f} ({ev['reason']})")
                        continue
                    q_from = runner.q_cmd()
                    dq_leg = float(np.max(np.abs(ev["q6"] - q_from)))
                    T_leg = max(0.9, 1.875 * dq_leg / JOINT_OFFSET_LEG_VEL_RAD)
                    pts = _min_jerk(q_from, ev["q6"], T_leg, 0.01)
                    res = runner.run(pts)
                    if getattr(res, "status", "") != "done":
                        print(f"  [JointOffset][WARN] J{j+1} frac={ev['frac']:+.2f} 运动中止 status={getattr(res,'status','?')}，结束该轴")
                        break
                    time.sleep(0.4)
                    if not ev["capture"]:
                        bgr, _d = _read_latest_frame(cam)
                        _pump_preview(bgr, None, f"J{j+1} return base")
                        continue
                    pose = _wait_marker(
                        timeout_s=AUTO_MARKER_TIMEOUT_S,
                        status_text=f"J{j+1} frac={ev['frac']:+.2f} dir={ev['dir']:+d}",
                    )
                    if pose is None:
                        print(f"  [JointOffset] frac={ev['frac']:+.2f} dir={ev['dir']:+d} marker 超时，跳过该停位")
                        continue
                    capture_sample(
                        pose, f"J{j+1} sweep frac={ev['frac']:+.2f} dir={ev['dir']:+d}",
                        extra_fields={
                            "axis_tag": f"J{j+1}",
                            "sweep_dir": int(ev["dir"]),
                        },
                        fit_depth_plane=True, use_calibrator=False,
                        record_list=jo_samples, pose_idx=j,
                    )
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[JointOffset][Error] 扫动异常: {exc}")
        finally:
            _save_jo_samples()

        # 自动跑 analyze + solve（样本不足则只提示）
        if len(jo_samples) < max(MIN_CALIB_SAMPLES, 8):
            print(f"[JointOffset] 样本不足 ({len(jo_samples)})，跳过联合求解")
            return len(jo_samples)
        try:
            from utils.camera_utils import load_hand_eye
            cam_cfg_type = str((cfg.get("camera") or {}).get("type", cam_type))
            T_he0, _m = load_hand_eye(root, cam_cfg_type)
        except Exception:
            T_he0 = None
        merge = args.merge_samples
        if merge and not Path(str(merge)).is_absolute():
            merge = str(root / str(merge))
        run_joint_offset_analysis(
            jo_samples,
            robot_model=rm,
            T_hand_eye0=T_he0,
            out_dir=out_dir,
            merge_samples=merge,
            cam_K=cam_K,
            cam_D=cam_D,
        )
        return len(jo_samples)

    def compute_and_save(reason: str) -> bool:
        nonlocal result_saved
        print(f"\n[Finish] {reason}")
        if recorded_samples:
            try:
                # 20261130-02 T2: 同步写入深度平面字段（缺失填 NaN，与
                # save_joint_offset_npz 键名一致），供离线零偏体检复用。
                n_s = len(recorded_samples)

                def _pcol(key: str, shape: tuple) -> np.ndarray:
                    out = np.full((n_s,) + tuple(shape), np.nan, dtype=np.float64)
                    for i, s in enumerate(recorded_samples):
                        v = s.get(key)
                        if v is not None:
                            out[i] = np.asarray(v, dtype=np.float64)
                    return out

                np.savez_compressed(
                    str(out_dir / "samples.npz"),
                    T_g2b=np.stack([s["T_g2b"] for s in recorded_samples], axis=0),
                    T_m2c=np.stack([s["T_m2c"] for s in recorded_samples], axis=0),
                    corners_px=np.stack([s["corners_px"] for s in recorded_samples], axis=0),
                    obj_pts=recorded_samples[0]["obj_pts"],
                    q6=np.stack([s["q6"] for s in recorded_samples], axis=0),
                    dq_deg=np.array([s["dq_deg"] for s in recorded_samples], dtype=np.float64),
                    pose_idx=np.array([s["pose_idx"] for s in recorded_samples], dtype=np.int32),
                    wall_ts=np.array([s["wall_ts"] for s in recorded_samples], dtype=np.float64),
                    plane_n_cam=_pcol("plane_n_cam", (3,)),
                    plane_d_cam=_pcol("plane_d_cam", ()),
                    plane_res_mm=_pcol("plane_res_mm", ()),
                    plane_n_inliers=_pcol("plane_n_inliers", ()),
                    K=cam_K,
                    D=cam_D,
                )
                print(f"[Log] Raw samples + corners saved to {out_dir / 'samples.npz'}")
            except Exception as e:
                print(f"[Log][WARN] Failed to save samples.npz: {e}")

        min_req = max(MIN_CALIB_SAMPLES, 8)
        if len(recorded_samples) < min_req:
            print(f"[Result] Not enough samples ({len(recorded_samples)} < {min_req}); calibration was not solved")
            if save_path.exists():
                print("[Result] Existing hand_eye.npz was not updated")
            return False

        print(f"[Result] Solving with {len(recorded_samples)} samples...")
        try:
            _summary, saved = _solve_and_gate_samples(
                [s["T_g2b"] for s in recorded_samples],
                [s["T_m2c"] for s in recorded_samples],
                corners_list=[s["corners_px"] for s in recorded_samples],
                obj_pts=recorded_samples[0]["obj_pts"],
                K=cam_K,
                D=cam_D,
                out_dir=out_dir,
                save_path=save_path,
                apply_save=not bool(args.no_save),
                max_rot_res_deg=float(args.max_rot_res_deg),
                max_tr_res_mm=float(args.max_tr_res_mm),
                force_save=bool(args.force_save),
                rgb_depth_checks=rgb_depth_checks,
                q6_list=[s["q6"] for s in recorded_samples],
                plane_samples=recorded_samples,
            )
            result_saved = saved
            return saved
        except Exception as e:
            print(f"[Result] [Error] Solve failed: {e}")
            return False

    def start_next_auto_pose() -> bool:
        if not auto["enabled"] or controller is None:
            return False

        total = len(calib_poses)
        while auto["idx"] < total:
            idx = auto["idx"]
            x, y, z, roll, pitch, yaw = calib_poses[idx]
            print(f"\n[Auto] Pose {idx+1}/{total}: "
                  f"pos=({x:.2f},{y:.2f},{z:.2f}) rpy=({roll:.2f},{pitch:.2f},{yaw:.2f})")
            ok = controller.move_to_traj(x, y, z, roll=roll, pitch=pitch, yaw=yaw, duration=AUTO_MOVE_DURATION_S)
            if ok:
                now = time.monotonic()
                auto["pose_idx"] = idx
                auto["phase"] = "settling"
                auto["settle_until"] = now + AUTO_MOVE_DURATION_S + AUTO_SETTLE_EXTRA_S
                auto["timeout_at"] = auto["settle_until"] + AUTO_MARKER_TIMEOUT_S
                auto["stable_frames"] = 0
                auto["status"] = f"pose {idx+1}/{total} moving"
                return False

            print(f"[Auto] Pose {idx+1}/{total} has no IK solution, skipping")
            auto["idx"] += 1

        auto["phase"] = "done"
        auto["finished"] = True
        auto["status"] = "all poses completed"
        print("\n[Auto] All preset poses completed")
        return True

    def tick_auto(cur) -> bool:
        if not auto["enabled"] or auto["finished"]:
            return auto["finished"]

        if auto["phase"] == "idle":
            return start_next_auto_pose()

        pose_idx = auto["pose_idx"]
        total = len(calib_poses)
        now = time.monotonic()

        if auto["phase"] == "settling":
            remain = auto["settle_until"] - now
            if remain > 0.0:
                auto["stable_frames"] = 0
                auto["status"] = f"pose {pose_idx+1}/{total} moving/settling {remain:.1f}s"
                return False
            auto["phase"] = "searching"

        if cur is not None:
            auto["stable_frames"] += 1
            remain = max(0.0, auto["timeout_at"] - now)
            auto["status"] = (
                f"pose {pose_idx+1}/{total} marker stable "
                f"{auto['stable_frames']}/{AUTO_MARKER_STABLE_FRAMES}  remaining {remain:.1f}s"
            )
            if auto["stable_frames"] >= AUTO_MARKER_STABLE_FRAMES:
                capture_sample(cur, f"auto pose {pose_idx+1}/{total}", fit_depth_plane=True)
                auto["idx"] += 1
                auto["phase"] = "idle"
                auto["stable_frames"] = 0
                return start_next_auto_pose()
        else:
            auto["stable_frames"] = 0
            remain = max(0.0, auto["timeout_at"] - now)
            auto["status"] = f"pose {pose_idx+1}/{total} waiting for ArUco {remain:.1f}s"

        if now >= auto["timeout_at"]:
            print(f"[Auto] Pose {pose_idx+1}/{total} timed out without ArUco, skipping")
            auto["idx"] += 1
            auto["phase"] = "idle"
            auto["stable_frames"] = 0
            return start_next_auto_pose()

        return False

    def handle_line(raw: str) -> bool:
        if raw is None:
            print("\n[Interrupt] Terminal input closed; stopping and trying to solve")
            return True

        line = raw.strip().lower()

        if line in {"q", "c"}:
            return True

        if line == "pos":
            _print_fk()
            return False

        if args.manual and line == "":
            capture_sample(latest_pose, "manual capture", fit_depth_plane=True)
            return False

        if line:
            if args.manual:
                print("  Manual commands: Enter=capture  c/q=finish and solve  pos=print current TCP pose")
            else:
                print("  Auto commands: c/q=finish and solve  pos=print current TCP pose")
        return False

    # Main loop.
    WIN = "Eye-in-Hand Calibration  (operate in terminal)"
    finish_reason = "normal finish"
    estop_aborted = False
    jo_total_samples = 0
    try:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)

        if jo_mode:
            jo_total_samples = joint_offset_session()
            finish_reason = "joint-offset calib finished"

        while not jo_mode:
            if not args.manual:
                _estop_check()
            bgr, depth = _read_latest_frame(cam)
            if bgr is not None:
                latest_bgr = bgr
                latest_depth = depth
                pose = cam.detect_aruco(bgr)
                latest_pose = pose
                if tick_auto(pose):
                    finish_reason = "auto traversal completed"
                vis  = cam.draw_aruco(bgr)
                n    = calibrator.n_samples

                def osd(text, y, color=(220, 220, 220)):
                    cv2.putText(vis, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, color, 1, cv2.LINE_AA)

                if pose:
                    if args.manual:
                        osd(f"[ID={pose.id}] z={pose.T_marker2cam[2,3]:.3f}m  "
                            f"samples:{n}  Enter=capture  c/q=finish",
                            28, (80, 220, 80))
                    else:
                        osd(f"[ID={pose.id}] z={pose.T_marker2cam[2,3]:.3f}m  samples:{n}",
                            28, (80, 220, 80))
                else:
                    if args.manual:
                        osd(f"No marker  samples:{n}  move arm to see marker",
                            28, (80, 80, 220))
                    else:
                        osd(f"No marker  samples:{n}",
                            28, (80, 80, 220))

                if args.manual:
                    osd("MANUAL: Enter=capture  c/q=finish  pos=print fk", 50, (180, 180, 60))
                else:
                    osd(f"AUTO: {auto['status']}", 50, (180, 180, 60))

                filled = min(n, 15) * (400 // 15)
                cv2.rectangle(vis, (10, 70), (10 + filled, 82), (0, 200, 100), -1)
                cv2.rectangle(vis, (10, 70), (410, 82), (160, 160, 160), 1)
                cv2.putText(vis, f"{n}/15", (10, 95),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

                mode_label = "MANUAL(GravComp)" if args.manual else "AUTO"
                cv2.putText(vis, mode_label, (vis.shape[1] - 200, vis.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 60), 1)

                cv2.imshow(WIN, vis)

            if cv2.waitKey(30) & 0xFF in [ord('q'), ord('Q'), 27]:
                finish_reason = "window exit"
                break
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                finish_reason = "window closed"
                break

            try:
                if line_queue is not None and handle_line(line_queue.get_nowait()):
                    finish_reason = "user interrupted"
                    break
            except queue.Empty:
                pass

            if auto["finished"]:
                break

    except KeyboardInterrupt:
        finish_reason = "Ctrl+C interrupt"
        print("\n[Ctrl+C] Stopping and trying to solve")
    except EStopAbort:
        finish_reason = "e-stop"
        estop_aborted = True
        print("\n[Handeye] e-stop")

    finally:
        cv2.destroyAllWindows()
        cam.close()
        if gc_ctrl is not None:
            gc_ctrl.safe_home()
        elif controller is not None:
            _shutdown(grasp_driver, controller, rebotarm, cfg, out_dir)
        if not estop_aborted and not jo_mode:
            compute_and_save(finish_reason)

    if estop_aborted:
        return 2

    if jo_mode:
        print(f"\nDone, joint-offset samples: {jo_total_samples}.")
    else:
        print(f"\nDone, total samples: {calibrator.n_samples}.")
        if calibrator.n_samples > 0 and not result_saved:
            print("Tip: hand_eye.npz was not generated; collect more samples and try again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
