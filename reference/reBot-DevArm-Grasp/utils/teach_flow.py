"""Teach / J1-free / --stop inspection flow moved verbatim from scripts/main.py (helpers split 2026-11-16)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from drivers.robot.grasp_driver import GraspDriver
from reBotArm_control_py.controllers import RebotArmEndPose

from utils.base_frame_grasp import (
    build_base_frame_grasp,
    centroid_to_base_xy,
    check_ik_templates_j1,
    get_branch_tol_deg,
    get_end_margin_deg,
    measure_top_surface_base,
    plane_height_at,
    select_grasp_within_reach,
)
from utils.ordinary_grasp import estimate_grasps
from utils.teach_lock import TeachKinematics, TeachLock
from utils.transforms import mat4_to_pose6d
from utils.estop import EStopAbort, check_active as _estop_check
from utils.estop import get_active as _estop_get
from utils import safe_exit as _safe_exit_mod
from utils.safe_exit import _feasible_lift6d, _lift_ik_check, _move_ready, _update_ready_cfg_for_j1
from utils.grasp_flow import (
    _cam_to_base,
    _ik_chain_for_plan,
    _read_arm_joint_positions,
    _to_jsonable,
    _tracking_report,
)


def _wait_motion(controller: Any, duration: float, extra: float = 0.6) -> None:
    """Delegate via safe_exit's hook so patches on scripts.main._wait_motion
    keep working (main.py binds _wait_motion_impl at import)."""
    _safe_exit_mod._call_wait_motion(controller, duration, extra)


def _parse_teach_joints(spec: str) -> list[bool]:
    """'--teach-joints j1,j2,j4' → 6-bool mask over joint1..joint6.

    Accepts 'j2', 'joint2', or '2'. Bad input raises ValueError — never
    silently falls back to all joints (task book §4).
    """
    names = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    mask = [False] * 6
    parts = [p.strip().lower() for p in str(spec).split(",") if p.strip()]
    if not parts:
        raise ValueError("--teach-joints is empty")
    for p in parts:
        if p.startswith("joint"):
            key = p
        elif p.startswith("j") and p[1:].isdigit():
            key = "joint" + p[1:]
        elif p.isdigit():
            key = "joint" + p
        else:
            key = p
        if key not in names:
            raise ValueError(f"unknown joint {p!r} in --teach-joints")
        mask[names.index(key)] = True
    return mask


def _create_free_j1_teach_lock(
    controller: Any,
    grasp_driver: Any,
    grasp_cfg: Optional[dict[str, Any]] = None,
    *,
    timeout_s: float = 120.0,
    table_z_fn: Any = None,
    log: Callable[[str], None] = print,
) -> TeachLock:
    """Create the shared J1-only always_follow TeachLock used by --free-j1 and table_span_measure."""
    from reBotArm_control_py.actuator import load_gravity_compensation_config

    gcfg = grasp_cfg or {}
    j1_mask = _parse_teach_joints("j1")
    kin = TeachKinematics.for_arm(grasp_driver._model, controller._n)
    teach_params = load_gravity_compensation_config("velocity_lock")
    j1_limits_lo = np.asarray(grasp_driver._model.lowerPositionLimit[: controller._n], dtype=np.float64).copy()
    j1_limits_hi = np.asarray(grasp_driver._model.upperPositionLimit[: controller._n], dtype=np.float64).copy()
    deep_kw: dict[str, Any] = {}
    dc_period = (getattr(grasp_driver, "_deep_check_cfg", None) or {}).get("period_ticks")
    if dc_period is not None:
        deep_kw["deep_check_period_ticks"] = int(dc_period)
    return TeachLock(
        n_joints=controller._n,
        kin=kin,
        hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
        hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
        params=teach_params,
        teach_mask=np.asarray(j1_mask, dtype=bool),
        joint_names=tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
        joint_lo=j1_limits_lo,
        joint_hi=j1_limits_hi,
        joint_limits_rad=(j1_limits_lo, j1_limits_hi),
        fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
        jaw_half_span_m=float(gcfg.get("finger_half_span_m", 0.04)),
        table_z_fn=table_z_fn,
        timeout_s=float(timeout_s),
        always_follow=True,
        log=log,
        **deep_kw,
    )


def _mount_free_j1(
    controller: Any,
    grasp_driver: Any,
    grasp_cfg: Optional[dict[str, Any]] = None,
    log: Callable[[str], None] = print,
) -> tuple[TeachLock, np.ndarray, float]:
    """Mount J1 always_follow TeachLock at ready pose and start compliant following."""
    q_ready = _read_arm_joint_positions(controller)
    session = _create_free_j1_teach_lock(
        controller,
        grasp_driver,
        grasp_cfg,
        timeout_s=float("inf"),
        log=log,
    )
    grasp_driver.attach_teach_lock(session)
    session.request_begin()
    return session, q_ready, time.monotonic()


def _stiffen_teach_lock(session: Any, controller: Any, grasp_driver: Any) -> Optional[np.ndarray]:
    """Request stiffen on an active TeachLock, wait for handover, detach lock, and preserve q_target."""
    handover: Optional[np.ndarray] = None
    if session is not None and getattr(session, "active", False):
        if hasattr(session, "request_stiffen"):
            session.request_stiffen()
        else:
            session.request_abort("stiffen")
        deadline = time.monotonic() + float(getattr(session, "_transition_duration", 0.5)) + 1.5
        while session.active and time.monotonic() < deadline:
            time.sleep(0.01)
        handover = session.take_handover()
        grasp_driver.attach_teach_lock(None)
        if handover is not None and hasattr(controller, "_q_target"):
            controller._q_target = handover.copy()
    elif session is not None and grasp_driver is not None:
        grasp_driver.attach_teach_lock(None)
    return handover


def _stiffen_j1_and_update_ready(
    session: Any,
    controller: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    q_ready_orig: Optional[np.ndarray],
    log: Callable[[str], None] = print,
) -> tuple[Optional[dict[str, Any]], bool]:
    """Stiffen J1, detach teach lock, and update ready pose via FK."""
    _stiffen_teach_lock(session, controller, grasp_driver)

    q_meas = _read_arm_joint_positions(controller)
    j1_lo = float(grasp_driver._model.lowerPositionLimit[0])
    j1_hi = float(grasp_driver._model.upperPositionLimit[0])
    end_margin_deg = get_end_margin_deg(cfg)
    end_margin_rad = math.radians(end_margin_deg)

    near_lo = (q_meas[0] - j1_lo) < end_margin_rad
    near_hi = (j1_hi - q_meas[0]) < end_margin_rad
    if near_lo or near_hi:
        log(
            f"[Free-J1][WARN] J1 接近限位 (离限位 < {end_margin_deg:.1f}°)，"
            f"已用当前角度更新 ready，请注意工作空间范围"
        )
    # 不 return，继续 FK 更新

    orig_q = q_ready_orig if q_ready_orig is not None else q_meas
    override_data = _update_ready_cfg_for_j1(
        j1_rad=float(np.clip(q_meas[0], j1_lo, j1_hi)),
        orig_j2_j6=orig_q[1:6],
        model=grasp_driver._model,
        n_joints=controller._n,
        ready_cfg=ready_cfg,
        log=log,
    )
    # 2026-11-22 --side task book T6 (P5): after a manual J1 push the e-stop
    # retrace anchor still pointed at the ready pose captured BEFORE the
    # push — an e-stop would rewind to the stale start. Re-anchor rest to
    # the freshly stiffened commanded config. Same guard as
    # grasp_flow._move_ready_g: only when no send thread is mid-motion.
    es = _estop_get()
    th = getattr(controller, "_send_thread", None)
    if es is not None and not (th is not None and th.is_alive()):
        es.mark_rest(controller._q_target)
    return override_data, True


def _decompose_teach_delta(
    T_taught: np.ndarray,
    T_ref: np.ndarray,
    obj_xy: tuple[float, float],
    q_taught: Optional[np.ndarray] = None,
    q_ref: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """§3 delta decomposition: base xyz + radial/tangential/vertical (mm, split
    along the object's azimuth) + tilt / jaw-level / yaw diffs (deg) + joints."""
    p_d = (np.asarray(T_taught[:3, 3]) - np.asarray(T_ref[:3, 3])) * 1000.0
    az = math.atan2(float(obj_xy[1]), float(obj_xy[0]))
    ca, sa = math.cos(az), math.sin(az)

    def _angles(T: np.ndarray) -> tuple[float, float, float]:
        tx, ty = T[:3, 0], T[:3, 1]
        tilt = math.degrees(math.acos(float(np.clip(-float(tx[2]), -1.0, 1.0))))
        jaw = math.degrees(math.asin(float(np.clip(abs(float(ty[2])), -1.0, 1.0))))
        yaw = math.atan2(float(ty[1]), float(ty[0]))
        return tilt, jaw, yaw

    t1, j1, y1 = _angles(T_taught)
    t0, j0, y0 = _angles(T_ref)
    # parallel gripper: +y / -y are the same grasp → yaw diff is mod-180
    yaw_diff = math.degrees((y1 - y0 + math.pi / 2) % math.pi - math.pi / 2)
    out: dict[str, Any] = {
        "xyz_mm": p_d.tolist(),
        "radial_mm": float(p_d[0] * ca + p_d[1] * sa),
        "tangential_mm": float(-p_d[0] * sa + p_d[1] * ca),
        "vertical_mm": float(p_d[2]),
        "tilt_diff_deg": float(t1 - t0),
        "jaw_off_level_diff_deg": float(j1 - j0),
        "yaw_diff_deg": float(yaw_diff),
    }
    if q_taught is not None and q_ref is not None:
        out["joint_diff_deg"] = np.degrees(np.asarray(q_taught) - np.asarray(q_ref)).tolist()
    return out


def _teach_retreat6d(T_taught: np.ndarray, pregrasp_offset_m: float) -> tuple[float, ...]:
    """Retreat pose = taught position backed out along the TAUGHT tool-x
    by pregrasp_offset_m, orientation unchanged (task book §1)."""
    from utils.transforms import mat4_to_pose6d

    T = np.asarray(T_taught, dtype=np.float64).copy()
    T[:3, 3] = np.asarray(T_taught[:3, 3]) - np.asarray(T_taught[:3, 0]) * float(pregrasp_offset_m)
    return tuple(float(v) for v in mat4_to_pose6d(T))


def _write_stop_info(record: dict[str, Any], out_dir: Path) -> None:
    (out_dir / "info.json").write_text(
        json.dumps(_to_jsonable(record), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _compute_alt_modes(
    teach_ctx: dict[str, Any],
    q_seed: np.ndarray,
) -> dict[str, Any]:
    """§3 alt_modes: recompute camera_ray / top_down / steepest grasp6d from
    the SAME snapshot — offline only, never executed."""
    from utils.transforms import transform_grasp_pose_to_base as _t2b

    out: dict[str, Any] = {}
    best = teach_ctx["best"]
    snap_depth = teach_ctx["snap_depth"]
    K = teach_ctx["K"]
    T2 = teach_ctx["T_cam2base"]
    gcfg = teach_ctx["grasp_cfg"]
    try:
        g, _p = _t2b(
            best.position, best.tcp_rotation, T2,
            teach_ctx["pregrasp_offset_m"],
            insertion_depth_m=teach_ctx["insertion_depth_m"],
        )
        out["camera_ray"] = {"grasp6d": [float(v) for v in g]}
    except Exception as exc:
        out["camera_ray"] = {"error": str(exc)}
    for mode in ("top_down", "steepest"):
        try:
            ik_check, q0 = None, None
            if mode == "steepest":
                # private model+data → no race with the 500 Hz control loop;
                # seed = the current measured joints (same-as-move_to_traj).
                ik_check, _ready_q = _ik_chain_for_plan(None, teach_ctx["ready_cfg"])
                q0 = np.asarray(q_seed, dtype=np.float64)
            g6, _p6, info = build_base_frame_grasp(
                best, snap_depth, K, T2,
                approach_mode=mode,
                measure_mode="top_surface",
                ready_pitch_rad=float(teach_ctx["ready_cfg"].get("pitch", 0.7)),
                fixed_pitch_rad=gcfg.get("fixed_pitch_rad"),
                pregrasp_offset_m=teach_ctx["pregrasp_offset_m"],
                insertion_depth_m=teach_ctx["insertion_depth_m"],
                table_z_m=teach_ctx["table_z_m"],
                min_base_z_m=float(gcfg.get("min_base_z_m", -0.01)),
                fingertip_clearance_m=float(gcfg.get("fingertip_clearance_m", 0.005)),
                top_band_m=float(gcfg.get("top_band_m", 0.008)),
                erode_px=int(gcfg.get("mask_erode_px", 3)),
                min_cloud_points=int(gcfg.get("min_cloud_points", 30)),
                ik_check=ik_check,
                q_seed=q0,
                steepest_max_tilt_deg=float(gcfg.get("steepest_max_tilt_deg", 40.0)),
                steepest_step_deg=float(gcfg.get("steepest_step_deg", 5.0)),
                steepest_square_ratio=float(gcfg.get("steepest_square_ratio", 1.3)),
                steepest_max_open_m=float(gcfg.get("steepest_max_open_m", 0.075)),
                fingertip_beyond_tcp_m=float(gcfg.get("fingertip_beyond_tcp_m", 0.0)),
                table_plane=teach_ctx.get("table_plane"),
            )
            out[mode] = {"grasp6d": None if g6 is None else [float(v) for v in g6],
                         "info": None if info is None else {
                             "tilt_deg": info.get("tilt_deg"),
                             "tilt_dir": info.get("tilt_dir"),
                             "open_axis": info.get("open_axis"),
                             "rejected": info.get("rejected"),
                         }}
        except Exception as exc:
            out[mode] = {"error": str(exc)}
    return out


def _pick_taught_object(grasps: list, class_name: str):
    """Same-class detection with the highest confidence; the taught object
    fills most of the wrist view at this range."""
    cands = [g for g in grasps if getattr(g, "class_name", None) == class_name]
    if not cands:
        return None
    return max(cands, key=lambda g: float(getattr(g, "conf", 0.0)))


def _teach_close_grasp(
    cam: Any,
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    grasp6d: tuple[float, ...],
    teach_ctx: dict[str, Any],
    out_dir: Path,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Vision close-grasp at the held taught pose (requested): re-detect the
    taught object on the live wrist frame, micro-center the TCP on its
    measured base xy (bounded — vision refines the teach, never overrides
    it), then close the gripper and photograph the result. Missing/failed
    detection still closes at the taught pose — the human teach is truth."""
    rec: dict[str, Any] = {}
    record["teach"]["close_grasp"] = rec
    c3, d3 = cam.get_frame()
    if c3 is None or d3 is None:
        rec["reason"] = "frame_failed"
    else:
        T_now = grasp_driver.get_tcp_pose()
        res3 = teach_ctx["model"].predict(
            c3, verbose=False,
            device=teach_ctx["yolo_opts"].get("device", "cpu"),
            conf=float(teach_ctx["yolo_opts"].get("conf", 0.25)),
            iou=float(teach_ctx["yolo_opts"].get("iou", 0.45)),
        )
        grasps3 = estimate_grasps(res3, d3, teach_ctx["K"],
                                  depth_quantile=teach_ctx["depth_quantile"])
        T3 = _cam_to_base(teach_ctx["T_hand_eye"], grasp_driver, teach_ctx["cfg"])
        pick = _pick_taught_object(grasps3, teach_ctx["class_name"])
        rec["detected"] = pick is not None
        if pick is None:
            rec["reason"] = "not_detected"
        else:
            rec["conf"] = float(getattr(pick, "conf", 0.0))
            meas = None
            if getattr(pick, "mask", None) is not None:
                meas = measure_top_surface_base(d3, pick.mask, teach_ctx["K"], T3)
            if meas is not None:
                obj_x, obj_y, src = float(meas["x"]), float(meas["y"]), "top_surface"
            else:
                # depth unreliable at this range → RGB centroid at the known
                # object-top height (same fallback as the G3 path)
                top_z = float(grasp6d[2]) + float(teach_ctx["insertion_depth_m"])
                obj_x, obj_y = centroid_to_base_xy(pick.center_px, top_z, T3, teach_ctx["K"])
                src = "rgb_centroid"
            dx, dy = obj_x - float(T_now[0, 3]), obj_y - float(T_now[1, 3])
            n = math.hypot(dx, dy)
            max_adj = float(teach_ctx.get("close_grasp_max_adjust_m", 0.025))
            clipped = n > max_adj
            if clipped:
                dx, dy = dx / n * max_adj, dy / n * max_adj
            rec.update(obj_xy=[obj_x, obj_y], dx_m=dx, dy_m=dy,
                       clipped=clipped, source=src)
            if n > 1e-3:
                p6 = mat4_to_pose6d(np.asarray(T_now, dtype=np.float64))
                adj6d = (p6[0] + dx, p6[1] + dy, p6[2], p6[3], p6[4], p6[5])
                rec["moved"] = bool(controller.move_to_traj(*adj6d, duration=0.8))
                if rec["moved"]:
                    _wait_motion(controller, 1.0)
    # measured pose right before closing — this is the "initial grasp pose"
    # the operator means: where the block was actually picked, and where the
    # place step should return to.
    rec["close_pose6d"] = [float(v) for v in mat4_to_pose6d(grasp_driver.get_tcp_pose())]
    ok = bool(grasp_driver.grasp(timeout=5.0))
    rec["contact"] = ok
    cg, _ = cam.get_frame()
    if cg is not None:
        cv2.imwrite(str(out_dir / "gripped.jpg"), cg)
        rec["photo"] = "gripped.jpg"
    print(f"[Teach] close-grasp: detected={rec.get('detected')} "
          f"moved={rec.get('moved')} contact={ok}")
    _write_stop_info(record, out_dir)
    return rec


def _teach_carry_to_ready(
    controller: RebotArmEndPose,
    ready_cfg: dict[str, Any],
    lift6d: tuple[float, ...],
) -> bool:
    """Carry the just-gripped block to the ready pose: lift along the close
    pose's tool-x back-out first, then go ready. The gripper is never
    touched — the block stays held. False = lift IK failed, still at the
    grasp pose (do NOT attempt the long carry)."""
    print("[Teach] lifting + carrying block to ready")
    if not controller.move_to_traj(*lift6d, duration=1.5):
        print("[Teach] lift IK failed — holding at grasp pose")
        return False
    _wait_motion(controller, 1.5)
    _move_ready(controller, ready_cfg)
    return True


def _teach_release(
    cam: Any,
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    out_dir: Path,
    record: dict[str, Any],
    place6d: tuple[float, ...],
    lift6d: Optional[tuple[float, ...]],
    carried: bool,
) -> bool:
    """Place-back step: put the block back where it was picked. When the
    carry reached ready, retrace it ready -> lift6d -> place6d first; then
    open the gripper (open_gripper, not release_gripper — no re-clamp).
    False = a move failed and the block is still held; the caller keeps
    release_wait so the operator can retry."""
    if carried:
        if not controller.move_to_traj(*lift6d, duration=3.0):
            print("[Teach] place IK failed — still holding the block; press Q/C to retry")
            return False
        _wait_motion(controller, 3.0)
        if not controller.move_to_traj(*place6d, duration=1.5):
            print("[Teach] place IK failed — still holding the block; press Q/C to retry")
            return False
        _wait_motion(controller, 1.5)
    rec: dict[str, Any] = {
        "place6d": [float(v) for v in place6d],
        "lift6d": None if lift6d is None else [float(v) for v in lift6d],
        "carried": bool(carried),
    }
    grasp_driver.open_gripper()
    rec["released"] = True
    cr, _ = cam.get_frame()
    if cr is not None:
        cv2.imwrite(str(out_dir / "released.jpg"), cr)
        rec["photo"] = "released.jpg"
    record.setdefault("teach", {})["place"] = rec
    _write_stop_info(record, out_dir)
    print(f"[Teach] placed block back at grasp pose -> {out_dir.name}/released.jpg")
    return True


def _stop_inspection(
    cam: Any,
    controller: RebotArmEndPose,
    grasp_driver: GraspDriver,
    window_name: str,
    display_scale: float,
    record: dict[str, Any],
    out_dir: Path,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    teach_ctx: Optional[dict[str, Any]] = None,
) -> Optional[tuple[float, ...]]:
    """Hold at the grasp pose; save diagnostics; optional teach branch.

    teach_ctx (None ⇔ --teach off) carries the TeachLock construction args
    and the snapshot data needed for delta/alt_modes recording.
    Returns the retreat pose6d (the place-back lift after a carried place,
    else the taught tool-x retreat when a teach result exists, otherwise
    None → caller keeps the planned pregrasp).
    """
    time.sleep(0.5)
    n = len(controller._q_target)
    q_cmd = np.array(controller._q_target, dtype=np.float64)
    q_meas = np.asarray(controller.rebotarm.get_state(request_feedback=False)[0][:n], dtype=np.float64)
    T_stop = grasp_driver.get_tcp_pose()
    report = _tracking_report(grasp6d, T_stop)
    record.update(
        final_grasp6d=grasp6d,
        final_pregrasp6d=pre6d,
        tracking=report,
        q_cmd_rad=q_cmd,
        q_meas_rad=q_meas,
        q_err_deg=np.degrees(q_meas - q_cmd),
        T_stop_actual=T_stop,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    wrist_color, _ = cam.get_frame()
    if wrist_color is not None:
        cv2.imwrite(str(out_dir / "at_grasp.jpg"), wrist_color)
    _write_stop_info(record, out_dir)

    e = report["err_xyz_mm"]
    print(f"[Stop] reach_xy={report['reach_xy_m']:.3f} m")
    print(f"[Stop] target xyz={tuple(round(v, 4) for v in report['target_xyz_m'])}")
    print(f"[Stop] actual xyz={tuple(round(v, 4) for v in report['actual_xyz_m'])}")
    print(f"[Stop] FK tracking err = ({e[0]:+.1f},{e[1]:+.1f},{e[2]:+.1f}) mm  |{report['err_norm_mm']:.1f}| mm  rot={report['rot_err_deg']:.2f} deg")
    print(f"[Stop] joint err deg = {np.round(np.degrees(q_meas - q_cmd), 2).tolist()}")
    print(f"[Stop] saved -> {out_dir}")

    session: Optional[TeachLock] = None
    if teach_ctx is not None:
        session = TeachLock(
            n_joints=n,
            kin=teach_ctx["kin"],
            hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
            hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
            params=teach_ctx["params"],
            teach_mask=np.asarray(teach_ctx["mask"], dtype=bool),
            joint_names=teach_ctx["joint_names"],
            joint_lo=np.asarray(teach_ctx["joint_lo"], dtype=np.float64),
            joint_hi=np.asarray(teach_ctx["joint_hi"], dtype=np.float64),
            fingertip_beyond_tcp_m=float(teach_ctx["fingertip_beyond_tcp_m"]),
            jaw_half_span_m=float(teach_ctx["jaw_half_span_m"]),
            table_z_fn=teach_ctx["table_z_fn"],
            timeout_s=float(teach_ctx.get("timeout_s", 120.0)),
            log=print,
        )
        session.ref_pos = np.asarray(T_stop[:3, 3], dtype=np.float64)
        grasp_driver.attach_teach_lock(session)
        record.setdefault("teach_aborts", [])
        print("[Stop] Enter=start teach (hold the gripper first)  C/Space = back out  Q = record + grip + carry to ready (Q again = place back + quit)  Esc = quit")
    else:
        print("[Stop] Photograph the fingers vs object now. C/Space/Enter = back out, Q/Esc = back out and quit")

    retreat6d: Optional[tuple[float, ...]] = None
    stiff_2s_at: Optional[float] = None
    release_wait = False  # after close-grasp: block held, awaiting place-back confirm
    place6d = grasp6d     # release target = where the block was picked
    lift6d: Optional[tuple[float, ...]] = None  # straight-up lift above place6d (first Q)
    carried = False       # True once the block has ridden up to the ready pose
    hint = ""
    hint_until = 0.0

    def _finalize_teach() -> None:
        """Harvest session.result into record + rewrite info.json."""
        nonlocal retreat6d
        res = session.result
        if res is None:
            return
        if session.history:
            record["teach_history"] = session.history
        record["teach"] = res
        T_t = np.asarray(res["T_taught"], dtype=np.float64)
        obj_xy = (float(grasp6d[0]), float(grasp6d[1]))
        from utils.transforms import pose6d_to_mat4
        T_plan = pose6d_to_mat4(*grasp6d)
        qt = np.asarray(res["q_taught_rad"], dtype=np.float64)
        record["delta"] = {
            "delta_vs_actual": _decompose_teach_delta(T_t, T_stop, obj_xy, qt, q_meas),
            "delta_vs_planned": _decompose_teach_delta(T_t, T_plan, obj_xy, qt, q_cmd),
        }
        record["alt_modes"] = _compute_alt_modes(teach_ctx, q_meas)
        record["retreat6d"] = _teach_retreat6d(T_t, float(teach_ctx["pregrasp_offset_m"]))
        retreat6d = record["retreat6d"]
        _write_stop_info(record, out_dir)
        d = record["delta"]["delta_vs_actual"]
        print(f"[Teach] taught saved — Δ(actual) radial={d['radial_mm']:+.1f} tang={d['tangential_mm']:+.1f} vert={d['vertical_mm']:+.1f} mm")

    try:
        while True:
            frame, _ = cam.get_frame()
            if frame is not None:
                display = frame.copy()
                lines = [
                    "STOP @ grasp pose (gripper open)  C=continue  "
                    + ("Q=save+grip+carry  Enter=teach" if teach_ctx else "Q=back out+quit"),
                    f"FK err ({e[0]:+.0f},{e[1]:+.0f},{e[2]:+.0f}) mm  reach {report['reach_xy_m']:.3f} m",
                    f"log: {out_dir.name}",
                ]
                if release_wait:
                    lines = [f"HOLDING OBJECT @ {'ready' if carried else 'grasp pose'}  Q=place+quit  C=place+continue"]
                elif session is not None and session.active:
                    lines = [
                        f"TEACH {session.state}/{session.lock_status}  Enter=freeze+record  Esc=abort",
                        f"tip_z={session.fingertip_z if session.fingertip_z is not None else float('nan'):+.3f} m"
                        + (f"  delta={np.round(session.delta_vs_ref, 1).tolist()} mm" if session.delta_vs_ref is not None else ""),
                        ("!! " + session.warn_text) if session.warn_text else "",
                    ]
                if hint and time.monotonic() < hint_until:
                    lines.append(hint)
                for i, text in enumerate(lines):
                    if not text:
                        continue
                    cv2.putText(display, text, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 215, 255), 2)
                if display_scale != 1.0:
                    display = cv2.resize(display, None, fx=display_scale, fy=display_scale, interpolation=cv2.INTER_AREA)
                cv2.imshow(window_name, display)
            key = cv2.waitKey(30) & 0xFF
            _estop_check()  # Ctrl+Space while holding / teaching → unwind --stop

            # ---- teach session event harvest + deferred 2 s re-read ----
            if session is not None:
                for kind, pl in session.pop_events():
                    if kind == "abort":
                        record["teach_aborts"].append(pl)
                        print(f"[Teach] aborted: {pl['reason']} — stiffening back to hold")
                    elif kind == "stiffen_done":
                        c4, _ = cam.get_frame()
                        if c4 is not None:
                            cv2.imwrite(str(out_dir / "taught.jpg"), c4)
                        _finalize_teach()
                        stiff_2s_at = time.monotonic() + 2.0
                if stiff_2s_at is not None and time.monotonic() >= stiff_2s_at:
                    stiff_2s_at = None
                    q2 = np.asarray(
                        controller.rebotarm.get_state(request_feedback=False)[0][:n],
                        dtype=np.float64,
                    )
                    session.mark_q_stiff_2s(q2)
                    _finalize_teach()

            # ---- key routing (task book §1) ----
            if session is not None and session.active:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    # window closed mid-teach: never orphan a compliant arm
                    session.request_abort("window closed")
                elif key in (13, 10):  # Enter
                    ans = session.request_finish()
                    if ans == "not_locked":
                        hint = "[Teach] FOLLOWING — release and hold still first"
                        hint_until = time.monotonic() + 1.5
                    elif ans == "inactive":
                        hint = ""
                elif key == 27:
                    session.request_abort("esc")
            else:
                # STOP state. With --teach: Enter = start teach (first press),
                # Enter again while LOCKED = freeze+record. Backing out is
                # C/Space only; without --teach Enter keeps its old meaning.
                if teach_ctx is not None and key in (13, 10) and not release_wait:
                    if not session.wants_arm and session.request_begin():
                        print("[Teach] SOFTEN → hand-guide; Enter while LOCKED freezes+records, Esc aborts")
                elif cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), ord("Q"), 27):
                    if release_wait:
                        # second Q: put the block back where it was picked,
                        # then leave. A failed place keeps release_wait so
                        # Q/C can retry — unless the window is already gone
                        # (no one left to retry), which still quits below.
                        if _teach_release(cam, controller, grasp_driver, out_dir,
                                          record, place6d, lift6d, carried):
                            if lift6d is not None:
                                retreat6d = lift6d
                        elif key in (ord("q"), ord("Q"), 27):
                            continue
                    elif session is not None and session.result is not None:
                        # Q after a successful teach = evidence capture at the
                        # held taught pose (photo + joints + IK round-trip),
                        # then vision close-grasp and a carry up to the ready
                        # pose, awaiting the place-back confirm.
                        if stiff_2s_at is not None:
                            # deferred post-stiffen re-read still pending → take
                            # it now so teach.q_stiff_2s is populated
                            q2 = np.asarray(
                                controller.rebotarm.get_state(request_feedback=False)[0][:n],
                                dtype=np.float64,
                            )
                            session.mark_q_stiff_2s(q2)
                            stiff_2s_at = None
                        cq, _ = cam.get_frame()
                        if cq is not None:
                            cv2.imwrite(str(out_dir / "taught_quit.jpg"), cq)
                        q_quit = np.asarray(
                            controller.rebotarm.get_state(request_feedback=False)[0][:n],
                            dtype=np.float64,
                        )
                        T_quit = grasp_driver.get_tcp_pose()
                        rec = {
                            "photo": "taught_quit.jpg",
                            "q_meas_rad": q_quit.tolist(),
                            "q_meas_deg": np.degrees(q_quit).tolist(),
                            "T_tcp": T_quit.tolist(),
                        }
                        try:
                            # independent model → no race with the control loop;
                            # records whether the held pose re-solves cleanly
                            ik_check, _rq = _ik_chain_for_plan(None, teach_ctx["ready_cfg"])
                            q_ik = ik_check(np.asarray(T_quit, dtype=np.float64), q_quit)
                            rec["q_ik_rad"] = None if q_ik is None else np.asarray(q_ik).tolist()
                            if q_ik is not None:
                                rec["ik_vs_meas_deg"] = np.degrees(np.asarray(q_ik) - q_quit).tolist()
                        except Exception as exc:
                            rec["ik_error"] = str(exc)
                        record["teach"]["quit_capture"] = rec
                        (out_dir / "taught_pose.json").write_text(
                            json.dumps({
                                "source": "teach", "stamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "q_meas_rad": rec["q_meas_rad"], "q_meas_deg": rec["q_meas_deg"],
                                "q_ik_rad": rec.get("q_ik_rad"), "T_tcp": rec["T_tcp"],
                            }, ensure_ascii=False, indent=2))
                        _write_stop_info(record, out_dir)
                        print(f"[Teach] quit capture -> {out_dir.name}/taught_quit.jpg + taught_pose.json")
                        # vision close-grasp at the held pose, then CARRY the
                        # block to ready: lift along the close pose's tool-x
                        # back-out first (gripper stays holding). Second Q / C
                        # puts it back at place6d (close_pose6d — the real
                        # "initial grasp position").
                        cg_rec = _teach_close_grasp(cam, controller, grasp_driver,
                                                    grasp6d, teach_ctx, out_dir, record)
                        cp = cg_rec.get("close_pose6d")
                        place6d = tuple(float(v) for v in cp) if cp else grasp6d
                        # straight-up (+z) lift, largest IK-feasible dz — the
                        # fixed tool-x back-out jams J4 at its limit on
                        # straight-down grasps and barely leaves the table on
                        # tilted ones. Fakes without a model keep the old
                        # tool-x formula.
                        chk = _lift_ik_check(controller)
                        if chk is not None:
                            lift6d = _feasible_lift6d(
                                chk[0], chk[1], place6d,
                                float(teach_ctx["pregrasp_offset_m"]),
                            )
                        else:
                            from utils.transforms import pose6d_to_mat4
                            lift6d = _teach_retreat6d(
                                pose6d_to_mat4(*place6d),
                                float(teach_ctx["pregrasp_offset_m"]),
                            )
                        if lift6d is None:
                            print("[Teach] no reachable straight-up lift ≥ 2 cm — holding at grasp pose")
                        else:
                            print(f"[Teach] lift dz=+{(lift6d[2] - place6d[2]) * 100:.1f} cm")
                            carried = _teach_carry_to_ready(controller, teach_ctx["ready_cfg"], lift6d)
                        release_wait = True
                        continue
                    record["quit"] = True
                    break
                elif key in (ord("c"), ord("C"), ord(" ")) or (teach_ctx is None and key in (13, 10)):
                    if release_wait:
                        if _teach_release(cam, controller, grasp_driver, out_dir,
                                          record, place6d, lift6d, carried):
                            if lift6d is not None:
                                retreat6d = lift6d
                        else:
                            continue  # place failed — stay holding, allow retry
                    break
    finally:
        # Let a just-triggered STIFFEN finish its ramp before detaching, then
        # always restore the normal controller path. Deadline covers the full
        # transition_duration (config may lengthen it, e.g. teach 3 s).
        if session is not None:
            deadline = time.monotonic() + float(session._transition_duration) + 1.5
            while session.active and time.monotonic() < deadline:
                time.sleep(0.02)
            grasp_driver.attach_teach_lock(None)

    return retreat6d


def run_ik_retry_loop(
    *,
    ops: Any,
    cam: Any,
    controller: Any,
    grasp_driver: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    K: Any,
    depth_quantile: float,
    best: Any,
    snap_color: Any,
    snap_depth: Any,
    snap_display: Any,
    snap_grasps: Any,
    T_cam2base: Any,
    T_hand_eye: Any,
    table_z_m: float,
    table_plane: Any,
    grasp_cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    estop: Any,
    window_name: str,
    display_scale: float,
    dry_run: bool,
    need_ready: bool,
    frozen: bool,
    last_display: Any,
) -> tuple[bool, bool, bool, Any]:
    """--IK candidate planning + interactive 1/2/3 execution and empty-grasp retry."""
    from utils.ik_candidates import load_templates as _load_ik_templates
    from utils.ik_session import run_ik_session

    ik_cfg_cur = grasp_cfg.get("ik_candidates") or {}
    ik_templates = _load_ik_templates(ik_cfg_cur)
    branch_tol_deg = get_branch_tol_deg(cfg)
    max_retries = int(ik_cfg_cur.get("max_retries", 1))
    retry = {"failed": [], "of": None, "n": 0}
    ik_res: dict[str, Any] = {}
    project_root = getattr(ops, "project_root", Path(__file__).resolve().parent.parent)
    while True:
        p_ik = (
            T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
            + T_cam2base[:3, 3]
        )
        check_ik_templates_j1(ik_templates, (p_ik[0], p_ik[1]), branch_tol_deg)
        ops.estop_ctx("--IK session")
        try:
            ik_res = run_ik_session(
                cam=cam, controller=controller, grasp_driver=grasp_driver,
                window_name=window_name, display_scale=display_scale,
                best=best, snap_color=snap_color, snap_depth=snap_depth,
                snap_display=snap_display, K=K, T_cam2base=T_cam2base,
                T_hand_eye=T_hand_eye, table_z_m=table_z_m,
                table_plane=table_plane, grasp_cfg=grasp_cfg,
                ready_cfg=ready_cfg, dry_run=dry_run, project_root=project_root,
                failed_variants=retry["failed"], retry_of=retry["of"],
            )
        except EStopAbort:
            need_ready = not ops.estop_recover(
                estop, controller, cam, window_name, display_scale,
            )
            ik_res = {}
            retry = {"failed": [], "of": None, "n": 0}
            frozen = False
            last_display = None
        ops.estop_ctx("idle (live view)")
        if not ik_res.get("retry") or dry_run:
            break
        if retry["n"] >= max_retries:
            print("[IK] empty grasp — max_retries reached; arm stays at ready")
            break
        retry["failed"] = list(ik_res.get("failed_variants") or retry["failed"])
        retry["of"] = ik_res.get("log_dir") or retry["of"]
        print(
            f"[IK] empty grasp — retry {retry['n'] + 1}/{max_retries}: "
            f"new snapshot, penalising {retry['failed']}"
        )
        snap_color, snap_depth = cam.get_frame()
        if snap_color is None or snap_depth is None:
            print("[IK] retry: frame capture failed — staying at ready")
            break
        snap_results = model.predict(
            snap_color, verbose=False,
            device=yolo_opts.get("device", "cpu"),
            conf=float(yolo_opts.get("conf", 0.25)),
            iou=float(yolo_opts.get("iou", 0.45)),
        )
        snap_grasps = ops.estimate_grasps(
            snap_results, snap_depth, K, depth_quantile=depth_quantile,
        )
        if T_hand_eye is not None:
            T_cam2base = ops.cam_to_base(T_hand_eye, grasp_driver, cfg)
        best, _best_reach_m, _dropped_reach = select_grasp_within_reach(
            snap_grasps, T_cam2base, max_reach,
            j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
        )
        if best is None:
            print("[IK] retry: no valid grasp in the new snapshot — staying at ready")
            break
        ops.print_best_grasp(best)
        plane_fit = None
        plane_corr = None
        if grasp_cfg.get("plane_correction"):
            T_cam2base, plane_fit, plane_corr = ops.fit_plane_and_correct(
                snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg,
            )
            if plane_corr["applied"]:
                print(
                    f"[G] Plane correction: rot {plane_corr['rot_deg']:.2f}deg  "
                    f"dz {plane_corr['dz_m']*1000:+.1f}mm"
                )
        table_plane = (
            plane_fit
            if (plane_fit is not None and not (plane_corr or {}).get("applied"))
            else None
        )
        snap_display = ops.render_display(
            snap_color, snap_grasps, best, "RETRY",
            T_cam2base=T_cam2base, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
        )
        last_display = snap_display
        ops.show_scaled(snap_display)
        retry["n"] += 1
    return bool(ik_res.get("quit")), need_ready, frozen, last_display


def prepare_stop_inspection_hook(
    *,
    ops: Any,
    args_stop: bool,
    args_teach: bool,
    args_log: bool,
    dry_run: bool,
    teach_mask: Any,
    stop_record: dict[str, Any],
    ready_obs: Any,
    side_images: list[str],
    best: Any,
    bf_info: Optional[dict[str, Any]],
    grasp6d: Any,
    pre6d: Any,
    approach_mode: str,
    measure_mode: str,
    best_reach_m: Any,
    plane_fit: Any,
    plane_corr: Any,
    reobserve_record: Optional[dict[str, Any]],
    grasp_cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    cfg: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    T_cam2base: Any,
    snap_color: Any,
    snap_depth: Any,
    snap_display: Any,
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    table_z_m: float,
    table_plane: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    depth_quantile: float,
    cam: Any,
    controller: Any,
    grasp_driver: Any,
    window_name: str,
    display_scale: float,
) -> tuple[Optional[Path], Optional[Callable[[Any, Any], Any]]]:
    """Build Log/stop/<stamp>_<class> directory and stop_hook for --stop/--teach."""
    if not (args_stop and not dry_run):
        return None, None
    from utils.side_session import attach_ready_observation

    cv2_mod = getattr(ops, "cv2", cv2)
    project_root = getattr(ops, "project_root", Path(__file__).resolve().parent.parent)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stop_dir = project_root / "Log" / "stop" / f"{stamp}_{best.class_name.replace(' ', '_')}"
    stop_dir.mkdir(parents=True, exist_ok=True)
    if args_log:
        cv2_mod.imwrite(str(stop_dir / "snapshot.png"), snap_color)
        cv2_mod.imwrite(str(stop_dir / "depth_mm.png"), snap_depth)
        cv2_mod.imwrite(str(stop_dir / "annotated.jpg"), snap_display)
        if best.mask is not None:
            cv2_mod.imwrite(
                str(stop_dir / "mask.png"),
                (best.mask > 0).astype(np.uint8) * 255,
            )
    stop_record.update(ops.planning_fields(
        stamp=stamp, best=best, bf_info=bf_info,
        grasp6d=grasp6d, pre6d=pre6d,
        approach_mode=approach_mode, measure_mode=measure_mode,
        best_reach_m=best_reach_m, plane_fit=plane_fit,
        plane_corr=plane_corr,
        reobserve_record=reobserve_record, grasp_cfg=grasp_cfg,
        K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        cfg=cfg,
    ))
    attach_ready_observation(
        ready_obs, stop_dir, stop_record,
        side_images=side_images, write_imgs=not dry_run,
        cv2_mod=cv2_mod,
    )
    stop_fn = getattr(ops, "stop_inspection", _stop_inspection)

    def stop_hook(g6d: Any, p6d: Any, _dir: Path = stop_dir, _rec: dict[str, Any] = stop_record) -> Any:
        ctx = None
        if args_teach:
            from reBotArm_control_py.actuator import load_gravity_compensation_config

            if plane_fit is not None and not (plane_corr or {}).get("applied"):
                _pf = plane_fit
                table_z_fn = lambda x, y: plane_height_at(_pf, x, y)  # noqa: E731
            else:
                table_z_fn = lambda x, y: table_z_m  # noqa: E731
            ctx = {
                "kin": TeachKinematics.for_arm(grasp_driver._model, controller._n),
                "params": load_gravity_compensation_config("velocity_lock"),
                "mask": teach_mask,
                "joint_names": tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
                "joint_lo": grasp_driver._model.lowerPositionLimit[: controller._n],
                "joint_hi": grasp_driver._model.upperPositionLimit[: controller._n],
                "fingertip_beyond_tcp_m": float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                "jaw_half_span_m": float(grasp_cfg.get("finger_half_span_m", 0.0)),
                "table_z_fn": table_z_fn,
                "timeout_s": 120.0,
                "best": best,
                "snap_depth": snap_depth,
                "K": K,
                "T_cam2base": T_cam2base,
                "grasp_cfg": grasp_cfg,
                "ready_cfg": ready_cfg,
                "pregrasp_offset_m": pregrasp_offset_m,
                "insertion_depth_m": insertion_depth_m,
                "table_z_m": table_z_m,
                "table_plane": table_plane,
                "model": model,
                "yolo_opts": yolo_opts,
                "depth_quantile": depth_quantile,
                "T_hand_eye": T_hand_eye,
                "cfg": cfg,
                "class_name": best.class_name,
            }
        return stop_fn(
            cam, controller, grasp_driver, window_name, display_scale,
            _rec, _dir, g6d, p6d, teach_ctx=ctx,
        )

    return stop_dir, stop_hook

