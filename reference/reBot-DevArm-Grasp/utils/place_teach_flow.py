"""L4 interactive placement teaching (P-key drop zone, T-key trajectory replay) (D1-b + F1, 2026-12-02).

Extracted from ``utils/place_flow.py`` and upgraded with Ramer-Douglas-Peucker
(RDP) simplification + C² clamped cubic spline resampling (F1) to eliminate
hand-tremor micro-jitter during fast trajectory replay.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from utils.base_frame_grasp import _points_m, j1_reach_margin_rad
from utils.camera_utils import compose_cam_to_base_transform
from utils.dataset_recorder import read_global_cam_bgr, read_gripper_telemetry
from utils.estop import EStopAbort, check_active as _estop_check, get_active as _estop_get
from utils.grasp_flow import (
    _move_ready_g,
    _read_arm_joint_positions,
    _trace_mark,
    _wait_settle,
    get_max_joint_jerk,
    get_max_joint_vel,
)
from utils.live_ui import _estop_ctx
from utils.place_plan import (
    DropZone,
    analyze_place_depth,
    resolve_zones_path,
    save_taught_zone,
)
from utils.runtime_ctx import CameraContext, HardwareContext
from utils.safe_exit import _make_watchdog, _run_path
from utils.smooth_motion import _as_joint_vel_limits, smooth_path
from utils.teach_flow import (
    _mount_free_j1,
    _parse_teach_joints,
    _stiffen_j1_and_update_ready,
)
from utils.teach_lock import TeachKinematics, TeachLock


def _pf() -> Any:
    """Resolve ``utils.place_flow`` dynamically so monkeypatches stay active."""
    import utils.place_flow as _mod

    return _mod


def _fallback_foreground_surface_z(
    depth_mm: np.ndarray,
    K: np.ndarray,
    T_cam2base: np.ndarray,
    zone_xy_m: tuple[float, float],
    cl: Any,
) -> Optional[tuple[float, int]]:
    """Estimate local support Z from foreground visible points when ~31° cam misses ROI center."""
    mm = np.asarray(depth_mm)
    if mm.ndim != 2 or mm.size == 0:
        return None
    step = 2 if min(mm.shape) >= 240 else 1
    sub_mm = mm[::step, ::step]
    z_m = sub_mm.astype(np.float64) / 1000.0
    valid = (z_m >= float(cl.min_depth_m)) & (z_m <= float(cl.max_depth_m))
    vs_s, us_s = np.nonzero(valid)
    if len(us_s) < 120:
        return None
    us = us_s.astype(np.float64) * float(step)
    vs = vs_s.astype(np.float64) * float(step)
    pts_cam = _points_m(us, vs, z_m[vs_s, us_s], np.asarray(K, dtype=np.float64))
    T_cb = np.asarray(T_cam2base, dtype=np.float64)
    pts_base = pts_cam @ T_cb[:3, :3].T + T_cb[:3, 3]
    px, py = float(zone_xy_m[0]), float(zone_xy_m[1])
    dxy = np.hypot(pts_base[:, 0] - px, pts_base[:, 1] - py)
    r_base = np.hypot(pts_base[:, 0], pts_base[:, 1])
    fg = (dxy <= 0.28) & (r_base >= 0.14) & (pts_base[:, 2] >= -0.10) & (pts_base[:, 2] <= 0.25)
    if int(np.count_nonzero(fg)) < 120:
        return None
    p_fg = pts_base[fg]
    zlo = float(np.percentile(p_fg[:, 2], float(cl.surface_percentile) * 100.0))
    band = p_fg[p_fg[:, 2] <= zlo + 0.014]
    if len(band) >= 40 and float(np.ptp(band[:, 0])) >= 0.04 and float(np.ptp(band[:, 1])) >= 0.04:
        try:
            A = np.column_stack([band[:, 0], band[:, 1], np.ones(len(band), dtype=np.float64)])
            coef, *_ = np.linalg.lstsq(A, band[:, 2], rcond=None)
            n = np.array([-float(coef[0]), -float(coef[1]), 1.0], dtype=np.float64)
            n /= max(1e-9, float(np.linalg.norm(n)))
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(n[2])))))
            if tilt_deg <= float(cl.max_plane_tilt_deg):
                z_pred = float(coef[0] * px + coef[1] * py + coef[2])
                if -0.10 <= z_pred <= 0.25:
                    return z_pred, int(len(band))
        except Exception:
            pass
    z_band = float(np.median(band[:, 2] if len(band) >= 12 else p_fg[:, 2]))
    return z_band, int(len(p_fg))


def teach_drop_zone_key_p(
    place_state: Optional[Any],
    *,
    wrist_cam: Any,
    controller: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any = None,
    need_ready: bool,
    j1_soft_active: bool,
    j1_teach_session: Any,
    q_ready_orig: Any,
    ready_override_data: Optional[dict[str, Any]],
    max_reach: float = 0.65,
    j1_limits: tuple[float, float] = (-2.8, 2.8),
    j1_margin_rad: float = 0.14,
    window_name: str = "Main - Ordinary Grasp",
    display_scale: float = 0.5,
    project_root: Optional[Path] = None,
    ops: Any = None,
    K: Optional[np.ndarray] = None,
    T_hand_eye: Optional[np.ndarray] = None,
    log: Callable[[str], None] = print,
    hw_ctx: Optional[HardwareContext] = None,
    cam_ctx: Optional[CameraContext] = None,
) -> dict[str, Any]:
    """P-key interactive drop-zone center/surface teaching with JSON persistence."""
    if hw_ctx is not None:
        controller = hw_ctx.controller
        grasp_driver = hw_ctx.grasp_driver
        ready_cfg = hw_ctx.ready_cfg
        grasp_cfg = hw_ctx.grasp_cfg
        j1lead_cfg = hw_ctx.j1lead_cfg
    if cam_ctx is not None:
        wrist_cam = cam_ctx.cam
        K = cam_ctx.K
        T_hand_eye = cam_ctx.T_hand_eye

    pf = _pf()
    out = {
        "saved": False,
        "zone": None,
        "j1_soft_active": j1_soft_active,
        "j1_teach_session": j1_teach_session,
        "q_ready_orig": q_ready_orig,
        "j1_soft_start_t": 0.0,
        "ready_override_data": ready_override_data,
    }
    if place_state is None:
        log("[P] 抓放模式未启用（请加 --place）")
        return out
    if need_ready:
        log("[P] 机械臂不在待命位——先按 G 回 ready 再教示放置位")
        return out
    if controller is None or grasp_driver is None:
        log("[P] 机械臂未连接——无法教示放置位")
        return out

    stiffen_fn = getattr(ops, "stiffen_j1_and_update_ready", _stiffen_j1_and_update_ready)
    mount_fn = getattr(ops, "mount_free_j1", _mount_free_j1)
    estop_ctx_fn = getattr(ops, "estop_ctx", _estop_ctx)
    move_ready_g_fn = getattr(ops, "move_ready_g", _move_ready_g)
    cv = getattr(ops, "cv2", cv2)

    zone_names = list(place_state.active_zones.keys())
    cur_name = place_state.forced_zone or place_state.place_cfg.default_zone
    z_idx = zone_names.index(cur_name) if cur_name in zone_names else 0
    teach_session: Optional[TeachLock] = None
    table_z_m = float(grasp_cfg.get("table_z_m", 0.0))

    try:
        if j1_soft_active:
            ovr, ok = stiffen_fn(
                j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig,
            )
            if ok:
                ready_override_data = ovr
            j1_soft_active = False
            j1_teach_session = None

        estop_ctx_fn("P: teach drop zone")
        if hasattr(grasp_driver, "_model") and hasattr(grasp_driver, "_arm_group"):
            from reBotArm_control_py.actuator import load_gravity_compensation_config
            n = int(getattr(controller, "_n", 6))
            kin = TeachKinematics.for_arm(grasp_driver._model, n)
            lo = np.asarray(grasp_driver._model.lowerPositionLimit[:n], dtype=np.float64).copy()
            hi = np.asarray(grasp_driver._model.upperPositionLimit[:n], dtype=np.float64).copy()
            teach_session = TeachLock(
                n_joints=n,
                kin=kin,
                hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
                hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
                params=load_gravity_compensation_config("velocity_lock"),
                teach_mask=np.asarray(_parse_teach_joints("j1,j2,j3,j4,j5,j6"), dtype=bool),
                joint_names=tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
                joint_lo=lo,
                joint_hi=hi,
                joint_limits_rad=(lo, hi),
                fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                jaw_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
                table_z_fn=lambda _x, _y, _tz=table_z_m: _tz,
                timeout_s=60.0,
                log=log,
            )
            grasp_driver.attach_teach_lock(teach_session)
            teach_session.request_begin()

        wall_override_m: dict[str, float] = {}
        wall_restore_m: dict[str, float] = {}
        log(
            f"[P] 拖动手臂将夹爪中心移至托盘 [{zone_names[z_idx]}] 上方："
            "Tab=切换托盘  W=围墙/无墙  Enter=保存并回 ready  Esc=取消"
        )
        while True:
            _estop_check()
            if wrist_cam is not None:
                c_bgr, _ = wrist_cam.get_frame()
                if c_bgr is not None:
                    vis = c_bgr.copy()
                    z_cur = zone_names[z_idx]
                    z_wall = wall_override_m.get(z_cur, float(place_state.active_zones[z_cur].tray_wall_m))
                    cv.putText(
                        vis,
                        f"TEACH PLACE [{z_cur}] wall={z_wall * 1000.0:.0f}mm  Tab=switch W=wall/free Enter=save Esc=cancel",
                        (10, 32), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2,
                    )
                    if display_scale != 1.0:
                        vis = cv.resize(vis, None, fx=display_scale, fy=display_scale,
                                        interpolation=cv.INTER_AREA)
                    cv.imshow(window_name, vis)
            k = cv.waitKey(30) & 0xFF
            if k == 9 and len(zone_names) > 1:
                z_idx = (z_idx + 1) % len(zone_names)
                log(f"[P] 切换教示托盘 -> {zone_names[z_idx]}")
            elif k in (ord("w"), ord("W")):
                z_cur = zone_names[z_idx]
                cur_wall = wall_override_m.get(z_cur, float(place_state.active_zones[z_cur].tray_wall_m))
                if cur_wall <= 1e-9:
                    new_wall = float(wall_restore_m.get(z_cur, 0.035))
                    wall_override_m[z_cur] = new_wall
                    log(f"[P] {z_cur} 恢复围墙托盘 wall={new_wall * 1000.0:.0f}mm")
                else:
                    wall_restore_m[z_cur] = cur_wall
                    wall_override_m[z_cur] = 0.0
                    log(f"[P] {z_cur} 切换为无围墙平面放置区 wall=0mm")
            elif k in (27, ord("q"), ord("Q")):
                if teach_session is not None and teach_session.active:
                    teach_session.request_abort("esc")
                log("[P] 已取消托盘教示")
                break
            elif k in (13, 10):
                if teach_session is not None and teach_session.active:
                    ans = teach_session.request_finish()
                    if ans == "not_locked":
                        log("[P] 手臂仍在移动，请松手静止后再按 Enter")
                        continue
                    deadline = time.monotonic() + float(getattr(teach_session, "_transition_duration", 0.5)) + 1.5
                    while teach_session.active and time.monotonic() < deadline:
                        time.sleep(0.01)
                    grasp_driver.attach_teach_lock(None)
                    teach_session = None

                T_tcp = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64)
                px, py = float(T_tcp[0, 3]), float(T_tcp[1, 3])
                reach = math.hypot(px, py)
                margin = j1_reach_margin_rad((px, py), float(j1_limits[0]), float(j1_limits[1]))
                if (max_reach > 0.0 and reach > max_reach) or reach < 0.12 or margin < j1_margin_rad:
                    log(
                        f"[P][WARN] 当前位置 xy=({px:+.3f},{py:+.3f}) r={reach:.3f}m "
                        f"J1_margin={math.degrees(margin):.1f}° 超出可达范围，未保存"
                    )
                    break

                zname = zone_names[z_idx]
                old_z = place_state.active_zones[zname]
                taught_wall_m = float(wall_override_m.get(zname, float(old_z.tray_wall_m)))
                probe_z = replace(old_z, xy_base_m=(px, py), tray_wall_m=taught_wall_m, source="taught")
                measured_surface_z = old_z.surface_z_m
                if (
                    getattr(old_z, "kind", "tray") != "cylinder_container"
                    and wrist_cam is not None and K is not None and T_hand_eye is not None
                ):
                    try:
                        _cteach, dteach = pf._read_latest_wrist_frame(wrist_cam)
                        if dteach is not None:
                            K_arr = np.asarray(K, dtype=np.float64)
                            T_cam2base_teach = compose_cam_to_base_transform(T_tcp, np.asarray(T_hand_eye, dtype=np.float64), cfg)
                            dec = analyze_place_depth(
                                dteach,
                                K_arr,
                                T_cam2base_teach,
                                probe_z,
                                place_cfg=place_state.place_cfg,
                                preferred_xy_m=(px, py),
                                surface_hint_z_m=None,
                            )
                            if dec.z_surface_m is not None and dec.coverage >= place_state.place_cfg.closed_loop.min_coverage:
                                measured_surface_z = float(dec.z_surface_m)
                                log(f"[P] 腕部深度示教表面高度 z_surface={measured_surface_z:+.4f}m coverage={dec.coverage:.2f}")
                            else:
                                fg = _fallback_foreground_surface_z(
                                    dteach, K_arr, T_cam2base_teach, (px, py), place_state.place_cfg.closed_loop,
                                )
                                if fg is not None:
                                    measured_surface_z = float(fg[0])
                                    log(
                                        f"[P] 正下方视场覆盖不足({dec.coverage:.2f})，启用前景桌面拟合 "
                                        f"z_surface={measured_surface_z:+.4f}m pts={fg[1]}"
                                    )
                                else:
                                    log(
                                        "[P][WARN] 腕部深度表面高度不可信（前景桌面点不足，建议后退约 15 cm 再按 Enter 重试），"
                                        "保留原 surface_z_m（未写死 0）"
                                    )
                    except Exception as exc:
                        log(f"[P][WARN] 表面高度示教测量失败（{exc}），保留原 surface_z_m")
                new_z = DropZone(
                    name=old_z.name,
                    xy_base_m=(px, py),
                    tray_wall_m=taught_wall_m,
                    tray_bottom_m=old_z.tray_bottom_m,
                    exclude_radius_m=old_z.exclude_radius_m,
                    exclude_half_xy_m=old_z.exclude_half_xy_m,
                    grid_shape=old_z.grid_shape,
                    slot_spacing_m=old_z.slot_spacing_m,
                    yaw_rad=old_z.yaw_rad,
                    match_keywords=old_z.match_keywords,
                    source="taught",
                    surface_z_m=measured_surface_z,
                    kind=getattr(old_z, "kind", "tray"),
                    container_radius_m=getattr(old_z, "container_radius_m", None),
                    container_height_m=getattr(old_z, "container_height_m", None),
                )
                zones_path = resolve_zones_path(place_state.place_cfg.zones_file, project_root)
                saved_to = save_taught_zone(zones_path, new_z)
                place_state.active_zones[zname] = new_z
                place_state.slot_counts[zname] = 0
                out["saved"] = True
                out["zone"] = zname
                surf_txt = "None" if new_z.surface_z_m is None else f"{new_z.surface_z_m:+.4f}m"
                log(
                    f"[P] 放置区 [{zname}] 已更新 xy=({px:+.3f},{py:+.3f})m "
                    f"wall={new_z.tray_wall_m * 1000.0:.0f}mm surface_z={surf_txt} -> {saved_to}"
                )
                break

        if teach_session is not None:
            deadline = time.monotonic() + 2.0
            while teach_session.active and time.monotonic() < deadline:
                time.sleep(0.01)
            grasp_driver.attach_teach_lock(None)
            teach_session = None

        if not need_ready:
            move_ready_g_fn(
                controller, grasp_driver, ready_cfg, j1lead_cfg,
                max_joint_jerk=get_max_joint_jerk(cfg),
            )
    finally:
        if teach_session is not None and grasp_driver is not None:
            grasp_driver.attach_teach_lock(None)
        estop_ctx_fn("idle (live view)")
        if not need_ready:
            j1_teach_session, q_ready_orig, j1_soft_start_t = mount_fn(
                controller, grasp_driver, grasp_cfg, log=log,
            )
            j1_soft_active = True
            out["j1_soft_start_t"] = j1_soft_start_t

    out.update(
        j1_soft_active=j1_soft_active,
        j1_teach_session=j1_teach_session,
        q_ready_orig=q_ready_orig,
        ready_override_data=ready_override_data,
    )
    return out


def _rdp_simplify_nd(poly: np.ndarray, eps: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker simplification in N-D joint L2 norm."""
    n = len(poly)
    if n <= 2 or eps <= 0.0:
        return poly
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        a = poly[lo]
        ab = poly[hi] - a
        ab_norm2 = float(np.dot(ab, ab))
        seg = poly[lo + 1:hi] - a
        if ab_norm2 <= 1e-18:
            dists = np.linalg.norm(seg, axis=1)
        else:
            t = np.clip((seg @ ab) / ab_norm2, 0.0, 1.0)
            proj = t[:, None] * ab[None, :]
            dists = np.linalg.norm(seg - proj, axis=1)
        rel_idx = int(np.argmax(dists))
        if float(dists[rel_idx]) > eps:
            split = lo + 1 + rel_idx
            keep[split] = True
            stack.append((lo, split))
            stack.append((split, hi))
    return poly[keep]


_N6_PLANNER_CACHE: dict[int, Any] = {}


def _get_n6_cpp_planner(n_joints: int) -> Any:
    cached = _N6_PLANNER_CACHE.get(int(n_joints))
    if cached is not None:
        return cached
    from utils import cpp_backend as _cppb
    if not _cppb.is_available() or not _cppb.planner_has("plan_multi_waypoint_c2"):
        raise RuntimeError(
            "use_cpp=True requested for resample_taught_joint_trajectory, "
            "but cpp_core._rebot_cpp_core lacks plan_multi_waypoint_c2"
        )
    from cpp_core import _rebot_cpp_core as C
    from reBotArm_control_py.kinematics.robot_model import _resolve_urdf, get_end_effector_frame
    urdf_path, _ = _resolve_urdf(None)
    core = C.IkPlannerCore(str(urdf_path), str(get_end_effector_frame()), int(n_joints), {}, 0.0)
    _N6_PLANNER_CACHE[int(n_joints)] = core
    return core


def resample_taught_joint_trajectory(
    q_samples: Sequence[np.ndarray],
    *,
    max_joint_vel: Any,
    max_joint_jerk: Any = None,
    vel_scale: float = 1.45,
    dt: float = 0.01,
    min_step_rad: float = 0.004,
    min_duration_s: float = 0.45,
    smooth_sigma: float = 1.5,
    rdp_eps_rad: float = 0.006,
    use_cpp: bool = False,
    cpp_planner: Any = None,
) -> np.ndarray:
    """Resample a hand-guided joint path into a fast, minimum-jerk C2 trajectory.

    Deduplicates pause stalls below ``min_step_rad``, simplifies micro-tremors via
    RDP (``rdp_eps_rad``) while pinning exact endpoints, fits a C2 clamped
    cubic spline along normalized joint arc-length, and evaluates with a quintic
    time law ``u(t) = 10t^3 - 15t^4 + 6t^5`` honoring per-joint velocity & jerk
    bounds. ``use_cpp=True`` dispatches to ``IkPlannerCore.plan_multi_waypoint_c2``.
    """
    arr = np.asarray(list(q_samples), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("q_samples must be (N >= 2, D) finite joint samples")
    if not np.all(np.isfinite(arr)):
        raise ValueError("q_samples must contain only finite numbers")
    dt_f = float(dt)
    if not math.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt must be positive finite, got {dt!r}")

    n_joints = arr.shape[1]

    def _expand_lim_any(val: Any) -> np.ndarray:
        if isinstance(val, (int, float, np.number)) and not isinstance(val, (bool, np.bool_)):
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"limit must be positive finite, got {val!r}")
            return np.full(n_joints, fval, dtype=np.float64)
        return _as_joint_vel_limits(val, n_joints)

    if use_cpp:
        planner = cpp_planner if cpp_planner is not None else _get_n6_cpp_planner(n_joints)
        if not hasattr(planner, "plan_multi_waypoint_c2"):
            raise RuntimeError("cpp_planner lacks plan_multi_waypoint_c2")
        v_vec = _expand_lim_any(max_joint_vel)
        j_vec = _expand_lim_any(max_joint_jerk) if max_joint_jerk is not None else None
        out = planner.plan_multi_waypoint_c2(
            arr,
            {
                "dt": dt_f,
                "max_vel": v_vec,
                "vel_scale": float(vel_scale),
                "min_step_rad": float(min_step_rad),
                "rdp_eps_rad": float(rdp_eps_rad),
                "smooth_sigma": float(smooth_sigma),
                "min_duration_s": float(min_duration_s),
                "has_jerk_cap": j_vec is not None,
                "jerk_cap": j_vec,
                "stretch_iters": 4,
                "enforce_limits_gate": False,
                "check_clearance": False,
            },
        )
        if not out.get("ok"):
            raise RuntimeError(f"plan_multi_waypoint_c2 failed: {out.get('reason')}")
        return np.ascontiguousarray(out["Q"], dtype=np.float64)

    q_start = arr[0].copy()
    q_end = arr[-1].copy()

    kept: list[np.ndarray] = [q_start]
    for pt in arr[1:-1]:
        if float(np.linalg.norm(pt - kept[-1])) >= float(min_step_rad):
            kept.append(pt.copy())
    kept.append(q_end)
    poly = np.vstack(kept)

    if len(poly) >= 3 and float(rdp_eps_rad) > 0.0:
        poly = _rdp_simplify_nd(poly, float(rdp_eps_rad))
        poly[0] = q_start
        poly[-1] = q_end

    if len(poly) >= 4 and float(smooth_sigma) > 0.0:
        pad = np.vstack([np.repeat(poly[:1], 3, axis=0), poly, np.repeat(poly[-1:], 3, axis=0)])
        pad_sm = smooth_path(pad, float(smooth_sigma))
        poly = pad_sm[3:-3]
        poly[0] = q_start
        poly[-1] = q_end

    # Deduplicate any nearly-coincident interior knots after smoothing so s_norm is strictly increasing.
    if len(poly) >= 3:
        dedup_pts = [poly[0]]
        for pt in poly[1:-1]:
            if float(np.linalg.norm(pt - dedup_pts[-1])) > 1e-7:
                dedup_pts.append(pt)
        if float(np.linalg.norm(poly[-1] - dedup_pts[-1])) <= 1e-7 and len(dedup_pts) >= 2:
            dedup_pts[-1] = q_end
        else:
            dedup_pts.append(q_end)
        poly = np.vstack(dedup_pts)
        poly[0] = q_start
        poly[-1] = q_end

    diffs = np.diff(poly, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)
    s_knots = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_len = float(s_knots[-1])
    if total_len <= 1e-6:
        n_pts = max(2, int(math.ceil(float(min_duration_s) / dt_f)) + 1)
        return np.repeat(q_start[None, :], n_pts, axis=0)
    s_norm = s_knots / total_len

    def _expand_lim(val: Any) -> np.ndarray:
        if isinstance(val, (int, float, np.number)) and not isinstance(val, (bool, np.bool_)):
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"limit must be positive finite, got {val!r}")
            return np.full(n_joints, fval, dtype=np.float64)
        return _as_joint_vel_limits(val, n_joints)

    v_lim = _expand_lim(max_joint_vel) * max(0.1, float(vel_scale))
    v_lim = np.maximum(v_lim, 1e-4)

    use_spline = len(poly) >= 3 and bool(np.all(np.diff(s_norm) > 1e-9))
    cs = CubicSpline(s_norm, poly, axis=0, bc_type="clamped") if use_spline else None

    mask_nz = seg_len > 1e-8
    if np.any(mask_nz):
        seg_ds = np.maximum(seg_len[mask_nz] / total_len, 1e-4)[:, None]
        slope_joint = np.max(np.abs(diffs[mask_nz]) / seg_ds, axis=0)
    else:
        slope_joint = np.abs(q_end - q_start)

    if cs is not None:
        u_probe = np.linspace(0.0, 1.0, max(101, 4 * len(poly)))
        spline_slope = np.max(np.abs(cs(u_probe, 1)), axis=0)
        slope_joint = np.maximum(slope_joint, spline_slope)

    dur = float(min_duration_s)
    dur = max(dur, float(np.max(1.875 * slope_joint / v_lim)))
    if max_joint_jerk is not None:
        j_lim = _expand_lim(max_joint_jerk) * max(0.1, float(vel_scale))
        j_lim = np.maximum(j_lim, 1e-4)
        dur_j = float(np.max(np.cbrt(60.0 * slope_joint / j_lim)))
        dur = max(dur, dur_j)

    def _eval_at_dur(T_dur: float) -> np.ndarray:
        n_steps = max(2, int(math.ceil(T_dur / dt_f)) + 1)
        tau = np.linspace(0.0, 1.0, n_steps)
        u = tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau ** 2)
        if cs is not None:
            q_out = np.asarray(cs(u), dtype=np.float64)
        else:
            q_out = np.column_stack([np.interp(u, s_norm, poly[:, j]) for j in range(n_joints)])
        q_out[0] = q_start
        q_out[-1] = q_end
        return q_out

    Q = _eval_at_dur(dur)
    for _ in range(4):
        if len(Q) < 2:
            break
        v_peak = np.max(np.abs(np.diff(Q, axis=0)) / dt_f, axis=0)
        ratio = float(np.max(v_peak / v_lim))
        if ratio <= 1.0 + 1e-6:
            break
        dur *= ratio * 1.02
        Q = _eval_at_dur(dur)
    return np.ascontiguousarray(Q, dtype=np.float64)


def _save_taught_place_trajectory(path: Path, q_samples: np.ndarray, *, target_class: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "rebotrs-place-teach-traj-1",
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_class": str(target_class or ""),
        "n_samples": int(len(q_samples)),
        "q_samples_rad": np.asarray(q_samples, dtype=np.float64).tolist(),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def teach_and_replay_place_key_t(
    *,
    wrist_cam: Any,
    controller: Any,
    grasp_driver: Any,
    cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    j1lead_cfg: Any = None,
    need_ready: bool,
    j1_soft_active: bool,
    j1_teach_session: Any,
    q_ready_orig: Any,
    ready_override_data: Optional[dict[str, Any]],
    target_class: str = "",
    global_cam_session: Any = None,
    dataset_recorder: Any = None,
    window_name: str = "Main - Ordinary Grasp",
    display_scale: float = 0.5,
    project_root: Optional[Path] = None,
    ops: Any = None,
    K: Optional[np.ndarray] = None,
    T_hand_eye: Optional[np.ndarray] = None,
    log: Callable[[str], None] = print,
    hw_ctx: Optional[HardwareContext] = None,
    cam_ctx: Optional[CameraContext] = None,
) -> dict[str, Any]:
    """T-key compliant hand-guided placement demo -> return ready -> fast replay + drop."""
    if hw_ctx is not None:
        controller = hw_ctx.controller
        grasp_driver = hw_ctx.grasp_driver
        ready_cfg = hw_ctx.ready_cfg
        grasp_cfg = hw_ctx.grasp_cfg
        j1lead_cfg = hw_ctx.j1lead_cfg
    if cam_ctx is not None:
        wrist_cam = cam_ctx.cam
        K = cam_ctx.K
        T_hand_eye = cam_ctx.T_hand_eye
        global_cam_session = cam_ctx.global_cam_session

    pf = _pf()
    out: dict[str, Any] = {
        "saved": False,
        "replayed": False,
        "opened": False,
        "episode_id": None,
        "traj_file": None,
        "j1_soft_active": j1_soft_active,
        "j1_teach_session": j1_teach_session,
        "q_ready_orig": q_ready_orig,
        "j1_soft_start_t": 0.0,
        "ready_override_data": ready_override_data,
    }
    if need_ready:
        log("[T] 机械臂不在待命位——先抓回/回到 ready 再按 T 示教放入")
        return out
    if controller is None or grasp_driver is None:
        log("[T] 机械臂未连接——无法示教放入轨迹")
        return out

    stiffen_fn = getattr(ops, "stiffen_j1_and_update_ready", _stiffen_j1_and_update_ready)
    mount_fn = getattr(ops, "mount_free_j1", _mount_free_j1)
    estop_ctx_fn = getattr(ops, "estop_ctx", _estop_ctx)
    move_ready_g_fn = getattr(ops, "move_ready_g", _move_ready_g)
    read_q_fn = getattr(ops, "read_arm_joint_positions", _read_arm_joint_positions)
    run_path_fn = getattr(ops, "run_path", _run_path)
    wait_settle_fn = getattr(ops, "wait_settle", _wait_settle)
    cv = getattr(ops, "cv2", cv2)

    mjv = get_max_joint_vel(cfg)
    mjk = get_max_joint_jerk(cfg)
    mon = (cfg.get("estop") or {}).get("monitor") or {}
    track_err_rad = math.radians(float(mon.get("track_err_deg", 12.0)))
    track_hold_s = float(mon.get("track_hold_s", 0.25))
    stop_s = float(((cfg.get("robot") or {}).get("motion_smoothing") or {}).get("stop_decel_s", 0.15))

    rec_active = bool(dataset_recorder is not None and getattr(dataset_recorder, "enabled", False))
    episode_id: Optional[str] = None
    ep_start_mono: Optional[float] = None
    teach_session: Optional[TeachLock] = None
    table_z_m = float(grasp_cfg.get("table_z_m", 0.0))
    q_samples: list[np.ndarray] = []
    ep_closed = False

    def _finish_ep(ok: bool, *, failure_code: Optional[str] = None, abort_reason: Optional[str] = None, place_outcome: Optional[dict[str, Any]] = None) -> None:
        nonlocal ep_closed
        if not episode_id or ep_closed or dataset_recorder is None:
            return
        ep_closed = True
        trace_dump_fn = None
        if ep_start_mono is not None:
            tr = getattr(grasp_driver, "_trace", None)
            if tr is not None and getattr(tr, "enabled", False) is True and callable(getattr(tr, "dump", None)):
                _since = float(ep_start_mono)
                trace_dump_fn = lambda dst, _tr=tr, _s=_since: _tr.dump(dst, since_t_mono=_s)
        try:
            dataset_recorder.end_episode(
                episode_id,
                ok=ok,
                failure_code=failure_code,
                abort_reason=abort_reason,
                target_class=target_class or None,
                place_outcome=place_outcome,
                trace_dump_fn=trace_dump_fn,
            )
        except Exception as exc:
            log(f"[Dataset][WARN] end_episode({episode_id}) 失败: {exc}")

    def _exec_q_path(Q: np.ndarray, label: str, phase: str) -> bool:
        stream = getattr(controller, "_smooth_stream", None)
        wd = _make_watchdog(controller, grasp_driver, _estop_get(), track_err_rad, track_hold_s, stream)
        reason = run_path_fn(controller, grasp_driver, np.asarray(Q, dtype=np.float64), wd, stop_s, label)
        if reason is not None:
            log(f"[T][WARN] {label} 执行中止: {reason}")
            return False
        if episode_id and dataset_recorder is not None and wrist_cam is not None:
            try:
                _cb, _dm = pf._read_latest_wrist_frame(wrist_cam)
                _qm = np.asarray(read_q_fn(controller), dtype=np.float64)
                _tcp = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64) if hasattr(grasp_driver, "get_tcp_pose") else None
                _tcb = (
                    compose_cam_to_base_transform(_tcp, np.asarray(T_hand_eye, dtype=np.float64), cfg)
                    if (_tcp is not None and T_hand_eye is not None) else None
                )
                _gb = read_global_cam_bgr(global_cam_session)
                _gp, _gt, _gs = read_gripper_telemetry(grasp_driver)
                dataset_recorder.push_demo_frame(
                    episode_id,
                    color_bgr=_cb,
                    depth_mm=_dm,
                    global_bgr=_gb,
                    q_meas=_qm,
                    tcp_mat4=_tcp,
                    T_cam2base=_tcb,
                    grip_pos=_gp,
                    grip_target=_gt,
                    grip_state=_gs,
                    gripper_open=(phase == "exit"),
                    phase=phase,
                )
            except Exception:
                pass
        return True

    try:
        if j1_soft_active:
            ovr, ok = stiffen_fn(
                j1_teach_session, controller, grasp_driver, cfg, ready_cfg, q_ready_orig,
            )
            if ok:
                ready_override_data = ovr
            j1_soft_active = False
            j1_teach_session = None

        if rec_active:
            try:
                ep_start_mono = time.monotonic()
                episode_id = dataset_recorder.begin_episode(
                    task_mode="place_teach",
                    target_class=target_class,
                    extra_meta={"mode": "place_teach"},
                )
                out["episode_id"] = episode_id
            except Exception as exc:
                log(f"[Dataset][WARN] begin_episode(place_teach) 失败: {exc}")
                episode_id = None

        estop_ctx_fn("T: teach place trajectory")
        q0 = np.asarray(read_q_fn(controller), dtype=np.float64).ravel()[:6]
        q_samples.append(q0.copy())

        if hasattr(grasp_driver, "_model") and hasattr(grasp_driver, "_arm_group"):
            from reBotArm_control_py.actuator import load_gravity_compensation_config
            n = int(getattr(controller, "_n", 6))
            kin = TeachKinematics.for_arm(grasp_driver._model, n)
            lo = np.asarray(grasp_driver._model.lowerPositionLimit[:n], dtype=np.float64).copy()
            hi = np.asarray(grasp_driver._model.upperPositionLimit[:n], dtype=np.float64).copy()
            teach_session = TeachLock(
                n_joints=n,
                kin=kin,
                hold_kp=np.asarray(grasp_driver._arm_group._mit_kp, dtype=np.float64),
                hold_kd=np.asarray(grasp_driver._arm_group._mit_kd, dtype=np.float64),
                params=load_gravity_compensation_config("velocity_lock"),
                teach_mask=np.asarray(_parse_teach_joints("j1,j2,j3,j4,j5,j6"), dtype=bool),
                joint_names=tuple(jc.name for jc in grasp_driver._arm_group._jcfgs),
                joint_lo=lo,
                joint_hi=hi,
                joint_limits_rad=(lo, hi),
                fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
                jaw_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
                table_z_fn=lambda _x, _y, _tz=table_z_m: _tz,
                timeout_s=90.0,
                log=log,
            )
            grasp_driver.attach_teach_lock(teach_session)
            teach_session.request_begin()

        log(
            "[T] 已进入全关节柔顺放入示教：手拖机械臂将木块放入目标位置 -> "
            "按 Enter 完成示教（将退回 ready 并快速复现放入开爪），按 Esc 取消"
        )
        t_last_sample = 0.0
        t_last_demo = 0.0
        confirmed = False
        while True:
            _estop_check()
            now = time.monotonic()
            c_bgr, d_mm = pf._read_latest_wrist_frame(wrist_cam) if wrist_cam is not None else (None, None)
            if now - t_last_sample >= 0.035:
                t_last_sample = now
                try:
                    q_cur = np.asarray(read_q_fn(controller), dtype=np.float64).ravel()[:6]
                    q_samples.append(q_cur.copy())
                except Exception:
                    q_cur = None
                if episode_id and dataset_recorder is not None and (now - t_last_demo >= 0.065) and q_cur is not None:
                    t_last_demo = now
                    try:
                        _tcp = np.asarray(grasp_driver.get_tcp_pose(), dtype=np.float64) if hasattr(grasp_driver, "get_tcp_pose") else None
                        _tcb = (
                            compose_cam_to_base_transform(_tcp, np.asarray(T_hand_eye, dtype=np.float64), cfg)
                            if (_tcp is not None and T_hand_eye is not None) else None
                        )
                        _gb = read_global_cam_bgr(global_cam_session)
                        _gp, _gt, _gs = read_gripper_telemetry(grasp_driver)
                        dataset_recorder.push_demo_frame(
                            episode_id,
                            color_bgr=c_bgr,
                            depth_mm=d_mm,
                            global_bgr=_gb,
                            q_meas=q_cur,
                            tcp_mat4=_tcp,
                            T_cam2base=_tcb,
                            grip_pos=_gp,
                            grip_target=_gt,
                            grip_state=_gs,
                            gripper_open=False,
                            phase="teach",
                            t_mono=now,
                        )
                    except Exception:
                        pass

            if c_bgr is not None:
                vis = c_bgr.copy()
                cv.putText(
                    vis,
                    f"TEACH PLACE [pts={len(q_samples)}] Enter=replay+drop Esc=cancel",
                    (10, 32), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2,
                )
                if display_scale != 1.0:
                    vis = cv.resize(vis, None, fx=display_scale, fy=display_scale, interpolation=cv.INTER_AREA)
                cv.imshow(window_name, vis)

            k = cv.waitKey(20) & 0xFF
            if k in (27, ord("q"), ord("Q")):
                if teach_session is not None and teach_session.active:
                    teach_session.request_abort("esc")
                log("[T] 已取消放入轨迹示教（不松爪，退回 ready）")
                _finish_ep(False, abort_reason="esc")
                break
            if k in (13, 10):
                if teach_session is not None and teach_session.active:
                    ans = teach_session.request_finish()
                    if ans == "not_locked":
                        log("[T] 手臂仍在移动，请扶稳静止后再按 Enter")
                        continue
                    deadline = time.monotonic() + float(getattr(teach_session, "_transition_duration", 0.5)) + 1.5
                    while teach_session.active and time.monotonic() < deadline:
                        time.sleep(0.01)
                confirmed = True
                break

        if teach_session is not None:
            grasp_driver.attach_teach_lock(None)
            teach_session = None

        if not confirmed:
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
            return out

        q_end = np.asarray(read_q_fn(controller), dtype=np.float64).ravel()[:6]
        q_samples.append(q_end.copy())
        q_arr = np.asarray(q_samples, dtype=np.float64)

        base_dir = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[1]
        saved_path = _save_taught_place_trajectory(base_dir / "config" / "place_teach_traj.json", q_arr, target_class=target_class)
        out["saved"] = True
        out["traj_file"] = str(saved_path)
        log(f"[T] 示教轨迹已保存（{len(q_arr)} 采样点 -> {saved_path}），正在退回 ready...")

        estop_ctx_fn("T: return ready before fast replay")
        _trace_mark(grasp_driver, "place_teach_back_ready", raw_pts=int(len(q_arr)))
        if len(q_arr) >= 2:
            Q_back = resample_taught_joint_trajectory(
                q_arr[::-1], max_joint_vel=mjv, max_joint_jerk=mjk, vel_scale=1.35,
            )
            back_ok = _exec_q_path(Q_back, "place-teach-back-ready", "return_ready")
        else:
            back_ok = False
        if not back_ok:
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)

        estop_ctx_fn("T: fast replay taught placement")
        Q_fwd = resample_taught_joint_trajectory(
            q_arr, max_joint_vel=mjv, max_joint_jerk=mjk, vel_scale=1.45,
        )
        replay_dur_s = round((len(Q_fwd) - 1) * 0.01, 3)
        _trace_mark(grasp_driver, "place_teach_replay", pts=int(len(Q_fwd)), dur_s=replay_dur_s)
        log(f"[T] 从 ready 出发按示教轨迹快速放入（{len(Q_fwd)} 点, {replay_dur_s:.2f} s）...")
        if not _exec_q_path(Q_fwd, "place-teach-replay", "replay_fwd"):
            log("[T][WARN] 轨迹复现中止，不松爪，退回 ready")
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)
            _finish_ep(False, failure_code="ik_or_plan_fail")
            return out
        out["replayed"] = True

        wait_settle_fn(0.08)
        estop_ctx_fn("T: open gripper after replay")
        _trace_mark(grasp_driver, "place_teach_release")
        grasp_driver.open_gripper()
        out["opened"] = True
        wait_settle_fn(0.15)

        estop_ctx_fn("T: exit to ready")
        _trace_mark(grasp_driver, "place_teach_exit")
        Q_exit = resample_taught_joint_trajectory(
            q_arr[::-1], max_joint_vel=mjv, max_joint_jerk=mjk, vel_scale=1.50,
        )
        if not _exec_q_path(Q_exit, "place-teach-exit", "exit"):
            move_ready_g_fn(controller, grasp_driver, ready_cfg, j1lead_cfg, max_joint_jerk=mjk)

        _finish_ep(
            True,
            place_outcome={
                "mode": "place_teach",
                "n_raw_pts": int(len(q_arr)),
                "replay_pts": int(len(Q_fwd)),
                "replay_dur_s": replay_dur_s,
            },
        )
        log(f"[T] 示教轨迹快速放入并回 ready 完成（{replay_dur_s:.2f} s）")
    except EStopAbort:
        if teach_session is not None and grasp_driver is not None:
            grasp_driver.attach_teach_lock(None)
        _finish_ep(False, abort_reason="estop")
        raise
    finally:
        if teach_session is not None and grasp_driver is not None:
            grasp_driver.attach_teach_lock(None)
        if not ep_closed and episode_id:
            _finish_ep(False, failure_code="unknown")
        estop_ctx_fn("idle (live view)")
        if not need_ready:
            j1_teach_session, q_ready_orig, j1_soft_start_t = mount_fn(
                controller, grasp_driver, grasp_cfg, log=log,
            )
            j1_soft_active = True
            out["j1_soft_start_t"] = j1_soft_start_t

    out.update(
        j1_soft_active=j1_soft_active,
        j1_teach_session=j1_teach_session,
        q_ready_orig=q_ready_orig,
        ready_override_data=ready_override_data,
    )
    return out
