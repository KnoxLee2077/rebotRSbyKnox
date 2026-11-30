"""L4 orchestration helpers extracted from scripts/main.py::main().

Pure structural modularisation for ``--side`` (preplan / j1_aim_direct /
continuous_retarget), S6 visual servo hook wiring, and read-only
continuous observation setup. Zero hardware-behaviour changes and zero
mutable module globals: all mocks/hooks from ``scripts/main.py`` are
received explicitly so test monkeypatches on ``scripts.main.*`` apply
identically.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import select
import time
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from utils.attitude_candidates import (
    apply_side_preset,
    compute_direct_landing_backoff_m,
    parse_attitude_config,
)
from utils.base_frame_grasp import (
    build_base_frame_grasp,
    filter_grasps_within_reach,
    fingertip_floor_drop_m,
    j1_needed_rad,
    j1_reach_margin_rad,
    make_controller_ik_check,
    measure_local_table_z,
    observe_pose_for,
    palm_housing_floor_drop_m,
    plane_height_at,
    reassociate_grasp_base_xy,
    select_grasp_within_reach,
    side_observe_pose_for,
)
from utils.continuous_obs import ContinuousObsRecorder
from utils.estop import EStopAbort
from utils.grasp_flow import (
    _reobserve_public,
    get_max_joint_jerk,
    get_max_joint_vel,
    parse_descend_ease_out_alpha,
    parse_descend_lin_vel_m_s,
    parse_descend_min_duration_s,
    parse_settle_s,
    parse_side_descend,
    parse_side_descend_scales,
    parse_to_pregrasp_lin_vel_m_s,
    parse_to_pregrasp_scales,
)
from utils.grasp_retry import FULL_OPEN_M, parse_retry_config, plan_jaw_opening
from utils.transforms import pose6d_to_mat4
from utils.visual_servo import (
    ServoAbort,
    ServoConfig,
    ServoConfigError,
    ServoContext,
    ServoLogger,
    Termination,
)

_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _side_stdin_poll() -> Optional[str]:
    """Non-blocking stdin line for side_confirm_prompt: one line when the
    operator typed one, None otherwise, "" on EOF/error (treated as dead)."""
    import sys
    try:
        r, _w, _x = select.select([sys.stdin], [], [], 0)
        if not r:
            return None
        line = sys.stdin.readline()
        return line if line else ""
    except Exception:
        return ""


def _side_confirm_lines(
    asel: dict[str, Any],
    side_info: dict[str, Any],
    grasp6d: tuple[float, ...],
) -> list[str]:
    """§6 terminal summary for a winning non-top candidate."""
    lines = [
        "[Side] ===== 横向抓取候选确认 =====",
        f"[Side] family={asel.get('family')} source={asel.get('source')} "
        f"tilt={asel.get('tilt_deg')} score={asel.get('score')}",
        f"[Side] variant={asel.get('variant_key')} "
        f"pregrasp_offset={asel.get('pregrasp_offset_used_m')}",
        f"[Side] q_grasp_deg={asel.get('q_grasp_deg')}",
    ]
    gates = side_info.get("winner_gates") or {}
    for leg, g in (gates.get("legs") or {}).items():
        def _mm(v: Any) -> str:
            return "n/a" if v is None else f"{float(v) * 1000:.1f}mm"
        lines.append(
            f"[Side]   {leg}: 指尖≥{_mm(g.get('min_finger_m'))} "
            f"机身≥{_mm(g.get('min_body_m'))} 相机≥{_mm(g.get('min_camera_m'))}"
            f" (n={g.get('n_samples')})"
        )
    if gates.get("lift_dz_m") is not None:
        lines.append(f"[Side] 抓后直上抬升 dz={float(gates['lift_dz_m']) * 1000:.1f}mm (已预验证)")
    lines.append(f"[Side] 碰撞状态: {side_info.get('collision_status')}")
    if side_info.get("collision_unchecked"):
        lines.append("[Side] COLLISION UNCHECKED: 相机支架未建模，仅做桌面间隙检查")
    lines.append(f"[Side] 目标 TCP: x={grasp6d[0]:.3f} y={grasp6d[1]:.3f} z={grasp6d[2]:.3f}")
    return lines


def _planning_fields(
    *,
    stamp: str,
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
    K: Any,
    T_hand_eye: Any,
    T_cam2base: Any,
    cfg: dict[str, Any],
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Shared Log/stop record fields for the planning frame."""
    rec = {
        "time": stamp,
        "class_name": best.class_name,
        "conf": best.conf,
        "center_px": best.center_px,
        "angle_deg": best.angle_deg,
        "jaw_width_m": best.jaw_width_m,
        "valid_depth_pixels": best.valid_depth_pixels,
        "position_cam_m": best.position,
        "rotation_cam": best.rotation,
        "tcp_rotation_cam": best.tcp_rotation,
        "approach_mode": approach_mode,
        "measure_mode": measure_mode,
        "reach_m": best_reach_m,
        "plane_fit": plane_fit,
        "plane_correction": plane_corr,
        "reobserve": _reobserve_public(reobserve_record),
        "base_frame_grasp": bf_info,
        "K": K,
        "T_hand_eye": T_hand_eye,
        "T_cam2base": T_cam2base,
        "raw_grasp6d": grasp6d,
        "raw_pregrasp6d": pre6d,
        "grasp_cfg": grasp_cfg,
        "hand_eye_compensation_m": cfg.get("calibration", {}).get("hand_eye_compensation_m"),
    }
    if extra:
        rec.update(extra)
    return rec


def _side_write_images(
    out_dir: Path,
    *,
    snap_color: Any,
    snap_depth: Any,
    snap_display: Any,
    best: Any,
    cv2_mod: Any = None,
) -> list[str]:
    """--side --log planning-frame images — same filenames/logic as --stop."""
    cv = cv2_mod or cv2
    written: list[str] = []

    def _put(name: str, img: Any) -> None:
        try:
            if img is not None and cv.imwrite(str(out_dir / name), img):
                written.append(name)
        except Exception:
            pass

    _put("snapshot.png", snap_color)
    _put("depth_mm.png", snap_depth)
    _put("annotated.jpg", snap_display)
    mask = getattr(best, "mask", None)
    _put("mask.png", None if mask is None else (mask > 0).astype(np.uint8) * 255)
    return written


def _side_exec_dict(
    status: str = "pending",
    rep: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """info.json "execution" block."""
    rep = rep or {}
    return {
        "ok": bool(rep.get("ok")),
        "status": rep.get("status") or status,
        "estop_triggered": bool(rep.get("estop_triggered")),
        "held_low": bool(rep.get("held_low")),
        "tracking": rep.get("tracking"),
        "q_err_deg": rep.get("q_err_deg"),
        "close_info": rep.get("close_info"),
        "post_grasp_lift_dz_m": rep.get("post_grasp_lift_dz_m"),
        "final_grasp6d": rep.get("final_grasp6d"),
        "final_pregrasp6d": rep.get("final_pregrasp6d"),
        "c2_retarget": rep.get("c2_retarget"),
    }


def _side_record_from_stop(
    stop_record: dict[str, Any],
    bf_info: Optional[dict[str, Any]],
    best: Any,
    confirm_state: str,
    images: list[str],
    servo_dir_rel: Optional[str],
    execution: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build the --side info.json record on top of the populated stop_record."""
    rec = dict(stop_record)
    rec.update({
        "mode": "side_grasp",
        "object_length_m": getattr(best, "object_length_m", None),
        "object_top_xyz_m": (bf_info or {}).get("object_top_xyz_m"),
        "side_confirm": confirm_state,
        "attitude_select": (bf_info or {}).get("attitude_select"),
        "rejected": (bf_info or {}).get("rejected"),
        "final_grasp6d": (bf_info or {}).get("grasp6d"),
        "final_pregrasp6d": (bf_info or {}).get("pregrasp6d"),
        "execution": execution if execution is not None else _side_exec_dict("pending"),
        "artifacts": {"trace_path": None, "servo_dir": servo_dir_rel, "images": images},
    })
    return rec


def _side_write_rejected(
    *,
    bf_info: Optional[dict[str, Any]],
    best: Any,
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    T_cam2base: Any,
    approach_mode: str,
    measure_mode: str,
    best_reach_m: Any,
    plane_fit: Any,
    plane_corr: Any,
    reobserve_record: Optional[dict[str, Any]],
    snap_color: Any,
    snap_depth: Any,
    snap_display: Any,
    args_log: bool,
    project_root: Optional[Path] = None,
    write_stop_info_fn: Optional[Callable[[dict[str, Any], Path], Any]] = None,
) -> Optional[Path]:
    """Persist info.json when a --side candidate is rejected before execution."""
    if write_stop_info_fn is None:
        from utils.teach_flow import _write_stop_info as write_stop_info_fn
    root = project_root or _DEFAULT_PROJECT_ROOT
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = (
            root / "Log" / "stop"
            / f"{stamp}_{str(getattr(best, 'class_name', 'obj')).replace(' ', '_')}"
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        images = (
            _side_write_images(
                out_dir, snap_color=snap_color, snap_depth=snap_depth,
                snap_display=snap_display, best=best,
            )
            if args_log else []
        )
        top = (bf_info or {}).get("object_top_xyz_m")
        rec = _planning_fields(
            stamp=stamp, best=best, bf_info=bf_info, grasp6d=None, pre6d=None,
            approach_mode=approach_mode, measure_mode=measure_mode,
            best_reach_m=best_reach_m, plane_fit=plane_fit,
            plane_corr=plane_corr, reobserve_record=reobserve_record,
            grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye,
            T_cam2base=T_cam2base, cfg=cfg,
        )
        rec.update({
            "mode": "side_grasp",
            "object_length_m": getattr(best, "object_length_m", None),
            "object_top_xyz_m": top,
            "object_top_z_m": (None if top is None else float(top[2])),
            "side_confirm": "rejected",
            "attitude_select": (bf_info or {}).get("attitude_select"),
            "rejected": (bf_info or {}).get("rejected"),
            "execution": _side_exec_dict("rejected"),
            "artifacts": {"trace_path": None, "servo_dir": None, "images": images},
        })
        write_stop_info_fn(rec, out_dir)
        print(f"[Side] info.json -> {out_dir.relative_to(root)}/info.json")
        return out_dir
    except Exception as exc:
        print(f"[Side][WARN] info.json 写入失败: {exc}")
        return None


def _side_finish_record(
    rec: dict[str, Any],
    out_dir: Path,
    *,
    exec_report: Optional[dict[str, Any]],
    trace_path: Optional[str],
    held_low: Any = None,
    project_root: Optional[Path] = None,
    write_stop_info_fn: Optional[Callable[[dict[str, Any], Path], Any]] = None,
) -> None:
    """Finalize the --side info.json after execution."""
    if write_stop_info_fn is None:
        from utils.teach_flow import _write_stop_info as write_stop_info_fn
    root = project_root or _DEFAULT_PROJECT_ROOT
    try:
        ex = _side_exec_dict("done", exec_report)
        if held_low:
            ex["held_low"] = True
        rec["execution"] = ex
        art = rec.setdefault("artifacts", {})
        art["trace_path"] = trace_path
        write_stop_info_fn(rec, out_dir)
        print(
            f"[Side] execution={ex.get('status')} ok={ex.get('ok')} "
            f"-> {out_dir.relative_to(root)}/info.json"
        )
    except Exception as exc:
        print(f"[Side][WARN] info.json 回写失败: {exc}")


def _trace_dump_normal(
    grasp_driver: Any,
    *,
    since_t_mono: Optional[float] = None,
    project_root: Optional[Path] = None,
) -> Optional[str]:
    """Dump 500 Hz motion trace for an ordinary G flow."""
    root = project_root or _DEFAULT_PROJECT_ROOT
    tr = getattr(grasp_driver, "_trace", None)
    if tr is None or not tr.enabled:
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    p = tr.dump(
        root / "Log" / "trace" / f"{stamp}_normal.npz",
        since_t_mono=since_t_mono,
    )
    if p is None:
        return None
    tr.mark("idle")
    rel = str(p.relative_to(root))
    print(f"[Trace] {rel}")
    return rel


def validate_side_startup_gates(args: Any, cfg: dict[str, Any]) -> int:
    """Apply --side preset in memory and enforce §2 startup gates before hardware init."""
    if not getattr(args, "side", False):
        return 0
    side_bias = 1.0 if args.side_bias is None else float(args.side_bias)
    preset_name = str(getattr(args, "side_preset", None) or "prefer_side")
    grasp_cfg = (cfg.get("grasp_pipeline") or {}).get("grasp")
    try:
        apply_side_preset(grasp_cfg, bias=side_bias, preset=preset_name)
    except ValueError as exc:
        print(f"[Error] {exc}")
        return 2
    if float(grasp_cfg.get("fingertip_beyond_tcp_m") or 0.0) <= 0.0:
        print(
            "[Error] --side: grasp.fingertip_beyond_tcp_m <= 0 — "
            "0 means 'unmeasured, fingertips assumed on the TCP'; a "
            "lateral tilt sinks the lowest fingertip, so the real "
            "value must be measured and filled into "
            "config/default.yaml first"
        )
        return 2
    if args.no_estop:
        print(
            "[Error] --side cannot be combined with --no-estop "
            "(lateral/fused mode requires e-stop; pass --legacy --no-estop "
            "for legacy no-estop)"
        )
        return 2
    if (
        not args.dry_run
        and bool((cfg.get("estop") or {}).get("require_evdev_on_side", False))
    ):
        from utils.estop import _keyboard_event_nodes, diagnose_evdev_access
        _ev_nodes = _keyboard_event_nodes()
        _ev_ok, _ev_why = diagnose_evdev_access(_ev_nodes)
        if not _ev_ok:
            if _ev_why == "relogin_needed":
                print(
                    "[Error] --side: estop.require_evdev_on_side is true "
                    "but current session has not refreshed group 'input' "
                    "(already in /etc/group) — log out/re-login once or "
                    "run via: sg input -c '...'"
                )
            else:
                print(
                    "[Error] --side: estop.require_evdev_on_side is true "
                    "but /dev/input/event* is not readable — run "
                    "'sudo usermod -aG input $USER' and re-login so "
                    "hardware Ctrl+Space is active"
                )
            return 2
    if not bool(((cfg.get("robot") or {}).get("motion_smoothing") or {}).get("enabled", True)):
        print(
            "[Error] --side: robot.motion_smoothing.enabled is false — "
            "the runtime tracking monitor depends on the smooth "
            "stream; disabling smoothing disables auto-protection"
        )
        return 2
    if not bool(((cfg.get("estop") or {}).get("monitor") or {}).get("enabled", True)):
        print(
            "[Error] --side: estop.monitor.enabled is false — "
            "runtime tracking/limit monitoring must stay on"
        )
        return 2
    if ((grasp_cfg.get("attitude_select") or {}).get("side_extra_clearance_m", None)) is None:
        print(
            "[Side] side_extra_clearance_m=null — 使用现有 "
            "finger/body_clearance_m 阈值；如需更大余量请量后填入 yaml"
        )
    if preset_name == "prefer_side":
        print(f"[Side] 横向偏好已开启 preset=prefer_side bias={side_bias:g}")
    else:
        print(f"[Fused] 多选IK已开启 preset={preset_name} (top/oblique/side 统一打分)")
    return 0


def init_side_env_with_log(
    controller: Any,
    cfg: dict[str, Any],
    *,
    att_cfg: Any,
    grasp_cfg: dict[str, Any],
    args_side: bool,
    args_log: bool,
    build_side_env_fn: Callable[..., Any],
    abort_check: Callable[[], Any],
) -> Any:
    """Build --side clearance/collision env and print collision status banner."""
    if not args_side:
        return None
    try:
        lift_ik_check_fn = make_controller_ik_check(
            controller, min_joint_margin_rad=math.radians(5.0),
        )
    except Exception:
        lift_ik_check_fn = None
    side_env = build_side_env_fn(
        controller, cfg, att_cfg=att_cfg, grasp_cfg=grasp_cfg,
        ik_cfg=grasp_cfg.get("ik_candidates") or {},
        lift_ik_check=lift_ik_check_fn,
        abort_check=abort_check, log=print,
    )
    scs = str(side_env.collision_status)
    if scs.startswith("checked"):
        print(f"[Side] COLLISION CHECKED: 网格自碰撞+桌面+方块+相机支架 ({scs})")
    elif scs == "disabled":
        print(
            "[Side] COLLISION UNCHECKED: ik_candidates.collision.enabled=false，"
            "仅做桌面间隙检查 — 不把'没报碰撞'当成安全"
        )
    else:
        print(
            f"[Side] COLLISION UNCHECKED: 相机支架未建模/碰撞模型不可用 ({scs})，"
            "仅做桌面间隙检查 — 不把'没报碰撞'当成安全"
        )
    if side_env.planner is None:
        print(
            f"[Side][WARN] 间隙校验器不可用 ({side_env.planner_error}) — "
            "所有非 top 候选将被拒绝"
        )
    if side_env.extra_clearance_m is None:
        print("[Side] side_extra_clearance_m=null — 使用现有间隙阈值")
    if not args_log:
        print("[Side] 建议同时加 --log：info.json/轨迹记录对横向抓取排查必需")
    return side_env


def compute_direct_land_backoff(
    *,
    ops: Any,
    direct_non_top: bool,
    side_mode: str,
    bf_info: Optional[dict[str, Any]],
    best: Any,
    table_z_m: float,
    att_sel: dict[str, Any],
    pregrasp_offset_m: float,
    grasp6d: tuple[float, ...],
    controller: Any,
    cfg: dict[str, Any],
    ik_check: Any,
    q_seed: Any,
    att_cfg: Any,
    tip_beyond_m: float,
    grasp_cfg: dict[str, Any],
    side_reobs_cfg: dict[str, Any],
) -> tuple[float, float]:
    """Phase-4 T3: safe landing back-off d_land and extra_backoff_m."""
    direct_land_extra_m = 0.0
    direct_d_land_m = 0.0
    if not (direct_non_top and side_mode != "continuous_retarget"):
        return direct_d_land_m, direct_land_extra_m
    try:
        rect = (bf_info or {}).get("top_rect_m")
        if rect and float(rect[0]) > 0.0 and float(rect[1]) > 0.0:
            jw_dim = float(min(rect))
            ol_dim = float(max(rect))
        else:
            jw_dim = float(getattr(best, "jaw_width_m", 0.0) or 0.0)
            ol_dim = float(getattr(best, "object_length_m", 0.0) or 0.0)
        blk_h = None
        obj_top = (bf_info or {}).get("object_top_xyz_m")
        tz_fl = (bf_info or {}).get("z_floor_table_m", table_z_m)
        if obj_top is not None:
            blk_h = float(obj_top[2]) - float(tz_fl)
        d_cand = float(att_sel.get("pregrasp_offset_used_m") or pregrasp_offset_m)
        T_g_dir = pose6d_to_mat4(*grasp6d)
        planner_dir = ops.exit_clearance_planner(controller, cfg)

        def _direct_reachable(d_m: float) -> bool:
            if ik_check is None or q_seed is None:
                return False
            Tp = T_g_dir.copy()
            Tp[:3, 3] = T_g_dir[:3, 3] - T_g_dir[:3, 0] * float(d_m)
            q_land = ik_check(Tp, q_seed)
            if q_land is None:
                return False
            if planner_dir is not None:
                if ops.home_leg_clearance(
                    planner_dir,
                    np.asarray(q_seed, dtype=np.float64),
                    np.asarray(q_land, dtype=np.float64),
                ):
                    return False
            return True

        direct_d_land_m, direct_land_extra_m = compute_direct_landing_backoff_m(
            d_cand_m=d_cand,
            tilt_rad=math.radians(float(att_sel.get("tilt_deg") or 0.0)),
            heading_offset_rad=math.radians(float(att_sel.get("heading_offset_deg") or 0.0)),
            open_axis=str(att_sel.get("open_axis") or ""),
            jaw_width_m=jw_dim,
            object_length_m=ol_dim,
            block_height_m=blk_h,
            forward_push_m=float((att_cfg.param_sweep or {}).get("forward_push_m", 0.0)),
            fingertip_beyond_tcp_m=tip_beyond_m,
            finger_half_thickness_m=float(
                (grasp_cfg.get("ik_candidates") or {}).get("finger_half_thickness_m", 0.008)
            ),
            front_clear_m=float(side_reobs_cfg["direct_front_clear_m"]),
            land_max_m=float(side_reobs_cfg["direct_land_max_m"]),
            reachable_fn=_direct_reachable,
        )
        if direct_land_extra_m > 1e-6:
            print(
                f"[Side][J1-Aim] 安全落点 d_land="
                f"{direct_d_land_m * 1000:.1f}mm "
                f"(标准 {d_cand * 1000:.1f}mm + "
                f"垫回 {direct_land_extra_m * 1000:.1f}mm)"
            )
    except Exception as exc:
        print(f"[Side][J1-Aim][WARN] 落点计算失败（{exc}）——按标准 d_cand 落")
        direct_land_extra_m = 0.0
        direct_d_land_m = 0.0
    return direct_d_land_m, direct_land_extra_m


def confirm_side_execution(
    *,
    ops: Any,
    att_sel: dict[str, Any],
    asel: dict[str, Any],
    bf_info: Optional[dict[str, Any]],
    best: Any,
    grasp6d: tuple[float, ...],
    stop_record: dict[str, Any],
    servo_dir_rel: Optional[str],
    side_dir: Optional[Path],
    side_images: list[str],
    side_env: Any,
    att_cfg: Any,
    side_skip_confirm: bool,
    args_log: bool,
    args_dry_run: bool,
    args_stop: bool,
    cam: Any,
    controller: Any,
    grasp_driver: Any,
    ready_cfg: dict[str, Any],
    j1lead_cfg: Any,
    estop: Any,
    window_name: str,
    display_scale: float,
    need_ready: bool,
    last_display: Any,
    frozen: bool,
    remount_free_j1_fn: Callable[[bool], None],
) -> tuple[bool, Optional[dict[str, Any]], Optional[Callable[[], None]], bool, bool, Any]:
    """--side §6 human confirm + unified Log/stop info.json management.

    Returns ``(should_continue, side_record, pre_close_photo, need_ready, frozen, last_display)``.
    """
    side_info = (att_sel or {}).get("side") or {}
    side_decision = "confirm" if side_skip_confirm else "skipped"
    side_record: Optional[dict[str, Any]] = None
    pre_close_photo: Optional[Callable[[], None]] = None

    if side_dir is not None:
        side_record = ops.side_record_from_stop(
            stop_record, bf_info, best, "pending", side_images, servo_dir_rel,
        )
        try:
            ops.write_stop_info(side_record, side_dir)
        except Exception as exc:
            print(f"[Side][WARN] info.json 写入失败: {exc}")
        if args_log:
            def pre_close_photo(_dir=side_dir, _imgs=side_images):  # noqa: F811
                try:
                    frame, _depth = cam.get_frame()
                    if frame is not None and ops.cv2.imwrite(str(_dir / "at_grasp.jpg"), frame):
                        if "at_grasp.jpg" not in _imgs:
                            _imgs.append("at_grasp.jpg")
                except Exception as exc:
                    print(f"[Side][WARN] at_grasp.jpg 拍摄失败（不影响抓取）: {exc}")

    if (side_env is not None and side_info.get("confirm_required")
            and not args_dry_run and not side_skip_confirm):
        if bool(getattr(att_cfg, "side_confirm", True)):
            lines = ops.side_confirm_lines(asel, side_info, grasp6d)
            try:
                side_decision = run_side_confirm_prompt(
                    lines,
                    side_confirm_prompt_fn=ops.side_confirm_prompt,
                    line_poll_fn=ops.side_stdin_poll,
                    estop_check_fn=ops.estop_check,
                    get_last_display=lambda: last_display,
                    show_scaled_fn=ops.show_scaled,
                    cv2_mod=ops.cv2,
                )
            except EStopAbort:
                if side_record is not None and side_dir is not None:
                    side_record["side_confirm"] = "estop"
                    side_record["execution"] = ops.side_exec_dict("estop")
                    try:
                        ops.write_stop_info(side_record, side_dir)
                    except Exception as exc:
                        print(f"[Side][WARN] info.json 写入失败: {exc}")
                need_ready = not ops.estop_recover(
                    estop, controller, cam, window_name, display_scale,
                )
                ops.estop_ctx("idle (live view)")
                return True, side_record, pre_close_photo, need_ready, False, None
        else:
            side_decision = "yaml-disabled"
    elif args_dry_run and side_info.get("confirm_required"):
        side_decision = "dry-run"

    if side_record is not None and side_dir is not None:
        side_record["side_confirm"] = side_decision
        try:
            ops.write_stop_info(side_record, side_dir)
        except Exception as exc:
            print(f"[Side][WARN] info.json 写入失败: {exc}")

    if side_decision == "abort":
        if side_record is not None and side_dir is not None:
            side_record["execution"] = ops.side_exec_dict("abort")
            try:
                ops.write_stop_info(side_record, side_dir)
            except Exception as exc:
                print(f"[Side][WARN] info.json 写入失败: {exc}")
        print("[Side] 操作员放弃本次横向抓取 — 回到 ready，不执行抓取运动")
        ops.trace_mark(grasp_driver, "return_ready")
        ops.estop_ctx("side confirm abort -> ready")
        try:
            ops.move_ready_g(
                controller, grasp_driver, ready_cfg,
                j1lead_cfg if not args_stop else None,
            )
        except EStopAbort:
            need_ready = not ops.estop_recover(
                estop, controller, cam, window_name, display_scale,
            )
        ops.estop_ctx("idle (live view)")
        remount_free_j1_fn(need_ready)
        return True, side_record, pre_close_photo, need_ready, frozen, last_display

    return False, side_record, pre_close_photo, need_ready, frozen, last_display


@dataclass
class ReadyObservation:
    """PRE-reobserve READY-frame observation snapshot (Phase-3B T3)."""

    snap_color: Any
    snap_depth: Any
    T_cam2base: Optional[np.ndarray]
    best: Any
    q_deg: Optional[list[float]] = None
    top_xyz_m: Optional[list[float]] = None
    table_z_m: Optional[float] = None
    variant_key: Optional[str] = None
    overwritten: bool = False


@dataclass
class SideStageResult:
    """Updated G-loop state returned by direct/reobserve preplan stages."""

    outcome: str  # "ok" | "continue"
    best: Any
    best_reach_m: Any
    snap_color: Any
    snap_depth: Any
    snap_grasps: Any
    T_cam2base: Optional[np.ndarray]
    last_results: Any
    last_grasps: Any
    snap_display: Any
    last_display: Any
    frozen: bool
    plane_fit: Any
    plane_corr: Any
    table_plane: Any
    reobserve_record: Optional[dict[str, Any]]
    ik_check: Any
    q_seed: Any
    grasp6d: Any
    pre6d: Any
    bf_info: Optional[dict[str, Any]]
    tabletop_rpy: Optional[tuple[float, float, float]]
    att_sel: dict[str, Any]
    side_skip_confirm: bool
    side_dir: Optional[Path]
    side_images: list[str]
    side_record: Optional[dict[str, Any]]
    need_ready: bool
    ready_override_data: Optional[dict[str, Any]]


@dataclass
class ServoHookBundle:
    """Outputs of build_servo_adjust_hook() for main execution."""

    servo_dir: Optional[Path]
    servo_dir_rel: Optional[str]
    pregrasp_adjust_hook: Optional[Callable[..., Any]]
    pre_close_check: Optional[Callable[..., Any]]
    retry_runner: Optional[Callable[..., bool]]


@dataclass
class ContinuousObsSessionResult:
    """Outputs of start_continuous_obs_session() with wrapped hooks."""

    obs_rec: Optional[ContinuousObsRecorder]
    stop_hook: Optional[Callable[..., Any]]
    pregrasp_adjust_hook: Optional[Callable[..., Any]]
    pre_close_check: Optional[Callable[..., Any]]
    retry_runner: Optional[Callable[..., Any]]
    pre_close_photo: Optional[Callable[..., Any]]


def capture_ready_observation(
    *,
    snap_color: Any,
    snap_depth: Any,
    T_cam2base: Optional[np.ndarray],
    best: Any,
    dry_run: bool,
    controller: Any,
    read_q_fn: Callable[[Any], Any],
) -> ReadyObservation:
    """Pin the READY-frame observation before reobserve/j1_aim overwrites it."""
    ready_T = (
        np.asarray(T_cam2base, dtype=np.float64).copy()
        if T_cam2base is not None else None
    )
    ready_q_deg: Optional[list[float]] = None
    if (not dry_run and controller is not None
            and getattr(controller, "_running", False)):
        try:
            _q_ready = read_q_fn(controller)
            if _q_ready is not None and len(_q_ready) > 0:
                ready_q_deg = [
                    float(math.degrees(float(v)))
                    for v in np.asarray(_q_ready, dtype=np.float64).reshape(-1)
                ]
        except Exception:
            ready_q_deg = None
    return ReadyObservation(
        snap_color=snap_color,
        snap_depth=snap_depth,
        T_cam2base=ready_T,
        best=best,
        q_deg=ready_q_deg,
    )


def record_ready_bf_info(
    ready_obs: ReadyObservation,
    bf_info: Optional[dict[str, Any]],
    *,
    fill_only: bool = False,
) -> None:
    """Record preplan metadata from the READY frame before reobserve."""
    if not bf_info:
        return
    rdy_top = bf_info.get("object_top_xyz_m")
    if not fill_only:
        ready_obs.top_xyz_m = None if rdy_top is None else [float(v) for v in rdy_top]
        rdy_tz = bf_info.get("z_floor_table_m")
        ready_obs.table_z_m = None if rdy_tz is None else float(rdy_tz)
        ready_obs.variant_key = (bf_info.get("attitude_select") or {}).get("variant_key")
        return
    if ready_obs.top_xyz_m is None and rdy_top is not None:
        ready_obs.top_xyz_m = [float(v) for v in rdy_top]
    rdy_tz = bf_info.get("z_floor_table_m")
    if ready_obs.table_z_m is None and rdy_tz is not None:
        ready_obs.table_z_m = float(rdy_tz)
    if ready_obs.variant_key is None:
        ready_obs.variant_key = (bf_info.get("attitude_select") or {}).get("variant_key")


def attach_ready_observation(
    ready_obs: ReadyObservation,
    out_dir: Path,
    record_dict: dict[str, Any],
    *,
    side_images: list[str],
    write_imgs: bool,
    cv2_mod: Any,
) -> None:
    """Persist the PRE-reobserve ready-frame observation into record_dict/disk."""
    if not ready_obs.overwritten:
        return
    rb = ready_obs.best
    record_dict["ready_observation"] = {
        "T_cam2base": ready_obs.T_cam2base,
        "q_deg": ready_obs.q_deg,
        "class_name": getattr(rb, "class_name", None),
        "conf": getattr(rb, "conf", None),
        "center_px": getattr(rb, "center_px", None),
        "angle_deg": getattr(rb, "angle_deg", None),
        "jaw_width_m": getattr(rb, "jaw_width_m", None),
        "object_length_m": getattr(rb, "object_length_m", None),
        "position_cam_m": getattr(rb, "position", None),
        "object_top_xyz_m": ready_obs.top_xyz_m,
        "z_floor_table_m": ready_obs.table_z_m,
        "preplan_variant_key": ready_obs.variant_key,
    }
    if not write_imgs:
        return
    written: list[str] = []

    def _put(name: str, img: Any) -> None:
        try:
            if img is not None and cv2_mod.imwrite(str(out_dir / name), img):
                written.append(name)
        except Exception:
            pass

    _put("ready_color.png", ready_obs.snap_color)
    _put("ready_depth_mm.png", ready_obs.snap_depth)
    rm = getattr(rb, "mask", None)
    _put(
        "ready_mask.png",
        None if rm is None else (rm > 0).astype(np.uint8) * 255,
    )
    sink = record_dict.setdefault("artifacts", {}).setdefault("images", [])
    for name in written:
        if name not in sink:
            sink.append(name)
    for name in written:
        if name not in side_images:
            side_images.append(name)


def psi_from_grasp6d(g6d: tuple[float, ...]) -> Optional[float]:
    """Tool-x (infeed axis) horizontal azimuth of a grasp6d."""
    tx = pose6d_to_mat4(*g6d)[:3, 0]
    if math.hypot(float(tx[0]), float(tx[1])) <= 1e-3:
        return None
    return math.atan2(float(tx[1]), float(tx[0]))


def extract_prefer_keys(info: Optional[dict[str, Any]], limit: int = 3) -> list[str]:
    """Top-N non-top variant_keys from the selection record."""
    asel = (info or {}).get("attitude_select") or {}
    keys: list[str] = []
    for r in (asel.get("ranking") or []):
        if str(r.get("family") or "") == "top":
            continue
        k = r.get("variant_key")
        if k and str(k) not in keys:
            keys.append(str(k))
        if len(keys) >= int(limit):
            break
    if not keys:
        k = asel.get("variant_key")
        if k and str(asel.get("family") or "") != "top":
            keys.append(str(k))
    return keys


def run_attitude_select_for_frame(
    cur_best: Any,
    cur_depth: Any,
    cur_T_cam2base: Any,
    cur_table_plane: Any,
    cur_ik_check: Any,
    cur_q_seed: Any,
    *,
    prefer_keys: Optional[list[str]] = None,
    select_fn: Callable[..., Any],
    kinematics_for_fn: Callable[[Any], Any],
    controller: Any,
    K: Any,
    table_z_m: float,
    att_cfg: Any,
    grasp_cfg: dict[str, Any],
    att_failed_keys: list[str],
    cfg: dict[str, Any],
    measure_mode: str,
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    steepest_max_tilt: float,
    max_reach: float,
    side_env: Any,
    vlm_advice: Any = None,
    vlm_cfg: Any = None,
) -> Any:
    """Shared select_attitude_grasp call site for preplan/refine/legacy."""
    if cur_table_plane is not None:
        tzf = lambda x, y: plane_height_at(cur_table_plane, x, y)  # noqa: E731
    else:
        tzf = lambda x, y: float(table_z_m)  # noqa: E731
    prefer_kw = {} if prefer_keys is None else {"prefer_variant_keys": list(prefer_keys)}
    # 20261128-02: per-G VLM soft bias — derives a temporary effective
    # AttitudeConfig; the parsed shared att_cfg is never mutated, and any
    # failure falls back to the untouched geometric config.
    effective_att_cfg = att_cfg
    if vlm_advice is not None and vlm_cfg is not None:
        try:
            from utils.grasp_vlm_advisor import apply_vlm_advice_to_att_cfg
            effective_att_cfg = apply_vlm_advice_to_att_cfg(
                att_cfg, vlm_advice, vlm_cfg)
        except Exception as exc:
            print(f"[VLM][WARN] advice->att_cfg failed ({exc}); 纯几何选解")
            effective_att_cfg = att_cfg
    g6, p6, inf = select_fn(
        cur_best,
        cur_depth,
        K,
        cur_T_cam2base,
        table_z_fn=tzf,
        ik_check=cur_ik_check,
        q_seed=cur_q_seed,
        kin=kinematics_for_fn(controller),
        att_cfg=effective_att_cfg,
        grasp_cfg=grasp_cfg,
        ik_cfg=grasp_cfg.get("ik_candidates") or {},
        failed_keys=tuple(att_failed_keys[-8:]),
        max_joint_vel=get_max_joint_vel(cfg),
        measure_mode=measure_mode,
        ready_pitch_rad=float(ready_cfg.get("pitch", 0.7)),
        fixed_pitch_rad=grasp_cfg.get("fixed_pitch_rad"),
        pregrasp_offset_m=pregrasp_offset_m,
        insertion_depth_m=insertion_depth_m,
        table_z_m=table_z_m,
        min_base_z_m=float(grasp_cfg.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
        erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
        steepest_max_tilt_deg=steepest_max_tilt,
        steepest_step_deg=float(grasp_cfg.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(grasp_cfg.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(grasp_cfg.get("steepest_max_open_m", 0.075)),
        fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
        table_plane=cur_table_plane,
        max_reach_m=max_reach,
        side=side_env,
        **prefer_kw,
    )
    # 20261128-02 audit block: the full 6-dim advice rides bf_info ->
    # stop_record -> info.json (keep_upright/force_level/target_part feed
    # the future place-side upright lock and gripper force control).
    if vlm_advice is not None and isinstance(inf, dict):
        try:
            inf["vlm_advice"] = (vlm_advice.to_dict()
                                 if hasattr(vlm_advice, "to_dict")
                                 else dict(vlm_advice))
        except Exception:
            pass
    return g6, p6, inf


def run_side_confirm_prompt(
    lines: list[str],
    *,
    side_confirm_prompt_fn: Callable[..., str],
    line_poll_fn: Callable[[], Optional[str]],
    estop_check_fn: Callable[[], Any],
    get_last_display: Callable[[], Any],
    show_scaled_fn: Callable[..., None],
    cv2_mod: Any,
) -> str:
    """side_confirm_prompt invocation shared across ready and post-observe."""
    def _side_render(msg: str) -> None:
        try:
            disp_src = get_last_display()
            if disp_src is not None:
                disp = disp_src.copy()
                cv2_mod.putText(
                    disp, msg, (10, 90),
                    cv2_mod.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
                )
                show_scaled_fn(disp)
        except Exception:
            pass

    return side_confirm_prompt_fn(
        lines,
        line_poll=line_poll_fn,
        estop_check=estop_check_fn,
        render=_side_render,
        log=print,
    )


def begin_side_stop_record(
    *,
    side_dir: Optional[Path],
    side_images: list[str],
    stop_record: dict[str, Any],
    ready_obs: ReadyObservation,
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
    K: Any,
    T_hand_eye: Any,
    T_cam2base: Any,
    cfg: dict[str, Any],
    snap_color: Any,
    snap_depth: Any,
    snap_display: Any,
    args_log: bool,
    project_root: Path,
    side_write_images_fn: Callable[..., list[str]],
    planning_fields_fn: Callable[..., dict[str, Any]],
    cv2_mod: Any,
) -> tuple[Path, list[str]]:
    """Create the --side Log/stop session directory and populate stop_record."""
    if side_dir is not None:
        return side_dir, side_images
    stamp = time.strftime("%Y%m%d-%H%M%S")
    new_dir = project_root / "Log" / "stop" / f"{stamp}_{best.class_name.replace(' ', '_')}"
    new_dir.mkdir(parents=True, exist_ok=True)
    if args_log:
        side_images = side_write_images_fn(
            new_dir, snap_color=snap_color, snap_depth=snap_depth,
            snap_display=snap_display, best=best,
        )
    stop_record.update(planning_fields_fn(
        stamp=stamp, best=best, bf_info=bf_info,
        grasp6d=grasp6d, pre6d=pre6d,
        approach_mode=approach_mode, measure_mode=measure_mode,
        best_reach_m=best_reach_m, plane_fit=plane_fit,
        plane_corr=plane_corr, reobserve_record=reobserve_record,
        grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye,
        T_cam2base=T_cam2base, cfg=cfg,
    ))
    attach_ready_observation(
        ready_obs, new_dir, stop_record,
        side_images=side_images, write_imgs=bool(args_log), cv2_mod=cv2_mod,
    )
    return new_dir, side_images


def _handle_ready_confirm(
    *,
    asel: dict[str, Any],
    bf_info: Optional[dict[str, Any]],
    grasp6d: tuple[float, ...],
    pre6d: Any,
    best: Any,
    att_cfg: Any,
    side_dir: Optional[Path],
    side_images: list[str],
    stop_record: dict[str, Any],
    servo_dir_rel: Optional[str],
    ready_obs: ReadyObservation,
    reobserve_record: Optional[dict[str, Any]],
    approach_mode: str,
    measure_mode: str,
    best_reach_m: Any,
    plane_fit: Any,
    plane_corr: Any,
    grasp_cfg: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    T_cam2base: Any,
    cfg: dict[str, Any],
    snap_color: Any,
    snap_depth: Any,
    snap_display: Any,
    args_log: bool,
    last_display: Any,
    estop: Any,
    controller: Any,
    cam: Any,
    window_name: str,
    display_scale: float,
    abort_msg: str,
    ops: Any,
) -> tuple[str, Optional[Path], list[str], Optional[dict[str, Any]], Optional[bool]]:
    """Shared ready-position confirm prompt + abort/estop persistence.

    Returns ``(decision_or_estop, side_dir, side_images, side_record, new_need_ready)``.
    When ``decision_or_estop in ("estop", "abort")``, caller handles continue.
    """
    side_info_pre = (asel.get("side") or {})
    decision = "skipped"
    side_record: Optional[dict[str, Any]] = None

    def _persist(kind: str) -> None:
        nonlocal side_dir, side_images, side_record
        side_dir, side_images = begin_side_stop_record(
            side_dir=side_dir, side_images=side_images, stop_record=stop_record,
            ready_obs=ready_obs, best=best, bf_info=bf_info,
            grasp6d=grasp6d, pre6d=pre6d,
            approach_mode=approach_mode, measure_mode=measure_mode,
            best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
            reobserve_record=reobserve_record, grasp_cfg=grasp_cfg,
            K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base, cfg=cfg,
            snap_color=snap_color, snap_depth=snap_depth,
            snap_display=snap_display, args_log=args_log,
            project_root=ops.project_root,
            side_write_images_fn=ops.side_write_images,
            planning_fields_fn=ops.planning_fields,
            cv2_mod=ops.cv2,
        )
        side_record = ops.side_record_from_stop(
            stop_record, bf_info, best, kind, side_images, servo_dir_rel,
        )
        side_record["execution"] = ops.side_exec_dict(kind)
        try:
            ops.write_stop_info(side_record, side_dir)
        except Exception as exc:
            print(f"[Side][WARN] info.json 写入失败: {exc}")

    if side_info_pre.get("confirm_required"):
        if bool(getattr(att_cfg, "side_confirm", True)):
            lines = ops.side_confirm_lines(asel, side_info_pre, grasp6d)
            try:
                decision = run_side_confirm_prompt(
                    lines,
                    side_confirm_prompt_fn=ops.side_confirm_prompt,
                    line_poll_fn=ops.side_stdin_poll,
                    estop_check_fn=ops.estop_check,
                    get_last_display=lambda: last_display,
                    show_scaled_fn=ops.show_scaled,
                    cv2_mod=ops.cv2,
                )
            except EStopAbort:
                _persist("estop")
                new_need_ready = not ops.estop_recover(
                    estop, controller, cam, window_name, display_scale,
                )
                ops.estop_ctx("idle (live view)")
                return "estop", side_dir, side_images, side_record, new_need_ready
        else:
            decision = "yaml-disabled"

    if decision == "abort":
        _persist("abort")
        print(abort_msg)
        return "abort", side_dir, side_images, side_record, None

    return decision, side_dir, side_images, side_record, None


def _reject_args_kw(
    *,
    bf_info: Optional[dict[str, Any]],
    best: Any,
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    T_cam2base: Any,
    approach_mode: str,
    measure_mode: str,
    best_reach_m: Any,
    plane_fit: Any,
    plane_corr: Any,
    reobserve_record: Optional[dict[str, Any]],
    snap_color: Any,
    snap_depth: Any,
    snap_display: Any,
    args_log: bool,
) -> dict[str, Any]:
    return {
        "bf_info": bf_info,
        "best": best,
        "cfg": cfg,
        "grasp_cfg": grasp_cfg,
        "K": K,
        "T_hand_eye": T_hand_eye,
        "T_cam2base": T_cam2base,
        "approach_mode": approach_mode,
        "measure_mode": measure_mode,
        "best_reach_m": best_reach_m,
        "plane_fit": plane_fit,
        "plane_corr": plane_corr,
        "reobserve_record": reobserve_record,
        "snap_color": snap_color,
        "snap_depth": snap_depth,
        "snap_display": snap_display,
        "args_log": args_log,
    }


def _select_kw_from(
    *,
    ops: Any,
    controller: Any,
    K: Any,
    table_z_m: float,
    att_cfg: Any,
    grasp_cfg: dict[str, Any],
    att_failed_keys: list[str],
    cfg: dict[str, Any],
    measure_mode: str,
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    steepest_max_tilt: float,
    max_reach: float,
    side_env: Any,
    vlm_advice: Any = None,
    vlm_cfg: Any = None,
) -> dict[str, Any]:
    out = {
        "select_fn": ops.select_attitude_grasp,
        "kinematics_for_fn": ops.kinematics_for,
        "controller": controller,
        "K": K,
        "table_z_m": table_z_m,
        "att_cfg": att_cfg,
        "grasp_cfg": grasp_cfg,
        "att_failed_keys": att_failed_keys,
        "cfg": cfg,
        "measure_mode": measure_mode,
        "ready_cfg": ready_cfg,
        "pregrasp_offset_m": pregrasp_offset_m,
        "insertion_depth_m": insertion_depth_m,
        "steepest_max_tilt": steepest_max_tilt,
        "max_reach": max_reach,
        "side_env": side_env,
        "vlm_advice": vlm_advice,
        "vlm_cfg": vlm_cfg,
    }
    return out


def run_direct_aim_stage(
    *,
    ops: Any,
    best: Any,
    best_reach_m: Any,
    snap_color: Any,
    snap_depth: Any,
    snap_grasps: Any,
    T_cam2base: Optional[np.ndarray],
    last_results: Any,
    last_grasps: Any,
    snap_display: Any,
    last_display: Any,
    frozen: bool,
    plane_fit: Any,
    plane_corr: Any,
    table_plane: Any,
    ready_obs: ReadyObservation,
    side_dir: Optional[Path],
    side_images: list[str],
    side_record: Optional[dict[str, Any]],
    stop_record: dict[str, Any],
    servo_dir_rel: Optional[str],
    need_ready: bool,
    ready_override_data: Optional[dict[str, Any]],
    q_ready_orig: Optional[np.ndarray],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    depth_quantile: float,
    max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    att_cfg: Any,
    grasp_cfg: dict[str, Any],
    att_failed_keys: list[str],
    cfg: dict[str, Any],
    approach_mode: str,
    measure_mode: str,
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    table_z_m: float,
    steepest_max_tilt: float,
    side_env: Any,
    side_reobs_cfg: dict[str, Any],
    j1lead_cfg: Any,
    estop: Any,
    window_name: str,
    display_scale: float,
    dry_run: bool,
    args_log: bool,
    remount_free_j1_fn: Callable[[bool], None],
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
    vlm_advice: Any = None,
    vlm_cfg: Any = None,
) -> SideStageResult:
    """Phase-4 direct aim stage (`j1_aim_direct` / `continuous_retarget`)."""
    obj_est0 = (
        T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
        + T_cam2base[:3, 3]
    )
    orig_target_xy = (float(obj_est0[0]), float(obj_est0[1]))
    orig_target_cls = str(getattr(best, "class_name", "") or "")
    ik_margin = math.radians(float(att_cfg.ik_margin_deg))
    q1_lo = float(j1_limits[0]) + float(j1_margin_rad)
    q1_hi = float(j1_limits[1]) - float(j1_margin_rad)
    q1_aim = float(np.clip(
        j1_needed_rad((float(obj_est0[0]), float(obj_est0[1]))),
        q1_lo, q1_hi,
    ))
    ops.estop_ctx("G: j1-aim")
    j1_aim_rec: dict[str, Any] = {
        "moved": False, "dq_deg": 0.0,
        "q1_goal_deg": math.degrees(q1_aim),
        "reason": "unrun",
    }

    def _ret(
        outcome: str,
        *,
        ik_check: Any = None,
        q_seed: Any = None,
        grasp6d: Any = None,
        pre6d: Any = None,
        bf_info: Optional[dict[str, Any]] = None,
        tabletop_rpy: Optional[tuple[float, float, float]] = None,
        att_sel: Optional[dict[str, Any]] = None,
        side_skip_confirm: bool = False,
        reobserve_record: Optional[dict[str, Any]] = None,
    ) -> SideStageResult:
        return SideStageResult(
            outcome=outcome, best=best, best_reach_m=best_reach_m,
            snap_color=snap_color, snap_depth=snap_depth,
            snap_grasps=snap_grasps, T_cam2base=T_cam2base,
            last_results=last_results, last_grasps=last_grasps,
            snap_display=snap_display, last_display=last_display,
            frozen=frozen, plane_fit=plane_fit, plane_corr=plane_corr,
            table_plane=table_plane, reobserve_record=reobserve_record,
            ik_check=ik_check, q_seed=q_seed, grasp6d=grasp6d, pre6d=pre6d,
            bf_info=bf_info, tabletop_rpy=tabletop_rpy,
            att_sel=att_sel or {}, side_skip_confirm=side_skip_confirm,
            side_dir=side_dir, side_images=side_images,
            side_record=side_record, need_ready=need_ready,
            ready_override_data=ready_override_data,
        )

    try:
        j1_aim_rec = ops.j1_aim_at_ready(
            controller, grasp_driver, q1_aim, j1lead_cfg,
            min_delta_deg=float(side_reobs_cfg["j1_aim_min_delta_deg"]),
            settle_s=float(side_reobs_cfg["j1_aim_settle_s"]),
            max_joint_jerk=get_max_joint_jerk(cfg),
        )
    except EStopAbort:
        need_ready = not ops.estop_recover(
            estop, controller, cam, window_name, display_scale,
        )
        frozen = False
        last_display = None
        ops.estop_ctx("idle (live view)")
        return _ret("continue")
    ops.estop_ctx("idle (live view)")

    if j1_aim_rec.get("moved"):
        new_j1_deg = float(
            j1_aim_rec.get("q1_after_deg")
            or j1_aim_rec.get("q1_goal_deg") or 0.0
        )
        try:
            orig = q_ready_orig
            if orig is None:
                orig = ops.read_arm_joint_positions(controller)
            ready_override_data = ops.update_ready_cfg_for_j1(
                float(controller._q_target[0]),
                (orig if orig is not None else controller._q_target),
                grasp_driver._model,
                int(getattr(controller, "_n", 6)),
                ready_cfg, log=print,
            )
            print(f"[Side][J1-Aim] 已在 J1={new_j1_deg:+.1f}° 刷新 ready 基准")
        except Exception as exc:
            print(f"[Side][J1-Aim][WARN] ready_cfg 更新失败（{exc}）")
        for _ in range(4):
            cam.get_frame()
        c_aim, d_aim = cam.get_frame()
        aim_best = None
        aim_results = None
        aim_grasps = None
        T_aim = None
        aim_reach = None
        aim_reassoc_m: Optional[float] = None
        if c_aim is not None and d_aim is not None:
            try:
                aim_results = model.predict(
                    c_aim, verbose=False,
                    device=yolo_opts.get("device", "cpu"),
                    conf=float(yolo_opts.get("conf", 0.25)),
                    iou=float(yolo_opts.get("iou", 0.45)),
                )
                aim_grasps = ops.estimate_grasps(
                    aim_results, d_aim, K, depth_quantile=depth_quantile,
                )
                T_aim = (
                    ops.cam_to_base(T_hand_eye, grasp_driver, cfg)
                    if T_hand_eye is not None else None
                )
                _excl_kw: dict[str, Any] = {}
                if exclude_zones or exclude_classes:
                    _excl_kw = {
                        "exclude_zones": exclude_zones,
                        "exclude_classes": exclude_classes,
                    }
                if T_aim is not None:
                    kept_aim, _ = filter_grasps_within_reach(
                        aim_grasps, T_aim, max_reach,
                        j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                        **_excl_kw,
                    )
                    aim_best, aim_reach, aim_reassoc_m = reassociate_grasp_base_xy(
                        kept_aim, T_aim, orig_target_xy,
                        class_name=orig_target_cls, max_dist_m=0.08,
                    )
                    if aim_best is None:
                        print(
                            f"[Side][J1-Aim][WARN] 原目标({orig_target_cls or '?'} "
                            f"xy=({orig_target_xy[0]:.3f},{orig_target_xy[1]:.3f})) "
                            "80mm 内未重关联到检测框，拒绝切换到其他物体"
                        )
                else:
                    aim_best, aim_reach, _ = select_grasp_within_reach(
                        aim_grasps, T_aim, max_reach,
                        j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
                        **_excl_kw,
                    )
            except Exception as exc:
                print(f"[Side][J1-Aim][WARN] 重拍重检测异常（{exc}）")
                aim_best = None
        if aim_best is None:
            print(
                f"[Side][WARN] J1-Aim 重拍未检出目标，在已刷新的新 ready 位 "
                f"(J1={new_j1_deg:+.1f}°) 原地重挂 Free-J1"
            )
            reo_lost = {
                "used": False,
                "mode": side_reobs_cfg["side_mode"],
                "moved_to_observe": False,
                "j1_aim": j1_aim_rec,
                "reason": "resnap_lost",
            }
            remount_free_j1_fn(need_ready)
            return _ret("continue", reobserve_record=reo_lost)

        ready_obs.overwritten = True
        best = aim_best
        best_reach_m = aim_reach
        snap_color = c_aim
        snap_depth = d_aim
        snap_grasps = aim_grasps
        T_cam2base = T_aim
        last_results = aim_results
        last_grasps = aim_grasps
        ops.print_best_grasp(best)
        snap_display = ops.render_display(
            snap_color, snap_grasps, best, "J1-AIM",
            T_cam2base=T_cam2base, j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad,
        )
        last_display = snap_display
        ops.show_scaled(snap_display)
        if grasp_cfg.get("plane_correction"):
            T_cam2base, plane_fit, plane_corr = ops.fit_plane_and_correct(
                snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg,
            )
            table_plane = (
                plane_fit
                if (plane_fit is not None and not plane_corr["applied"])
                else None
            )
        _dxy_txt = (
            f" | 重关联 Δxy={aim_reassoc_m * 1000.0:.1f}mm"
            if aim_reassoc_m is not None else ""
        )
        print(
            f"[Side][J1-Aim] J1 转 {float(j1_aim_rec.get('dq_deg') or 0.0):+.1f}"
            f"° -> 正对重拍成功{_dxy_txt}"
        )

    reobserve_record = {
        "used": bool(j1_aim_rec.get("moved")),
        "mode": side_reobs_cfg["side_mode"],
        "moved_to_observe": False,
        "j1_aim": j1_aim_rec,
    }

    if grasp_driver is not None and not dry_run:
        try:
            grasp_driver.open_gripper(distance_m=float(FULL_OPEN_M), wait=False)
        except TypeError:
            pass
        except Exception as exc:
            print(f"[Gripper][WARN] 预开爪跳过（{exc}），将在 pregrasp 阶段开爪")

    ik_check, q_seed = ops.ik_chain_for_plan(
        controller, ready_cfg, min_joint_margin_rad=ik_margin,
    )
    print("[Side][J1-Aim] 全池选型（种子=q_aim 实测构型）…")
    sel_kw = _select_kw_from(
        ops=ops, controller=controller, K=K, table_z_m=table_z_m,
        att_cfg=att_cfg, grasp_cfg=grasp_cfg, att_failed_keys=att_failed_keys,
        cfg=cfg, measure_mode=measure_mode, ready_cfg=ready_cfg,
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        steepest_max_tilt=steepest_max_tilt, max_reach=max_reach, side_env=side_env,
        vlm_advice=vlm_advice, vlm_cfg=vlm_cfg,
    )
    grasp6d, pre6d, bf_info = run_attitude_select_for_frame(
        best, snap_depth, T_cam2base, table_plane, ik_check, q_seed, **sel_kw,
    )
    record_ready_bf_info(ready_obs, bf_info, fill_only=True)

    if grasp6d is None:
        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
        ops.side_write_rejected(
            project_root=ops.project_root,
            **_reject_args_kw(
                bf_info=bf_info, best=best, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
                T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                approach_mode=approach_mode, measure_mode=measure_mode,
                best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                reobserve_record=reobserve_record, snap_color=snap_color,
                snap_depth=snap_depth, snap_display=snap_display, args_log=args_log,
            ),
        )
        remount_free_j1_fn(need_ready)
        return _ret("continue", ik_check=ik_check, q_seed=q_seed, bf_info=bf_info,
                    reobserve_record=reobserve_record)

    pre_asel = bf_info.get("attitude_select") or {}
    decision, side_dir, side_images, side_record, new_need = _handle_ready_confirm(
        asel=pre_asel, bf_info=bf_info, grasp6d=grasp6d, pre6d=pre6d,
        best=best, att_cfg=att_cfg, side_dir=side_dir, side_images=side_images,
        stop_record=stop_record, servo_dir_rel=servo_dir_rel,
        ready_obs=ready_obs, reobserve_record=reobserve_record,
        approach_mode=approach_mode, measure_mode=measure_mode,
        best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
        grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        cfg=cfg, snap_color=snap_color, snap_depth=snap_depth,
        snap_display=snap_display, args_log=args_log, last_display=last_display,
        estop=estop, controller=controller, cam=cam,
        window_name=window_name, display_scale=display_scale,
        abort_msg="[Side] 操作员在新 ready 位放弃本次横向抓取（0 下探，原地重挂 Free-J1）",
        ops=ops,
    )
    if decision == "estop":
        need_ready = bool(new_need)
        frozen = False
        last_display = None
        return _ret("continue", ik_check=ik_check, q_seed=q_seed,
                    grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info,
                    reobserve_record=reobserve_record)
    if decision == "abort":
        remount_free_j1_fn(need_ready)
        return _ret("continue", ik_check=ik_check, q_seed=q_seed,
                    grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info,
                    reobserve_record=reobserve_record)

    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
    print(
        f"[G] attitude_select: family={pre_asel.get('family')} "
        f"source={pre_asel.get('source')} tilt={pre_asel.get('tilt_deg')} "
        f"score={pre_asel.get('score')}"
    )
    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
    return _ret(
        "ok",
        ik_check=ik_check,
        q_seed=q_seed,
        grasp6d=grasp6d,
        pre6d=pre6d,
        bf_info=bf_info,
        tabletop_rpy=tabletop_rpy,
        att_sel=pre_asel,
        side_skip_confirm=True,
        reobserve_record=reobserve_record,
    )


def run_side_reobserve_preplan(
    *,
    ops: Any,
    best: Any,
    best_reach_m: Any,
    snap_color: Any,
    snap_depth: Any,
    snap_grasps: Any,
    T_cam2base: Optional[np.ndarray],
    last_results: Any,
    last_grasps: Any,
    snap_display: Any,
    last_display: Any,
    frozen: bool,
    plane_fit: Any,
    plane_corr: Any,
    table_plane: Any,
    ready_obs: ReadyObservation,
    side_dir: Optional[Path],
    side_images: list[str],
    side_record: Optional[dict[str, Any]],
    stop_record: dict[str, Any],
    servo_dir_rel: Optional[str],
    need_ready: bool,
    ready_override_data: Optional[dict[str, Any]],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    depth_quantile: float,
    max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    att_cfg: Any,
    grasp_cfg: dict[str, Any],
    att_failed_keys: list[str],
    cfg: dict[str, Any],
    approach_mode: str,
    measure_mode: str,
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    table_z_m: float,
    steepest_max_tilt: float,
    side_env: Any,
    reobs: dict[str, Any],
    side_obs_tilt: Optional[float],
    startup_retry_cfg: Any,
    j1lead_cfg: Any,
    stop_flag: bool,
    estop: Any,
    window_name: str,
    display_scale: float,
    dry_run: bool,
    args_log: bool,
    remount_free_j1_fn: Callable[[bool], None],
    exclude_zones: Sequence[Any] = (),
    exclude_classes: Sequence[str] = (),
    vlm_advice: Any = None,
    vlm_cfg: Any = None,
) -> SideStageResult:
    """--side ready preplan + tilted observe + top-3 refine state machine."""
    obj_est = (
        T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
        + T_cam2base[:3, 3]
    )
    ik_margin = math.radians(float(att_cfg.ik_margin_deg))
    ik_check, q_seed = ops.ik_chain_for_plan(
        controller, ready_cfg, min_joint_margin_rad=ik_margin,
    )
    obs_tilt_est = ops.effective_side_observe_tilt(
        side_obs_tilt, float(best_reach_m or 0.0), winner_family=None,
    )
    obs_dist = (
        float(reobs.get("side_cam_dist_m") or reobs.get("cam_dist_m", 0.27))
        if (obs_tilt_est or 0.0) > 0.0
        else float(reobs.get("cam_dist_m", 0.27))
    )
    obs6d_est = (
        side_observe_pose_for(
            obj_est, obs_dist, T_hand_eye,
            tilt_from_vertical_deg=float(obs_tilt_est),
        )
        if (obs_tilt_est or 0.0) > 0.0
        else observe_pose_for(obj_est, obs_dist, T_hand_eye)
    )
    q_preplan_seed = q_seed
    if obs6d_est is not None and ik_check is not None:
        q_obs_est = ik_check(pose6d_to_mat4(*obs6d_est), q_seed)
        if q_obs_est is not None:
            q_preplan_seed = q_obs_est

    sel_kw = _select_kw_from(
        ops=ops, controller=controller, K=K, table_z_m=table_z_m,
        att_cfg=att_cfg, grasp_cfg=grasp_cfg, att_failed_keys=att_failed_keys,
        cfg=cfg, measure_mode=measure_mode, ready_cfg=ready_cfg,
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        steepest_max_tilt=steepest_max_tilt, max_reach=max_reach, side_env=side_env,
        vlm_advice=vlm_advice, vlm_cfg=vlm_cfg,
    )
    reobserve_record: Optional[dict[str, Any]] = None
    side_skip_confirm = False

    def _ret(
        outcome: str,
        *,
        grasp6d: Any = None,
        pre6d: Any = None,
        bf_info: Optional[dict[str, Any]] = None,
        tabletop_rpy: Optional[tuple[float, float, float]] = None,
        att_sel: Optional[dict[str, Any]] = None,
    ) -> SideStageResult:
        return SideStageResult(
            outcome=outcome, best=best, best_reach_m=best_reach_m,
            snap_color=snap_color, snap_depth=snap_depth,
            snap_grasps=snap_grasps, T_cam2base=T_cam2base,
            last_results=last_results, last_grasps=last_grasps,
            snap_display=snap_display, last_display=last_display,
            frozen=frozen, plane_fit=plane_fit, plane_corr=plane_corr,
            table_plane=table_plane, reobserve_record=reobserve_record,
            ik_check=ik_check, q_seed=q_seed, grasp6d=grasp6d, pre6d=pre6d,
            bf_info=bf_info, tabletop_rpy=tabletop_rpy,
            att_sel=att_sel or {}, side_skip_confirm=side_skip_confirm,
            side_dir=side_dir, side_images=side_images,
            side_record=side_record, need_ready=need_ready,
            ready_override_data=ready_override_data,
        )

    print("[Side] ready 位预规划：全池校验中（机械臂不动）…")
    grasp6d, pre6d, bf_info = run_attitude_select_for_frame(
        best, snap_depth, T_cam2base, table_plane, ik_check, q_preplan_seed,
        **sel_kw,
    )
    record_ready_bf_info(ready_obs, bf_info, fill_only=False)

    if grasp6d is None:
        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
        ops.side_write_rejected(
            project_root=ops.project_root,
            **_reject_args_kw(
                bf_info=bf_info, best=best, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
                T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                approach_mode=approach_mode, measure_mode=measure_mode,
                best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                reobserve_record=None, snap_color=snap_color, snap_depth=snap_depth,
                snap_display=snap_display, args_log=args_log,
            ),
        )
        remount_free_j1_fn(need_ready)
        return _ret("continue", bf_info=bf_info)

    pre_asel = bf_info.get("attitude_select") or {}
    pre_vkey = pre_asel.get("variant_key")
    q_grasp_pre = pre_asel.get("q_grasp_deg") or None
    prefer_keys = extract_prefer_keys(bf_info, limit=3)
    psi_plan = psi_from_grasp6d(grasp6d)
    psi_txt = (
        f" 进刀方位 {math.degrees(psi_plan):+.1f}°"
        if psi_plan is not None else ""
    )
    print(f"[Side] ready 预规划胜出 {pre_vkey}{psi_txt}，待确认后再移动")

    decision, side_dir, side_images, side_record, new_need = _handle_ready_confirm(
        asel=pre_asel, bf_info=bf_info, grasp6d=grasp6d, pre6d=pre6d,
        best=best, att_cfg=att_cfg, side_dir=side_dir, side_images=side_images,
        stop_record=stop_record, servo_dir_rel=servo_dir_rel,
        ready_obs=ready_obs, reobserve_record=reobserve_record,
        approach_mode=approach_mode, measure_mode=measure_mode,
        best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
        grasp_cfg=grasp_cfg, K=K, T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        cfg=cfg, snap_color=snap_color, snap_depth=snap_depth,
        snap_display=snap_display, args_log=args_log, last_display=last_display,
        estop=estop, controller=controller, cam=cam,
        window_name=window_name, display_scale=display_scale,
        abort_msg="[Side] 操作员在 ready 位放弃本次横向抓取（机械臂未移动）",
        ops=ops,
    )
    if decision == "estop":
        need_ready = bool(new_need)
        frozen = False
        last_display = None
        return _ret("continue", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info)
    if decision == "abort":
        remount_free_j1_fn(need_ready)
        return _ret("continue", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info)
    pre_confirmed = (decision == "confirm")

    ops.estop_ctx("G: re-observe move")
    try:
        if grasp_driver is not None and not dry_run:
            try:
                pre_open_m = float(plan_jaw_opening(
                    float(getattr(best, "jaw_width_m", 0.0) or 0.0),
                    startup_retry_cfg.jaw_margin_m,
                    startup_retry_cfg.min_open_m,
                    FULL_OPEN_M,
                )[0])
                grasp_driver.open_gripper(distance_m=pre_open_m, wait=False)
            except TypeError:
                pass
            except Exception as exc:
                print(f"[Gripper][WARN] 预开爪跳过（{exc}），将在 pregrasp 阶段开爪")
        reobserve_record = ops.reobserve(
            controller, cam, model, grasp_driver, yolo_opts, K,
            depth_quantile, obj_est, best.class_name,
            T_hand_eye, cfg, reobs,
            j1lead=j1lead_cfg if not stop_flag else None,
            side_observe_tilt_deg=ops.effective_side_observe_tilt(
                side_obs_tilt, float(best_reach_m or 0.0),
                winner_family=pre_asel.get("family"),
            ),
            side_observe_azimuth_rad=psi_plan,
            side_observe_azimuth_blend=float(
                reobs.get("side_observe_azimuth_blend", 0.5)
            ),
            observe_joint_ptp=True,
            max_joint_vel=get_max_joint_vel(cfg),
            max_joint_jerk=get_max_joint_jerk(cfg),
        )
    except EStopAbort:
        need_ready = not ops.estop_recover(
            estop, controller, cam, window_name, display_scale,
        )
        frozen = False
        last_display = None
        ops.estop_ctx("idle (live view)")
        return _ret("continue", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info)

    if reobserve_record["used"]:
        ready_obs.overwritten = True
        best = reobserve_record["best"]
        snap_color = reobserve_record["color"]
        snap_depth = reobserve_record["depth"]
        snap_grasps = reobserve_record["grasps"]
        T_cam2base = reobserve_record["T_cam2base"]
        ops.print_best_grasp(best)
        snap_display = ops.render_display(
            snap_color, snap_grasps, best, "OBSERVE",
            T_cam2base=T_cam2base, j1_limits=j1_limits,
            j1_margin_rad=j1_margin_rad,
        )
        last_display = snap_display
        ops.show_scaled(snap_display)
        last_results = reobserve_record["results"]
        last_grasps = snap_grasps
        if grasp_cfg.get("plane_correction"):
            T_cam2base, plane_fit, plane_corr = ops.fit_plane_and_correct(
                snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg,
            )
            table_plane = (
                plane_fit
                if (plane_fit is not None and not plane_corr["applied"])
                else None
            )
        ik_check, q_seed = ops.ik_chain_for_plan(
            controller, ready_cfg, min_joint_margin_rad=ik_margin,
        )
        grasp6d, pre6d, bf_info = run_attitude_select_for_frame(
            best, snap_depth, T_cam2base, table_plane,
            ik_check, q_seed, prefer_keys=prefer_keys, **sel_kw,
        )
        post_asel = bf_info.get("attitude_select") or {}
        post_asel["preplan_at_ready"] = {
            "variant_key": pre_vkey,
            "psi_deg": (None if psi_plan is None else round(math.degrees(psi_plan), 1)),
            "prefer_keys": list(prefer_keys),
        }
        if not bf_info.get("attitude_select"):
            bf_info["attitude_select"] = post_asel
    else:
        print(f"[G] Reobserve failed ({reobserve_record.get('reason', '?')}); using first detection")
        if reobserve_record.get("moved_to_observe"):
            ik_check, q_seed = ops.ik_chain_for_plan(
                controller, ready_cfg, min_joint_margin_rad=ik_margin,
            )
            grasp6d, pre6d, bf_info = run_attitude_select_for_frame(
                best, snap_depth, T_cam2base, table_plane,
                ik_check, q_seed,
                prefer_keys=([str(pre_vkey)] if pre_vkey else None),
                **sel_kw,
            )

    if grasp6d is None:
        print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
        ops.side_write_rejected(
            project_root=ops.project_root,
            **_reject_args_kw(
                bf_info=bf_info, best=best, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
                T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                approach_mode=approach_mode, measure_mode=measure_mode,
                best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                reobserve_record=reobserve_record, snap_color=snap_color,
                snap_depth=snap_depth, snap_display=snap_display, args_log=args_log,
            ),
        )
        if reobserve_record.get("moved_to_observe"):
            print("[Side] 精修无解——退回 ready")
            ops.trace_mark(grasp_driver, "return_ready")
            ops.estop_ctx("side reject -> ready")
            try:
                ops.move_ready_g(
                    controller, grasp_driver, ready_cfg,
                    j1lead_cfg if not stop_flag else None,
                )
            except EStopAbort:
                need_ready = not ops.estop_recover(
                    estop, controller, cam, window_name, display_scale,
                )
            ops.estop_ctx("idle (live view)")
        remount_free_j1_fn(need_ready)
        return _ret("continue", bf_info=bf_info)

    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
    asel = bf_info.get("attitude_select") or {}
    print(
        f"[G] attitude_select: family={asel.get('family')} "
        f"source={asel.get('source')} tilt={asel.get('tilt_deg')} "
        f"score={asel.get('score')}"
    )
    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
    if pre_confirmed:
        q_post = asel.get("q_grasp_deg") or None
        dq = None
        if (q_grasp_pre is not None and q_post is not None
                and len(q_post) == len(q_grasp_pre)):
            dq = max(abs(float(a) - float(b)) for a, b in zip(q_post, q_grasp_pre))
        if dq is None or dq <= 25.0:
            side_skip_confirm = True
        else:
            print(f"[Side][WARN] observe 精修后关节分支变化 {dq:.1f}°>25°，请二次确认")

    return _ret(
        "ok",
        grasp6d=grasp6d,
        pre6d=pre6d,
        bf_info=bf_info,
        tabletop_rpy=tabletop_rpy,
        att_sel=asel,
    )


def build_servo_adjust_hook(
    *,
    ops: Any,
    side_dir: Optional[Path],
    stop_dir: Optional[Path],
    args_stop: bool,
    args_dry_run: bool,
    best: Any,
    eff_vs_cfg: Any,
    obj_top_z: Optional[float],
    calc_grasp_z: float,
    is_z_clamped: bool,
    tip_beyond_m: float,
    obj_az_deg: float,
    j1_req_deg: float,
    j1_mar_deg: float,
    cur_j1_deg: Optional[float],
    cur_j1_rad: Optional[float],
    ro_j1_deg: Optional[float],
    model: Any,
    yolo_opts: dict[str, Any],
    grasp_driver: Any,
    controller: Any,
    cam: Any,
    T_hand_eye: Any,
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    K: Any,
    depth_quantile: float,
    eff_table_z_m: float,
    att_non_top: bool,
    planned_jaw_open_m: float,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    insertion_depth_m: float,
    obj_top_xyz: Any,
    servo_state: dict[str, Any],
    stop_record: dict[str, Any],
    direct_land_extra_m: float,
    side_reobs_cfg: dict[str, Any],
    run_top_wrap_retry: bool,
    retry_cfg: Any,
    pregrasp_offset_m: float,
    window_name: str,
    display_scale: float,
    j1lead_cfg: Any,
    descend_lin_vel_m_s: Any,
    to_pregrasp_lin_vel_m_s: Any,
    descend_min_duration_s: Any,
    descend_ease_out_alpha: Any,
    descend_settle_s: float,
    on_display_update: Callable[[np.ndarray], None],
) -> ServoHookBundle:
    """Construct ServoLogger, ServoContext and S6 pregrasp/wrap/retry hooks."""
    project_root = ops.project_root
    servo_dir = (
        (side_dir / "servo")
        if side_dir is not None
        else (
            (stop_dir / "servo")
            if (args_stop and not args_dry_run and stop_dir is not None)
            else (
                project_root
                / "Log"
                / "servo"
                / f"{time.strftime('%Y%m%d-%H%M%S')}_{best.class_name.replace(' ', '_')}"
                / "servo"
            )
        )
    )
    servo_dir_rel = str(servo_dir.relative_to(project_root))
    servo_logger = ServoLogger(servo_dir)
    servo_logger.set_config(eff_vs_cfg)
    servo_logger.set_metadata(
        object_top_z_m=obj_top_z,
        calculated_grasp_z_m=calc_grasp_z,
        z_clamped=is_z_clamped,
        fingertip_beyond_tcp_m=tip_beyond_m,
        obj_azimuth_deg=obj_az_deg,
        j1_needed_deg=j1_req_deg,
        j1_margin_deg=j1_mar_deg,
        current_j1_deg=cur_j1_deg,
        current_j1_rad=cur_j1_rad,
        ready_override_j1_deg=ro_j1_deg,
    )

    def _servo_detect(img):
        return model.predict(
            img,
            verbose=False,
            device=yolo_opts.get("device", "cpu"),
            conf=float(yolo_opts.get("conf", 0.25)),
            iou=float(yolo_opts.get("iou", 0.45)),
        )

    def _servo_feedback_ok() -> bool:
        if grasp_driver is None or not hasattr(grasp_driver, "_arm"):
            return False
        q = grasp_driver._arm.get_state(request_feedback=False)[0][: grasp_driver._n]
        q_arr = np.asarray(q, dtype=np.float64)
        return bool(np.all(np.isfinite(q_arr)) and not np.all(np.abs(q_arr) < 1e-9))

    def _servo_get_tcp_pose():
        if grasp_driver is None or not hasattr(grasp_driver, "get_tcp_pose"):
            return None
        return grasp_driver.get_tcp_pose()

    last_servo_dur = [0.5]

    def _servo_safe_move(p6d: tuple[float, ...], dur: float) -> bool:
        safe_dur = dur
        if hasattr(controller, "_model") and getattr(controller, "_running", False):
            try:
                q_seed = ops.read_arm_joint_positions(controller)
                ik_check = make_controller_ik_check(controller)
                T_start = (
                    grasp_driver.get_tcp_pose()
                    if (grasp_driver is not None and hasattr(grasp_driver, "get_tcp_pose"))
                    else pose6d_to_mat4(*p6d)
                )
                T_goal = pose6d_to_mat4(*p6d)
                max_jvel = get_max_joint_vel(cfg)
                calc_dur, info = ops.plan_safe_duration(
                    ik_check, q_seed, T_start, T_goal, nominal_s=dur, max_joint_vel=max_jvel,
                )
                if calc_dur is None:
                    print("[Motion][WARN] 伺服移动 safe duration IK 失败，取消本步移动")
                    return False
                safe_dur = calc_dur
                if info.get("extended"):
                    print(
                        f"[Motion] 伺服移动延长 {info['nominal_duration_s']:.1f}→{info['duration_s']:.1f} s"
                        f"（{info['worst_joint_name']} 预测峰值 {info['max_joint_vel_nominal']:.2f}→{info['max_joint_vel_final']:.2f} rad/s）"
                    )
            except Exception:
                pass
        last_servo_dur[0] = safe_dur
        return controller.move_to_traj(*p6d, duration=safe_dur)

    def _servo_safe_wait(dur: float) -> None:
        ops.wait_motion(controller, last_servo_dur[0])

    def _servo_side_ptp_move(p6d: tuple[float, ...], dur: float) -> bool:
        try:
            return ops.pregrasp_ptp(
                controller,
                grasp_driver,
                pose6d_to_mat4(*p6d),
                nominal_s=max(float(dur), 0.20),
                max_joint_vel=get_max_joint_vel(cfg),
                max_line_dev_m=0.006,
                table_z_m=eff_table_z_m,
                max_joint_jerk=eff_vs_cfg.oneshot_max_jerk_rad_s3,
                label="servo-align",
            )
        except EStopAbort:
            raise
        except Exception as exc:
            print(f"[Servo][WARN] 对正 PTP 异常（{exc}）——本步不移动")
            return False

    def _servo_show_frame(vis_bgr: np.ndarray, tag: str) -> None:
        try:
            disp = np.asarray(vis_bgr)
            on_display_update(disp)
            ops.show_scaled(disp, f"[G: {tag}]")
            if ops.waitkey_pumps_real_events(ops.cv2.waitKey):
                ops.cv2.waitKey(1)
        except Exception:
            pass

    def _servo_ik_precheck(cand_g6d: tuple[float, ...]) -> bool:
        if not (hasattr(controller, "_model") and getattr(controller, "_running", False)):
            return True
        try:
            n = int(getattr(controller, "_n", 6))
            ik_check = make_controller_ik_check(controller)
            T_goal = pose6d_to_mat4(*cand_g6d)
            seeds: list[np.ndarray] = []
            try:
                seeds.append(np.asarray(controller._q_target[:n], dtype=np.float64))
            except Exception:
                pass
            try:
                seeds.append(np.asarray(ops.read_arm_joint_positions(controller), dtype=np.float64))
            except Exception:
                pass
            for qs in seeds:
                if ik_check(T_goal, qs) is not None:
                    return True
            return not seeds
        except Exception:
            return True

    def _servo_measure_table_z(depth_img, mask_img, center_xyz):
        try:
            T_cb = ops.cam_to_base(T_hand_eye, grasp_driver, cfg)
        except Exception:
            return None
        try:
            return measure_local_table_z(depth_img, mask_img, K, T_cb, center_xyz)
        except Exception:
            return None

    servo_ctx = ServoContext(
        get_frame=cam.get_frame,
        detect=_servo_detect,
        cam_to_base=lambda: ops.cam_to_base(T_hand_eye, grasp_driver, cfg),
        measure_table_z_fn=_servo_measure_table_z,
        move=(_servo_side_ptp_move if att_non_top else _servo_safe_move),
        wait_motion=((lambda _d: None) if att_non_top else _servo_safe_wait),
        feedback_ok=_servo_feedback_ok,
        estop_check=ops.estop_check,
        estop_present=lambda: ops.estop_get() is not None,
        K=K,
        depth_quantile=depth_quantile,
        class_name=best.class_name,
        get_tcp_pose=_servo_get_tcp_pose,
        fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
        finger_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.04)),
        table_z_m=eff_table_z_m,
        fingertip_clearance_m=float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
        finger_half_thickness_m=float(
            (grasp_cfg.get("attitude_select") or {}).get("finger_half_thickness_m")
            or (grasp_cfg.get("ik_candidates") or {}).get("finger_half_thickness_m")
            or 0.008
        ),
        mask_erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
        allowed_sources=(
            ("top_surface",) if att_non_top
            else ("top_surface", "cam_position", "rgb_centroid")
        ),
        jaw_is_full_open=(abs(planned_jaw_open_m - FULL_OPEN_M) < 1e-4),
        on_annotated_frame=_servo_show_frame,
        ik_precheck=_servo_ik_precheck,
        wait_still=(
            lambda min_s: ops.wait_arm_still(
                grasp_driver,
                min_s,
                max_wait_s=eff_vs_cfg.oneshot_settle_max_s,
                still_deg=eff_vs_cfg.oneshot_still_deg,
            )
        ),
        T_hand_eye=T_hand_eye,
    )

    if args_dry_run:
        dry_res = ops.run_visual_servo(
            servo_ctx,
            eff_vs_cfg,
            grasp6d=grasp6d,
            pre6d=pre6d,
            insertion_depth_m=insertion_depth_m,
            logger=servo_logger,
            dry_run=True,
            object_top_xyz=obj_top_xyz,
        )
        print(f"[Servo][dry-run] reason={dry_res.reason.value} offset={dry_res.offset}")
        return ServoHookBundle(
            servo_dir=servo_dir, servo_dir_rel=servo_dir_rel,
            pregrasp_adjust_hook=None, pre_close_check=None, retry_runner=None,
        )

    outer_grasp6d = grasp6d
    servo_obj_top = obj_top_xyz

    def pregrasp_adjust_hook(
        xg,
        yg,
        *,
        zg,
        pre6d,
        grasp6d=outer_grasp6d,
        dz_tilt=0.0,
        _obj_top=servo_obj_top,
    ):
        servo_state["dz_tilt"] = float(dz_tilt)
        res = ops.run_visual_servo(
            servo_ctx,
            eff_vs_cfg,
            grasp6d=grasp6d,
            pre6d=pre6d,
            insertion_depth_m=insertion_depth_m,
            logger=servo_logger,
            z_lift_m=float(dz_tilt),
            object_top_xyz=_obj_top,
            advance_tool_x_m=(
                float(direct_land_extra_m)
                if side_reobs_cfg.get("direct_s6_advance", False)
                else 0.0
            ),
        )
        servo_state["result"] = res
        stop_record["visual_servo"] = servo_logger.summary_dict(res)
        if res.reason in (Termination.FEEDBACK_LOST, Termination.ESTOP_INACTIVE):
            raise ServoAbort(res.reason)
        if res.reason is Termination.TARGET_LOST and eff_vs_cfg.oneshot_retreat_on_target_lost:
            raise ServoAbort(res.reason)
        if not getattr(res, "applied", True):
            return None
        if res.offset is None or float(np.linalg.norm(
                np.asarray(res.offset, dtype=np.float64))) < 1e-9:
            return None
        return res.offset

    pre_close_check = None
    if run_top_wrap_retry:
        def pre_close_check(g6d, _obj_top=servo_obj_top):  # noqa: F811
            res = servo_state["result"]
            if _obj_top is not None:
                ref = np.asarray(_obj_top, dtype=np.float64).copy()
                if res is not None and res.offset:
                    for i, val in enumerate(res.offset[:3]):
                        ref[i] += float(val)
                pre_close_ref = ref
            else:
                pre_close_ref = None
            wres = ops.wrap_check(
                servo_ctx,
                eff_vs_cfg,
                grasp6d=g6d,
                insertion_depth_m=insertion_depth_m,
                logger=servo_logger,
                z_lift_m=float(servo_state["dz_tilt"]),
                object_top_xyz=pre_close_ref,
            )
            if res is not None:
                servo_logger.write_summary(res, wrap=wres)
                stop_record["visual_servo"] = servo_logger.summary_dict(res, wrap=wres)
            elif wres is not None:
                stop_record["visual_servo"] = {"wrap_check": wres}
            return wres

    retry_runner = None
    if run_top_wrap_retry and retry_cfg.enabled and not args_stop and not args_dry_run:
        def _run_retry(
            *,
            trigger: str,
            attempt1_grasp6d: tuple[float, ...],
            attempt1_pre6d: tuple[float, ...],
            attempt1_base_z: float,
            attempt1_base_pre_z: float,
            attempt1_dz_tilt: float,
            attempt1_wrap_res: Optional[dict[str, Any]],
            _servo_ctx=servo_ctx,
            _vs_cfg=eff_vs_cfg,
            _retry_cfg=retry_cfg,
            _session_dir=servo_dir.parent,
            _obj_top=servo_obj_top,
            _state=servo_state,
            held_out=None,
            exec_report=None,
            pre_close_photo=None,
        ) -> bool:
            return ops.retry_grasp(
                trigger=trigger,
                attempt1_grasp6d=attempt1_grasp6d,
                attempt1_pre6d=attempt1_pre6d,
                attempt1_base_z=attempt1_base_z,
                attempt1_base_pre_z=attempt1_base_pre_z,
                attempt1_dz_tilt=attempt1_dz_tilt,
                attempt1_wrap_res=attempt1_wrap_res,
                controller=controller,
                grasp_driver=grasp_driver,
                ready_cfg=ready_cfg,
                retry_cfg=_retry_cfg,
                servo_ctx=_servo_ctx,
                vs_cfg=_vs_cfg,
                insertion_depth_m=insertion_depth_m,
                session_dir=_session_dir,
                obj_top_xyz=_obj_top,
                attempt1_servo_result=_state.get("result"),
                pregrasp_offset_m=pregrasp_offset_m,
                cam=cam,
                window_name=window_name,
                display_scale=display_scale,
                held_out=held_out,
                j1lead=j1lead_cfg if not args_stop else None,
                exec_report=exec_report,
                pre_close_photo=pre_close_photo,
                descend_lin_vel_m_s=descend_lin_vel_m_s,
                to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
                descend_min_duration_s=descend_min_duration_s,
                descend_ease_out_alpha=descend_ease_out_alpha,
                descend_settle_s=descend_settle_s,
            )

        retry_runner = _run_retry

    return ServoHookBundle(
        servo_dir=servo_dir,
        servo_dir_rel=servo_dir_rel,
        pregrasp_adjust_hook=pregrasp_adjust_hook,
        pre_close_check=pre_close_check,
        retry_runner=retry_runner,
    )


def start_continuous_obs_session(
    *,
    ops: Any,
    args_observe_log: bool,
    args_dry_run: bool,
    args_cam_sync: bool,
    args_side: bool,
    side_reobs_cfg: dict[str, Any],
    T_hand_eye: Any,
    T_cam2base: Optional[np.ndarray],
    grasp_driver: Any,
    controller: Any,
    cam: Any,
    predict_live: Callable[[np.ndarray], list[Any]],
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    K: Any,
    best: Any,
    bf_info: Optional[dict[str, Any]],
    resolved_rt_backend: str,
    resolved_planner_backend: str,
    stop_hook: Optional[Callable[..., Any]],
    pregrasp_adjust_hook: Optional[Callable[..., Any]],
    pre_close_check: Optional[Callable[..., Any]],
    retry_runner: Optional[Callable[..., Any]],
    pre_close_photo: Optional[Callable[..., Any]],
    compose_cam_to_base_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any]], np.ndarray],
    set_active_recorder: Callable[[Optional[ContinuousObsRecorder]], None],
) -> ContinuousObsSessionResult:
    """Start read-only ContinuousObsRecorder and wrap execution hooks."""
    out_stop = stop_hook
    out_adj = pregrasp_adjust_hook
    out_pcc = pre_close_check
    out_retry = retry_runner
    out_photo = pre_close_photo

    if not (
        (args_observe_log or side_reobs_cfg.get("side_mode") == "continuous_retarget")
        and not args_dry_run
        and T_hand_eye is not None
        and grasp_driver is not None
    ):
        return ContinuousObsSessionResult(
            obs_rec=None, stop_hook=out_stop, pregrasp_adjust_hook=out_adj,
            pre_close_check=out_pcc, retry_runner=out_retry, pre_close_photo=out_photo,
        )

    obs_model = getattr(grasp_driver, "_model", None)
    obs_ee_fid = getattr(controller, "_end_frame_id", None)
    obs_pin_data = (
        obs_model.createData()
        if (obs_model is not None and hasattr(obs_model, "createData"))
        else None
    )
    if obs_pin_data is not None and obs_ee_fid is not None:
        import pinocchio as _pin

        def _obs_fk_cam2base(q_arm: np.ndarray) -> np.ndarray:
            pad = getattr(grasp_driver, "_pad_q_for_model", None)
            if pad is not None:
                q_full = pad(obs_model, q_arm, int(getattr(controller, "_n", 6)))
            else:
                q_full = np.zeros(obs_model.nq, dtype=np.float64)
                q_full[: min(len(q_arm), obs_model.nq)] = q_arm[: min(len(q_arm), obs_model.nq)]
            _pin.forwardKinematics(obs_model, obs_pin_data, q_full)
            _pin.updateFramePlacements(obs_model, obs_pin_data)
            T_ee = np.asarray(obs_pin_data.oMf[obs_ee_fid].homogeneous, dtype=np.float64)
            return compose_cam_to_base_fn(T_ee, T_hand_eye, cfg)
    else:
        def _obs_fk_cam2base(_q_arm: np.ndarray) -> np.ndarray:
            return ops.cam_to_base(T_hand_eye, grasp_driver, cfg)

    def _obs_get_q() -> Optional[np.ndarray]:
        fn = getattr(grasp_driver, "_cached_arm_q", None)
        return fn(poll=False) if fn is not None else None

    def _obs_get_stage() -> str:
        tr = getattr(grasp_driver, "_trace", None)
        ms = getattr(tr, "_marks", None) if tr is not None else None
        if ms:
            return str(ms[-1].get("label", "motion"))
        return "motion"

    obs_rec = ContinuousObsRecorder(
        cam=cam,
        predict_fn=predict_live,
        get_q_fn=_obs_get_q,
        fk_cam2base_fn=_obs_fk_cam2base,
        get_stage_fn=_obs_get_stage,
        erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
        min_points=int(grasp_cfg.get("min_cloud_points", 30)),
        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
        lookup_q_fn=(
            (lambda t: grasp_driver._rt_core.lookup_q_meas(t))
            if getattr(grasp_driver, "_rt_core", None) is not None else None
        ),
        enable_fuser=bool(side_reobs_cfg.get("side_mode") == "continuous_retarget"),
    )
    set_active_recorder(obs_rec)

    def _wrap_obs_pause(fn: Optional[Callable[..., Any]], label: str) -> Optional[Callable[..., Any]]:
        if fn is None:
            return None

        def _wrapped(*a: Any, **kw: Any) -> Any:
            with obs_rec.paused(label):
                return fn(*a, **kw)

        return _wrapped

    out_stop = _wrap_obs_pause(stop_hook, "stop_hook")
    out_adj = _wrap_obs_pause(pregrasp_adjust_hook, "visual_servo")
    out_pcc = _wrap_obs_pause(pre_close_check, "pre_close_check")
    out_retry = _wrap_obs_pause(retry_runner, "retry_runner")
    out_photo = _wrap_obs_pause(pre_close_photo, "pre_close_photo")

    seed_xyz = (bf_info or {}).get("object_top_xyz_m")
    if seed_xyz is None and T_cam2base is not None and getattr(best, "position", None) is not None:
        seed_xyz = (
            T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
            + T_cam2base[:3, 3]
        ).tolist()
    obs_rec.start_session(
        target_class=best.class_name,
        seed_base_xyz=seed_xyz,
        K=K,
        T_hand_eye=T_hand_eye,
        hand_eye_comp_m=(cfg.get("calibration") or {}).get("hand_eye_compensation_m"),
        extra_meta={
            "rt_backend": resolved_rt_backend,
            "planner_backend": resolved_planner_backend,
            "align_mode": getattr(cam, "active_align_mode", "unknown"),
            "color_profile": getattr(cam, "actual_color_profile", None),
            "depth_profile": getattr(cam, "actual_depth_profile", None),
            "frame_sync": bool(args_cam_sync),
            "side": bool(args_side),
            "side_mode": side_reobs_cfg.get("side_mode"),
        },
    )
    print(
        f"[Obs] 只读持续观测已启动 target={best.class_name!r} "
        f"(align={getattr(cam, 'active_align_mode', 'unknown')}, "
        f"rt={resolved_rt_backend})"
    )
    return ContinuousObsSessionResult(
        obs_rec=obs_rec,
        stop_hook=out_stop,
        pregrasp_adjust_hook=out_adj,
        pre_close_check=out_pcc,
        retry_runner=out_retry,
        pre_close_photo=out_photo,
    )


def build_retarget_ctx(
    *,
    side_reobs_cfg: dict[str, Any],
    obs_rec: Optional[ContinuousObsRecorder],
    stop_flag: bool,
    bf_info: Optional[dict[str, Any]],
    grasp6d: tuple[float, ...],
    eff_vs_cfg: Any,
    grasp_cfg: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Build C2 retarget_ctx dict when continuous_retarget is active."""
    if not (
        side_reobs_cfg.get("side_mode") == "continuous_retarget"
        and obs_rec is not None
        and not stop_flag
    ):
        return None
    Rg = pose6d_to_mat4(*grasp6d)[:3, :3]
    return {
        "config": dict(side_reobs_cfg),
        "seed_top_xyz": (bf_info or {}).get("object_top_xyz_m"),
        "snapshot_fn": lambda: obs_rec.get_fused_snapshot(),
        "oneshot_side_insertion_m": float(eff_vs_cfg.oneshot_side_insertion_m),
        "oneshot_z_down_limit_m": float(eff_vs_cfg.oneshot_z_down_limit_m),
        "oneshot_z_up_limit_m": float(eff_vs_cfg.oneshot_z_up_limit_m),
        "oneshot_live_table_clear_m": float(eff_vs_cfg.oneshot_live_table_clear_m),
        "palm_drop_m": float(palm_housing_floor_drop_m(Rg)),
        "tip_drop_m": float(fingertip_floor_drop_m(Rg)),
        "fingertip_clearance_m": float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
    }


def run_legacy_select_stage(
    *,
    ops: Any,
    best: Any,
    best_reach_m: Any,
    snap_color: Any,
    snap_depth: Any,
    snap_grasps: Any,
    T_cam2base: Optional[np.ndarray],
    last_results: Any,
    last_grasps: Any,
    snap_display: Any,
    last_display: Any,
    frozen: bool,
    plane_fit: Any,
    plane_corr: Any,
    table_plane: Any,
    ready_obs: ReadyObservation,
    side_dir: Optional[Path],
    side_images: list[str],
    side_record: Optional[dict[str, Any]],
    need_ready: bool,
    ready_override_data: Optional[dict[str, Any]],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    K: Any,
    T_hand_eye: Any,
    depth_quantile: float,
    max_reach: float,
    fallback_max_reach: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    att_cfg: Any,
    att_scored: bool,
    grasp_cfg: dict[str, Any],
    att_failed_keys: list[str],
    cfg: dict[str, Any],
    approach_mode: str,
    measure_mode: str,
    ready_cfg: dict[str, Any],
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    table_z_m: float,
    steepest_max_tilt: float,
    side_env: Any,
    reobs: dict[str, Any],
    side_obs_tilt: Optional[float],
    j1lead_cfg: Any,
    stop_flag: bool,
    estop: Any,
    window_name: str,
    display_scale: float,
    dry_run: bool,
    args_log: bool,
    stop_record: dict[str, Any],
    remount_free_j1_fn: Callable[[bool], None],
    vlm_advice: Any = None,
    vlm_cfg: Any = None,
) -> SideStageResult:
    """Non-preplan reobserve + attitude_select / build_base_frame_grasp path."""
    reobserve_record: Optional[dict[str, Any]] = None
    ik_check = None
    q_seed = None

    def _ret(
        outcome: str,
        *,
        grasp6d: Any = None,
        pre6d: Any = None,
        bf_info: Optional[dict[str, Any]] = None,
        tabletop_rpy: Optional[tuple[float, float, float]] = None,
        att_sel: Optional[dict[str, Any]] = None,
    ) -> SideStageResult:
        return SideStageResult(
            outcome=outcome, best=best, best_reach_m=best_reach_m,
            snap_color=snap_color, snap_depth=snap_depth,
            snap_grasps=snap_grasps, T_cam2base=T_cam2base,
            last_results=last_results, last_grasps=last_grasps,
            snap_display=snap_display, last_display=last_display,
            frozen=frozen, plane_fit=plane_fit, plane_corr=plane_corr,
            table_plane=table_plane, reobserve_record=reobserve_record,
            ik_check=ik_check, q_seed=q_seed, grasp6d=grasp6d, pre6d=pre6d,
            bf_info=bf_info, tabletop_rpy=tabletop_rpy,
            att_sel=att_sel or {}, side_skip_confirm=False,
            side_dir=side_dir, side_images=side_images,
            side_record=side_record, need_ready=need_ready,
            ready_override_data=ready_override_data,
        )

    if reobs.get("enabled") and not dry_run and approach_mode != "camera_ray" and controller is not None:
        obj_est = (
            T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
            + T_cam2base[:3, 3]
        )
        ops.estop_ctx("G: re-observe move")
        try:
            reobserve_record = ops.reobserve(
                controller, cam, model, grasp_driver, yolo_opts, K,
                depth_quantile, obj_est, best.class_name, T_hand_eye, cfg, reobs,
                j1lead=j1lead_cfg if not stop_flag else None,
                side_observe_tilt_deg=side_obs_tilt,
            )
        except EStopAbort:
            need_ready = not ops.estop_recover(
                estop, controller, cam, window_name, display_scale,
            )
            frozen = False
            last_display = None
            ops.estop_ctx("idle (live view)")
            return _ret("continue")
        if reobserve_record["used"]:
            ready_obs.overwritten = True
            best = reobserve_record["best"]
            snap_color = reobserve_record["color"]
            snap_depth = reobserve_record["depth"]
            snap_grasps = reobserve_record["grasps"]
            T_cam2base = reobserve_record["T_cam2base"]
            ops.print_best_grasp(best)
            snap_display = ops.render_display(
                snap_color, snap_grasps, best, "OBSERVE",
                T_cam2base=T_cam2base, j1_limits=j1_limits, j1_margin_rad=j1_margin_rad,
            )
            last_display = snap_display
            ops.show_scaled(snap_display)
            last_results = reobserve_record["results"]
            last_grasps = snap_grasps
            if grasp_cfg.get("plane_correction"):
                T_cam2base, plane_fit, plane_corr = ops.fit_plane_and_correct(
                    snap_depth, K, T_cam2base, snap_grasps, table_z_m, grasp_cfg,
                )
                table_plane = (
                    plane_fit if (plane_fit is not None and not plane_corr["applied"]) else None
                )
        else:
            print(f"[G] Reobserve failed ({reobserve_record.get('reason', '?')}); using first detection")

    if approach_mode == "steepest":
        ik_margin = (
            math.radians(float(att_cfg.ik_margin_deg))
            if att_scored else math.radians(10.0)
        )
        ik_check, q_seed = ops.ik_chain_for_plan(
            controller, ready_cfg, min_joint_margin_rad=ik_margin,
        )

    if approach_mode == "camera_ray" and measure_mode == "center_pixel":
        grasp6d, pre6d = ops.transform_grasp_pose_to_base(
            best.position, best.tcp_rotation, T_cam2base,
            pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        )
        return _ret("ok", grasp6d=grasp6d, pre6d=pre6d, bf_info=None, tabletop_rpy=None, att_sel={})

    if att_scored:
        grasp6d, pre6d, bf_info = run_attitude_select_for_frame(
            best, snap_depth, T_cam2base, table_plane, ik_check, q_seed,
            **_select_kw_from(
                ops=ops, controller=controller, K=K, table_z_m=table_z_m,
                att_cfg=att_cfg, grasp_cfg=grasp_cfg, att_failed_keys=att_failed_keys,
                cfg=cfg, measure_mode=measure_mode, ready_cfg=ready_cfg,
                pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
                steepest_max_tilt=steepest_max_tilt, max_reach=max_reach, side_env=side_env,
                vlm_advice=vlm_advice, vlm_cfg=vlm_cfg,
            ),
        )
        if grasp6d is None:
            print(f"[G] {bf_info.get('rejected', 'no attitude candidate')}")
            if side_env is not None and not stop_flag and not dry_run:
                ops.side_write_rejected(
                    project_root=ops.project_root,
                    **_reject_args_kw(
                        bf_info=bf_info, best=best, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
                        T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
                        approach_mode=approach_mode, measure_mode=measure_mode,
                        best_reach_m=best_reach_m, plane_fit=plane_fit, plane_corr=plane_corr,
                        reobserve_record=reobserve_record, snap_color=snap_color,
                        snap_depth=snap_depth, snap_display=snap_display, args_log=args_log,
                    ),
                )
            if (reobserve_record or {}).get("moved_to_observe"):
                ops.trace_mark(grasp_driver, "return_ready")
                ops.estop_ctx("side reject -> ready")
                try:
                    ops.move_ready_g(
                        controller, grasp_driver, ready_cfg,
                        j1lead_cfg if not stop_flag else None,
                    )
                except EStopAbort:
                    need_ready = not ops.estop_recover(
                        estop, controller, cam, window_name, display_scale,
                    )
                ops.estop_ctx("idle (live view)")
            remount_free_j1_fn(need_ready)
            return _ret("continue", bf_info=bf_info)
        tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
        asel = bf_info.get("attitude_select") or {}
        print(
            f"[G] attitude_select: family={asel.get('family')} "
            f"source={asel.get('source')} tilt={asel.get('tilt_deg')} "
            f"score={asel.get('score')}"
        )
        print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
        return _ret(
            "ok", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info,
            tabletop_rpy=tabletop_rpy, att_sel=asel,
        )

    steepest_fallback = str(grasp_cfg.get("steepest_fallback", "camera_ray")).strip().lower()
    grasp6d, pre6d, bf_info = build_base_frame_grasp(
        best, snap_depth, K, T_cam2base,
        approach_mode=approach_mode, measure_mode=measure_mode,
        ready_pitch_rad=float(ready_cfg.get("pitch", 0.7)),
        fixed_pitch_rad=grasp_cfg.get("fixed_pitch_rad"),
        pregrasp_offset_m=pregrasp_offset_m, insertion_depth_m=insertion_depth_m,
        table_z_m=table_z_m,
        min_base_z_m=float(grasp_cfg.get("min_base_z_m", -0.01)),
        fingertip_clearance_m=float(grasp_cfg.get("fingertip_clearance_m", 0.005)),
        top_band_m=float(grasp_cfg.get("top_band_m", 0.008)),
        erode_px=int(grasp_cfg.get("mask_erode_px", 3)),
        min_cloud_points=int(grasp_cfg.get("min_cloud_points", 30)),
        ik_check=ik_check, q_seed=q_seed,
        steepest_max_tilt_deg=steepest_max_tilt,
        steepest_step_deg=float(grasp_cfg.get("steepest_step_deg", 5.0)),
        steepest_square_ratio=float(grasp_cfg.get("steepest_square_ratio", 1.3)),
        steepest_max_open_m=float(grasp_cfg.get("steepest_max_open_m", 0.075)),
        steepest_fallback=steepest_fallback,
        fingertip_beyond_tcp_m=float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0)),
        finger_half_thickness_m=float(
            (grasp_cfg.get("ik_candidates") or {}).get("finger_half_thickness_m", 0.008)
        ),
        table_plane=table_plane, max_reach_m=max_reach,
        fallback_max_reach_m=fallback_max_reach,
    )
    if grasp6d is None:
        _tgt = bf_info.get("object_top_xyz_m") or (0.0, 0.0, 0.0)
        _reach = math.hypot(float(_tgt[0]), float(_tgt[1]))
        _msg = (
            f"[G] {bf_info.get('rejected', 'no reachable attitude')} — "
            f"目标距离 {_reach:.3f} m，max_reach_m={max_reach:.3f} m，"
            f"steepest_max_tilt_deg={steepest_max_tilt:.0f}°"
        )
        if steepest_fallback == "camera_ray" and fallback_max_reach > 0.0 and _reach > fallback_max_reach:
            _msg += f"；超出 camera_ray 回退范围（fallback_max_reach_m={fallback_max_reach:.3f} m），不回退"
        print(_msg)
        return _ret("continue", bf_info=bf_info)
    if bf_info.get("fallback") == "camera_ray":
        stop_record["steepest_fallback"] = {
            "fallback": "camera_ray",
            "reason": bf_info.get("fallback_reason") or bf_info.get("rejected"),
        }
        print("[G][WARN] steepest 无水平姿态可达，回退 camera_ray（两指可能不等高）")
    elif approach_mode == "steepest":
        print(f"[G] steepest: tilt={bf_info['tilt_deg']}deg dir={bf_info['tilt_dir']} open_axis={bf_info['open_axis']}")
    tabletop_rpy = (grasp6d[3], grasp6d[4], grasp6d[5])
    print(f"[Grasp] base-frame path: approach={approach_mode} measure={bf_info['measure']['source']}")
    return _ret("ok", grasp6d=grasp6d, pre6d=pre6d, bf_info=bf_info, tabletop_rpy=tabletop_rpy)


def prepare_grasp_execution_prep(
    *,
    ops: Any,
    args: Any,
    best: Any,
    bf_info: Optional[dict[str, Any]],
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    ik_check: Any,
    q_seed: Any,
    att_scored: bool,
    att_cfg: Any,
    side_preplan: bool,
    side_dir: Optional[Path],
    stop_dir: Optional[Path],
    stop_record: dict[str, Any],
    table_z_m: float,
    pregrasp_offset_m: float,
    insertion_depth_m: float,
    K: Any,
    T_hand_eye: Any,
    T_cam2base: Any,
    depth_quantile: float,
    j1_limits: tuple[float, float],
    j1_margin_rad: float,
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    j1lead_cfg: Any,
    side_reobs_cfg: dict[str, Any],
    descend_lin_vel_m_s: Any,
    to_pregrasp_lin_vel_m_s: Any,
    descend_min_duration_s: Any,
    descend_ease_out_alpha: Any,
    descend_settle_s: float,
    ready_override_data: Optional[dict[str, Any]],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    model: Any,
    yolo_opts: dict[str, Any],
    window_name: str,
    display_scale: float,
) -> dict[str, Any]:
    """Compute stop_record telemetry, S6 servo config, and direct landing backoff."""
    obj_top_xyz = None if bf_info is None else bf_info.get("object_top_xyz_m")
    eff_table_z_m = (
        float(bf_info["z_floor_table_m"])
        if (bf_info is not None and "z_floor_table_m" in bf_info)
        else float(table_z_m)
    )
    obj_top_z = (
        float(obj_top_xyz[2])
        if obj_top_xyz is not None
        else (
            float(bf_info["object_top_xyz_m"][2])
            if (bf_info and "object_top_xyz_m" in bf_info)
            else None
        )
    )
    calc_grasp_z = (
        float(bf_info["calculated_grasp_z_m"])
        if (bf_info and "calculated_grasp_z_m" in bf_info)
        else float(grasp6d[2])
    )
    is_z_clamped = bool(bf_info["z_clamped"]) if (bf_info and "z_clamped" in bf_info) else False
    tip_beyond_m = float(grasp_cfg.get("fingertip_beyond_tcp_m", 0.0))
    p_best = (
        T_cam2base[:3, :3] @ np.asarray(best.position, dtype=np.float64)
        + T_cam2base[:3, 3]
    )
    obj_az_rad = math.atan2(p_best[1], p_best[0])
    obj_az_deg = float(math.degrees(obj_az_rad))
    j1_req_deg = float(math.degrees(j1_needed_rad((p_best[0], p_best[1]))))
    j1_mar_deg = float(math.degrees(j1_reach_margin_rad((p_best[0], p_best[1]), j1_limits[0], j1_limits[1])))
    q_arm_meas = ops.read_arm_joint_positions(controller)
    cur_j1_rad = float(q_arm_meas[0]) if (q_arm_meas is not None and len(q_arm_meas) > 0) else None
    cur_j1_deg = float(math.degrees(cur_j1_rad)) if cur_j1_rad is not None else None
    ro_j1_deg = float(ready_override_data["j1_deg"]) if ready_override_data else None

    stop_record.update(
        object_top_z_m=obj_top_z,
        calculated_grasp_z_m=calc_grasp_z,
        z_clamped=is_z_clamped,
        fingertip_beyond_tcp_m=tip_beyond_m,
        obj_azimuth_deg=obj_az_deg,
        j1_needed_deg=j1_req_deg,
        j1_margin_deg=j1_mar_deg,
        current_j1_deg=cur_j1_deg,
        current_j1_rad=cur_j1_rad,
        ready_override_j1_deg=ro_j1_deg,
    )
    if ready_override_data is not None:
        stop_record["ready_override"] = ready_override_data
    try:
        vs_cfg = ops.parse_servo_config(grasp_cfg.get("visual_servo"))
    except ServoConfigError as exc:
        print(f"[Servo][ERROR] {exc}；回退非伺服流程")
        vs_cfg = ServoConfig()
    retry_cfg = parse_retry_config(grasp_cfg.get("retry"), vs_cfg)
    _att_sel = (bf_info or {}).get("attitude_select") or {}
    att_family = str(_att_sel.get("family") or "top")
    att_non_top = bool(att_scored and not ops.servo_allowed(att_cfg, att_family))
    _direct_non_top = bool(
        side_preplan and att_non_top
        and side_reobs_cfg["side_mode"] in ("j1_aim_direct", "continuous_retarget")
    )
    run_s6_servo = bool(vs_cfg.enabled and (not att_non_top or vs_cfg.oneshot_non_top))
    eff_vs_cfg = (
        ServoConfig(**{
            **vs_cfg.__dict__,
            "mode": "oneshot",
            "oneshot_plane_2d": bool(vs_cfg.oneshot_plane_2d),
            "oneshot_align_move": bool(vs_cfg.oneshot_align_move and not args.stop),
            "oneshot_retreat_on_target_lost": bool(_direct_non_top),
        })
        if (att_non_top and vs_cfg.oneshot_non_top)
        else ServoConfig(**{
            **vs_cfg.__dict__,
            "oneshot_plane_2d": False,
            "oneshot_align_move": False,
            "oneshot_retreat_on_target_lost": False,
            "oneshot_fwd_limit_m": 0.0,
            "oneshot_bwd_limit_m": 0.0,
        })
    )
    servo_state: dict[str, Any] = {"result": None, "dz_tilt": 0.0}
    _planned_jaw_open_m = float(plan_jaw_opening(
        float(getattr(best, "jaw_width_m", 0.0) or 0.0),
        retry_cfg.jaw_margin_m,
        retry_cfg.min_open_m,
        FULL_OPEN_M,
    )[0])
    if _direct_non_top:
        _planned_jaw_open_m = float(FULL_OPEN_M)

    _direct_d_land_m, _direct_land_extra_m = compute_direct_land_backoff(
        ops=ops, direct_non_top=_direct_non_top,
        side_mode=side_reobs_cfg["side_mode"], bf_info=bf_info, best=best,
        table_z_m=table_z_m, att_sel=_att_sel,
        pregrasp_offset_m=pregrasp_offset_m, grasp6d=grasp6d,
        controller=controller, cfg=cfg, ik_check=ik_check, q_seed=q_seed,
        att_cfg=att_cfg, tip_beyond_m=tip_beyond_m, grasp_cfg=grasp_cfg,
        side_reobs_cfg=side_reobs_cfg,
    )
    if att_non_top:
        if run_s6_servo:
            print(
                f"[Attitude] family={att_family} 非竖直姿态："
                "启用 oneshot 近距静拍修终点（跳过竖直 wrap/retry）"
            )
        else:
            print(
                f"[Attitude] family={att_family} 非竖直姿态："
                "跳过视觉伺服 / wrap 检查 / 重试倾角补偿（仅用 G2 reobserve 一次观测）"
            )
    servo_kw = dict(
        ops=ops, side_dir=side_dir, stop_dir=stop_dir,
        args_stop=bool(args.stop), args_dry_run=bool(args.dry_run),
        best=best, eff_vs_cfg=eff_vs_cfg, obj_top_z=obj_top_z,
        calc_grasp_z=calc_grasp_z, is_z_clamped=is_z_clamped,
        tip_beyond_m=tip_beyond_m, obj_az_deg=obj_az_deg,
        j1_req_deg=j1_req_deg, j1_mar_deg=j1_mar_deg,
        cur_j1_deg=cur_j1_deg, cur_j1_rad=cur_j1_rad,
        ro_j1_deg=ro_j1_deg, model=model, yolo_opts=yolo_opts,
        grasp_driver=grasp_driver, controller=controller, cam=cam,
        T_hand_eye=T_hand_eye, cfg=cfg, grasp_cfg=grasp_cfg,
        ready_cfg=ready_cfg, K=K, depth_quantile=depth_quantile,
        eff_table_z_m=eff_table_z_m, att_non_top=att_non_top,
        planned_jaw_open_m=_planned_jaw_open_m, grasp6d=grasp6d,
        pre6d=pre6d, insertion_depth_m=insertion_depth_m,
        obj_top_xyz=obj_top_xyz, servo_state=servo_state,
        stop_record=stop_record,
        direct_land_extra_m=float(_direct_land_extra_m),
        side_reobs_cfg=side_reobs_cfg,
        retry_cfg=retry_cfg,
        pregrasp_offset_m=pregrasp_offset_m, window_name=window_name,
        display_scale=display_scale, j1lead_cfg=j1lead_cfg,
        descend_lin_vel_m_s=descend_lin_vel_m_s,
        to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
        descend_min_duration_s=descend_min_duration_s,
        descend_ease_out_alpha=descend_ease_out_alpha,
        descend_settle_s=descend_settle_s,
    )
    return {
        "vs_cfg": vs_cfg,
        "att_non_top": att_non_top,
        "att_family": att_family,
        "att_sel": _att_sel,
        "run_s6_servo": run_s6_servo,
        "eff_vs_cfg": eff_vs_cfg,
        "servo_state": servo_state,
        "planned_jaw_open_m": _planned_jaw_open_m,
        "direct_land_extra_m": float(_direct_land_extra_m),
        "servo_kw": servo_kw,
    }


def execute_planned_grasp_stage(
    *,
    ops: Any,
    args: Any,
    prep: dict[str, Any],
    sv_bundle: Optional[ServoHookBundle],
    best: Any,
    bf_info: Optional[dict[str, Any]],
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    tabletop_rpy: Optional[tuple[float, float, float]],
    reobserve_record: Optional[dict[str, Any]],
    att_scored: bool,
    att_cfg: Any,
    att_failed_keys: list[str],
    asel: dict[str, Any],
    side_skip_confirm: bool,
    side_env: Any,
    side_dir: Optional[Path],
    side_images: list[str],
    side_record: Optional[dict[str, Any]],
    servo_dir_rel: Optional[str],
    stop_hook: Any,
    stop_record: dict[str, Any],
    exec_report: dict[str, Any],
    table_z_m: float,
    pregrasp_offset_m: float,
    K: Any,
    T_hand_eye: Any,
    T_cam2base: Any,
    cfg: dict[str, Any],
    grasp_cfg: dict[str, Any],
    ready_cfg: dict[str, Any],
    j1lead_cfg: Any,
    side_reobs_cfg: dict[str, Any],
    descend_lin_vel_m_s: Any,
    to_pregrasp_lin_vel_m_s: Any,
    to_pregrasp_scales: dict[str, Any],
    descend_min_duration_s: Any,
    descend_ease_out_alpha: Any,
    pregrasp_settle_s: float,
    descend_settle_s: float,
    side_descend: dict[str, Any],
    side_descend_scales: dict[str, Any],
    controller: Any,
    grasp_driver: Any,
    cam: Any,
    predict_live: Callable[[np.ndarray], list[Any]],
    resolved_rt_backend: str,
    resolved_planner_backend: str,
    estop: Any,
    window_name: str,
    display_scale: float,
    need_ready: bool,
    frozen: bool,
    last_display: Any,
    g_trace_start_mono: float,
    set_active_obs_recorder: Callable[[Any], None],
    remount_free_j1_fn: Callable[[bool], None],
    skip_return_ready: bool = False,
    remount_free_j1_on_done: bool = True,
) -> dict[str, Any]:
    """Post-selection confirm/continuous-obs/execution/trace tail for G."""
    _att_sel = prep["att_sel"]
    att_family = prep["att_family"]
    eff_vs_cfg = prep["eff_vs_cfg"]
    servo_state = prep["servo_state"]
    _planned_jaw_open_m = prep["planned_jaw_open_m"]
    _direct_land_extra_m = prep["direct_land_extra_m"]
    pregrasp_adjust_hook = None if sv_bundle is None else sv_bundle.pregrasp_adjust_hook
    pre_close_check = None if sv_bundle is None else sv_bundle.pre_close_check
    retry_runner = None if sv_bundle is None else sv_bundle.retry_runner
    if sv_bundle is not None:
        servo_dir_rel = sv_bundle.servo_dir_rel
    held_low: list = []
    _remount_cb = remount_free_j1_fn if remount_free_j1_on_done else (lambda _nr: None)
    _cls_name = str(getattr(best, "class_name", ""))

    (
        _confirm_abort, side_record, pre_close_photo,
        need_ready, frozen, last_display,
    ) = confirm_side_execution(
        ops=ops, att_sel=_att_sel, asel=asel, bf_info=bf_info, best=best,
        grasp6d=grasp6d, stop_record=stop_record, servo_dir_rel=servo_dir_rel,
        side_dir=side_dir, side_images=side_images, side_env=side_env,
        att_cfg=att_cfg, side_skip_confirm=side_skip_confirm,
        args_log=bool(args.log), args_dry_run=bool(args.dry_run),
        args_stop=bool(args.stop), cam=cam, controller=controller,
        grasp_driver=grasp_driver, ready_cfg=ready_cfg, j1lead_cfg=j1lead_cfg,
        estop=estop, window_name=window_name, display_scale=display_scale,
        need_ready=need_ready, last_display=last_display, frozen=frozen,
        remount_free_j1_fn=_remount_cb,
    )
    if _confirm_abort:
        return {
            "should_break": False, "need_ready": need_ready,
            "frozen": frozen, "last_display": last_display,
            "grasp_ok": False, "holding_at_grasp": False,
            "held_low": False, "class_name": _cls_name,
            "estop_triggered": False, "aborted": True,
        }

    ops.estop_ctx("G: --teach/--stop grasp" if args.stop else "G: normal grasp")
    _obs_sess = start_continuous_obs_session(
        ops=ops,
        args_observe_log=bool(getattr(args, "observe_log", False)),
        args_dry_run=bool(args.dry_run),
        args_cam_sync=bool(args.cam_sync),
        args_side=bool(args.side),
        side_reobs_cfg=side_reobs_cfg,
        T_hand_eye=T_hand_eye, T_cam2base=T_cam2base,
        grasp_driver=grasp_driver, controller=controller, cam=cam,
        predict_live=predict_live, cfg=cfg, grasp_cfg=grasp_cfg, K=K,
        best=best, bf_info=bf_info,
        resolved_rt_backend=resolved_rt_backend,
        resolved_planner_backend=resolved_planner_backend,
        stop_hook=stop_hook,
        pregrasp_adjust_hook=pregrasp_adjust_hook,
        pre_close_check=pre_close_check,
        retry_runner=retry_runner,
        pre_close_photo=pre_close_photo,
        compose_cam_to_base_fn=ops.compose_cam_to_base_transform,
        set_active_recorder=set_active_obs_recorder,
    )
    _obs_rec = _obs_sess.obs_rec
    _eff_exec_report = (
        exec_report if exec_report is not None else {}
    ) if (side_record is not None or skip_return_ready) else None
    _grasp_ok = False
    _estop_hit = False
    try:
        # 20261128-01: fused auto preset lets a TOP winner reuse the fast
        # chain — joint-space PTP outbound (C++ phase-sync) + blended
        # lift/return arc — while C² continuous retarget stays lateral-only.
        _top_fast = bool(
            att_scored and att_family == "top"
            and getattr(att_cfg, "top_fast_exec", False)
            and not args.stop
        )
        _retarget_ctx = (
            None if att_family == "top"
            else build_retarget_ctx(
                side_reobs_cfg=side_reobs_cfg, obs_rec=_obs_rec,
                stop_flag=bool(args.stop), bf_info=bf_info, grasp6d=grasp6d,
                eff_vs_cfg=eff_vs_cfg, grasp_cfg=grasp_cfg,
            )
        )
        _exec_kw: dict[str, Any] = {}
        if skip_return_ready:
            _exec_kw["skip_return_ready"] = True
        _grasp_ok = ops.execute_grasp(
            controller, grasp_driver, grasp6d, pre6d, ready_cfg,
            dry_run=args.dry_run, table_z_m=table_z_m,
            finger_half_span_m=float(grasp_cfg.get("finger_half_span_m", 0.0)),
            pregrasp_offset_m=pregrasp_offset_m, tabletop_rpy=tabletop_rpy,
            stop_hook=_obs_sess.stop_hook,
            pregrasp_adjust_hook=_obs_sess.pregrasp_adjust_hook,
            pre_close_check=_obs_sess.pre_close_check,
            retry_runner=_obs_sess.retry_runner,
            max_joint_vel=get_max_joint_vel(cfg),
            max_joint_jerk=get_max_joint_jerk(cfg),
            held_out=held_low,
            j1lead=j1lead_cfg if not args.stop else None,
            pregrasp_j1lead=(
                not bool((reobserve_record or {}).get("moved_to_observe", False))
                or bool(args.side)
            ),
            pregrasp_joint_ptp=bool(
                att_scored and (att_family in ("oblique", "side") or _top_fast)
            ),
            descend_joint_ptp=bool(
                att_scored and (att_family in ("oblique", "side") or _top_fast)
                and not args.stop
            ),
            post_grasp_lift=bool(
                att_scored and (ops.lift_after_grasp(att_cfg, att_family) or _top_fast)
            ),
            exec_report=_eff_exec_report,
            pre_close_photo=_obs_sess.pre_close_photo,
            descend_lin_vel_m_s=descend_lin_vel_m_s,
            to_pregrasp_lin_vel_m_s=to_pregrasp_lin_vel_m_s,
            to_pregrasp_vel_scale=to_pregrasp_scales["vel_scale"],
            to_pregrasp_jerk_scale=to_pregrasp_scales["jerk_scale"],
            descend_min_duration_s=descend_min_duration_s,
            descend_ease_out_alpha=descend_ease_out_alpha,
            pregrasp_settle_s=pregrasp_settle_s,
            descend_settle_s=descend_settle_s,
            live_table_z_m_fn=lambda: (
                None if servo_state["result"] is None
                else getattr(servo_state["result"], "live_table_z_m", None)
            ),
            pregrasp_moved_fn=lambda: bool(
                servo_state["result"] is not None
                and getattr(servo_state["result"], "pre_moved", False)
            ),
            side_descend_lin_vel_m_s=side_descend["lin_vel_m_s"],
            side_descend_min_duration_s=side_descend["min_duration_s"],
            side_descend_settle_s=side_descend["settle_s"],
            side_descend_vel_scale=side_descend_scales["vel_scale"],
            side_descend_jerk_scale=side_descend_scales["jerk_scale"],
            jaw_open_m=_planned_jaw_open_m,
            retarget_ctx=_retarget_ctx,
            pregrasp_land_extra_m=float(_direct_land_extra_m),
            servo_retreat_on_target_lost=bool(eff_vs_cfg.oneshot_retreat_on_target_lost),
            direct_outbound_phase_sync=bool(side_reobs_cfg.get("direct_outbound_phase_sync", False)),
            direct_return_blended_arc=bool(side_reobs_cfg.get("direct_return_blended_arc", False)),
            direct_descend_line_dev_m=side_reobs_cfg.get("direct_descend_line_dev_m"),
            pregrasp_land_advanced_fn=lambda: bool(
                servo_state["result"] is not None
                and getattr(servo_state["result"], "land_adv_done", False)
            ),
            **_exec_kw,
        )
        if att_scored and not args.stop and not args.dry_run and not _grasp_ok:
            _vk = str((_att_sel or {}).get("variant_key") or "")
            if _vk and _vk not in att_failed_keys:
                att_failed_keys.append(_vk)
                print(f"[Attitude] 记录失败候选 {_vk}（下次 G 将按 failed_mode 惩罚）")
    except EStopAbort:
        _estop_hit = True
        _grasp_ok = False
        if _obs_rec is not None:
            _obs_rec.stop()
        stop_record["estop"] = None if estop is None else dict(estop.report)
        if _eff_exec_report is not None:
            _eff_exec_report["status"] = "estop"
            _eff_exec_report["estop_triggered"] = True
            _eff_exec_report["held_low"] = bool(held_low) or bool(_eff_exec_report.get("held_low"))
        need_ready = not ops.estop_recover(estop, controller, cam, window_name, display_scale)
        if stop_record.get("time"):
            stop_record["estop"] = dict(estop.report)
            try:
                ops.write_stop_info(
                    stop_record,
                    ops.project_root / "Log" / "stop" / f"{stop_record['time']}_{str(stop_record.get('class_name', '')).replace(' ', '_')}",
                )
            except Exception as exc:
                print(f"[E-STOP] could not update the stop log: {exc}")
        frozen = False
        last_display = None
    ops.estop_ctx("idle (live view)")
    trace_rel = ops.trace_dump_normal(
        grasp_driver, since_t_mono=g_trace_start_mono, project_root=ops.project_root,
    )
    if _obs_rec is not None:
        if getattr(args, "observe_log", False):
            try:
                _obs_stamp = time.strftime("%Y%m%d-%H%M%S")
                _obs_cls = best.class_name.replace(" ", "_")
                _obs_path = ops.project_root / "Log" / "obs" / f"{_obs_stamp}_{_obs_cls}_obs.json"
                _obs_sum = _obs_rec.stop_and_save(_obs_path, trace_path=trace_rel)
                _obs_rel = str(_obs_path.relative_to(ops.project_root))
                print(
                    f"[Obs] {_obs_rel} (frames={_obs_sum['n_frames']}, "
                    f"det={_obs_sum['n_detected']}, avg={_obs_sum['avg_hz']} Hz, "
                    f"infer={_obs_sum['infer_ms_med']} ms, cloud={_obs_sum['cloud_ms_med']} ms)"
                )
                if side_record is not None:
                    side_record["obs_log"] = _obs_rel
            except Exception as exc:
                print(f"[Obs][WARN] 持续观测日志保存失败: {exc}")
        else:
            _obs_rec.stop()
        set_active_obs_recorder(None)
    if side_record is not None and side_dir is not None:
        if "visual_servo" in stop_record:
            side_record["visual_servo"] = stop_record["visual_servo"]
        ops.side_finish_record(
            side_record, side_dir, exec_report=_eff_exec_report,
            trace_path=trace_rel, held_low=held_low, project_root=ops.project_root,
        )
    _holding = bool((_eff_exec_report or {}).get("holding_at_grasp", False))
    if stop_record.get("quit"):
        return {
            "should_break": True, "need_ready": need_ready,
            "frozen": frozen, "last_display": last_display,
            "grasp_ok": bool(_grasp_ok), "holding_at_grasp": _holding,
            "held_low": bool(held_low), "class_name": _cls_name,
            "estop_triggered": bool(_estop_hit),
        }
    if held_low:
        need_ready = True
    _remount_cb(need_ready)
    return {
        "should_break": False, "need_ready": need_ready,
        "frozen": frozen, "last_display": last_display,
        "grasp_ok": bool(_grasp_ok), "holding_at_grasp": _holding,
        "held_low": bool(held_low), "class_name": _cls_name,
        "estop_triggered": bool(_estop_hit),
    }


def parse_grasp_runtime_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """Parse & validate grasp pipeline parameters before motor power-on."""
    yolo_cfg = cfg.get("yolo", {})
    gp_cfg = cfg.get("grasp_pipeline", {})
    grasp_cfg = gp_cfg.get("grasp", {})
    att_cfg = parse_attitude_config(grasp_cfg)
    startup_retry_cfg = parse_retry_config(grasp_cfg.get("retry"), grasp_cfg.get("visual_servo"))
    get_max_joint_vel(cfg)
    get_max_joint_jerk(cfg)
    print(
        f"[Retry] enabled={startup_retry_cfg.enabled} max_retries={startup_retry_cfg.max_retries} "
        f"cap={startup_retry_cfg.total_correction_cap_m:.3f}m ({startup_retry_cfg.cap_source}) "
        f"jaw_margin={startup_retry_cfg.jaw_margin_m} min_open={startup_retry_cfg.min_open_m}"
    )
    if startup_retry_cfg.enabled and (
        startup_retry_cfg.jaw_margin_m is None or startup_retry_cfg.min_open_m is None
    ):
        print("[Retry][INFO] jaw_margin_m/min_open_m 未实测标定，重试阶段将保持全开 0.090 m")
    return {
        "yolo_cfg": yolo_cfg,
        "gp_cfg": gp_cfg,
        "grasp_cfg": grasp_cfg,
        "att_cfg": att_cfg,
        "model_name": yolo_cfg.get("model_name", "yoloe-26s-seg.pt"),
        "pregrasp_offset_m": float(grasp_cfg.get("pregrasp_offset_m", 0.08)),
        "insertion_depth_m": float(grasp_cfg.get("insertion_depth_m", 0.015)),
        "depth_quantile": float(grasp_cfg.get("depth_quantile", 0.75)),
        "infer_every": max(1, int(gp_cfg.get("infer_every_live", 2))),
        "startup_retry_cfg": startup_retry_cfg,
        "descend_lin_vel_m_s": parse_descend_lin_vel_m_s(grasp_cfg),
        "to_pregrasp_lin_vel_m_s": parse_to_pregrasp_lin_vel_m_s(grasp_cfg),
        "to_pregrasp_scales": parse_to_pregrasp_scales(grasp_cfg),
        "descend_min_duration_s": parse_descend_min_duration_s(grasp_cfg),
        "descend_ease_out_alpha": parse_descend_ease_out_alpha(grasp_cfg),
        "pregrasp_settle_s": parse_settle_s(grasp_cfg, "pregrasp_settle_s"),
        "descend_settle_s": parse_settle_s(grasp_cfg, "descend_settle_s"),
        "side_descend": parse_side_descend(grasp_cfg),
        "side_descend_scales": parse_side_descend_scales(grasp_cfg),
    }
