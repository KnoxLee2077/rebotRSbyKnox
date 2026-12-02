"""L3 visual servo configuration dataclasses, validation, types & logger (20261130-03 T8)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from utils.ik_geometry import FingerGeom
from utils.ordinary_grasp import draw_grasp


AXES = ("xy", "xyz")
OFFSET_SOURCES = ("hand_eye", "pixel_ref")
SERVO_MODES = ("oneshot",)
ONESHOT_CONFIRM_MODES = ("always", "split_only")


class ServoConfigError(ValueError):
    """Configuration validation error whose message starts with the parameter name."""


@dataclass(frozen=True)
class ServoConfig:
    enabled: bool = False
    convergence_threshold_m: float = 0.003      # (0, 0.050]
    max_iterations: int = 3                      # [1, 10] int (bool rejected)
    per_step_limit_m: float = 0.015              # (0, 0.050]
    cumulative_limit_m: float = 0.025            # [per_step_limit_m, 0.100]
    adjust_axes: str = "xy"                      # "xy" | "xyz"
    settle_time_s: float = 0.3                   # [0.0, 5.0]
    max_frame_failures: int = 3                  # [1, 10] int (bool rejected)
    max_reassoc_px: float = 80.0                 # (0, 500]
    move_duration_s: float = 0.5                 # clamped to [0.3, 1.0] at runtime
    offset_source: str = "hand_eye"              # "hand_eye" | "pixel_ref"
    ref_px: Optional[tuple[float, float]] = None
    finger_gap_px: Optional[tuple[tuple[float, float], tuple[float, float]]] = None
    wrap_margin_px: float = 4.0                  # [0, 50]
    tip_level_tol_m: Optional[float] = None      # (0, 0.100], null disables cond (a)
    min_overlap_m: Optional[float] = None        # (0, 0.100], null disables cond (b) overlap
    wrap_margin_m: Optional[float] = None        # [0, 0.050], null disables cond (c)
    z_track_tol_m: Optional[float] = None        # [0.0, 0.050], null falls back to table_z + clearance
    # S6 oneshot: one still frame -> bounded terminal offset, zero servo
    # micro-moves (the returned offset is applied to grasp6d directly).
    mode: str = "oneshot"                        # "oneshot" only (20261130-03 T1)
    oneshot_limit_m: float = 0.018               # (0, 0.050]
    oneshot_settle_s: float = 0.15               # [0.0, 2.0] — dwell before the single frame
    oneshot_non_top: bool = False                # allow oneshot on non-top attitudes
    # S6 2D-plane oneshot (--side non-top): lock the tool-x (approach)
    # component entirely, correct only tool-y (lateral) and base-z
    # (vertical), and enforce a live measured-table hard Z floor that no
    # amplitude cap, deadband or IK halving may weaken. Top families keep
    # the legacy axis-filtered correction (oneshot_plane_2d=False).
    oneshot_plane_2d: bool = False               # 2D plane correction (3-elem offset)
    oneshot_side_insertion_m: float = 0.015      # z_want = z_top_live - this [0, 0.050]
    oneshot_z_down_limit_m: float = 0.012        # downward z-correction cap (0, 0.050]
    oneshot_z_up_limit_m: float = 0.018          # upward z-correction cap (0, 0.050]; never caps dz_floor
    oneshot_live_table_clear_m: float = 0.009    # live table + palm proxy + this [0, 0.050]
    oneshot_fwd_limit_m: float = 0.0             # +u_fwd horizontal push-in cap [0.0, 0.040] (0=locked)
    oneshot_bwd_limit_m: Optional[float] = None  # -u_fwd horizontal pull-back cap [0.0, 0.040] (None->oneshot_fwd_limit_m)
    # 2026-11-22 --side S6 task book T3: explicit pregrasp re-centring —
    # the plane-2d oneshot physically shifts the pregrasp (ctx.move) so the
    # block sits on the finger_gap_px midline, then re-shoots a confirm
    # frame; a lateral error above oneshot_limit_m moves HALF first and
    # tops up the residual afterwards (each move <= oneshot_limit_m, the
    # total inside cumulative_limit_m). Default False keeps every legacy
    # zero-move contract bit-identical.
    oneshot_align_move: bool = False
    # 2026-11-22-06 Phase 1 (--side 微调抗抖):
    # 确认帧先丢弃驱动缓存的旧帧再正式采图（默认 0 = 旧行为逐位不变）；
    # 停稳改实测滑窗位置极差门禁（wait_still 回调，缺省回退 sleep）；
    # 确认帧独立残差死区防追噪声补拳；微调步急动度时长下限只作用于
    # servo-align 的 _pregrasp_ptp（None = 不施加，既有契约不变）。
    oneshot_drain_frames: int = 0               # [0, 5] 确认帧前丢弃的缓存帧数
    oneshot_settle_max_s: float = 0.60          # [0.0, 2.0] 实测停稳等待上限
    oneshot_still_deg: float = 0.12             # (0.0, 2.0] 80ms 窗 6 轴位置极差阈值
    oneshot_confirm_threshold_m: float = 0.005  # (0, 0.050] 确认帧独立死区（仅未折半）
    oneshot_max_jerk_rad_s3: Optional[tuple[float, ...]] = None  # 6 轴急动度下限或 None
    # 2026-11-23 Phase-3 T2: RGB target_lost 时允许纯 3D 深度桌面凸起
    # 兜底（顶面贴码/反光致 detect 为空但深度 ROI 完好的工况）。默认
    # False 保持既有 target_lost 契约逐位一致；True 时首帧/确认帧
    # m is None 走 measure_protrusion_top_base 重建 source=
    # "depth_protrusion" 的 FrameMeasure 继续对正。
    oneshot_depth_fallback: bool = False
    # 2026-11-23 Phase-4 T4 (j1_aim_direct): dual-channel TARGET_LOST (RGB
    # measure + 3D protrusion fallback both empty) aborts the grasp — the
    # caller retreats to ready instead of blind-pushing. Default False
    # keeps the incumbent target_lost->grasp-anyway contract identical.
    oneshot_retreat_on_target_lost: bool = False
    # 2026-11-26 S6 丝滑对正：always = 原逻辑（每次对正后都停稳重拍确认）；
    # split_only = 非折半（|dy|<=oneshot_limit_m）单步对正直入 S7、免确认帧与二次来回微调；
    # 折半大偏差仍走 iter_1+step_2，但跳过纯诊断的 iter_2 复拍。
    oneshot_confirm_mode: str = "always"


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _check_float(
    cfg: dict[str, Any],
    name: str,
    default: float,
    lo: float,
    hi: float,
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> float:
    if name not in cfg or cfg[name] is None:
        return float(default)
    val = cfg[name]
    if not _is_number(val):
        raise ServoConfigError(f"{name}: 必须是有限数字，当前为 {val!r}")
    f = float(val)
    if not np.isfinite(f):
        raise ServoConfigError(f"{name}: 不能为 NaN 或 Inf")
    lo_ok = f >= lo if lo_inclusive else f > lo
    hi_ok = f <= hi if hi_inclusive else f < hi
    if not (lo_ok and hi_ok):
        lb = "[" if lo_inclusive else "("
        rb = "]" if hi_inclusive else ")"
        raise ServoConfigError(f"{name}: {f} 超出有效范围 {lb}{lo}, {hi}{rb}")
    return f


def _check_int(cfg: dict[str, Any], name: str, default: int, lo: int, hi: int) -> int:
    if name not in cfg or cfg[name] is None:
        return int(default)
    val = cfg[name]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ServoConfigError(f"{name}: 必须是整数（不能是 bool/float），当前为 {val!r}")
    if val < lo or val > hi:
        raise ServoConfigError(f"{name}: {val} 超出有效范围 [{lo}, {hi}]")
    return int(val)


def _check_optional_float(
    cfg: dict[str, Any],
    name: str,
    default: Optional[float],
    lo: float,
    hi: float,
    *,
    lo_inclusive: bool = True,
    hi_inclusive: bool = True,
) -> Optional[float]:
    if name not in cfg:
        return default
    if cfg[name] is None:
        return None
    return _check_float(
        cfg,
        name,
        0.0,
        lo,
        hi,
        lo_inclusive=lo_inclusive,
        hi_inclusive=hi_inclusive,
    )


def _check_point2(val: Any, name: str) -> tuple[float, float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ServoConfigError(f"{name}: 必须是长度为 2 的像素坐标 [u, v]")
    u, v = val
    if not (_is_number(u) and _is_number(v)):
        raise ServoConfigError(f"{name}: 坐标必须是有限数字")
    uf, vf = float(u), float(v)
    if not (np.isfinite(uf) and np.isfinite(vf)):
        raise ServoConfigError(f"{name}: 坐标不能为 NaN 或 Inf")
    return (uf, vf)


def _check_jerk6(cfg: dict[str, Any]) -> Optional[tuple[float, ...]]:
    """oneshot_max_jerk_rad_s3: None | positive finite scalar (-> 6-tuple)
    | length-6 sequence of positive finite numbers. Bool/<=0/NaN/Inf and
    wrong lengths are rejected with the parameter-name prefix."""
    name = "oneshot_max_jerk_rad_s3"
    if name not in cfg or cfg[name] is None:
        return None
    val = cfg[name]
    if _is_number(val):
        f = float(val)
        if not np.isfinite(f) or f <= 0.0:
            raise ServoConfigError(
                f"{name}: 必须为正有限数字，当前为 {val!r}")
        return tuple([f] * 6)
    if isinstance(val, (list, tuple)) and len(val) == 6:
        out: list[float] = []
        for i, v in enumerate(val):
            if not _is_number(v):
                raise ServoConfigError(
                    f"{name}: [{i}] 必须是有限数字，当前为 {v!r}")
            fv = float(v)
            if not np.isfinite(fv) or fv <= 0.0:
                raise ServoConfigError(
                    f"{name}: [{i}] 必须为正有限数字，当前为 {v!r}")
            out.append(fv)
        return tuple(out)
    raise ServoConfigError(
        f"{name}: 必须是正有限标量或长度 6 的正有限序列，当前为 {val!r}")


def parse_servo_config(cfg: Optional[dict[str, Any]]) -> ServoConfig:
    """Validate and parse grasp_pipeline.grasp.visual_servo."""
    if cfg is None:
        return ServoConfig(enabled=False)
    if not isinstance(cfg, dict):
        raise ServoConfigError(f"visual_servo: 配置必须是 dict，当前为 {type(cfg).__name__}")

    if "enabled" in cfg and cfg["enabled"] is not None:
        if not isinstance(cfg["enabled"], bool):
            raise ServoConfigError(f"enabled: 必须是 bool，当前为 {cfg['enabled']!r}")
        enabled = cfg["enabled"]
    else:
        enabled = False

    conv = _check_float(
        cfg, "convergence_threshold_m", 0.003, 0.0, 0.050, lo_inclusive=False
    )
    max_iter = _check_int(cfg, "max_iterations", 3, 1, 10)
    per_step = _check_float(
        cfg, "per_step_limit_m", 0.015, 0.0, 0.050, lo_inclusive=False
    )
    cum_limit = _check_float(
        cfg, "cumulative_limit_m", 0.025, 0.0, 0.100, lo_inclusive=False
    )
    if cum_limit < per_step:
        raise ServoConfigError(
            f"cumulative_limit_m: {cum_limit} 不能小于 per_step_limit_m ({per_step})"
        )

    axes = cfg.get("adjust_axes", "xy")
    if axes is None:
        axes = "xy"
    if not isinstance(axes, str) or axes not in AXES:
        raise ServoConfigError(f"adjust_axes: 仅允许 {AXES}，当前为 {axes!r}")

    settle = _check_float(cfg, "settle_time_s", 0.3, 0.0, 5.0)
    max_fail = _check_int(cfg, "max_frame_failures", 3, 1, 10)
    max_reassoc = _check_float(cfg, "max_reassoc_px", 80.0, 0.0, 500.0, lo_inclusive=False)

    if "move_duration_s" not in cfg or cfg["move_duration_s"] is None:
        move_dur = 0.5
    else:
        md = cfg["move_duration_s"]
        if not _is_number(md):
            raise ServoConfigError(f"move_duration_s: 必须是有限数字，当前为 {md!r}")
        move_dur = float(md)
        if not np.isfinite(move_dur) or move_dur <= 0.0:
            raise ServoConfigError(f"move_duration_s: 必须为正有限数字，当前为 {md!r}")

    offset_source = cfg.get("offset_source", "hand_eye")
    if offset_source is None:
        offset_source = "hand_eye"
    if not isinstance(offset_source, str) or offset_source not in OFFSET_SOURCES:
        raise ServoConfigError(
            f"offset_source: 仅允许 {OFFSET_SOURCES}，当前为 {offset_source!r}"
        )

    raw_ref = cfg.get("ref_px")
    ref_px: Optional[tuple[float, float]] = None
    if raw_ref is not None:
        ref_px = _check_point2(raw_ref, "ref_px")

    if offset_source == "pixel_ref" and ref_px is None:
        raise ServoConfigError(
            "ref_px: pixel_ref 需要示教参考像素，当前为 null（未实测）"
        )
    if offset_source == "pixel_ref" and axes == "xyz":
        raise ServoConfigError("adjust_axes: pixel_ref 仅支持 'xy'，不支持 'xyz'")

    wrap_margin = _check_float(cfg, "wrap_margin_px", 4.0, 0.0, 50.0)
    tip_level_tol = _check_optional_float(
        cfg, "tip_level_tol_m", None, 0.0, 0.100, lo_inclusive=False
    )
    min_overlap = _check_optional_float(
        cfg, "min_overlap_m", None, 0.0, 0.100, lo_inclusive=False
    )
    wrap_margin_m = _check_optional_float(
        cfg, "wrap_margin_m", None, 0.0, 0.050, lo_inclusive=True
    )
    z_track_tol_m = _check_optional_float(
        cfg, "z_track_tol_m", None, 0.0, 0.050, lo_inclusive=True
    )

    raw_gap = cfg.get("finger_gap_px")
    finger_gap_px: Optional[tuple[tuple[float, float], tuple[float, float]]] = None
    if raw_gap is not None:
        if not isinstance(raw_gap, (list, tuple)) or len(raw_gap) != 2:
            raise ServoConfigError("finger_gap_px: 必须是 2x2 像素坐标 [[u1, v1], [u2, v2]]")
        p1 = _check_point2(raw_gap[0], "finger_gap_px")
        p2 = _check_point2(raw_gap[1], "finger_gap_px")
        dist = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if dist <= 2.0 * wrap_margin:
            raise ServoConfigError(
                f"finger_gap_px: 两指尖距离 {dist:.2f}px 必须大于 2*wrap_margin_px ({2.0 * wrap_margin:.2f}px)"
            )
        finger_gap_px = (p1, p2)

    mode = cfg.get("mode", "oneshot")
    if mode is None:
        mode = "oneshot"
    if not isinstance(mode, str) or mode not in SERVO_MODES:
        raise ServoConfigError(f"mode: 仅允许 {SERVO_MODES}，当前为 {mode!r}")

    oneshot_limit = _check_float(
        cfg, "oneshot_limit_m", 0.018, 0.0, 0.050, lo_inclusive=False
    )
    oneshot_settle = _check_float(cfg, "oneshot_settle_s", 0.15, 0.0, 2.0)
    if "oneshot_non_top" in cfg and cfg["oneshot_non_top"] is not None:
        if not isinstance(cfg["oneshot_non_top"], bool):
            raise ServoConfigError(
                f"oneshot_non_top: 必须是 bool，当前为 {cfg['oneshot_non_top']!r}"
            )
        oneshot_non_top = cfg["oneshot_non_top"]
    else:
        oneshot_non_top = False

    if "oneshot_plane_2d" in cfg and cfg["oneshot_plane_2d"] is not None:
        if not isinstance(cfg["oneshot_plane_2d"], bool):
            raise ServoConfigError(
                f"oneshot_plane_2d: 必须是 bool，当前为 {cfg['oneshot_plane_2d']!r}"
            )
        oneshot_plane_2d = cfg["oneshot_plane_2d"]
    else:
        oneshot_plane_2d = False
    oneshot_side_insertion_m = _check_float(
        cfg, "oneshot_side_insertion_m", 0.015, 0.0, 0.050
    )
    oneshot_z_down_limit_m = _check_float(
        cfg, "oneshot_z_down_limit_m", 0.012, 0.0, 0.050, lo_inclusive=False
    )
    oneshot_z_up_limit_m = _check_float(
        cfg, "oneshot_z_up_limit_m", 0.018, 0.0, 0.050, lo_inclusive=False
    )
    oneshot_live_table_clear_m = _check_float(
        cfg, "oneshot_live_table_clear_m", 0.009, 0.0, 0.050
    )
    oneshot_fwd_limit_m = _check_float(
        cfg, "oneshot_fwd_limit_m", 0.0, 0.0, 0.040
    )
    oneshot_bwd_limit_m = _check_optional_float(
        cfg, "oneshot_bwd_limit_m", None, 0.0, 0.040, lo_inclusive=True
    )
    if "oneshot_align_move" in cfg and cfg["oneshot_align_move"] is not None:
        if not isinstance(cfg["oneshot_align_move"], bool):
            raise ServoConfigError(
                f"oneshot_align_move: 必须是 bool，当前为 {cfg['oneshot_align_move']!r}"
            )
        oneshot_align_move = cfg["oneshot_align_move"]
    else:
        oneshot_align_move = False

    # 2026-11-22-06 Phase 1: drain/settle/confirm-threshold/jerk-floor knobs.
    oneshot_drain_frames = _check_int(cfg, "oneshot_drain_frames", 0, 0, 5)
    oneshot_settle_max_s = _check_float(
        cfg, "oneshot_settle_max_s", 0.60, 0.0, 2.0)
    oneshot_still_deg = _check_float(
        cfg, "oneshot_still_deg", 0.12, 0.0, 2.0, lo_inclusive=False)
    oneshot_confirm_thr = _check_float(
        cfg, "oneshot_confirm_threshold_m", 0.005, 0.0, 0.050,
        lo_inclusive=False)
    oneshot_max_jerk = _check_jerk6(cfg)

    # 2026-11-23 Phase-3 T2: strict bool, default False — legacy
    # target_lost behaviour stays bit-identical without the flag.
    if "oneshot_depth_fallback" in cfg and cfg["oneshot_depth_fallback"] is not None:
        if not isinstance(cfg["oneshot_depth_fallback"], bool):
            raise ServoConfigError(
                f"oneshot_depth_fallback: 必须是 bool，当前为 {cfg['oneshot_depth_fallback']!r}"
            )
        oneshot_depth_fallback = cfg["oneshot_depth_fallback"]
    else:
        oneshot_depth_fallback = False

    # 2026-11-23 Phase-4 T4: strict bool, default False — only the
    # j1_aim_direct non-top path turns it on (never via yaml alone unless
    # an operator explicitly opts in).
    if "oneshot_retreat_on_target_lost" in cfg \
            and cfg["oneshot_retreat_on_target_lost"] is not None:
        if not isinstance(cfg["oneshot_retreat_on_target_lost"], bool):
            raise ServoConfigError(
                "oneshot_retreat_on_target_lost: 必须是 bool，"
                f"当前为 {cfg['oneshot_retreat_on_target_lost']!r}"
            )
        oneshot_retreat_on_target_lost = cfg["oneshot_retreat_on_target_lost"]
    else:
        oneshot_retreat_on_target_lost = False

    raw_confirm_mode = cfg.get("oneshot_confirm_mode", "always")
    if raw_confirm_mode is None:
        oneshot_confirm_mode = "always"
    elif (
        not isinstance(raw_confirm_mode, str)
        or raw_confirm_mode not in ONESHOT_CONFIRM_MODES
    ):
        raise ServoConfigError(
            f"oneshot_confirm_mode: 仅允许 {ONESHOT_CONFIRM_MODES}，"
            f"当前为 {raw_confirm_mode!r}"
        )
    else:
        oneshot_confirm_mode = raw_confirm_mode

    return ServoConfig(
        enabled=enabled,
        convergence_threshold_m=conv,
        max_iterations=max_iter,
        per_step_limit_m=per_step,
        cumulative_limit_m=cum_limit,
        adjust_axes=axes,
        settle_time_s=settle,
        max_frame_failures=max_fail,
        max_reassoc_px=max_reassoc,
        move_duration_s=move_dur,
        offset_source=offset_source,
        ref_px=ref_px,
        finger_gap_px=finger_gap_px,
        wrap_margin_px=wrap_margin,
        tip_level_tol_m=tip_level_tol,
        min_overlap_m=min_overlap,
        wrap_margin_m=wrap_margin_m,
        z_track_tol_m=z_track_tol_m,
        mode=mode,
        oneshot_limit_m=oneshot_limit,
        oneshot_settle_s=oneshot_settle,
        oneshot_non_top=oneshot_non_top,
        oneshot_plane_2d=oneshot_plane_2d,
        oneshot_side_insertion_m=oneshot_side_insertion_m,
        oneshot_z_down_limit_m=oneshot_z_down_limit_m,
        oneshot_z_up_limit_m=oneshot_z_up_limit_m,
        oneshot_live_table_clear_m=oneshot_live_table_clear_m,
        oneshot_fwd_limit_m=oneshot_fwd_limit_m,
        oneshot_bwd_limit_m=oneshot_bwd_limit_m,
        oneshot_align_move=oneshot_align_move,
        oneshot_drain_frames=oneshot_drain_frames,
        oneshot_settle_max_s=oneshot_settle_max_s,
        oneshot_still_deg=oneshot_still_deg,
        oneshot_confirm_threshold_m=oneshot_confirm_thr,
        oneshot_max_jerk_rad_s3=oneshot_max_jerk,
        oneshot_depth_fallback=oneshot_depth_fallback,
        oneshot_retreat_on_target_lost=oneshot_retreat_on_target_lost,
        oneshot_confirm_mode=oneshot_confirm_mode,
    )



@dataclass
class FrameMeasure:
    pick: Any                       # GraspPose
    xyz_base: np.ndarray            # (3,)
    source: str                     # "top_surface" | "cam_position" | "rgb_centroid"
    T_cam2base: np.ndarray
    predicted_px: Optional[tuple[float, float]]
    grasps: list                    # all GraspPose detections for visualization



@dataclass
class ServoContext:
    get_frame: Callable[[], tuple[Optional[np.ndarray], Optional[np.ndarray]]]
    detect: Callable[[np.ndarray], list]
    cam_to_base: Callable[[], np.ndarray]
    move: Callable[[tuple[float, ...], float], bool]
    wait_motion: Callable[[float], None]
    feedback_ok: Callable[[], bool]
    estop_check: Callable[[], None]
    estop_present: Callable[[], bool]
    sleep: Callable[[float], None] = time.sleep
    K: np.ndarray = None  # type: ignore[assignment]
    depth_quantile: float = 0.5
    class_name: str = ""
    get_tcp_pose: Optional[Callable[[], Optional[np.ndarray]]] = None
    fingertip_beyond_tcp_m: float = 0.0
    finger_half_span_m: float = 0.04
    table_z_m: Optional[float] = None
    fingertip_clearance_m: float = 0.005
    # 2026-11-23 Phase-2 T1: finger body half-thickness along +/-tool_z —
    # the live floor takes max(palm housing, fingertip envelope); at
    # tilt=55-65 deg the palm rear corner lifts (palm_drop->0) while the
    # fingertip still dips ~9.4 mm below TCP. Default 0.008 = the measured
    # attitude_select/ik_candidates calibration; top families unchanged.
    finger_half_thickness_m: float = 0.008
    mask_erode_px: int = 3
    top_band_m: float = 0.008
    min_cloud_points: int = 30
    # S6 oneshot gates: IK feasibility probe for the corrected grasp6d
    # (halves/refuses the offset, never moves), and the source whitelist —
    # lateral views restrict to ("top_surface",) so a degraded mask can't
    # drag the target toward the camera via the front face (P4).
    ik_precheck: Optional[Callable[[tuple[float, ...]], bool]] = None
    allowed_sources: tuple[str, ...] = ("top_surface", "cam_position", "rgb_centroid")
    # S6 live-table channel: (depth_mm, object_mask|None, obj_xyz_base) ->
    # local table-plane Z (m, base frame) or None when unmeasurable. The
    # caller wires base_frame_grasp.measure_local_table_z; only the
    # oneshot_plane_2d branch consumes it for the hard Z floor.
    measure_table_z_fn: Optional[
        Callable[[Any, Optional[Any], Any], Optional[float]]
    ] = None
    # 2026-11-22 --side S6 task book T3: finger_gap_px anchors the pixel
    # midline ONLY at the calibrated full-open jaw width; when the planned
    # opening differs the caller passes False so the lateral measure falls
    # back to the base-frame difference instead of a stale pixel anchor.
    jaw_is_full_open: bool = True
    # Per-frame annotated preview: (vis_bgr, tag) -> None — refreshes the
    # OpenCV window on each captured servo frame so the operator sees the
    # finger-gap midline and the re-centring move live.
    on_annotated_frame: Optional[Callable[[np.ndarray, str], None]] = None
    # 2026-11-22-06 T3: measured settle gate — (min_dwell_s) ->
    # {"elapsed_s", "ptp_deg", "settled"} using the sliding-window
    # position peak-to-peak (safe_exit._arm_snaps cache, zero CAN frames).
    # None keeps the legacy ctx.sleep + estop_check dwell bit-identical.
    wait_still: Optional[
        Callable[[float], Optional[dict[str, Any]]]
    ] = None
    # 2026-11-23 Phase-3 T1: hand-eye TCP->camera transform for the
    # depth-anchored jaw-midline parallax correction (jaw_midline_px_at_depth).
    # None keeps the calibrated u_mid anchor bit-identical (all legacy
    # callers/tests unchanged).
    T_hand_eye: Optional[np.ndarray] = None


class Termination(str, Enum):
    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"
    TARGET_LOST = "target_lost"
    FRAME_FAILED = "frame_failed"
    IK_FAILED = "ik_failed"
    CUMULATIVE_LIMIT = "cumulative_limit"
    # Extensions beyond Req 6.5 enumeration (see design.md Error Handling)
    ESTOP_INACTIVE = "estop_inactive"
    FEEDBACK_LOST = "feedback_lost"
    ESTOP = "estop"
    DRY_RUN = "dry_run"


class ServoAbort(RuntimeError):
    """Raised by the servo hook on safety-critical terminations requiring hold-in-place."""

    def __init__(self, reason: Termination) -> None:
        self.reason = reason
        super().__init__(f"Servo aborted ({reason.value})")


@dataclass
class ServoResult:
    offset: tuple[float, ...]
    reason: Termination
    converged: bool
    iterations: int
    cum_norm_m: float
    final_grasp6d: tuple[float, ...]
    last_jaw_width_m: Optional[float] = None
    last_pick_conf: Optional[float] = None
    # applied=False: offset records the computed correction for logging but
    # the caller must NOT apply it (e.g. the pure-Z safety lift whose IK
    # gate failed). Legacy results keep applied=True.
    applied: bool = True
    # Last live annulus table measurement (m, base frame) when the
    # measure_table_z_fn channel produced one — diagnostics only.
    live_table_z_m: Optional[float] = None
    # 2026-11-23 Phase-4 T4 (j1_aim_direct): the deterministic geometric
    # land advance (advance_tool_x_m = d_land - d_cand) was physically
    # executed — the arm now sits at the standard pre6d + offset and the
    # S7 push-in keeps its <=62 mm stroke. Always False on legacy runs.
    land_adv_done: bool = False
    # 2026-11-22 --side S6 task book T3: True means offset is the
    # displacement the arm ALREADY executed at the pregrasp pose (explicit
    # align); the caller must shift BOTH pre6d and grasp6d by it so the
    # push-in vector stays pure tool_x. False = arm still at the original
    # pregrasp and offset only corrects the endpoint.
    pre_moved: bool = False


class ServoLogger:
    """Save per-iteration images and servo_log.json under `<session>/servo`."""

    def __init__(self, root: Path, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = bool(enabled)
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)
        self._iterations: list[dict[str, Any]] = []
        self._config_dict: dict[str, Any] = {}
        self._metadata: dict[str, Any] = {}

    def set_metadata(self, **kwargs: Any) -> None:
        self._metadata.update(kwargs)

    def set_config(self, cfg: ServoConfig) -> None:
        self._config_dict = asdict(cfg)

    def save_frame(self, it: int, color: np.ndarray, depth_mm: np.ndarray) -> None:
        if not self.enabled:
            return
        cv2.imwrite(str(self.root / f"iter_{it}_color.png"), np.asarray(color))
        cv2.imwrite(
            str(self.root / f"iter_{it}_depth.png"),
            np.asarray(depth_mm).astype(np.uint16),
        )

    def save_annotated(
        self,
        it: int,
        color: np.ndarray,
        m: Optional[FrameMeasure],
        ref_px: Optional[tuple[float, float]],
        *,
        grasps: Optional[list] = None,
        predicted_px: Optional[tuple[float, float]] = None,
        finger_gap_px: Optional[
            tuple[tuple[float, float], tuple[float, float]]
        ] = None,
    ) -> np.ndarray:
        # 2026-11-22 --side S6 task book T3: the annotated frame is also the
        # live preview (ctx.on_annotated_frame) — build it unconditionally
        # and only skip the disk write when the logger is disabled.
        vis = np.asarray(color).copy()
        draw_list = m.grasps if m is not None else (grasps or [])
        pred_pt = m.predicted_px if m is not None else predicted_px
        for g in draw_list:
            draw_grasp(vis, g)
        if pred_pt is not None:
            px_i = (int(round(pred_pt[0])), int(round(pred_pt[1])))
            cv2.circle(vis, px_i, 7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(
                vis, px_i, (0, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA
            )
        if ref_px is not None:
            rx, ry = int(round(ref_px[0])), int(round(ref_px[1]))
            cv2.drawMarker(
                vis, (rx, ry), (255, 255, 0), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA
            )
        if finger_gap_px is not None:
            # Cyan finger-tip marks + the open-jaw midline the block must
            # sit on (calibrated at the 0.090 m full-open width).
            p1, p2 = finger_gap_px
            u_mid = int(round(0.5 * (float(p1[0]) + float(p2[0]))))
            for fp in (p1, p2):
                cv2.circle(
                    vis,
                    (int(round(float(fp[0]))), int(round(float(fp[1])))),
                    6, (255, 255, 0), 2, cv2.LINE_AA,
                )
            cv2.line(
                vis, (u_mid, 0), (u_mid, vis.shape[0] - 1),
                (255, 255, 0), 1, cv2.LINE_AA,
            )
        if self.enabled:
            cv2.imwrite(str(self.root / f"iter_{it}_annotated.png"), vis)
        return vis

    def record_iter(
        self,
        it: int,
        raw: Any,
        step: Any,
        dt_s: float,
        source: Optional[str],
        note: str = "",
        *,
        status: str = "ok",
        center_px: Optional[tuple[float, float]] = None,
        predicted_px: Optional[tuple[float, float]] = None,
        detections: Optional[list[dict[str, Any]]] = None,
        frame_mono_s: Optional[float] = None,
        drained_frames: Optional[int] = None,
        settle_s: Optional[float] = None,
        settle_ptp_deg: Optional[float] = None,
        xyz_base_m: Optional[Any] = None,
        T_cam2base: Optional[Any] = None,
        plane2d_diag: Optional[dict[str, Any]] = None,
    ) -> None:
        entry: dict[str, Any] = {
            "iter": int(it),
            "status": status,
            "raw_offset_m": None if raw is None else [float(x) for x in raw],
            "step_m": None if step is None else [float(x) for x in step],
            "source": source,
            "center_px": (
                None
                if center_px is None
                else [float(center_px[0]), float(center_px[1])]
            ),
            "predicted_px": (
                None
                if predicted_px is None
                else [float(predicted_px[0]), float(predicted_px[1])]
            ),
            "dt_s": round(float(dt_s), 6),
        }
        if detections is not None:
            entry["detections"] = detections
        # 2026-11-22-06 T2/T3: frame timestamp + drain count + measured
        # settle diagnostics; absent (None) keeps legacy entries identical.
        if frame_mono_s is not None:
            entry["frame_mono_s"] = float(frame_mono_s)
        if drained_frames is not None:
            entry["drained_frames"] = int(drained_frames)
        if settle_s is not None:
            entry["settle_s"] = float(settle_s)
        if settle_ptp_deg is not None:
            entry["settle_ptp_deg"] = float(settle_ptp_deg)
        # 2026-11-23 Phase-3B T2: per-frame raw 3-D measure + that frame's
        # cam->base extrinsic so post-mortems can decouple point-cloud bias
        # from observe/pregrasp FK/hand-eye statics; plane2d_diag carries
        # the S6 2-D section diagnostics. All absent -> entry bit-identical.
        if xyz_base_m is not None:
            entry["xyz_base_m"] = [
                float(v)
                for v in np.asarray(xyz_base_m, dtype=np.float64).reshape(-1)
            ]
        if T_cam2base is not None:
            entry["T_cam2base"] = np.asarray(
                T_cam2base, dtype=np.float64
            ).tolist()
        if plane2d_diag is not None:
            entry["plane2d_diag"] = dict(plane2d_diag)
        if note:
            entry["note"] = note
        self._iterations.append(entry)

    def summary_dict(
        self, result: ServoResult, wrap: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        out = {
            "config": dict(self._config_dict),
            "iterations": list(self._iterations),
            "cum_norm_m": float(result.cum_norm_m),
            "converged": bool(result.converged),
            "iterations_done": int(result.iterations),
            "reason": result.reason.value,
            "final_grasp6d": [float(v) for v in result.final_grasp6d],
            "wrap_check": wrap,
            # 2026-11-22 --side S6 task book P4: previously dropped —
            # log whether offset was applied / physically moved at the
            # pregrasp, plus the live table probe for post-mortems.
            "applied": bool(result.applied),
            "pre_moved": bool(result.pre_moved),
            "live_table_z_m": result.live_table_z_m,
            # 2026-11-23 Phase-4 T4: deterministic land advance executed.
            "land_adv_done": bool(getattr(result, "land_adv_done", False)),
        }
        out.update(self._metadata)
        return out

    def write_summary(
        self, result: ServoResult, wrap: Optional[dict[str, Any]] = None
    ) -> None:
        if not self.enabled:
            return
        payload = self.summary_dict(result, wrap=wrap)
        (self.root / "servo_log.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


@dataclass
class _ServoRunState:
    """Mutable execution state shared across run_visual_servo() helpers."""

    ctx: ServoContext
    cfg: ServoConfig
    logger: ServoLogger
    dry_run: bool
    advance_tool_x_m: float
    n_axes: int
    xg: float
    yg: float
    zg: float
    rxg: float
    ryg: float
    rzg: float
    xp: float
    yp: float
    zp: float
    rxp: float
    ryp: float
    rzp: float
    cmd_pre_xyz: np.ndarray
    cmd_pre_rpy: tuple[float, float, float]
    target: np.ndarray
    plane2d: bool
    result_n: int
    R_g: Optional[np.ndarray]
    palm_drop: float
    tip_drop: float
    u_lat: np.ndarray
    cum: np.ndarray
    cum_norm: float = 0.0
    fail_count: int = 0
    iterations_done: int = 0
    reason: Termination = Termination.MAX_ITERATIONS
    converged: bool = False
    last_raw_norm: Optional[float] = None
    last_jaw_width_m: Optional[float] = None
    last_pick_conf: Optional[float] = None
    result_offset: Optional[tuple[float, ...]] = None
    result_applied: bool = True
    pre_moved: bool = False
    live_table_z: Optional[float] = None
    land_adv_done: bool = False
    frame_metas: dict[int, Optional[dict[str, Any]]] = field(default_factory=dict)
    dwells: dict[int, Optional[dict[str, Any]]] = field(default_factory=dict)
    u_fwd: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))


def _servo_make_result(st: _ServoRunState) -> ServoResult:
    # 2026-11-23 Phase-3 T3: a confirm frame may refresh live_table_z
    # HIGHER while the residual still lands inside a deadband (or on a
    # log-only frame), leaving the terminal z below the hard floor the
    # _home_leg_clearance gate then vetoes. On a converged, applied
    # result recompute the floor from the LAST live measurement and
    # top the endpoint up to it (S7 push-in z only — no extra pregrasp
    # move, no offset/limit re-derivation).
    if (
        st.plane2d
        and st.converged
        and bool(st.result_applied)
        and st.result_offset is None
        and st.live_table_z is not None
    ):
        final_floor_z = float(st.live_table_z) + max(
            st.palm_drop + float(st.cfg.oneshot_live_table_clear_m),
            st.tip_drop + float(st.ctx.fingertip_clearance_m) + 0.001,
        )
        if st.zg + float(st.cum[2]) < final_floor_z - 1e-6:
            if st.ctx.ik_precheck is None or st.ctx.ik_precheck(
                (
                    st.xg + float(st.cum[0]),
                    st.yg + float(st.cum[1]),
                    final_floor_z,
                    st.rxg,
                    st.ryg,
                    st.rzg,
                )
            ):
                st.cum[2] = final_floor_z - st.zg
                st.cum_norm = float(np.linalg.norm(st.cum))
    final_grasp = (
        st.xg + float(st.cum[0]),
        st.yg + float(st.cum[1]),
        st.zg + float(st.cum[2]),
        st.rxg,
        st.ryg,
        st.rzg,
    )
    return ServoResult(
        offset=(
            st.result_offset
            if st.result_offset is not None
            else tuple(float(st.cum[i]) for i in range(st.result_n))
        ),
        reason=st.reason,
        converged=st.converged,
        iterations=st.iterations_done,
        cum_norm_m=float(st.cum_norm),
        final_grasp6d=final_grasp,
        last_jaw_width_m=st.last_jaw_width_m,
        last_pick_conf=st.last_pick_conf,
        applied=bool(st.result_applied),
        live_table_z_m=st.live_table_z,
        pre_moved=bool(st.pre_moved),
        land_adv_done=bool(st.land_adv_done),
    )
