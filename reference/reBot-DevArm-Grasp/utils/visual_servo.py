"""Close-range wrist visual servo controller and pre-close wrap check.

Pure math / config helpers are hardware-free and can be tested offline.
Live execution goes through dependency-injected callables in ServoContext.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from utils.base_frame_grasp import (
    centroid_to_base_xy,
    fingertip_floor_drop_m,
    mask_cloud_base,
    measure_protrusion_top_base,
    measure_top_surface_base,
    palm_housing_floor_drop_m,
    predict_pixel,
    reassociate_grasp,
)
from utils.ik_geometry import FingerGeom
from utils.ordinary_grasp import GraspPose, draw_grasp, estimate_grasps
from utils.transforms import pose6d_to_mat4

AXES = ("xy", "xyz")
OFFSET_SOURCES = ("hand_eye", "pixel_ref")
SERVO_MODES = ("iterative", "oneshot")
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
    mode: str = "iterative"                      # "iterative" | "oneshot"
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

    mode = cfg.get("mode", "iterative")
    if mode is None:
        mode = "iterative"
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


def _require_finite(name: str, arr: Any) -> np.ndarray:
    try:
        out = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: 无法转为浮点数组 ({exc})") from exc
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: 包含非有限值 (NaN/Inf)")
    return out


def filter_axes(v3: Any, axes: str) -> np.ndarray:
    """Keep selected base axes (zero unselected components); always shape (3,)."""
    if axes not in AXES:
        raise ValueError(f"axes: 不支持 {axes!r}，仅允许 {AXES}")
    v = _require_finite("v3", v3).reshape(-1)
    if v.shape != (3,):
        raise ValueError(f"v3: 需要 3 元素向量，当前 shape={v.shape}")
    if axes == "xy":
        return np.array([v[0], v[1], 0.0], dtype=np.float64)
    return np.array([v[0], v[1], v[2]], dtype=np.float64)


def clamp_norm(v: Any, limit: float) -> np.ndarray:
    """Scale vector proportionally down to `limit` if its L2 norm exceeds `limit`."""
    vec = _require_finite("v", v).astype(np.float64, copy=True)
    lim = float(_require_finite("limit", limit))
    if lim <= 0.0:
        raise ValueError(f"limit: 必须大于 0，当前为 {lim}")
    n = float(np.linalg.norm(vec))
    if n <= lim:
        return vec
    return vec * (lim / n)


def cumulative_exceeded(step_norm: float, cum_norm: float, limit: float) -> bool:
    """Return True when cumulative executed path length reaches or exceeds `limit`."""
    s = float(_require_finite("step_norm", step_norm))
    c = float(_require_finite("cum_norm", cum_norm))
    lim = float(_require_finite("limit", limit))
    if s < 0.0 or c < 0.0 or lim <= 0.0:
        raise ValueError("cumulative_exceeded: step_norm/cum_norm 须非负，limit 须为正")
    return bool(c + s >= lim)


def cam_to_base_point(p_cam: Any, T_cam2base: Any) -> np.ndarray:
    """Transform a 3D point from camera frame to base frame."""
    p = _require_finite("p_cam", p_cam).reshape(-1)
    if p.shape != (3,):
        raise ValueError(f"p_cam: 需要 3 元素向量，当前 shape={p.shape}")
    T = _require_finite("T_cam2base", T_cam2base)
    if T.shape != (4, 4):
        raise ValueError(f"T_cam2base: 需要 (4, 4) 矩阵，当前 shape={T.shape}")
    return (T[:3, :3] @ p + T[:3, 3]).astype(np.float64)


def compute_offset(obj_base_xyz: Any, target_xyz: Any, axes: str) -> np.ndarray:
    """Compute base-frame offset vector of length len(axes) ('xy'->2, 'xyz'->3)."""
    obj = _require_finite("obj_base_xyz", obj_base_xyz).reshape(-1)
    tgt = _require_finite("target_xyz", target_xyz).reshape(-1)
    if obj.shape != (3,) or tgt.shape != (3,):
        raise ValueError("compute_offset: obj_base_xyz 和 target_xyz 必须为 3 元素向量")
    filtered = filter_axes(obj - tgt, axes)
    return filtered[: len(axes)].copy()


def compute_offset_from_cam(
    p_cam: Any, T_cam2base: Any, target_xyz: Any, axes: str
) -> np.ndarray:
    """Offline/online entry point: transform camera-frame point and compute offset."""
    p_base = cam_to_base_point(p_cam, T_cam2base)
    return compute_offset(p_base, target_xyz, axes)


def jaw_midline_px_at_depth(
    u_mid: float,
    z_cam: float,
    K: np.ndarray,
    T_hand_eye: Optional[np.ndarray],
    fingertip_beyond_tcp_m: float = 0.0,
) -> float:
    """Pixel u of the jaw midline re-anchored at camera depth ``z_cam``.

    The calibrated ``u_mid`` (finger_gap_px midpoint) was measured with the
    block face at the fingertip depth ``z_tip``; at a different depth the
    camera's ~8 mm offset from the jaw symmetry plane shifts the midline —
    a pure differential-parallax correction, NEVER the absolute hand-eye
    reprojection (which carries the unmeasured static hand-eye bias).

    Exact along the tool-x line through the fingertip midpoint:
    u_ref(z) = cx + (u_mid - cx) * z_tip/z + fx * e_tx.x/e_tx.z * (1 - z_tip/z).
    Returns ``u_mid`` unchanged when T_hand_eye is None, the geometry is
    degenerate, or ``z_cam <= 0``.
    """
    if T_hand_eye is None or float(z_cam) <= 0.0:
        return float(u_mid)
    try:
        T_tcp2cam = np.linalg.inv(np.asarray(T_hand_eye, dtype=np.float64))
        p_tip = (
            T_tcp2cam[:3, :3]
            @ np.array([float(fingertip_beyond_tcp_m), 0.0, 0.0])
            + T_tcp2cam[:3, 3]
        )
        z_tip = float(p_tip[2])
        e_tx = T_tcp2cam[:3, 0]
    except Exception:
        return float(u_mid)
    if not (z_tip > 0.05 and abs(float(e_tx[2])) > 0.1):
        return float(u_mid)
    K64 = np.asarray(K, dtype=np.float64)
    cx = float(K64[0, 2])
    fx = float(K64[0, 0])
    z = float(z_cam)
    return float(
        cx
        + (float(u_mid) - cx) * z_tip / z
        + fx * float(e_tx[0]) / float(e_tx[2]) * (1.0 - z_tip / z)
    )


def object_ref_from_grasp6d(
    grasp6d: tuple[float, ...], insertion_depth_m: float, z_lift_m: float = 0.0
) -> np.ndarray:
    """Compute expected object top-surface point by backing out along tool-X.

    ``z_lift_m`` removes any vertical fingertip clearance lift added purely for
    table clearance (tilt compensation), keeping the reference on the actual
    object top surface.
    """
    xg, yg, zg, rxg, ryg, rzg = (float(v) for v in grasp6d)
    tool_x = pose6d_to_mat4(0.0, 0.0, 0.0, rxg, ryg, rzg)[:3, 0]
    p = np.array([xg, yg, zg], dtype=np.float64) - tool_x * float(insertion_depth_m)
    p[2] -= float(z_lift_m)
    return p


def estimate_cam_depth_from_plane(
    center_px: Any,
    known_z_m: float,
    T_cam2base: Any,
    K: Any,
    fallback_point_base: Any = None,
) -> float:
    """Compute positive camera-frame Z depth from known object top-surface Z."""
    T = _require_finite("T_cam2base", T_cam2base)
    if T.shape != (4, 4):
        raise ValueError(f"T_cam2base: 需要 (4, 4) 矩阵，当前 shape={T.shape}")
    K_arr = _require_finite("K", K)
    if K_arr.shape != (3, 3):
        raise ValueError(f"K: 需要 (3, 3) 内参矩阵，当前 shape={K_arr.shape}")
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    if fx == 0.0 or fy == 0.0:
        raise ValueError("K: fx/fy 不能为 0")
    c_px = _require_finite("center_px", center_px).reshape(-1)
    if c_px.shape != (2,):
        raise ValueError("center_px: 必须为 2 元素坐标")
    z_plane = float(_require_finite("known_z_m", known_z_m))
    d_cam = np.array(
        [
            (c_px[0] - float(K_arr[0, 2])) / fx,
            (c_px[1] - float(K_arr[1, 2])) / fy,
            1.0,
        ],
        dtype=np.float64,
    )
    d_base = T[:3, :3] @ d_cam
    if abs(float(d_base[2])) > 1e-6:
        t = (z_plane - float(T[2, 3])) / float(d_base[2])
        if t > 0.0:
            return float(t)
    if fallback_point_base is not None:
        pt = _require_finite("fallback_point_base", fallback_point_base).reshape(-1)
        if pt.shape == (3,):
            p_cam = np.linalg.inv(T[:3, :3]) @ (pt - T[:3, 3])
            if float(p_cam[2]) > 0.0:
                return float(p_cam[2])
    raise ValueError("estimate_cam_depth_from_plane: 无法从已知顶面高度得到正相机深度")


def pixel_ref_offset(
    center_px: Any,
    ref_px: Any,
    depth_m: Optional[float],
    K: Any,
    R_cam2base: Any,
    *,
    known_z_m: Optional[float] = None,
    T_cam2base: Any = None,
    fallback_point_base: Any = None,
) -> np.ndarray:
    """Compute base-frame XY offset (shape (3,), z=0) by comparing against ref_px."""
    c_px = _require_finite("center_px", center_px).reshape(-1)
    r_px = _require_finite("ref_px", ref_px).reshape(-1)
    if c_px.shape != (2,) or r_px.shape != (2,):
        raise ValueError("pixel_ref_offset: center_px 和 ref_px 必须为 2 元素坐标")
    K_arr = _require_finite("K", K)
    if K_arr.shape != (3, 3):
        raise ValueError(f"K: 需要 (3, 3) 内参矩阵，当前 shape={K_arr.shape}")
    fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
    if fx == 0.0 or fy == 0.0:
        raise ValueError("K: fx/fy 不能为 0")
    R = _require_finite("R_cam2base", R_cam2base)
    if R.shape != (3, 3):
        raise ValueError(f"R_cam2base: 需要 (3, 3) 旋转矩阵，当前 shape={R.shape}")
    if depth_m is not None:
        z = float(_require_finite("depth_m", depth_m))
        if z <= 0.0:
            raise ValueError(f"depth_m: 必须大于 0，当前为 {z}")
    else:
        if known_z_m is None or T_cam2base is None:
            raise ValueError("pixel_ref_offset: depth_m 缺失时必须提供 known_z_m 与 T_cam2base")
        z = estimate_cam_depth_from_plane(
            c_px, known_z_m, T_cam2base, K_arr, fallback_point_base=fallback_point_base
        )
    d_cam = np.array(
        [(c_px[0] - r_px[0]) * z / fx, (c_px[1] - r_px[1]) * z / fy, 0.0],
        dtype=np.float64,
    )
    return filter_axes(R @ d_cam, "xy")


def wrap_check_geom(
    short_edge_pts: Any,
    finger_gap_px: Any,
    margin_px: float,
) -> dict[str, Any]:
    """Check whether object short-edge endpoints lie inside the open finger gap."""
    pts = _require_finite("short_edge_pts", short_edge_pts)
    gap = _require_finite("finger_gap_px", finger_gap_px)
    if pts.shape != (2, 2):
        raise ValueError(f"short_edge_pts: 需要 (2, 2)，当前 shape={pts.shape}")
    if gap.shape != (2, 2):
        raise ValueError(f"finger_gap_px: 需要 (2, 2)，当前 shape={gap.shape}")
    margin = float(_require_finite("margin_px", margin_px))
    if margin < 0.0:
        raise ValueError(f"margin_px: 不能为负，当前为 {margin}")

    a, b = gap[0], gap[1]
    ab = b - a
    L = float(np.linalg.norm(ab))
    if L <= 1e-9:
        raise ValueError("finger_gap_px: 两指尖点不能重合")
    u = ab / L
    perp_n = np.array([-u[1], u[0]], dtype=np.float64)

    slacks: list[float] = []
    passed = True
    for p in pts:
        rel = p - a
        t = float(np.dot(rel, u))
        perp = abs(float(np.dot(rel, perp_n)))
        slacks.extend([t - margin, (L - margin) - t, (L / 2.0) - perp])
        if not (margin <= t <= L - margin and perp <= L / 2.0):
            passed = False

    return {
        "pass": bool(passed),
        "slack_px": float(min(slacks)),
        "L_px": L,
    }


def depth_wrap_check_geom(
    T_tcp: Any,
    pts_base: Any,
    obj_top_z_m: float,
    *,
    fingertip_beyond_tcp_m: float,
    finger_half_span_m: float,
    table_z_m: Optional[float],
    fingertip_clearance_m: float = 0.005,
    tip_level_tol_m: Optional[float] = None,
    min_overlap_m: Optional[float] = None,
    wrap_margin_m: Optional[float] = None,
    z_track_tol_m: Optional[float] = None,
    T_cmd: Optional[Any] = None,
) -> dict[str, Any]:
    """3D FK fingertip vs object point-cloud wrap check (conditions a/b/c)."""
    T = _require_finite("T_tcp", T_tcp)
    if T.shape != (4, 4):
        raise ValueError(f"T_tcp: 需要 (4, 4) 矩阵，当前 shape={T.shape}")
    if T_cmd is not None:
        T_c = _require_finite("T_cmd", T_cmd)
        if T_c.shape != (4, 4):
            raise ValueError(f"T_cmd: 需要 (4, 4) 矩阵，当前 shape={T_c.shape}")
    else:
        T_c = T
    pts = _require_finite("pts_base", pts_base)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 1:
        raise ValueError(f"pts_base: 需要 (N, 3) 非空点云，当前 shape={pts.shape}")
    top_z = float(_require_finite("obj_top_z_m", obj_top_z_m))
    beyond = float(_require_finite("fingertip_beyond_tcp_m", fingertip_beyond_tcp_m))
    half_span = float(_require_finite("finger_half_span_m", finger_half_span_m))
    if half_span <= 0.0:
        raise ValueError(f"finger_half_span_m: 必须大于 0，当前为 {half_span}")
    clearance = float(_require_finite("fingertip_clearance_m", fingertip_clearance_m))

    tcp_xyz = T[:3, 3]
    tool_x = T[:3, 0]
    tool_y = T[:3, 1]
    tip_plus = tcp_xyz + tool_x * beyond + tool_y * half_span
    tip_minus = tcp_xyz + tool_x * beyond - tool_y * half_span

    z_plus = float(tip_plus[2])
    z_minus = float(tip_minus[2])
    tip_level_diff_m = abs(z_plus - z_minus)

    tcp_cmd_xyz = T_c[:3, 3]
    tool_cmd_x = T_c[:3, 0]
    tool_cmd_y = T_c[:3, 1]
    tip_plus_cmd = tcp_cmd_xyz + tool_cmd_x * beyond + tool_cmd_y * half_span
    tip_minus_cmd = tcp_cmd_xyz + tool_cmd_x * beyond - tool_cmd_y * half_span
    z_plus_cmd = float(tip_plus_cmd[2])
    z_minus_cmd = float(tip_minus_cmd[2])
    min_tip_z_cmd = min(z_plus_cmd, z_minus_cmd)
    max_tip_z_cmd = max(z_plus_cmd, z_minus_cmd)

    if tip_level_tol_m is None:
        print("[Servo] depth wrap check (a) 跳过：tip_level_tol_m 未实测(null)")
        cond_a: Optional[bool] = None
        margin_a_m: Optional[float] = None
    else:
        tol = float(_require_finite("tip_level_tol_m", tip_level_tol_m))
        margin_a_m = tol - tip_level_diff_m
        cond_a = bool(tip_level_diff_m <= tol)

    max_tip_z = max(z_plus, z_minus)
    min_tip_z = min(z_plus, z_minus)
    overlap_m = top_z - max_tip_z

    if table_z_m is None:
        print("[Servo] depth wrap check (b-table) 跳过：table_z_m 未提供")
        clearance_margin_m: Optional[float] = None
        clearance_margin_cmd: Optional[float] = None
        cond_b_table: Optional[bool] = None
    else:
        tz = float(_require_finite("table_z_m", table_z_m))
        clearance_margin_cmd = min_tip_z_cmd - (tz + clearance)
        if z_track_tol_m is None:
            print("[Servo] depth wrap check (b-table): z_track_tol_m 未配置(null)，退回现有行为 (门槛为 table_z + fingertip_clearance)")
            effective_tol = 0.0
        else:
            effective_tol = float(_require_finite("z_track_tol_m", z_track_tol_m))
        clearance_margin_m = min_tip_z - (tz + clearance - effective_tol)
        if min_tip_z < tz:
            cond_b_table = False
        else:
            cond_b_table = bool(clearance_margin_m >= 0.0)

    if min_overlap_m is None:
        print("[Servo] depth wrap check (b-overlap) 跳过：min_overlap_m 未实测(null)")
        overlap_margin_m: Optional[float] = None
        cond_b_overlap: Optional[bool] = None
    else:
        mo = float(_require_finite("min_overlap_m", min_overlap_m))
        overlap_margin_m = overlap_m - mo
        cond_b_overlap = bool(overlap_margin_m >= 0.0)

    if cond_b_table is None and cond_b_overlap is None:
        cond_b: Optional[bool] = None
    else:
        cond_b = bool(
            (True if cond_b_table is None else cond_b_table)
            and (True if cond_b_overlap is None else cond_b_overlap)
        )

    y_xy = tool_y[:2]
    y_xy_norm = float(np.linalg.norm(y_xy))
    if y_xy_norm > 1e-6:
        u_y = y_xy / y_xy_norm
        s_pts = pts[:, :2] @ u_y
        s_min = float(np.min(s_pts))
        s_max = float(np.max(s_pts))
        s_plus = float(tip_plus[:2] @ u_y)
        s_minus = float(tip_minus[:2] @ u_y)
        tip_lo = min(s_plus, s_minus)
        tip_hi = max(s_plus, s_minus)
        side_lo = s_min - tip_lo
        side_hi = tip_hi - s_max
        if wrap_margin_m is None:
            print("[Servo] depth wrap check (c) 跳过：wrap_margin_m 未配置(null)")
            cond_c: Optional[bool] = None
            margin_c_m: Optional[float] = None
            wrap_lo_m: Optional[float] = None
            wrap_hi_m: Optional[float] = None
        else:
            wm = float(_require_finite("wrap_margin_m", wrap_margin_m))
            wrap_lo_m = side_lo - wm
            wrap_hi_m = side_hi - wm
            margin_c_m = min(wrap_lo_m, wrap_hi_m)
            cond_c = bool(margin_c_m >= 0.0)
    else:
        s_min = 0.0
        s_max = 0.0
        tip_lo = 0.0
        tip_hi = 0.0
        if wrap_margin_m is None:
            print("[Servo] depth wrap check (c) 跳过：wrap_margin_m 未配置(null)")
            cond_c = None
            margin_c_m = None
            wrap_lo_m = None
            wrap_hi_m = None
        else:
            cond_c = False
            margin_c_m = -half_span
            wrap_lo_m = -half_span
            wrap_hi_m = -half_span

    active = [c for c in (cond_a, cond_b, cond_c) if c is not None]
    passed = all(active) if active else True

    return {
        "pass": bool(passed),
        "tip_plus": [float(tip_plus[0]), float(tip_plus[1]), float(tip_plus[2])],
        "tip_minus": [float(tip_minus[0]), float(tip_minus[1]), float(tip_minus[2])],
        "tip_plus_meas": [float(tip_plus[0]), float(tip_plus[1]), float(tip_plus[2])],
        "tip_minus_meas": [float(tip_minus[0]), float(tip_minus[1]), float(tip_minus[2])],
        "tip_plus_cmd": [float(tip_plus_cmd[0]), float(tip_plus_cmd[1]), float(tip_plus_cmd[2])],
        "tip_minus_cmd": [float(tip_minus_cmd[0]), float(tip_minus_cmd[1]), float(tip_minus_cmd[2])],
        "tip_min_z_meas": float(min_tip_z),
        "tip_max_z_meas": float(max_tip_z),
        "tip_min_z_cmd": float(min_tip_z_cmd),
        "tip_max_z_cmd": float(max_tip_z_cmd),
        "obj_top_z_m": float(top_z),
        "obj_proj_range": [float(s_min), float(s_max)],
        "tip_proj_range": [float(tip_lo), float(tip_hi)],
        "tip_level_diff_m": float(tip_level_diff_m),
        "overlap_m": float(overlap_m),
        "margins_m": {
            "level": margin_a_m,
            "overlap": overlap_margin_m,
            "table_clearance": clearance_margin_m,
            "table_clearance_meas": clearance_margin_m,
            "table_clearance_cmd": clearance_margin_cmd,
            "wrap": margin_c_m,
            "wrap_lo": wrap_lo_m,
            "wrap_hi": wrap_hi_m,
        },
        "checks": {
            "a_tip_level": cond_a,
            "b_height": cond_b,
            "b_overlap": cond_b_overlap,
            "b_table_clearance": cond_b_table,
            "c_lateral_wrap": cond_c,
        },
    }


@dataclass
class FrameMeasure:
    pick: Any                       # GraspPose
    xyz_base: np.ndarray            # (3,)
    source: str                     # "top_surface" | "cam_position" | "rgb_centroid"
    T_cam2base: np.ndarray
    predicted_px: Optional[tuple[float, float]]
    grasps: list                    # all GraspPose detections for visualization


def measure_object_base(
    color: np.ndarray,
    depth_mm: np.ndarray,
    *,
    detect: Callable[[np.ndarray], list],
    K: np.ndarray,
    T_cam2base: np.ndarray,
    class_name: str,
    target_top_xyz: Any,
    max_reassoc_px: float,
    depth_quantile: float,
    sources: tuple[str, ...] = ("top_surface", "rgb_centroid"),
    any_class: bool = True,
    diag_out: Optional[dict[str, Any]] = None,
    erode_px: int = 3,
    top_band_m: float = 0.008,
    min_cloud_points: int = 30,
) -> Optional[FrameMeasure]:
    """Single-frame detect -> estimate_grasps -> reassociate -> base xyz.

    Shared by the servo loop and external callers. Re-associates over all
    detections that have a ``center_px`` (preferring ``class_name`` and falling
    back across classes when ``any_class=True``); ``g.is_valid`` only gates the
    depth-dependent ``top_surface`` and ``cam_position`` sources so depthless
    frames still fall back cleanly to ``rgb_centroid``.
    """
    results = detect(color)
    grasps = estimate_grasps(results, depth_mm, K, depth_quantile=depth_quantile)
    T = np.asarray(T_cam2base, dtype=np.float64)
    tgt = np.asarray(target_top_xyz, dtype=np.float64).reshape(3)
    pred = predict_pixel(tgt, T, K)

    if diag_out is not None:
        dets: list[dict[str, Any]] = []
        for g in grasps:
            c_px = getattr(g, "center_px", None)
            dist = (
                float(math.hypot(float(c_px[0]) - float(pred[0]), float(c_px[1]) - float(pred[1])))
                if (pred is not None and c_px is not None)
                else None
            )
            dets.append(
                {
                    "class_name": str(getattr(g, "class_name", "")),
                    "conf": float(getattr(g, "conf", 0.0)),
                    "center_px": (
                        None if c_px is None else [float(c_px[0]), float(c_px[1])]
                    ),
                    "dist_to_pred_px": dist,
                }
            )
        diag_out["predicted_px"] = (
            None if pred is None else (float(pred[0]), float(pred[1]))
        )
        diag_out["grasps"] = grasps
        diag_out["detections"] = dets

    with_center = [g for g in grasps if getattr(g, "center_px", None) is not None]
    if not with_center:
        return None

    pick = reassociate_grasp(
        with_center, class_name, pred, max_reassoc_px, any_class=any_class
    )
    if pick is None:
        return None

    for src in sources:
        if src == "top_surface":
            if pick.is_valid and getattr(pick, "mask", None) is not None:
                meas = measure_top_surface_base(
                    depth_mm, pick.mask, K, T,
                    erode_px=erode_px, band_m=top_band_m,
                    min_points=min_cloud_points)
                if meas is not None:
                    # 2026-11-22-06 T1: measure_top_surface_base returns
                    # "z_top" (quantile top-surface Z), never "z" — reading
                    # "z" always fell back to tgt[2] and made the confirm
                    # frame re-report the FIRST frame's dz (cum[2] then
                    # cancelled it exactly), forcing a duplicate Z move.
                    if "z_top" in meas and meas["z_top"] is not None:
                        z_val = float(meas["z_top"])
                    elif "z" in meas and meas["z"] is not None:
                        z_val = float(meas["z"])
                    else:
                        z_val = float(tgt[2])
                    xyz = np.array(
                        [float(meas["x"]), float(meas["y"]), z_val], dtype=np.float64
                    )
                    return FrameMeasure(
                        pick=pick,
                        xyz_base=xyz,
                        source="top_surface",
                        T_cam2base=T,
                        predicted_px=pred,
                        grasps=grasps,
                    )
        elif src == "cam_position":
            if pick.is_valid and getattr(pick, "position", None) is not None:
                xyz = cam_to_base_point(pick.position, T)
                return FrameMeasure(
                    pick=pick,
                    xyz_base=xyz,
                    source="cam_position",
                    T_cam2base=T,
                    predicted_px=pred,
                    grasps=grasps,
                )
        elif src == "rgb_centroid":
            cx, cy = centroid_to_base_xy(pick.center_px, float(tgt[2]), T, K)
            xyz = np.array([cx, cy, float(tgt[2])], dtype=np.float64)
            return FrameMeasure(
                pick=pick,
                xyz_base=xyz,
                source="rgb_centroid",
                T_cam2base=T,
                predicted_px=pred,
                grasps=grasps,
            )
        else:
            raise ValueError(f"Unknown measure source: {src!r}")
    return None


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


def run_visual_servo(
    ctx: ServoContext,
    cfg: ServoConfig,
    *,
    grasp6d: tuple[float, ...],
    pre6d: tuple[float, ...],
    insertion_depth_m: float,
    logger: ServoLogger,
    dry_run: bool = False,
    z_lift_m: float = 0.0,
    object_top_xyz: Optional[Any] = None,
    # 2026-11-23 Phase-4 T4 (j1_aim_direct): deterministic geometric land
    # advance = d_land - d_cand. The single joint-PTP drop landed the arm
    # at pre6d_land = pre6d - this*tool_x; the same scalar is merged into
    # the executed align moves so the arm ends at pre6d + correction while
    # res.offset keeps a strictly-zero tool_x projection. Pure scalar —
    # never derived from the S6 point-cloud dx_tool_x channel.
    advance_tool_x_m: float = 0.0,
) -> ServoResult:
    """Execute the close-range visual servo loop at the pregrasp pose."""
    logger.set_config(cfg)
    n_axes = len(cfg.adjust_axes)
    xg, yg, zg, rxg, ryg, rzg = (float(v) for v in grasp6d)
    xp, yp, zp, rxp, ryp, rzp = (float(v) for v in pre6d)
    cmd_pre_xyz = np.array([xp, yp, zp], dtype=np.float64)
    cmd_pre_rpy = (rxp, ryp, rzp)
    if object_top_xyz is not None:
        target = _require_finite("object_top_xyz", object_top_xyz).reshape(3).copy()
    else:
        target = object_ref_from_grasp6d(grasp6d, insertion_depth_m, z_lift_m=z_lift_m)

    cum = np.zeros(3, dtype=np.float64)
    cum_norm = 0.0
    fail_count = 0
    iterations_done = 0
    reason = Termination.MAX_ITERATIONS
    converged = False
    last_raw_norm: Optional[float] = None
    last_jaw_width_m: Optional[float] = None
    last_pick_conf: Optional[float] = None
    # S6 oneshot_plane_2d (--side non-top): the offset tuple carries 3
    # base-frame components (tool-y lateral + base-z; tool-x locked to 0).
    # Top/legacy paths keep the n_axes-shaped offset.
    plane2d = bool(
        cfg.mode == "oneshot"
        and cfg.oneshot_plane_2d
        and cfg.offset_source == "hand_eye"
    )
    result_n = 3 if plane2d else n_axes
    result_offset: Optional[tuple[float, ...]] = None
    result_applied = True
    pre_moved = False
    live_table_z: Optional[float] = None
    land_adv_done = False
    R_g = (
        pose6d_to_mat4(0.0, 0.0, 0.0, rxg, ryg, rzg) if plane2d else None
    )
    palm_drop = palm_housing_floor_drop_m(R_g) if R_g is not None else 0.0
    # 2026-11-23 Phase-2 T1: the fingertip/body envelope drops BELOW the
    # palm rear corner at tilt — the old palm-only floor let tilt=55 deg
    # runs (110758/110819) command grasp z 4.5/1.4 mm above the real table,
    # the PTP fingertip-clearance gate then refused the joint leg and the
    # push-in fell back to a 0.91 s unchecked Cartesian dive. tip_drop is
    # constant for the whole servo run (R_g fixed by grasp6d rpy).
    # 2026-11-23 Phase-3 T3: full FingerGeom 8-corner envelope — identical
    # to ArmPlanner.check_points' finger_local @ R.T, so the floor now
    # counts the +-half_span tool-y corners the 2-term formula dropped
    # (half_span * |R[2,1]| ~ 4-5 mm at h=+-15 deg roll). With R[2,1]==0
    # and tool_x not pointing up the min over the 8 points reduces to the
    # same beyond*|tx.z| + fht*|tz.z| terms as before (bit-identical).
    tip_drop = (
        max(
            0.0,
            float(
                -np.min(
                    (
                        FingerGeom(
                            half_span_m=float(ctx.finger_half_span_m),
                            beyond_tcp_m=float(ctx.fingertip_beyond_tcp_m),
                            half_thickness_m=float(ctx.finger_half_thickness_m),
                        ).points_local()
                        @ R_g[:3, :3].T
                    )[:, 2]
                )
            ),
        )
        if R_g is not None else 0.0
    )
    # 2026-11-22 --side S6 task book T3: normalized jaw-axis XY direction
    # for the lateral measure/step. For real --side poses tool_y is exactly
    # horizontal (norm 1) so this equals tool_y[:2]; a degenerate (vertical
    # jaw-axis) pose keeps the raw zeros so the legacy lateral projection
    # stays bit-identical.
    u_lat = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if R_g is not None:
        _ty = R_g[:3, 1]
        _un = float(math.hypot(float(_ty[0]), float(_ty[1])))
        if _un > 1e-9:
            u_lat = np.array(
                [float(_ty[0]) / _un, float(_ty[1]) / _un, 0.0],
                dtype=np.float64,
            )
        else:
            u_lat = np.array([float(_ty[0]), float(_ty[1]), 0.0],
                             dtype=np.float64)

    def _make_result() -> ServoResult:
        nonlocal cum_norm
        # 2026-11-23 Phase-3 T3: a confirm frame may refresh live_table_z
        # HIGHER while the residual still lands inside a deadband (or on a
        # log-only frame), leaving the terminal z below the hard floor the
        # _home_leg_clearance gate then vetoes. On a converged, applied
        # result recompute the floor from the LAST live measurement and
        # top the endpoint up to it (S7 push-in z only — no extra pregrasp
        # move, no offset/limit re-derivation).
        if (
            plane2d
            and converged
            and bool(result_applied)
            and result_offset is None
            and live_table_z is not None
        ):
            final_floor_z = float(live_table_z) + max(
                palm_drop + float(cfg.oneshot_live_table_clear_m),
                tip_drop + float(ctx.fingertip_clearance_m) + 0.001,
            )
            if zg + float(cum[2]) < final_floor_z - 1e-6:
                if ctx.ik_precheck is None or ctx.ik_precheck(
                    (
                        xg + float(cum[0]),
                        yg + float(cum[1]),
                        final_floor_z,
                        rxg,
                        ryg,
                        rzg,
                    )
                ):
                    cum[2] = final_floor_z - zg
                    cum_norm = float(np.linalg.norm(cum))
        final_grasp = (
            xg + float(cum[0]),
            yg + float(cum[1]),
            zg + float(cum[2]),
            rxg,
            ryg,
            rzg,
        )
        return ServoResult(
            offset=(
                result_offset
                if result_offset is not None
                else tuple(float(cum[i]) for i in range(result_n))
            ),
            reason=reason,
            converged=converged,
            iterations=iterations_done,
            cum_norm_m=float(cum_norm),
            final_grasp6d=final_grasp,
            last_jaw_width_m=last_jaw_width_m,
            last_pick_conf=last_pick_conf,
            applied=bool(result_applied),
            live_table_z_m=live_table_z,
            pre_moved=bool(pre_moved),
            land_adv_done=bool(land_adv_done),
        )

    def _live_floor_z(depth_img: Any, mask_img: Any, center_xyz: Any) -> Optional[float]:
        """S6 live-table hard floor as an ABSOLUTE base-frame Z:
        annulus-measured table + palm-housing proxy + oneshot_live_table_clear_m.
        None when unmeasurable (no fn / no depth / no centre / bad value) —
        the caller then imposes no bound. A commanded grasp z below the
        returned floor must be lifted; the bound is NEVER re-capped by
        oneshot_z_up_limit_m and never halved by the IK fallback."""
        nonlocal live_table_z
        if (
            not plane2d
            or ctx.measure_table_z_fn is None
            or depth_img is None
            or center_xyz is None
        ):
            return None
        try:
            tbl = ctx.measure_table_z_fn(depth_img, mask_img, center_xyz)
        except Exception as exc:
            print(f"[Servo][WARN] 实时桌面测量异常（{exc}）——放弃桌面硬下界")
            return None
        if tbl is None or not math.isfinite(float(tbl)):
            return None
        live_table_z = float(tbl)
        # 2026-11-23 Phase-2 T1: take the HIGHER of the two envelopes —
        # palm housing + live clear vs fingertip + fingertip_clearance +
        # 1 mm FK/IK solver tolerance (arm_planner's 1e-3 m margin). At
        # tilt the fingertip branch wins; at horizontal poses the palm
        # branch stays bit-identical to before.
        palm_need = palm_drop + float(cfg.oneshot_live_table_clear_m)
        tip_need = tip_drop + float(ctx.fingertip_clearance_m) + 0.001
        return float(tbl) + max(palm_need, tip_need)

    def _measure_plane2d(
        m: "FrameMeasure",
        depth_img: Any,
        T_cb: np.ndarray,
        zg_cur: float,
        target_cur: np.ndarray,
        diag_out: Optional[dict[str, Any]] = None,
    ) -> tuple[float, float, float, float, Optional[float]]:
        """S6 plane-2d residual at the CURRENT (possibly shifted) pose.

        Returns ``(dy_raw, dz_reg, dz_eff, dz_floor, floor_z)``:

        - ``dy_raw`` — lateral jaw-axis error. With a calibrated
          ``finger_gap_px`` AND a full-open jaw (ctx.jaw_is_full_open) it is
          measured directly in pixels around the open-jaw midline
          (camera -> base through ``T_cb``), so arm tracking statics can
          no longer cancel it out; otherwise it falls back to the classic
          base-frame target difference projected on ``u_lat``.
        - ``dz_reg`` — capped insertion-depth z-channel correction.
        - ``dz_eff`` — ``max(dz_reg, floor_z - zg_cur)``: the live-table
          hard floor is never truncated by the z caps.
        - ``dz_floor`` / ``floor_z`` — the floor terms (dz_floor >= 0).
        """
        dy_raw = float(
            np.dot(np.asarray(m.xyz_base, dtype=np.float64) - target_cur, u_lat)
        )
        if cfg.finger_gap_px is not None and bool(ctx.jaw_is_full_open):
            z_cam = 0.0
            u_obj: Optional[float] = None
            if m.source in ("top_surface", "depth_protrusion"):
                # 2026-11-23 Phase-3 T1: re-project the measured 3D
                # top-surface centre — the oblique-view 2D mask centre
                # (front face + edge shadow in the bbox) is biased off the
                # true geometric centre, so it can no longer set dy_raw.
                try:
                    p_top_cam = np.linalg.inv(T_cb[:3, :3]) @ (
                        np.asarray(m.xyz_base, dtype=np.float64) - T_cb[:3, 3]
                    )
                    if float(p_top_cam[2]) > 0.0:
                        z_cam = float(p_top_cam[2])
                        u_obj = (
                            float(ctx.K[0, 0]) * float(p_top_cam[0]) / z_cam
                            + float(ctx.K[0, 2])
                        )
                except Exception:
                    z_cam = 0.0
                    u_obj = None
            if u_obj is None:
                pos = getattr(m.pick, "position", None)
                try:
                    if pos is not None and float(pos[2]) > 0.0:
                        z_cam = float(pos[2])
                except (TypeError, ValueError, IndexError):
                    z_cam = 0.0
                if z_cam <= 0.0:
                    try:
                        p_cam = np.linalg.inv(T_cb[:3, :3]) @ (
                            np.asarray(m.xyz_base, dtype=np.float64) - T_cb[:3, 3]
                        )
                        if float(p_cam[2]) > 0.0:
                            z_cam = float(p_cam[2])
                    except Exception:
                        z_cam = 0.0
                cpx = getattr(m.pick, "center_px", None)
                if cpx is not None:
                    u_obj = float(cpx[0])
            if diag_out is not None:
                diag_out["u_obj_px"] = None if u_obj is None else float(u_obj)
                diag_out["z_cam_m"] = float(z_cam)
            if z_cam > 0.0 and u_obj is not None and float(ctx.K[0, 0]) > 0.0:
                u_mid = 0.5 * (
                    float(cfg.finger_gap_px[0][0])
                    + float(cfg.finger_gap_px[1][0])
                )
                # Anchored differential parallax: exact at the fingertip
                # calibration depth, corrects the ~6 px / 1.6 mm shift at
                # real block-face depths without inheriting the raw
                # hand-eye static bias (Phase-3 T1).
                u_ref = jaw_midline_px_at_depth(
                    u_mid, z_cam, ctx.K, ctx.T_hand_eye,
                    ctx.fingertip_beyond_tcp_m)
                if diag_out is not None:
                    diag_out["u_ref_px"] = float(u_ref)
                d_cam = np.array(
                    [
                        (float(u_obj) - u_ref) * z_cam / float(ctx.K[0, 0]),
                        0.0,
                        0.0,
                    ],
                    dtype=np.float64,
                )
                dy_raw = float(np.dot(T_cb[:3, :3] @ d_cam, u_lat))
        z_want = float(m.xyz_base[2]) - float(cfg.oneshot_side_insertion_m)
        dz_reg = float(
            np.clip(
                z_want - float(zg_cur),
                -float(cfg.oneshot_z_down_limit_m),
                float(cfg.oneshot_z_up_limit_m),
            )
        )
        floor_z = _live_floor_z(
            depth_img, getattr(m.pick, "mask", None), m.xyz_base
        )
        dz_floor = (
            max(0.0, float(floor_z) - float(zg_cur))
            if floor_z is not None
            else 0.0
        )
        dz_eff = (
            max(dz_reg, float(floor_z) - float(zg_cur))
            if floor_z is not None
            else dz_reg
        )
        if diag_out is not None:
            # 2026-11-23 Phase-3B T2: 2-D section diagnostics for the
            # offline gate audit — pixel anchors plus the raw residuals.
            diag_out.setdefault("u_obj_px", None)
            diag_out.setdefault("u_ref_px", None)
            diag_out.setdefault("z_cam_m", None)
            diag_out["dy_raw_m"] = float(dy_raw)
            diag_out["dz_reg_m"] = float(dz_reg)
            diag_out["dz_floor_m"] = float(dz_floor)
        return dy_raw, dz_reg, dz_eff, dz_floor, floor_z

    def _depth_fallback_measure(
        depth_img: Any, T_cb: np.ndarray, tgt: np.ndarray
    ) -> Optional[FrameMeasure]:
        """2026-11-23 Phase-3 T2: RGB target_lost but depth usable ->
        pure-3D tabletop-protrusion re-association (top-face AprilTag /
        glare blinds YOLOE while the depth ROI still measures the block).
        Returns a ``depth_protrusion`` FrameMeasure, or None so the caller
        keeps the legacy target_lost path."""
        if not cfg.oneshot_depth_fallback or depth_img is None:
            return None
        try:
            meas = measure_protrusion_top_base(
                depth_img,
                ctx.K,
                T_cb,
                target_top_xyz=tgt,
                finger_gap_px=cfg.finger_gap_px,
                max_reassoc_px=cfg.max_reassoc_px,
            )
        except Exception as exc:
            print(f"[Servo][WARN] oneshot-2d: 深度兜底测量异常（{exc}）")
            return None
        if meas is None:
            return None
        print(
            "[Servo][WARN] oneshot-2d: RGB 未检出目标，"
            "启用 3D 深度桌面凸起兜底"
        )
        cpx = meas.get("center_px")
        ci = int(round(float(cpx[0]))) if cpx is not None else 0
        cj = int(round(float(cpx[1]))) if cpx is not None else 0
        rect = np.array(
            [[ci - 2, cj - 2], [ci + 2, cj - 2],
             [ci + 2, cj + 2], [ci - 2, cj + 2]],
            dtype=np.float32,
        )
        xyz = np.array(
            [float(meas["x"]), float(meas["y"]), float(meas["z_top"])],
            dtype=np.float64,
        )
        try:
            pos_cam = np.linalg.inv(T_cb[:3, :3]) @ (xyz - T_cb[:3, 3])
        except Exception:
            pos_cam = None
        pick = GraspPose(
            class_name=ctx.class_name,
            conf=None,
            bbox_xyxy=(ci - 2, cj - 2, ci + 2, cj + 2),
            center_px=(ci, cj),
            position=pos_cam,
            rotation=np.eye(3, dtype=np.float64),
            tcp_rotation=np.eye(3, dtype=np.float64),
            jaw_width_m=0.0,
            object_length_m=0.0,
            angle_deg=0.0,
            rect_points=rect,
            short_edge_points=np.array(
                [[ci - 2.0, float(cj)], [ci + 2.0, float(cj)]],
                dtype=np.float32,
            ),
            valid_depth_pixels=int(meas.get("n_used", 0)),
            mask=meas.get("mask"),
        )
        return FrameMeasure(
            pick=pick,
            xyz_base=xyz,
            source="depth_protrusion",
            T_cam2base=T_cb,
            predicted_px=predict_pixel(xyz, T_cb, ctx.K),
            grasps=[],
        )

    def _show_annotated(vis: Optional[np.ndarray], tag: str) -> None:
        """Push an annotated servo frame to the live preview window — a
        no-op unless the caller wired ctx.on_annotated_frame."""
        cb = getattr(ctx, "on_annotated_frame", None)
        if cb is None or vis is None:
            return
        try:
            cb(np.asarray(vis), str(tag))
        except Exception:
            pass

    def _dwell_oneshot(min_s: float) -> Optional[dict[str, Any]]:
        """2026-11-22-06 T3 settle dwell: prefer the measured
        ctx.wait_still gate (sliding-window position ptp); fall back to the
        legacy fixed sleep + estop_check when no gate is wired."""
        if float(min_s) <= 0.0:
            return None
        if ctx.wait_still is not None:
            res = ctx.wait_still(float(min_s))
            ctx.estop_check()
            return res
        ctx.sleep(float(min_s))
        ctx.estop_check()
        return None

    def _grab_fresh_frame(
        drain_n: int = 0,
    ) -> tuple[Any, Any, dict[str, Any]]:
        """2026-11-22-06 T2: drop ``drain_n`` driver-cached stale frames
        (each followed by an e-stop check), then grab the fresh pair.
        Returns (color, depth, meta) — meta carries frame_mono_s and
        drained_frames for ServoLogger.record_iter."""
        for _ in range(max(0, int(drain_n))):
            ctx.get_frame()
            ctx.estop_check()
        color, depth = ctx.get_frame()
        return color, depth, {
            "frame_mono_s": round(float(time.monotonic()), 6),
            "drained_frames": int(drain_n),
        }

    def _iter_meta(
        frame_meta: Optional[dict[str, Any]],
        dwell: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        """record_iter kwargs for one iteration: frame timestamp/drain
        count plus the measured settle diagnostics (None fields omitted
        by record_iter itself)."""
        out: dict[str, Any] = {}
        if frame_meta:
            out["frame_mono_s"] = frame_meta.get("frame_mono_s")
            out["drained_frames"] = frame_meta.get("drained_frames")
        if dwell:
            out["settle_s"] = dwell.get("elapsed_s")
            out["settle_ptp_deg"] = dwell.get("ptp_deg")
        return out

    # Per-iteration frame/settle meta, bound by the oneshot branch below;
    # _rec merges them into every record_iter of that iteration so
    # servo_log.json carries frame_mono_s / drained_frames / settle_*
    # without touching the iterative path (which keeps logger.record_iter).
    f0_meta: Optional[dict[str, Any]] = None
    f1_meta: Optional[dict[str, Any]] = None
    f2_meta: Optional[dict[str, Any]] = None
    dwell0: Optional[dict[str, Any]] = None
    dwell1: Optional[dict[str, Any]] = None
    dwell2: Optional[dict[str, Any]] = None

    def _rec(it_idx: int, *args: Any, **kwargs: Any) -> None:
        frames = {0: f0_meta, 1: f1_meta, 2: f2_meta}
        dwells = {0: dwell0, 1: dwell1, 2: dwell2}
        for k, v in _iter_meta(
                frames.get(int(it_idx)), dwells.get(int(it_idx))
        ).items():
            kwargs.setdefault(k, v)
        logger.record_iter(int(it_idx), *args, **kwargs)

    try:
        if not dry_run and not ctx.estop_present():
            print("[Servo][ERROR] E-Stop 未安装或未激活，拒绝执行伺服运动")
            reason = Termination.ESTOP_INACTIVE
            return _make_result()

        if not dry_run and not ctx.feedback_ok():
            print("[Servo][ERROR] 机械臂反馈无效，拒绝执行伺服运动")
            reason = Termination.FEEDBACK_LOST
            return _make_result()

        # --- S6 oneshot: one still frame -> one bounded terminal offset ----
        # Zero servo micro-moves: the returned offset is applied to grasp6d
        # directly by the caller (pregrasp_adjust_hook), so the arm never
        # moves for the servo itself. oneshot_settle_s covers the
        # pregrasp_settle_s that grasp_flow skips while a hook is mounted.
        if cfg.mode == "oneshot":
            dwell0 = (
                _dwell_oneshot(cfg.oneshot_settle_s) if not dry_run else None
            )
            diag: dict[str, Any] = {}
            t_iter0 = time.monotonic()
            color = depth = None
            f0_meta: Optional[dict[str, Any]] = None
            for attempt in range(max(1, int(cfg.max_frame_failures))):
                iterations_done = attempt + 1
                color, depth, fmeta = _grab_fresh_frame(
                    cfg.oneshot_drain_frames)
                if color is None or depth is None:
                    _rec(
                        attempt,
                        None,
                        None,
                        time.monotonic() - t_iter0,
                        None,
                        note="frame_failed",
                        status="frame_failed",
                        **_iter_meta(fmeta, dwell0),
                    )
                    print(
                        f"[Servo][WARN] oneshot: 相机取帧失败 "
                        f"({attempt + 1}/{cfg.max_frame_failures})"
                    )
                    continue
                f0_meta = fmeta
                break
            if color is None or depth is None:
                # S6 live floor: even with the colour frame lost, a usable
                # depth frame still measures the table — lift pure-Z when
                # the commanded grasp z sits below the hard floor.
                floor_z = _live_floor_z(depth, None, target)
                dz_floor = max(0.0, floor_z - zg) if floor_z is not None else 0.0
                if dz_floor > 0.0:
                    applied = False
                    if (ctx.ik_precheck is None
                            or ctx.ik_precheck(
                                (xg, yg, zg + dz_floor, rxg, ryg, rzg))):
                        cum = np.array([0.0, 0.0, dz_floor], dtype=np.float64)
                        cum_norm = float(dz_floor)
                        applied = True
                        print(
                            f"[Servo] oneshot-2d: 取帧失败但桌面硬下界触发，"
                            f"纯 Z 安全抬升 {dz_floor * 1000:.1f}mm"
                        )
                    else:
                        print(
                            "[Servo][WARN] oneshot-2d: 取帧失败且纯 Z 抬升 "
                            "IK 不可达——不施加偏移"
                        )
                    result_offset = (0.0, 0.0, float(dz_floor))
                    result_applied = applied
                reason = Termination.FRAME_FAILED
                return _make_result()
            it = iterations_done - 1

            logger.save_frame(it, color, depth)
            T_cam2base = np.asarray(ctx.cam_to_base(), dtype=np.float64)
            m = measure_object_base(
                color,
                depth,
                detect=ctx.detect,
                K=ctx.K,
                T_cam2base=T_cam2base,
                class_name=ctx.class_name,
                target_top_xyz=target,
                max_reassoc_px=cfg.max_reassoc_px,
                depth_quantile=ctx.depth_quantile,
                sources=ctx.allowed_sources,
                any_class=True,
                diag_out=diag,
                erode_px=ctx.mask_erode_px,
                top_band_m=ctx.top_band_m,
                min_cloud_points=ctx.min_cloud_points,
            )
            if m is None:
                m = _depth_fallback_measure(depth, T_cam2base, target)
            if m is None:
                logger.save_annotated(
                    it,
                    color,
                    None,
                    cfg.ref_px,
                    grasps=diag.get("grasps"),
                    predicted_px=diag.get("predicted_px"),
                )
                _rec(
                    it,
                    None,
                    None,
                    time.monotonic() - t_iter0,
                    None,
                    note="target_lost",
                    status="target_lost",
                    predicted_px=diag.get("predicted_px"),
                    detections=diag.get("detections", []),
                )
                print("[Servo][WARN] oneshot: 目标丢失，按原 grasp6d 抓取")
                # S6 live floor: the depth frame is still usable even with
                # the detection lost — lift pure-Z when the commanded grasp
                # z sits below the measured-table hard floor.
                floor_z = _live_floor_z(depth, None, target)
                dz_floor = max(0.0, floor_z - zg) if floor_z is not None else 0.0
                if dz_floor > 0.0:
                    applied = False
                    if (ctx.ik_precheck is None
                            or ctx.ik_precheck(
                                (xg, yg, zg + dz_floor, rxg, ryg, rzg))):
                        cum = np.array([0.0, 0.0, dz_floor], dtype=np.float64)
                        cum_norm = float(dz_floor)
                        applied = True
                        print(
                            f"[Servo] oneshot-2d: 目标丢失但桌面硬下界触发，"
                            f"纯 Z 安全抬升 {dz_floor * 1000:.1f}mm"
                        )
                    else:
                        print(
                            "[Servo][WARN] oneshot-2d: 目标丢失且纯 Z 抬升 "
                            "IK 不可达——不施加偏移"
                        )
                    result_offset = (0.0, 0.0, float(dz_floor))
                    result_applied = applied
                reason = Termination.TARGET_LOST
                return _make_result()

            vis0 = logger.save_annotated(
                it, color, m, cfg.ref_px, finger_gap_px=cfg.finger_gap_px
            )
            jw_raw = getattr(m.pick, "jaw_width_m", None)
            last_jaw_width_m = (
                float(jw_raw)
                if (
                    getattr(m.pick, "is_valid", False)
                    and jw_raw is not None
                    and math.isfinite(float(jw_raw))
                    and float(jw_raw) > 0.0
                )
                else None
            )
            conf_raw = getattr(m.pick, "conf", None)
            last_pick_conf = (
                float(conf_raw)
                if (conf_raw is not None and math.isfinite(float(conf_raw)))
                else None
            )

            if cfg.offset_source == "hand_eye":
                raw3 = filter_axes(m.xyz_base - target, cfg.adjust_axes)
            else:
                has_depth = (
                    m.pick.is_valid
                    and getattr(m.pick, "position", None) is not None
                    and float(m.pick.position[2]) > 0.0
                )
                raw3 = pixel_ref_offset(
                    m.pick.center_px,
                    cfg.ref_px,
                    float(m.pick.position[2]) if has_depth else None,
                    ctx.K,
                    T_cam2base[:3, :3],
                    known_z_m=float(target[2]),
                    T_cam2base=T_cam2base,
                    fallback_point_base=target,
                )
            raw_axes = raw3[:n_axes]
            raw_norm = float(np.linalg.norm(raw3))
            last_raw_norm = raw_norm
            dt_s = time.monotonic() - t_iter0

            # S6 live floor must be evaluated BEFORE any deadband gate —
            # a converged-looking error must not bypass the hard Z lift.
            # The measurement itself moved into _measure_plane2d (2026-11-22
            # --side S6 task book T3); the locals below are only read inside
            # the plane2d branch where the measure call assigns them.
            floor_z: Optional[float] = None
            dz_floor = 0.0
            # 2026-11-23 Phase-3B T2: iter-0 2-D section diagnostics (None
            # outside plane2d so the entries stay bit-identical).
            p2d_diag0: Optional[dict[str, Any]] = None

            if not plane2d and raw_norm < cfg.convergence_threshold_m:
                _rec(
                    it,
                    raw_axes,
                    np.zeros(result_n, dtype=np.float64),
                    dt_s,
                    m.source,
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                    xyz_base_m=m.xyz_base,
                    T_cam2base=m.T_cam2base,
                    plane2d_diag=p2d_diag0,
                )
                converged = True
                reason = Termination.CONVERGED
                print(
                    f"[Servo] oneshot: 已在死区 err={raw_norm * 1000:.1f}mm "
                    f"(< {cfg.convergence_threshold_m * 1000:.1f}mm)"
                )
                return _make_result()

            if plane2d:
                # S6 2D-plane correction: tool-x (approach) locked to 0, only
                # tool-y lateral + base-z vertical get corrected. dz is
                # capped by the z-channel limits; dz_floor is then max()'d
                # in WITHOUT the up-cap — the hard floor is never truncated.
                # The residual comes from _measure_plane2d (2026-11-22
                # --side S6 task book T3): pixel-anchored on the
                # finger_gap_px midline at full open so base-frame arm
                # tracking statics can no longer cancel the error.
                tool_x = R_g[:3, 0]
                dx_t = float(raw3[0] * float(tool_x[0]) + raw3[1] * float(tool_x[1]))
                p2d_diag0 = {}
                dy_raw, dz_reg, dz_eff, dz_floor, floor_z = _measure_plane2d(
                    m, depth, T_cam2base, zg, target, diag_out=p2d_diag0
                )
                p2d_diag0["dx_tool_x_m"] = float(dx_t)
                z_top_live = float(m.xyz_base[2])
                print(
                    f"[Servo] oneshot-2d: tool_x 锁定 {dx_t * 1000:+.1f}mm（不修） "
                    f"tool_y={dy_raw * 1000:+.1f}mm z_top={z_top_live * 1000:.1f}mm "
                    f"dz={dz_eff * 1000:+.1f}mm floor={dz_floor * 1000:.1f}mm"
                )
                if cfg.oneshot_align_move and not dry_run:
                    # ---- explicit pregrasp re-centring (2026-11-22 --side
                    # S6 task book T3): physically shift the pregrasp by the
                    # measured correction through ctx.move, re-shoot a
                    # confirmation frame, then top up any residual. A
                    # lateral error above oneshot_limit_m moves HALF first
                    # — every single move stays <= oneshot_limit_m and the
                    # total stays inside cumulative_limit_m.
                    _show_annotated(vis0, "SERVO: ALIGN")
                    # 2026-11-23 Phase-4 T4: the deterministic geometric
                    # land advance — a pure scalar merged into the executed
                    # move targets ONLY. cum/result.offset keep a strictly
                    # zero tool_x projection (grasp6d anti-pullout lock);
                    # the S6 cloud dx_tool_x is never read.
                    adv_vec = (
                        float(advance_tool_x_m) * R_g[:3, 0]
                        if abs(float(advance_tool_x_m)) > 1e-9
                        else np.zeros(3, dtype=np.float64)
                    )
                    split_pending = bool(abs(dy_raw) > cfg.oneshot_limit_m)
                    dy_1 = (
                        float(
                            np.clip(
                                0.5 * dy_raw,
                                -cfg.oneshot_limit_m,
                                cfg.oneshot_limit_m,
                            )
                        )
                        if split_pending
                        else float(dy_raw)
                    )
                    step_1 = np.array(
                        [
                            dy_1 * float(u_lat[0]),
                            dy_1 * float(u_lat[1]),
                            float(dz_eff),
                        ],
                        dtype=np.float64,
                    )
                    if (
                        float(np.linalg.norm(step_1))
                        < cfg.convergence_threshold_m
                        and float(np.linalg.norm(adv_vec)) <= 1e-4
                    ):
                        _show_annotated(vis0, "SERVO: CENTERED")
                        _rec(
                            it,
                            raw_axes,
                            np.zeros(3, dtype=np.float64),
                            dt_s,
                            m.source,
                            status="ok",
                            center_px=m.pick.center_px,
                            predicted_px=m.predicted_px,
                            xyz_base_m=m.xyz_base,
                            T_cam2base=m.T_cam2base,
                            plane2d_diag=p2d_diag0,
                        )
                        converged = True
                        reason = Termination.CONVERGED
                        print("[Servo] oneshot-2d: 对正修正量处于死区——已居中")
                        return _make_result()
                    if ctx.ik_precheck is not None and not ctx.ik_precheck(
                        (
                            xg + float(step_1[0]),
                            yg + float(step_1[1]),
                            zg + float(step_1[2]),
                            rxg,
                            ryg,
                            rzg,
                        )
                    ):
                        # Same fallback ladder as the classic path: half
                        # lateral (Z never halved) -> pure-Z floor lift ->
                        # ik_failed.
                        step_half = np.array(
                            [
                                0.5 * float(step_1[0]),
                                0.5 * float(step_1[1]),
                                float(step_1[2]),
                            ],
                            dtype=np.float64,
                        )
                        if (
                            float(np.linalg.norm(step_half))
                            >= cfg.convergence_threshold_m
                            and ctx.ik_precheck(
                                (
                                    xg + float(step_half[0]),
                                    yg + float(step_half[1]),
                                    zg + float(step_half[2]),
                                    rxg,
                                    ryg,
                                    rzg,
                                )
                            )
                        ):
                            print(
                                "[Servo] oneshot-2d: 对正全量 IK 不可达，"
                                "横向折半（Z 不折半）"
                            )
                            step_1 = step_half
                            split_pending = True
                        elif dz_floor > 0.0 and ctx.ik_precheck(
                            (xg, yg, zg + dz_floor, rxg, ryg, rzg)
                        ):
                            print(
                                "[Servo] oneshot-2d: 对正横向不可达，"
                                "退化为纯 Z 安全抬升"
                            )
                            step_1 = np.array(
                                [0.0, 0.0, dz_floor], dtype=np.float64
                            )
                            split_pending = True
                        else:
                            print(
                                "[Servo][WARN] oneshot-2d 对正修正点 IK 不可达，"
                                "回退原 grasp6d"
                            )
                            _rec(
                                it,
                                raw_axes,
                                np.zeros(3, dtype=np.float64),
                                dt_s,
                                m.source,
                                note="ik_failed",
                                status="ok",
                                center_px=m.pick.center_px,
                                predicted_px=m.predicted_px,
                                xyz_base_m=m.xyz_base,
                                T_cam2base=m.T_cam2base,
                                plane2d_diag=p2d_diag0,
                            )
                            result_offset = (0.0, 0.0, float(dz_floor))
                            result_applied = False
                            reason = Termination.IK_FAILED
                            return _make_result()
                    dur_1 = min(max(float(cfg.move_duration_s), 0.20), 1.0)
                    # Phase-4 T4: split runs move centre-first at the
                    # landing backoff (the far clearance keeps the tilted
                    # body off the front edge); the advance only merges on
                    # the centred second step. Non-split folds it into the
                    # single step immediately.
                    adv_1 = np.zeros(3, dtype=np.float64) if split_pending \
                        else adv_vec
                    if not ctx.move(
                        (
                            xp + float(step_1[0]) + float(adv_1[0]),
                            yp + float(step_1[1]) + float(adv_1[1]),
                            zp + float(step_1[2]) + float(adv_1[2]),
                            rxp,
                            ryp,
                            rzp,
                        ),
                        dur_1,
                    ):
                        # Pregrasp refused the shift (side clearance / arm
                        # state) while the corrected grasp point stays
                        # reachable: the arm keeps its pose and the whole
                        # offset is handed to S7 exactly like the zero-move
                        # oneshot contract — pre_moved stays False.
                        cum = step_1.copy()
                        cum_norm = float(np.linalg.norm(step_1))
                        converged = True
                        reason = Termination.CONVERGED
                        _rec(
                            it,
                            raw_axes,
                            step_1,
                            dt_s,
                            m.source,
                            note="pregrasp_move_refused",
                            status="ok",
                            center_px=m.pick.center_px,
                            predicted_px=m.predicted_px,
                            xyz_base_m=m.xyz_base,
                            T_cam2base=m.T_cam2base,
                            plane2d_diag=p2d_diag0,
                        )
                        print(
                            "[Servo][WARN] oneshot-2d: pregrasp 对正移动被拒——"
                            "偏移转交 S7 终点修正"
                        )
                        return _make_result()
                    ctx.wait_motion(dur_1)
                    _skip_confirm_1 = (
                        cfg.oneshot_confirm_mode == "split_only"
                        and not split_pending
                    )
                    dwell1 = (
                        None
                        if _skip_confirm_1
                        else _dwell_oneshot(cfg.oneshot_settle_s)
                    )
                    cum = step_1.copy()
                    cum_norm = float(np.linalg.norm(step_1))
                    pre_moved = True
                    land_adv_done = bool(
                        float(np.linalg.norm(adv_1)) > 1e-9)
                    if not ctx.feedback_ok():
                        _rec(
                            it,
                            raw_axes,
                            step_1,
                            dt_s,
                            m.source,
                            note="feedback_lost",
                            status="ok",
                            center_px=m.pick.center_px,
                            predicted_px=m.predicted_px,
                            xyz_base_m=m.xyz_base,
                            T_cam2base=m.T_cam2base,
                            plane2d_diag=p2d_diag0,
                        )
                        reason = Termination.FEEDBACK_LOST
                        return _make_result()
                    _rec(
                        it,
                        raw_axes,
                        step_1,
                        dt_s,
                        m.source,
                        note="pregrasp_align",
                        status="ok",
                        center_px=m.pick.center_px,
                        predicted_px=m.predicted_px,
                        xyz_base_m=m.xyz_base,
                        T_cam2base=m.T_cam2base,
                        plane2d_diag=p2d_diag0,
                    )
                    print(
                        "[Servo] oneshot-2d: pregrasp 对正移动 "
                        f"{np.round(step_1 * 1000, 1).tolist()}mm"
                        + ("（半步，待确认帧）" if split_pending else "")
                    )
                    if _skip_confirm_1:
                        _show_annotated(vis0, "SERVO: CENTERED")
                        converged = True
                        reason = Termination.CONVERGED
                        return _make_result()
                    # ---- iter_1: confirmation frame — the operator sees the
                    # re-centred jaw and the residual is re-measured from a
                    # fresh frame, never extrapolated.
                    iterations_done = 2
                    t_c1 = time.monotonic()
                    color2, depth2, f1_meta = _grab_fresh_frame(
                        cfg.oneshot_drain_frames)
                    if color2 is None or depth2 is None:
                        _rec(
                            1,
                            None,
                            None,
                            time.monotonic() - t_c1,
                            None,
                            note="frame_failed",
                            status="frame_failed",
                        )
                        converged = True
                        reason = Termination.CONVERGED
                        print(
                            "[Servo][WARN] oneshot-2d: 确认帧取帧失败——"
                            "保留已对正位移进入 S7"
                        )
                        return _make_result()
                    logger.save_frame(1, color2, depth2)
                    T_cb2 = np.asarray(ctx.cam_to_base(), dtype=np.float64)
                    # 2026-11-22-06 T1: the block's top Z does NOT rise with
                    # the arm's executed cum[2] — re-anchor XY only and keep
                    # the original top-surface Z estimate, otherwise the
                    # confirm frame re-reports the first frame's dz and the
                    # same Z correction is applied twice.
                    target_cur = np.array(
                        [float(target[0]) + float(cum[0]),
                         float(target[1]) + float(cum[1]),
                         float(target[2])],
                        dtype=np.float64)
                    diag2: dict[str, Any] = {}
                    m2 = measure_object_base(
                        color2,
                        depth2,
                        detect=ctx.detect,
                        K=ctx.K,
                        T_cam2base=T_cb2,
                        class_name=ctx.class_name,
                        target_top_xyz=target_cur,
                        max_reassoc_px=cfg.max_reassoc_px,
                        depth_quantile=ctx.depth_quantile,
                        sources=ctx.allowed_sources,
                        any_class=True,
                        diag_out=diag2,
                        erode_px=ctx.mask_erode_px,
                        top_band_m=ctx.top_band_m,
                        min_cloud_points=ctx.min_cloud_points,
                    )
                    dt2 = time.monotonic() - t_c1
                    if m2 is None:
                        m2 = _depth_fallback_measure(depth2, T_cb2, target_cur)
                    if m2 is None:
                        # Confirm frame lost the association — keep the
                        # executed displacement (never give it back) and
                        # go straight into the push-in leg.
                        vis2 = logger.save_annotated(
                            1,
                            color2,
                            None,
                            cfg.ref_px,
                            grasps=diag2.get("grasps"),
                            predicted_px=diag2.get("predicted_px"),
                            finger_gap_px=cfg.finger_gap_px,
                        )
                        _show_annotated(vis2, "SERVO: CONFIRM")
                        _rec(
                            1,
                            None,
                            None,
                            dt2,
                            None,
                            note="target_lost_confirm",
                            status="target_lost",
                            predicted_px=diag2.get("predicted_px"),
                            detections=diag2.get("detections", []),
                        )
                        converged = True
                        reason = Termination.CONVERGED
                        return _make_result()
                    vis2 = logger.save_annotated(
                        1,
                        color2,
                        m2,
                        cfg.ref_px,
                        finger_gap_px=cfg.finger_gap_px,
                    )
                    zg_cur = zg + float(cum[2])
                    p2d_diag1: dict[str, Any] = {}
                    (
                        dy_rem,
                        dz_reg2,
                        dz_eff2,
                        dz_floor2,
                        floor_z2,
                    ) = _measure_plane2d(m2, depth2, T_cb2, zg_cur, target_cur,
                                         diag_out=p2d_diag1)
                    # 2026-11-23 Phase-3B T2: the uncorrected tool-x residual
                    # of the confirm frame — same projection as iter-0's
                    # dx_t so the double-frame consistency gate can compare
                    # two independent reads of the same static offset.
                    raw3_c = filter_axes(
                        m2.xyz_base - target_cur, cfg.adjust_axes)
                    p2d_diag1["dx_tool_x_m"] = float(
                        raw3_c[0] * float(tool_x[0])
                        + raw3_c[1] * float(tool_x[1]))
                    res2 = float(math.hypot(dy_rem, dz_eff2))
                    resid_arr = np.array(
                        [0.0, dy_rem, dz_eff2], dtype=np.float64
                    )
                    # 2026-11-22-06 T4: a confirm frame after a FULL first
                    # step (split_pending False) gets the wider
                    # oneshot_confirm_threshold_m deadband — mask noise must
                    # not trigger a blind second punch. A halved first step
                    # still owes the residual top-up, so it keeps the tight
                    # convergence_threshold_m.
                    confirm_thr = (
                        float(cfg.oneshot_confirm_threshold_m)
                        if not split_pending
                        else float(cfg.convergence_threshold_m)
                    )
                    if (
                        not split_pending
                        and res2 < confirm_thr
                    ):
                        _show_annotated(vis2, "SERVO: CENTERED")
                        _rec(
                            1,
                            resid_arr,
                            np.zeros(3, dtype=np.float64),
                            dt2,
                            m2.source,
                            status="ok",
                            center_px=m2.pick.center_px,
                            predicted_px=m2.predicted_px,
                            xyz_base_m=m2.xyz_base,
                            T_cam2base=m2.T_cam2base,
                            plane2d_diag=p2d_diag1,
                        )
                        converged = True
                        reason = Termination.CONVERGED
                        print(
                            "[Servo] oneshot-2d: 确认帧残余 "
                            f"{res2 * 1000:.1f}mm < 死区——已居中"
                        )
                        return _make_result()
                    _show_annotated(vis2, "SERVO: CONFIRM")
                    # ---- step 2: top up the measured residual inside the
                    # remaining cumulative budget (single move still capped
                    # by oneshot_limit_m; the floor lift stays uncapped).
                    dy_2 = float(
                        np.clip(
                            dy_rem,
                            -cfg.oneshot_limit_m,
                            cfg.oneshot_limit_m,
                        )
                    )
                    remain = max(
                        0.0, float(cfg.cumulative_limit_m) - cum_norm
                    )
                    v2 = np.array([dy_2, dz_reg2], dtype=np.float64)
                    n2 = float(np.linalg.norm(v2))
                    if remain <= 0.0:
                        v2 = np.zeros(2, dtype=np.float64)
                    elif n2 > remain:
                        v2 = v2 * (remain / n2)
                    dz_2 = (
                        max(float(v2[1]), float(floor_z2) - zg_cur)
                        if floor_z2 is not None
                        else float(v2[1])
                    )
                    step_2 = np.array(
                        [
                            float(v2[0]) * float(u_lat[0]),
                            float(v2[0]) * float(u_lat[1]),
                            dz_2,
                        ],
                        dtype=np.float64,
                    )
                    # Phase-4 T4: whatever advance the first step did not
                    # take (split runs) rides this centred second step; a
                    # deadband residual still owes the pure advance move.
                    adv_rem = (
                        np.zeros(3, dtype=np.float64)
                        if land_adv_done
                        else adv_vec
                    )
                    if (
                        float(np.linalg.norm(step_2))
                        < confirm_thr
                        and float(np.linalg.norm(adv_rem)) <= 1e-4
                    ):
                        _rec(
                            1,
                            resid_arr,
                            np.zeros(3, dtype=np.float64),
                            dt2,
                            m2.source,
                            note="resid_deadband",
                            status="ok",
                            center_px=m2.pick.center_px,
                            predicted_px=m2.predicted_px,
                            xyz_base_m=m2.xyz_base,
                            T_cam2base=m2.T_cam2base,
                            plane2d_diag=p2d_diag1,
                        )
                        converged = True
                        reason = Termination.CONVERGED
                        return _make_result()
                    cand6d_2 = (
                        xg + float(cum[0]) + float(step_2[0]),
                        yg + float(cum[1]) + float(step_2[1]),
                        zg + float(cum[2]) + float(step_2[2]),
                        rxg,
                        ryg,
                        rzg,
                    )
                    if (
                        ctx.ik_precheck is not None
                        and not ctx.ik_precheck(cand6d_2)
                    ):
                        _rec(
                            1,
                            resid_arr,
                            np.zeros(3, dtype=np.float64),
                            dt2,
                            m2.source,
                            note="resid_ik_failed",
                            status="ok",
                            center_px=m2.pick.center_px,
                            predicted_px=m2.predicted_px,
                            xyz_base_m=m2.xyz_base,
                            T_cam2base=m2.T_cam2base,
                            plane2d_diag=p2d_diag1,
                        )
                        print(
                            "[Servo][WARN] oneshot-2d: 残余补齐 IK 不可达——"
                            "保留已对正位移"
                        )
                        converged = True
                        reason = Termination.CONVERGED
                        return _make_result()
                    # 20261124-04 T4 (R1 fix): the step-2 target ALWAYS
                    # carries the full adv_vec — step_1 already landed it
                    # on the non-split path, and on split runs step_2 is
                    # the leg that lands it. adv_rem stays only for the
                    # deadband gate above and the land_adv_done update
                    # below; sending +adv_rem=0 here made the arm reverse
                    # back to pre6d_land (physical rollback bug).
                    if not ctx.move(
                        (
                            xp + float(cum[0]) + float(step_2[0])
                            + float(adv_vec[0]),
                            yp + float(cum[1]) + float(step_2[1])
                            + float(adv_vec[1]),
                            zp + float(cum[2]) + float(step_2[2])
                            + float(adv_vec[2]),
                            rxp,
                            ryp,
                            rzp,
                        ),
                        dur_1,
                    ):
                        _rec(
                            1,
                            resid_arr,
                            np.zeros(3, dtype=np.float64),
                            dt2,
                            m2.source,
                            note="resid_move_refused",
                            status="ok",
                            center_px=m2.pick.center_px,
                            predicted_px=m2.predicted_px,
                            xyz_base_m=m2.xyz_base,
                            T_cam2base=m2.T_cam2base,
                            plane2d_diag=p2d_diag1,
                        )
                        print(
                            "[Servo][WARN] oneshot-2d: 残余补齐移动被拒——"
                            "保留已对正位移"
                        )
                        converged = True
                        reason = Termination.CONVERGED
                        return _make_result()
                    ctx.wait_motion(dur_1)
                    _skip_final_confirm = (
                        cfg.oneshot_confirm_mode == "split_only"
                    )
                    dwell2 = (
                        None
                        if _skip_final_confirm
                        else _dwell_oneshot(cfg.oneshot_settle_s)
                    )
                    cum = cum + step_2
                    cum_norm = float(np.linalg.norm(cum))
                    land_adv_done = land_adv_done or bool(
                        float(np.linalg.norm(adv_rem)) > 1e-9)
                    if not ctx.feedback_ok():
                        _rec(
                            1,
                            resid_arr,
                            step_2,
                            dt2,
                            m2.source,
                            note="feedback_lost",
                            status="ok",
                            center_px=m2.pick.center_px,
                            predicted_px=m2.predicted_px,
                            xyz_base_m=m2.xyz_base,
                            T_cam2base=m2.T_cam2base,
                            plane2d_diag=p2d_diag1,
                        )
                        reason = Termination.FEEDBACK_LOST
                        return _make_result()
                    _rec(
                        1,
                        resid_arr,
                        step_2,
                        dt2,
                        m2.source,
                        note="pregrasp_align_resid",
                        status="ok",
                        center_px=m2.pick.center_px,
                        predicted_px=m2.predicted_px,
                        xyz_base_m=m2.xyz_base,
                        T_cam2base=m2.T_cam2base,
                        plane2d_diag=p2d_diag1,
                    )
                    print(
                        "[Servo] oneshot-2d: 残余补齐移动 "
                        f"{np.round(step_2 * 1000, 1).tolist()}mm"
                    )
                    if _skip_final_confirm:
                        converged = True
                        reason = Termination.CONVERGED
                        return _make_result()
                    # ---- iter_2: final confirmation frame after the
                    # top-up — logged + previewed, residual recorded.
                    iterations_done = 3
                    t_c2 = time.monotonic()
                    color3, depth3, f2_meta = _grab_fresh_frame(
                        cfg.oneshot_drain_frames)
                    if color3 is not None and depth3 is not None:
                        logger.save_frame(2, color3, depth3)
                        T_cb3 = np.asarray(ctx.cam_to_base(), dtype=np.float64)
                        diag3: dict[str, Any] = {}
                        # 2026-11-22-06 T1: same XY-only re-anchor as iter_1 —
                        # keep the original top Z, never target + cum[2].
                        target_cur2 = np.array(
                            [float(target[0]) + float(cum[0]),
                             float(target[1]) + float(cum[1]),
                             float(target[2])],
                            dtype=np.float64)
                        m3 = measure_object_base(
                            color3,
                            depth3,
                            detect=ctx.detect,
                            K=ctx.K,
                            T_cam2base=T_cb3,
                            class_name=ctx.class_name,
                            target_top_xyz=target_cur2,
                            max_reassoc_px=cfg.max_reassoc_px,
                            depth_quantile=ctx.depth_quantile,
                            sources=ctx.allowed_sources,
                            any_class=True,
                            diag_out=diag3,
                            erode_px=ctx.mask_erode_px,
                            top_band_m=ctx.top_band_m,
                            min_cloud_points=ctx.min_cloud_points,
                        )
                        dt3 = time.monotonic() - t_c2
                        if m3 is not None:
                            vis3 = logger.save_annotated(
                                2,
                                color3,
                                m3,
                                cfg.ref_px,
                                finger_gap_px=cfg.finger_gap_px,
                            )
                            _show_annotated(vis3, "SERVO: CENTERED")
                            p2d_diag2: dict[str, Any] = {}
                            dy3, _dzr3, dz_e3, _dzf3, _fz3 = _measure_plane2d(
                                m3,
                                depth3,
                                T_cb3,
                                zg + float(cum[2]),
                                target_cur2,
                                diag_out=p2d_diag2,
                            )
                            raw3_f = filter_axes(
                                m3.xyz_base - target_cur2, cfg.adjust_axes)
                            p2d_diag2["dx_tool_x_m"] = float(
                                raw3_f[0] * float(tool_x[0])
                                + raw3_f[1] * float(tool_x[1]))
                            res3 = float(math.hypot(dy3, dz_e3))
                            _rec(
                                2,
                                np.array([0.0, dy3, dz_e3],
                                         dtype=np.float64),
                                np.zeros(3, dtype=np.float64),
                                dt3,
                                m3.source,
                                note=f"final_resid {res3 * 1000:.1f}mm",
                                status="ok",
                                center_px=m3.pick.center_px,
                                predicted_px=m3.predicted_px,
                                xyz_base_m=m3.xyz_base,
                                T_cam2base=m3.T_cam2base,
                                plane2d_diag=p2d_diag2,
                            )
                            print(
                                "[Servo] oneshot-2d: 终帧残余 "
                                f"{res3 * 1000:.1f}mm"
                            )
                        else:
                            vis3 = logger.save_annotated(
                                2,
                                color3,
                                None,
                                cfg.ref_px,
                                grasps=diag3.get("grasps"),
                                predicted_px=diag3.get("predicted_px"),
                                finger_gap_px=cfg.finger_gap_px,
                            )
                            _show_annotated(vis3, "SERVO: CONFIRM")
                            _rec(
                                2,
                                None,
                                None,
                                dt3,
                                None,
                                note="target_lost_final",
                                status="target_lost",
                                predicted_px=diag3.get("predicted_px"),
                                detections=diag3.get("detections", []),
                            )
                    converged = True
                    reason = Termination.CONVERGED
                    return _make_result()
                dy_t = dy_raw
                if cfg.oneshot_limit_m > 0:
                    dy_t = float(
                        np.clip(dy_t, -cfg.oneshot_limit_m, cfg.oneshot_limit_m)
                    )
                step = np.array(
                    [dy_t * float(u_lat[0]), dy_t * float(u_lat[1]), dz_eff],
                    dtype=np.float64,
                )
                # Plane deadband: judged on the PLANE components (lateral +
                # z/floor), not raw3 — a z-only correction must not be
                # swallowed by an xy-aligned raw error.
                if float(np.linalg.norm(step)) < cfg.convergence_threshold_m:
                    _rec(
                        it,
                        raw_axes,
                        np.zeros(3, dtype=np.float64),
                        dt_s,
                        m.source,
                        status="ok",
                        center_px=m.pick.center_px,
                        predicted_px=m.predicted_px,
                        xyz_base_m=m.xyz_base,
                        T_cam2base=m.T_cam2base,
                        plane2d_diag=p2d_diag0,
                    )
                    converged = True
                    reason = Termination.CONVERGED
                    print("[Servo] oneshot-2d: 平面修正量处于死区——已收敛")
                    return _make_result()
            else:
                step = clamp_norm(raw3, cfg.oneshot_limit_m)

            if dry_run:
                step_log = step if plane2d else step[:n_axes]
                _rec(
                    it,
                    raw_axes,
                    step_log,
                    dt_s,
                    m.source,
                    note="dry_run",
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                    xyz_base_m=m.xyz_base,
                    T_cam2base=m.T_cam2base,
                    plane2d_diag=p2d_diag0,
                )
                print(
                    f"[Servo][dry-run] oneshot: raw={np.round(raw_axes * 1000, 1).tolist()}mm "
                    f"step={np.round(step_log * 1000, 1).tolist()}mm ({m.source})"
                )
                reason = Termination.DRY_RUN
                return _make_result()

            if ctx.ik_precheck is not None:
                cand6d = (
                    xg + float(step[0]),
                    yg + float(step[1]),
                    zg + float(step[2]),
                    rxg,
                    ryg,
                    rzg,
                )
                if not ctx.ik_precheck(cand6d):
                    if plane2d:
                        # Fallback ladder: (a) half lateral with the FULL
                        # max(dz, dz_floor) — the floor is never halved;
                        # (b) pure-Z (0, 0, dz_floor); (c) fail.
                        step_half = np.array(
                            [0.5 * float(step[0]), 0.5 * float(step[1]),
                             float(step[2])],
                            dtype=np.float64,
                        )
                        cand6d_h = (
                            xg + float(step_half[0]),
                            yg + float(step_half[1]),
                            zg + float(step_half[2]),
                            rxg,
                            ryg,
                            rzg,
                        )
                        if (
                            float(np.linalg.norm(step_half))
                            >= cfg.convergence_threshold_m
                            and ctx.ik_precheck(cand6d_h)
                        ):
                            print(
                                "[Servo] oneshot-2d: 全量修正 IK 不可达，"
                                "横向折半（Z 不折半）"
                            )
                            step = step_half
                        elif dz_floor > 0.0 and ctx.ik_precheck(
                            (xg, yg, zg + dz_floor, rxg, ryg, rzg)
                        ):
                            print(
                                "[Servo] oneshot-2d: 横向修正不可达，"
                                "退化为纯 Z 安全抬升"
                            )
                            step = np.array(
                                [0.0, 0.0, dz_floor], dtype=np.float64
                            )
                        else:
                            print(
                                "[Servo][WARN] oneshot-2d 修正点 IK 不可达，回退原 grasp6d"
                            )
                            _rec(
                                it,
                                raw_axes,
                                np.zeros(3, dtype=np.float64),
                                dt_s,
                                m.source,
                                note="ik_failed",
                                status="ok",
                                center_px=m.pick.center_px,
                                predicted_px=m.predicted_px,
                                xyz_base_m=m.xyz_base,
                                T_cam2base=m.T_cam2base,
                                plane2d_diag=p2d_diag0,
                            )
                            result_offset = (0.0, 0.0, float(dz_floor))
                            result_applied = False
                            reason = Termination.IK_FAILED
                            return _make_result()
                    else:
                        half = 0.5 * step
                        cand6d_h = (
                            xg + float(half[0]),
                            yg + float(half[1]),
                            zg + float(half[2]),
                            rxg,
                            ryg,
                            rzg,
                        )
                        if (
                            float(np.linalg.norm(half)) >= cfg.convergence_threshold_m
                            and ctx.ik_precheck(cand6d_h)
                        ):
                            print("[Servo] oneshot: 全量修正 IK 不可达，采用折半修正")
                            step = half
                        else:
                            print(
                                "[Servo][WARN] oneshot 修正点 IK 不可达，回退原 grasp6d"
                            )
                            _rec(
                                it,
                                raw_axes,
                                np.zeros(n_axes, dtype=np.float64),
                                dt_s,
                                m.source,
                                note="ik_failed",
                                status="ok",
                                center_px=m.pick.center_px,
                                predicted_px=m.predicted_px,
                                xyz_base_m=m.xyz_base,
                                T_cam2base=m.T_cam2base,
                                plane2d_diag=p2d_diag0,
                            )
                            reason = Termination.IK_FAILED
                            return _make_result()

            cum = step.copy()
            cum_norm = float(np.linalg.norm(step))
            converged = True
            reason = Termination.CONVERGED
            step_log = step if plane2d else step[:n_axes]
            _rec(
                it,
                raw_axes,
                step_log,
                dt_s,
                m.source,
                status="ok",
                center_px=m.pick.center_px,
                predicted_px=m.predicted_px,
                xyz_base_m=m.xyz_base,
                T_cam2base=m.T_cam2base,
                plane2d_diag=p2d_diag0,
            )
            print(
                f"[Servo] oneshot: raw={np.round(raw_axes * 1000, 1).tolist()}mm "
                f"修正={np.round(step_log * 1000, 1).tolist()}mm ({m.source})"
            )
            return _make_result()

        for it in range(cfg.max_iterations):
            t_iter0 = time.monotonic()
            iterations_done = it + 1

            color, depth = ctx.get_frame()
            if color is None or depth is None:
                last_jaw_width_m = None
                last_pick_conf = None
                fail_count += 1
                logger.record_iter(
                    it,
                    None,
                    None,
                    time.monotonic() - t_iter0,
                    None,
                    note="frame_failed",
                    status="frame_failed",
                )
                print(
                    f"[Servo][WARN] iter {it}: 相机取帧失败 ({fail_count}/{cfg.max_frame_failures})"
                )
                if fail_count >= cfg.max_frame_failures:
                    reason = Termination.FRAME_FAILED
                    break
                continue

            fail_count = 0
            logger.save_frame(it, color, depth)

            T_cam2base = np.asarray(ctx.cam_to_base(), dtype=np.float64)
            diag: dict[str, Any] = {}
            m = measure_object_base(
                color,
                depth,
                detect=ctx.detect,
                K=ctx.K,
                T_cam2base=T_cam2base,
                class_name=ctx.class_name,
                target_top_xyz=target,
                max_reassoc_px=cfg.max_reassoc_px,
                depth_quantile=ctx.depth_quantile,
                sources=ctx.allowed_sources,
                any_class=True,
                diag_out=diag,
                erode_px=ctx.mask_erode_px,
                top_band_m=ctx.top_band_m,
                min_cloud_points=ctx.min_cloud_points,
            )
            if m is None:
                last_jaw_width_m = None
                last_pick_conf = None
                logger.save_annotated(
                    it,
                    color,
                    None,
                    cfg.ref_px,
                    grasps=diag.get("grasps"),
                    predicted_px=diag.get("predicted_px"),
                )
                logger.record_iter(
                    it,
                    None,
                    None,
                    time.monotonic() - t_iter0,
                    None,
                    note="target_lost",
                    status="target_lost",
                    predicted_px=diag.get("predicted_px"),
                    detections=diag.get("detections", []),
                )
                print(f"[Servo][WARN] iter {it}: 目标丢失，终止伺服")
                reason = Termination.TARGET_LOST
                break

            logger.save_annotated(it, color, m, cfg.ref_px)
            jw_raw = getattr(m.pick, "jaw_width_m", None)
            last_jaw_width_m = (
                float(jw_raw)
                if (
                    getattr(m.pick, "is_valid", False)
                    and jw_raw is not None
                    and math.isfinite(float(jw_raw))
                    and float(jw_raw) > 0.0
                )
                else None
            )
            conf_raw = getattr(m.pick, "conf", None)
            last_pick_conf = (
                float(conf_raw)
                if (conf_raw is not None and math.isfinite(float(conf_raw)))
                else None
            )

            if cfg.offset_source == "hand_eye":
                raw3 = filter_axes(m.xyz_base - target, cfg.adjust_axes)
            else:
                has_depth = (
                    m.pick.is_valid
                    and getattr(m.pick, "position", None) is not None
                    and float(m.pick.position[2]) > 0.0
                )
                raw3 = pixel_ref_offset(
                    m.pick.center_px,
                    cfg.ref_px,
                    float(m.pick.position[2]) if has_depth else None,
                    ctx.K,
                    T_cam2base[:3, :3],
                    known_z_m=float(target[2]),
                    T_cam2base=T_cam2base,
                    fallback_point_base=target,
                )
            raw_axes = raw3[:n_axes]
            raw_norm = float(np.linalg.norm(raw3))
            last_raw_norm = raw_norm

            if raw_norm < cfg.convergence_threshold_m:
                logger.record_iter(
                    it,
                    raw_axes,
                    np.zeros(n_axes, dtype=np.float64),
                    time.monotonic() - t_iter0,
                    m.source,
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                    xyz_base_m=m.xyz_base,
                    T_cam2base=m.T_cam2base,
                )
                converged = True
                reason = Termination.CONVERGED
                print(
                    f"[Servo] iter {it}: 已收敛 err={raw_norm * 1000:.1f}mm "
                    f"(< {cfg.convergence_threshold_m * 1000:.1f}mm)"
                )
                break

            step = clamp_norm(raw3, cfg.per_step_limit_m)
            hit_cum_limit = False
            if cumulative_exceeded(
                float(np.linalg.norm(step)), cum_norm, cfg.cumulative_limit_m
            ):
                remain = max(0.0, float(cfg.cumulative_limit_m) - cum_norm)
                if remain < 1e-4:
                    logger.record_iter(
                        it,
                        raw_axes,
                        np.zeros(n_axes, dtype=np.float64),
                        time.monotonic() - t_iter0,
                        m.source,
                        note="cumulative_limit",
                        status="ok",
                        center_px=m.pick.center_px,
                        predicted_px=m.predicted_px,
                        xyz_base_m=m.xyz_base,
                        T_cam2base=m.T_cam2base,
                    )
                    reason = Termination.CUMULATIVE_LIMIT
                    print(
                        f"[Servo] iter {it}: 达到累积上限 {cfg.cumulative_limit_m * 1000:.1f}mm"
                    )
                    break
                step = clamp_norm(step, remain)
                hit_cum_limit = True

            if dry_run:
                logger.record_iter(
                    it,
                    raw_axes,
                    step[:n_axes],
                    time.monotonic() - t_iter0,
                    m.source,
                    note="dry_run",
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                    xyz_base_m=m.xyz_base,
                    T_cam2base=m.T_cam2base,
                )
                print(
                    f"[Servo][dry-run] iter {it}: raw={np.round(raw_axes * 1000, 1).tolist()}mm "
                    f"step={np.round(step[:n_axes] * 1000, 1).tolist()}mm ({m.source})"
                )
                reason = Termination.DRY_RUN
                break

            p_xyz = cmd_pre_xyz + cum + step
            pose_cmd = (
                float(p_xyz[0]),
                float(p_xyz[1]),
                float(p_xyz[2]),
                cmd_pre_rpy[0],
                cmd_pre_rpy[1],
                cmd_pre_rpy[2],
            )
            dur = min(max(float(cfg.move_duration_s), 0.3), 1.0)
            if not ctx.move(pose_cmd, dur):
                logger.record_iter(
                    it,
                    raw_axes,
                    np.zeros(n_axes, dtype=np.float64),
                    time.monotonic() - t_iter0,
                    m.source,
                    note="ik_failed",
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                    xyz_base_m=m.xyz_base,
                    T_cam2base=m.T_cam2base,
                )
                print(f"[Servo][WARN] iter {it}: 微调 IK 失败，终止伺服")
                reason = Termination.IK_FAILED
                break

            ctx.wait_motion(dur)
            if cfg.settle_time_s > 0.0:
                ctx.sleep(cfg.settle_time_s)
            ctx.estop_check()

            step_norm = float(np.linalg.norm(step))
            cum = cum + step
            cum_norm = min(float(cfg.cumulative_limit_m), cum_norm + step_norm)
            target = target + step

            if not ctx.feedback_ok():
                logger.record_iter(
                    it,
                    raw_axes,
                    step[:n_axes],
                    time.monotonic() - t_iter0,
                    m.source,
                    note="feedback_lost",
                    status="ok",
                    center_px=m.pick.center_px,
                    predicted_px=m.predicted_px,
                    xyz_base_m=m.xyz_base,
                    T_cam2base=m.T_cam2base,
                )
                print("[Servo][ERROR] 运动后反馈丢失，保持最后有效构型，终止伺服")
                reason = Termination.FEEDBACK_LOST
                break

            logger.record_iter(
                it,
                raw_axes,
                step[:n_axes],
                time.monotonic() - t_iter0,
                m.source,
                status="ok",
                center_px=m.pick.center_px,
                predicted_px=m.predicted_px,
                xyz_base_m=m.xyz_base,
                T_cam2base=m.T_cam2base,
            )
            print(
                f"[Servo] iter {it}: step={np.round(step[:n_axes] * 1000, 1).tolist()}mm "
                f"cum={cum_norm * 1000:.1f}mm ({m.source})"
            )
            if hit_cum_limit:
                reason = Termination.CUMULATIVE_LIMIT
                print(
                    f"[Servo] iter {it}: 达到累积上限 {cfg.cumulative_limit_m * 1000:.1f}mm"
                )
                break
        else:
            reason = Termination.MAX_ITERATIONS
            final_mm = (
                (last_raw_norm * 1000.0) if last_raw_norm is not None else float("nan")
            )
            print(f"[Servo][WARN] 未收敛 final={final_mm:.1f}mm")

        return _make_result()
    except BaseException:
        # EStopAbort (and any unexpected abort) still gets written to servo_log.json.
        reason = Termination.ESTOP
        raise
    finally:
        logger.write_summary(_make_result())


def depth_wrap_check(
    ctx: ServoContext,
    cfg: ServoConfig,
    *,
    grasp6d: tuple[float, ...],
    insertion_depth_m: float,
    z_lift_m: float = 0.0,
    object_top_xyz: Optional[Any] = None,
    color: Optional[np.ndarray] = None,
    depth: Optional[np.ndarray] = None,
    measure: Optional[FrameMeasure] = None,
    T_cam2base: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    """Run FK fingertip vs depth point-cloud wrap check at the current grasp pose."""
    if ctx.get_tcp_pose is None:
        return None
    T_tcp_raw = ctx.get_tcp_pose()
    if T_tcp_raw is None:
        return None
    T_tcp = np.asarray(T_tcp_raw, dtype=np.float64)

    if color is None or depth is None:
        color, depth = ctx.get_frame()
        if color is None or depth is None:
            return {"pass": False, "status": "no_frame", "conf": None}

    if T_cam2base is None:
        T_cam2base = np.asarray(ctx.cam_to_base(), dtype=np.float64)

    if measure is None:
        if object_top_xyz is not None:
            target_top = _require_finite("object_top_xyz", object_top_xyz).reshape(3)
        else:
            target_top = object_ref_from_grasp6d(
                grasp6d, insertion_depth_m, z_lift_m=z_lift_m
            )
        measure = measure_object_base(
            color,
            depth,
            detect=ctx.detect,
            K=ctx.K,
            T_cam2base=T_cam2base,
            class_name=ctx.class_name,
            target_top_xyz=target_top,
            max_reassoc_px=cfg.max_reassoc_px,
            depth_quantile=ctx.depth_quantile,
            sources=ctx.allowed_sources,
            any_class=True,
            erode_px=ctx.mask_erode_px,
            top_band_m=ctx.top_band_m,
            min_cloud_points=ctx.min_cloud_points,
        )
        if measure is None:
            return {"pass": False, "status": "no_target", "conf": None}

    if not measure.pick.is_valid or getattr(measure.pick, "mask", None) is None:
        return {
            "pass": False,
            "status": "no_cloud",
            "conf": float(measure.pick.conf),
        }

    meas = measure_top_surface_base(
        depth,
        measure.pick.mask,
        ctx.K,
        T_cam2base,
        erode_px=ctx.mask_erode_px,
        band_m=ctx.top_band_m,
        min_points=ctx.min_cloud_points,
    )
    pts = mask_cloud_base(
        depth,
        measure.pick.mask,
        ctx.K,
        T_cam2base,
        erode_px=ctx.mask_erode_px,
        min_points=ctx.min_cloud_points,
    )
    if meas is None or pts is None:
        return {
            "pass": False,
            "status": "insufficient_cloud",
            "conf": float(measure.pick.conf),
        }

    T_cmd = pose6d_to_mat4(*grasp6d)
    geom = depth_wrap_check_geom(
        T_tcp,
        pts,
        meas["z_top"],
        fingertip_beyond_tcp_m=ctx.fingertip_beyond_tcp_m,
        finger_half_span_m=ctx.finger_half_span_m,
        table_z_m=ctx.table_z_m,
        fingertip_clearance_m=ctx.fingertip_clearance_m,
        tip_level_tol_m=cfg.tip_level_tol_m,
        min_overlap_m=cfg.min_overlap_m,
        wrap_margin_m=cfg.wrap_margin_m,
        z_track_tol_m=cfg.z_track_tol_m,
        T_cmd=T_cmd,
    )
    return {
        **geom,
        "conf": float(measure.pick.conf),
        "status": "ok",
    }


def wrap_check(
    ctx: ServoContext,
    cfg: ServoConfig,
    *,
    grasp6d: tuple[float, ...],
    insertion_depth_m: float,
    logger: ServoLogger,
    z_lift_m: float = 0.0,
    object_top_xyz: Optional[Any] = None,
    pixel_wrap_informative_only: bool = False,
) -> Optional[dict[str, Any]]:
    """Pre-close check at the grasp pose verifying object fits cleanly inside fingers."""
    use_depth = ctx.get_tcp_pose is not None
    use_pixel = cfg.finger_gap_px is not None
    if not use_depth and not use_pixel:
        print("[Servo] wrap check 跳过：get_tcp_pose 与 finger_gap_px 均未提供")
        return None

    color, depth = ctx.get_frame()
    if color is None or depth is None:
        return {
            "pass": False,
            "slack_px": None,
            "L_px": None,
            "conf": None,
            "status": "no_frame",
        }

    T_cam2base = np.asarray(ctx.cam_to_base(), dtype=np.float64)
    if object_top_xyz is not None:
        target_top = _require_finite("object_top_xyz", object_top_xyz).reshape(3)
    else:
        target_top = object_ref_from_grasp6d(grasp6d, insertion_depth_m, z_lift_m=z_lift_m)
    m = measure_object_base(
        color,
        depth,
        detect=ctx.detect,
        K=ctx.K,
        T_cam2base=T_cam2base,
        class_name=ctx.class_name,
        target_top_xyz=target_top,
        max_reassoc_px=cfg.max_reassoc_px,
        depth_quantile=ctx.depth_quantile,
        sources=ctx.allowed_sources,
        any_class=True,
        erode_px=ctx.mask_erode_px,
        top_band_m=ctx.top_band_m,
        min_cloud_points=ctx.min_cloud_points,
    )
    if m is None:
        return {
            "pass": False,
            "slack_px": None,
            "L_px": None,
            "conf": None,
            "status": "no_target",
        }

    pixel_geom = (
        wrap_check_geom(m.pick.short_edge_points, cfg.finger_gap_px, cfg.wrap_margin_px)
        if use_pixel
        else None
    )

    if use_depth:
        dres = depth_wrap_check(
            ctx,
            cfg,
            grasp6d=grasp6d,
            insertion_depth_m=insertion_depth_m,
            z_lift_m=z_lift_m,
            object_top_xyz=object_top_xyz,
            color=color,
            depth=depth,
            measure=m,
            T_cam2base=T_cam2base,
        )
        if dres is not None:
            if pixel_geom is not None:
                dres["pixel_wrap"] = pixel_geom
                if pixel_wrap_informative_only:
                    dres["pixel_wrap_informative_only"] = True
            return dres

    if pixel_geom is None:
        return None

    if pixel_wrap_informative_only:
        return {
            "pass": True,
            "pixel_wrap": pixel_geom,
            "pixel_wrap_informative_only": True,
            "conf": float(m.pick.conf),
            "status": "ok_pixel_informative",
        }

    return {
        **pixel_geom,
        "conf": float(m.pick.conf),
        "status": "ok",
    }
