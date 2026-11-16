"""Pure state machine, sizing, cap, and tilt helpers for grasp-retry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


FULL_OPEN_M = 0.09
MAX_RETRIES_LIMIT = 3
DEFAULT_CAP_M = 0.025


@dataclass(frozen=True)
class RetryConfig:
    """Validated retry configuration resolved against visual_servo config."""

    enabled: bool = False
    max_retries: int = 1
    jaw_margin_m: Optional[float] = None
    min_open_m: Optional[float] = None
    total_correction_cap_m: float = DEFAULT_CAP_M
    cap_source: str = "visual_servo.cumulative_limit_m"


@dataclass
class RetryState:
    """Explicit state machine state for grasp retry execution."""

    attempt: int = 1
    phase: str = "closed_low"
    trigger: Optional[str] = None
    closes: int = 0
    used_norm_m: float = 0.0
    confirmed: bool = False
    abort_reason: Optional[str] = None


def _opt_positive_float(val: Any, name: str, *, allow_zero: bool = False) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        print(f"[Retry][WARN] {name}={val!r} 无效，忽略并按未配置处理")
        return None
    if not math.isfinite(f) or (f < 0.0 if allow_zero else f <= 0.0):
        print(f"[Retry][WARN] {name}={val!r} 超出有效范围，忽略并按未配置处理")
        return None
    return f


def _servo_field(servo_cfg: Optional[Any], name: str, default: Any) -> Any:
    if servo_cfg is None:
        return default
    if isinstance(servo_cfg, dict):
        return servo_cfg.get(name, default)
    return getattr(servo_cfg, name, default)


def parse_retry_config(
    retry_cfg: Optional[dict[str, Any]],
    servo_cfg: Optional[Any],
) -> RetryConfig:
    """Parse ``grasp_pipeline.grasp.retry`` with ``visual_servo`` fallback/gating."""
    servo_enabled = bool(_servo_field(servo_cfg, "enabled", False))
    servo_cap = _opt_positive_float(
        _servo_field(servo_cfg, "cumulative_limit_m", DEFAULT_CAP_M),
        "visual_servo.cumulative_limit_m",
    )
    if servo_cap is None:
        servo_cap = DEFAULT_CAP_M

    if not retry_cfg:
        return RetryConfig(
            enabled=False,
            total_correction_cap_m=servo_cap,
            cap_source="visual_servo.cumulative_limit_m",
        )

    enabled = bool(retry_cfg.get("enabled", False))
    if enabled and not servo_enabled:
        print("[Retry][WARN] retry.enabled=true 但 visual_servo.enabled=false，强制关闭 retry")
        enabled = False

    raw_max = retry_cfg.get("max_retries", 1)
    try:
        max_retries = int(raw_max)
    except (TypeError, ValueError):
        print(f"[Retry][WARN] max_retries={raw_max!r} 无效，回退为 1")
        max_retries = 1
    if max_retries < 0 or max_retries > MAX_RETRIES_LIMIT:
        clamped = max(0, min(MAX_RETRIES_LIMIT, max_retries))
        print(f"[Retry][WARN] max_retries={max_retries} 超出 [0, {MAX_RETRIES_LIMIT}]，截断为 {clamped}")
        max_retries = clamped

    jaw_margin_m = _opt_positive_float(retry_cfg.get("jaw_margin_m"), "retry.jaw_margin_m", allow_zero=True)
    min_open_m = _opt_positive_float(retry_cfg.get("min_open_m"), "retry.min_open_m", allow_zero=False)
    cap_override = _opt_positive_float(
        retry_cfg.get("total_correction_cap_m"),
        "retry.total_correction_cap_m",
        allow_zero=False,
    )
    if cap_override is not None:
        cap = cap_override
        cap_source = "retry.total_correction_cap_m"
    else:
        cap = servo_cap
        cap_source = "visual_servo.cumulative_limit_m"

    return RetryConfig(
        enabled=enabled,
        max_retries=max_retries,
        jaw_margin_m=jaw_margin_m,
        min_open_m=min_open_m,
        total_correction_cap_m=cap,
        cap_source=cap_source,
    )


def plan_jaw_opening(
    measured_width_m: Optional[float],
    margin_m: Optional[float],
    min_open_m: Optional[float],
    max_open_m: float = FULL_OPEN_M,
) -> tuple[float, str, bool]:
    """Compute target jaw opening ``(opening_m, reason, wrap_informative)``.

    Falls back to full open ``max_open_m`` when jaw calibration bounds are unset
    or the measured object width is unavailable/non-positive. When narrowed below
    ``max_open_m``, ``wrap_informative`` is ``True`` so pixel wrap thresholds calibrated
    for full-open do not falsely reject a narrowed retry.
    """
    max_open = float(max_open_m)
    if margin_m is None or min_open_m is None:
        return max_open, "uncalibrated_full_open", False
    if not (math.isfinite(float(margin_m)) and math.isfinite(float(min_open_m)) and math.isfinite(max_open)):
        return max_open, "invalid_bounds_full_open", False
    if float(margin_m) < 0.0 or float(min_open_m) <= 0.0 or float(min_open_m) > max_open:
        return max_open, "invalid_bounds_full_open", False
    if measured_width_m is None:
        return max_open, "no_width_full_open", False
    width = float(measured_width_m)
    if not math.isfinite(width) or width <= 0.0:
        return max_open, "no_width_full_open", False

    raw = width + float(margin_m)
    opening = float(np.clip(raw, float(min_open_m), max_open))
    narrowed = opening < (max_open - 1e-9)
    reason = "narrowed" if narrowed else "clamped_full_open"
    return opening, reason, narrowed


def tilt_raise_m(half_span_m: float, tool_y_z: float) -> float:
    """Compute Z lift ``half_span * |tool_y_z|`` matching ``_execute_grasp`` tilt math."""
    span = float(half_span_m)
    yz = float(tool_y_z)
    if not (math.isfinite(span) and math.isfinite(yz)) or span <= 0.0:
        return 0.0
    return span * abs(yz)


def cap_retry_offset(
    offset: np.ndarray,
    used_norm: float,
    cap: float,
) -> tuple[np.ndarray, float, bool]:
    """Clamp ``offset`` norm to remaining cumulative retry budget ``cap - used_norm``."""
    vec = np.asarray(offset, dtype=np.float64).copy()
    used = max(0.0, float(used_norm))
    limit = max(0.0, float(cap))
    remain = max(0.0, limit - used)
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(vec), min(limit, used), False
    if norm <= remain + 1e-12:
        return vec, min(limit, used + norm), False
    if remain <= 1e-12:
        return np.zeros_like(vec), min(limit, used), True
    scaled = vec * (remain / norm)
    return scaled, limit, True


def next_action(state: RetryState, cfg: RetryConfig) -> str:
    """Pure state-machine transition deciding the next retry runner action."""
    if not cfg.enabled or state.abort_reason is not None:
        return "return_ready"

    phase = state.phase
    if phase == "closed_low":
        if state.trigger not in ("empty_grasp", "wrap_check_fail"):
            return "return_ready"
        if state.attempt > cfg.max_retries or state.closes >= (1 + cfg.max_retries):
            return "return_ready"
        return "retreat_keep_gripper"
    if phase == "at_pregrasp_unopened":
        return "open_full"
    if phase == "open_full":
        return "re_servo"
    if phase == "servoed":
        return "open_target_width"
    if phase == "jaw_set":
        return "wait_confirm"
    if phase == "awaiting_confirm":
        return "descend_and_close" if state.confirmed else "return_ready"
    return "return_ready"
