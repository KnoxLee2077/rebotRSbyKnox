#!/usr/bin/env python3
"""Verification 2: Offline continuous-observation analyzer & ±1.5 mm gate.

Pairs ``Log/obs/<stamp>_<class>_obs.json`` with the 500 Hz ``motion_trace.npz``,
interpolates ``q_meas(t)`` in ``CLOCK_MONOTONIC``, projects each frame's 3D
observation to the base frame via Pinocchio FK + EIH, sweeps ``delta_t`` in
[0, 250] ms to identify real physical camera latency ``delta_t*``, and reports
dynamic base-frame stability vs the ±1.5 mm gate + 500 Hz loop health.

    python scripts/analysis/continuous_obs_report.py --latest
    python scripts/analysis/continuous_obs_report.py Log/obs/xxx_obs.json --trace Log/trace/xxx_normal.npz
    python scripts/analysis/continuous_obs_report.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "reBotArm_control_py"))

from utils.camera_utils import compose_cam_to_base_transform  # noqa: E402
from utils.motion_trace import load_trace  # noqa: E402

_POST_APPROACH_MARK_KEYS = (
    "close",
    "grasp_close",
    "lift",
    "retreat",
    "return_ready",
    "return_blended",
    "post_grasp",
)


def infer_sys_clock_domain(
    t_wall_s: float,
    t_mono_s: float,
    sys_ts_us: Optional[int],
) -> tuple[str, Optional[float]]:
    """Infer SDK system timestamp domain and return ``(domain, lag_ms)``."""
    if sys_ts_us is None:
        return "unknown", None
    ts_s = float(sys_ts_us) * 1e-6
    diff_wall = float(t_wall_s) - ts_s
    diff_mono = float(t_mono_s) - ts_s
    if -1.0 <= diff_wall <= 10.0:
        return "realtime", diff_wall * 1000.0
    if -1.0 <= diff_mono <= 10.0:
        return "monotonic", diff_mono * 1000.0
    return "unknown", None


def interpolate_q_at_times(
    t_trace: np.ndarray,
    q_meas: np.ndarray,
    t_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate 6-DOF measured joints at ``t_query`` without fabricating missing data.

    Rows with non-finite ``q_meas`` are dropped before interpolation, and queries
    outside ``[t_valid[0], t_valid[-1]]`` stay masked False (no extrapolation).
    """
    t_tr = np.asarray(t_trace, dtype=np.float64).reshape(-1)
    q_tr = np.asarray(q_meas, dtype=np.float64)
    t_q = np.asarray(t_query, dtype=np.float64).reshape(-1)
    n_dof = q_tr.shape[1] if q_tr.ndim == 2 else 6
    out_q = np.full((len(t_q), n_dof), np.nan, dtype=np.float64)
    out_ok = np.zeros(len(t_q), dtype=bool)
    if len(t_tr) < 2 or len(t_q) == 0 or q_tr.ndim != 2:
        return out_q, out_ok

    finite_rows = np.isfinite(t_tr) & np.all(np.isfinite(q_tr), axis=1)
    t_v = t_tr[finite_rows]
    q_v = q_tr[finite_rows]
    if len(t_v) < 2:
        return out_q, out_ok

    in_range = np.isfinite(t_q) & (t_q >= t_v[0]) & (t_q <= t_v[-1])
    if not np.any(in_range):
        return out_q, out_ok
    tq_ok = t_q[in_range]
    for j in range(n_dof):
        out_q[in_range, j] = np.interp(tq_ok, t_v, q_v[:, j])
    out_ok[in_range] = True
    return out_q, out_ok


def compute_joint_speed_at_times(
    t_trace: np.ndarray,
    q_meas: np.ndarray,
    t_query: np.ndarray,
    half_win_s: float = 0.020,
) -> np.ndarray:
    """Compute max_j |dq_j/dt| (rad/s) at each query timestamp using a ±20 ms window."""
    t_q = np.asarray(t_query, dtype=np.float64).reshape(-1)
    q_lo, ok_lo = interpolate_q_at_times(t_trace, q_meas, t_q - float(half_win_s))
    q_hi, ok_hi = interpolate_q_at_times(t_trace, q_meas, t_q + float(half_win_s))
    speeds = np.full(len(t_q), np.nan, dtype=np.float64)
    both = ok_lo & ok_hi
    if np.any(both):
        dq = np.abs(q_hi[both] - q_lo[both]) / (2.0 * float(half_win_s))
        speeds[both] = np.max(dq, axis=1)
    return speeds


def find_pre_close_cutoff_t(
    trace_data: dict[str, Any],
    *,
    min_t_mono: Optional[float] = None,
) -> tuple[Optional[float], Optional[str]]:
    """Find the first CLOCK_MONOTONIC mark indicating gripper close/lift/return.

    When ``min_t_mono`` is provided (e.g. the observation session's start time),
    stale marks from earlier cycles in the ring buffer are ignored.
    """
    marks = trace_data.get("marks") or []
    t_arr = np.asarray(trace_data.get("t", []), dtype=np.float64)
    for m in marks:
        label = str(m.get("label", "")).strip()
        low = label.lower()
        if any(k in low for k in _POST_APPROACH_MARK_KEYS):
            t_mono = m.get("t_mono")
            t_val: Optional[float] = None
            if t_mono is not None and math.isfinite(float(t_mono)):
                t_val = float(t_mono)
            else:
                tick = m.get("tick")
                if tick is not None and 0 <= int(tick) < len(t_arr):
                    t_val = float(t_arr[int(tick)])
            if t_val is not None:
                if min_t_mono is not None and t_val < float(min_t_mono):
                    continue
                return t_val, label
    return None, None


def make_pinocchio_cam2base_fn(
    T_hand_eye: np.ndarray,
    hand_eye_comp_m: Optional[dict[str, Any]] = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build exact FK ``q -> T_cam2base`` callable matching ``scripts/main.py``."""
    import pinocchio as pin
    from reBotArm_control_py.kinematics import pad_q_for_model
    from reBotArm_control_py.kinematics.robot_model import get_end_effector_frame, load_robot_model

    model = load_robot_model()
    data = model.createData()
    fid = model.getFrameId(get_end_effector_frame())
    T_he = np.asarray(T_hand_eye, dtype=np.float64).reshape(4, 4)
    comp_cfg = {"calibration": {"hand_eye_compensation_m": dict(hand_eye_comp_m or {})}}

    def fk_cam2base(q_arm: np.ndarray) -> np.ndarray:
        q_arr = np.asarray(q_arm, dtype=np.float64).reshape(-1)
        q_full = pad_q_for_model(model, q_arr[:6])
        pin.forwardKinematics(model, data, q_full)
        pin.updateFramePlacements(model, data)
        T_ee = np.asarray(data.oMf[fid].homogeneous, dtype=np.float64)
        return compose_cam_to_base_transform(T_ee, T_he, comp_cfg)

    return fk_cam2base


def _project_at_times(
    t_eval: np.ndarray,
    p_cam: np.ndarray,
    t_trace: np.ndarray,
    q_meas: np.ndarray,
    fk_cam2base_fn: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q_interp, valid_q = interpolate_q_at_times(t_trace, q_meas, t_eval)
    pts_base = np.full((len(t_eval), 3), np.nan, dtype=np.float64)
    for idx in np.nonzero(valid_q)[0]:
        T_cb = np.asarray(fk_cam2base_fn(q_interp[idx]), dtype=np.float64)
        pts_base[idx] = T_cb[:3, :3] @ p_cam[idx] + T_cb[:3, 3]
    valid = valid_q & np.all(np.isfinite(pts_base), axis=1)
    return pts_base, valid, q_interp


def _point_stats(
    pts_base: np.ndarray,
    sel: np.ndarray,
    *,
    seed_base_xyz: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    sub = pts_base[sel]
    n = int(len(sub))
    if n < 2:
        return {"n": n}
    med = np.median(sub, axis=0)
    centered_mm = (sub - med) * 1000.0
    std_xyz_mm = np.std(centered_mm, axis=0, ddof=1 if n >= 2 else 0)
    ptp_xyz_mm = np.ptp(centered_mm, axis=0)
    norms_mm = np.linalg.norm(centered_mm, axis=1)
    p95_xyz_mm = np.percentile(np.abs(centered_mm), 95, axis=0)
    out = {
        "n": n,
        "median_xyz_m": [round(float(v), 5) for v in med],
        "std_xyz_mm": [round(float(v), 3) for v in std_xyz_mm],
        "max_std_mm": round(float(np.max(std_xyz_mm)), 3),
        "rms_3d_mm": round(float(np.sqrt(np.mean(norms_mm ** 2))), 3),
        "p95_xyz_mm": [round(float(v), 3) for v in p95_xyz_mm],
        "p95_3d_mm": round(float(np.percentile(norms_mm, 95)), 3),
        "ptp_xyz_mm": [round(float(v), 3) for v in ptp_xyz_mm],
    }
    if seed_base_xyz is not None:
        diff_mm = (med - np.asarray(seed_base_xyz, dtype=np.float64).reshape(3)) * 1000.0
        out["bias_vs_seed_mm"] = [round(float(v), 3) for v in diff_mm]
    return out


def _distance_buckets(
    pts_base: np.ndarray,
    z_cam: np.ndarray,
    n_pts: np.ndarray,
    sel: np.ndarray,
    med_ref: Optional[np.ndarray],
) -> list[dict[str, Any]]:
    buckets = [
        (">30cm", lambda z: z > 0.30),
        ("20-30cm", lambda z: (z > 0.20) & (z <= 0.30)),
        ("12-20cm", lambda z: (z > 0.12) & (z <= 0.20)),
        ("<12cm", lambda z: (z > 0.0) & (z <= 0.12)),
    ]
    rows: list[dict[str, Any]] = []
    for name, pred in buckets:
        mask = sel & np.isfinite(z_cam) & pred(z_cam)
        n = int(np.count_nonzero(mask))
        if n == 0:
            rows.append({"range": name, "n": 0})
            continue
        sub = pts_base[mask]
        ref = med_ref if med_ref is not None else np.median(sub, axis=0)
        err_mm = (sub - ref) * 1000.0
        std_mm = np.std(err_mm, axis=0, ddof=1) if n >= 2 else np.zeros(3)
        rows.append({
            "range": name,
            "n": n,
            "std_xyz_mm": [round(float(v), 3) for v in std_mm],
            "p95_3d_mm": round(float(np.percentile(np.linalg.norm(err_mm, axis=1), 95)), 3),
            "mean_n_pts": round(float(np.mean(n_pts[mask])), 1) if np.any(np.isfinite(n_pts[mask])) else None,
        })
    return rows


def evaluate_alignment(
    obs_data: dict[str, Any],
    trace_data: dict[str, Any],
    fk_cam2base_fn: Callable[[np.ndarray], np.ndarray],
    *,
    point_field: str = "p_top_cam",
    pre_close_t: Optional[float] = None,
    include_all_stages: bool = False,
    sweep_max_ms: float = 250.0,
    sweep_step_ms: float = 2.0,
    moving_vel_rad_s: float = 0.05,
    gate_mm: float = 1.5,
) -> dict[str, Any]:
    """Evaluate uncompensated, SDK-timestamped, and delta_t*-swept object stability."""
    frames = obs_data.get("frames") or []
    t_tr = np.asarray(trace_data["t"], dtype=np.float64)
    q_meas = np.asarray(trace_data["q_meas"], dtype=np.float64)

    t_arr_all = [float(f["t_mono_arrival"]) for f in frames if f.get("t_mono_arrival") is not None]
    min_obs_t = min(t_arr_all) if t_arr_all else None

    cutoff_t = None if include_all_stages else pre_close_t
    cutoff_label = None
    if cutoff_t is None and not include_all_stages:
        cutoff_t, cutoff_label = find_pre_close_cutoff_t(trace_data, min_t_mono=min_obs_t)

    valid_frames = [
        f for f in frames
        if f.get("detected")
        and f.get("t_mono_arrival") is not None
        and f.get(point_field) is not None
        and (cutoff_t is None or float(f["t_mono_arrival"]) <= float(cutoff_t))
    ]
    if not valid_frames:
        return {
            "error": "No valid pre-close detections with timestamps",
            "n_total_frames": len(frames),
            "pre_close_cutoff_t": cutoff_t,
            "pre_close_cutoff_label": cutoff_label,
            "stability_status": "INCONCLUSIVE",
            "rt_loop_status": "UNKNOWN",
        }

    t_arr = np.array([float(f["t_mono_arrival"]) for f in valid_frames], dtype=np.float64)
    p_cam = np.array([f[point_field] for f in valid_frames], dtype=np.float64)
    z_cam = np.array([float(f.get("z_cam_m") or f[point_field][2]) for f in valid_frames], dtype=np.float64)
    n_pts = np.array([float(f.get("n_pts") or np.nan) for f in valid_frames], dtype=np.float64)
    seed_xyz = (
        None if obs_data.get("seed_base_xyz") is None
        else np.asarray(obs_data["seed_base_xyz"], dtype=np.float64).reshape(3)
    )

    # RT 500 Hz loop health over exact observation time span.
    t_win_lo = float(np.min(t_arr)) - 0.1
    t_win_hi = float(np.max(t_arr)) + 0.1
    rt_mask = (t_tr >= t_win_lo) & (t_tr <= t_win_hi)
    t_rt = t_tr[rt_mask]
    if len(t_rt) >= 2:
        dt_ms = np.diff(t_rt) * 1000.0
        dt_max_ms = float(np.max(dt_ms))
        rt_health = {
            "n_ticks": int(len(t_rt)),
            "dt_p50_ms": round(float(np.percentile(dt_ms, 50)), 3),
            "dt_p99_ms": round(float(np.percentile(dt_ms, 99)), 3),
            "dt_max_ms": round(dt_max_ms, 3),
            "n_gt_3ms": int(np.count_nonzero(dt_ms > 3.0)),
            "n_gt_5ms": int(np.count_nonzero(dt_ms > 5.0)),
            "n_gt_10ms": int(np.count_nonzero(dt_ms > 10.0)),
            "rt_loop_status": "PASS" if dt_max_ms < 5.0 else ("WARN" if dt_max_ms < 10.0 else "FAIL"),
        }
    else:
        rt_health = {"n_ticks": int(len(t_rt)), "rt_loop_status": "UNKNOWN"}

    # 1. Raw arrival time (uncompensated)
    pts_raw, ok_raw, _ = _project_at_times(t_arr, p_cam, t_tr, q_meas, fk_cam2base_fn)
    speeds_raw = compute_joint_speed_at_times(t_tr, q_meas, t_arr)
    mov_raw = ok_raw & np.isfinite(speeds_raw) & (speeds_raw >= float(moving_vel_rad_s))

    # 2. SDK system timestamp converted into CLOCK_MONOTONIC
    t_sdk = np.full(len(valid_frames), np.nan, dtype=np.float64)
    sdk_lags_ms: list[float] = []
    sdk_domain = "unknown"
    for i, f in enumerate(valid_frames):
        tw = f.get("t_wall_arrival")
        sys_us = f.get("color_sys_ts_us")
        if tw is not None and sys_us is not None:
            dom, lag_ms = infer_sys_clock_domain(float(tw), float(t_arr[i]), sys_us)
            if dom != "unknown" and lag_ms is not None:
                sdk_domain = dom
                t_sdk[i] = float(t_arr[i]) - (lag_ms / 1000.0)
                sdk_lags_ms.append(lag_ms)
    pts_sdk, ok_sdk, _ = _project_at_times(t_sdk, p_cam, t_tr, q_meas, fk_cam2base_fn)
    speeds_sdk = compute_joint_speed_at_times(t_tr, q_meas, t_sdk)
    mov_sdk = ok_sdk & np.isfinite(speeds_sdk) & (speeds_sdk >= float(moving_vel_rad_s))

    # 3. Sweep delta_t in [0, sweep_max_ms] to minimize moving-frame 3D RMS residual
    grid_ms = np.arange(0.0, float(sweep_max_ms) + 1e-9, max(0.5, float(sweep_step_ms)))
    sweep_curve: list[tuple[float, float]] = []
    use_moving_for_sweep = int(np.count_nonzero(mov_raw)) >= 5

    def _eval_delta(dt_ms_val: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        t_q = t_arr - (dt_ms_val / 1000.0)
        pts_d, ok_d, _ = _project_at_times(t_q, p_cam, t_tr, q_meas, fk_cam2base_fn)
        spd_d = compute_joint_speed_at_times(t_tr, q_meas, t_q)
        mov_d = ok_d & np.isfinite(spd_d) & (spd_d >= float(moving_vel_rad_s))
        fit_mask = mov_d if (use_moving_for_sweep and np.count_nonzero(mov_d) >= 5) else ok_d
        if int(np.count_nonzero(fit_mask)) < 4:
            return float("inf"), pts_d, ok_d, mov_d
        sub = pts_d[fit_mask]
        med = np.median(sub, axis=0)
        rms_mm = float(np.sqrt(np.mean(np.sum((sub - med) ** 2, axis=1))) * 1000.0)
        return rms_mm, pts_d, ok_d, mov_d

    best_dt_ms = 0.0
    best_rms_mm = float("inf")
    for g_ms in grid_ms:
        rms, _, _, _ = _eval_delta(float(g_ms))
        if math.isfinite(rms):
            sweep_curve.append((round(float(g_ms), 2), round(rms, 4)))
            if rms < best_rms_mm:
                best_rms_mm = rms
                best_dt_ms = float(g_ms)

    # Fine 0.5 ms refinement around coarse minimum
    fine_lo = max(0.0, best_dt_ms - float(sweep_step_ms) * 1.5)
    fine_hi = min(float(sweep_max_ms), best_dt_ms + float(sweep_step_ms) * 1.5)
    for f_ms in np.arange(fine_lo, fine_hi + 1e-9, 0.5):
        rms, _, _, _ = _eval_delta(float(f_ms))
        if rms < best_rms_mm:
            best_rms_mm = rms
            best_dt_ms = float(f_ms)

    _, pts_opt, ok_opt, mov_opt = _eval_delta(best_dt_ms)
    opt_moving_stats = _point_stats(pts_opt, mov_opt, seed_base_xyz=seed_xyz)
    opt_all_stats = _point_stats(pts_opt, ok_opt, seed_base_xyz=seed_xyz)

    # 4. Sweep delta_sensor in [0, 150] ms on t_sdk (separates variable FIFO queue lag
    #    from constant physical exposure+ISP+USB latency).
    use_moving_sdk = int(np.count_nonzero(mov_sdk)) >= 5
    sdk_valid_count = int(np.count_nonzero(np.isfinite(t_sdk)))

    def _eval_sdk_delta(ds_ms_val: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_q = t_sdk - (ds_ms_val / 1000.0)
        pts_d, ok_d, _ = _project_at_times(t_q, p_cam, t_tr, q_meas, fk_cam2base_fn)
        spd_d = compute_joint_speed_at_times(t_tr, q_meas, t_q)
        mov_d = ok_d & np.isfinite(spd_d) & (spd_d >= float(moving_vel_rad_s))
        fit_mask = mov_d if (use_moving_sdk and np.count_nonzero(mov_d) >= 5) else ok_d
        if int(np.count_nonzero(fit_mask)) < 4:
            return float("inf"), pts_d, ok_d, mov_d, spd_d
        sub = pts_d[fit_mask]
        med = np.median(sub, axis=0)
        rms_mm = float(np.sqrt(np.mean(np.sum((sub - med) ** 2, axis=1))) * 1000.0)
        return rms_mm, pts_d, ok_d, mov_d, spd_d

    swept_sdk_block: dict[str, Any] = {"available": False}
    pts_primary, ok_primary, mov_primary = pts_opt, ok_opt, mov_opt
    spd_primary = compute_joint_speed_at_times(t_tr, q_meas, t_arr - (best_dt_ms / 1000.0))
    primary_mode = "swept_opt"
    primary_moving_stats = opt_moving_stats
    primary_all_stats = opt_all_stats

    if sdk_valid_count >= 5:
        sdk_grid = np.arange(0.0, min(150.0, float(sweep_max_ms)) + 1e-9, max(0.5, float(sweep_step_ms)))
        best_ds_ms = 0.0
        best_sdk_rms = float("inf")
        for g_ms in sdk_grid:
            rms, _, _, _, _ = _eval_sdk_delta(float(g_ms))
            if rms < best_sdk_rms:
                best_sdk_rms = rms
                best_ds_ms = float(g_ms)
        if math.isfinite(best_sdk_rms):
            fine_lo_s = max(0.0, best_ds_ms - float(sweep_step_ms) * 1.5)
            fine_hi_s = min(150.0, float(sweep_max_ms), best_ds_ms + float(sweep_step_ms) * 1.5)
            for f_ms in np.arange(fine_lo_s, fine_hi_s + 1e-9, 0.5):
                rms, _, _, _, _ = _eval_sdk_delta(float(f_ms))
                if rms < best_sdk_rms:
                    best_sdk_rms = rms
                    best_ds_ms = float(f_ms)
            _, pts_osdk, ok_osdk, mov_osdk, spd_osdk = _eval_sdk_delta(best_ds_ms)
            osdk_mov_stats = _point_stats(pts_osdk, mov_osdk, seed_base_xyz=seed_xyz)
            osdk_all_stats = _point_stats(pts_osdk, ok_osdk, seed_base_xyz=seed_xyz)
            swept_sdk_block = {
                "available": True,
                "delta_sensor_star_ms": round(best_ds_ms, 2),
                "all": osdk_all_stats,
                "moving": osdk_mov_stats,
            }
            if int(osdk_mov_stats.get("n", 0)) >= 5:
                pts_primary, ok_primary, mov_primary, spd_primary = pts_osdk, ok_osdk, mov_osdk, spd_osdk
                primary_mode = "swept_sdk"
                primary_moving_stats = osdk_mov_stats
                primary_all_stats = osdk_all_stats

    near_mov_mask = ok_primary & mov_primary & np.isfinite(z_cam) & (z_cam <= 0.32)
    static_far_mask = ok_primary & np.isfinite(spd_primary) & (spd_primary < 0.03) & np.isfinite(z_cam) & (z_cam > 0.35)
    near_mov_stats = _point_stats(pts_primary, near_mov_mask, seed_base_xyz=seed_xyz)
    static_far_stats = _point_stats(pts_primary, static_far_mask, seed_base_xyz=seed_xyz)

    n_mov_primary = int(primary_moving_stats.get("n", 0))
    if n_mov_primary < 5:
        stability_status = "INCONCLUSIVE"
    elif float(primary_moving_stats["max_std_mm"]) <= float(gate_mm):
        stability_status = "PASS"
    else:
        stability_status = "FAIL"

    med_opt_ref = (
        np.asarray(primary_all_stats["median_xyz_m"], dtype=np.float64)
        if "median_xyz_m" in primary_all_stats else None
    )

    return {
        "point_field": point_field,
        "gate_mm": float(gate_mm),
        "primary_mode": primary_mode,
        "n_total_frames": len(frames),
        "n_pre_close_detected": len(valid_frames),
        "pre_close_cutoff_t": cutoff_t,
        "pre_close_cutoff_label": cutoff_label,
        "raw_arrival": {
            "all": _point_stats(pts_raw, ok_raw, seed_base_xyz=seed_xyz),
            "moving": _point_stats(pts_raw, mov_raw, seed_base_xyz=seed_xyz),
        },
        "sdk_sys_ts": {
            "clock_domain": sdk_domain,
            "lag_p50_ms": round(float(np.median(sdk_lags_ms)), 2) if sdk_lags_ms else None,
            "all": _point_stats(pts_sdk, ok_sdk, seed_base_xyz=seed_xyz),
            "moving": _point_stats(pts_sdk, mov_sdk, seed_base_xyz=seed_xyz),
        },
        "swept_sdk": swept_sdk_block,
        "swept_opt": {
            "delta_t_star_ms": round(best_dt_ms, 2),
            "fit_used_moving": use_moving_for_sweep,
            "all": opt_all_stats,
            "moving": opt_moving_stats,
            "near_moving_le32cm": near_mov_stats,
            "static_far_gt35cm": static_far_stats,
            "distance_buckets": _distance_buckets(pts_primary, z_cam, n_pts, ok_primary, med_opt_ref),
        },
        "rt_health": rt_health,
        "stability_status": stability_status,
        "rt_loop_status": rt_health["rt_loop_status"],
        "sweep_curve": sweep_curve,
        "_per_frame_opt": [
            {
                "seq": valid_frames[i].get("seq", i),
                "stage": valid_frames[i].get("stage"),
                "t_mono_arrival": float(t_arr[i]),
                "t_opt_mono": float(t_arr[i] - best_dt_ms / 1000.0),
                "z_cam_m": float(z_cam[i]),
                "n_pts": None if np.isnan(n_pts[i]) else int(n_pts[i]),
                "moving": bool(mov_primary[i]),
                "p_base_raw_m": pts_raw[i].tolist() if ok_raw[i] else None,
                "p_base_opt_m": pts_primary[i].tolist() if ok_primary[i] else None,
            }
            for i in range(len(valid_frames))
        ],
    }


def _find_latest_obs(project_root: Path) -> Optional[Path]:
    obs_dir = project_root / "Log" / "obs"
    if not obs_dir.is_dir():
        return None
    files = sorted(obs_dir.glob("*_obs.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _run_selftest() -> int:
    rng = np.random.default_rng(20261126)
    # Fixed hand-eye: camera rotated slightly looking along wrist +x, 5 cm offset
    T_he = np.eye(4, dtype=np.float64)
    T_he[:3, 3] = [0.05, 0.0, -0.04]

    def synth_fk(q: np.ndarray) -> np.ndarray:
        # Smooth articulated test FK depending cleanly on q[0], q[1], q[2]
        j1, j2, j3 = float(q[0]), float(q[1]), float(q[2])
        c1, s1 = math.cos(j1), math.sin(j1)
        r = 0.25 + 0.18 * math.cos(j2) + 0.14 * math.cos(j2 + j3)
        z = 0.42 - 0.18 * math.sin(j2) - 0.14 * math.sin(j2 + j3)
        T_ee = np.array([
            [c1, -s1, 0.0, r * c1],
            [s1,  c1, 0.0, r * s1],
            [0.0, 0.0, 1.0, z],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        return T_ee @ T_he

    # Build 500 Hz trace over 3.0 seconds with a flying trajectory + 1 NaN tick
    n_ticks = 1500
    t_base = 1000.0
    t_tr = t_base + np.arange(n_ticks, dtype=np.float64) * 0.002
    s = np.clip((t_tr - (t_base + 0.3)) / 1.1, 0.0, 1.0)
    smooth = 10 * s**3 - 15 * s**4 + 6 * s**5
    q_meas = np.zeros((n_ticks, 6), dtype=np.float64)
    q_meas[:, 0] = -1.2 + 0.7 * smooth
    q_meas[:, 1] = 0.2 + 0.45 * smooth
    q_meas[:, 2] = -0.3 + 0.35 * smooth
    q_meas[400, :] = np.nan  # test NaN feedback resilience (AGENTS §4)

    trace_data = {
        "t": t_tr,
        "q_meas": q_meas,
        "marks": [
            {"tick": 0, "t_mono": t_tr[0], "label": "to_pregrasp"},
            {"tick": 1000, "t_mono": t_tr[1000], "label": "grasp_close"},
        ],
    }

    p_obj_base = np.array([0.48, -0.08, 0.06], dtype=np.float64)
    true_delay_s = 0.068  # 68 ms camera pipeline latency
    frames = []
    for k in range(75):
        t_arr = t_base + 0.25 + k * (1.0 / 30.0)
        t_exp = t_arr - true_delay_s
        idx = int(np.clip(round((t_exp - t_base) / 0.002), 0, n_ticks - 1))
        if np.any(np.isnan(q_meas[idx])):
            idx += 1
        T_cb_exp = synth_fk(q_meas[idx])
        # After grasp_close mark (t_tr[1000]), pretend the gripper lifts the object (+4 cm)
        obj_now = p_obj_base if t_arr <= t_tr[1000] else (p_obj_base + np.array([0.0, 0.0, 0.04]))
        p_cam = T_cb_exp[:3, :3].T @ (obj_now - T_cb_exp[:3, 3]) + rng.normal(0.0, 0.00035, 3)
        frames.append({
            "seq": k,
            "detected": True,
            "stage": "to_pregrasp" if t_arr <= t_tr[1000] else "lift",
            "t_mono_arrival": t_arr,
            "t_wall_arrival": 1700000000.0 + (t_arr - t_base),
            "color_sys_ts_us": int((1700000000.0 + (t_arr - t_base - true_delay_s)) * 1e6),
            "p_top_cam": p_cam.tolist(),
            "p_med_cam": p_cam.tolist(),
            "z_cam_m": float(p_cam[2]),
            "n_pts": 640,
        })

    obs_data = {"seed_base_xyz": p_obj_base.tolist(), "frames": frames}
    rep = evaluate_alignment(obs_data, trace_data, synth_fk, gate_mm=1.5)
    assert rep["stability_status"] == "PASS", rep
    assert rep["rt_loop_status"] == "PASS", rep
    assert abs(rep["swept_opt"]["delta_t_star_ms"] - 68.0) <= 2.0, rep["swept_opt"]
    assert rep["raw_arrival"]["moving"]["max_std_mm"] > 10.0, rep["raw_arrival"]
    assert rep["swept_opt"]["moving"]["max_std_mm"] < 1.0, rep["swept_opt"]
    assert abs(rep["sdk_sys_ts"]["moving"]["max_std_mm"]) < 1.0, rep["sdk_sys_ts"]

    print(
        f"[SELFTEST] PASS continuous_obs_report: "
        f"delta_t*={rep['swept_opt']['delta_t_star_ms']}ms, "
        f"raw_std_max={rep['raw_arrival']['moving']['max_std_mm']}mm -> "
        f"opt_std_max={rep['swept_opt']['moving']['max_std_mm']}mm"
    )
    return 0


def _fmt_mode_line(name: str, block: dict[str, Any]) -> str:
    m = block.get("moving") or {}
    a = block.get("all") or {}
    if m.get("n", 0) >= 2:
        return (
            f"  {name:18s} | n_mov={m['n']:3d} (all={a.get('n', 0):3d}) | "
            f"std(XYZ)={m['std_xyz_mm']} mm (max={m['max_std_mm']:.2f} mm) | "
            f"p95_3D={m['p95_3d_mm']:.2f} mm | ptp={m['ptp_xyz_mm']} mm"
        )
    if a.get("n", 0) >= 2:
        return (
            f"  {name:18s} | n_mov=  0 (all={a['n']:3d}) | "
            f"std(XYZ)={a['std_xyz_mm']} mm (max={a['max_std_mm']:.2f} mm) | "
            f"p95_3D={a['p95_3d_mm']:.2f} mm"
        )
    return f"  {name:18s} | insufficient samples (n={a.get('n', 0)})"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verification 2: Continuous observation offline accuracy report")
    parser.add_argument("obs_json", nargs="?", default=None, help="Path to Log/obs/*_obs.json")
    parser.add_argument("--latest", action="store_true", help="Analyze newest Log/obs/*_obs.json")
    parser.add_argument("--trace", default=None, help="Override path to 500 Hz motion_trace .npz")
    parser.add_argument("--point-field", choices=("p_top_cam", "p_med_cam"), default="p_top_cam")
    parser.add_argument("--include-all-stages", action="store_true", help="Do not cut off at grasp close/lift mark")
    parser.add_argument("--gate-mm", type=float, default=1.5, help="Dynamic max axis std gate in mm (default: 1.5)")
    parser.add_argument("--sweep-max-ms", type=float, default=250.0, help="Max latency sweep range in ms (default: 250)")
    parser.add_argument("--sweep-step-ms", type=float, default=2.0, help="Latency coarse sweep step in ms (default: 2.0)")
    parser.add_argument("--json", default=None, help="Save JSON report to path")
    parser.add_argument("--csv", default=None, help="Save per-frame compensated base coords to CSV")
    parser.add_argument("--selftest", action="store_true", help="Run synthetic latency-injection self-test")
    args = parser.parse_args(argv)

    if args.selftest:
        return _run_selftest()

    obs_path: Optional[Path] = None
    if args.latest or args.obs_json is None:
        obs_path = _find_latest_obs(PROJECT_ROOT)
    else:
        p = Path(args.obs_json)
        obs_path = p if p.is_absolute() else (PROJECT_ROOT / p)

    if obs_path is None or not obs_path.is_file():
        print(f"[ERROR] Observation JSON not found: {obs_path or 'Log/obs/*_obs.json'}")
        return 2

    obs_data = json.loads(obs_path.read_text(encoding="utf-8"))
    trace_rel = args.trace or obs_data.get("trace_path")
    if not trace_rel:
        print("[ERROR] No trace_path recorded in obs JSON and --trace not specified.")
        return 2
    tp = Path(trace_rel)
    trace_path = tp if tp.is_absolute() else (PROJECT_ROOT / tp)
    if not trace_path.is_file():
        print(f"[ERROR] Trace file not found: {trace_path}")
        return 2

    trace_data = load_trace(trace_path)
    T_he = np.asarray(obs_data["T_hand_eye"], dtype=np.float64)
    fk_fn = make_pinocchio_cam2base_fn(T_he, obs_data.get("hand_eye_comp_m"))

    rep = evaluate_alignment(
        obs_data,
        trace_data,
        fk_fn,
        point_field=args.point_field,
        include_all_stages=bool(args.include_all_stages),
        sweep_max_ms=float(args.sweep_max_ms),
        sweep_step_ms=float(args.sweep_step_ms),
        gate_mm=float(args.gate_mm),
    )
    if "error" in rep:
        print(f"[ERROR] {rep['error']}")
        return 2

    print("=== Continuous Observation Report (Verification 2) ===")
    print(f"Obs JSON : {obs_path}")
    print(f"Trace NPZ: {trace_path}")
    print(
        f"Target   : {obs_data.get('target_class')} | field={rep['point_field']} | "
        f"frames={rep['n_pre_close_detected']}/{rep['n_total_frames']} pre-close "
        f"(cutoff={rep['pre_close_cutoff_label']})"
    )
    print(
        f"Opt Lag  : delta_t* = {rep['swept_opt']['delta_t_star_ms']} ms | "
        f"SDK sys domain={rep['sdk_sys_ts']['clock_domain']} (lag_p50={rep['sdk_sys_ts']['lag_p50_ms']} ms)"
    )
    print("\n--- Alignment Comparison (Base Frame Stability) ---")
    print(_fmt_mode_line("1. raw_arrival", rep["raw_arrival"]))
    print(_fmt_mode_line("2. sdk_sys_ts", rep["sdk_sys_ts"]))
    print(_fmt_mode_line(f"3. opt_arr({rep['swept_opt']['delta_t_star_ms']}ms)", rep["swept_opt"]))
    if rep.get("swept_sdk", {}).get("available"):
        ss = rep["swept_sdk"]
        print(_fmt_mode_line(f"4. opt_sdk({ss['delta_sensor_star_ms']}ms)", ss))

    sf = rep["swept_opt"].get("static_far_gt35cm") or {}
    nm = rep["swept_opt"].get("near_moving_le32cm") or {}
    if sf.get("n", 0) >= 2:
        print(f"\n  Static-far noise floor (z>0.35m, spd<0.03): n={sf['n']} | std={sf['std_xyz_mm']} mm | p95_3D={sf['p95_3d_mm']} mm")
    if nm.get("n", 0) >= 2:
        print(f"  Near-range moving      (z<=0.32m)          : n={nm['n']} | std={nm['std_xyz_mm']} mm | p95_3D={nm['p95_3d_mm']} mm")

    print(f"\n--- Distance Breakdown ({rep.get('primary_mode', 'swept_opt')}) ---")
    for b in rep["swept_opt"]["distance_buckets"]:
        if b["n"] == 0:
            print(f"  {b['range']:8s}: n=0")
        else:
            print(f"  {b['range']:8s}: n={b['n']:3d} | std={b['std_xyz_mm']} mm | p95_3D={b['p95_3d_mm']} mm | pts={b['mean_n_pts']}")

    rt = rep["rt_health"]
    print(
        f"\n--- 500 Hz Loop Health ---\n"
        f"  ticks={rt.get('n_ticks')} | dt p50/p99/max={rt.get('dt_p50_ms')}/{rt.get('dt_p99_ms')}/{rt.get('dt_max_ms')} ms | "
        f">3ms={rt.get('n_gt_3ms')} >5ms={rt.get('n_gt_5ms')} >10ms={rt.get('n_gt_10ms')}"
    )
    print(
        f"\n>>> GATE VERDICT: stability={rep['stability_status']} (max_axis_std vs ±{args.gate_mm:.1f} mm) | "
        f"rt_loop={rep['rt_loop_status']}"
    )

    if args.csv:
        csv_p = Path(args.csv)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["seq", "stage", "t_mono_arrival", "t_opt_mono", "z_cam_m", "n_pts", "moving",
                        "raw_x", "raw_y", "raw_z", "opt_x", "opt_y", "opt_z"])
            for row in rep["_per_frame_opt"]:
                rb = row["p_base_raw_m"] or [None, None, None]
                ob = row["p_base_opt_m"] or [None, None, None]
                w.writerow([row["seq"], row["stage"], row["t_mono_arrival"], row["t_opt_mono"],
                            row["z_cam_m"], row["n_pts"], int(row["moving"]),
                            rb[0], rb[1], rb[2], ob[0], ob[1], ob[2]])
        print(f"[Saved CSV] {csv_p}")

    if args.json:
        json_p = Path(args.json)
        json_p.parent.mkdir(parents=True, exist_ok=True)
        out_rep = {k: v for k, v in rep.items() if k != "_per_frame_opt"}
        json_p.write_text(json.dumps(out_rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Saved JSON] {json_p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
