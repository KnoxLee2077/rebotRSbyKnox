#!/usr/bin/env python3
"""Offline alignment, slicing, no-op filtering, and LeRobot v3.0 dataset exporter.

Two-environment design (20261202-02 T5):
  * Core episode discovery, 500 Hz ``trace.npz`` linear interpolation, phase
    slicing, anchor-cumulative no-op filtering, and ``--selftest`` numeric checks
    use only stdlib + NumPy + OpenCV so both ``rebot`` and ``rebot-vla`` can
    execute and test them cleanly.
  * Official LeRobot v3.0 (Parquet + MP4) export imports ``LeRobotDataset``
    lazily so ``rebot`` never touches VLA dependencies; invoking formal export
    in an environment without ``lerobot[dataset]`` exits with code 2 and points
    to ``rebot-vla``.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

DEVARM = Path(__file__).resolve().parents[2]
REPO_ROOT = DEVARM.parents[1]
DATASETS_ROOT = (REPO_ROOT.parent / "datasets") if REPO_ROOT.parent.is_dir() else (REPO_ROOT / "datasets")
if str(DEVARM) not in sys.path:
    sys.path.insert(0, str(DEVARM))

from utils.dataset_recorder import preprocess_vla_image  # noqa: E402

DEFAULT_TASK_TEMPLATE = "grasp {target_class}"
ACTION_MODES = ("abs_joint", "delta_joint")
VALID_SPLITS = ("all", "train", "val_in_dist", "val_holdout")
GAP_POLICIES = ("longest_run", "skip_episode")


def _parse_csv_tokens(raw: Optional[str | Sequence[str]]) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = raw.split(",")
    else:
        parts = []
        for item in raw:
            parts.extend(str(item).split(","))
    return [p.strip() for p in parts if p and p.strip()]


def parse_image_size(spec: Optional[str]) -> Optional[tuple[int, int]]:
    """Parse ``--image-size`` as ``(width, height)`` from ``WxH`` or ``N``."""
    if spec is None:
        return None
    text = str(spec).strip().lower()
    if not text or text == "native":
        return None
    if "x" in text:
        parts = text.split("x")
        if len(parts) != 2:
            raise ValueError(f"invalid --image-size {spec!r}; expected WxH or N")
        w, h = int(parts[0]), int(parts[1])
    else:
        w = h = int(text)
    if w <= 0 or h <= 0:
        raise ValueError(f"--image-size dimensions must be positive, got {spec!r}")
    return (w, h)


def discover_episodes(
    input_dir: Path | str,
    *,
    only_ok: bool = True,
    task_modes: Optional[Sequence[str]] = None,
    split: str = "all",
) -> list[Path]:
    """Recursively discover completed episode directories under ``input_dir``."""
    root = Path(input_dir)
    if not root.exists():
        return []
    mode_filter = {m.strip() for m in (task_modes or ()) if m and m.strip()}
    split_filter = str(split or "all").strip()
    if split_filter not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    found: list[Path] = []
    for manifest_path in sorted(root.rglob("manifest.json")):
        ep_dir = manifest_path.parent
        try:
            rel_parts = manifest_path.relative_to(root).parts
        except ValueError:
            rel_parts = manifest_path.parts
        if any(part.endswith(".partial") for part in rel_parts) or ep_dir.name.endswith(".partial"):
            continue
        if not (ep_dir / "demo_trajectory.npz").is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if only_ok and not bool(manifest.get("ok", False)):
            extra_meta_chk = manifest.get("extra_meta") if isinstance(manifest.get("extra_meta"), dict) else {}
            segs_chk = extra_meta_chk.get("segments")
            has_ok_seg = isinstance(segs_chk, list) and any(
                isinstance(s, dict) and bool(s.get("ok", False)) for s in segs_chk
            )
            if not has_ok_seg:
                continue
        if mode_filter and str(manifest.get("task_mode") or "") not in mode_filter:
            continue
        extra_meta = manifest.get("extra_meta") if isinstance(manifest.get("extra_meta"), dict) else {}
        split_tag = str(extra_meta.get("split_tag") or manifest.get("split_tag") or "train")
        if split_filter != "all" and split_tag != split_filter:
            continue
        if int(manifest.get("demo_frame_count") or 0) < 2:
            continue
        found.append(ep_dir)
    return found


def expand_episode_specs(
    ep_dirs: Sequence[Path | str],
    *,
    only_ok: bool = True,
) -> list[dict[str, Any]]:
    """Expand episode directories into whole-episode or manifest-segment specs."""
    specs: list[dict[str, Any]] = []
    for raw_ep in ep_dirs:
        ep_dir = Path(raw_ep)
        manifest = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))
        ep_id = str(manifest.get("episode_id") or ep_dir.name)
        extra_meta = manifest.get("extra_meta") if isinstance(manifest.get("extra_meta"), dict) else {}
        segs = extra_meta.get("segments")
        if isinstance(segs, list) and len(segs) > 0:
            for idx, seg in enumerate(segs):
                if not isinstance(seg, dict):
                    raise ValueError(f"{ep_dir}: extra_meta.segments[{idx}] must be an object")
                if only_ok and not bool(seg.get("ok", False)):
                    continue
                sf = seg.get("start_f")
                ef = seg.get("end_f")
                if (
                    isinstance(sf, bool) or isinstance(ef, bool)
                    or not isinstance(sf, int) or not isinstance(ef, int)
                    or not (0 <= sf < ef)
                ):
                    raise ValueError(
                        f"{ep_dir}: invalid segment frame range start_f={sf!r}, end_f={ef!r}"
                    )
                seg_id = str(seg.get("segment_id") or f"seg{idx}").strip() or f"seg{idx}"
                task_ov = str(seg.get("task_text") or "").strip() or None
                specs.append({
                    "ep_dir": ep_dir,
                    "frame_range": (int(sf), int(ef)),
                    "task_override": task_ov,
                    "episode_id_override": f"{ep_id}#{seg_id}",
                })
        else:
            if only_ok and not bool(manifest.get("ok", False)):
                continue
            specs.append({
                "ep_dir": ep_dir,
                "frame_range": None,
                "task_override": None,
                "episode_id_override": None,
            })
    return specs


def _load_trace_columns(ep_dir: Path) -> Optional[dict[str, np.ndarray]]:
    trace_path = ep_dir / "trace.npz"
    if not trace_path.is_file():
        return None
    try:
        with np.load(str(trace_path), allow_pickle=False) as z:
            if "t" not in z or "data" not in z or "cols" not in z:
                return None
            t = np.asarray(z["t"], dtype=np.float64).ravel()
            data = np.asarray(z["data"], dtype=np.float64)
            cols = [str(c) for c in z["cols"]]
    except Exception:
        return None
    if len(t) < 2 or data.ndim != 2 or data.shape[0] != len(t):
        return None
    valid_t = np.isfinite(t)
    t = t[valid_t]
    data = data[valid_t]
    if len(t) < 2:
        return None
    keep = np.concatenate(([True], np.diff(t) > 0.0))
    t = t[keep]
    data = data[keep]
    if len(t) < 2:
        return None
    out: dict[str, np.ndarray] = {"t": t}
    for i, name in enumerate(cols):
        if i < data.shape[1]:
            out[name] = data[:, i]
    return out


def _interp_trace_scalar(t_tr: np.ndarray, vals: np.ndarray, t_query: float, max_dt_s: float) -> Optional[float]:
    if len(t_tr) < 2 or len(vals) != len(t_tr):
        return None
    if t_query < t_tr[0] - max_dt_s or t_query > t_tr[-1] + max_dt_s:
        return None
    if t_query <= t_tr[0]:
        v0 = float(vals[0])
        return v0 if math.isfinite(v0) else None
    if t_query >= t_tr[-1]:
        v1 = float(vals[-1])
        return v1 if math.isfinite(v1) else None
    hi = int(np.searchsorted(t_tr, t_query, side="right"))
    hi = max(1, min(hi, len(t_tr) - 1))
    lo = hi - 1
    t0, t1 = float(t_tr[lo]), float(t_tr[hi])
    v0, v1 = float(vals[lo]), float(vals[hi])
    if not (math.isfinite(v0) and math.isfinite(v1)) or t1 <= t0:
        return None
    # Do not interpolate across large telemetry dropouts (> 100 ms in 500 Hz trace).
    if (t1 - t0) > max(0.1, max_dt_s * 2.0):
        return None
    alpha = (t_query - t0) / (t1 - t0)
    return v0 + alpha * (v1 - v0)


def _match_phase(phase: str, tokens: Sequence[str]) -> bool:
    if not tokens:
        return True
    low = phase.strip().lower()
    return any(low == tok or low.startswith(tok) for tok in tokens)


def _clutch_pause_bounds(manifest: dict[str, Any]) -> list[tuple[float, float]]:
    """Normalized [(start_mono, end_mono)] clutch pause windows from episode notes."""
    notes = manifest.get("notes")
    if not isinstance(notes, dict):
        return []
    raw = notes.get("clutch_pauses")
    if not isinstance(raw, list):
        return []
    bounds: list[tuple[float, float]] = []
    for pa in raw:
        if not isinstance(pa, dict):
            continue
        try:
            a = float(pa.get("pause_start_mono"))
            end_raw = pa.get("pause_end_mono")
            b = a if end_raw is None else float(end_raw)
        except Exception:
            continue
        if math.isfinite(a) and math.isfinite(b) and b >= a:
            bounds.append((a, b))
    bounds.sort()
    merged: list[list[float]] = []
    for a, b in bounds:
        if merged and a <= merged[-1][1] + 1e-9:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _segments_by_pauses(
    trimmed_indices: Sequence[int],
    t_query: np.ndarray,
    pauses: Sequence[tuple[float, float]],
) -> list[list[int]]:
    """Split positions into ``trimmed_indices`` at clutch pause boundaries."""
    if not pauses:
        return [list(range(len(trimmed_indices)))] if trimmed_indices else []
    segs: list[list[int]] = [[]]
    bi = 0
    for pos, fr_i in enumerate(trimmed_indices):
        tq = float(t_query[fr_i])
        while bi < len(pauses) and math.isfinite(tq) and tq >= pauses[bi][1]:
            bi += 1
            if segs[-1]:
                segs.append([])
        # A frame recorded inside a pause window (should never exist) is dropped.
        if (
            bi < len(pauses)
            and math.isfinite(tq)
            and pauses[bi][0] < tq < pauses[bi][1]
        ):
            continue
        segs[-1].append(pos)
    return [s for s in segs if s]


def _episode_handoff_fallback(ep_dir: Path | str) -> bool:
    """True when episode notes recorded an auto-handoff -> ready fallback."""
    try:
        man = json.loads((Path(ep_dir) / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    notes = man.get("notes")
    return bool(isinstance(notes, dict) and notes.get("handoff_fallback_to_ready"))


def _interp_vec_from_columns(
    t_src: np.ndarray,
    cols: Sequence[np.ndarray],
    t_query: float,
    max_dt_s: float,
) -> Optional[np.ndarray]:
    vals = [_interp_trace_scalar(t_src, np.asarray(c, dtype=np.float64), t_query, max_dt_s) for c in cols]
    if any(v is None for v in vals):
        return None
    return np.asarray(vals, dtype=np.float64)


def _valid_rows_for_interp(t: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    mask = np.isfinite(np.asarray(t, dtype=np.float64))
    for arr in arrays:
        a = np.asarray(arr)
        if a.ndim == 1:
            mask &= np.isfinite(a)
        else:
            mask &= np.all(np.isfinite(a), axis=1)
    idx = np.flatnonzero(mask)
    return np.asarray(t, dtype=np.float64)[idx], [np.asarray(a, dtype=np.float64)[idx] for a in arrays]


def _interp_demo_vec(t: np.ndarray, arr: np.ndarray, t_query: float, max_dt_s: float) -> Optional[np.ndarray]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        v = _interp_trace_scalar(t, a, t_query, max_dt_s)
        return None if v is None else np.asarray([v], dtype=np.float64)
    cols = [a[:, j] for j in range(a.shape[1])]
    return _interp_vec_from_columns(t, cols, t_query, max_dt_s)


def _state_action_at(
    t_query: float,
    *,
    trace: Optional[dict[str, np.ndarray]],
    demo_t: np.ndarray,
    demo_q_meas: np.ndarray,
    demo_q_cmd: np.ndarray,
    demo_grip_pos: np.ndarray,
    demo_grip_target: np.ndarray,
    max_dt_s: float,
) -> Optional[dict[str, Any]]:
    qm = qc = None
    gp = gt = None
    if trace is not None and "t" in trace:
        t_tr = trace["t"]
        if all(f"q_meas_{j}" in trace for j in range(6)):
            qm = _interp_vec_from_columns(t_tr, [trace[f"q_meas_{j}"] for j in range(6)], t_query, max_dt_s)
        if all(f"q_cmd_{j}" in trace for j in range(6)):
            qc = _interp_vec_from_columns(t_tr, [trace[f"q_cmd_{j}"] for j in range(6)], t_query, max_dt_s)
        if "grip_pos" in trace:
            v = _interp_trace_scalar(t_tr, trace["grip_pos"], t_query, max_dt_s)
            gp = None if v is None else float(v)
        if "grip_target" in trace:
            v = _interp_trace_scalar(t_tr, trace["grip_target"], t_query, max_dt_s)
            gt = None if v is None else float(v)
    # Demo fallback fills any channel missing from trace (and the whole state
    # when no RtMotionTrace was copied).  Large dropouts still fail closed.
    if len(demo_t) >= 2:
        if qm is None:
            qm = _interp_demo_vec(demo_t, demo_q_meas, t_query, max_dt_s)
        if qc is None:
            qc = _interp_demo_vec(demo_t, demo_q_cmd, t_query, max_dt_s)
        if gp is None:
            v = _interp_demo_vec(demo_t, demo_grip_pos, t_query, max_dt_s)
            gp = None if v is None else float(v[0])
        if gt is None:
            v = _interp_demo_vec(demo_t, demo_grip_target, t_query, max_dt_s)
            gt = None if v is None else float(v[0])
    if qm is None or qm.shape[0] < 6 or gp is None:
        return None
    qm6 = np.asarray(qm, dtype=np.float64).reshape(-1)[:6]
    qc6 = None if qc is None else np.asarray(qc, dtype=np.float64).reshape(-1)[:6]
    if qc6 is None or qc6.shape[0] != 6 or not np.all(np.isfinite(qc6)):
        qc6 = qm6.copy()
    if gt is None or not math.isfinite(float(gt)):
        gt = gp
    return {"q_meas": qm6, "q_cmd": qc6, "grip_pos": float(gp), "grip_target": float(gt)}


def _motion_extents(
    valid_indices: Sequence[int],
    q_meas: np.ndarray,
    grip_pos: np.ndarray,
    grip_state: Sequence[str],
    *,
    noop_joint_rad: float,
    noop_grip_rad: float,
    trim_pad_frames: int,
) -> tuple[int, int]:
    """Return start/end positions inside valid_indices after edge-static trim."""
    n = len(valid_indices)
    if n <= 1:
        return 0, max(0, n - 1)
    significant: list[bool] = []
    anchor: Optional[int] = None
    for pos, raw_i in enumerate(valid_indices):
        if anchor is None:
            significant.append(False)
            anchor = raw_i
            continue
        gs_changed = str(grip_state[raw_i]) != str(grip_state[anchor])
        dq_max = float(np.max(np.abs(q_meas[raw_i] - q_meas[anchor])))
        dg = abs(float(grip_pos[raw_i]) - float(grip_pos[anchor]))
        sig = bool(gs_changed or dq_max >= float(noop_joint_rad) or dg >= float(noop_grip_rad))
        significant.append(sig)
        if sig:
            anchor = raw_i
    sig_pos = [i for i, flag in enumerate(significant) if flag]
    if not sig_pos:
        return 0, n - 1
    pad = max(0, int(trim_pad_frames))
    first = max(0, sig_pos[0] - pad)
    last = min(n - 1, sig_pos[-1] + pad)
    return first, last


def _build_resampled_alignment(
    *,
    ep_path: Path,
    manifest: dict[str, Any],
    valid_indices: list[int],
    sliced_count: int,
    n_frames: int,
    t_query: np.ndarray,
    q_meas_fallback: np.ndarray,
    q_cmd_fallback: np.ndarray,
    grip_pos_fallback: np.ndarray,
    grip_target_fallback: np.ndarray,
    phase_arr: Sequence[str],
    grip_state: Sequence[str],
    wrist_resolved: dict[int, Path],
    global_resolved: dict[int, Optional[Path]],
    trace: Optional[dict[str, np.ndarray]],
    max_dt_s: float,
    fps_eff: float,
    resample_mode: str,
    trim_static_ends: bool,
    trim_pad_frames: int,
    max_image_dt_ms: Optional[float],
    noop_joint_rad: float,
    noop_grip_rad: float,
    action_mode: str,
    task_str: str,
    base_skip_counts: dict[str, int],
    gap_policy: str = "longest_run",
    max_gap_drop_ratio: float = 0.02,
    episode_id_eff: Optional[str] = None,
) -> dict[str, Any]:
    ep_id_str = str(episode_id_eff or manifest.get("episode_id") or ep_path.name)
    if fps_eff <= 0.0 or not math.isfinite(float(fps_eff)):
        raise ValueError(f"target_fps must be positive finite, got {fps_eff!r}")
    if str(gap_policy) not in GAP_POLICIES:
        raise ValueError(f"gap_policy must be one of {GAP_POLICIES}, got {gap_policy!r}")
    if not math.isfinite(float(max_gap_drop_ratio)) or not (0.0 <= float(max_gap_drop_ratio) <= 1.0):
        raise ValueError(f"max_gap_drop_ratio must be finite in [0.0, 1.0], got {max_gap_drop_ratio!r}")
    period_s = 1.0 / float(fps_eff)
    max_img_dt_ms = (0.5 * 1000.0 / float(fps_eff)) if max_image_dt_ms is None else float(max_image_dt_ms)
    if not math.isfinite(max_img_dt_ms) or max_img_dt_ms < 0.0:
        raise ValueError(f"max_image_dt_ms must be finite >= 0, got {max_image_dt_ms!r}")
    max_img_dt_s = max_img_dt_ms / 1000.0

    trim_positions = list(range(len(valid_indices)))
    if trim_static_ends and valid_indices:
        first_pos, last_pos = _motion_extents(
            valid_indices, q_meas_fallback, grip_pos_fallback, grip_state,
            noop_joint_rad=noop_joint_rad, noop_grip_rad=noop_grip_rad,
            trim_pad_frames=trim_pad_frames,
        )
        trim_positions = list(range(first_pos, last_pos + 1))
    trimmed_indices = [valid_indices[pos] for pos in trim_positions]
    skip_counts = dict(base_skip_counts)
    skip_counts.setdefault("grid_gap", 0)
    skip_counts.setdefault("image_tolerance", 0)
    skip_counts.setdefault("duplicate_image_frames", 0)

    if not trimmed_indices:
        return {
            "episode_dir": ep_path,
            "episode_id": ep_id_str,
            "task_mode": str(manifest.get("task_mode") or ""),
            "task": task_str,
            "states": np.zeros((0, 7), dtype=np.float32),
            "actions": np.zeros((0, 7), dtype=np.float32),
            "wrist_paths": [],
            "global_paths": [],
            "phases": [],
            "timestamps_mono": np.zeros(0, dtype=np.float64),
            "dt_align_ms": [],
            "frames_raw": int(n_frames),
            "frames_after_phase": int(sliced_count),
            "frames_valid": len(valid_indices),
            "frames_after_noop": 0,
            "skip_counts": skip_counts,
            "resample_mode": resample_mode,
            "grid_dt_ms": 1000.0 * period_s,
            "max_image_dt_ms": max_img_dt_ms,
            "dt_grid_img_p95_ms": None,
            "dt_grid_img_max_ms": None,
            "duplicate_image_frames": 0,
            "unique_image_ratio": 0.0,
            "gap_report": {
                "episode_id": ep_id_str,
                "runs_count": 0,
                "dropped_frames": 0,
                "total_grid_frames": 0,
                "drop_ratio": 0.0,
                "policy": str(gap_policy),
                "skipped": False,
            },
            "skip_reason": "",
        }

    # Interpolation sources: demo rows are prefiltered to finite/strictly time-
    # sorted values, while trace interpolation already has the same dropout
    # rejection semantics through _interp_trace_scalar.
    order = np.argsort(t_query)
    t_all = np.asarray(t_query, dtype=np.float64)[order]
    qm_all = np.asarray(q_meas_fallback, dtype=np.float64)[order]
    qc_all = np.asarray(q_cmd_fallback, dtype=np.float64)[order]
    gp_all = np.asarray(grip_pos_fallback, dtype=np.float64)[order]
    gt_all = np.asarray(grip_target_fallback, dtype=np.float64)[order]
    finite_mask = np.isfinite(t_all)
    t_demo = t_all[finite_mask]
    qm_demo = qm_all[finite_mask]
    qc_demo = qc_all[finite_mask]
    gp_demo = gp_all[finite_mask]
    gt_demo = gt_all[finite_mask]

    gap_report: dict[str, Any] = {
        "episode_id": ep_id_str,
        "runs_count": 0,
        "dropped_frames": 0,
        "total_grid_frames": 0,
        "drop_ratio": 0.0,
        "policy": str(gap_policy),
        "skipped": False,
    }
    skip_reason = ""
    rows: list[dict[str, Any]] = []
    img_dt_ms_vals: list[float] = []
    used_images: set[int] = set()
    image_times = np.asarray([t_query[i] for i in trimmed_indices], dtype=np.float64)

    def _append_row(t_state: float, img_i: int, dt_img_ms: float, t_action: float) -> None:
        st = _state_action_at(
            float(t_state), trace=trace, demo_t=t_demo, demo_q_meas=qm_demo,
            demo_q_cmd=qc_demo, demo_grip_pos=gp_demo, demo_grip_target=gt_demo,
            max_dt_s=max_dt_s,
        )
        if st is None:
            skip_counts["grid_gap"] += 1
            return
        act = _state_action_at(
            float(t_action), trace=trace, demo_t=t_demo, demo_q_meas=qm_demo,
            demo_q_cmd=qc_demo, demo_grip_pos=gp_demo, demo_grip_target=gt_demo,
            max_dt_s=max_dt_s,
        ) or st
        rows.append({
            "t": float(t_state),
            "state_q": st["q_meas"],
            "state_g": st["grip_pos"],
            "action_q": act["q_cmd"],
            "action_g": act["grip_target"],
            "image_i": int(img_i),
            "phase": str(phase_arr[img_i]),
            "dt_img_ms": float(dt_img_ms),
        })
        img_dt_ms_vals.append(float(dt_img_ms))

    cam_dt_stats: dict[str, Optional[float]] = {"cam_dt_p50_ms": None, "cam_dt_p95_ms": None, "cam_dt_max_ms": None}
    # 20261209-01 T4: clutch pauses segment the episode — each segment gets its
    # own uniform grid so the record-time hole never eats grid points.
    pauses = _clutch_pause_bounds(manifest)
    clutch_slip_rad = 0.0
    if resample_mode == "uniform":
        seg_positions = _segments_by_pauses(trimmed_indices, t_query, pauses)
        clutch_grip_slip_rad = 0.0
        if pauses and len(seg_positions) > 1:
            # Stillness check across each pause boundary: the clutch freezes the
            # follower while recording is paused, so q_meas must be continuous
            # across the stitched seam. A >0.03 rad joint (or >0.08 rad gripper)
            # jump means unrecorded motion (or a bad notes write) — reject
            # fail-closed under every policy.
            prev_seg: Optional[list[int]] = None
            for seg_pos_list in seg_positions:
                if prev_seg is not None:
                    q_a = np.asarray(q_meas_fallback[trimmed_indices[prev_seg[-1]]], dtype=np.float64)
                    q_b = np.asarray(q_meas_fallback[trimmed_indices[seg_pos_list[0]]], dtype=np.float64)
                    if np.all(np.isfinite(q_a)) and np.all(np.isfinite(q_b)):
                        clutch_slip_rad = max(clutch_slip_rad, float(np.max(np.abs(q_b - q_a))))
                    else:
                        clutch_slip_rad = float("inf")
                    g_a = float(grip_pos_fallback[trimmed_indices[prev_seg[-1]]])
                    g_b = float(grip_pos_fallback[trimmed_indices[seg_pos_list[0]]])
                    if math.isfinite(g_a) and math.isfinite(g_b):
                        clutch_grip_slip_rad = max(clutch_grip_slip_rad, abs(g_b - g_a))
                    else:
                        clutch_grip_slip_rad = float("inf")
                prev_seg = seg_pos_list
        if pauses:
            gap_report["clutch_slip_rad"] = float(clutch_slip_rad)
            gap_report["clutch_grip_slip_rad"] = float(clutch_grip_slip_rad)
        if clutch_slip_rad > 0.03 or clutch_grip_slip_rad > 0.08:
            rows = []
            skip_reason = "clutch_slip"
            gap_report["skipped"] = True
            print(
                f"[WARN][export_lerobot_dataset] episode={gap_report['episode_id']} "
                f"clutch_slip {clutch_slip_rad:.4f} rad > 0.03 / grip "
                f"{clutch_grip_slip_rad:.4f} rad > 0.08 — unrecorded motion "
                f"during clutch hold, rejecting episode",
                file=sys.stderr,
            )
        for seg_i, seg_pos_list in enumerate(seg_positions if (clutch_slip_rad <= 0.03 and clutch_grip_slip_rad <= 0.08) else []):
            seg_times = image_times[np.asarray(seg_pos_list, dtype=np.int64)]
            t_start = float(seg_times[0])
            t_end = float(seg_times[-1])
            if not (math.isfinite(t_start) and math.isfinite(t_end)) or t_end < t_start:
                raise ValueError("uniform resampling requires finite monotonic camera exposure times")
            t_grid = np.arange(t_start, t_end + 1e-9, period_s, dtype=np.float64)
            if len(t_grid) == 0:
                t_grid = np.asarray([t_start], dtype=np.float64)
            for k, t_g in enumerate(t_grid):
                pos = int(np.searchsorted(seg_times, t_g))
                candidates = []
                if pos < len(seg_times):
                    candidates.append(pos)
                if pos > 0:
                    candidates.append(pos - 1)
                if not candidates:
                    skip_counts["image_tolerance"] += 1
                    continue
                best_pos = min(candidates, key=lambda pp: abs(float(seg_times[pp]) - float(t_g)))
                dt_img_ms = abs(float(seg_times[best_pos]) - float(t_g)) * 1000.0
                if dt_img_ms > max_img_dt_ms + 1e-9:
                    skip_counts["image_tolerance"] += 1
                    continue
                img_i = trimmed_indices[seg_pos_list[best_pos]]
                if img_i in used_images:
                    # Never duplicate one exposure on adjacent grid points: reject
                    # the later grid point and count the would-have-been duplicate.
                    skip_counts["duplicate_image_frames"] += 1
                    continue
                used_images.add(img_i)
                is_last_grid = k == len(t_grid) - 1
                before_rows = len(rows)
                _append_row(float(t_g), img_i, dt_img_ms, float(t_g if is_last_grid else t_g + period_s))
                if len(rows) > before_rows:
                    rows[-1]["grid_k"] = int(k)
                    rows[-1]["seg_id"] = int(seg_i)
    elif resample_mode == "exposure_anchored":
        finite_img_times = image_times[np.isfinite(image_times)]
        if len(finite_img_times) >= 2:
            dts = np.diff(finite_img_times) * 1000.0
            dts = dts[np.isfinite(dts) & (dts > 0.0)]
            if len(dts):
                cam_dt_stats = {
                    "cam_dt_p50_ms": float(np.percentile(dts, 50)),
                    "cam_dt_p95_ms": float(np.percentile(dts, 95)),
                    "cam_dt_max_ms": float(np.max(dts)),
                }
                med_dt_s = float(np.median(dts)) / 1000.0
            else:
                med_dt_s = period_s
        else:
            med_dt_s = period_s
        source_fps = 1.0 / max(med_dt_s, 1e-6)
        step = max(1, int(round(source_fps / float(fps_eff))))
        anchor_positions = list(range(0, len(trimmed_indices), step))
        for pos in anchor_positions:
            img_i = trimmed_indices[pos]
            t_exp = float(t_query[img_i])
            if not math.isfinite(t_exp):
                skip_counts["image_tolerance"] += 1
                continue
            if img_i in used_images:
                skip_counts["duplicate_image_frames"] += 1
                continue
            used_images.add(img_i)
            is_last = pos == anchor_positions[-1]
            _append_row(t_exp, img_i, 0.0, t_exp if is_last else t_exp + period_s)
    else:
        raise ValueError(f"unsupported resample_mode {resample_mode!r}")

    if resample_mode == "uniform" and rows:
        # A rejected/tolerance-missing grid point must never be filled by an
        # older image; instead export only contiguous grid runs.  Choose the
        # longest run so observation timestamps remain exactly 1/fps apart.
        def _longest_run(seg_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, int]:
            seg_runs: list[list[dict[str, Any]]] = []
            cur_run: list[dict[str, Any]] = []
            last_k: Optional[int] = None
            for row in seg_rows:
                gk = int(row.get("grid_k", -1))
                if last_k is None or gk == last_k + 1:
                    cur_run.append(row)
                else:
                    seg_runs.append(cur_run)
                    cur_run = [row]
                last_k = gk
            if cur_run:
                seg_runs.append(cur_run)
            total = sum(len(r) for r in seg_runs)
            best = max(seg_runs, key=len) if seg_runs else []
            return best, len(seg_runs), total - len(best)

        if not pauses:
            best, n_runs, dropped = _longest_run(rows)
            total_rows = len(rows)
            drop_ratio = float(dropped) / float(max(total_rows, 1))
            gap_report.update({
                "runs_count": n_runs,
                "dropped_frames": int(dropped),
                "total_grid_frames": int(total_rows),
                "drop_ratio": round(drop_ratio, 6),
            })
            if dropped > 0 or n_runs > 1:
                skip_counts["grid_gap"] += int(dropped)
                print(
                    f"[WARN][export_lerobot_dataset] episode={gap_report['episode_id']} "
                    f"grid_gap runs={n_runs} dropped={dropped}/{total_rows} "
                    f"({drop_ratio * 100.0:.2f}%) policy={gap_policy}",
                    file=sys.stderr,
                )
                if gap_policy == "skip_episode" and drop_ratio > float(max_gap_drop_ratio):
                    rows = []
                    skip_reason = "grid_gap"
                    gap_report["skipped"] = True
                else:
                    rows = list(best)
            else:
                rows = list(best)
        else:
            # Clutch stitching: per-segment longest contiguous run, then concat
            # and re-stamp the exported timeline to a continuous k/fps grid.
            stitched: list[dict[str, Any]] = []
            dropped = 0
            n_runs = 0
            total_rows = len(rows)
            idx = 0
            while idx < len(rows):
                si = int(rows[idx].get("seg_id", 0))
                seg_rows: list[dict[str, Any]] = []
                while idx < len(rows) and int(rows[idx].get("seg_id", 0)) == si:
                    seg_rows.append(rows[idx])
                    idx += 1
                best, seg_run_count, seg_dropped = _longest_run(seg_rows)
                n_runs += seg_run_count
                dropped += seg_dropped
                stitched.extend(best)
            drop_ratio = float(dropped) / float(max(total_rows, 1))
            gap_report.update({
                "runs_count": n_runs,
                "dropped_frames": int(dropped),
                "total_grid_frames": int(total_rows),
                "drop_ratio": round(drop_ratio, 6),
                "clutch_segments_stitched": len({int(r.get("seg_id", 0)) for r in rows}),
            })
            if dropped > 0:
                skip_counts["grid_gap"] += int(dropped)
                print(
                    f"[WARN][export_lerobot_dataset] episode={gap_report['episode_id']} "
                    f"grid_gap runs={n_runs} dropped={dropped}/{total_rows} "
                    f"({drop_ratio * 100.0:.2f}%) policy={gap_policy} "
                    f"clutch_segments_stitched={gap_report['clutch_segments_stitched']}",
                    file=sys.stderr,
                )
                if gap_policy == "skip_episode" and drop_ratio > float(max_gap_drop_ratio):
                    rows = []
                    skip_reason = "grid_gap"
                    gap_report["skipped"] = True
                else:
                    rows = stitched
            else:
                rows = stitched
            # Re-stamp the stitched rows onto a continuous k/fps timeline: the
            # exported observation timestamps must be exactly 1/fps apart even
            # across clutch segment boundaries.
            if rows:
                t0_out = float(rows[0]["t"])
                for k_out, row_out in enumerate(rows):
                    row_out["t"] = t0_out + float(k_out) * period_s

    m_frames = len(rows)
    states = np.zeros((m_frames, 7), dtype=np.float32)
    actions = np.zeros((m_frames, 7), dtype=np.float32)
    for k, row in enumerate(rows):
        q_cur = np.asarray(row["state_q"], dtype=np.float64)
        q_next = np.asarray(row["action_q"], dtype=np.float64)
        states[k, :6] = q_cur.astype(np.float32)
        states[k, 6] = np.float32(row["state_g"])
        if action_mode == "abs_joint":
            actions[k, :6] = q_next.astype(np.float32)
        else:
            actions[k, :6] = (q_next - q_cur).astype(np.float32)
        actions[k, 6] = np.float32(row["action_g"])

    unique_ratio = (len({r["image_i"] for r in rows}) / float(m_frames)) if m_frames else 0.0
    dt_p95 = float(np.percentile(img_dt_ms_vals, 95)) if img_dt_ms_vals else None
    dt_max = float(np.max(img_dt_ms_vals)) if img_dt_ms_vals else None
    out = {
        "episode_dir": ep_path,
        "episode_id": ep_id_str,
        "task_mode": str(manifest.get("task_mode") or ""),
        "task": task_str,
        "states": states,
        "actions": actions,
        "wrist_paths": [wrist_resolved[r["image_i"]] for r in rows],
        "global_paths": [global_resolved[r["image_i"]] for r in rows],
        "phases": [r["phase"] for r in rows],
        "timestamps_mono": np.asarray([r["t"] for r in rows], dtype=np.float64),
        "dt_align_ms": img_dt_ms_vals,
        "frames_raw": int(n_frames),
        "frames_after_phase": int(sliced_count),
        "frames_valid": len(valid_indices),
        "frames_after_noop": m_frames,
        "skip_counts": skip_counts,
        "resample_mode": resample_mode,
        "grid_dt_ms": 1000.0 * period_s,
        "max_image_dt_ms": max_img_dt_ms,
        "dt_grid_img_p95_ms": dt_p95,
        "dt_grid_img_max_ms": dt_max,
        "duplicate_image_frames": int(skip_counts["duplicate_image_frames"]),
        "unique_image_ratio": float(unique_ratio),
        "gap_report": gap_report,
        "skip_reason": skip_reason,
        "action_semantics": "next_grid_q_cmd_at_t_plus_1_over_fps",
    }
    out.update(cam_dt_stats)
    return out


def align_episode_frames(
    ep_dir: Path | str,
    *,
    phases: Optional[Sequence[str]] = None,
    action_mode: str = "abs_joint",
    noop_joint_rad: float = 0.003,
    noop_grip_rad: float = 0.02,
    max_trace_dt_ms: float = 50.0,
    require_global: bool = False,
    task_template: str = DEFAULT_TASK_TEMPLATE,
    target_fps: Optional[float] = None,
    resample_mode: str = "uniform",
    trim_static_ends: bool = True,
    trim_pad_frames: int = 2,
    max_image_dt_ms: Optional[float] = None,
    gap_policy: str = "longest_run",
    max_gap_drop_ratio: float = 0.02,
    frame_range: Optional[tuple[int, int]] = None,
    task_override: Optional[str] = None,
    episode_id_override: Optional[str] = None,
) -> dict[str, Any]:
    """Align demo frames with 500 Hz ``trace.npz``, filter no-op steps, and build 7D state/action."""
    if action_mode not in ACTION_MODES:
        raise ValueError(f"action_mode must be one of {ACTION_MODES}, got {action_mode!r}")
    if float(noop_joint_rad) < 0.0 or not math.isfinite(float(noop_joint_rad)):
        raise ValueError(f"noop_joint_rad must be >= 0 and finite, got {noop_joint_rad!r}")
    if float(noop_grip_rad) < 0.0 or not math.isfinite(float(noop_grip_rad)):
        raise ValueError(f"noop_grip_rad must be >= 0 and finite, got {noop_grip_rad!r}")
    if float(max_trace_dt_ms) < 0.0 or not math.isfinite(float(max_trace_dt_ms)):
        raise ValueError(f"max_trace_dt_ms must be >= 0 and finite, got {max_trace_dt_ms!r}")
    if str(resample_mode) not in ("uniform", "exposure_anchored", "legacy_noop"):
        raise ValueError(f"resample_mode must be one of ('uniform','exposure_anchored','legacy_noop'), got {resample_mode!r}")
    if str(gap_policy) not in GAP_POLICIES:
        raise ValueError(f"gap_policy must be one of {GAP_POLICIES}, got {gap_policy!r}")
    if not math.isfinite(float(max_gap_drop_ratio)) or not (0.0 <= float(max_gap_drop_ratio) <= 1.0):
        raise ValueError(f"max_gap_drop_ratio must be finite in [0.0, 1.0], got {max_gap_drop_ratio!r}")
    if target_fps is not None:
        if isinstance(target_fps, bool) or not isinstance(target_fps, (int, float)) or not math.isfinite(float(target_fps)) or float(target_fps) <= 0.0:
            raise ValueError(f"target_fps must be positive finite or None, got {target_fps!r}")
    if isinstance(trim_pad_frames, bool) or not isinstance(trim_pad_frames, int) or not (0 <= trim_pad_frames <= 20):
        raise ValueError(f"trim_pad_frames must be int in [0, 20], got {trim_pad_frames!r}")
    if max_image_dt_ms is not None and (not math.isfinite(float(max_image_dt_ms)) or float(max_image_dt_ms) < 0.0):
        raise ValueError(f"max_image_dt_ms must be finite >= 0 or None, got {max_image_dt_ms!r}")

    ep_path = Path(ep_dir)
    manifest = json.loads((ep_path / "manifest.json").read_text(encoding="utf-8"))
    with np.load(str(ep_path / "demo_trajectory.npz"), allow_pickle=True) as traj:
        t_mono = np.asarray(traj["t_mono"], dtype=np.float64).ravel()
        n_frames = len(t_mono)
        t_cam = (
            np.asarray(traj["t_cam_mono"], dtype=np.float64).ravel()
            if "t_cam_mono" in traj
            else t_mono.copy()
        )
        t_query = np.where(np.isfinite(t_cam), t_cam, t_mono)
        q_meas = np.asarray(traj["q_meas"], dtype=np.float64)[:, :6].copy()
        q_cmd = (
            np.asarray(traj["q_cmd"], dtype=np.float64)[:, :6].copy()
            if "q_cmd" in traj
            else np.full((n_frames, 6), np.nan, dtype=np.float64)
        )
        grip_pos = np.asarray(traj["grip_pos"], dtype=np.float64).ravel().copy()
        grip_target = (
            np.asarray(traj["grip_target"], dtype=np.float64).ravel().copy()
            if "grip_target" in traj
            else np.full(n_frames, np.nan, dtype=np.float64)
        )
        grip_state = (
            [str(x) for x in traj["grip_state"]]
            if "grip_state" in traj
            else [""] * n_frames
        )
        phase_arr = (
            [str(x) for x in traj["phase"]]
            if "phase" in traj
            else ["motion"] * n_frames
        )
        wrist_files = [str(x) for x in traj["wrist_files"]]
        global_files = (
            [str(x) for x in traj["global_files"]]
            if "global_files" in traj
            else [""] * n_frames
        )
        dt_cam_q_ms = (
            np.asarray(traj["dt_cam_q_ms"], dtype=np.float64).ravel()
            if "dt_cam_q_ms" in traj
            else np.full(n_frames, np.nan, dtype=np.float64)
        )

    trace = _load_trace_columns(ep_path)
    max_dt_s = float(max_trace_dt_ms) / 1000.0
    trace_dt_ms = np.abs(dt_cam_q_ms).astype(np.float64, copy=True)

    if trace is not None:
        t_tr = trace["t"]
        has_qm = all(f"q_meas_{j}" in trace for j in range(6))
        has_qc = all(f"q_cmd_{j}" in trace for j in range(6))
        for i in range(n_frames):
            tq = float(t_query[i])
            if not math.isfinite(tq):
                continue
            if has_qm:
                qm_interp = [
                    _interp_trace_scalar(t_tr, trace[f"q_meas_{j}"], tq, max_dt_s)
                    for j in range(6)
                ]
                if all(v is not None for v in qm_interp):
                    q_meas[i] = np.asarray(qm_interp, dtype=np.float64)
                    if t_tr[0] <= tq <= t_tr[-1]:
                        trace_dt_ms[i] = 0.0
                    else:
                        trace_dt_ms[i] = min(abs(tq - float(t_tr[0])), abs(tq - float(t_tr[-1]))) * 1000.0
            if has_qc:
                qc_interp = [
                    _interp_trace_scalar(t_tr, trace[f"q_cmd_{j}"], tq, max_dt_s)
                    for j in range(6)
                ]
                if all(v is not None for v in qc_interp):
                    q_cmd[i] = np.asarray(qc_interp, dtype=np.float64)
            if "grip_pos" in trace:
                gp_i = _interp_trace_scalar(t_tr, trace["grip_pos"], tq, max_dt_s)
                if gp_i is not None:
                    grip_pos[i] = gp_i
            if "grip_target" in trace:
                gt_i = _interp_trace_scalar(t_tr, trace["grip_target"], tq, max_dt_s)
                if gt_i is not None:
                    grip_target[i] = gt_i

    phase_tokens = [tok.lower() for tok in _parse_csv_tokens(list(phases) if phases else None)]
    skip_counts = {
        "phase_filtered": 0,
        "nan_state": 0,
        "missing_wrist": 0,
        "missing_global": 0,
        "noop_filtered": 0,
    }

    if frame_range is not None:
        if len(frame_range) != 2:
            raise ValueError(f"frame_range must be (start_f, end_f), got {frame_range!r}")
        start_f, end_f = frame_range
        if (
            isinstance(start_f, bool) or isinstance(end_f, bool)
            or not isinstance(start_f, int) or not isinstance(end_f, int)
            or not (0 <= start_f < end_f <= n_frames)
        ):
            raise ValueError(f"invalid frame_range {frame_range!r} for n_frames={n_frames}")
        idx_iter = range(int(start_f), int(end_f))
        frames_raw_eff = int(end_f - start_f)
    else:
        idx_iter = range(n_frames)
        frames_raw_eff = int(n_frames)

    sliced_indices: list[int] = []
    for i in idx_iter:
        if phase_tokens and not _match_phase(phase_arr[i], phase_tokens):
            skip_counts["phase_filtered"] += 1
            continue
        sliced_indices.append(i)

    valid_indices: list[int] = []
    wrist_resolved: dict[int, Path] = {}
    global_resolved: dict[int, Optional[Path]] = {}
    for i in sliced_indices:
        if not (np.all(np.isfinite(q_meas[i])) and math.isfinite(float(grip_pos[i]))):
            skip_counts["nan_state"] += 1
            continue
        w_rel = wrist_files[i].strip() if i < len(wrist_files) else ""
        w_path = (ep_path / w_rel) if w_rel else None
        if w_path is None or not w_path.is_file():
            skip_counts["missing_wrist"] += 1
            continue
        g_rel = global_files[i].strip() if i < len(global_files) else ""
        g_path = (ep_path / g_rel) if g_rel else None
        g_ok = g_path is not None and g_path.is_file()
        if require_global and not g_ok:
            skip_counts["missing_global"] += 1
            continue
        wrist_resolved[i] = w_path
        global_resolved[i] = g_path if g_ok else None
        valid_indices.append(i)

    extra_meta = manifest.get("extra_meta") if isinstance(manifest.get("extra_meta"), dict) else {}
    task_text_meta = str(extra_meta.get("task_text") or "").strip()
    target_cls = str(manifest.get("target_class") or "").strip() or "object"
    task_ov_str = str(task_override).strip() if task_override is not None else ""
    task_str = task_ov_str or task_text_meta or (task_template.format(target_class=target_cls).strip() or "grasp object")
    ep_id_ov = str(episode_id_override).strip() if episode_id_override is not None else ""
    ep_id_eff = ep_id_ov or str(manifest.get("episode_id") or ep_path.name)

    if target_fps is not None and str(resample_mode) != "legacy_noop":
        return _build_resampled_alignment(
            ep_path=ep_path,
            manifest=manifest,
            valid_indices=valid_indices,
            sliced_count=len(sliced_indices),
            n_frames=frames_raw_eff,
            t_query=t_query,
            q_meas_fallback=q_meas,
            q_cmd_fallback=q_cmd,
            grip_pos_fallback=grip_pos,
            grip_target_fallback=grip_target,
            phase_arr=phase_arr,
            grip_state=grip_state,
            wrist_resolved=wrist_resolved,
            global_resolved=global_resolved,
            trace=trace,
            max_dt_s=max_dt_s,
            fps_eff=float(target_fps),
            resample_mode=str(resample_mode),
            trim_static_ends=bool(trim_static_ends),
            trim_pad_frames=int(trim_pad_frames),
            max_image_dt_ms=max_image_dt_ms,
            noop_joint_rad=float(noop_joint_rad),
            noop_grip_rad=float(noop_grip_rad),
            action_mode=action_mode,
            task_str=task_str,
            base_skip_counts=skip_counts,
            gap_policy=str(gap_policy),
            max_gap_drop_ratio=float(max_gap_drop_ratio),
            episode_id_eff=ep_id_eff,
        )

    kept_indices: list[int] = []
    last_kept: Optional[int] = None
    for pos, raw_i in enumerate(valid_indices):
        is_first = pos == 0
        is_last = pos == (len(valid_indices) - 1)
        if last_kept is None or is_first or is_last:
            keep = True
        else:
            gs_changed = grip_state[raw_i] != grip_state[last_kept]
            dq_max = float(np.max(np.abs(q_meas[raw_i] - q_meas[last_kept])))
            dg = abs(float(grip_pos[raw_i]) - float(grip_pos[last_kept]))
            keep = bool(gs_changed or dq_max >= noop_joint_rad or dg >= noop_grip_rad)
        if keep:
            kept_indices.append(raw_i)
            last_kept = raw_i
        else:
            skip_counts["noop_filtered"] += 1

    m_frames = len(kept_indices)
    states = np.zeros((m_frames, 7), dtype=np.float32)
    actions = np.zeros((m_frames, 7), dtype=np.float32)
    for k, idx_k in enumerate(kept_indices):
        q_cur = q_meas[idx_k]
        g_cur = float(grip_pos[idx_k])
        states[k, :6] = q_cur.astype(np.float32)
        states[k, 6] = np.float32(g_cur)

        src_idx = kept_indices[k + 1] if (k + 1) < m_frames else idx_k
        next_q = q_cmd[src_idx] if np.all(np.isfinite(q_cmd[src_idx])) else q_meas[src_idx]
        next_g = (
            float(grip_target[src_idx])
            if math.isfinite(float(grip_target[src_idx]))
            else float(grip_pos[src_idx])
        )
        if action_mode == "abs_joint":
            actions[k, :6] = next_q.astype(np.float32)
        else:
            actions[k, :6] = (next_q - q_cur).astype(np.float32)
        actions[k, 6] = np.float32(next_g)

    dt_vals = [float(trace_dt_ms[i]) for i in kept_indices if math.isfinite(float(trace_dt_ms[i]))]

    return {
        "episode_dir": ep_path,
        "episode_id": ep_id_eff,
        "task_mode": str(manifest.get("task_mode") or ""),
        "task": task_str,
        "states": states,
        "actions": actions,
        "wrist_paths": [wrist_resolved[i] for i in kept_indices],
        "global_paths": [global_resolved[i] for i in kept_indices],
        "phases": [phase_arr[i] for i in kept_indices],
        "timestamps_mono": t_query[kept_indices] if m_frames else np.zeros(0, dtype=np.float64),
        "dt_align_ms": dt_vals,
        "frames_raw": frames_raw_eff,
        "frames_after_phase": len(sliced_indices),
        "frames_valid": len(valid_indices),
        "frames_after_noop": m_frames,
        "skip_counts": skip_counts,
    }


def _load_rgb_image(
    path: Path,
    target_wh: Optional[tuple[int, int]] = None,
    *,
    crop_mode: str = "roi",
    roi_norm: Optional[tuple[float, float, float, float]] = None,
) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"failed to read image: {path}")
    return preprocess_vla_image(
        bgr,
        target_wh=target_wh,
        crop_mode=crop_mode,
        roi_norm=roi_norm,
        output_rgb=True,
    ).astype(np.uint8, copy=False)


def _probe_image_hw(path: Path, target_wh: Optional[tuple[int, int]]) -> tuple[int, int]:
    if target_wh is not None:
        return (target_wh[1], target_wh[0])
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"failed to probe image shape: {path}")
    return (int(img.shape[0]), int(img.shape[1]))


def _import_lerobot_dataset():
    try:
        from lerobot.datasets.dataset_metadata import CODEBASE_VERSION
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        print(
            "[Error] LeRobot dataset export requires the isolated 'rebot-vla' environment "
            "(missing lerobot[dataset] dependencies).\n"
            f"Run: /home/knox/miniforge3/envs/rebot-vla/bin/python {__file__} ...\n"
            f"Detail: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc
    return LeRobotDataset, str(CODEBASE_VERSION)


def export_dataset(
    input_dir: Path | str,
    out_dir: Path | str,
    *,
    repo_id: str = "local/rebot_grasp_v3",
    fps: int = 30,
    phases: Optional[Sequence[str]] = None,
    action_mode: str = "abs_joint",
    only_ok: bool = True,
    task_modes: Optional[Sequence[str]] = None,
    noop_joint_rad: float = 0.003,
    noop_grip_rad: float = 0.02,
    max_trace_dt_ms: float = 50.0,
    image_size: Optional[tuple[int, int]] = None,
    no_global: bool = False,
    require_global: bool = False,
    no_video: bool = False,
    overwrite: bool = False,
    task_template: str = DEFAULT_TASK_TEMPLATE,
    resample_mode: str = "uniform",
    trim_static_ends: bool = True,
    trim_pad_frames: int = 2,
    max_image_dt_ms: Optional[float] = None,
    split: str = "all",
    wrist_size: Optional[tuple[int, int]] = None,
    global_size: Optional[tuple[int, int]] = None,
    wrist_crop_mode: str = "center",
    global_crop_mode: str = "roi",
    wrist_roi: Optional[tuple[float, float, float, float]] = None,
    global_roi: Optional[tuple[float, float, float, float]] = (0.15, 0.20, 0.85, 0.90),
    gap_policy: str = "longest_run",
    max_gap_drop_ratio: float = 0.02,
    skip_handoff_fallback: bool = False,
) -> dict[str, Any]:
    """Export aligned episodes into a standard LeRobot v3.0 dataset on disk."""
    if no_global and require_global:
        raise ValueError("--no-global and --require-global are mutually exclusive")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(float(fps)):
        raise ValueError(f"fps must be finite positive, got {fps!r}")
    fps_int = max(1, int(round(float(fps))))
    if fps_int <= 0 or float(fps) <= 0.0:
        raise ValueError(f"fps must be > 0, got {fps!r}")

    LeRobotDataset, codebase_version = _import_lerobot_dataset()

    out_path = Path(out_dir)
    if out_path.exists():
        if overwrite:
            shutil.rmtree(out_path)
        else:
            raise FileExistsError(f"output directory already exists (pass --overwrite): {out_path}")

    if str(resample_mode) not in ("uniform", "exposure_anchored", "legacy_noop"):
        raise ValueError(f"resample_mode must be one of ('uniform','exposure_anchored','legacy_noop'), got {resample_mode!r}")
    if str(split) not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    if str(gap_policy) not in GAP_POLICIES:
        raise ValueError(f"gap_policy must be one of {GAP_POLICIES}, got {gap_policy!r}")
    if not math.isfinite(float(max_gap_drop_ratio)) or not (0.0 <= float(max_gap_drop_ratio) <= 1.0):
        raise ValueError(f"max_gap_drop_ratio must be finite in [0.0, 1.0], got {max_gap_drop_ratio!r}")
    ep_dirs = discover_episodes(input_dir, only_ok=only_ok, task_modes=task_modes, split=split)
    if not ep_dirs:
        raise ValueError(f"no eligible completed episodes found under {input_dir}")
    episodes_skipped_handoff = 0
    if skip_handoff_fallback:
        # 20261209-01 T4: episodes whose auto handoff solve fell back to ready
        # have non-uniform start poses — optional exclusion for VLA training.
        before = len(ep_dirs)
        ep_dirs = [d for d in ep_dirs if not _episode_handoff_fallback(d)]
        episodes_skipped_handoff = before - len(ep_dirs)
    if not ep_dirs:
        raise ValueError(f"no eligible completed episodes found under {input_dir}")
    specs = expand_episode_specs(ep_dirs, only_ok=only_ok)
    if not specs:
        raise ValueError(f"no eligible episodes or segments found under {input_dir}")

    pre_aligned = [
        align_episode_frames(
            spec["ep_dir"],
            phases=phases,
            action_mode=action_mode,
            noop_joint_rad=noop_joint_rad,
            noop_grip_rad=noop_grip_rad,
            max_trace_dt_ms=max_trace_dt_ms,
            require_global=require_global,
            task_template=task_template,
            target_fps=float(fps),
            resample_mode=resample_mode,
            trim_static_ends=trim_static_ends,
            trim_pad_frames=trim_pad_frames,
            max_image_dt_ms=max_image_dt_ms,
            gap_policy=str(gap_policy),
            max_gap_drop_ratio=float(max_gap_drop_ratio),
            frame_range=spec["frame_range"],
            task_override=spec["task_override"],
            episode_id_override=spec["episode_id_override"],
        )
        for spec in specs
    ]

    if no_global:
        include_global = False
    elif require_global:
        include_global = True
    else:
        include_global = any(
            g is not None for ep in pre_aligned if ep["frames_after_noop"] > 0 for g in ep["global_paths"]
        )
        if include_global:
            pre_aligned = [
                align_episode_frames(
                    spec["ep_dir"],
                    phases=phases,
                    action_mode=action_mode,
                    noop_joint_rad=noop_joint_rad,
                    noop_grip_rad=noop_grip_rad,
                    max_trace_dt_ms=max_trace_dt_ms,
                    require_global=True,
                    task_template=task_template,
                    target_fps=float(fps),
                    resample_mode=resample_mode,
                    trim_static_ends=trim_static_ends,
                    trim_pad_frames=trim_pad_frames,
                    max_image_dt_ms=max_image_dt_ms,
                    gap_policy=str(gap_policy),
                    max_gap_drop_ratio=float(max_gap_drop_ratio),
                    frame_range=spec["frame_range"],
                    task_override=spec["task_override"],
                    episode_id_override=spec["episode_id_override"],
                )
                for spec in specs
            ]

    kept_eps = [ep for ep in pre_aligned if ep["frames_after_noop"] >= 1]
    skipped_eps = len(specs) - len(kept_eps)
    if not kept_eps:
        raise ValueError("all discovered episodes had 0 frames after alignment/slicing")

    eff_wrist_size = wrist_size if wrist_size is not None else image_size
    eff_global_size = global_size if global_size is not None else (image_size if image_size is not None else wrist_size)
    h_w, w_w = _probe_image_hw(kept_eps[0]["wrist_paths"][0], eff_wrist_size)
    target_w_wh = (w_w, h_w)
    features: dict[str, dict[str, Any]] = {
        "observation.images.wrist": {
            "dtype": "image" if no_video else "video",
            "shape": (h_w, w_w, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"],
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"],
        },
    }
    target_g_wh: Optional[tuple[int, int]] = None
    if include_global:
        first_global = next(g for g in kept_eps[0]["global_paths"] if g is not None)
        h_g, w_g = _probe_image_hw(first_global, eff_global_size)
        target_g_wh = (w_g, h_g)
        features["observation.images.global"] = {
            "dtype": "image" if no_video else "video",
            "shape": (h_g, w_g, 3),
            "names": ["height", "width", "channels"],
        }

    ds = LeRobotDataset.create(
        repo_id=repo_id,
        root=out_path,
        fps=fps_int,
        robot_type="rebot_arm_rs_6dof",
        features=features,
        use_videos=not no_video,
        video_backend="pyav",
    )

    all_dt_ms: list[float] = []
    duplicate_image_frames = 0
    cam_dt_values: dict[str, list[float]] = {"cam_dt_p50_ms": [], "cam_dt_p95_ms": [], "cam_dt_max_ms": []}
    frames_raw = sum(int(ep["frames_raw"]) for ep in pre_aligned)
    frames_after_noop = 0
    for ep in kept_eps:
        all_dt_ms.extend(ep["dt_align_ms"])
        duplicate_image_frames += int(ep.get("duplicate_image_frames", 0) or 0)
        for ck in cam_dt_values:
            if ep.get(ck) is not None:
                cam_dt_values[ck].append(float(ep[ck]))
        m = int(ep["frames_after_noop"])
        frames_after_noop += m
        for k in range(m):
            frame: dict[str, Any] = {
                "observation.images.wrist": _load_rgb_image(
                    ep["wrist_paths"][k], target_w_wh,
                    crop_mode=wrist_crop_mode, roi_norm=wrist_roi,
                ),
                "observation.state": ep["states"][k],
                "action": ep["actions"][k],
                "task": ep["task"],
            }
            if include_global:
                frame["observation.images.global"] = _load_rgb_image(
                    ep["global_paths"][k], target_g_wh,
                    crop_mode=global_crop_mode, roi_norm=global_roi,
                )
            ds.add_frame(frame)
        ds.save_episode(parallel_encoding=False)
    ds.finalize()

    dt_p95 = float(np.percentile(all_dt_ms, 95)) if all_dt_ms else None
    summary = {
        "codebase_version": codebase_version,
        "repo_id": repo_id,
        "fps": fps_int,
        "action_mode": action_mode,
        "phases": list(phases or []),
        "include_global": bool(include_global),
        "use_videos": bool(not no_video),
        "episodes_discovered": len(ep_dirs),
        "episodes_exported": len(kept_eps),
        "segments_exported": sum(1 for spec in specs if spec["frame_range"] is not None),
        "episodes_skipped": int(skipped_eps),
        "episodes_skipped_handoff_fallback": int(episodes_skipped_handoff),
        "frames_raw": int(frames_raw),
        "frames_after_noop": int(frames_after_noop),
        "dt_align_p95_ms": dt_p95,
        "dt_grid_img_p95_ms": dt_p95,
        "dt_grid_img_max_ms": (float(np.max(all_dt_ms)) if all_dt_ms else None),
        "duplicate_image_frames": int(duplicate_image_frames),
        "action_semantics": "next_grid_q_cmd_at_t_plus_1_over_fps",
        "resample_mode": str(resample_mode),
        "grid_dt_ms": 1000.0 / float(fps),
        "max_image_dt_ms": (0.5 * 1000.0 / float(fps)) if max_image_dt_ms is None else float(max_image_dt_ms),
        "split_filter": str(split),
        "cv2_version": str(cv2.__version__),
        "wrist_preprocess": {
            "size": None if eff_wrist_size is None else [int(eff_wrist_size[0]), int(eff_wrist_size[1])],
            "crop_mode": str(wrist_crop_mode),
            "roi_norm": None if wrist_roi is None else [float(v) for v in wrist_roi],
        },
        "global_preprocess": {
            "size": None if eff_global_size is None else [int(eff_global_size[0]), int(eff_global_size[1])],
            "crop_mode": str(global_crop_mode),
            "roi_norm": None if global_roi is None else [float(v) for v in global_roi],
        },
        "cam_dt_p50_ms": (float(np.mean(cam_dt_values["cam_dt_p50_ms"])) if cam_dt_values["cam_dt_p50_ms"] else None),
        "cam_dt_p95_ms": (float(np.mean(cam_dt_values["cam_dt_p95_ms"])) if cam_dt_values["cam_dt_p95_ms"] else None),
        "cam_dt_max_ms": (float(np.max(cam_dt_values["cam_dt_max_ms"])) if cam_dt_values["cam_dt_max_ms"] else None),
        "feature_keys": list(features.keys()),
    }
    gap_reports = [ep.get("gap_report") for ep in pre_aligned if ep.get("gap_report") is not None]
    episodes_skipped_grid_gap = sum(1 for ep in pre_aligned if ep.get("skip_reason") == "grid_gap")
    gap_report_path = out_path / "export_gap_report.json"
    gap_summary = {
        "gap_policy": str(gap_policy),
        "max_gap_drop_ratio": float(max_gap_drop_ratio),
        "episodes_with_gaps": sum(
            1 for rep in gap_reports
            if int(rep.get("dropped_frames", 0) or 0) > 0
            or int(rep.get("runs_count", 0) or 0) > int(rep.get("clutch_segments_stitched", 1) or 1)
        ),
        "episodes_skipped_grid_gap": int(episodes_skipped_grid_gap),
        "episodes": gap_reports,
    }
    gap_report_path.write_text(
        json.dumps(gap_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary["gap_policy"] = str(gap_policy)
    summary["max_gap_drop_ratio"] = float(max_gap_drop_ratio)
    summary["episodes_skipped_grid_gap"] = int(episodes_skipped_grid_gap)
    summary["gap_report_path"] = str(gap_report_path)
    (out_path / "export_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _make_synthetic_episode(
    root: Path,
    ep_name: str,
    *,
    partial: bool = False,
    target_class: str = "red block",
    base_t: float = 100.0,
) -> dict[str, Any]:
    ep_dir = root / "20261202" / (f"{ep_name}.partial" if partial else ep_name)
    demo_dir = ep_dir / "demo_frames"
    demo_dir.mkdir(parents=True, exist_ok=True)

    # 500 Hz continuous trace covering [base_t - 0.1, base_t + 2.0].
    t_tr = np.arange(base_t - 0.1, base_t + 2.0 + 1e-9, 0.002, dtype=np.float64)
    n_tr = len(t_tr)
    cols = [
        "gen", "cb_ms",
        *[f"q_cmd_{i}" for i in range(6)],
        *[f"qd_cmd_{i}" for i in range(6)],
        *[f"q_meas_{i}" for i in range(6)],
        *[f"v_meas_{i}" for i in range(6)],
        *[f"tau_meas_{i}" for i in range(6)],
        "tau_ff_extra_0", "grip_pos", "grip_target", "grip_state",
    ]
    data = np.zeros((n_tr, len(cols)), dtype=np.float64)
    col_idx = {c: i for i, c in enumerate(cols)}

    # Synthetic trajectories: piecewise smooth functions of t.
    s = np.clip((t_tr - base_t) / 1.5, 0.0, 2.0)
    for j in range(6):
        q_val = 0.05 * (j + 1) + 0.15 * np.clip(s, 0.0, 1.0)
        qc_val = q_val + 0.004
        data[:, col_idx[f"q_meas_{j}"]] = q_val
        data[:, col_idx[f"q_cmd_{j}"]] = qc_val
    data[:, col_idx["grip_pos"]] = 5.0 - 3.2 * np.clip((s - 0.7) / 0.3, 0.0, 1.0)
    data[:, col_idx["grip_target"]] = np.where(s >= 0.7, 1.8, 5.0)
    np.savez_compressed(
        str(ep_dir / "trace.npz"),
        t=t_tr,
        data=data,
        cols=np.asarray(cols),
        marks=np.asarray(["[]"]),
        rate_hz=np.asarray([500.0]),
    )

    # Build camera samples with:
    # - 2 static idle frames in visual_servo (dq=0.0004 < 0.003 -> dropped except first)
    # - 4 gentle descend steps (0.0012 rad/step -> cumulative >= 0.003 preserves progress)
    # - 1 close_gripper frame with grip_state jump + NaN bad frame + post_grasp_lift tail
    specs = [
        (base_t + 0.0005, "visual_servo", "OPEN", False),
        (base_t + 0.0035, "visual_servo", "OPEN", False),   # static redundant
        (base_t + 0.0045, "visual_servo", "OPEN", False),   # static redundant
        (base_t + 0.3005, "c2_retarget_applied", "OPEN", False),
        (base_t + 0.3125, "descend", "OPEN", False),
        (base_t + 0.3245, "descend", "OPEN", False),
        (base_t + 0.3365, "descend", "OPEN", False),
        (base_t + 0.3485, "descend", "OPEN", False),
        (base_t + 0.3605, "descend", "OPEN", False),
        (base_t + 0.3725, "descend", "OPEN", False),
        (base_t + 0.3845, "descend", "OPEN", False),
        (base_t + 0.4505, "descend", "OPEN", True),         # intentionally NaN snapshot & out-of-trace
        (base_t + 1.0505, "close_gripper", "CLOSING", False),
        (base_t + 1.2505, "close_gripper", "HOLDING", False),
        (base_t + 1.4505, "post_grasp_lift", "HOLDING", False),
    ]
    n_d = len(specs)
    t_cam = np.zeros(n_d, dtype=np.float64)
    q_meas_d = np.zeros((n_d, 6), dtype=np.float64)
    q_cmd_d = np.zeros((n_d, 6), dtype=np.float64)
    grip_pos_d = np.zeros(n_d, dtype=np.float64)
    grip_tgt_d = np.zeros(n_d, dtype=np.float64)
    grip_state_d: list[str] = []
    phase_d: list[str] = []
    w_files: list[str] = []
    g_files: list[str] = []

    for i, (ts, ph, gs, is_nan) in enumerate(specs):
        t_cam[i] = ts
        phase_d.append(ph)
        grip_state_d.append(gs)
        # Intentionally store slightly stale snapshots in demo_trajectory.npz
        # so trace.npz 500 Hz interpolation accuracy is directly verifiable.
        if is_nan:
            t_cam[i] = base_t + 5.0  # outside trace range -> keeps NaN fail-closed
            q_meas_d[i] = np.nan
            q_cmd_d[i] = np.nan
            grip_pos_d[i] = np.nan
            grip_tgt_d[i] = np.nan
        else:
            q_meas_d[i] = -99.0
            q_cmd_d[i] = -99.0
            grip_pos_d[i] = -99.0
            grip_tgt_d[i] = 1.8 if ph == "close_gripper" else 5.0
        w_img = np.full((64, 64, 3), 40 + i * 10, dtype=np.uint8)
        g_img = np.full((64, 64, 3), 20 + i * 10, dtype=np.uint8)
        w_rel = f"demo_frames/wrist_{i:04d}.jpg"
        g_rel = f"demo_frames/global_{i:04d}.jpg"
        cv2.imwrite(str(ep_dir / w_rel), w_img)
        cv2.imwrite(str(ep_dir / g_rel), g_img)
        w_files.append(w_rel)
        g_files.append(g_rel)

    np.savez_compressed(
        str(ep_dir / "demo_trajectory.npz"),
        t_mono=t_cam,
        t_cam_mono=t_cam,
        t_q_mono=t_cam,
        dt_cam_q_ms=np.zeros(n_d, dtype=np.float64),
        q_meas=q_meas_d,
        q_cmd=q_cmd_d,
        qd_meas=np.zeros((n_d, 6), dtype=np.float64),
        tcp_mat4=np.repeat(np.eye(4)[None, :, :], n_d, axis=0),
        T_cam2base=np.repeat(np.eye(4)[None, :, :], n_d, axis=0),
        grip_pos=grip_pos_d,
        grip_target=grip_tgt_d,
        grip_state=np.asarray(grip_state_d),
        gripper_open=np.asarray([gs == "OPEN" for gs in grip_state_d], dtype=bool),
        phase=np.asarray(phase_d),
        wrist_files=np.asarray(w_files),
        depth_files=np.asarray([""] * n_d),
        global_files=np.asarray(g_files),
    )
    manifest = {
        "schema_version": "1.0",
        "episode_id": ep_name,
        "task_mode": "grasp",
        "target_class": target_class,
        "ok": True,
        "demo_trajectory_file": "demo_trajectory.npz",
        "demo_frame_count": n_d,
    }
    (ep_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return {"ep_dir": ep_dir, "t_tr": t_tr, "data": data, "col_idx": col_idx}


def run_selftest() -> int:
    """Verify alignment, no-op filtering, action modes, and (when available) LeRobot v3.0 roundtrip."""
    with tempfile.TemporaryDirectory(prefix="rebot_export_selftest_") as tmp:
        root = Path(tmp)
        raw_root = root / "raw"
        info0 = _make_synthetic_episode(raw_root, "ep_001", base_t=100.0)
        _make_synthetic_episode(raw_root, "ep_002", base_t=200.0, target_class="blue block")
        _make_synthetic_episode(raw_root, "ep_999", partial=True, base_t=300.0)

        eps = discover_episodes(raw_root)
        assert len(eps) == 2, f"expected 2 completed episodes (.partial skipped), got {len(eps)}"

        phases_a = ["visual_servo", "descend", "c2_retarget", "close_gripper"]
        al_abs = align_episode_frames(info0["ep_dir"], phases=phases_a, action_mode="abs_joint")
        al_del = align_episode_frames(info0["ep_dir"], phases=phases_a, action_mode="delta_joint")

        # Fail-closed NaN dropped & post_grasp_lift excluded cleanly.
        assert al_abs["skip_counts"]["nan_state"] == 1
        assert al_abs["skip_counts"]["phase_filtered"] == 1
        assert al_abs["skip_counts"]["noop_filtered"] >= 2
        assert "post_grasp_lift" not in al_abs["phases"]
        assert "c2_retarget_applied" in al_abs["phases"]
        assert "close_gripper" in al_abs["phases"]
        assert np.all(np.isfinite(al_abs["states"]))
        assert np.all(np.isfinite(al_abs["actions"]))

        # Verify 500 Hz linear interpolation precision (< 1e-6).
        t0 = float(al_abs["timestamps_mono"][0])
        s0 = min(max((t0 - 100.0) / 1.5, 0.0), 1.0)
        q0_expected = np.array([0.05 * (j + 1) + 0.15 * s0 for j in range(6)], dtype=np.float32)
        err_interp = float(np.max(np.abs(al_abs["states"][0, :6] - q0_expected)))
        assert err_interp < 1e-6, f"trace interp error {err_interp}"

        # Verify no-op filtering kept gentle descend progress + grip_state transition.
        assert sum(1 for p in al_abs["phases"] if p == "descend") >= 2
        # Verify abs_joint vs delta_joint mathematical equivalence & last frame self-pairing.
        for k in range(al_abs["frames_after_noop"]):
            expected_delta = al_abs["actions"][k, :6] - al_abs["states"][k, :6]
            assert float(np.max(np.abs(al_del["actions"][k, :6] - expected_delta))) < 1e-5
            assert abs(float(al_del["actions"][k, 6]) - float(al_abs["actions"][k, 6])) < 1e-6
        last_k = al_abs["frames_after_noop"] - 1
        assert abs(float(al_abs["actions"][last_k, 0] - al_abs["states"][last_k, 0]) - 0.004) < 1e-4

        al2 = align_episode_frames(eps[1], phases=phases_a, action_mode="abs_joint")
        expected_total = al_abs["frames_after_noop"] + al2["frames_after_noop"]
        al_uniform = align_episode_frames(
            info0["ep_dir"], phases=phases_a, action_mode="abs_joint",
            target_fps=15.0, resample_mode="uniform",
        )
        if al_uniform["frames_after_noop"] >= 2:
            dt_grid = np.diff(al_uniform["timestamps_mono"])
            assert np.all(np.abs(dt_grid - 1.0 / 15.0) < 1e-6), dt_grid
        assert al_uniform["max_image_dt_ms"] <= (0.5 * 1000.0 / 15.0) + 1e-9
        assert al_uniform["action_semantics"] == "next_grid_q_cmd_at_t_plus_1_over_fps"

        # 20261208-01 T2: a uniform-grid hole is explicit metadata/policy, never
        # silent longest-run truncation.  longest_run remains the compatibility
        # fallback; skip_episode is the strict production export policy.
        gap_info = _make_synthetic_episode(raw_root, "ep_gap", base_t=400.0)
        gap_npz = gap_info["ep_dir"] / "demo_trajectory.npz"
        with np.load(str(gap_npz), allow_pickle=True) as z:
            gap_payload = {k: z[k] for k in z.files}
        n_gap = len(gap_payload["t_cam_mono"])
        slots = np.array([0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18][:n_gap], dtype=np.float64)
        if len(slots) < n_gap:
            slots = np.concatenate([slots, slots[-1] + 1 + np.arange(n_gap - len(slots))])
        t_gap = 400.0 + slots / 30.0
        gap_payload["t_mono"] = t_gap
        gap_payload["t_cam_mono"] = t_gap
        gap_payload["t_q_mono"] = t_gap
        np.savez_compressed(str(gap_npz), **gap_payload)
        al_gap_long = align_episode_frames(
            gap_info["ep_dir"], target_fps=30.0, resample_mode="uniform", gap_policy="longest_run",
        )
        al_gap_skip = align_episode_frames(
            gap_info["ep_dir"], target_fps=30.0, resample_mode="uniform",
            gap_policy="skip_episode", max_gap_drop_ratio=0.02,
        )
        assert al_gap_long["frames_after_noop"] > 0
        assert str(al_gap_long.get("skip_reason") or "") == ""
        assert al_gap_skip["frames_after_noop"] == 0
        assert str(al_gap_skip.get("skip_reason")) == "grid_gap"
        assert bool(al_gap_skip["gap_report"]["skipped"])
        assert int(al_gap_skip["gap_report"]["dropped_frames"]) >= 3

        # Optional live LeRobot v3.0 roundtrip when running inside rebot-vla.
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: F401
            has_lerobot_ds = True
        except Exception:
            has_lerobot_ds = False

        if has_lerobot_ds:
            out_ds_dir = root / "lerobot_v3_out"
            summary = export_dataset(
                raw_root,
                out_ds_dir,
                repo_id="local/rebot_selftest",
                fps=15,
                phases=phases_a,
                action_mode="abs_joint",
                no_video=False,
            )
            assert summary["codebase_version"] == "v3.0"
            assert summary["episodes_exported"] == 2
            assert summary["frames_after_noop"] > 0
            assert summary["action_semantics"] == "next_grid_q_cmd_at_t_plus_1_over_fps"
            assert summary["max_image_dt_ms"] <= (0.5 * 1000.0 / 15.0) + 1e-9
            ds_read = LeRobotDataset("local/rebot_selftest", root=out_ds_dir, video_backend="pyav")
            cb_ver = getattr(getattr(ds_read.meta, "info", None), "codebase_version", None)
            if cb_ver is None and hasattr(ds_read.meta, "info"):
                cb_ver = ds_read.meta.info.get("codebase_version")
            assert cb_ver == "v3.0", f"expected codebase_version v3.0, got {cb_ver!r}"
            assert len(ds_read) == summary["frames_after_noop"]
            item0 = ds_read[0]
            assert tuple(item0["observation.state"].shape) == (7,)
            assert tuple(item0["action"].shape) == (7,)
            assert "observation.images.wrist" in item0
            assert "observation.images.global" in item0
            print(
                f"SELFTEST PASS (rebot-vla full LeRobot v3.0 MP4 roundtrip: "
                f"episodes=2 frames={len(ds_read)} version={cb_ver})"
            )
        else:
            print(
                f"SELFTEST PASS (rebot offline core: episodes=2 frames={expected_total}, "
                f"interp_err={err_interp:.2e})"
            )
    return 0


def parse_roi_norm(spec: Optional[str]) -> Optional[tuple[float, float, float, float]]:
    if spec is None or not str(spec).strip():
        return None
    parts = [float(v.strip()) for v in str(spec).split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI must be x0,y0,x1,y1, got {spec!r}")
    vals = tuple(float(v) for v in parts)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"ROI values must be finite, got {spec!r}")
    return vals  # type: ignore[return-value]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export rebotRS episodes to LeRobot v3.0 format.")
    p.add_argument("--selftest", action="store_true", help="run offline synthetic self-test")
    p.add_argument("--input", default=str(DATASETS_ROOT / "grasp_episodes"), help="raw episodes root")
    p.add_argument("--out", default=str(DATASETS_ROOT / "lerobot_v3"), help="output LeRobot dataset root")
    p.add_argument("--repo-id", default="local/rebot_grasp_v3", help="dataset repo_id metadata")
    p.add_argument("--fps", type=int, default=30, help="integer dataset FPS for LeRobot v3.0")
    p.add_argument("--phases", default="", help="comma-separated phase prefix filter (empty=all)")
    p.add_argument("--action-mode", choices=ACTION_MODES, default="abs_joint", help="7D action mapping")
    p.add_argument("--only-ok", action=argparse.BooleanOptionalAction, default=True, help="export only manifest ok=True episodes")
    p.add_argument("--task-modes", default="", help="comma-separated task_mode filter (e.g. grasp,place_teach)")
    p.add_argument("--noop-joint-rad", type=float, default=0.003, help="anchor-cumulative min arm delta (rad)")
    p.add_argument("--noop-grip-rad", type=float, default=0.02, help="anchor-cumulative min gripper delta (rad)")
    p.add_argument("--max-trace-dt-ms", type=float, default=50.0, help="max trace extrapolation slack (ms)")
    p.add_argument("--image-size", default=None, help="legacy shared output size WxH or square N")
    p.add_argument("--wrist-size", default="320x240", help="wrist output size WxH, N, or 'native'")
    p.add_argument("--global-size", default="320x240", help="global output size WxH, N, or 'native'")
    p.add_argument("--wrist-crop-mode", choices=("roi", "center", "stretch"), default="center")
    p.add_argument("--global-crop-mode", choices=("roi", "center", "stretch"), default="roi")
    p.add_argument("--wrist-roi", default=None, help="normalized x0,y0,x1,y1 wrist crop ROI")
    p.add_argument("--global-roi", default="0.15,0.20,0.85,0.90", help="normalized x0,y0,x1,y1 global fisheye ROI")
    p.add_argument("--resample-mode", choices=("uniform", "exposure_anchored", "legacy_noop"), default="uniform")
    p.add_argument("--gap-policy", choices=GAP_POLICIES, default="longest_run", help="uniform grid-gap episode policy")
    p.add_argument("--skip-handoff-fallback", action="store_true", help="skip episodes whose auto handoff fell back to ready (non-uniform start pose)")
    p.add_argument("--max-gap-drop-ratio", type=float, default=0.02, help="skip_episode drop ratio threshold")
    p.add_argument("--max-image-dt-ms", type=float, default=None, help="grid-to-image tolerance (default 0.5/fps)")
    p.add_argument("--trim-static-ends", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--trim-pad-frames", type=int, default=2)
    p.add_argument("--split", choices=VALID_SPLITS, default="train")
    p.add_argument("--no-global", action="store_true", help="omit observation.images.global even if recorded")
    p.add_argument("--require-global", action="store_true", help="skip frames/episodes without global images")
    p.add_argument("--no-video", action="store_true", help="write PNG images instead of MP4 videos")
    p.add_argument("--overwrite", action="store_true", help="remove existing output directory before export")
    p.add_argument("--task-template", default=DEFAULT_TASK_TEMPLATE, help="task prompt template using {target_class}")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()
    summary = export_dataset(
        args.input,
        args.out,
        repo_id=args.repo_id,
        fps=args.fps,
        phases=_parse_csv_tokens(args.phases),
        action_mode=args.action_mode,
        only_ok=bool(args.only_ok),
        task_modes=_parse_csv_tokens(args.task_modes),
        noop_joint_rad=float(args.noop_joint_rad),
        noop_grip_rad=float(args.noop_grip_rad),
        max_trace_dt_ms=float(args.max_trace_dt_ms),
        image_size=parse_image_size(args.image_size),
        no_global=bool(args.no_global),
        require_global=bool(args.require_global),
        no_video=bool(args.no_video),
        overwrite=bool(args.overwrite),
        task_template=str(args.task_template),
        resample_mode=str(args.resample_mode),
        trim_static_ends=bool(args.trim_static_ends),
        trim_pad_frames=int(args.trim_pad_frames),
        max_image_dt_ms=args.max_image_dt_ms,
        split=str(args.split),
        wrist_size=parse_image_size(args.wrist_size),
        global_size=parse_image_size(args.global_size),
        wrist_crop_mode=str(args.wrist_crop_mode),
        global_crop_mode=str(args.global_crop_mode),
        wrist_roi=parse_roi_norm(args.wrist_roi),
        global_roi=parse_roi_norm(args.global_roi),
        gap_policy=str(args.gap_policy),
        max_gap_drop_ratio=float(args.max_gap_drop_ratio),
        skip_handoff_fallback=bool(args.skip_handoff_fallback),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
