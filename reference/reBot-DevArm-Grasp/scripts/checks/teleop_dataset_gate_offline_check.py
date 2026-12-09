#!/usr/bin/env python3
"""Offline 8-point quality gate for teleop VLA episodes (pure npz/trace; no hardware)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import yaml

DEVARM_ROOT = Path(__file__).resolve().parents[2]
if str(DEVARM_ROOT) not in sys.path:
    sys.path.insert(0, str(DEVARM_ROOT))


def _finite_time_vector(demo: Any) -> np.ndarray:
    t_cam = np.asarray(demo["t_cam_mono"], dtype=np.float64).ravel() if "t_cam_mono" in demo else np.zeros(0)
    t_mono = np.asarray(demo["t_mono"], dtype=np.float64).ravel() if "t_mono" in demo else np.zeros(0)
    if len(t_cam) and np.all(np.isfinite(t_cam)):
        return t_cam
    return t_mono


def _discover_episodes(root: Path) -> list[Path]:
    if (root / "manifest.json").is_file() and (root / "demo_trajectory.npz").is_file():
        return [root]
    out = []
    for mp in sorted(root.rglob("manifest.json")):
        ep = mp.parent
        if ep.name.endswith(".partial") or not (ep / "demo_trajectory.npz").is_file():
            continue
        out.append(ep)
    return out


def _grid_gap_metrics(t: np.ndarray, fps: float) -> tuple[int, float]:
    if len(t) < 2:
        return 0, 0.0
    period = 1.0 / float(fps)
    dt = np.diff(t)
    gaps = dt > 1.25 * period
    dropped = int(np.sum(np.maximum(np.round(dt[gaps] / period) - 1.0, 1.0))) if np.any(gaps) else 0
    ratio = float(dropped) / float(max(len(t) + dropped, 1))
    return dropped, ratio


def _clutch_pause_bounds(manifest: dict[str, Any]) -> list[tuple[float, float]]:
    """Normalized [(start_mono, end_mono)] clutch pause windows from notes.

    Mirrors export_lerobot_dataset._clutch_pause_bounds — kept local so this
    gate stays self-contained (the exporter import is optional/lazy).
    """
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


def _clutch_segments(t: np.ndarray, pauses: Sequence[tuple[float, float]]) -> list[np.ndarray]:
    """Split the frame time vector into per-segment arrays at pause boundaries."""
    return [t[idx] for idx in _clutch_segment_indices(t, pauses)]


def _clutch_segment_indices(t: np.ndarray, pauses: Sequence[tuple[float, float]]) -> list[np.ndarray]:
    """Frame-index groups per recorded segment (pauses excluded).

    20261209-01 T5: per-segment stats (j1_freeze / wrist_jump) must use these
    index groups — the leader<->q_cmd mapping legitimately jumps across a
    pause boundary (stored clutch offset), so a whole-array diff false-flags.
    """
    if not pauses or len(t) == 0:
        return [np.arange(len(t), dtype=np.int64)] if len(t) else []
    segs: list[list[int]] = [[]]
    bi = 0
    for i, tv in enumerate(t):
        tf = float(tv)
        while bi < len(pauses) and math.isfinite(tf) and tf >= pauses[bi][1]:
            bi += 1
            if segs[-1]:
                segs.append([])
        # A frame timestamped inside a pause window should not exist; drop it.
        if bi < len(pauses) and math.isfinite(tf) and pauses[bi][0] < tf < pauses[bi][1]:
            continue
        segs[-1].append(i)
    return [np.asarray(s, dtype=np.int64) for s in segs if s]


def _clutch_boundary_slip_rad(
    t: np.ndarray,
    q_cmd: np.ndarray,
    pauses: Sequence[tuple[float, float]],
) -> float:
    """Max |q_cmd| discontinuity straddling each pause boundary (rad).

    The clutch freezes the follower for the whole pause, so the recorded
    commands must be continuous across the stitched seam. A >0.03 rad jump
    means unrecorded motion happened while the record gate was closed.
    """
    if not pauses or len(t) < 2 or q_cmd is None or q_cmd.ndim != 2 or q_cmd.shape[0] != len(t):
        return 0.0
    slip = 0.0
    for a, b in pauses:
        idx_after = int(np.searchsorted(t, b, side="left"))
        if idx_after <= 0 or idx_after >= len(t):
            continue
        # The straddling pair: last recorded frame before the resume frame.
        if not (float(t[idx_after - 1]) < b):
            continue
        q_a = np.asarray(q_cmd[idx_after - 1], dtype=np.float64)
        q_b = np.asarray(q_cmd[idx_after], dtype=np.float64)
        if np.all(np.isfinite(q_a)) and np.all(np.isfinite(q_b)):
            slip = max(slip, float(np.max(np.abs(q_b - q_a))))
        else:
            slip = float("inf")
    return slip


def _clutch_boundary_grip_slip_rad(
    t: np.ndarray,
    grip_pos: np.ndarray,
    pauses: Sequence[tuple[float, float]],
) -> float:
    """Max |grip_pos| discontinuity straddling each pause boundary (rad).

    Taskbook 20261209-01 T5: the gripper channel must also be still across the
    stitched seam (<=0.08 rad) — the 6-axis 0.03 rad check does not cover it.
    Checked on the *measured* channel (grip_pos): a commanded-target step at
    resume is legitimately recorded in the post-pause frame, while a measured
    jump means the gripper moved during the unrecorded hole.
    """
    if not pauses or len(t) < 2 or grip_pos is None or len(grip_pos) != len(t):
        return 0.0
    gt = np.asarray(grip_pos, dtype=np.float64).ravel()
    slip = 0.0
    for a, b in pauses:
        idx_after = int(np.searchsorted(t, b, side="left"))
        if idx_after <= 0 or idx_after >= len(t):
            continue
        if not (float(t[idx_after - 1]) < b):
            continue
        g_a, g_b = float(gt[idx_after - 1]), float(gt[idx_after])
        if math.isfinite(g_a) and math.isfinite(g_b):
            slip = max(slip, abs(g_b - g_a))
        else:
            slip = float("inf")
    return slip


def _trace_acc_metrics(
    ep: Path,
    amax: np.ndarray,
    *,
    t_bounds: Optional[tuple[float, float]] = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"available": False, "p999": [], "passed": False}
    tp = ep / "trace.npz"
    if not tp.is_file():
        return out
    with np.load(str(tp), allow_pickle=True) as tr:
        cols = [str(c) for c in tr["cols"]]
        need = [f"q_cmd_{j}" for j in range(6)]
        if not all(c in cols for c in need):
            return out
        T = np.asarray(tr["t"], dtype=np.float64).ravel()
        data_raw = tr["data"]
        is_f32 = data_raw.dtype == np.float32
        data = np.asarray(data_raw, dtype=np.float64)
        q = np.stack([data[:, cols.index(c)] for c in need], axis=1)
    if t_bounds is not None and len(T):
        mask_t = (T >= float(t_bounds[0]) - 0.05) & (T <= float(t_bounds[1]) + 0.05)
        T = T[mask_t]
        q = q[mask_t]
    if is_f32:
        T = T[::5]
        q = q[::5]
    if len(T) < 4:
        return out
    dt = np.diff(T)
    ok = ((dt > 0.008) & (dt < 0.012)) if is_f32 else ((dt > 0.0015) & (dt < 0.0025))
    v = np.diff(q, axis=0) / dt[:, None]
    a = np.abs(np.diff(v, axis=0)) / dt[1:, None]
    keep = ok[1:] & ok[:-1]
    a = a[keep]
    if len(a) == 0 or not np.all(np.isfinite(a)):
        return out
    p999 = np.percentile(a, 99.9, axis=0)
    out.update({
        "available": True,
        "p999": [float(x) for x in p999],
        "passed": bool(np.all(p999 <= 1.05 * amax)),
    })
    return out


def _j1_freeze_count(q_cmd: np.ndarray, leader_raw: np.ndarray) -> int:
    if len(q_cmd) < 2 or leader_raw.ndim != 2 or leader_raw.shape[0] != q_cmd.shape[0] or leader_raw.shape[1] < 1:
        return 10**9
    frozen = 0
    run = 0
    lead_acc = 0.0
    for k in range(1, len(q_cmd)):
        if abs(float(q_cmd[k, 0] - q_cmd[k - 1, 0])) < 1e-7:
            run += 1
            lead_acc += float(leader_raw[k, 0] - leader_raw[k - 1, 0])
        else:
            if run >= 5 and abs(lead_acc) > 0.5:
                frozen += 1
            run = 0
            lead_acc = 0.0
    if run >= 5 and abs(lead_acc) > 0.5:
        frozen += 1
    return int(frozen)


def _wrist_jump_count(t: np.ndarray, q_cmd: np.ndarray, grip_target: np.ndarray) -> int:
    if len(t) < 2 or len(q_cmd) != len(t) or len(grip_target) != len(t):
        return 10**9
    wj = np.abs(np.diff(q_cmd[:, 3:6], axis=0)).max(axis=1)
    jump_idx = np.flatnonzero(wj >= math.radians(3.0))
    if len(jump_idx) == 0:
        return 0
    dgt = np.abs(np.diff(grip_target))
    grip_idx = np.flatnonzero(dgt > 0.03)
    if len(grip_idx) == 0:
        return 0
    count = 0
    for ji in jump_idx:
        tj = float(t[ji + 1])
        if np.any(np.abs(t[grip_idx + 1] - tj) <= 0.3):
            count += 1
    return int(count)


def _count_gripper_cycles(
    gt: np.ndarray,
    *,
    min_swing_rad: float = 1.0,
    close_ref_rad: float = 1.2,
) -> tuple[int, int]:
    """Count close and open transitions by relative extremum swing (>= min_swing_rad)."""
    vals = [float(v) for v in gt if math.isfinite(float(v))]
    if not vals:
        return 0, 0
    is_open = bool(vals[0] >= close_ref_rad)
    ext = vals[0]
    closes = 0
    opens = 0
    for v in vals[1:]:
        if is_open:
            if v > ext:
                ext = v
            elif ext - v >= min_swing_rad:
                closes += 1
                is_open = False
                ext = v
        else:
            if v < ext:
                ext = v
            elif v - ext >= min_swing_rad:
                opens += 1
                is_open = True
                ext = v
    return int(closes), int(opens)


def check_episode(
    ep: Path,
    *,
    min_fps: float = 29.5,
    max_fps: float = 30.5,
    cfg: Optional[dict[str, Any]] = None,
    frame_range: Optional[tuple[int, int]] = None,
) -> dict[str, Any]:
    failed: list[str] = []
    metrics: dict[str, Any] = {}
    try:
        manifest = json.loads((ep / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        manifest = {}
    try:
        demo_cm = np.load(str(ep / "demo_trajectory.npz"), allow_pickle=True)
        demo = {k: demo_cm[k] for k in demo_cm.files}
    except Exception as exc:
        return {"episode_id": ep.name, "passed": False, "failed_checks": ["load_demo"], "metrics": {"error": str(exc)}}

    t_full = _finite_time_vector(demo)
    n_full = len(t_full)
    if frame_range is not None:
        if len(frame_range) != 2:
            raise ValueError(f"frame_range must be (start_f, end_f), got {frame_range!r}")
        start_f, end_f = frame_range
        if (
            isinstance(start_f, bool) or isinstance(end_f, bool)
            or not isinstance(start_f, int) or not isinstance(end_f, int)
            or not (0 <= start_f < end_f <= n_full)
        ):
            raise ValueError(f"invalid frame_range {frame_range!r} for n_frames={n_full}")
        metrics["frame_range"] = [int(start_f), int(end_f)]
        sl = slice(start_f, end_f)
    else:
        sl = slice(None)

    t = t_full[sl]
    n = len(t)
    # 20261209-01 T5: clutch pauses are intentional record holes — compute fps
    # and grid-gap metrics strictly inside each recorded segment.
    pauses = _clutch_pause_bounds(manifest)
    segs = _clutch_segments(t, pauses)
    if pauses:
        metrics["clutch_segments"] = len(segs)
        tot_intervals = sum(max(len(s) - 1, 0) for s in segs)
        tot_dur = sum(float(s[-1] - s[0]) for s in segs if len(s) >= 2)
        fps = float(tot_intervals / max(tot_dur, 1e-6)) if tot_dur > 0.0 else 0.0
    else:
        dur = float(t[-1] - t[0]) if n >= 2 else 0.0
        fps = float((n - 1) / max(dur, 1e-6)) if n >= 2 else 0.0
    fps_ok = bool(min_fps <= fps <= max_fps)
    metrics["fps"] = fps
    if not fps_ok:
        failed.append("fps_ok")

    if pauses:
        dropped = 0
        total_frames = sum(len(s) for s in segs)
        for s in segs:
            d_s, _ = _grid_gap_metrics(s, 30.0)
            dropped += d_s
        gap_ratio = float(dropped) / float(max(total_frames + dropped, 1))
    else:
        dropped, gap_ratio = _grid_gap_metrics(t, 30.0)
    try:
        wf = demo.get("wrist_files")
        first_wf_idx = frame_range[0] if frame_range is not None else 0
        has_png = bool(
            wf is not None and len(wf) > first_wf_idx and str(wf[first_wf_idx])
            and (ep / str(wf[first_wf_idx])).is_file()
        )
    except Exception:
        has_png = False
    if has_png:
        try:
            from scripts.analysis.export_lerobot_dataset import align_episode_frames
            al = align_episode_frames(
                ep, target_fps=30.0, resample_mode="uniform", gap_policy="skip_episode",
                frame_range=frame_range,
            )
            rep = al.get("gap_report") or {}
            if rep:
                dropped = int(rep.get("dropped_frames", dropped) or 0)
                gap_ratio = float(rep.get("drop_ratio", gap_ratio) or 0.0)
            if str(al.get("skip_reason") or "") == "grid_gap" and dropped == 0:
                dropped = 1
        except Exception:
            pass
    metrics["grid_dropped_frames"] = int(dropped)
    metrics["grid_drop_ratio"] = float(gap_ratio)
    if dropped != 0:
        failed.append("no_grid_gap")

    tc = (cfg or {}).get("teleop") or {}
    aa = float(tc.get("max_joint_acc_arm", 5.5) or 5.5)
    aw = float(tc.get("max_joint_acc_wrist", 7.0) or 7.0)
    amax = np.asarray([aa, aa, aa, aw, aw, aw], dtype=np.float64)
    t_bounds = (float(t[0]), float(t[-1])) if (frame_range is not None and n >= 2) else None
    acc = _trace_acc_metrics(ep, amax, t_bounds=t_bounds)
    metrics["rt_acc_p999"] = acc.get("p999")
    if not acc.get("passed"):
        failed.append("rt_acc_ok")

    try:
        q_cmd = np.asarray(demo["q_cmd"], dtype=np.float64)[sl, :6]
        leader = np.asarray(demo["leader_raw"], dtype=np.float64)
        if leader.ndim == 1:
            leader = leader.reshape(-1, 7)
        leader = leader[sl]
    except Exception:
        q_cmd = np.zeros((0, 6))
        leader = np.zeros((0, 7))
    try:
        gt = np.asarray(demo["grip_target"], dtype=np.float64).ravel()[sl]
    except Exception:
        gt = np.zeros(0)
    try:
        gp = np.asarray(demo["grip_pos"], dtype=np.float64).ravel()[sl]
    except Exception:
        gp = np.zeros(0)

    # 20261209-01 T5: segment-level stats — compute strictly inside each
    # recorded segment and sum (pause-boundary leader re-anchoring is legit).
    seg_idx = _clutch_segment_indices(t, pauses)
    j1f = sum(
        _j1_freeze_count(q_cmd[idx], leader[idx]) for idx in seg_idx if len(idx) >= 2
    ) if len(q_cmd) >= 2 else (10**9 if len(t) else 0)
    metrics["j1_freeze_count"] = int(j1f)
    if j1f != 0:
        failed.append("j1_zero_freeze")

    if pauses:
        slip = _clutch_boundary_slip_rad(t, q_cmd, pauses)
        metrics["clutch_slip_rad"] = float(slip)
        if slip > 0.03:
            failed.append("clutch_still")
        gslip = _clutch_boundary_grip_slip_rad(t, gp, pauses)
        metrics["clutch_grip_slip_rad"] = float(gslip)
        if gslip > 0.08:
            failed.append("clutch_grip_still")

    em = manifest.get("extra_meta") if isinstance(manifest.get("extra_meta"), dict) else {}
    episode_scope = str(em.get("episode_scope") or "")

    wj = sum(
        _wrist_jump_count(t[idx], q_cmd[idx], gt[idx]) for idx in seg_idx if len(idx) >= 2
    ) if len(q_cmd) >= 2 else (10**9 if len(t) else 0)
    metrics["wrist_jump_near_grip_count"] = int(wj)
    if wj != 0:
        failed.append("wrist_zero_jump")

    closes, opens = _count_gripper_cycles(gt)
    metrics["grasp_close_events"] = int(closes)
    metrics["grasp_open_events"] = int(opens)
    if episode_scope == "full_pick_place":
        if not (closes >= 1 and opens >= 1):
            failed.append("pick_place_gripper_cycle")
    else:
        if closes != 1:
            failed.append("single_grasp_close")

    poses_ok = False
    if "tcp_mat4" in demo and "T_cam2base" in demo:
        tcp = np.asarray(demo["tcp_mat4"], dtype=np.float64)[sl]
        cam = np.asarray(demo["T_cam2base"], dtype=np.float64)[sl]
        poses_ok = bool(
            tcp.shape == (n, 4, 4) and cam.shape == (n, 4, 4)
            and np.all(np.isfinite(tcp)) and np.all(np.isfinite(cam))
        )
    metrics["poses_finite"] = bool(poses_ok)
    if not poses_ok:
        failed.append("poses_finite")

    meta_ok = bool(str(em.get("task_text") or "").strip() and str(em.get("episode_scope") or "").strip())
    metrics["meta_nonempty"] = bool(meta_ok)
    if not meta_ok:
        failed.append("meta_nonempty")

    return {
        "episode_id": str(manifest.get("episode_id") or ep.name),
        "passed": not failed,
        "failed_checks": failed,
        "metrics": metrics,
    }


def _write_synthetic_episode(ep: Path, *, good: bool, clutch: bool = False) -> None:
    ep.mkdir(parents=True, exist_ok=True)
    n = 61 if good else 41
    period = 1.0 / 30.0 if good else 1.0 / 20.0
    t = 100.0 + np.arange(n) * period
    notes: Optional[dict[str, Any]] = None
    if clutch and good:
        # Two clean 30 fps segments separated by a 2.5 s clutch-hold hole.
        n1 = 31
        t1 = 100.0 + np.arange(n1) * period
        p_start = float(t1[-1] + 0.5 * period)
        p_end = p_start + 2.5
        t2 = p_end + 0.02 + np.arange(n - n1) * period
        t = np.concatenate([t1, t2])
        notes = {
            "clutch_pauses": [{"pause_start_mono": p_start, "pause_end_mono": p_end, "dur_s": 2.5}],
            "clutch_events": [{"offset_rad": [0.01, 0.02, 0.0, -0.03, 0.01, 0.0]}],
        }
    q = np.zeros((n, 6), dtype=np.float64)
    q[:, 0] = np.linspace(0.0, 0.03, n)
    gt = np.full(n, 5.0)
    gt[n // 2:] = 1.8
    if not good:
        gt[:] = 5.0
    tcp = np.repeat(np.eye(4)[None], n, axis=0)
    cam = tcp.copy()
    if not good:
        tcp[:] = np.nan
    np.savez_compressed(
        str(ep / "demo_trajectory.npz"),
        t_mono=t, t_cam_mono=t, q_meas=q, q_cmd=q, qd_meas=np.zeros((n, 6)),
        tcp_mat4=tcp, T_cam2base=cam, grip_pos=np.full(n, 4.0), grip_target=gt,
        leader_raw=np.zeros((n, 7)), phase=np.asarray(["teleop_active"] * n),
        wrist_files=np.asarray([""] * n), global_files=np.asarray([""] * n),
        dt_cam_q_ms=np.zeros(n),
    )
    tt = np.arange(t[0], t[-1] + 0.001, 0.002)
    cols = ["gen", "cb_ms", *[f"q_cmd_{i}" for i in range(6)], "grip_pos", "grip_target"]
    data = np.zeros((len(tt), len(cols)))
    if not good and len(tt) > 8:
        data[5:, cols.index("q_cmd_0")] = 2.0
    np.savez_compressed(str(ep / "trace.npz"), t=tt, data=data, cols=np.asarray(cols), marks=np.asarray(["[]"]), rate_hz=np.asarray([500.0]))
    em = {"task_text": "grasp the wooden block", "episode_scope": "handoff_grasp"} if good else {"task_text": "", "episode_scope": ""}
    man: dict[str, Any] = {"episode_id": ep.name, "ok": True, "demo_frame_count": n, "extra_meta": em}
    if notes is not None:
        man["notes"] = notes
    (ep / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


def run_selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="teleop_gate_selftest_") as td:
        root = Path(td)
        _write_synthetic_episode(root / "ep_good", good=True)
        _write_synthetic_episode(root / "ep_bad", good=False)
        _write_synthetic_episode(root / "ep_clutch", good=True, clutch=True)
        res = check_episode(root / "ep_good")
        bad = check_episode(root / "ep_bad")
        cl = check_episode(root / "ep_clutch")
        assert res["passed"], res
        assert not bad["passed"], bad
        assert "fps_ok" in bad["failed_checks"] or "poses_finite" in bad["failed_checks"], bad
        # Clutch hole must not trip fps_ok / no_grid_gap: segmented metrics pass.
        assert cl["passed"], cl
        assert cl["metrics"].get("clutch_segments") == 2, cl["metrics"]
        assert abs(float(cl["metrics"]["fps"]) - 30.0) < 0.5, cl["metrics"]
        assert int(cl["metrics"]["grid_dropped_frames"]) == 0, cl["metrics"]
        print("SELFTEST PASS teleop_dataset_gate_offline_check")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="8-point offline quality gate for teleop VLA episodes")
    p.add_argument("--root", default=None, help="single ep_* directory or root containing episodes")
    p.add_argument("--config", default=str(DEVARM_ROOT / "config" / "default.yaml"))
    p.add_argument("--json-out", default=None)
    p.add_argument("--min-fps", type=float, default=29.5)
    p.add_argument("--max-fps", type=float, default=30.5)
    p.add_argument("--selftest", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.selftest:
        return run_selftest()
    if args.root is None or not math.isfinite(float(args.min_fps)) or not math.isfinite(float(args.max_fps)) or float(args.min_fps) > float(args.max_fps):
        return 2
    root = Path(args.root)
    if not root.is_dir():
        return 2
    try:
        cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    except Exception:
        return 2
    eps = _discover_episodes(root)
    rows = [check_episode(ep, min_fps=float(args.min_fps), max_fps=float(args.max_fps), cfg=cfg) for ep in eps]
    report = {
        "passed": bool(rows) and all(r["passed"] for r in rows),
        "episodes_total": len(rows),
        "episodes_passed": sum(1 for r in rows if r["passed"]),
        "episodes": rows,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
