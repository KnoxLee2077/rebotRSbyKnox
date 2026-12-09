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


def _trace_acc_metrics(ep: Path, amax: np.ndarray) -> dict[str, Any]:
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
    close_th: float = 2.0,
    open_th: float = 3.2,
) -> tuple[int, int]:
    """Count close and open transitions using a hysteresis band to ignore trigger jitter."""
    if len(gt) == 0:
        return 0, 0
    is_open = bool(float(gt[0]) >= 2.65)
    closes = 0
    opens = 0
    for v in gt[1:]:
        fv = float(v)
        if not math.isfinite(fv):
            continue
        if is_open and fv <= close_th:
            closes += 1
            is_open = False
        elif (not is_open) and fv >= open_th:
            opens += 1
            is_open = True
    return int(closes), int(opens)


def check_episode(ep: Path, *, min_fps: float = 29.5, max_fps: float = 30.5, cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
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

    t = _finite_time_vector(demo)
    n = len(t)
    dur = float(t[-1] - t[0]) if n >= 2 else 0.0
    fps = float((n - 1) / max(dur, 1e-6)) if n >= 2 else 0.0
    fps_ok = bool(min_fps <= fps <= max_fps)
    metrics["fps"] = fps
    if not fps_ok:
        failed.append("fps_ok")

    dropped, gap_ratio = _grid_gap_metrics(t, 30.0)
    try:
        wf = demo.get("wrist_files")
        has_png = bool(
            wf is not None and len(wf) > 0 and str(wf[0])
            and (ep / str(wf[0])).is_file()
        )
    except Exception:
        has_png = False
    if has_png:
        try:
            from scripts.analysis.export_lerobot_dataset import align_episode_frames
            al = align_episode_frames(
                ep, target_fps=30.0, resample_mode="uniform", gap_policy="skip_episode",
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
    acc = _trace_acc_metrics(ep, amax)
    metrics["rt_acc_p999"] = acc.get("p999")
    if not acc.get("passed"):
        failed.append("rt_acc_ok")

    try:
        q_cmd = np.asarray(demo["q_cmd"], dtype=np.float64)[:, :6]
        leader = np.asarray(demo["leader_raw"], dtype=np.float64)
        if leader.ndim == 1:
            leader = leader.reshape(-1, 7)
    except Exception:
        q_cmd = np.zeros((0, 6))
        leader = np.zeros((0, 7))
    j1f = _j1_freeze_count(q_cmd, leader)
    metrics["j1_freeze_count"] = int(j1f)
    if j1f != 0:
        failed.append("j1_zero_freeze")

    em = manifest.get("extra_meta") if isinstance(manifest.get("extra_meta"), dict) else {}
    episode_scope = str(em.get("episode_scope") or "")

    try:
        gt = np.asarray(demo["grip_target"], dtype=np.float64).ravel()
    except Exception:
        gt = np.zeros(0)
    wj = _wrist_jump_count(t, q_cmd, gt)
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
        tcp = np.asarray(demo["tcp_mat4"], dtype=np.float64)
        cam = np.asarray(demo["T_cam2base"], dtype=np.float64)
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


def _write_synthetic_episode(ep: Path, *, good: bool) -> None:
    ep.mkdir(parents=True, exist_ok=True)
    n = 61 if good else 41
    period = 1.0 / 30.0 if good else 1.0 / 20.0
    t = 100.0 + np.arange(n) * period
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
    (ep / "manifest.json").write_text(json.dumps({"episode_id": ep.name, "ok": True, "demo_frame_count": n, "extra_meta": em}), encoding="utf-8")


def run_selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="teleop_gate_selftest_") as td:
        root = Path(td)
        _write_synthetic_episode(root / "ep_good", good=True)
        _write_synthetic_episode(root / "ep_bad", good=False)
        res = check_episode(root / "ep_good")
        bad = check_episode(root / "ep_bad")
        assert res["passed"], res
        assert not bad["passed"], bad
        assert "fps_ok" in bad["failed_checks"] or "poses_finite" in bad["failed_checks"], bad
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
