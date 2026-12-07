#!/usr/bin/env python3
"""Offline open-loop VLA/ACT physical error evaluator and raw-JPEG chunk replayer (20261207-02 T6).

Runs in the control ``rebot`` environment (zero torch/lerobot/transformers imports).
Subcommands:
  * ``eval-episodes`` — evaluates step1 / step8 / step16 joint MAE (deg) & FK TCP
    error (mm) against a stationary hold baseline, gripper close-frame timing
    error, and ensembler horizon divergence.
  * ``replay-chunks`` — reads async chunk_trace.jsonl + exact on-wire JPEG bytes
    (including shield/latency-rejected cycles), verifies sha256 integrity, and
    replays straight through SmolVlaClient.predict_chunk_raw_jpeg.
  * ``--selftest`` — pure offline synthetic check with an embedded mock server.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEVARM = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
for _p in (str(REPO_ROOT), str(DEVARM), str(DEVARM / "utils")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.analysis.export_lerobot_dataset import (  # noqa: E402
    VALID_SPLITS,
    align_episode_frames,
    discover_episodes,
)
from utils.smolvla_client import (  # noqa: E402
    SmolVlaClient,
    TemporalActionEnsembler,
    _json_request,
    parse_smolvla_hybrid_config,
)

DEFAULT_YAML = DEVARM / "config" / "default.yaml"


def _percentiles(vals: Sequence[float]) -> dict[str, Optional[float]]:
    if not vals:
        return {"count": 0, "p50": None, "p95": None, "max": None, "mean": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def _default_fk_pos_fn() -> Callable[[Sequence[float]], np.ndarray]:
    from utils.rs_kinematics.model import TCP_FRAME, get_shared_robot_model

    rm = get_shared_robot_model()
    return lambda q6: np.asarray(rm.placement(np.asarray(q6, dtype=np.float64)[:6], TCP_FRAME).translation, dtype=np.float64)


def _chunk_divergence_rad(
    ensembler: TemporalActionEnsembler,
    start_step_idx: int,
    horizon_steps: int,
) -> Optional[float]:
    if hasattr(ensembler, "horizon_divergence_rad"):
        return ensembler.horizon_divergence_rad(start_step_idx, horizon_steps)
    divs: list[float] = []
    for k in range(1, int(horizon_steps) + 1):
        preds = ensembler.predictions_for(int(start_step_idx) + k)
        if len(preds) >= 2:
            rows = np.stack([np.asarray(p[0], dtype=np.float64)[:6] for p in preds], axis=0)
            divs.append(float(np.max(np.max(rows, axis=0) - np.min(rows, axis=0))))
    return float(max(divs)) if divs else None


def eval_episodes(
    input_dir: str | Path,
    client: SmolVlaClient,
    scfg: Any,
    *,
    split: str = "val_in_dist",
    fps: float = 30.0,
    replan_steps: int = 4,
    horizon_steps: int = 8,
    grip_close_threshold: float = 2.65,
    no_global: bool = False,
    max_episodes: Optional[int] = None,
    fk_pos_fn: Optional[Callable[[Sequence[float]], np.ndarray]] = None,
) -> dict[str, Any]:
    """Run open-loop evaluation over discovered episodes with hold baseline comparison."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    ep_dirs = discover_episodes(input_dir, only_ok=True, split=split)
    if max_episodes is not None:
        ep_dirs = ep_dirs[: max(1, int(max_episodes))]
    if not ep_dirs:
        raise ValueError(f"no eligible episodes found under {input_dir} for split={split!r}")

    health = client.verify_contract(scfg)
    fk_fn = fk_pos_fn if fk_pos_fn is not None else _default_fk_pos_fn()

    horizons = (1, 8, 16)
    joint_mae_deg: dict[int, list[float]] = {h: [] for h in horizons}
    tcp_err_mm: dict[int, list[float]] = {h: [] for h in horizons}
    hold_tcp_err_mm: dict[int, list[float]] = {h: [] for h in horizons}
    divergences: list[float] = []

    grip_abs_errs: list[float] = []
    grip_signed_errs: list[float] = []
    missed_close_eps = 0
    episodes_with_gt_close = 0
    ep_summaries: list[dict[str, Any]] = []

    for ep_dir in ep_dirs:
        aligned = align_episode_frames(
            ep_dir,
            action_mode="abs_joint",
            target_fps=float(fps),
            resample_mode="uniform",
            trim_static_ends=True,
            trim_pad_frames=2,
            require_global=False,
        )
        states = np.asarray(aligned["states"], dtype=np.float64)
        actions_gt = np.asarray(aligned["actions"], dtype=np.float64)
        wpaths = list(aligned["wrist_paths"])
        gpaths = list(aligned["global_paths"])
        n_frames = len(states)
        if n_frames == 0:
            continue

        gt_close_idx: Optional[int] = None
        for idx in range(n_frames):
            if float(actions_gt[idx, 6]) <= float(grip_close_threshold):
                gt_close_idx = idx
                break
        if gt_close_idx is not None:
            episodes_with_gt_close += 1

        pred_close_idx: Optional[int] = None
        ens = TemporalActionEnsembler(decay_m=float(scfg.ensemble_decay_m))
        ep_step8_mm: list[float] = []
        ep_hold8_mm: list[float] = []

        for t in range(n_frames):
            wbgr = cv2.imread(str(wpaths[t]), cv2.IMREAD_COLOR)
            if wbgr is None:
                raise OSError(f"failed to read wrist frame: {wpaths[t]}")
            gbgr = None
            if not no_global and t < len(gpaths) and gpaths[t] is not None:
                gbgr = cv2.imread(str(gpaths[t]), cv2.IMREAD_COLOR)

            st7 = states[t]
            out = client.predict_chunk(
                wbgr,
                st7,
                global_bgr=gbgr,
                task=str(aligned["task"]),
                reset_queue=(t == 0),
                expected_dim=7,
            )
            chunk = np.asarray(out["actions_array"], dtype=np.float64)
            c_len = len(chunk)

            if pred_close_idx is None and c_len >= 1 and float(chunk[0, 6]) <= float(grip_close_threshold):
                pred_close_idx = t

            if t % max(1, int(replan_steps)) == 0:
                ens.add_chunk(t, chunk)
                div = _chunk_divergence_rad(ens, t, min(int(horizon_steps), c_len))
                if div is not None:
                    divergences.append(float(div))

            p_hold = np.asarray(fk_fn(st7[:6]), dtype=np.float64)
            for h in horizons:
                gt_idx = t + (h - 1)
                if c_len >= h and gt_idx < n_frames:
                    q_pred = chunk[h - 1, :6]
                    q_gt = actions_gt[gt_idx, :6]
                    mae_deg = float(np.degrees(np.mean(np.abs(q_pred - q_gt))))
                    p_pred = np.asarray(fk_fn(q_pred), dtype=np.float64)
                    p_gt = np.asarray(fk_fn(q_gt), dtype=np.float64)
                    err_mm = float(np.linalg.norm(p_pred - p_gt) * 1000.0)
                    hold_mm = float(np.linalg.norm(p_hold - p_gt) * 1000.0)
                    joint_mae_deg[h].append(mae_deg)
                    tcp_err_mm[h].append(err_mm)
                    hold_tcp_err_mm[h].append(hold_mm)
                    if h == 8:
                        ep_step8_mm.append(err_mm)
                        ep_hold8_mm.append(hold_mm)

        if gt_close_idx is not None:
            if pred_close_idx is None:
                missed_close_eps += 1
            else:
                diff = float(pred_close_idx - gt_close_idx)
                grip_signed_errs.append(diff)
                grip_abs_errs.append(abs(diff))

        ep_summaries.append({
            "episode_id": str(aligned["episode_id"]),
            "frames": int(n_frames),
            "gt_close_frame": gt_close_idx,
            "pred_close_frame": pred_close_idx,
            "step8_tcp_p50_mm": (float(np.percentile(ep_step8_mm, 50)) if ep_step8_mm else None),
            "hold8_tcp_p50_mm": (float(np.percentile(ep_hold8_mm, 50)) if ep_hold8_mm else None),
        })

    step_metrics: dict[str, Any] = {}
    for h in horizons:
        tcp_stats = _percentiles(tcp_err_mm[h])
        hold_stats = _percentiles(hold_tcp_err_mm[h])
        ratio = None
        if tcp_stats["p50"] is not None and hold_stats["p50"] is not None and hold_stats["p50"] > 1e-9:
            ratio = float(tcp_stats["p50"] / hold_stats["p50"])
        step_metrics[f"step{h}"] = {
            "joint_mae_deg": _percentiles(joint_mae_deg[h]),
            "tcp_err_mm": tcp_stats,
            "hold_baseline_tcp_err_mm": hold_stats,
            "ratio_vs_hold": ratio,
        }

    s8_p50 = step_metrics["step8"]["tcp_err_mm"]["p50"]
    h8_p50 = step_metrics["step8"]["hold_baseline_tcp_err_mm"]["p50"]
    pipeline_mismatch = bool(
        s8_p50 is not None and h8_p50 is not None and h8_p50 > 1e-6 and s8_p50 >= 0.5 * h8_p50
    )

    return {
        "ok": True,
        "mode": "eval-episodes",
        "split": split,
        "episodes_evaluated": len(ep_summaries),
        "server_health": health,
        "steps": step_metrics,
        "ratio_vs_hold_step8": step_metrics["step8"]["ratio_vs_hold"],
        "ratio_vs_hold_step16": step_metrics["step16"]["ratio_vs_hold"],
        "pipeline_mismatch_suspected": pipeline_mismatch,
        "grip_close_frame_err": {
            "median_abs": (float(np.median(grip_abs_errs)) if grip_abs_errs else None),
            "p95_abs": (float(np.percentile(grip_abs_errs, 95)) if grip_abs_errs else None),
            "signed_median": (float(np.median(grip_signed_errs)) if grip_signed_errs else None),
            "missed_close_episodes": int(missed_close_eps),
            "episodes_with_gt_close": int(episodes_with_gt_close),
        },
        "ensemble_divergence_rad": _percentiles(divergences),
        "episodes": ep_summaries,
    }


def _resolve_chunk_jpeg_path(rec: dict[str, Any], log_dir: Path, frames_dir: Optional[Path]) -> Path:
    rel = rec.get("wrist_jpeg_relpath")
    if rel:
        p = (log_dir / str(rel)).resolve()
        if p.is_file():
            return p
    fname = rec.get("wrist_jpeg_filename")
    if frames_dir is not None and fname:
        p = (frames_dir / str(fname)).resolve()
        if p.is_file():
            return p
    if rel and frames_dir is not None:
        p = (frames_dir / Path(str(rel)).name).resolve()
        if p.is_file():
            return p
    raise FileNotFoundError(f"chunk JPEG file not found for record cycle={rec.get('cycle')} rel={rel!r}")


def _send_raw_jpeg_chunk(
    client: SmolVlaClient,
    wrist_jpeg_bytes: bytes,
    state7: Sequence[float],
    *,
    global_jpeg_bytes: Optional[bytes] = None,
    task: str = "grasp the wooden block",
    reset_queue: bool = False,
) -> dict[str, Any]:
    if hasattr(client, "predict_chunk_raw_jpeg"):
        return client.predict_chunk_raw_jpeg(
            wrist_jpeg_bytes,
            state7,
            global_jpeg_bytes=global_jpeg_bytes,
            task=task,
            reset_queue=reset_queue,
        )
    payload: dict[str, Any] = {
        "wrist_jpeg_b64": base64.b64encode(wrist_jpeg_bytes).decode("ascii"),
        "state": [float(v) for v in np.asarray(state7, dtype=np.float64).reshape(7)],
        "task": str(task),
        "reset_queue": bool(reset_queue),
    }
    if global_jpeg_bytes is not None:
        payload["global_jpeg_b64"] = base64.b64encode(global_jpeg_bytes).decode("ascii")
    out = _json_request(client.opener, client.cfg.server_url + "/predict_chunk", payload, client.cfg.timeout_s)
    out["actions_array"] = np.asarray(out["actions"], dtype=np.float64)
    return out


def replay_chunks(
    chunk_log_path: str | Path,
    client: SmolVlaClient,
    scfg: Any,
    *,
    frames_dir: Optional[str | Path] = None,
    atol: float = 1e-3,
    max_chunks: Optional[int] = None,
) -> dict[str, Any]:
    """Replay logged exact-wire JPEG bytes through the inference server and compare raw_actions."""
    log_p = Path(chunk_log_path).expanduser().resolve()
    if not log_p.is_file():
        raise FileNotFoundError(f"chunk log does not exist: {log_p}")
    fdir = Path(frames_dir).expanduser().resolve() if frames_dir else (log_p.parent / f"{log_p.stem}_frames")

    records: list[dict[str, Any]] = []
    for line in log_p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        records.append(json.loads(s))
    if max_chunks is not None:
        records = records[: max(1, int(max_chunks))]
    if not records:
        raise ValueError(f"chunk log contains no records: {log_p}")

    health = client.verify_contract(scfg)
    max_abs_diff = 0.0
    per_chunk_diffs: list[float] = []
    rejected_replayed = 0
    sha_mismatches = 0
    shape_mismatches = 0

    for idx, rec in enumerate(records):
        jpg_path = _resolve_chunk_jpeg_path(rec, log_p.parent, fdir if fdir.is_dir() else None)
        raw_bytes = jpg_path.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        expected_sha = str(rec.get("wrist_jpeg_sha256") or "")
        if not expected_sha or actual_sha != expected_sha:
            sha_mismatches += 1
            raise ValueError(
                f"wrist_jpeg_sha256 mismatch at cycle={rec.get('cycle')}: expected={expected_sha!r}, actual={actual_sha!r}"
            )

        q_meas = np.asarray(rec["q_meas"], dtype=np.float64).reshape(6)
        grip_pos = float(rec["grip_pos"])
        state7 = np.concatenate([q_meas, [grip_pos]])
        online_arr = np.asarray(rec["raw_actions"], dtype=np.float64)

        g_bytes: Optional[bytes] = None
        g_rel = rec.get("global_jpeg_relpath")
        if g_rel:
            gp = (log_p.parent / str(g_rel)).resolve()
            if gp.is_file():
                g_bytes = gp.read_bytes()
                g_sha = str(rec.get("global_jpeg_sha256") or "")
                if g_sha and hashlib.sha256(g_bytes).hexdigest() != g_sha:
                    sha_mismatches += 1
                    raise ValueError(f"global_jpeg_sha256 mismatch at cycle={rec.get('cycle')}")

        if not bool(rec.get("shield_accepted", True)):
            rejected_replayed += 1

        out = _send_raw_jpeg_chunk(
            client,
            raw_bytes,
            state7,
            global_jpeg_bytes=g_bytes,
            task=str(rec.get("task_text") or "grasp the wooden block"),
            reset_queue=(idx == 0 or int(rec.get("cycle", -1)) == 0),
        )
        replay_arr = np.asarray(out["actions_array"], dtype=np.float64)
        if replay_arr.shape != online_arr.shape:
            shape_mismatches += 1
            continue
        diff = float(np.max(np.abs(replay_arr - online_arr)))
        per_chunk_diffs.append(diff)
        if diff > max_abs_diff:
            max_abs_diff = diff

    ok = (
        sha_mismatches == 0
        and shape_mismatches == 0
        and len(per_chunk_diffs) == len(records)
        and max_abs_diff <= float(atol)
    )
    return {
        "ok": bool(ok),
        "mode": "replay-chunks",
        "chunk_log_path": str(log_p),
        "chunks_replayed": len(records),
        "rejected_chunks_replayed": int(rejected_replayed),
        "sha_mismatches": int(sha_mismatches),
        "shape_mismatches": int(shape_mismatches),
        "max_abs_diff": float(max_abs_diff),
        "atol": float(atol),
        "diff_stats": _percentiles(per_chunk_diffs),
        "server_health": health,
    }


def _selftest() -> int:
    class _DetMockHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            line = self.rfile.readline().decode("latin1")
            parts = line.split()
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]
            length = 0
            while True:
                h = self.rfile.readline().decode("latin1")
                if h in ("\r\n", "\n", ""):
                    break
                if h.lower().startswith("content-length:"):
                    length = int(h.split(":", 1)[1])
            body = self.rfile.read(length) if length else b""
            if method == "GET" and path.startswith("/health"):
                obj = {
                    "ok": True, "state_dim": 7, "action_dim": 7, "chunk_size": 16,
                    "action_semantics": "next_grid_q_cmd_at_t_plus_1_over_fps", "contract": {},
                }
            elif method == "POST" and path.startswith("/predict_chunk"):
                req = json.loads(body.decode("utf-8"))
                st = np.asarray(req["state"], dtype=np.float64)
                jpg_raw = base64.b64decode(req["wrist_jpeg_b64"])
                img_dec = cv2.imdecode(np.frombuffer(jpg_raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                mean_shift = float(np.mean(img_dec)) * 1e-4
                rows = []
                for k in range(16):
                    row = st.copy()
                    row[:6] += 0.01 * float(k + 1) + mean_shift
                    row[6] = max(0.0, row[6] - 0.1 * float(k + 1))
                    rows.append(row.tolist())
                obj = {"ok": True, "actions": rows, "action_dim": 7, "latency_ms": 0.5}
            else:
                obj = {"ok": False, "error": "not found"}
            payload = json.dumps(obj, allow_nan=False).encode("utf-8")
            self.wfile.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: "
                + str(len(payload)).encode()
                + b"\r\n\r\n"
                + payload
            )

    class _Srv(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _Srv(("127.0.0.1", 0), _DetMockHandler)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
    th.start()
    try:
        host, port = srv.server_address[:2]
        url = f"http://{host}:{port}"
        scfg = parse_smolvla_hybrid_config({"server_url": url, "horizon_steps": 8, "replan_steps": 4})
        client = SmolVlaClient(scfg)

        with tempfile.TemporaryDirectory(prefix="eval_vla_st_") as td:
            root = Path(td)
            ep_dir = root / "episodes" / "20261207" / "ep_st_01"
            frames_dir = ep_dir / "demo_frames"
            frames_dir.mkdir(parents=True)

            n = 24
            t_mono = np.arange(n, dtype=np.float64) / 30.0
            q_meas = np.zeros((n, 6), dtype=np.float64)
            q_cmd = np.zeros((n, 6), dtype=np.float64)
            grip_pos = np.full(n, 4.5, dtype=np.float64)
            grip_tgt = np.full(n, 4.5, dtype=np.float64)
            wfiles = []
            for i in range(n):
                q_meas[i, :] = 0.01 * i
                q_cmd[i, :] = 0.01 * (i + 1)
                if i >= 14:
                    grip_pos[i] = 2.0
                    grip_tgt[i] = 2.0
                img = np.full((240, 320, 3), (i * 5) % 200, dtype=np.uint8)
                rel = f"demo_frames/wrist_{i:04d}.jpg"
                cv2.imwrite(str(ep_dir / rel), img)
                wfiles.append(rel)
            np.savez(
                ep_dir / "demo_trajectory.npz",
                t_mono=t_mono,
                t_cam_mono=t_mono,
                q_meas=q_meas,
                q_cmd=q_cmd,
                grip_pos=grip_pos,
                grip_target=grip_tgt,
                phase=np.array(["handoff_grasp"] * n),
                wrist_files=np.array(wfiles),
            )
            (ep_dir / "manifest.json").write_text(
                json.dumps({
                    "episode_id": "ep_st_01",
                    "ok": True,
                    "demo_frame_count": n,
                    "task_mode": "teleop",
                    "target_class": "wooden block",
                    "extra_meta": {"split_tag": "val_in_dist"},
                }),
                encoding="utf-8",
            )

            # Synthetic linear FK (1 rad -> 100 mm motion per axis).
            def _syn_fk(q6: Sequence[float]) -> np.ndarray:
                q = np.asarray(q6, dtype=np.float64)
                return np.array([0.3 + 0.1 * q[0], 0.1 * q[1], 0.2 + 0.1 * q[2]], dtype=np.float64)

            ev = eval_episodes(
                root / "episodes", client, scfg, split="val_in_dist", fk_pos_fn=_syn_fk,
            )
            assert ev["ok"] and ev["episodes_evaluated"] == 1
            assert ev["steps"]["step1"]["tcp_err_mm"]["count"] > 0
            assert ev["steps"]["step8"]["tcp_err_mm"]["count"] > 0
            assert ev["steps"]["step16"]["tcp_err_mm"]["count"] > 0
            assert ev["ratio_vs_hold_step8"] is not None and ev["ratio_vs_hold_step8"] < 0.5
            assert ev["ratio_vs_hold_step16"] is not None
            assert ev["pipeline_mismatch_suspected"] is False

            # Build chunk_trace.jsonl with 1 accepted + 1 shield-rejected raw JPEG record.
            trace_dir = root / "trace_frames"
            trace_dir.mkdir(parents=True)
            log_path = root / "chunk_trace.jsonl"
            lines: list[str] = []
            for cyc, accepted in ((0, True), (1, False)):
                st7 = np.array([0.05 * cyc, 0.0, 0.0, 0.0, 0.0, 0.0, 4.2], dtype=np.float64)
                img = np.full((240, 320, 3), 20 + cyc * 15, dtype=np.uint8)
                bgr_prep = cv2.resize(img, (320, 240))
                ok_e, enc = cv2.imencode(".jpg", bgr_prep, [cv2.IMWRITE_JPEG_QUALITY, 88])
                assert ok_e
                raw_jpg = enc.tobytes()
                sha = hashlib.sha256(raw_jpg).hexdigest()
                fname = f"ep0_cyc{cyc:04d}.jpg"
                (trace_dir / fname).write_bytes(raw_jpg)
                online_out = _send_raw_jpeg_chunk(client, raw_jpg, st7, reset_queue=(cyc == 0))
                lines.append(json.dumps({
                    "episode": 0,
                    "cycle": cyc,
                    "wrist_jpeg_relpath": f"trace_frames/{fname}",
                    "wrist_jpeg_sha256": sha,
                    "q_meas": st7[:6].tolist(),
                    "grip_pos": float(st7[6]),
                    "raw_actions": online_out["actions_array"].tolist(),
                    "shield_accepted": accepted,
                    "shield_reason": ("ok" if accepted else "step_vel_exceeded"),
                    "task_text": "grasp wooden block",
                }))
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            rp = replay_chunks(log_path, client, scfg, atol=1e-6)
            assert rp["ok"] and rp["chunks_replayed"] == 2 and rp["rejected_chunks_replayed"] == 1
            assert rp["max_abs_diff"] <= 1e-6

            # Negative: corrupted JPEG sha256 must fail-closed.
            (trace_dir / "ep0_cyc0001.jpg").write_bytes(b"corrupted")
            try:
                replay_chunks(log_path, client, scfg, atol=1e-6)
                raise AssertionError("sha256 mismatch must fail-closed")
            except ValueError:
                pass
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)

    print("EVAL_VLA_OFFLINE_SELFTEST_OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    ev = sub.add_parser("eval-episodes", help="open-loop step1/8/16 physical error eval vs hold baseline")
    ev.add_argument("--input", required=True, help="raw episodes directory (e.g. /home/knox/vla_workspace/episodes_hot)")
    ev.add_argument("--server-url", default="http://127.0.0.1:8778")
    ev.add_argument("--split", choices=VALID_SPLITS, default="val_in_dist")
    ev.add_argument("--fps", type=float, default=30.0)
    ev.add_argument("--replan-steps", type=int, default=4)
    ev.add_argument("--horizon-steps", type=int, default=8)
    ev.add_argument("--grip-close-threshold", type=float, default=2.65)
    ev.add_argument("--no-global", action="store_true")
    ev.add_argument("--max-episodes", type=int, default=None)
    ev.add_argument("--config", default=str(DEFAULT_YAML))
    ev.add_argument("--output-json", default=None)

    rp = sub.add_parser("replay-chunks", help="replay chunk_trace.jsonl exact-wire JPEG bytes against server")
    rp.add_argument("--chunk-log", required=True)
    rp.add_argument("--frames-dir", default=None)
    rp.add_argument("--server-url", default="http://127.0.0.1:8778")
    rp.add_argument("--atol", type=float, default=1e-3)
    rp.add_argument("--max-chunks", type=int, default=None)
    rp.add_argument("--config", default=str(DEFAULT_YAML))
    rp.add_argument("--output-json", default=None)
    return ap


def _load_scfg(cfg_path: str, server_url: str) -> Any:
    raw = {}
    p = Path(cfg_path)
    if p.is_file():
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        raw = dict(cfg.get("smolvla_hybrid") or {})
    raw["server_url"] = str(server_url)
    return parse_smolvla_hybrid_config(raw)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.selftest:
        return _selftest()
    if args.cmd == "eval-episodes":
        scfg = _load_scfg(args.config, args.server_url)
        client = SmolVlaClient(scfg)
        try:
            rep = eval_episodes(
                args.input,
                client,
                scfg,
                split=args.split,
                fps=args.fps,
                replan_steps=args.replan_steps,
                horizon_steps=args.horizon_steps,
                grip_close_threshold=args.grip_close_threshold,
                no_global=bool(args.no_global),
                max_episodes=args.max_episodes,
            )
        finally:
            if hasattr(client, "close"):
                client.close()
        text = json.dumps(rep, ensure_ascii=False, indent=2)
        if args.output_json:
            op = Path(args.output_json)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if args.cmd == "replay-chunks":
        scfg = _load_scfg(args.config, args.server_url)
        client = SmolVlaClient(scfg)
        try:
            rep = replay_chunks(
                args.chunk_log,
                client,
                scfg,
                frames_dir=args.frames_dir,
                atol=float(args.atol),
                max_chunks=args.max_chunks,
            )
        finally:
            if hasattr(client, "close"):
                client.close()
        text = json.dumps(rep, ensure_ascii=False, indent=2)
        if args.output_json:
            op = Path(args.output_json)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if rep.get("ok") else 3
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
