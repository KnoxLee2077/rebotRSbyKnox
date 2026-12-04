#!/usr/bin/env python3
"""Independent SmolVLA live/replay/selftest entry (20261204-01 Rev.1 T4).

This process is the rebot control-side client.  It must never import torch,
transformers or lerobot; inference is performed by the loopback rebot-vla
microservice.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import socketserver
import sys
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEVARM = REPO / "reference" / "reBot-DevArm-Grasp"
for p in (str(REPO), str(DEVARM), str(DEVARM / "utils")):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.smolvla_client import (  # noqa: E402
    CameraFreezeMonitor, SmolVlaClient, TemporalActionEnsembler,
    compute_border_fingerprint, is_border_stale, parse_smolvla_hybrid_config,
)
from utils.smolvla_hybrid_flow import SmolVlaSafetyShield, build_vla_horizon_trajectory  # noqa: E402

DEFAULT_YAML = DEVARM / "config" / "default.yaml"


class StartupGateError(RuntimeError):
    pass


def load_runtime_config(path: str | Path = DEFAULT_YAML) -> dict[str, Any]:
    import yaml
    p = Path(path)
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def validate_cli_mutual_exclusion(args: argparse.Namespace) -> None:
    modes = int(bool(args.selftest)) + int(bool(args.replay_episode)) + int(bool(args.live))
    if modes != 1:
        raise StartupGateError("exactly one of --selftest, --replay-episode or --live is required")
    if args.live and args.no_estop:
        raise StartupGateError("--live --no-estop is forbidden")
    if args.live and args.replay_episode:
        raise StartupGateError("--live and --replay-episode are mutually exclusive")
    if args.live and bool(getattr(args, "allow_base_smoke", False)):
        raise StartupGateError("--live --allow-base-smoke is forbidden (7D fine-tuned checkpoint required)")


def startup_gates(cfg: dict[str, Any], scfg: Any, args: argparse.Namespace, client: Optional[SmolVlaClient]) -> dict[str, Any]:
    """Fail-closed pre-power gate; returns the verified server health."""
    validate_cli_mutual_exclusion(args)
    estop_cfg = (cfg.get("estop") or {})
    if args.live and not args.no_estop and estop_cfg.get("enabled") is False:
        raise StartupGateError("estop.enabled is false")
    rest = ((cfg.get("robot") or {}).get("rest_settle") or {})
    if rest.get("allow_unfolded_poweroff") is True:
        raise StartupGateError("robot.rest_settle.allow_unfolded_poweroff must not be true")
    health: dict[str, Any] = {}
    if client is not None:
        allow_smoke = bool(getattr(args, "allow_base_smoke", False)) and bool(args.replay_episode)
        try:
            health = client.verify_contract(scfg, allow_base_smoke=allow_smoke)
        except Exception as exc:
            raise StartupGateError(f"smolvla server health/7D contract gate failed: {exc}") from exc
    return health


def can0_is_up() -> bool:
    try:
        return "up" in Path("/sys/class/net/can0/operstate").read_text().strip().lower()
    except Exception:
        return False


class _MockHandler(socketserver.StreamRequestHandler):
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
            obj = {"ok": True, "state_dim": 7, "action_dim": 7, "chunk_size": 8, "num_steps": 5,
                   "action_semantics": "next_grid_q_cmd_at_t_plus_1_over_fps", "vram_reserved_mib": 0.0,
                   "input_features": {"observation.state": {"shape": [7]}}, "output_features": {"action": {"shape": [7]}},
                   "contract": {}}
        elif method == "POST" and path.startswith("/predict_chunk"):
            try:
                req = json.loads(body.decode("utf-8"))
                state = np.asarray(req.get("state"), dtype=float)
                if state.shape != (7,) or not np.all(np.isfinite(state)):
                    raise ValueError("bad state")
                rows = []
                for k in range(8):
                    row = state.copy(); row[:6] += 0.001 * (k + 1); rows.append(row.tolist())
                obj = {"ok": True, "actions": rows, "action_dim": 7, "latency_ms": 1.2, "server_ts_mono": time.monotonic()}
            except Exception as exc:
                obj = {"ok": False, "error": str(exc)}
        else:
            obj = {"ok": False, "error": "not found"}
        payload = json.dumps(obj, allow_nan=False).encode("utf-8")
        status = b"HTTP/1.1 200 OK\r\n" if obj.get("ok") else b"HTTP/1.1 400 Bad Request\r\n"
        self.wfile.write(status + b"Content-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                         str(len(payload)).encode() + b"\r\n\r\n" + payload)


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def _start_mock_server() -> tuple[Any, str]:
    srv = _ThreadingTCPServer(("127.0.0.1", 0), _MockHandler)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
    th.start()
    host, port = srv.server_address[:2]
    return srv, f"http://{host}:{port}"


def _load_replay_frames(ep_dir: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    root = Path(ep_dir)
    traj_p = root / "demo_trajectory.npz"
    items: list[dict[str, Any]] = []
    phases_seen: list[str] = []
    if traj_p.is_file():
        with np.load(str(traj_p), allow_pickle=True) as traj:
            wrist_files = list(traj["wrist_files"]) if "wrist_files" in traj else []
            global_files = list(traj["global_files"]) if "global_files" in traj else [""] * len(wrist_files)
            q_meas = np.asarray(traj["q_meas"], dtype=np.float64) if "q_meas" in traj else None
            grip_pos = np.asarray(traj["grip_pos"], dtype=np.float64).ravel() if "grip_pos" in traj else None
            t_mono = np.asarray(traj["t_mono"], dtype=np.float64).ravel() if "t_mono" in traj else None
            phases = list(traj["phase"]) if "phase" in traj else []
            seen_set: set[str] = set()
            for ph in phases:
                s = str(ph)
                if s and s not in seen_set:
                    seen_set.add(s)
                    phases_seen.append(s)
            for i, rel in enumerate(wrist_files):
                rel_s = str(rel).strip()
                if not rel_s:
                    continue
                wp = root / rel_s
                if not wp.is_file():
                    continue
                gp_s = str(global_files[i]).strip() if i < len(global_files) else ""
                gp = (root / gp_s) if gp_s else None
                if gp is not None and not gp.is_file():
                    gp = None
                q6 = np.zeros(6, dtype=np.float64)
                if q_meas is not None and i < len(q_meas) and np.all(np.isfinite(q_meas[i, :6])):
                    q6 = q_meas[i, :6].copy()
                g = 0.0
                if grip_pos is not None and i < len(grip_pos) and math.isfinite(float(grip_pos[i])):
                    g = float(grip_pos[i])
                t = float(t_mono[i]) if (t_mono is not None and i < len(t_mono) and math.isfinite(float(t_mono[i]))) else float(i) / 30.0
                items.append({
                    "wrist_path": wp,
                    "global_path": gp,
                    "q6": q6,
                    "grip": g,
                    "t_mono": t,
                    "phase": str(phases[i]) if i < len(phases) else "",
                })
        if items:
            return items, phases_seen

    for sub, patterns in (("demo_frames", ("wrist_*.jpg", "wrist_*.png")), ("frames", ("*color*.png", "*.jpg"))):
        d = root / sub
        if d.is_dir():
            imgs: list[Path] = []
            for pat in patterns:
                imgs.extend(sorted(p for p in d.glob(pat) if not p.name.endswith("_depth.png")))
            if imgs:
                return [
                    {"wrist_path": p, "global_path": None, "q6": np.zeros(6, dtype=np.float64),
                     "grip": 0.0, "t_mono": float(i) / 30.0, "phase": ""}
                    for i, p in enumerate(imgs)
                ], phases_seen
    raise StartupGateError(f"episode has no replayable demo_trajectory.npz or frames under: {root}")


def run_replay(
    ep_dir: str | Path,
    client: SmolVlaClient,
    scfg: Any,
    *,
    max_steps: int = 12,
    allow_base_smoke: bool = False,
) -> dict[str, Any]:
    manifest_p = Path(ep_dir) / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}
    items, phases_seen = _load_replay_frames(ep_dir)
    health = client.verify_contract(scfg, allow_base_smoke=allow_base_smoke)
    dim = int(health.get("action_dim", 7))
    freeze = CameraFreezeMonitor(scfg.freeze_max_repeat_frames, scfg.freeze_max_ts_stall_s)
    ens = TemporalActionEnsembler(decay_m=scfg.ensemble_decay_m, action_dim=dim)
    shield = SmolVlaSafetyShield(
        scfg,
        max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5],
        joint_lo=[-3.1] * 6,
        joint_hi=[3.1] * 6,
    )
    results = []
    lat = []
    aborts = []
    shield_accepted = 0
    shield_rejected = 0
    shield_reject_reasons: list[str] = []
    for i, item in enumerate(items[: max(1, int(max_steps))]):
        img = cv2.imread(str(item["wrist_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        gimg = cv2.imread(str(item["global_path"]), cv2.IMREAD_COLOR) if item.get("global_path") else None
        fz = freeze.update(img, float(item["t_mono"]), now_mono=float(i) / max(1.0, float(scfg.control_hz)))
        if fz["frozen"]:
            aborts.append({"status": "abort", "fault": "camera_freeze", "step": i})
            break
        q6 = np.asarray(item["q6"], dtype=np.float64)
        state = np.concatenate([q6, [float(item["grip"])]]) if dim == 7 else q6
        try:
            out = client.predict_chunk(
                img, state, global_bgr=gimg,
                task=str(manifest.get("target_class") or "replay smoke"),
                reset_queue=(i == 0), expected_dim=dim,
            )
            arr = np.asarray(out["actions_array"], dtype=float)
            lat.append(float(out.get("latency_ms", math.nan)))
            ens.add_chunk(i, arr)
            h_avail = min(int(scfg.horizon_steps), len(arr))
            horizon = ens.query_horizon(i, h_avail)
            Q, V, A = build_vla_horizon_trajectory(
                horizon, q6, np.zeros(6), np.zeros(6), control_hz=scfg.control_hz,
            )
            grip_seq = horizon[:, 6] if horizon.shape[1] >= 7 else None
            verdict = shield.validate_chunk(
                Q, V, A, actions7=horizon, q_start=q6, gripper_seq=grip_seq,
                check_corridor=False, check_self_collision=False,
            )
            if verdict.accepted:
                shield_accepted += 1
            else:
                shield_rejected += 1
                shield_reject_reasons.append(verdict.reason)
            results.append({
                "step": i,
                "phase": item.get("phase", ""),
                "actions_shape": list(arr.shape),
                "latency_ms": float(out.get("latency_ms", 0.0)),
                "shield_accepted": bool(verdict.accepted),
                "shield_reason": str(verdict.reason),
            })
        except Exception as exc:
            aborts.append({"status": "abort", "fault": "server_predict", "detail": str(exc), "step": i})
            break
    ep_kind = str(manifest.get("task_mode") or manifest.get("kind") or manifest.get("mode") or "unknown")
    has_handoff = bool(
        manifest.get("handoff_grasp_stream", False)
        or "handoff" in ep_kind.lower()
        or any(p in ("c2_retarget", "active", "handoff_grasp") for p in phases_seen)
    )
    report = {
        "ok": not aborts and bool(results),
        "replay_scope": "connectivity_latency_guard_smoke_only_not_vla_performance",
        "episode_dir": str(ep_dir),
        "episode_kind": ep_kind,
        "phases_seen": phases_seen,
        "contains_handoff_grasp_stream": has_handoff,
        "frames_replayed": len(results),
        "latency_ms_p50": (float(np.percentile(lat, 50)) if lat else None),
        "latency_ms_p95": (float(np.percentile(lat, 95)) if lat else None),
        "shield_accepted": int(shield_accepted),
        "shield_rejected": int(shield_rejected),
        "shield_reject_reasons": shield_reject_reasons,
        "guard_events": aborts,
        "steps": results,
    }
    return report


def run_selftest() -> None:
    import tempfile
    srv, url = _start_mock_server()
    try:
        raw = {"server_url": url, "wrist_roi": None}
        scfg = parse_smolvla_hybrid_config(raw)
        client = SmolVlaClient(scfg)
        health = client.verify_contract(scfg)
        assert health["state_dim"] == 7 and health["action_dim"] == 7
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[40:100, 70:130] = (20, 80, 200)
        out = client.predict_chunk(img, [0.0] * 7, reset_queue=True)
        arr = out["actions_array"]
        assert arr.shape == (8, 7)
        ens = TemporalActionEnsembler(decay_m=scfg.ensemble_decay_m)
        ens.add_chunk(0, arr)
        horizon = ens.query_horizon(0, scfg.horizon_steps)
        assert horizon.shape == (scfg.horizon_steps, 7)
        Q, V, A = build_vla_horizon_trajectory(horizon, np.zeros(6), np.zeros(6), np.zeros(6), control_hz=scfg.control_hz)
        assert Q.shape == V.shape == A.shape and Q.shape[1] == 6
        assert np.allclose(Q[0], 0.0) and np.allclose(V[-1], 0.0, atol=1e-9)
        shield = SmolVlaSafetyShield(
            scfg, max_joint_vel=[0.9, 0.9, 0.9, 1.5, 1.5, 1.5],
            joint_lo=[-3.0] * 6, joint_hi=[3.0] * 6,
        )
        verdict = shield.validate_chunk(Q, V, A, actions7=horizon, q_start=np.zeros(6), gripper_seq=horizon[:, 6])
        assert verdict.accepted, verdict
        # One over-limit action rejects the whole chunk and increments counters.
        poison = horizon.copy(); poison[1, 0] += 0.2
        badv = shield.validate_chunk(Q, V, A, actions7=poison, q_start=np.zeros(6))
        assert not badv.accepted and badv.reason == "step_vel_exceeded" and shield.consecutive_rejects == 1
        fp0 = compute_border_fingerprint(img)
        stale, dist = is_border_stale(fp0, fp0, scfg.border_stale_threshold)
        assert not stale and dist == 0.0
        mon = CameraFreezeMonitor(max_repeat_frames=2, max_ts_stall_s=0.05)
        mon.update(img, 1.0, now_mono=1.0)
        mon.update(img, 1.0, now_mono=1.02)
        assert mon.update(img, 1.0, now_mono=1.04)["frozen"]
        assert mon.update(img, 1.0, now_mono=1.10)["frozen"]
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "ep"
            (ep / "frames").mkdir(parents=True)
            for i in range(2):
                cv2.imwrite(str(ep / "frames" / f"wrist_{i:04d}_color.png"), img + i)
            (ep / "manifest.json").write_text(json.dumps({"kind": "place_teach"}), encoding="utf-8")
            rep = run_replay(ep, client, scfg, max_steps=2)
            assert rep["ok"] and "not_vla_performance" in rep["replay_scope"]
    finally:
        srv.shutdown(); srv.server_close()
    print("SMOLVLA_LIVE_SELFTEST_OK")


def run_live(cfg: dict[str, Any], scfg: Any, args: argparse.Namespace) -> int:
    # Full hardware orchestration deliberately starts with pre-power gates.
    # Hardware activation is not attempted unless every hard gate passes.
    if not can0_is_up():
        raise StartupGateError("can0 is not UP")
    client = SmolVlaClient(scfg)
    health = startup_gates(cfg, scfg, args, client)
    # The production runner wiring reuses LiveHandServoRunner in the same way
    # as tools/teleop_collect.py.  It is intentionally not entered when any
    # gate above fails; this hardware path is Stage-B only.
    raise StartupGateError(
        "live hardware orchestration is gated for Stage-B arm availability; "
        f"pre-power contract gates passed (server={health.get('resolved_checkpoint', 'unknown')})"
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_YAML))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--replay-episode", default=None)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--no-estop", action="store_true")
    ap.add_argument("--vel-scale", type=float, default=None)
    ap.add_argument("--global-cam", action="store_true")
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--allow-base-smoke", action="store_true")
    ap.add_argument("--max-replay-steps", type=int, default=12)
    ap.add_argument("--output-json", default=None)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validate_cli_mutual_exclusion(args)
        if args.selftest:
            run_selftest()
            return 0
        cfg = load_runtime_config(args.config)
        raw = dict(cfg.get("smolvla_hybrid") or {})
        raw["enabled"] = True  # explicit independent entry enables in memory only
        if args.server_url:
            raw["server_url"] = str(args.server_url)
        if args.vel_scale is not None:
            raw["vel_scale"] = float(args.vel_scale)
        scfg = parse_smolvla_hybrid_config(raw)
        client = SmolVlaClient(scfg)
        if args.replay_episode:
            startup_gates(cfg, scfg, args, client)
            report = run_replay(
                args.replay_episode, client, scfg,
                max_steps=args.max_replay_steps, allow_base_smoke=bool(args.allow_base_smoke),
            )
        else:
            return run_live(cfg, scfg, args)
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output_json:
            Path(args.output_json).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if report.get("ok") else 3
    except (StartupGateError, ValueError) as exc:
        print(f"FATAL: smolvla_live startup gate failed: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"FATAL: smolvla_live failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
