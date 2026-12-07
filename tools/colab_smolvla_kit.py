#!/usr/bin/env python3
"""Colab packaging & post-training checkpoint verification kit for SmolVLA (20261204)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Optional
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from smolvla_server import resolve_checkpoint_dir  # noqa: E402

DATASETS_ROOT = (REPO_ROOT.parent / "datasets") if REPO_ROOT.parent.is_dir() else (REPO_ROOT / "datasets")
DEFAULT_VLA_PY = "/home/knox/miniforge3/envs/rebot-vla/bin/python"
DEFAULT_CTRL_PY = "/home/knox/miniforge3/envs/rebot/bin/python"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def validate_lerobot_train_dataset(dataset_dir: Path | str) -> dict[str, Any]:
    """Fail-closed validation of a LeRobot v3.0 train dataset before upload."""
    ds = Path(dataset_dir).expanduser().resolve()
    info_p = ds / "meta" / "info.json"
    sum_p = ds / "export_summary.json"
    if not info_p.is_file():
        raise FileNotFoundError(f"missing meta/info.json: {info_p}")
    if not sum_p.is_file():
        raise FileNotFoundError(f"missing export_summary.json: {sum_p}")

    info = json.loads(info_p.read_text(encoding="utf-8"))
    summary = json.loads(sum_p.read_text(encoding="utf-8"))

    if str(info.get("codebase_version") or "") != "v3.0":
        raise ValueError(f"expected codebase_version='v3.0', got {info.get('codebase_version')!r}")
    feats = dict(info.get("features") or {})
    st_shape = list((feats.get("observation.state") or {}).get("shape") or [])
    act_shape = list((feats.get("action") or {}).get("shape") or [])
    if st_shape != [7] or act_shape != [7]:
        raise ValueError(f"7D feature schema required; got state={st_shape}, action={act_shape}")
    if str(summary.get("split_filter") or "") != "train":
        raise ValueError(
            f"Colab bundle requires split_filter='train' to block val_holdout leakage, got {summary.get('split_filter')!r}"
        )
    if str(summary.get("action_semantics") or "") != "next_grid_q_cmd_at_t_plus_1_over_fps":
        raise ValueError(f"unexpected action_semantics: {summary.get('action_semantics')!r}")
    eps = int(summary.get("episodes_exported") or 0)
    if eps < 1:
        raise ValueError(f"episodes_exported must be >= 1, got {eps}")

    return {"dataset_dir": str(ds), "info": info, "summary": summary, "episodes_exported": eps}


def pack_dataset(
    dataset_dir: Path | str,
    out_tar: Path | str,
    *,
    bundle_name: Optional[str] = None,
) -> dict[str, Any]:
    """Verify & pack LeRobot v3.0 dataset into one .tar for fast Drive->Colab transfer."""
    val = validate_lerobot_train_dataset(dataset_dir)
    ds = Path(val["dataset_dir"])
    out = Path(out_tar).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_suffix(out.suffix + ".tmp")

    files = sorted(p for p in ds.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"dataset directory is empty: {ds}")

    tool_files = [
        (TOOLS_DIR / "train_smolvla.py", "_rebot_tools/train_smolvla.py"),
        (TOOLS_DIR / "smolvla_server.py", "_rebot_tools/smolvla_server.py"),
    ]
    rebot_tools: dict[str, str] = {}
    for src_tool, arc_tool in tool_files:
        if not src_tool.is_file():
            raise FileNotFoundError(f"required tool missing for self-contained bundle: {src_tool}")
        rebot_tools[arc_tool] = _file_sha256(src_tool)

    total_bytes = sum(p.stat().st_size for p in files)
    manifest = {
        "schema_version": 2,
        "bundle_name": bundle_name or ds.name,
        "created_unix": time.time(),
        "file_count": len(files),
        "total_bytes": int(total_bytes),
        "episodes_exported": int(val["episodes_exported"]),
        "frames_after_noop": int(val["summary"].get("frames_after_noop") or 0),
        "split_filter": val["summary"].get("split_filter"),
        "action_semantics": val["summary"].get("action_semantics"),
        "feature_keys": list((val["info"].get("features") or {}).keys()),
        "rebot_tools": rebot_tools,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    with tarfile.open(tmp_out, "w") as tf:
        for p in files:
            rel = p.relative_to(ds).as_posix()
            tf.add(str(p), arcname=rel, recursive=False)
        for src_tool, arc_tool in tool_files:
            tf.add(str(src_tool), arcname=arc_tool, recursive=False)
        ti = tarfile.TarInfo("colab_bundle_manifest.json")
        ti.size = len(manifest_bytes)
        ti.mtime = int(time.time())
        tf.addfile(ti, io.BytesIO(manifest_bytes))
    tmp_out.replace(out)
    manifest["tar_path"] = str(out)
    manifest["tar_sha256_16"] = _file_sha256(out)[:16]
    return manifest


def _extract_shape(feat_entry: Any) -> list[int]:
    if isinstance(feat_entry, dict):
        s = feat_entry.get("shape")
        if isinstance(s, list):
            return [int(v) for v in s]
    return []


def verify_checkpoint(
    checkpoint: Path | str,
    *,
    replay_episode: Optional[Path | str] = None,
    max_replay_steps: int = 12,
    vla_python: str = DEFAULT_VLA_PY,
    ctrl_python: str = DEFAULT_CTRL_PY,
    server_timeout_s: float = 45.0,
    policy_type: Optional[str] = None,
) -> dict[str, Any]:
    """Verify a trained 7D SmolVLA/ACT checkpoint and optionally run a local shadow replay."""
    resolved = resolve_checkpoint_dir(checkpoint)
    if resolved["kind"] != "local":
        raise ValueError(f"local checkpoint directory required, got kind={resolved['kind']!r}")
    ckpt_dir = Path(resolved["path"])
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing checkpoint config.json: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    in_feats = dict(cfg.get("input_features") or {})
    out_feats = dict(cfg.get("output_features") or {})
    st_shape = _extract_shape(in_feats.get("observation.state"))
    act_shape = _extract_shape(out_feats.get("action"))
    if st_shape != [7] or act_shape != [7]:
        raise ValueError(f"expected 7D state/action in config.json, got state={st_shape}, action={act_shape}")

    contract_data: Optional[dict[str, Any]] = None
    cpath = resolved.get("contract_path")
    if cpath and Path(cpath).is_file():
        contract_data = json.loads(Path(cpath).read_text(encoding="utf-8"))

    eff_policy = str(
        policy_type or cfg.get("type") or (contract_data or {}).get("policy_type") or "smolvla"
    ).strip().lower()
    if eff_policy not in ("smolvla", "act"):
        raise ValueError(f"unsupported checkpoint policy_type: {eff_policy!r}")

    report: dict[str, Any] = {
        "ok": True,
        "policy_type": eff_policy,
        "checkpoint_dir": str(ckpt_dir),
        "state_shape": st_shape,
        "action_shape": act_shape,
        "input_features": sorted(in_feats.keys()),
        "output_features": sorted(out_feats.keys()),
        "contract_verified": contract_data is not None,
        "replay": None,
    }
    if replay_episode is None:
        return report

    ep_path = Path(replay_episode).expanduser().resolve()
    if not ep_path.is_dir():
        raise FileNotFoundError(f"replay episode directory missing: {ep_path}")
    port = _free_port()
    srv_url = f"http://127.0.0.1:{port}"
    srv_cmd = [
        str(vla_python),
        str(REPO_ROOT / "tools" / "smolvla_server.py"),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--checkpoint", str(ckpt_dir),
        "--policy-type", eff_policy,
    ]
    env = dict(os.environ)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    proc = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        deadline = time.monotonic() + float(server_timeout_s)
        health: Optional[dict[str, Any]] = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out_txt = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"smolvla_server exited early ({proc.returncode}): {out_txt}")
            try:
                with urllib.request.urlopen(f"{srv_url}/health", timeout=1.0) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                    if health.get("ok"):
                        break
            except Exception:
                time.sleep(0.25)
        if not health or not health.get("ok"):
            raise TimeoutError(f"smolvla_server /health timed out after {server_timeout_s}s")

        with tempfile.TemporaryDirectory(prefix="rebot_colab_verify_") as td:
            rep_json = Path(td) / "replay.json"
            live_cmd = [
                str(ctrl_python),
                str(REPO_ROOT / "tools" / "smolvla_live.py"),
                "--replay-episode", str(ep_path),
                "--server-url", srv_url,
                "--max-replay-steps", str(int(max_replay_steps)),
                "--output-json", str(rep_json),
            ]
            res = subprocess.run(live_cmd, capture_output=True, text=True, env=env, timeout=60)
            if not rep_json.is_file():
                raise RuntimeError(f"smolvla_live replay produced no output json (rc={res.returncode}): {res.stderr}")
            rep_data = json.loads(rep_json.read_text(encoding="utf-8"))
            report["replay"] = rep_data
            report["server_health"] = health
            report["ok"] = bool(rep_data.get("ok", False))
            return report
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


def _selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="rebot_colab_kit_st_") as td:
        root = Path(td)
        ds = root / "lerobot_ds"
        (ds / "meta").mkdir(parents=True)
        (ds / "data" / "chunk-000").mkdir(parents=True)
        (ds / "data" / "chunk-000" / "file-000.parquet").write_bytes(b"PARQUET_STUB")
        info = {
            "codebase_version": "v3.0",
            "fps": 30,
            "features": {
                "observation.images.wrist": {"dtype": "video", "shape": [240, 320, 3]},
                "observation.state": {"dtype": "float32", "shape": [7]},
                "action": {"dtype": "float32", "shape": [7]},
            },
        }
        (ds / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
        summary_ok = {
            "codebase_version": "v3.0",
            "split_filter": "train",
            "action_semantics": "next_grid_q_cmd_at_t_plus_1_over_fps",
            "episodes_exported": 4,
            "frames_after_noop": 240,
        }
        (ds / "export_summary.json").write_text(json.dumps(summary_ok), encoding="utf-8")

        tar_path = root / "bundle.tar"
        pack_rep = pack_dataset(ds, tar_path)
        assert tar_path.is_file() and pack_rep["episodes_exported"] == 4
        with tarfile.open(tar_path, "r") as tf:
            names = tf.getnames()
            assert "meta/info.json" in names and "colab_bundle_manifest.json" in names
            assert "_rebot_tools/train_smolvla.py" in names
            assert "_rebot_tools/smolvla_server.py" in names
            bm = json.loads(tf.extractfile("colab_bundle_manifest.json").read().decode("utf-8"))
            assert bm["rebot_tools"]["_rebot_tools/train_smolvla.py"] == _file_sha256(TOOLS_DIR / "train_smolvla.py")
            assert bm["rebot_tools"]["_rebot_tools/smolvla_server.py"] == _file_sha256(TOOLS_DIR / "smolvla_server.py")

        # Negative check: val_holdout / all split must be rejected.
        (ds / "export_summary.json").write_text(json.dumps({**summary_ok, "split_filter": "all"}), encoding="utf-8")
        try:
            pack_dataset(ds, root / "bad.tar")
            raise AssertionError("expected split_filter=all rejection")
        except ValueError:
            pass

        # Checkpoint verification positive + negative (6D) check.
        run_dir = root / "run_7d"
        pm = run_dir / "checkpoints" / "002000" / "pretrained_model"
        pm.mkdir(parents=True)
        (pm / "model.safetensors").write_bytes(b"STUB")
        (pm / "config.json").write_text(
            json.dumps({
                "type": "act",
                "input_features": {"observation.state": {"shape": [7]}},
                "output_features": {"action": {"shape": [7]}},
            }),
            encoding="utf-8",
        )
        (run_dir / "train_contract.json").write_text(json.dumps({"state_dim": 7}), encoding="utf-8")
        vrep = verify_checkpoint(run_dir)
        assert vrep["ok"] and vrep["state_shape"] == [7] and vrep["contract_verified"] and vrep["policy_type"] == "act"

        bad_pm = root / "bad_6d"
        bad_pm.mkdir(parents=True)
        (bad_pm / "model.safetensors").write_bytes(b"STUB")
        (bad_pm / "config.json").write_text(
            json.dumps({
                "input_features": {"observation.state": {"shape": [6]}},
                "output_features": {"action": {"shape": [7]}},
            }),
            encoding="utf-8",
        )
        try:
            verify_checkpoint(bad_pm)
            raise AssertionError("expected 6D checkpoint rejection")
        except ValueError:
            pass

    print("COLAB_SMOLVLA_KIT_SELFTEST_OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    pk = sub.add_parser("pack-dataset", help="verify train LeRobot v3 dataset & pack into a single .tar")
    pk.add_argument("--dataset-dir", default=str(DATASETS_ROOT / "lerobot_v3"))
    pk.add_argument("--out-tar", default=str(DATASETS_ROOT / "colab_bundles" / "rebot_smolvla_train.tar"))
    pk.add_argument("--bundle-name", default=None)

    vk = sub.add_parser("verify-checkpoint", help="verify downloaded 7D checkpoint (+ optional local shadow replay)")
    vk.add_argument("--checkpoint", required=True)
    vk.add_argument("--replay-episode", default=None)
    vk.add_argument("--max-replay-steps", type=int, default=12)
    vk.add_argument("--vla-python", default=DEFAULT_VLA_PY)
    vk.add_argument("--ctrl-python", default=DEFAULT_CTRL_PY)
    vk.add_argument("--policy-type", choices=("smolvla", "act"), default=None)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    if args.cmd == "pack-dataset":
        out = pack_dataset(args.dataset_dir, args.out_tar, bundle_name=args.bundle_name)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "verify-checkpoint":
        out = verify_checkpoint(
            args.checkpoint,
            replay_episode=args.replay_episode,
            max_replay_steps=args.max_replay_steps,
            vla_python=args.vla_python,
            ctrl_python=args.ctrl_python,
            policy_type=args.policy_type,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if out.get("ok") else 3
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
