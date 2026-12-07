#!/usr/bin/env python3
"""Two-profile SmolVLA fine-tuning wrapper (20261204-01 Rev.1 T5).

Runs in ``rebot-vla``.  The wrapper patches the smolvla_base 6-D feature
contract before lerobot-train starts, refuses val_holdout exports, forces the
scheduler horizon to the requested step count, and writes train_contract.json
from the checkpoint that was actually saved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Optional

SELF_DIR = Path(__file__).resolve().parent
REPO_ROOT = SELF_DIR.parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(SELF_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from smolvla_server import resolve_checkpoint_dir  # noqa: E402

PROFILES = {
    "local_smoke": {"batch_size": 2, "steps": 10, "save_freq": 10, "num_workers": 2},
    "local_act": {"batch_size": 8, "steps": 20000, "save_freq": 2000, "num_workers": 4},
    "colab_train": {"batch_size": 8, "steps": 20000, "save_freq": 2000, "num_workers": 4},
}
PHOTOMETRIC_TFS = {
    "brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}},
    "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}},
    "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}},
    "hue": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue": [-0.05, 0.05]}},
    "sharpness": {"weight": 1.0, "type": "SharpnessJitter", "kwargs": {"sharpness": [0.5, 1.5]}},
    # Spatial affine warping is deliberately disabled: it corrupts the exact
    # wrist/global crop geometry the runtime client reproduces.
    "affine": {"weight": 0.0, "type": "RandomAffine", "kwargs": {"degrees": [-5.0, 5.0], "translate": [0.05, 0.05]}},
}


def load_export_summary(dataset_dir: str | Path) -> dict[str, Any]:
    p = Path(dataset_dir).expanduser() / "export_summary.json"
    if not p.is_file():
        raise FileNotFoundError(f"dataset export_summary.json missing: {p}")
    summary = json.loads(p.read_text(encoding="utf-8"))
    split_filter = str(summary.get("split_filter") or "")
    if split_filter != "train":
        raise ValueError(
            f"refusing to train on split_filter={split_filter!r}; strict whitelist requires 'train'"
        )
    if str(summary.get("action_semantics") or "") != "next_grid_q_cmd_at_t_plus_1_over_fps":
        raise ValueError(f"unexpected action_semantics: {summary.get('action_semantics')!r}")
    return summary


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_or_link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def _base_snapshot_dir(base: str, hf_home: str | Path, *, allow_online: bool = False) -> Path:
    p = Path(base).expanduser()
    if p.is_dir():
        if (p / "config.json").is_file():
            return p.resolve()
        resolved = resolve_checkpoint_dir(p)
        if resolved["kind"] == "local":
            return Path(resolved["path"]).resolve()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        repo_id=base,
        cache_dir=(str(Path(hf_home) / "hub") if (Path(hf_home) / "hub").is_dir() else str(hf_home)),
        local_files_only=(not bool(allow_online)),
        allow_patterns=["config.json", "model.safetensors", "policy_preprocessor*", "policy_postprocessor*"],
    )).resolve()


def _patch_feature_shapes(cfg: dict[str, Any], *, state_dim: int = 7, action_dim: int = 7) -> dict[str, Any]:
    out = json.loads(json.dumps(cfg))
    inp = out.setdefault("input_features", {})
    if "observation.state" not in inp:
        raise ValueError("base config lacks input_features.observation.state")
    inp["observation.state"]["shape"] = [int(state_dim)]
    outp = out.setdefault("output_features", {})
    if "action" not in outp:
        raise ValueError("base config lacks output_features.action")
    outp["action"]["shape"] = [int(action_dim)]
    out["push_to_hub"] = False
    return out


def prepare_patched_pretrained(
    base: str,
    out_dir: str | Path,
    *,
    include_global: bool,
    hf_home: str | Path = "/mnt/rebot/vla_cache/hf",
    state_dim: int = 7,
    action_dim: int = 7,
    chunk_size: int = 16,
    allow_online: bool = False,
) -> Path:
    """Create a symlink-backed smolvla_base copy whose config is 7-D.

    lerobot 0.6.2 factory.py only replaces input_features when the checkpoint
    config leaves it empty; smolvla_base declares a non-empty 6-D state.  The
    patched copy is placed alongside ``out_dir`` rather than inside it so
    ``lerobot-train`` sees a clean, non-existent ``--output_dir``.
    """
    cs = int(chunk_size)
    if cs <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size!r}")
    src = _base_snapshot_dir(base, hf_home, allow_online=allow_online)
    out_p = Path(out_dir).expanduser().resolve()
    dst = out_p.parent / f".{out_p.name}_patched_smolvla_base_7d"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    patched = _patch_feature_shapes(cfg, state_dim=state_dim, action_dim=action_dim)
    patched["empty_cameras"] = 1 if include_global else 2
    patched["chunk_size"] = cs
    patched["n_action_steps"] = cs
    (dst / "config.json").write_text(json.dumps(patched, indent=2), encoding="utf-8")
    for item in src.iterdir():
        if item.name == "config.json" or item.name.startswith("."):
            continue
        if item.is_file() or item.is_symlink():
            _copy_or_link(item, dst / item.name)
    # Processor JSONs are patched for inspection/fail-fast consistency.  Their
    # safetensors remain linked; lerobot-train overrides normalization stats
    # with the exported dataset statistics before optimization starts.
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        p = dst / name
        if p.exists():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                for step in obj.get("steps", []):
                    feats = step.get("config", {}).get("features", {})
                    if "observation.state" in feats:
                        feats["observation.state"]["shape"] = [state_dim]
                    if "action" in feats:
                        feats["action"]["shape"] = [action_dim]
                if p.is_symlink():
                    p.unlink()
                p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
            except Exception:
                pass
    return dst


def build_train_command(
    *,
    dataset_dir: str | Path,
    output_dir: str | Path,
    patched_pretrained: Optional[str | Path] = None,
    profile: str,
    include_global: bool,
    repo_id: str,
    steps: Optional[int] = None,
    image_transforms: bool = True,
    lerobot_train_bin: str = "/home/knox/miniforge3/envs/rebot-vla/bin/lerobot-train",
    policy_type: str = "smolvla",
    chunk_size: int = 16,
    act_scratch_backbone: bool = False,
) -> list[str]:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {sorted(PROFILES)}")
    ptype = str(policy_type or "smolvla").strip().lower()
    if ptype not in ("smolvla", "act"):
        raise ValueError(f"unknown policy_type {policy_type!r}; expected smolvla|act")
    cs = int(chunk_size)
    if isinstance(chunk_size, bool) or cs <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    pr = dict(PROFILES[profile])
    nsteps = int(steps if steps is not None else pr["steps"])
    if nsteps <= 0:
        raise ValueError("steps must be positive")
    save_freq = min(int(pr["save_freq"]), nsteps)
    cmd = [
        str(lerobot_train_bin),
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={Path(dataset_dir).expanduser()}",
        "--dataset.video_backend=pyav",
        f"--policy.type={ptype}",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--policy.chunk_size={cs}",
        f"--policy.n_action_steps={cs}",
    ]
    if ptype == "smolvla":
        if patched_pretrained is None:
            raise ValueError("patched_pretrained is required for policy_type='smolvla'")
        rename = {"observation.images.wrist": "observation.images.camera1"}
        empty_cams = 2
        if include_global:
            rename["observation.images.global"] = "observation.images.camera2"
            empty_cams = 1
        cmd.extend([
            f"--policy.pretrained_path={Path(patched_pretrained).expanduser()}",
            f"--policy.empty_cameras={empty_cams}",
            f"--policy.scheduler_decay_steps={nsteps}",
            f"--policy.scheduler_warmup_steps={min(1000, max(1, nsteps // 10))}",
            f"--rename_map={json.dumps(rename, separators=(',', ':'))}",
        ])
    else:
        if act_scratch_backbone:
            cmd.append("--policy.pretrained_backbone_weights=null")
    cmd.extend([
        f"--output_dir={Path(output_dir).expanduser()}",
        f"--batch_size={int(pr['batch_size'])}",
        f"--steps={nsteps}",
        f"--save_freq={save_freq}",
        f"--num_workers={int(pr['num_workers'])}",
        "--save_checkpoint=true",
        "--wandb.enable=false",
    ])
    if image_transforms:
        cmd.extend([
            "--dataset.image_transforms.enable=true",
            f"--dataset.image_transforms.tfs={json.dumps(PHOTOMETRIC_TFS, separators=(',', ':'))}",
        ])
    else:
        cmd.append("--dataset.image_transforms.enable=false")
    return cmd


def validate_saved_contract(
    pretrained_dir: str | Path,
    *,
    expected_chunk_size: Optional[int] = None,
) -> dict[str, Any]:
    cfg_p = Path(pretrained_dir) / "config.json"
    if not cfg_p.is_file():
        raise FileNotFoundError(f"saved checkpoint config missing: {cfg_p}")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    st = cfg.get("input_features", {}).get("observation.state", {}).get("shape")
    ac = cfg.get("output_features", {}).get("action", {}).get("shape")
    if list(st or []) != [7] or list(ac or []) != [7]:
        raise ValueError(f"saved checkpoint contract mismatch: state={st}, action={ac}")
    if expected_chunk_size is not None:
        got_cs = cfg.get("chunk_size")
        if isinstance(got_cs, bool) or got_cs is None or int(got_cs) != int(expected_chunk_size):
            raise ValueError(f"saved checkpoint chunk_size mismatch: expected={expected_chunk_size}, got={got_cs!r}")
    return cfg


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, p)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def finalize_train_contract(
    *,
    output_dir: str | Path,
    dataset_dir: str | Path,
    export_summary: dict[str, Any],
    cmd: list[str],
    profile: str,
    include_global: bool,
    image_transforms: bool,
    patched_pretrained: Optional[str | Path] = None,
    policy_type: str = "smolvla",
    chunk_size: int = 16,
) -> dict[str, Any]:
    out = Path(output_dir).expanduser()
    resolved = resolve_checkpoint_dir(out)
    if resolved["kind"] != "local":
        raise RuntimeError(f"training did not produce a local checkpoint: {resolved}")
    pretrained = Path(resolved["path"])
    saved_cfg = validate_saved_contract(pretrained, expected_chunk_size=int(chunk_size))
    summary_path = Path(dataset_dir).expanduser() / "export_summary.json"
    contract = {
        "schema_version": "20261207-02.rev1",
        "policy_type": str(policy_type),
        "action_semantics": "next_grid_q_cmd_at_t_plus_1_over_fps",
        "state_dim": 7,
        "action_dim": 7,
        "chunk_size": int(chunk_size),
        "stream_horizon_steps": 8,
        "replan_steps": 4,
        "profile": profile,
        "include_global": bool(include_global),
        "image_transforms": bool(image_transforms),
        "affine_weight": (PHOTOMETRIC_TFS["affine"]["weight"] if image_transforms else None),
        "dataset_dir": str(Path(dataset_dir).expanduser()),
        "dataset_summary_sha256": file_sha256(summary_path),
        "dataset_frames_after_noop": export_summary.get("frames_after_noop"),
        "dataset_episodes_exported": export_summary.get("episodes_exported"),
        "wrist_preprocess": export_summary.get("wrist_preprocess"),
        "global_preprocess": export_summary.get("global_preprocess"),
        "patched_pretrained": (str(Path(patched_pretrained).expanduser()) if patched_pretrained else None),
        "resolved_checkpoint": str(pretrained),
        "input_features": saved_cfg.get("input_features"),
        "output_features": saved_cfg.get("output_features"),
        "train_command": list(cmd),
    }
    atomic_write_json(out / "train_contract.json", contract)
    return contract


def run_training(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    summary = load_export_summary(dataset_dir)
    include_global = bool(summary.get("include_global", False)) and not bool(args.no_global)
    allow_online = bool(getattr(args, "allow_online", False))
    policy_type = str(getattr(args, "policy_type", "smolvla") or "smolvla").strip().lower()
    chunk_size = int(getattr(args, "chunk_size", 16))
    if chunk_size <= 0:
        raise ValueError(f"--chunk-size must be positive, got {chunk_size!r}")
    patched: Optional[Path] = None
    if policy_type == "smolvla":
        patched = prepare_patched_pretrained(
            args.base, output_dir, include_global=include_global, hf_home=args.hf_home,
            chunk_size=chunk_size, allow_online=allow_online,
        )
    cmd = build_train_command(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        patched_pretrained=patched,
        profile=args.profile,
        include_global=include_global,
        repo_id=str(summary.get("repo_id") or "local/rebot_grasp"),
        steps=args.steps,
        image_transforms=not bool(args.no_image_transforms),
        lerobot_train_bin=args.lerobot_train_bin,
        policy_type=policy_type,
        chunk_size=chunk_size,
        act_scratch_backbone=bool(getattr(args, "act_scratch_backbone", False)),
    )
    print(f"[train-vla:{policy_type}] " + " ".join(cmd), flush=True)
    if args.dry_command:
        return 0
    env = dict(os.environ)
    env["HF_HOME"] = str(args.hf_home)
    env["TORCH_HOME"] = str(Path(getattr(args, "torch_home", "/mnt/rebot/vla_cache/torch")).expanduser())
    if not allow_online:
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        print(f"FATAL: lerobot-train failed rc={proc.returncode}", file=sys.stderr)
        return proc.returncode
    try:
        contract = finalize_train_contract(
            output_dir=output_dir,
            dataset_dir=dataset_dir,
            export_summary=summary,
            cmd=cmd,
            profile=args.profile,
            include_global=include_global,
            image_transforms=not bool(args.no_image_transforms),
            patched_pretrained=patched,
            policy_type=policy_type,
            chunk_size=chunk_size,
        )
    except Exception as exc:
        print(f"FATAL: checkpoint contract validation failed: {exc}", file=sys.stderr)
        return 2
    print(f"[train-vla] TRAIN_CONTRACT_OK {contract['resolved_checkpoint']}", flush=True)
    return 0


def _selftest() -> None:
    with tempfile.TemporaryDirectory(prefix="train_smolvla_selftest_") as td:
        root = Path(td)
        ds = root / "ds"
        ds.mkdir()
        summary = {
            "repo_id": "local/rebot_test", "split_filter": "train", "include_global": True,
            "action_semantics": "next_grid_q_cmd_at_t_plus_1_over_fps", "frames_after_noop": 12,
            "episodes_exported": 2,
            "wrist_preprocess": {"size": [320, 240], "crop_mode": "center", "roi_norm": None},
            "global_preprocess": {"size": [320, 240], "crop_mode": "roi", "roi_norm": [0.15, 0.2, 0.85, 0.9]},
        }
        (ds / "export_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        assert load_export_summary(ds)["split_filter"] == "train"
        for bad_split in ("val_holdout", "val_in_dist", "all", ""):
            bad = dict(summary, split_filter=bad_split)
            (ds / "export_summary.json").write_text(json.dumps(bad), encoding="utf-8")
            try:
                load_export_summary(ds)
                raise AssertionError(f"split_filter={bad_split!r} must be refused")
            except ValueError:
                pass
        (ds / "export_summary.json").write_text(json.dumps(summary), encoding="utf-8")

        base = root / "base"
        base.mkdir()
        cfg6 = {
            "type": "smolvla",
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [6]},
                "observation.images.camera1": {"type": "VISUAL", "shape": [3, 256, 256]},
                "observation.images.camera2": {"type": "VISUAL", "shape": [3, 256, 256]},
                "observation.images.camera3": {"type": "VISUAL", "shape": [3, 256, 256]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [6]}},
            "push_to_hub": True,
        }
        (base / "config.json").write_text(json.dumps(cfg6), encoding="utf-8")
        (base / "model.safetensors").write_bytes(b"not-a-real-smoke-weight")
        out = root / "out"
        patched = prepare_patched_pretrained(str(base), out, include_global=True, chunk_size=16)
        assert not out.exists(), "prepare_patched_pretrained must not create output_dir before lerobot-train"
        pc = json.loads((patched / "config.json").read_text(encoding="utf-8"))
        assert pc["input_features"]["observation.state"]["shape"] == [7]
        assert pc["output_features"]["action"]["shape"] == [7]
        assert pc["empty_cameras"] == 1 and pc["push_to_hub"] is False
        assert pc["chunk_size"] == 16 and pc["n_action_steps"] == 16

        cmd = build_train_command(
            dataset_dir=ds, output_dir=out, patched_pretrained=patched, profile="local_smoke",
            include_global=True, repo_id="local/rebot_test", policy_type="smolvla", chunk_size=16,
        )
        joined = "\n".join(cmd)
        assert "--batch_size=2" in cmd and "--steps=10" in cmd
        assert "--policy.chunk_size=16" in cmd and "--policy.n_action_steps=16" in cmd
        assert "--policy.scheduler_decay_steps=10" in cmd
        assert "--policy.scheduler_warmup_steps=1" in cmd
        assert '"affine":{"weight":0.0' in joined
        assert '"brightness":{"weight":1.0' in joined
        cmd_colab = build_train_command(
            dataset_dir=ds, output_dir=out, patched_pretrained=patched, profile="colab_train",
            include_global=False, repo_id="local/rebot_test", image_transforms=False,
        )
        assert "--batch_size=8" in cmd_colab and "--policy.scheduler_decay_steps=20000" in cmd_colab
        assert "--policy.empty_cameras=2" in cmd_colab
        assert "--dataset.image_transforms.enable=false" in cmd_colab

        cmd_act = build_train_command(
            dataset_dir=ds, output_dir=out, profile="local_act",
            include_global=False, repo_id="local/rebot_test", policy_type="act", chunk_size=16,
            act_scratch_backbone=True,
        )
        act_joined = "\n".join(cmd_act)
        assert "--policy.type=act" in cmd_act
        assert "--policy.chunk_size=16" in cmd_act and "--policy.n_action_steps=16" in cmd_act
        assert "--policy.pretrained_backbone_weights=null" in cmd_act
        assert "empty_cameras" not in act_joined and "scheduler_decay_steps" not in act_joined and "scheduler_warmup_steps" not in act_joined

        # Simulate the exact checkpoint layout lerobot-train writes, then prove
        # the post-training contract assertion/atomic contract writer.
        pm = out / "checkpoints" / "000010" / "pretrained_model"
        pm.mkdir(parents=True)
        shutil.copy2(patched / "config.json", pm / "config.json")
        (pm / "model.safetensors").write_bytes(b"x")
        contract = finalize_train_contract(
            output_dir=out, dataset_dir=ds, export_summary=summary, cmd=cmd,
            profile="local_smoke", include_global=True, image_transforms=True,
            patched_pretrained=patched, policy_type="smolvla", chunk_size=16,
        )
        assert contract["input_features"]["observation.state"]["shape"] == [7]
        assert contract["chunk_size"] == 16 and contract["stream_horizon_steps"] == 8
        assert (out / "train_contract.json").is_file()
        try:
            validate_saved_contract(pm, expected_chunk_size=8)
            raise AssertionError("chunk_size mismatch must raise ValueError")
        except ValueError:
            pass
    print("TRAIN_SMOLVLA_SELFTEST_OK")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="local_smoke")
    ap.add_argument("--policy-type", choices=("smolvla", "act"), default="smolvla")
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--dataset-dir")
    ap.add_argument("--output-dir")
    ap.add_argument("--base", default="lerobot/smolvla_base")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--hf-home", default="/mnt/rebot/vla_cache/hf")
    ap.add_argument("--torch-home", default="/mnt/rebot/vla_cache/torch")
    ap.add_argument("--act-scratch-backbone", action="store_true")
    ap.add_argument("--no-global", action="store_true")
    ap.add_argument("--no-image-transforms", action="store_true")
    ap.add_argument("--allow-online", action="store_true")
    ap.add_argument("--dry-command", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--lerobot-train-bin", default=shutil.which("lerobot-train") or "/home/knox/miniforge3/envs/rebot-vla/bin/lerobot-train")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        _selftest()
        return 0
    if not args.dataset_dir or not args.output_dir:
        print("FATAL: --dataset-dir and --output-dir are required", file=sys.stderr)
        return 2
    try:
        return run_training(args)
    except Exception as exc:
        print(f"FATAL: train_smolvla failed before training: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
