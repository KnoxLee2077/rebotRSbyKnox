"""Fail-closed configuration loader for papers/vla_pick_insert."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

import yaml

PAPER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_ROOT.parents[1]
DEVARM_ROOT = REPO_ROOT / "reference" / "reBot-DevArm-Grasp"
CONFIGS_DIR = Path(__file__).resolve().parent

for _p in (str(REPO_ROOT), str(DEVARM_ROOT), str(DEVARM_ROOT / "utils")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.smolvla_client import parse_smolvla_hybrid_config  # noqa: E402


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two mappings without mutating inputs."""
    out: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in dict(override).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing YAML config: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping in {path}, got {type(data).__name__}")
    return data


def _resolve_task_path(task_yaml: str | Path) -> Path:
    p = Path(task_yaml)
    if p.is_file():
        return p
    cand = CONFIGS_DIR / str(task_yaml)
    if cand.is_file():
        return cand
    if not str(task_yaml).endswith(".yaml"):
        cand2 = CONFIGS_DIR / f"{task_yaml}.yaml"
        if cand2.is_file():
            return cand2
    raise FileNotFoundError(f"Task config not found: {task_yaml}")


def load_experiments_catalog() -> dict[str, Any]:
    return _read_yaml(CONFIGS_DIR / "experiments.yaml")


def resolve_method_spec(method_name: str) -> dict[str, Any]:
    catalog = load_experiments_catalog()
    methods = catalog.get("methods") or {}
    ablations = catalog.get("ablations") or {}
    if method_name in methods:
        spec = copy.deepcopy(methods[method_name])
        spec["name"] = method_name
        spec["group"] = "methods"
    elif method_name in ablations:
        spec = copy.deepcopy(ablations[method_name])
        spec["name"] = method_name
        spec["group"] = "ablations"
    else:
        raise KeyError(f"Unknown method/ablation {method_name!r}")
    if spec.get("policy_type") not in ("smolvla", "act"):
        raise ValueError(f"Invalid policy_type in {method_name!r}: {spec.get('policy_type')!r}")
    if spec.get("recovery_mode") not in ("none", "blind_rollback", "home_reset", "partial_retreat"):
        raise ValueError(f"Invalid recovery_mode in {method_name!r}: {spec.get('recovery_mode')!r}")
    return spec


def load_paper_config(
    task_yaml: Optional[str | Path] = None,
    method_name: Optional[str] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Load default.yaml merged with base_vla.yaml, optional task YAML, and overrides.

    Does NOT modify default.yaml on disk. Validates smolvla_hybrid contract and
    checks paper_runtime.exec_steps <= smolvla_hybrid.horizon_steps fail-closed.
    """
    default_cfg = _read_yaml(DEVARM_ROOT / "config" / "default.yaml")
    base_vla_cfg = _read_yaml(CONFIGS_DIR / "base_vla.yaml")
    merged = deep_merge(default_cfg, base_vla_cfg)

    if task_yaml is not None:
        task_cfg = _read_yaml(_resolve_task_path(task_yaml))
        merged = deep_merge(merged, {"task": task_cfg})

    if overrides is not None:
        merged = deep_merge(merged, overrides)

    scfg = parse_smolvla_hybrid_config(merged.get("smolvla_hybrid") or {})
    pr = merged.get("paper_runtime") or {}
    exec_steps = pr.get("exec_steps", 8)
    if isinstance(exec_steps, bool) or not isinstance(exec_steps, int) or exec_steps <= 0:
        raise ValueError(f"paper_runtime.exec_steps must be positive int, got {exec_steps!r}")
    if exec_steps > scfg.horizon_steps:
        raise ValueError(
            f"paper_runtime.exec_steps ({exec_steps}) must be <= smolvla_hybrid.horizon_steps ({scfg.horizon_steps})"
        )

    merged["smolvla_hybrid_parsed"] = scfg
    if method_name is not None:
        merged["method_spec"] = resolve_method_spec(method_name)
    return merged
