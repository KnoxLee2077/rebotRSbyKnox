"""L1 facade for the rebotRS Rust numeric kernels (task book 20261129-03).

Lazy loader: importing this module never loads the native extension. Call
``require_rust_core()`` to validate ABI/API version, required exports and
capabilities before any backend is allowed to dispatch to Rust.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any, Optional

_EXPECTED_ABI = 1
_EXPECTED_API_PREFIX = "rebot_rust_core/"
_REQUIRED_EXPORTS = (
    "neighbor_support_filter",
    "TemporalMedian",
    "backproject_pixels",
    "build_voxel_esdf_core",
    "build_mesh_packed",
    "place_grid_build",
    "place_grid_finish",
    "place_evaluate_yaws_batch",
    "build_planning_tristate_grid_core",
    "obb_grid_counts_batch",
    "trimmed_icp_rigid",
    "nbv_visibility_gain_batch",
)

_mod: Optional[Any] = None
_load_error: Optional[BaseException] = None


def _candidate_names() -> list[str]:
    return ["_rebot_rust_core"]


def _try_import() -> Any:
    for name in _candidate_names():
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    # Last resort: look for a wheel-installed .so next to this package dir.
    here = Path(__file__).resolve().parent
    for so in sorted(here.glob("_rebot_rust_core*.so")):
        try:
            return importlib.import_module(so.stem)
        except ImportError:
            continue
    raise ImportError("_rebot_rust_core extension not found")


def rust_core_available() -> bool:
    """True iff the extension imports and passes version/export checks."""
    global _mod, _load_error
    if _mod is not None:
        return True
    if _load_error is not None:
        return False
    try:
        mod = _try_import()
        require_rust_core(mod)
    except BaseException as exc:  # noqa: BLE001 - facade reports, never raises here
        _load_error = exc
        return False
    _mod = mod
    return True


def require_rust_core(mod: Optional[Any] = None) -> Any:
    """Return the validated ``_rebot_rust_core`` module or raise.

    Raises ImportError/RuntimeError on missing wheel, ABI/API mismatch or a
    missing required export — callers must treat this as fail-closed.
    """
    global _mod, _load_error
    if mod is None:
        if _mod is not None:
            return _mod
        if _load_error is not None:
            raise _load_error
        try:
            mod = _try_import()
        except ImportError as exc:
            _load_error = exc
            raise
    abi = getattr(mod, "__abi__", None)
    ver = getattr(mod, "__version__", None)
    if abi != _EXPECTED_ABI:
        raise RuntimeError(
            f"rust_core ABI mismatch: expected {_EXPECTED_ABI}, got {abi!r}"
        )
    if not isinstance(ver, str) or not ver.startswith(_EXPECTED_API_PREFIX):
        raise RuntimeError(f"rust_core API version mismatch: {ver!r}")
    missing = [name for name in _REQUIRED_EXPORTS if not hasattr(mod, name)]
    if missing:
        raise RuntimeError(f"rust_core missing exports: {missing}")
    _mod = mod
    _load_error = None
    return mod


def reset_for_tests() -> None:
    """Test hook: forget the cached module/error."""
    global _mod, _load_error
    _mod = None
    _load_error = None


def _require_exports(feature: str, names: tuple[str, ...], mod: Optional[Any] = None) -> Any:
    """Fail-closed verifier for Batch 3 opt-in Rust extension capabilities."""
    rc = require_rust_core(mod)
    missing = [name for name in names if not hasattr(rc, name)]
    if missing:
        raise RuntimeError(
            f"rust_core missing {feature} exports {missing}; "
            "rebuild/install rebot_rust_core >= 0.3.0"
        )
    return rc


def require_rust_container_rim(mod: Optional[Any] = None) -> Any:
    """Verify N7 container-rim Rust kernels exist (fail-closed)."""
    return _require_exports(
        "container_rim (N7)",
        ("inspect_in_hand_object_core", "fit_cylinder_rim_core", "fit_rim_locked_radius_core"),
        mod,
    )


def require_rust_nbv_overlap(mod: Optional[Any] = None) -> Any:
    """Verify N8 symmetric-NN overlap kernel exists (fail-closed)."""
    return _require_exports("nbv_overlap (N8)", ("symmetric_nn_stats_core",), mod)


def require_rust_live_map(mod: Optional[Any] = None) -> Any:
    """Verify N9 PersistentWorldMapCore & CC helpers exist (fail-closed)."""
    return _require_exports(
        "live_world_map (N9)",
        ("PersistentWorldMapCore", "occ_connected_components_stats_core"),
        mod,
    )


__all__ = [
    "require_rust_core",
    "require_rust_container_rim",
    "require_rust_nbv_overlap",
    "require_rust_live_map",
    "rust_core_available",
    "reset_for_tests",
]
