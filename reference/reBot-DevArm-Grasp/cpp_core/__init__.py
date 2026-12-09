"""cpp_core — C++ planner/RT cores for task book 20261124-01.

Backend selection contract (task book §0 red line 6):
  * ``planner_backend`` / ``rt_backend`` default to ``"python"``.
  * ``"cpp"`` explicitly requested but ``_rebot_cpp_core`` cannot be
    imported -> :func:`resolve_backend` raises BEFORE power-on; never a
    silent fallback.

The extension itself is imported lazily so ``import cpp_core`` always
works (scripts, tests and offline checks run fine without the .so).
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Optional

_VALID = ("python", "cpp")

# Process-wide resolved planner backend. ``make_controller_ik_check``
# consults this when its ``planner_backend`` kwarg is left at None, so the
# ~15 existing call sites (main.py / grasp_flow.py / safe_exit.py lift
# checks) all pick up the one resolution ``main`` performs before
# power-on. Default stays "python" — the old path everywhere.
_PLANNER_BACKEND = "python"
_RT_BACKEND = "python"


def set_planner_backend(backend: str) -> None:
    """Record the resolved planner backend ("python" | "cpp")."""
    global _PLANNER_BACKEND
    _PLANNER_BACKEND = str(backend)


def active_planner_backend() -> str:
    return _PLANNER_BACKEND


def set_rt_backend(backend: str) -> None:
    """Record the resolved rt backend (T7)."""
    global _RT_BACKEND
    _RT_BACKEND = str(backend)


def active_rt_backend() -> str:
    return _RT_BACKEND


def is_available() -> bool:
    """True when the compiled extension can be imported."""
    try:
        importlib.import_module("cpp_core._rebot_cpp_core")
        return True
    except Exception:
        return False


def build_info() -> Optional[dict]:
    """``_rebot_cpp_core.__build_info__`` or None when unavailable."""
    try:
        mod = importlib.import_module("cpp_core._rebot_cpp_core")
        return dict(getattr(mod, "__build_info__", {}))
    except Exception:
        return None


_VISION_EXPORTS = (
    "flying_pixels", "mask_cloud_base", "measure_local_table_z",
    "fit_table_plane_base",
    "canonicalize_parallel_gripper_tcp_rotation",
    "rotation_matrix_to_euler_zyx", "mat4_to_pose6d")


def vision_available() -> bool:
    """True when the compiled extension exposes the complete T4 vision API."""
    try:
        mod = importlib.import_module("cpp_core._rebot_cpp_core")
        return all(hasattr(mod, name) for name in _VISION_EXPORTS)
    except Exception:
        return False


# Task book 20261208-03a: the retired L1 3D kernels live in cpp now.
# The export lists are the exact 18 PyO3 names — any missing symbol makes the
# checkers fail-closed so Python callers never run a half-migrated backend.
_SPATIAL_3D_EXPORTS = (
    "neighbor_support_filter", "TemporalMedian", "backproject_pixels",
    "build_voxel_esdf_core", "build_mesh_packed",
    "build_planning_tristate_grid_core", "obb_grid_counts_batch",
    "occ_connected_components_stats_core", "PersistentWorldMapCore")

_GEOMETRY_3D_EXPORTS = (
    "place_grid_build", "place_grid_finish", "place_evaluate_yaws_batch",
    "inspect_in_hand_object_core", "fit_cylinder_rim_core",
    "fit_rim_locked_radius_core", "trimmed_icp_rigid",
    "nbv_visibility_gain_batch", "symmetric_nn_stats_core")


def spatial_3d_available() -> bool:
    """True when the extension exposes all 9 spatial 3D exports."""
    try:
        mod = importlib.import_module("cpp_core._rebot_cpp_core")
        return all(hasattr(mod, name) for name in _SPATIAL_3D_EXPORTS)
    except Exception:
        return False


def geometry_3d_available() -> bool:
    """True when the extension exposes all 9 geometry 3D exports."""
    try:
        mod = importlib.import_module("cpp_core._rebot_cpp_core")
        return all(hasattr(mod, name) for name in _GEOMETRY_3D_EXPORTS)
    except Exception:
        return False


def require_cpp_spatial_3d(mod: Optional[Any] = None) -> Any:
    """Validated ``_rebot_cpp_core`` module with all spatial 3D exports.

    Fail-closed: raises RuntimeError listing the missing symbols when the
    extension is not compiled or incomplete. Callers mock this hook in tests.
    """
    if mod is None:
        try:
            mod = importlib.import_module("cpp_core._rebot_cpp_core")
        except Exception as exc:
            raise RuntimeError(
                f"cpp spatial 3D backend unavailable: {exc!r} "
                "(build cpp_core first; NO silent fallback)"
            ) from exc
    missing = [n for n in _SPATIAL_3D_EXPORTS if not hasattr(mod, n)]
    if missing:
        raise RuntimeError(
            f"cpp_core._rebot_cpp_core missing spatial 3D exports: {missing}")
    return mod


def require_cpp_geometry_3d(mod: Optional[Any] = None) -> Any:
    """Validated ``_rebot_cpp_core`` module with all geometry 3D exports."""
    if mod is None:
        try:
            mod = importlib.import_module("cpp_core._rebot_cpp_core")
        except Exception as exc:
            raise RuntimeError(
                f"cpp geometry 3D backend unavailable: {exc!r} "
                "(build cpp_core first; NO silent fallback)"
            ) from exc
    missing = [n for n in _GEOMETRY_3D_EXPORTS if not hasattr(mod, n)]
    if missing:
        raise RuntimeError(
            f"cpp_core._rebot_cpp_core missing geometry 3D exports: {missing}")
    return mod


# Task book 20261209-03 T2: the complete RtLoopCore N3 surface the
# zero-GIL native-owned branch (estop + monitor + teach_lock) needs.
# Checked attribute-by-attribute on the RtLoopCore CLASS — any missing
# symbol is a startup exit(2), never a silent partial backend.
_NATIVE_OWNED_RT_METHODS = (
    "configure_native_estop", "load_estop_retrace", "set_estop_paused",
    "force_finish_estop", "release_native_estop", "forget_native_velocity",
    "native_estop_status", "configure_native_teach", "native_teach_begin",
    "native_teach_stiffen", "native_teach_finish", "native_teach_abort",
    "native_teach_status", "gil_acquires")


def require_cpp_native_owned(mod: Optional[Any] = None) -> Any:
    """Validated ``_rebot_cpp_core`` module whose RtLoopCore exposes the
    complete N3 native-owned API (task book 20261209-03 T2).

    Fail-closed: raises RuntimeError listing the missing symbols when the
    extension is not compiled or incomplete. Callers mock this hook in
    tests.
    """
    if mod is None:
        try:
            mod = importlib.import_module("cpp_core._rebot_cpp_core")
        except Exception as exc:
            raise RuntimeError(
                f"cpp native-owned backend unavailable: {exc!r} "
                "(build cpp_core first; NO silent fallback)"
            ) from exc
    core_cls = getattr(mod, "RtLoopCore", None)
    missing = [n for n in _NATIVE_OWNED_RT_METHODS
               if core_cls is None or not hasattr(core_cls, n)]
    if missing:
        raise RuntimeError(
            f"cpp_core._rebot_cpp_core missing native-owned RtLoopCore "
            f"methods: {missing}")
    return mod


def planner_has(attr: str) -> bool:
    """True iff IkPlannerCore in the compiled extension exposes ``attr``."""
    try:
        mod = importlib.import_module("cpp_core._rebot_cpp_core")
        return hasattr(mod.IkPlannerCore, str(attr))
    except Exception:
        return False


def spatial_3d_has(attr: str) -> bool:
    """True iff the compiled extension exposes module-level ``attr`` on top
    of the complete 9-export spatial 3D surface (task book 20261208-03b T1 —
    sibling of ``planner_has`` for opt-in symbols outside
    ``_SPATIAL_3D_EXPORTS`` such as ``obb_grid_counts_batch_exempt``)."""
    try:
        mod = importlib.import_module("cpp_core._rebot_cpp_core")
        return spatial_3d_available() and hasattr(mod, str(attr))
    except Exception:
        return False


def probe_table_plane(table_z_fn: Any) -> Optional[tuple]:
    """Probe ``table_z_fn(x, y)`` for constant/planar affinity -> ('plane', n3, d) or None."""
    if table_z_fn is None:
        return None
    try:
        import numpy as np

        z00 = float(table_z_fn(0.0, 0.0))
        z10 = float(table_z_fn(1.0, 0.0))
        z01 = float(table_z_fn(0.0, 1.0))
        a, b, c = z10 - z00, z01 - z00, z00
        for x, y in ((0.371, -0.623), (-0.913, 0.447)):
            if abs(float(table_z_fn(x, y)) - (a * x + b * y + c)) > 1e-9:
                return None
        return ("plane", np.array([a, b, -1.0], dtype=np.float64), c)
    except Exception:
        return None


def _yaml_backend(cfg: Any, kind: str) -> Optional[str]:
    return (((cfg or {}).get("robot") or {}).get("motion_smoothing") or {}) \
        .get(f"{kind}_backend")


def resolve_backend(cfg: Any, cli: Optional[str], kind: str) -> str:
    """Resolve "python"|"cpp" for kind in {"planner", "rt"}.

    CLI wins over ``robot.motion_smoothing.<kind>_backend``; both default
    to "python". An explicit "cpp" that cannot be satisfied raises —
    the caller must run this before any motor power-on path."""
    key = f"{kind}_backend"
    want = str(cli or _yaml_backend(cfg, kind) or "python").lower()
    if want not in _VALID:
        raise ValueError(
            f"{key} must be 'python' or 'cpp', got {want!r} "
            f"(cli={cli!r}, yaml={_yaml_backend(cfg, kind)!r})")
    if want == "cpp" and not is_available():
        so = Path(__file__).resolve().parent / "_rebot_cpp_core*.so"
        raise RuntimeError(
            f"{key}='cpp' requested but cpp_core._rebot_cpp_core is not "
            f"importable ({so}). Build cpp_core first — NO silent fallback "
            "to the python backend is allowed (task book 20261124-01 §0.6).")
    return want


def build_planner(controller_ns: Any, margin_rad: float):
    """IkPlannerCore bound to the same URDF/params as ``controller_ns``.

    ``controller_ns`` only needs ``_n`` (and optionally ``_ik_solver_params``);
    the C++ side rebuilds pinocchio::Model from the same URDF path the
    Python loader resolved — Boost.Python objects never cross the boundary.
    """
    mod = importlib.import_module("cpp_core._rebot_cpp_core")
    from reBotArm_control_py.kinematics.robot_model import (
        _resolve_urdf, get_end_effector_frame)

    urdf_path, _ = _resolve_urdf(getattr(controller_ns, "_model_path", None)
                                 or None)
    params = getattr(controller_ns, "_ik_solver_params", None)
    pd: dict[str, Any] = {}
    for k in ("max_iter", "tolerance", "step_size", "damping"):
        if params is not None and hasattr(params, k):
            pd[k] = getattr(params, k)
    return mod.IkPlannerCore(
        str(urdf_path), str(get_end_effector_frame()),
        int(getattr(controller_ns, "_n", 6)), pd, float(margin_rad))
