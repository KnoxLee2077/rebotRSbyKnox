"""Thin shim so ``from utils import cpp_backend`` resolves the cpp_core
package from scripts/offline checks (task book 20261124-01).

Everything real lives in ``reference/reBot-DevArm-Grasp/cpp_core/``.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cpp_core import (  # noqa: E402,F401
    active_planner_backend,
    active_rt_backend,
    build_info,
    build_planner,
    geometry_3d_available,
    is_available,
    planner_has,
    probe_table_plane,
    require_cpp_geometry_3d,
    require_cpp_native_owned,
    require_cpp_spatial_3d,
    resolve_backend,
    set_planner_backend,
    set_rt_backend,
    spatial_3d_available,
    spatial_3d_has,
    vision_available,
)
