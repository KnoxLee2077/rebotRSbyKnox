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
    is_available,
    planner_has,
    probe_table_plane,
    resolve_backend,
    set_planner_backend,
    set_rt_backend,
    vision_available,
)
