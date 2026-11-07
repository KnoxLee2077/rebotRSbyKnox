"""rebot_rs — the post-refactor RS arm layer.

Thin package bridging the OFFICIAL reBotArm_control_py control law into
this repo's hardware workflow. It does NOT re-implement dynamics, IK or
trajectories: the reference package is put on sys.path once, here, and
everything downstream imports it directly.

Layout:
  safety.py      pose/feedback validation, smoothstep, stiffness fade
  bus.py         CAN open/close, passive scan/read, double-confirm zero
  route_latch.py controlled route travel + latch-pause (no hand-push)
  gravity_comp.py SafeGravityCompensation — official g(q) + velocity lock
  cli.py         scan / read / zero / float / stand / home entry points
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_REFERENCE = _REPO / 'reference' / 'reBotArm_control_py'
if str(_REFERENCE) not in sys.path:
    sys.path.insert(0, str(_REFERENCE))
for _p in (str(_REPO / 'src'), str(_REPO / 'scripts')):
    if _p not in sys.path:
        sys.path.append(_p)

from .safety import ARM_JOINTS, deg_line, fade, precheck_feedback, valid_pose  # noqa: E402
from .route_latch import RouteController, lift_gains, load_lift_path, travel_route  # noqa: E402

__all__ = [
    'ARM_JOINTS', 'deg_line', 'fade', 'precheck_feedback', 'valid_pose',
    'RouteController', 'lift_gains', 'load_lift_path', 'travel_route',
]

LIFT_PATH = _REPO / 'config' / 'rs_lift_path.json'
