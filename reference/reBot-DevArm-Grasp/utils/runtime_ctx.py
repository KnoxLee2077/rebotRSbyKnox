"""Typed runtime context dataclasses (L2, D3 2026-12-02).

Pure dependency-free dataclasses bundling hardware and camera handles passed
between L4 orchestration modules (``place_container_flow``, ``place_teach_flow``,
``live_loop``, and future teleop / VLA flows) without growing
``scripts/main.py::_side_session_ops()`` beyond its frozen 74 fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class HardwareContext:
    """Strongly typed hardware/control bundle for L4 flows."""

    controller: Any
    grasp_driver: Any
    estop: Any
    ready_cfg: dict[str, Any]
    grasp_cfg: dict[str, Any]
    j1lead_cfg: Any = None

    @classmethod
    def from_runtime(
        cls,
        *,
        controller: Any,
        grasp_driver: Any,
        estop: Any,
        ready_cfg: Optional[dict[str, Any]] = None,
        grasp_cfg: Optional[dict[str, Any]] = None,
        j1lead_cfg: Any = None,
    ) -> "HardwareContext":
        return cls(
            controller=controller,
            grasp_driver=grasp_driver,
            estop=estop,
            ready_cfg=dict(ready_cfg or {}),
            grasp_cfg=dict(grasp_cfg or {}),
            j1lead_cfg=j1lead_cfg,
        )


@dataclass
class CameraContext:
    """Strongly typed wrist/global camera calibration bundle for L4 flows."""

    cam: Any
    K: Any
    T_hand_eye: Any
    global_cam_session: Any = None

    @classmethod
    def from_runtime(
        cls,
        *,
        cam: Any,
        K: Any,
        T_hand_eye: Any,
        global_cam_session: Any = None,
    ) -> "CameraContext":
        return cls(
            cam=cam,
            K=K,
            T_hand_eye=T_hand_eye,
            global_cam_session=global_cam_session,
        )
