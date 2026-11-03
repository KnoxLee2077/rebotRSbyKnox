"""viewers — Camera viewer launchers; a failed pop never blocks the arm.

Part of the ``rs_bringup`` split; the shim module keeps the CLI and
re-export surface. Internal references to names that lived at
module scope resolve through ``bringup.api.G`` (the shim's own
globals) so patching the entry module still works.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from . import api

__all__ = (
    "_launch_cam_viewer",
    "_launch_three_viewer",
    "_launch_object_viewer",
    "_launch_script_viewer",
)


def _launch_cam_viewer() -> "subprocess.Popen | None":
    """Pop the Gemini 305 RGB+depth windows. Failure never blocks the arm."""
    script = Path(api.G["__file__"]).with_name("rs_cam_view.py")
    if not script.exists():
        print("[cam] rs_cam_view.py not found; continuing without camera.", flush=True)
        return None
    try:
        return subprocess.Popen([sys.executable, str(script)])
    except Exception as exc:
        print(f"[cam] viewer failed to start ({exc}); continuing without camera.", flush=True)
        return None


def _launch_three_viewer() -> "subprocess.Popen | None":
    """Pop the wrist RGB + depth + Insta360 global view. Failure never blocks the arm."""
    return api.G["_launch_script_viewer"]("rs_three_view.py")


def _launch_object_viewer() -> "subprocess.Popen | None":
    """Pop the object/depth three-panel viewer instead. Same failure policy."""
    return api.G["_launch_script_viewer"]("rs_object_view.py")


def _launch_script_viewer(name: str) -> "subprocess.Popen | None":
    script = Path(api.G["__file__"]).with_name(name)
    if not script.exists():
        print(f"[cam] {name} not found; continuing without camera.", flush=True)
        return None
    # pyorbbecsdk lives in the rebot env; fall back to the current interpreter.
    env_python = Path("/home/knox/miniforge3/envs/rebot/bin/python")
    interpreter = str(env_python) if env_python.exists() else sys.executable
    try:
        return subprocess.Popen([interpreter, str(script)])
    except Exception as exc:
        print(f"[cam] viewer failed to start ({exc}); continuing without camera.", flush=True)
        return None
