"""Camera heartbeat protocol — pure JSON freshness check, no motor logic.

The camera preview subprocess writes a health file every frame
(producer: ``rs_object_view.camera_health``); whatever is about to enable
motors MUST see it stay fresh — a dead preview process or a frozen stream
means the operator cannot see what the arm is doing.  This module is the
consumer side, shared by anything that gates motion on a live view.

Extracted from rs_prepare (motor layer) so vision checks never import the
motor package — the dependency direction stays vision -> nothing.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

CAMERA_STALE_S = 1.0


@dataclass
class CameraStatus:
    healthy: bool
    stop_key: str | None = None
    detail: str = ''


def camera_status(path, process, now):
    """Read the heartbeat file written by the preview process.

    `process` is the preview's Popen handle (or anything with poll()).
    `now` is the caller's clock (time.monotonic) so tests can inject it.
    """
    if process.poll() is not None:
        return CameraStatus(False, detail='预览进程已退出')
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return CameraStatus(False, detail='相机心跳文件不可读')
    if not isinstance(d, dict):
        return CameraStatus(False, detail='相机心跳内容无效')
    stop_key = d.get('stop_key')
    if not isinstance(stop_key, str) or not stop_key:
        stop_key = None
    pairs = d.get('pairs')
    usable_pairs = (isinstance(pairs, (int, float)) and not isinstance(pairs, bool) and pairs >= 20)
    fresh = all(
        isinstance(d.get(k), (int, float)) and not isinstance(d.get(k), bool)
        and math.isfinite(d[k]) and 0 <= now - d[k] <= CAMERA_STALE_S
        for k in ('updated', 'global_frame', 'rgb_depth_frame'))
    return CameraStatus(bool(usable_pairs and fresh and not d.get('global_error')),
                        stop_key=stop_key)
