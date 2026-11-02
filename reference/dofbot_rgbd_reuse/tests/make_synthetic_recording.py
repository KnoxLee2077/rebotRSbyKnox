"""Generate the tiny committed test fixture tests/data/synthetic_session.

Run once with:  python tests/make_synthetic_recording.py
The output is committed so tests (and offline replay demos) work without
a camera. Frame plan (96x64):
  0-1: red square LEFT  @ 0.45 m   (sync ok)
  2:   red square LEFT  @ 0.45 m   (sync delta 200 ms -> sync_error on replay)
  3-4: red square RIGHT @ 0.50 m   (sync ok)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dofbot_rgbd.io.recorder import RecordingWriter  # noqa: E402
from dofbot_rgbd.models import CameraIntrinsics, RgbdFrame  # noqa: E402

W, H = 96, 64
BG = (40, 40, 40)
RED = (0, 0, 220)
INTRINSICS = CameraIntrinsics(W, H, 80.0, 80.0, W / 2.0, H / 2.0, stream="color_aligned")

OUT = Path(__file__).resolve().parent / "data" / "synthetic_session"


def color_with_square(center_u: int) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BG
    x0 = max(center_u - 14, 0)
    img[16:48, x0 : x0 + 28] = RED
    return img


def depth_with_square(center_u: int, target_m: float) -> np.ndarray:
    depth = np.full((H, W), 1.0, np.float32)
    x0 = max(center_u - 14, 0)
    depth[16:48, x0 : x0 + 28] = target_m
    return depth


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    writer = RecordingWriter(
        str(OUT),
        meta_extra={
            "depth_scale": 1.0,
            "depth_scale_unit": "mm",
            "color_shape": [H, W, 3],
            "depth_shape": [H, W],
            "intrinsics": INTRINSICS.as_dict(),
            "is_depth_aligned_to_color": True,
            "alignment_verified": False,
            "alignment_method": "software",
            "source": {"backend": "synthetic_fixture", "note": "committed test fixture"},
            "config": {"synthetic": True},
        },
    )
    plan = [
        (24, 0.45, 0.0),  # left, ok
        (24, 0.45, 0.0),  # left, ok
        (24, 0.45, 200.0),  # left, sync error
        (72, 0.50, 0.0),  # right, ok
        (72, 0.50, 0.0),  # right, ok
    ]
    ts = 1000.0
    for i, (u, z, delta) in enumerate(plan):
        frame = RgbdFrame(
            color_bgr=color_with_square(u),
            depth=depth_with_square(u, z),
            color_timestamp_ms=ts,
            depth_timestamp_ms=ts + delta,
            frame_number=i,
            intrinsics=INTRINSICS,
            is_depth_aligned_to_color=True,
            alignment_verified=False,
            alignment_method="software",
            depth_scale=1.0,
        )
        writer.write_frame(frame)
        ts += 33.0
    writer.close()
    print(f"fixture written: {OUT} ({writer.frame_count} frames)")


if __name__ == "__main__":
    main()
