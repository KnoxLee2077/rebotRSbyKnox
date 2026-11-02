"""Shared test fixtures. Everything here is offline: no camera, no vendor SDK."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from dofbot_rgbd.camera.base import CameraBackend
from dofbot_rgbd.config import Config
from dofbot_rgbd.models import CameraIntrinsics, RgbdFrame

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "default.yaml"
FIXTURE_RECORDING = ROOT / "tests" / "data" / "synthetic_session"

W, H = 320, 240
INTRINSICS = CameraIntrinsics(W, H, 300.0, 300.0, W / 2.0, H / 2.0, stream="color_aligned")

RED_BGR = (0, 0, 220)  # H ~ 0
RED_WRAP_BGR = (10, 0, 200)  # H ~ 178 (other side of the hue circle)
BG_BGR = (40, 40, 40)


@pytest.fixture(scope="session")
def default_config() -> Config:
    return Config.from_yaml(str(DEFAULT_CONFIG_PATH))


def make_config(**section_overrides) -> Config:
    """Load the shipped default config with selected fields overridden."""
    cfg = Config.from_yaml(str(DEFAULT_CONFIG_PATH))
    for section, values in section_overrides.items():
        getattr(cfg, section).__dict__.update(values)
    return cfg


def make_intrinsics(
    w: int = W, h: int = H, fx: float = 300.0, fy: float = 300.0
) -> CameraIntrinsics:
    return CameraIntrinsics(w, h, fx, fy, w / 2.0, h / 2.0, stream="color_aligned")


def red_square_image(
    w: int = W,
    h: int = H,
    center: tuple = (200, 150),
    size: int = 60,
    color: tuple = RED_BGR,
    bg: tuple = BG_BGR,
) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = bg
    u, v = center
    x0, y0 = max(u - size // 2, 0), max(v - size // 2, 0)
    x1, y1 = min(u + size // 2, w), min(v + size // 2, h)
    img[y0:y1, x0:x1] = color
    return img


def depth_plane(
    w: int = W,
    h: int = H,
    background_m: float = 1.0,
    target_m: float = 0.5,
    target_bbox: tuple | None = None,
) -> np.ndarray:
    """Depth map in meters: flat background with a nearer target rectangle."""
    depth = np.full((h, w), background_m, dtype=np.float32)
    if target_bbox is not None:
        x, y, bw, bh = target_bbox
        depth[y : y + bh, x : x + bw] = target_m
    return depth


def make_frame(
    frame_number: int = 0,
    color: np.ndarray | None = None,
    depth: np.ndarray | None = None,
    sync_delta_ms: float = 0.0,
    aligned: bool = True,
    verified: bool = False,
    intrinsics: CameraIntrinsics | None = None,
    color_ts_ms: float = 1000.0,
    depth_scale: float = 1.0,
) -> RgbdFrame:
    color = color if color is not None else red_square_image()
    # default color square is centered at (200, 150) size 60 -> bbox (170, 120, 60, 60);
    # the depth plane must cover the SAME pixels (aligned depth!)
    depth = depth if depth is not None else depth_plane(target_bbox=(170, 120, 60, 60))
    return RgbdFrame(
        color_bgr=color,
        depth=depth,
        color_timestamp_ms=color_ts_ms,
        depth_timestamp_ms=color_ts_ms + sync_delta_ms,
        frame_number=frame_number,
        intrinsics=intrinsics or make_intrinsics(color.shape[1], color.shape[0]),
        is_depth_aligned_to_color=aligned,
        alignment_verified=verified,
        alignment_method="software" if aligned else "none",
        depth_scale=depth_scale,
    )


class FakeBackend(CameraBackend):
    """Scripted in-memory backend. Returns None (timeout) past the end."""

    name = "fake"

    def __init__(self, frames: list[RgbdFrame | None]):
        self._frames = frames
        self._i = 0

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def get_frame(self) -> RgbdFrame | None:
        if self._i >= len(self._frames):
            return None
        frame = self._frames[self._i]
        self._i += 1
        return frame

    def get_intrinsics(self):
        for f in self._frames:
            if f is not None:
                return f.intrinsics
        return None

    def probe_info(self) -> dict:
        return {"backend": self.name, "frames": len(self._frames)}


def standard_frames(n: int = 3, target_m: float = 0.5, **kwargs) -> list[RgbdFrame]:
    """n valid frames: red square left of center, aligned depth with target plane."""
    frames = []
    for i in range(n):
        color = red_square_image(center=(80, 150), size=60)
        bbox = (50, 120, 60, 60)
        depth = depth_plane(target_m=target_m, target_bbox=bbox)
        frames.append(make_frame(frame_number=i, color=color, depth=depth, **kwargs))
    return frames


def deep_clone_frame(frame: RgbdFrame) -> RgbdFrame:

    return copy.deepcopy(frame)
